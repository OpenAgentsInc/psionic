/* Firm reason: 5 (thin NVIDIA CUDA .ptxb host backend over cuda-host.c and deepseek-gpu-core.h; all kernels and #authority rules live in psionic/lib/deepseek/) */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include "cuda-host.h"
#include "cuda-cc-worker.h"
#include "cuda-breakable-graph.h"
#include "deepseek-engine.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

typedef PcBuffer DsGpuBuf;
typedef PcModule DsGpuModule;
typedef PcKernel DsGpuKernel;
typedef PcStream DsGpuStream;
typedef PcEvent  DsGpuEvent;
typedef PcArg    DsGpuArg;
typedef PcGraph  DsGpuGraph;

static void ds_set_err(const char *fmt, ...);

typedef struct {
    DsGpuStream st;
    PcCopyDone *done;
} DsCcPendingCopy;

static pthread_mutex_t  g_ds_cc_mu = PTHREAD_MUTEX_INITIALIZER;
static PcAsyncD2HWorker *g_ds_cc_worker = NULL;
static int              g_ds_active_streams = 0;
static DsCcPendingCopy  g_ds_pend[128];
static int              g_ds_n_pend = 0;
static PcBuffer         g_ds_gt_dev = 0;
static uint64_t         g_ds_gt_host[4];
static DsGpuStream      g_ds_gt_stream = NULL;
static int              g_ds_gt_armed = 0;
static double           g_ds_last_step_gpu_ms = 0.0;

typedef struct {
    DsEngine            *eng;
    PcGraphSharedOutput *gso;
    PcBreakableGraph    *prefill_bg;
    PcBuffer             shared_logits_base;
    int                  cur_c_len;
    int                  cur_start_pos;
} DsCudaGraphSidecar;

static pthread_mutex_t    g_ds_bg_mu = PTHREAD_MUTEX_INITIALIZER;
static DsCudaGraphSidecar g_ds_bg_slots[32];

static int ds_cuda_is_shared_logits_buf(DsGpuBuf buf) {
    if (!buf) return 0;
    int match = 0;
    pthread_mutex_lock(&g_ds_bg_mu);
    for (size_t i = 0; i < sizeof(g_ds_bg_slots) / sizeof(g_ds_bg_slots[0]); i++) {
        if (g_ds_bg_slots[i].eng && g_ds_bg_slots[i].shared_logits_base == buf) {
            match = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_ds_bg_mu);
    return match;
}

static void ds_cuda_teardown_all_sidecars(void) {
    DsCudaGraphSidecar local[32];
    pthread_mutex_lock(&g_ds_bg_mu);
    memcpy(local, g_ds_bg_slots, sizeof(local));
    memset(g_ds_bg_slots, 0, sizeof(g_ds_bg_slots));
    pthread_mutex_unlock(&g_ds_bg_mu);
    for (size_t i = 0; i < 32; i++) {
        if (local[i].prefill_bg) pc_breakable_destroy(local[i].prefill_bg);
        if (local[i].gso) pc_graph_shared_output_release(local[i].gso);
    }
}

static PcStatus ds_cc_drain_stream_locked(DsGpuStream match_st, int match_all) {
    PcCopyDone *batch[128];
    int nb = 0;
    int keep = 0;
    for (int i = 0; i < g_ds_n_pend; i++) {
        if (match_all || g_ds_pend[i].st == match_st) {
            batch[nb++] = g_ds_pend[i].done;
        } else {
            g_ds_pend[keep++] = g_ds_pend[i];
        }
    }
    g_ds_n_pend = keep;
    pthread_mutex_unlock(&g_ds_cc_mu);
    PcStatus first_err = PC_OK;
    for (int i = 0; i < nb; i++) {
        PcStatus ws = pc_cc_done_wait_and_release(batch[i]);
        if (ws != PC_OK && first_err == PC_OK) first_err = ws;
    }
    pthread_mutex_lock(&g_ds_cc_mu);
    return first_err;
}

static void ds_cc_teardown_locked(void) {
    (void)ds_cc_drain_stream_locked(NULL, 1);
    PcAsyncD2HWorker *w = g_ds_cc_worker;
    g_ds_cc_worker = NULL;
    PcBuffer gt = g_ds_gt_dev;
    g_ds_gt_dev = 0;
    g_ds_gt_armed = 0;
    g_ds_gt_stream = NULL;
    pthread_mutex_unlock(&g_ds_cc_mu);
    if (w) pc_cc_worker_destroy(w);
    if (gt) (void)pc_free(gt);
    pthread_mutex_lock(&g_ds_cc_mu);
}

static void ds_cc_note_gpu_work(DsGpuStream st) {
    if (!st || !pc_is_confidential_compute() || pc_in_capture()) return;
    pthread_mutex_lock(&g_ds_cc_mu);
    if (g_ds_gt_dev && !g_ds_gt_armed) {
        if (pc_record_globaltimer(g_ds_gt_dev, 0, st) == PC_OK) {
            g_ds_gt_armed  = 1;
            g_ds_gt_stream = st;
        }
    }
    pthread_mutex_unlock(&g_ds_cc_mu);
}

double ds_cuda_last_step_gpu_ms(void) {
    pthread_mutex_lock(&g_ds_cc_mu);
    double v = g_ds_last_step_gpu_ms;
    pthread_mutex_unlock(&g_ds_cc_mu);
    return v;
}

const char *ds_backend_name(void) {
    return "cuda-ptxb";
}

static DsStatus dsg_open_device(size_t *total_bytes_out, int *unified_out);

/* CUDA-only MoE warp-match route permutation & warp-per-token finalize (#1269).
   Scoped per `DsGpuModule` so concurrent `DsEngine`s / multi-GPU ranks never clobber
   `CUfunction` handles or UAF sibling `rpp_scratch` buffers on engine close. */
#define DS_CUDA_WARP_MOE_SLOTS 64

typedef struct {
    DsGpuModule mod;
    int         device_ordinal;
    DsGpuKernel k_rpp;
    DsGpuKernel k_fin_wpt;
    DsGpuKernel k_orig_dd;
    DsGpuKernel k_orig_comb;
    DsGpuKernel k_fused_rtr_disp;
    DsGpuBuf    rpp_scratch;
    uint64_t    rpp_launches;
    uint64_t    fin_wpt_launches;
} DsWarpMoeSlot;

static pthread_mutex_t             g_ds_warp_moe_mu = PTHREAD_MUTEX_INITIALIZER;
static DsWarpMoeSlot               g_ds_warp_moe_slots[DS_CUDA_WARP_MOE_SLOTS];
static uint64_t                    g_ds_warp_moe_epoch = 1u;
static _Thread_local uint64_t      tl_ds_wm_epoch      = 0u;
static _Thread_local DsWarpMoeSlot tl_ds_wm_slot;
static _Thread_local size_t        tl_ds_wm_idx        = (size_t)-1;

static void ds_cuda_teardown_all_warp_moe(void) {
    DsGpuBuf to_free[DS_CUDA_WARP_MOE_SLOTS];
    size_t n_free = 0;
    pthread_mutex_lock(&g_ds_warp_moe_mu);
    for (size_t i = 0; i < DS_CUDA_WARP_MOE_SLOTS; i++) {
        if (g_ds_warp_moe_slots[i].rpp_scratch) {
            to_free[n_free++] = g_ds_warp_moe_slots[i].rpp_scratch;
        }
    }
    memset(g_ds_warp_moe_slots, 0, sizeof(g_ds_warp_moe_slots));
    __atomic_add_fetch(&g_ds_warp_moe_epoch, 1u, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_ds_warp_moe_mu);
    tl_ds_wm_epoch = 0u;
    tl_ds_wm_idx   = (size_t)-1;
    for (size_t i = 0; i < n_free; i++) {
        (void)pc_free(to_free[i]);
    }
}

static int dsg_lookup_warp_moe_by_kernel(DsGpuKernel k, DsWarpMoeSlot *out_slot, size_t *out_idx) {
    if (!k) return 0;
    uint64_t cur_ep = __atomic_load_n(&g_ds_warp_moe_epoch, __ATOMIC_ACQUIRE);
    if (tl_ds_wm_epoch == cur_ep && tl_ds_wm_slot.mod != NULL && tl_ds_wm_idx < DS_CUDA_WARP_MOE_SLOTS &&
        (k == tl_ds_wm_slot.k_orig_dd || k == tl_ds_wm_slot.k_orig_comb || k == tl_ds_wm_slot.k_fused_rtr_disp)) {
        *out_slot = tl_ds_wm_slot;
        *out_idx  = tl_ds_wm_idx;
        return 1;
    }
    int found = 0;
    pthread_mutex_lock(&g_ds_warp_moe_mu);
    cur_ep = __atomic_load_n(&g_ds_warp_moe_epoch, __ATOMIC_RELAXED);
    for (size_t i = 0; i < DS_CUDA_WARP_MOE_SLOTS; i++) {
        const DsWarpMoeSlot *sl = &g_ds_warp_moe_slots[i];
        if (!sl->mod) continue;
        if (k == sl->k_orig_dd || k == sl->k_orig_comb || k == sl->k_fused_rtr_disp) {
            *out_slot      = *sl;
            *out_idx       = i;
            tl_ds_wm_slot  = *sl;
            tl_ds_wm_idx   = i;
            tl_ds_wm_epoch = cur_ep;
            found = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_ds_warp_moe_mu);
    return found;
}

static int dsg_warp_moe_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *ev = getenv("DS_NO_WARP_MOE");
        cached = (ev && ev[0] && strcmp(ev, "0") != 0) ? 0 : 1;
    }
    return cached;
}

static int dsg_calc_finalize_slices(int num_tokens, int hidden_dim) {
    if (num_tokens <= 0 || hidden_dim <= 0) return 1;
    int num_vecs = hidden_dim >> 2;
    int num_units = (num_vecs + 31) >> 5;
    if (num_units <= 1) return 1;
    int target = (2048 + num_tokens - 1) / num_tokens;
    int max_slices = (num_units < target) ? num_units : target;
    if (max_slices <= 1) return 1;
    int units_per_slice = (num_units + max_slices - 1) / max_slices;
    return (num_units + units_per_slice - 1) / units_per_slice;
}

DsStatus ds_gpu_prewarm(void) {
    size_t tb = 0;
    int uni = 0;
    return dsg_open_device(&tb, &uni);
}

DsStatus ds_gpu_reset_context(void) {
    ds_cuda_teardown_all_sidecars();
    ds_cuda_teardown_all_warp_moe();
    pthread_mutex_lock(&g_ds_cc_mu);
    g_ds_active_streams = 0;
    ds_cc_teardown_locked();
    pthread_mutex_unlock(&g_ds_cc_mu);
    return pc_reset_context() == PC_OK ? DS_OK : DS_ERR_DEVICE;
}

static int dsg_supports_graph_capture(void) {
    const char *no_g = getenv("DS_NO_CUDA_GRAPH");
    const char *prof = getenv("PC_PASS_PROF");
    if (no_g && no_g[0] && strcmp(no_g, "0") != 0) return 0;
    if (prof && prof[0] && strcmp(prof, "0") != 0) return 0;
    return 1;
}

static int dsg_cuda_fast_tiling(void) {
    return 1;
}

static DsStatus dsg_capture_begin(DsGpuStream st) {
    (void)pc_empty_cache();
    if (pc_capture_begin(st) != PC_OK) {
        ds_set_err("pc_capture_begin failed: %s", pc_log());
        return DS_ERR_DEVICE;
    }
    return DS_OK;
}

static DsStatus dsg_capture_end(DsGpuStream st, DsGpuGraph *g_out) {
    if (pc_capture_end(st, g_out) != PC_OK) {
        ds_set_err("pc_capture_end failed: %s", pc_log());
        return DS_ERR_DEVICE;
    }
    return DS_OK;
}

static DsStatus dsg_graph_replay(DsGpuGraph g_exec, DsGpuStream st) {
    ds_cc_note_gpu_work(st);
    if (pc_replay(g_exec, st) != PC_OK) {
        ds_set_err("pc_replay failed: %s", pc_log());
        return DS_ERR_DEVICE;
    }
    return DS_OK;
}

static void dsg_graph_free(DsGpuGraph g_exec) {
    if (g_exec) (void)pc_graph_free(g_exec);
}

static DsStatus dsg_open_device(size_t *total_bytes_out, int *unified_out) {
    PcDeviceInfo info;
    PcStatus ps = pc_open(&info);
    if (ps == PC_ABSENT) {
        ds_set_err("no NVIDIA CUDA GPU device available (%s)", pc_log());
        return DS_ERR_ABSENT;
    }
    if (ps != PC_OK) {
        ds_set_err("pc_open failed: %s", pc_log());
        return DS_ERR_DEVICE;
    }
    *total_bytes_out = info.total_bytes;
    *unified_out = 0;
    pc_set_pdl(1);
    return DS_OK;
}

static DsStatus dsg_stream_create(DsGpuStream *st_out) {
    PcStatus ps = pc_stream(st_out);
    if (ps != PC_OK) {
        ds_set_err("pc_stream failed: %s", pc_log());
        return DS_ERR_DEVICE;
    }
    pthread_mutex_lock(&g_ds_cc_mu);
    g_ds_active_streams++;
    if (pc_is_confidential_compute()) {
        if (!g_ds_cc_worker) {
            pthread_mutex_unlock(&g_ds_cc_mu);
            PcAsyncD2HWorker *nw = NULL;
            PcStatus ws = pc_cc_worker_create(0, &nw);
            pthread_mutex_lock(&g_ds_cc_mu);
            if (ws != PC_OK) {
                g_ds_active_streams--;
                pthread_mutex_unlock(&g_ds_cc_mu);
                (void)pc_destroy_stream(*st_out);
                *st_out = NULL;
                ds_set_err("pc_cc_worker_create failed: %s", pc_log());
                return DS_ERR_DEVICE;
            }
            if (!g_ds_cc_worker) g_ds_cc_worker = nw;
            else { pthread_mutex_unlock(&g_ds_cc_mu); pc_cc_worker_destroy(nw); pthread_mutex_lock(&g_ds_cc_mu); }
        }
        if (!g_ds_gt_dev) {
            (void)pc_alloc(4u * sizeof(uint64_t), &g_ds_gt_dev);
        }
    }
    pthread_mutex_unlock(&g_ds_cc_mu);
    return DS_OK;
}

static DsStatus dsg_sync(DsGpuStream st) {
    PcStatus ps;
    if (!st) return DS_OK;
    int need_gt = 0;
    PcAsyncD2HWorker *gt_w = NULL;
    PcBuffer gt_buf = 0;
    pthread_mutex_lock(&g_ds_cc_mu);
    if (g_ds_gt_armed && g_ds_gt_stream == st && g_ds_gt_dev && !pc_in_capture()) {
        if (pc_record_globaltimer(g_ds_gt_dev, 1, st) == PC_OK) {
            need_gt = 1;
            gt_w    = g_ds_cc_worker;
            gt_buf  = g_ds_gt_dev;
        }
        g_ds_gt_armed  = 0;
        g_ds_gt_stream = NULL;
    }
    PcStatus d2h_st = ds_cc_drain_stream_locked(st, 0);
    pthread_mutex_unlock(&g_ds_cc_mu);

    ps = pc_sync_stream(st);
    if (ps != PC_OK || d2h_st != PC_OK) {
        ds_set_err("dsg_sync failed: %s", pc_log());
        return DS_ERR_DEVICE;
    }
    if (need_gt && gt_buf) {
        uint64_t gt_pair[2] = {0, 0};
        PcStatus gs = gt_w ? pc_cc_worker_d2h_sync(gt_w, st, gt_pair, gt_buf, sizeof(gt_pair))
                           : pc_download(gt_pair, gt_buf, sizeof(gt_pair), st);
        if (gs == PC_OK && (!gt_w ? pc_sync_stream(st) == PC_OK : 1)) {
            pthread_mutex_lock(&g_ds_cc_mu);
            g_ds_gt_host[0] = gt_pair[0];
            g_ds_gt_host[1] = gt_pair[1];
            g_ds_last_step_gpu_ms = (gt_pair[1] > gt_pair[0]) ? ((double)(gt_pair[1] - gt_pair[0]) * 1e-6) : 0.0;
            pthread_mutex_unlock(&g_ds_cc_mu);
        }
    }
    return DS_OK;
}

static void dsg_stream_destroy(DsGpuStream st) {
    if (!st) return;
    pthread_mutex_lock(&g_ds_cc_mu);
    (void)ds_cc_drain_stream_locked(st, 0);
    if (g_ds_active_streams > 0 && --g_ds_active_streams == 0) {
        ds_cc_teardown_locked();
    }
    pthread_mutex_unlock(&g_ds_cc_mu);
    (void)pc_destroy_stream(st);
}

static DsStatus dsg_event_create(DsGpuEvent *ev_out) {
    return pc_event(ev_out) == PC_OK ? DS_OK : DS_ERR_DEVICE;
}

static void dsg_event_destroy(DsGpuEvent ev) {
    if (ev) (void)pc_destroy_event(ev);
}

static DsStatus dsg_event_record(DsGpuEvent ev, DsGpuStream st) {
    if (!ev || !st) return DS_OK;
    return pc_record(ev, st) == PC_OK ? DS_OK : DS_ERR_DEVICE;
}

static DsStatus dsg_stream_wait_event(DsGpuStream st, DsGpuEvent ev) {
    if (!ev || !st) return DS_OK;
    return pc_wait(st, ev) == PC_OK ? DS_OK : DS_ERR_DEVICE;
}

static DsStatus dsg_alloc(size_t bytes, DsGpuBuf *buf_out) {
    size_t aligned = ((bytes > 0 ? bytes : 16u) + 15u) & ~(size_t)15u;
    PcStatus ps = pc_alloc(aligned, buf_out);
    if (ps != PC_OK) {
        ds_set_err("pc_alloc(%zu) failed: %s", aligned, pc_log());
        return DS_ERR_MEMORY;
    }
    return DS_OK;
}

static void dsg_free(DsGpuBuf buf) {
    if (buf && !ds_cuda_is_shared_logits_buf(buf)) (void)pc_free(buf);
}

static DsStatus dsg_zero_buf(DsGpuBuf dst, size_t bytes, DsGpuStream st) {
    size_t words = (bytes + 3u) / 4u;
    if (!dst || words == 0) return DS_OK;
    if (pc_fill(dst, 0u, words, st) != PC_OK) {
        ds_set_err("pc_fill(%zu words) failed: %s", words, pc_log());
        return DS_ERR_DEVICE;
    }
    return DS_OK;
}

static void *dsg_host_alloc(size_t bytes, int *pinned_out) {
    void *p = NULL;
    size_t sz = bytes > 0 ? bytes : 16u;
    if (pc_is_confidential_compute()) {
        size_t asz = (sz + 63u) & ~(size_t)63u;
        if (posix_memalign(&p, 64u, asz) != 0) p = NULL;
        if (p) memset(p, 0, asz);
        if (pinned_out) *pinned_out = 0;
        return p;
    }
    if (pc_host_alloc(sz, &p) == PC_OK && p) {
        memset(p, 0, sz);
        if (pinned_out) *pinned_out = 1;
        return p;
    }
    if (pinned_out) *pinned_out = 0;
    return calloc(1, sz);
}

static inline void *dsg_host_alloc_pinned_only(size_t bytes) {
    void *p = NULL;
    if (pc_is_confidential_compute()) return NULL;
    if (bytes > 0 && pc_host_alloc(bytes, &p) == PC_OK) return p;
    return NULL;
}

static void dsg_host_free(void *p, int pinned) {
    if (!p) return;
    if (pinned) (void)pc_host_free(p);
    else free(p);
}

static DsStatus dsg_upload(DsGpuBuf dst, size_t dst_off, const void *src, size_t bytes, DsGpuStream st) {
    if (bytes == 0) return DS_OK;
    if (pc_upload(dst + (PcBuffer)dst_off, src, bytes, st) != PC_OK) {
        ds_set_err("pc_upload(%zu) failed: %s", bytes, pc_log());
        return DS_ERR_DEVICE;
    }
    return DS_OK;
}

static DsStatus dsg_download(void *dst, DsGpuBuf src, size_t src_off, size_t bytes, DsGpuStream st) {
    if (bytes == 0) return DS_OK;
    if (pc_is_confidential_compute() && !pc_in_capture()) {
        pthread_mutex_lock(&g_ds_cc_mu);
        PcAsyncD2HWorker *w = g_ds_cc_worker;
        pthread_mutex_unlock(&g_ds_cc_mu);
        if (w) {
            PcCopyDone *done = NULL;
            if (pc_cc_worker_submit_d2h(w, st, dst, src + (PcBuffer)src_off, bytes, &done) != PC_OK) {
                ds_set_err("pc_cc_worker_submit_d2h(%zu) failed: %s", bytes, pc_log());
                return DS_ERR_DEVICE;
            }
            pthread_mutex_lock(&g_ds_cc_mu);
            if (g_ds_n_pend >= (int)(sizeof(g_ds_pend) / sizeof(g_ds_pend[0]))) {
                (void)ds_cc_drain_stream_locked(st, 0);
            }
            if (g_ds_n_pend < (int)(sizeof(g_ds_pend) / sizeof(g_ds_pend[0]))) {
                g_ds_pend[g_ds_n_pend].st   = st;
                g_ds_pend[g_ds_n_pend].done = done;
                g_ds_n_pend++;
                pthread_mutex_unlock(&g_ds_cc_mu);
                return DS_OK;
            }
            pthread_mutex_unlock(&g_ds_cc_mu);
            if (pc_cc_done_wait_and_release(done) != PC_OK) {
                ds_set_err("pc_cc_done_wait(%zu) failed", bytes);
                return DS_ERR_DEVICE;
            }
            return DS_OK;
        }
    }
    if (pc_download(dst, src + (PcBuffer)src_off, bytes, st) != PC_OK) {
        ds_set_err("pc_download(%zu) failed: %s", bytes, pc_log());
        return DS_ERR_DEVICE;
    }
    return DS_OK;
}

static DsStatus dsg_copy_d2d(DsGpuBuf dst, size_t dst_off, DsGpuBuf src, size_t src_off, size_t bytes, DsGpuStream st) {
    if (bytes == 0) return DS_OK;
    if (pc_copy_d2d(dst + (PcBuffer)dst_off, src + (PcBuffer)src_off, bytes, st) != PC_OK) {
        ds_set_err("pc_copy_d2d(%zu) failed: %s", bytes, pc_log());
        return DS_ERR_DEVICE;
    }
    return DS_OK;
}

static DsGpuArg dsg_arg_int(int64_t v) {
    PcArg a;
    memset(&a, 0, sizeof(a));
    a.kind = PC_ARG_INT;
    a.i = v;
    return a;
}

static DsGpuArg dsg_arg_f32(float v) {
    PcArg a;
    memset(&a, 0, sizeof(a));
    a.kind = PC_ARG_F32;
    a.f = (double)v;
    return a;
}

static DsGpuArg dsg_arg_view(DsGpuBuf buf, size_t byte_off, int64_t elem_count) {
    PcArg a;
    memset(&a, 0, sizeof(a));
    a.kind = PC_ARG_VIEW;
    a.data = buf + (PcBuffer)byte_off;
    a.count = elem_count;
    return a;
}

static DsStatus dsg_launch_raw(DsGpuStream st, DsGpuKernel k, int64_t items, int threads, const DsGpuArg *args, int nargs) {
    PcStatus ps;
    if (items <= 0) return DS_OK;
    ds_cc_note_gpu_work(st);
    ps = pc_launch_groups(k, items, threads, args, nargs, st);
    if (ps != PC_OK) {
        ds_set_err("pc_launch_groups failed: %s", pc_log());
        return DS_ERR_DEVICE;
    }
    return DS_OK;
}

static DsStatus dsg_launch(DsGpuStream st, DsGpuKernel k, int64_t items, int threads, const DsGpuArg *args, int nargs) {
    if (items <= 0) return DS_OK;
    if (k && (nargs == 7 || nargs == 8 || nargs == 16) && dsg_warp_moe_enabled()) {
        DsWarpMoeSlot wm;
        size_t wm_idx = (size_t)-1;
        if (dsg_lookup_warp_moe_by_kernel(k, &wm, &wm_idx)) {
            if (k == wm.k_orig_dd && nargs == 8 && wm.k_rpp && wm.rpp_scratch) {
                int64_t n_disp = args[0].i;
                int64_t top_k  = args[1].i;
                int64_t n_exp  = 384;
                if (n_disp > 0 && n_disp <= 4096 && top_k > 0) {
                    int64_t chunks = (n_disp + 31) >> 5;
                    int64_t tot_cb = chunks * (n_exp + 2);
                    DsGpuArg rargs[17] = {
                        dsg_arg_int(n_disp), dsg_arg_int(n_exp), dsg_arg_int(top_k),
                        dsg_arg_int(0), dsg_arg_int(0), dsg_arg_int(1), dsg_arg_int(1), dsg_arg_f32(1.0f),
                        args[2], dsg_arg_view(args[2].data, 0, 1), args[3],
                        dsg_arg_view(wm.rpp_scratch, 0, tot_cb),
                        dsg_arg_view(wm.rpp_scratch, 131072u, n_exp + 1),
                        args[7], args[5], args[4], args[6]
                    };
                    __atomic_fetch_add(&g_ds_warp_moe_slots[wm_idx].rpp_launches, 1u, __ATOMIC_RELAXED);
                    return dsg_launch_raw(st, wm.k_rpp, 1, 1024, rargs, 17);
                }
            }
            if (k == wm.k_orig_comb && nargs == 7 && wm.k_fin_wpt) {
                int64_t n_sub = args[0].i;
                int64_t dim   = args[1].i;
                int64_t top_k = args[2].i;
                if (n_sub > 0 && dim > 0 && (dim & 3) == 0 && top_k > 0 && top_k <= 32) {
                    int nslices = dsg_calc_finalize_slices((int)n_sub, (int)dim);
                    int64_t fin_items = ((n_sub + 7) >> 3) * (int64_t)nslices;
                    int64_t max_perm  = args[4].count / dim;
                    DsGpuArg fargs[13] = {
                        dsg_arg_int(n_sub), dsg_arg_int(dim), dsg_arg_int(dim),
                        dsg_arg_int(top_k), dsg_arg_int(nslices),
                        dsg_arg_int(0), dsg_arg_int(1), dsg_arg_int(max_perm),
                        args[3], dsg_arg_view(args[4].data, 0, 1),
                        args[4], args[5], args[6]
                    };
                    __atomic_fetch_add(&g_ds_warp_moe_slots[wm_idx].fin_wpt_launches, 1u, __ATOMIC_RELAXED);
                    return dsg_launch_raw(st, wm.k_fin_wpt, fin_items, 256, fargs, 13);
                }
            }
            if (k == wm.k_fused_rtr_disp && nargs == 16 && wm.k_rpp && wm.rpp_scratch) {
                DsStatus rc = dsg_launch_raw(st, k, items, threads, args, nargs);
                if (rc != DS_OK) return rc;
                int64_t n_tok = args[0].i;
                int64_t n_exp = args[1].i;
                int64_t top_k = args[2].i;
                int64_t n_disp = n_tok * top_k;
                if (n_tok >= 2 && n_exp > 0 && n_exp <= 510 && top_k > 0 && n_disp <= 4096) {
                    int64_t chunks = (n_disp + 31) >> 5;
                    int64_t tot_cb = chunks * (n_exp + 2);
                    DsGpuArg rargs[17] = {
                        dsg_arg_int(n_disp), dsg_arg_int(n_exp), dsg_arg_int(top_k),
                        dsg_arg_int(0), dsg_arg_int(0), dsg_arg_int(1), dsg_arg_int(1), dsg_arg_f32(1.0f),
                        args[8], dsg_arg_view(args[8].data, 0, 1), args[9],
                        dsg_arg_view(wm.rpp_scratch, 0, tot_cb),
                        dsg_arg_view(wm.rpp_scratch, 131072u, n_exp + 1),
                        args[13], args[11], args[10], args[12]
                    };
                    __atomic_fetch_add(&g_ds_warp_moe_slots[wm_idx].rpp_launches, 1u, __ATOMIC_RELAXED);
                    return dsg_launch_raw(st, wm.k_rpp, 1, 1024, rargs, 17);
                }
                return DS_OK;
            }
        }
    }
    return dsg_launch_raw(st, k, items, threads, args, nargs);
}

static DsStatus dsg_compile_named(const void *img, size_t len, const char *const *names, int count, DsGpuModule *mod_out, DsGpuKernel *kernels_out) {
    double sec = 0.0;
    int i;
    PcStatus ps = pc_compile_bytes(img, len, "deepseek-kernels.ptxb", mod_out, &sec);
    if (ps != PC_OK) {
        ds_set_err("pc_compile_bytes failed (%d): %s", (int)ps, pc_log());
        return DS_ERR_COMPILE;
    }
    if (pc_verify_no_ptx_jit() != PC_OK) {
        ds_set_err("CUDA PTX JIT guard failed: %s", pc_log());
        (void)pc_unload(*mod_out);
        *mod_out = NULL;
        return DS_ERR_COMPILE;
    }
    DsGpuKernel k_orig_dd   = NULL;
    DsGpuKernel k_orig_comb = NULL;
    for (i = 0; i < count; i++) {
        ps = pc_kernel(*mod_out, names[i], &kernels_out[i]);
        if (ps != PC_OK) {
            ds_set_err("pc_kernel('%s') failed: %s", names[i], pc_log());
            (void)pc_unload(*mod_out);
            *mod_out = NULL;
            return DS_ERR_COMPILE;
        }
        if (strcmp(names[i], "ds_moe_direct_dispatch") == 0) k_orig_dd = kernels_out[i];
        else if (strcmp(names[i], "ds_moe_combine") == 0) k_orig_comb = kernels_out[i];
    }
    DsGpuKernel k_rpp     = NULL;
    DsGpuKernel k_fin_wpt = NULL;
    (void)pc_kernel(*mod_out, "ds_route_permute_prepare", &k_rpp);
    (void)pc_kernel(*mod_out, "ds_moe_finalize_warp_per_token", &k_fin_wpt);
    if (k_rpp || k_fin_wpt) {
        DsGpuBuf rpp_scratch = 0;
        if (k_rpp && pc_alloc(262144u, &rpp_scratch) != PC_OK) {
            rpp_scratch = 0;
        }
        DsGpuBuf stale_scr = 0;
        int stored = 0;
        int dev_ord = pc_device_ordinal();
        pthread_mutex_lock(&g_ds_warp_moe_mu);
        for (size_t s = 0; s < DS_CUDA_WARP_MOE_SLOTS; s++) {
            if (g_ds_warp_moe_slots[s].mod == *mod_out || !g_ds_warp_moe_slots[s].mod) {
                stale_scr = g_ds_warp_moe_slots[s].rpp_scratch;
                memset(&g_ds_warp_moe_slots[s], 0, sizeof(g_ds_warp_moe_slots[s]));
                g_ds_warp_moe_slots[s].mod              = *mod_out;
                g_ds_warp_moe_slots[s].device_ordinal   = dev_ord;
                g_ds_warp_moe_slots[s].k_rpp            = k_rpp;
                g_ds_warp_moe_slots[s].k_fin_wpt        = k_fin_wpt;
                g_ds_warp_moe_slots[s].k_orig_dd        = k_orig_dd;
                g_ds_warp_moe_slots[s].k_orig_comb      = k_orig_comb;
                g_ds_warp_moe_slots[s].k_fused_rtr_disp = NULL;
                g_ds_warp_moe_slots[s].rpp_scratch      = rpp_scratch;
                __atomic_add_fetch(&g_ds_warp_moe_epoch, 1u, __ATOMIC_RELEASE);
                stored = 1;
                break;
            }
        }
        pthread_mutex_unlock(&g_ds_warp_moe_mu);
        if (stale_scr) (void)pc_free(stale_scr);
        if (!stored && rpp_scratch) (void)pc_free(rpp_scratch);
    }
    return DS_OK;
}

static void dsg_unload_count(DsGpuModule mod, DsGpuKernel *kernels, int count) {
    int i;
    for (i = 0; i < count; i++) kernels[i] = NULL;
    DsGpuBuf scr_to_free = 0;
    if (mod) {
        pthread_mutex_lock(&g_ds_warp_moe_mu);
        for (size_t s = 0; s < DS_CUDA_WARP_MOE_SLOTS; s++) {
            if (g_ds_warp_moe_slots[s].mod == mod) {
                scr_to_free = g_ds_warp_moe_slots[s].rpp_scratch;
                memset(&g_ds_warp_moe_slots[s], 0, sizeof(g_ds_warp_moe_slots[s]));
                __atomic_add_fetch(&g_ds_warp_moe_epoch, 1u, __ATOMIC_RELEASE);
                break;
            }
        }
        pthread_mutex_unlock(&g_ds_warp_moe_mu);
    }
    if (scr_to_free) (void)pc_free(scr_to_free);
    if (mod) (void)pc_unload(mod);
}

static uint64_t dsg_buf_u64(DsGpuBuf buf, size_t byte_off) {
    return (uint64_t)(buf + (PcBuffer)byte_off);
}

static void dsg_try_load_pp_sg(DsGpuModule mod, DsGpuKernel *k_out) {
    *k_out = NULL;
    if (mod) (void)pc_kernel(mod, "ds_cuda_pp_scatter_gather", k_out);
}

static void dsg_try_load_fused(DsGpuModule mod, DsGpuKernel out[8]) {
    static const char *const names[8] = {
        "ds_cuda_hc_norm_qfp8", "ds_cuda_ffn_prep_fused", "ds_cuda_qkv_norm_qfp8",
        "ds_cuda_multi_matvec2", "ds_cuda_shared_gu_router", "ds_cuda_router_dispatch_qact",
        "ds_cuda_moe_combine_hc_finish", "ds_cuda_commit_quant_woa"
    };
    for (int i = 0; i < 8; i++) {
        out[i] = NULL;
        if (mod) (void)pc_kernel(mod, names[i], &out[i]);
    }
    if (mod && out[5]) {
        pthread_mutex_lock(&g_ds_warp_moe_mu);
        for (size_t s = 0; s < DS_CUDA_WARP_MOE_SLOTS; s++) {
            if (g_ds_warp_moe_slots[s].mod == mod) {
                g_ds_warp_moe_slots[s].k_fused_rtr_disp = out[5];
                __atomic_add_fetch(&g_ds_warp_moe_epoch, 1u, __ATOMIC_RELEASE);
                break;
            }
        }
        pthread_mutex_unlock(&g_ds_warp_moe_mu);
    }
}

static void dsg_try_load_ring_rs(DsGpuModule mod, DsGpuKernel *k_out) {
    *k_out = NULL;
    if (mod) (void)pc_kernel(mod, "ds_cuda_ring_reduce_scatter_bf16", k_out);
}

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
typedef int (*DsNcclReduceScatterFn)(const void *, void *, size_t, int, int, void *, void *);
typedef int (*DsNcclAllReduceFn)(const void *, void *, size_t, int, int, void *, void *);
static void *ds_get_nccl_handle(void) {
    static void *h = NULL;
    static int tried = 0;
    if (!tried) {
        tried = 1;
        h = dlopen("libnccl.so.2", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = dlopen("libnccl.so", RTLD_LAZY | RTLD_LOCAL);
    }
    return h;
}
#endif

static DsStatus dsg_nccl_reduce_scatter_bf16(
    void *nccl_comm, DsGpuBuf send_buf, DsGpuBuf recv_buf, size_t recv_count, DsGpuStream st
) {
#if defined(__linux__) || defined(__APPLE__)
    if (!nccl_comm) return DS_ERR_ABSENT;
    void *h = ds_get_nccl_handle();
    if (!h) return DS_ERR_ABSENT;
    DsNcclReduceScatterFn fn = NULL;
    *(void **)(&fn) = dlsym(h, "ncclReduceScatter");
    if (!fn) return DS_ERR_ABSENT;
    /* ncclBfloat16 = 9, ncclSum = 0 */
    if (fn((const void *)(uintptr_t)send_buf, (void *)(uintptr_t)recv_buf,
           recv_count, 9, 0, nccl_comm, (void *)st) != 0) {
        return DS_ERR_DEVICE;
    }
    return DS_OK;
#else
    (void)nccl_comm; (void)send_buf; (void)recv_buf; (void)recv_count; (void)st;
    return DS_ERR_ABSENT;
#endif
}

static DsStatus dsg_nccl_all_reduce_max_i32(void *nccl_comm, DsGpuBuf inout_buf, DsGpuStream st) {
#if defined(__linux__) || defined(__APPLE__)
    if (!nccl_comm) return DS_ERR_ABSENT;
    void *h = ds_get_nccl_handle();
    if (!h) return DS_ERR_ABSENT;
    DsNcclAllReduceFn fn = NULL;
    *(void **)(&fn) = dlsym(h, "ncclAllReduce");
    if (!fn) return DS_ERR_ABSENT;
    /* ncclInt32 = 2, ncclMax = 2 */
    if (fn((const void *)(uintptr_t)inout_buf, (void *)(uintptr_t)inout_buf,
           1u, 2, 2, nccl_comm, (void *)st) != 0) {
        return DS_ERR_DEVICE;
    }
    return DS_OK;
#else
    (void)nccl_comm; (void)inout_buf; (void)st;
    return DS_ERR_ABSENT;
#endif
}

#define dsg_compile(img, len, mod_out, k_out) dsg_compile_named((img), (len), G_DSK_NAMES, DSK_COUNT, (mod_out), (k_out))
#define dsg_unload(mod, k_arr)                dsg_unload_count((mod), (k_arr), DSK_COUNT)

DsStatus ds_core_engine_open(
    const DsModelConfig *cfg,
    const DsModelWeights *weights,
    const void *kernel_image,
    size_t kernel_image_bytes,
    DsEngine **out_engine
);
void ds_core_engine_close(DsEngine *eng);
DsStatus ds_core_engine_prefill(
    DsEngine *eng,
    const int32_t *token_ids,
    int n_tokens,
    int enable_prompt_skip,
    float *out_last_logits
);

#define ds_engine_open    ds_core_engine_open
#define ds_engine_close   ds_core_engine_close
#define ds_engine_prefill ds_core_engine_prefill
#include "deepseek-gpu-core.h"
#undef ds_engine_open
#undef ds_engine_close
#undef ds_engine_prefill

/* ---- DeepSeek V4.1 PcGraphSharedOutput & PcBreakableGraph Prefill (#1270) ---- */

static DsCudaGraphSidecar *ds_cuda_find_sidecar(const DsEngine *eng) {
    if (!eng) return NULL;
    DsCudaGraphSidecar *found = NULL;
    pthread_mutex_lock(&g_ds_bg_mu);
    for (size_t i = 0; i < sizeof(g_ds_bg_slots) / sizeof(g_ds_bg_slots[0]); i++) {
        if (g_ds_bg_slots[i].eng == eng) {
            found = &g_ds_bg_slots[i];
            break;
        }
    }
    pthread_mutex_unlock(&g_ds_bg_mu);
    return found;
}

DsStatus ds_engine_open(const DsModelConfig *cfg,
                        const DsModelWeights *weights,
                        const void *kernel_image,
                        size_t kernel_image_bytes,
                        DsEngine **out_engine) {
    DsStatus st = ds_core_engine_open(cfg, weights, kernel_image, kernel_image_bytes, out_engine);
    if (st != DS_OK || !out_engine || !*out_engine) return st;
    DsEngine *eng = *out_engine;

    /* Reserve a free `g_ds_bg_slots` entry BEFORE binding `gso->buffer` or freeing `old_lg`/`old_ds`
       so sidecar-table exhaustion leaves dedicated buffers intact without GPU UAF or double-free (#1270). */
    size_t reserved_slot = (size_t)-1;
    pthread_mutex_lock(&g_ds_bg_mu);
    for (size_t i = 0; i < sizeof(g_ds_bg_slots) / sizeof(g_ds_bg_slots[0]); i++) {
        if (!g_ds_bg_slots[i].eng) {
            memset(&g_ds_bg_slots[i], 0, sizeof(g_ds_bg_slots[i]));
            g_ds_bg_slots[i].eng = eng;
            reserved_slot = i;
            break;
        }
    }
    pthread_mutex_unlock(&g_ds_bg_mu);
    if (reserved_slot == (size_t)-1) {
        return DS_OK;
    }

    PcGraphSharedOutput *gso = NULL;
    PcBuffer shared_base = 0;
    size_t max_rows = (size_t)DS_MAX_SPEC_TOK;
    size_t vocab    = (size_t)(eng->cfg.vocab > 0 ? eng->cfg.vocab : 1);
    size_t full_lg_bytes = max_rows * vocab * sizeof(float);
    size_t aligned_lg = ((full_lg_bytes > 0 ? full_lg_bytes : 16u) + 15u) & ~(size_t)15u;

    if ((eng->logits_buf || eng->dspark.base_logits_buf) &&
        pc_graph_shared_output_for_device(pc_device_ordinal(), max_rows, vocab, &gso) == PC_OK && gso) {
        shared_base = pc_graph_shared_output_base(gso);
        pthread_mutex_lock(&g_ds_bg_mu);
        g_ds_bg_slots[reserved_slot].gso                = gso;
        g_ds_bg_slots[reserved_slot].shared_logits_base = shared_base;
        pthread_mutex_unlock(&g_ds_bg_mu);

        int bound_any = 0;
        if (eng->logits_buf) {
            PcBuffer old_lg = eng->logits_buf;
            PcBuffer new_lg = 0;
            if (pc_graph_shared_output_bind_bucket(gso, "deepseek.verify_logits",
                                                   max_rows, vocab, &new_lg, NULL) == PC_OK && new_lg) {
                eng->logits_buf = new_lg;
                bound_any = 1;
                (void)pc_free(old_lg);
                if (eng->gpu_total_alloc_bytes >= aligned_lg) eng->gpu_total_alloc_bytes -= aligned_lg;
                for (int r = 1; r <= DS_MAX_SPEC_TOK; r++) {
                    char btag[PC_GSO_TAG_CAP];
                    snprintf(btag, sizeof(btag), "deepseek.stage_verify[%d]", r);
                    (void)pc_graph_shared_output_bind_bucket(gso, btag, (size_t)r, vocab, &eng->logits_buf, NULL);
                }
            }
        }
        if (eng->dspark.base_logits_buf) {
            PcBuffer old_ds = eng->dspark.base_logits_buf;
            PcBuffer new_ds = 0;
            size_t dspark_rows = (size_t)(eng->cfg.dspark_block_size > 0 && eng->cfg.dspark_block_size <= DS_MAX_SPEC_TOK
                                          ? eng->cfg.dspark_block_size : DS_MAX_SPEC_TOK);
            if (pc_graph_shared_output_bind_bucket(gso, "deepseek.dspark_draft_logits",
                                                   dspark_rows, vocab, &new_ds, NULL) == PC_OK && new_ds) {
                eng->dspark.base_logits_buf = new_ds;
                bound_any = 1;
                (void)pc_free(old_ds);
                if (eng->gpu_total_alloc_bytes >= aligned_lg) eng->gpu_total_alloc_bytes -= aligned_lg;
            }
        }
        if (bound_any) {
            eng->gpu_total_alloc_bytes += full_lg_bytes;
        } else {
            pthread_mutex_lock(&g_ds_bg_mu);
            g_ds_bg_slots[reserved_slot].gso                = NULL;
            g_ds_bg_slots[reserved_slot].shared_logits_base = 0;
            pthread_mutex_unlock(&g_ds_bg_mu);
            pc_graph_shared_output_release(gso);
            gso = NULL;
        }
    }

    PcBreakableGraph *bg = NULL;
    if (dsg_supports_graph_capture()) {
        PcBreakableConfig bg_cfg;
        pc_breakable_default_config(&bg_cfg);
        (void)pc_breakable_create(&bg_cfg, &bg);
    }

    pthread_mutex_lock(&g_ds_bg_mu);
    if (gso || bg) {
        g_ds_bg_slots[reserved_slot].prefill_bg = bg;
    } else {
        memset(&g_ds_bg_slots[reserved_slot], 0, sizeof(g_ds_bg_slots[reserved_slot]));
    }
    pthread_mutex_unlock(&g_ds_bg_mu);
    return DS_OK;
}

void ds_engine_close(DsEngine *eng) {
    if (!eng) return;
    PcBreakableGraph    *bg  = NULL;
    PcGraphSharedOutput *gso = NULL;
    pthread_mutex_lock(&g_ds_bg_mu);
    for (size_t i = 0; i < sizeof(g_ds_bg_slots) / sizeof(g_ds_bg_slots[0]); i++) {
        if (g_ds_bg_slots[i].eng == eng) {
            bg  = g_ds_bg_slots[i].prefill_bg;
            gso = g_ds_bg_slots[i].gso;
            g_ds_bg_slots[i].prefill_bg = NULL;
            break;
        }
    }
    pthread_mutex_unlock(&g_ds_bg_mu);

    if (bg) pc_breakable_destroy(bg);
    ds_core_engine_close(eng);

    pthread_mutex_lock(&g_ds_bg_mu);
    for (size_t i = 0; i < sizeof(g_ds_bg_slots) / sizeof(g_ds_bg_slots[0]); i++) {
        if (g_ds_bg_slots[i].eng == eng) {
            memset(&g_ds_bg_slots[i], 0, sizeof(g_ds_bg_slots[i]));
            break;
        }
    }
    pthread_mutex_unlock(&g_ds_bg_mu);
    if (gso) pc_graph_shared_output_release(gso);
}

typedef struct {
    DsEngine           *eng;
    DsCudaGraphSidecar *sc;
    int                 layer;
} DsPfBgAttnBreak;

static PcStatus ds_pf_bg_eager_attn(PcStream st, void *raw) {
    const DsPfBgAttnBreak *br = (const DsPfBgAttnBreak *)raw;
    DsEngine *eng = br->eng;
    const DsModelConfig *cfg = &eng->cfg;
    int l        = br->layer;
    int n_sub    = br->sc->cur_c_len;
    int pos_base = br->sc->cur_start_pos;
    DsGpuLayer *gl = &eng->layers[l];
    (void)st;

    if (pc_breakable_is_warming()) {
        size_t ob = (size_t)n_sub * (size_t)(cfg->q_heads * cfg->head_dim) * sizeof(float);
        return dsg_zero_buf(eng->attn_out_buf, ob, eng->stream) == DS_OK ? PC_OK : PC_DRIVER;
    }

    int ratio = cfg->ratios[l];
    {
        DsGpuBuf layer_rope_buf = (ratio > 0) ? eng->rope_comp_buf : eng->rope_win_buf;
        DsGpuArg args[12] = {
            dsg_arg_int(n_sub), dsg_arg_int(pos_base), dsg_arg_int(cfg->q_heads),
            dsg_arg_int(cfg->head_dim), dsg_arg_int(cfg->rope_dim),
            dsg_arg_view(layer_rope_buf, 0, (int64_t)cfg->max_seq * cfg->rope_dim),
            dsg_arg_view(eng->q_in_buf, 0, (int64_t)n_sub * cfg->q_heads * cfg->head_dim),
            dsg_arg_view(eng->kv_in_buf, 0, (int64_t)n_sub * cfg->head_dim),
            dsg_arg_view(eng->q_rot_buf, 0, (int64_t)n_sub * cfg->q_heads * cfg->head_dim),
            dsg_arg_view(eng->stage_data_buf, 0, (int64_t)n_sub * cfg->head_dim),
            dsg_arg_view(eng->stage_scales_buf, 0, (int64_t)n_sub * (cfg->head_dim / 32)),
            dsg_arg_view(eng->step_pos_buf, 0, 4)
        };
        int64_t rkv_items = (dsg_cuda_fast_tiling() && cfg->q_heads * cfg->head_dim >= 4096)
                          ? ((int64_t)n_sub * 8) : (int64_t)n_sub;
        if (dsg_launch(eng->stream, eng->kernels[DSK_ROPE_KV_STAGE], rkv_items,
                       G_DSK_THREADS[DSK_ROPE_KV_STAGE], args, 12) != DS_OK) return PC_DRIVER;
    }

    if (gl->is_kv_owner) {
        DsGpuKvOwner *ko = &eng->kv_owners[gl->kv_owner_slot];
        DsGpuArg args[20] = {
            dsg_arg_int(n_sub), dsg_arg_int(pos_base), dsg_arg_int(ratio),
            dsg_arg_int(cfg->head_dim), dsg_arg_int(cfg->rope_dim),
            dsg_arg_int(cfg->idx_dim), dsg_arg_int(ko->comp_cap),
            dsg_arg_view(eng->rope_comp_buf, 0, (int64_t)cfg->max_seq * cfg->rope_dim),
            dsg_arg_view(eng->ckv_in_buf, 0, (int64_t)n_sub * cfg->head_dim),
            dsg_arg_view(eng->cgate_in_buf, 0, (int64_t)n_sub * cfg->head_dim),
            dsg_arg_view(gl->comp_norm, 0, cfg->head_dim),
            dsg_arg_view(gl->idx_knorm, 0, cfg->idx_dim),
            dsg_arg_view(gl->idx_wk, 0, (int64_t)cfg->idx_dim * cfg->head_dim),
            dsg_arg_view(ko->old_kv, 0, cfg->head_dim),
            dsg_arg_view(ko->old_gate, 0, cfg->head_dim),
            dsg_arg_view(ko->comp_data, 0, (int64_t)ko->comp_cap * (cfg->head_dim / 2)),
            dsg_arg_view(ko->comp_scales, 0, (int64_t)ko->comp_cap * (cfg->head_dim / 16)),
            dsg_arg_view(ko->key_data, 0, (int64_t)ko->comp_cap * (cfg->idx_dim / 2)),
            dsg_arg_view(ko->key_scales, 0, (int64_t)ko->comp_cap * (cfg->idx_dim / 32)),
            dsg_arg_view(eng->step_pos_buf, 0, 4)
        };
        if (dsg_launch(eng->stream, eng->kernels[DSK_COMPRESSOR_POOL_CHUNK], n_sub,
                       G_DSK_THREADS[DSK_COMPRESSOR_POOL_CHUNK], args, 20) != DS_OK) return PC_DRIVER;
        if (ratio == 2) {
            DsGpuArg cargs[9] = {
                dsg_arg_int(n_sub), dsg_arg_int(pos_base), dsg_arg_int(ratio), dsg_arg_int(cfg->head_dim),
                dsg_arg_view(eng->ckv_in_buf, 0, (int64_t)n_sub * cfg->head_dim),
                dsg_arg_view(eng->cgate_in_buf, 0, (int64_t)n_sub * cfg->head_dim),
                dsg_arg_view(ko->old_kv, 0, cfg->head_dim),
                dsg_arg_view(ko->old_gate, 0, cfg->head_dim),
                dsg_arg_view(eng->step_pos_buf, 0, 4)
            };
            if (dsg_launch(eng->stream, eng->kernels[DSK_COMPRESSOR_SAVE_CARRY], 1,
                           G_DSK_THREADS[DSK_COMPRESSOR_SAVE_CARRY], cargs, 9) != DS_OK) return PC_DRIVER;
        }
    }

    int ko_idx = cfg->kv_owner_of_layer[l];
    DsGpuKvOwner *ko = (ratio > 0 && ko_idx >= 0) ? &eng->kv_owners[ko_idx] : &eng->kv_owners[0];
    DsGpuBuf picks_cur  = eng->picks_buf;
    DsGpuBuf counts_cur = eng->counts_buf;
    if (cfg->use_shared_idx_owners && ratio > 0) {
        int io_slot = cfg->index_owner_of_layer[l];
        if (io_slot >= 0 && io_slot < DS_INDEX_OWNERS) {
            picks_cur  = eng->idx_owners[io_slot].picks_buf;
            counts_cur = eng->idx_owners[io_slot].counts_buf;
        }
    }
    if (ratio > 0 && gl->has_indexer) {
        int prod_cand  = (l == cfg->candidate_source) ? 1 : 0;
        int use_cand   = (l >= cfg->candidate_source) ? 1 : 0;
        int64_t n_blks = (ko->comp_cap + cfg->block_size - 1) / cfg->block_size;
        DsGpuArg sargs[14] = {
            dsg_arg_int(n_sub), dsg_arg_int(pos_base), dsg_arg_int(ratio),
            dsg_arg_int(cfg->idx_heads), dsg_arg_int(cfg->idx_dim),
            dsg_arg_int(cfg->rope_dim), dsg_arg_int(ko->comp_cap),
            dsg_arg_view(eng->rope_comp_buf, 0, (int64_t)cfg->max_seq * cfg->rope_dim),
            dsg_arg_view(eng->iq_buf, 0, (int64_t)n_sub * cfg->idx_heads * cfg->idx_dim),
            dsg_arg_view(eng->iw_buf, 0, (int64_t)n_sub * cfg->idx_heads),
            dsg_arg_view(ko->key_data, 0, (int64_t)ko->comp_cap * (cfg->idx_dim / 2)),
            dsg_arg_view(ko->key_scales, 0, (int64_t)ko->comp_cap * (cfg->idx_dim / 32)),
            dsg_arg_view(eng->scores_buf, 0, (int64_t)n_sub * ko->comp_cap),
            dsg_arg_view(eng->step_pos_buf, 0, 4)
        };
        if (!g_ds_1271_disable_grouped_idx && n_sub >= 2 && cfg->idx_heads <= 32 &&
            cfg->idx_heads * cfg->idx_dim <= 4096 && (cfg->idx_dim & 31) == 0 && cfg->idx_dim <= 128) {
            int64_t n_grp = ((int64_t)n_sub + 7) / 8;
            int64_t chunks_per_grp = (n_grp <= 1) ? 128 : ((n_grp <= 2) ? 64 : 32);
            int64_t idx_items = dsg_cuda_fast_tiling() ? (n_grp * chunks_per_grp) : n_grp;
            if (dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SCORE_GROUPED], idx_items,
                           G_DSK_THREADS[DSK_INDEXER_SCORE_GROUPED], sargs, 14) != DS_OK) return PC_DRIVER;
        } else {
            int64_t idx_items = dsg_cuda_fast_tiling() ? ((int64_t)n_sub * 16) : (int64_t)n_sub;
            if (dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SCORE], idx_items,
                           G_DSK_THREADS[DSK_INDEXER_SCORE], sargs, 14) != DS_OK) return PC_DRIVER;
        }
        DsGpuArg kargs[16] = {
            dsg_arg_int(n_sub), dsg_arg_int(pos_base), dsg_arg_int(ratio),
            dsg_arg_int(prod_cand), dsg_arg_int(use_cand),
            dsg_arg_int(ko->comp_cap), dsg_arg_int(cfg->block_size),
            dsg_arg_int(cfg->keep_blocks), dsg_arg_int(cfg->topk),
            dsg_arg_view(eng->scores_buf, 0, (int64_t)n_sub * ko->comp_cap),
            dsg_arg_view(eng->cand_mask_buf, 0, (int64_t)n_sub * ko->comp_cap),
            dsg_arg_view(eng->block_work_buf, 0, (int64_t)n_sub * n_blks),
            dsg_arg_view(eng->heap_work_buf, 0, (int64_t)n_sub * 2048),
            dsg_arg_view(picks_cur, 0, (int64_t)n_sub * cfg->topk),
            dsg_arg_view(counts_cur, 0, n_sub),
            dsg_arg_view(eng->step_pos_buf, 0, 4)
        };
        if (dsg_launch(eng->stream, eng->kernels[DSK_INDEXER_SELECT], n_sub,
                       G_DSK_THREADS[DSK_INDEXER_SELECT], kargs, 16) != DS_OK) return PC_DRIVER;
    }

    {
        DsGpuBuf attn_rope_buf = (ratio > 0) ? eng->rope_comp_buf : eng->rope_win_buf;
        int max_attend = cfg->win_cap + cfg->topk;
        int64_t items  = (int64_t)n_sub * cfg->q_heads;
        DsGpuArg aargs[23] = {
            dsg_arg_int(n_sub), dsg_arg_int(pos_base), dsg_arg_int(ratio),
            dsg_arg_int(cfg->q_heads), dsg_arg_int(cfg->head_dim), dsg_arg_int(cfg->rope_dim),
            dsg_arg_int(cfg->win_cap), dsg_arg_int(max_attend), dsg_arg_int(cfg->topk),
            dsg_arg_view(attn_rope_buf, 0, (int64_t)cfg->max_seq * cfg->rope_dim),
            dsg_arg_view(eng->q_rot_buf, 0, items * cfg->head_dim),
            dsg_arg_view(gl->win_data, 0, (int64_t)cfg->win_cap * cfg->head_dim),
            dsg_arg_view(gl->win_scales, 0, (int64_t)cfg->win_cap * (cfg->head_dim / 32)),
            dsg_arg_view(eng->stage_data_buf, 0, (int64_t)n_sub * cfg->head_dim),
            dsg_arg_view(eng->stage_scales_buf, 0, (int64_t)n_sub * (cfg->head_dim / 32)),
            dsg_arg_view(ko->comp_data, 0, (int64_t)ko->comp_cap * (cfg->head_dim / 2)),
            dsg_arg_view(ko->comp_scales, 0, (int64_t)ko->comp_cap * (cfg->head_dim / 16)),
            dsg_arg_view(picks_cur, 0, (int64_t)n_sub * cfg->topk),
            dsg_arg_view(counts_cur, 0, n_sub),
            dsg_arg_view(gl->attn_sink, 0, cfg->q_heads),
            dsg_arg_view(eng->attn_scores_work_buf, 0, items * max_attend),
            dsg_arg_view(eng->attn_out_buf, 0, items * cfg->head_dim),
            dsg_arg_view(eng->step_pos_buf, 0, 4)
        };
        if (dsg_launch(eng->stream, eng->kernels[DSK_MLA_SPARSE_ATTEND_UNROT], items,
                       G_DSK_THREADS[DSK_MLA_SPARSE_ATTEND_UNROT], aargs, 23) != DS_OK) return PC_DRIVER;
    }

    int n_commit = n_sub < cfg->win_cap ? n_sub : cfg->win_cap;
    int commit_start = n_sub - n_commit;
    DsGpuArg rargs[10] = {
        dsg_arg_int(n_commit), dsg_arg_int(commit_start), dsg_arg_int(pos_base),
        dsg_arg_int(cfg->head_dim), dsg_arg_int(cfg->win_cap),
        dsg_arg_view(eng->stage_data_buf, 0, (int64_t)n_sub * cfg->head_dim),
        dsg_arg_view(eng->stage_scales_buf, 0, (int64_t)n_sub * (cfg->head_dim / 32)),
        dsg_arg_view(gl->win_data, 0, (int64_t)cfg->win_cap * cfg->head_dim),
        dsg_arg_view(gl->win_scales, 0, (int64_t)cfg->win_cap * (cfg->head_dim / 32)),
        dsg_arg_view(eng->step_pos_buf, 0, 4)
    };
    if (dsg_launch(eng->stream, eng->kernels[DSK_KV_COMMIT_RING], n_commit,
                   G_DSK_THREADS[DSK_KV_COMMIT_RING], rargs, 10) != DS_OK) return PC_DRIVER;
    return PC_OK;
}

static PcStatus ds_pf_bg_body(PcStream st, void *raw) {
    DsCudaGraphSidecar *sc = (DsCudaGraphSidecar *)raw;
    DsEngine *eng = sc->eng;
    const DsModelConfig *cfg = &eng->cfg;
    int c_len = sc->cur_c_len;
    int dim   = cfg->dim;
    int64_t x_cnt = (int64_t)c_len * 4 * dim;
    int64_t c_cnt = (int64_t)c_len * 4;
    (void)st;

    {
        DsGpuArg eargs[8] = {
            dsg_arg_int(c_len), dsg_arg_int(dim), dsg_arg_int(eng->embed.qtype),
            dsg_arg_view(eng->tok_ids_buf, 0, c_len),
            dsg_arg_view(eng->embed.w_buf, 0, eng->embed.w_u16_count),
            dsg_arg_view(eng->grids_buf, 0, 4384),
            dsg_arg_view(eng->x_hc_a, 0, x_cnt),
            dsg_arg_view(eng->carry_a, 0, c_cnt)
        };
        if (dsg_launch(eng->stream, eng->kernels[DSK_EMBED_HC_INIT], c_len,
                       G_DSK_THREADS[DSK_EMBED_HC_INIT], eargs, 8) != DS_OK) return PC_DRIVER;
    }

    for (int l = 0; l < cfg->layers; l++) {
        DsGpuLayer *gl = &eng->layers[l];
        int ratio = cfg->ratios[l];

        if (gl->has_engram) {
            size_t row_b    = (cfg->engram_qtype == DS_QT_Q6_K) ? 210u : 264u;
            size_t slot_off = ds_engram_slot_off(eng, l);
            int64_t total_rows = (int64_t)c_len * 24;
            DsGpuArg dargs[5] = {
                dsg_arg_int(total_rows), dsg_arg_int(cfg->engram_qtype),
                dsg_arg_view(eng->engram_pkt_buf, slot_off, (int64_t)((size_t)c_len * 24u * row_b)),
                dsg_arg_view(eng->grids_buf, 0, 4384),
                dsg_arg_view(eng->engram_rows_f32_buf, 0, total_rows * 256)
            };
            if (dsg_launch(eng->stream, eng->kernels[DSK_ENGRAM_DECODE_ROWS], total_rows,
                           G_DSK_THREADS[DSK_ENGRAM_DECODE_ROWS], dargs, 5) != DS_OK) return PC_DRIVER;
            if (ds_launch_matvec(eng, &gl->engram_wkv, 5 * dim, 6144, c_len,
                                 eng->engram_rows_f32_buf, 0, eng->engram_kv_buf, 0) != DS_OK) return PC_DRIVER;
            DsGpuArg gargs[5] = {
                dsg_arg_int(dim),
                dsg_arg_view(eng->engram_kv_buf, 0, (int64_t)c_len * 5 * dim),
                dsg_arg_view(gl->engram_q, 0, 4 * dim),
                dsg_arg_view(gl->engram_k, 0, 4 * dim),
                dsg_arg_view(eng->x_hc_a, 0, x_cnt)
            };
            if (dsg_launch(eng->stream, eng->kernels[DSK_ENGRAM_GATE_ADD], c_len,
                           G_DSK_THREADS[DSK_ENGRAM_GATE_ADD], gargs, 5) != DS_OK) return PC_DRIVER;
        }

        if (eng->dspark.active && l >= 37 && l <= 39) {
            DsGpuArg targs[5] = {
                dsg_arg_int(c_len), dsg_arg_int(dim), dsg_arg_int(l - 37),
                dsg_arg_view(eng->x_hc_a, 0, x_cnt),
                dsg_arg_view(eng->dspark.taps_bf16, 0, (int64_t)c_len * 3 * dim)
            };
            if (dsg_launch(eng->stream, eng->kernels[DSK_CAPTURE_DSPARK_TAP], c_len,
                           G_DSK_THREADS[DSK_CAPTURE_DSPARK_TAP], targs, 5) != DS_OK) return PC_DRIVER;
        }

        int attn_norm_q_ready = 0;
        if (eng->fused_k[0]) {
            attn_norm_q_ready = (ds_matrix_needs_act_fp8(gl->wq_a.qtype) || ds_matrix_needs_act_fp8(gl->wkv.qtype) ||
                                 ds_matrix_needs_act_fp8(gl->wq.qtype)) ? 1 : 0;
            DsGpuArg hargs[12] = {
                dsg_arg_int(dim), dsg_arg_int(attn_norm_q_ready),
                dsg_arg_view(eng->x_hc_a, 0, x_cnt), dsg_arg_view(eng->carry_a, 0, c_cnt),
                dsg_arg_view(gl->hc_attn_fn, 0, 24 * 4 * dim), dsg_arg_view(gl->hc_attn_scale, 0, 3),
                dsg_arg_view(gl->hc_attn_base, 0, 24), dsg_arg_view(eng->sub_buf, 0, (int64_t)c_len * dim),
                dsg_arg_view(eng->mix_buf, 0, (int64_t)c_len * 24), dsg_arg_view(gl->attn_norm, 0, dim),
                dsg_arg_view(eng->norm_buf, 0, (int64_t)c_len * dim), dsg_arg_view(eng->norm_q_buf, 0, (int64_t)c_len * dim)
            };
            if (c_len <= 8 && dim >= 512 && (dim & 15) == 0) {
                hargs[0] = dsg_arg_int(((int64_t)c_len << 16) | dim);
                hargs[1] = dsg_arg_int(2);
                if (dsg_launch(eng->stream, eng->fused_k[0], 128, 256, hargs, 12) != DS_OK) return PC_DRIVER;
                hargs[0] = dsg_arg_int(dim);
                hargs[1] = dsg_arg_int(4 | attn_norm_q_ready);
            }
            if (dsg_launch(eng->stream, eng->fused_k[0], c_len, 256, hargs, 12) != DS_OK) return PC_DRIVER;
        } else {
            DsGpuArg hargs[8] = {
                dsg_arg_int(dim), dsg_arg_view(eng->x_hc_a, 0, x_cnt), dsg_arg_view(eng->carry_a, 0, c_cnt),
                dsg_arg_view(gl->hc_attn_fn, 0, 24 * 4 * dim), dsg_arg_view(gl->hc_attn_scale, 0, 3),
                dsg_arg_view(gl->hc_attn_base, 0, 24), dsg_arg_view(eng->sub_buf, 0, (int64_t)c_len * dim),
                dsg_arg_view(eng->mix_buf, 0, (int64_t)c_len * 24)
            };
            if (dsg_launch(eng->stream, eng->kernels[DSK_HC_PREPARE], c_len,
                           G_DSK_THREADS[DSK_HC_PREPARE], hargs, 8) != DS_OK) return PC_DRIVER;
            DsGpuArg nargs[4] = {
                dsg_arg_int(dim), dsg_arg_view(eng->sub_buf, 0, (int64_t)c_len * dim),
                dsg_arg_view(gl->attn_norm, 0, dim), dsg_arg_view(eng->norm_buf, 0, (int64_t)c_len * dim)
            };
            if (dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], c_len,
                           G_DSK_THREADS[DSK_RMSNORM_BF16], nargs, 4) != DS_OK) return PC_DRIVER;
        }

        int qrn_q_ready = 0;
        if (cfg->q_lora_rank > 0 && cfg->has_kv_norm && eng->fused_k[2] && eng->fused_k[3]) {
            DsGpuBuf x_wqa = (attn_norm_q_ready && ds_matrix_needs_act_fp8(gl->wq_a.qtype)) ? eng->norm_q_buf : eng->norm_buf;
            DsGpuBuf x_wkv = (attn_norm_q_ready && ds_matrix_needs_act_fp8(gl->wkv.qtype)) ? eng->norm_q_buf : eng->norm_buf;
            if (ds_launch_multi_matvec2(eng, &gl->wq_a, cfg->q_lora_rank, x_wqa, eng->q_lora_buf,
                                        &gl->wkv, cfg->head_dim, x_wkv, eng->ckv_in_buf, dim, c_len) != DS_OK) return PC_DRIVER;
            qrn_q_ready = ds_matrix_needs_act_fp8(gl->wq_b.qtype) ? 1 : 0;
            DsGpuArg qka[10] = {
                dsg_arg_int(cfg->q_lora_rank), dsg_arg_int(cfg->head_dim), dsg_arg_int(qrn_q_ready),
                dsg_arg_view(eng->q_lora_buf, 0, (int64_t)c_len * cfg->q_lora_rank),
                dsg_arg_view(gl->q_norm, 0, cfg->q_lora_rank),
                dsg_arg_view(eng->q_lora_norm_buf, 0, (int64_t)c_len * cfg->q_lora_rank),
                dsg_arg_view(eng->act_q_buf, 0, (int64_t)c_len * cfg->q_lora_rank),
                dsg_arg_view(eng->ckv_in_buf, 0, (int64_t)c_len * cfg->head_dim),
                dsg_arg_view(gl->kv_norm, 0, cfg->head_dim),
                dsg_arg_view(eng->kv_in_buf, 0, (int64_t)c_len * cfg->head_dim)
            };
            if (dsg_launch(eng->stream, eng->fused_k[2], c_len, 256, qka, 10) != DS_OK) return PC_DRIVER;
            if (ds_launch_matvec_ex(eng, &gl->wq_b, cfg->q_heads * cfg->head_dim, cfg->q_lora_rank, c_len,
                                    eng->q_lora_norm_buf, 0, eng->q_in_buf, 0, qrn_q_ready) != DS_OK) return PC_DRIVER;
        } else {
            if (cfg->q_lora_rank > 0) {
                if (ds_launch_matvec(eng, &gl->wq_a, cfg->q_lora_rank, dim, c_len, eng->norm_buf, 0, eng->q_lora_buf, 0) != DS_OK) return PC_DRIVER;
                DsGpuArg qn[4] = {
                    dsg_arg_int(cfg->q_lora_rank), dsg_arg_view(eng->q_lora_buf, 0, (int64_t)c_len * cfg->q_lora_rank),
                    dsg_arg_view(gl->q_norm, 0, cfg->q_lora_rank), dsg_arg_view(eng->q_lora_norm_buf, 0, (int64_t)c_len * cfg->q_lora_rank)
                };
                if (dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], c_len,
                               G_DSK_THREADS[DSK_RMSNORM_BF16], qn, 4) != DS_OK) return PC_DRIVER;
                if (ds_launch_matvec(eng, &gl->wq_b, cfg->q_heads * cfg->head_dim, cfg->q_lora_rank, c_len,
                                     eng->q_lora_norm_buf, 0, eng->q_in_buf, 0) != DS_OK) return PC_DRIVER;
            } else {
                if (ds_launch_matvec(eng, &gl->wq, cfg->q_heads * cfg->head_dim, dim, c_len, eng->norm_buf, 0, eng->q_in_buf, 0) != DS_OK) return PC_DRIVER;
            }
            if (cfg->has_kv_norm) {
                if (ds_launch_matvec(eng, &gl->wkv, cfg->head_dim, dim, c_len, eng->norm_buf, 0, eng->ckv_in_buf, 0) != DS_OK) return PC_DRIVER;
                DsGpuArg kvn[4] = {
                    dsg_arg_int(cfg->head_dim), dsg_arg_view(eng->ckv_in_buf, 0, (int64_t)c_len * cfg->head_dim),
                    dsg_arg_view(gl->kv_norm, 0, cfg->head_dim), dsg_arg_view(eng->kv_in_buf, 0, (int64_t)c_len * cfg->head_dim)
                };
                if (dsg_launch(eng->stream, eng->kernels[DSK_RMSNORM_BF16], c_len,
                               G_DSK_THREADS[DSK_RMSNORM_BF16], kvn, 4) != DS_OK) return PC_DRIVER;
            } else {
                if (ds_launch_matvec(eng, &gl->wkv, cfg->head_dim, dim, c_len, eng->norm_buf, 0, eng->kv_in_buf, 0) != DS_OK) return PC_DRIVER;
            }
        }

        if (gl->is_kv_owner) {
            if (ratio == 2 && eng->fused_k[3]) {
                DsGpuBuf x_ckv = (attn_norm_q_ready && ds_matrix_needs_act_fp8(gl->comp_wkv.qtype)) ? eng->norm_q_buf : eng->norm_buf;
                DsGpuBuf x_cgt = (attn_norm_q_ready && ds_matrix_needs_act_fp8(gl->comp_wgate.qtype)) ? eng->norm_q_buf : eng->norm_buf;
                if (ds_launch_multi_matvec2(eng, &gl->comp_wkv, cfg->head_dim, x_ckv, eng->ckv_in_buf,
                                            &gl->comp_wgate, cfg->head_dim, x_cgt, eng->cgate_in_buf, dim, c_len) != DS_OK) return PC_DRIVER;
            } else {
                if (ds_launch_matvec(eng, &gl->comp_wkv, cfg->head_dim, dim, c_len, eng->norm_buf, 0, eng->ckv_in_buf, 0) != DS_OK) return PC_DRIVER;
                if (ratio == 2) {
                    if (ds_launch_matvec_ex(eng, &gl->comp_wgate, cfg->head_dim, dim, c_len, eng->norm_buf, 0, eng->cgate_in_buf, 0,
                                            ds_matrix_needs_act_fp8(gl->comp_wkv.qtype)) != DS_OK) return PC_DRIVER;
                }
            }
        }

        if (ratio > 0 && gl->has_indexer) {
            DsGpuBuf iwq_in = cfg->idx_uses_qrn ? eng->q_lora_norm_buf : eng->norm_buf;
            int iwq_cols    = cfg->idx_uses_qrn ? cfg->q_lora_rank : dim;
            if (ds_launch_matvec_ex(eng, &gl->idx_wq, cfg->idx_heads * cfg->idx_dim, iwq_cols, c_len, iwq_in, 0, eng->iq_buf, 0,
                                    cfg->idx_uses_qrn ? qrn_q_ready : 0) != DS_OK) return PC_DRIVER;
            if (ds_launch_matvec(eng, &gl->idx_ww, cfg->idx_heads, dim, c_len, eng->norm_buf, 0, eng->iw_buf, 0) != DS_OK) return PC_DRIVER;
        }

        DsPfBgAttnBreak abr = { eng, sc, l };
        PcStatus bst = pc_breakable_eager(eng->stream, ds_pf_bg_eager_attn, &abr, sizeof(abr));
        if (bst != PC_OK) return bst;

        if (cfg->o_groups > 0) {
            int g_dim = (cfg->q_heads * cfg->head_dim) / cfg->o_groups;
            int o_mid = cfg->o_groups * cfg->o_lora_rank;
            if (ds_launch_grouped_wo_a_ex(eng, &gl->wo_a, cfg->o_groups, cfg->o_lora_rank, g_dim, c_len,
                                          eng->attn_out_buf, eng->wo_mid_buf, 0) != DS_OK) return PC_DRIVER;
            if (ds_launch_matvec(eng, &gl->wo_b, dim, o_mid, c_len, eng->wo_mid_buf, 0, eng->branch_buf, 0) != DS_OK) return PC_DRIVER;
        } else {
            if (ds_launch_matvec(eng, &gl->wo, dim, cfg->q_heads * cfg->head_dim, c_len, eng->attn_out_buf, 0, eng->branch_buf, 0) != DS_OK) return PC_DRIVER;
        }

        eng->ffn_prep_done = 0;
        if (eng->fused_k[1]) {
            int want_fq = (ds_matrix_needs_act_fp8(gl->shared_w1.qtype) ||
                           (gl->has_moe && ds_matrix_needs_act_fp8(gl->qtype_routed_gu))) ? 1 : 0;
            DsGpuArg fpa[15] = {
                dsg_arg_int(dim), dsg_arg_int(want_fq),
                dsg_arg_view(eng->x_hc_a, 0, x_cnt), dsg_arg_view(eng->branch_buf, 0, (int64_t)c_len * dim),
                dsg_arg_view(eng->mix_buf, 0, (int64_t)c_len * 24), dsg_arg_view(eng->carry_b, 0, c_cnt),
                dsg_arg_view(eng->x_hc_b, 0, x_cnt), dsg_arg_view(gl->hc_ffn_fn, 0, 24 * 4 * dim),
                dsg_arg_view(gl->hc_ffn_scale, 0, 3), dsg_arg_view(gl->hc_ffn_base, 0, 24),
                dsg_arg_view(eng->sub_buf, 0, (int64_t)c_len * dim), dsg_arg_view(eng->mix_buf, 0, (int64_t)c_len * 24),
                dsg_arg_view(gl->ffn_norm, 0, dim), dsg_arg_view(eng->norm_buf, 0, (int64_t)c_len * dim),
                dsg_arg_view(eng->norm_q_buf, 0, (int64_t)c_len * dim)
            };
            if (eng->fused_k[0] && c_len <= 8 && dim >= 512 && (dim & 15) == 0) {
                fpa[1] = dsg_arg_int(2);
                if (dsg_launch(eng->stream, eng->fused_k[1], (int64_t)c_len * ((dim + 255) / 256), 256, fpa, 15) != DS_OK) return PC_DRIVER;
                DsGpuArg ha[12] = {
                    dsg_arg_int(((int64_t)c_len << 16) | dim), dsg_arg_int(2),
                    dsg_arg_view(eng->x_hc_b, 0, x_cnt), dsg_arg_view(eng->carry_b, 0, c_cnt),
                    dsg_arg_view(gl->hc_ffn_fn, 0, 24 * 4 * dim), dsg_arg_view(gl->hc_ffn_scale, 0, 3),
                    dsg_arg_view(gl->hc_ffn_base, 0, 24), dsg_arg_view(eng->sub_buf, 0, (int64_t)c_len * dim),
                    dsg_arg_view(eng->mix_buf, 0, (int64_t)c_len * 24), dsg_arg_view(gl->ffn_norm, 0, dim),
                    dsg_arg_view(eng->norm_buf, 0, (int64_t)c_len * dim), dsg_arg_view(eng->norm_q_buf, 0, (int64_t)c_len * dim)
                };
                if (dsg_launch(eng->stream, eng->fused_k[0], 128, 256, ha, 12) != DS_OK) return PC_DRIVER;
                ha[0] = dsg_arg_int(dim);
                ha[1] = dsg_arg_int(4 | want_fq);
                if (dsg_launch(eng->stream, eng->fused_k[0], c_len, 256, ha, 12) != DS_OK) return PC_DRIVER;
            } else {
                if (dsg_launch(eng->stream, eng->fused_k[1], c_len, 256, fpa, 15) != DS_OK) return PC_DRIVER;
            }
            eng->ffn_prep_done = 1;
        } else {
            DsGpuArg fargs[6] = {
                dsg_arg_int(dim), dsg_arg_view(eng->x_hc_a, 0, x_cnt),
                dsg_arg_view(eng->branch_buf, 0, (int64_t)c_len * dim),
                dsg_arg_view(eng->mix_buf, 0, (int64_t)c_len * 24),
                dsg_arg_view(eng->carry_b, 0, c_cnt), dsg_arg_view(eng->x_hc_b, 0, x_cnt)
            };
            if (dsg_launch(eng->stream, eng->kernels[DSK_HC_FINISH], c_len,
                           G_DSK_THREADS[DSK_HC_FINISH], fargs, 6) != DS_OK) return PC_DRIVER;
        }

        if (ds_run_ffn_sublayer(eng, gl, l, 0, c_len, eng->x_hc_b, eng->carry_b,
                                eng->x_hc_a, eng->carry_a, NULL, NULL) != DS_OK) return PC_DRIVER;
    }
    return PC_OK;
}

DsStatus ds_engine_prefill(DsEngine *eng,
                           const int32_t *token_ids,
                           int n_tokens,
                           int enable_prompt_skip,
                           float *out_last_logits) {
    if (!eng || !token_ids || n_tokens < 1 || !out_last_logits) {
        return ds_core_engine_prefill(eng, token_ids, n_tokens, enable_prompt_skip, out_last_logits);
    }
    const DsModelConfig *cfg = &eng->cfg;
    const char *no_pf_g = getenv("DS_NO_PREFILL_GRAPH");
    DsCudaGraphSidecar *sc = ds_cuda_find_sidecar(eng);

    int engram_cnt = 0, any_tp_ep = 0;
    for (int l = 0; l < cfg->layers; l++) {
        if (eng->layers[l].tp_ep_active) any_tp_ep = 1;
        if (eng->layers[l].has_engram) engram_cnt++;
    }
    int skip_would_activate = 0;
    if (enable_prompt_skip && eng->seq_len == 0) {
        coax_t_DvConfig dv_cfg;
        memset(&dv_cfg, 0, sizeof(dv_cfg));
        dv_cfg.layers = cfg->layers;
        dv_cfg.window = cfg->win_cap;
        for (int k = 0; k < DS_KV_OWNERS; k++) dv_cfg.kv_sources.e[k] = cfg->kv_sources[k];
        dv_cfg.candidate_source = cfg->candidate_source;
        for (int k = 0; k < cfg->layers; k++) dv_cfg.ratios.e[k] = cfg->ratios[k];
        coax_t_DqSkipPlan sp = dq_prompt_skip_plan(dv_cfg, n_tokens, cfg->max_chunk);
        if (sp.status == COAX_DqStatus_ok && sp.skip_active) skip_would_activate = 1;
    }

    int can_bg = (sc && sc->prefill_bg && dsg_supports_graph_capture() &&
                  !(no_pf_g && no_pf_g[0] && strcmp(no_pf_g, "0") != 0) &&
                  eng->all_layers_vram && !any_tp_ep && !skip_would_activate &&
                  cfg->role != DS_ROLE_PREFILL_L20 && cfg->role != DS_ROLE_PP_STAGE &&
                  eng->has_embed && eng->has_readout &&
                  eng->layer_start == 0 && eng->layer_end == cfg->layers &&
                  engram_cnt <= 4 && n_tokens >= 8) ? 1 : 0;
    if (!can_bg) {
        return ds_core_engine_prefill(eng, token_ids, n_tokens, enable_prompt_skip, out_last_logits);
    }

    if (eng->seq_len + n_tokens > cfg->max_seq) {
        ds_set_err("sequence length %d + %d exceeds max_seq %d", eng->seq_len, n_tokens, cfg->max_seq);
        return DS_ERR_ARG;
    }
    for (int i = 0; i < n_tokens; i++) {
        if (token_ids[i] < 0 || token_ids[i] >= cfg->vocab) {
            ds_set_err("token_id[%d]=%d out of vocab [0..%d)", i, (int)token_ids[i], cfg->vocab);
            return DS_ERR_ARG;
        }
    }
    eng->stats.last_prompt_skip_active = 0;
    eng->stats.last_tail_start         = 0;

    int c_off_tok      = 0;
    int last_chunk_len = 1;
    while (c_off_tok < n_tokens) {
        int c_len     = n_tokens - c_off_tok;
        int start_pos = eng->seq_len;
        if (c_len > cfg->max_chunk) c_len = cfg->max_chunk;
        last_chunk_len = c_len;
        if (c_off_tok > 0 && eng->pin_engram_pkt) {
            if (dsg_sync(eng->stream) != DS_OK) return DS_ERR_DEVICE;
        }

        if (dsg_upload(eng->tok_ids_buf, 0, token_ids + c_off_tok,
                       (size_t)c_len * sizeof(int32_t), eng->stream) != DS_OK) {
            return DS_ERR_DEVICE;
        }
        for (int l = 0; l < cfg->layers; l++) {
            if (eng->layers[l].has_engram) {
                DsStatus est = ds_upload_engram_packet_for_layer(
                    eng, l, token_ids + c_off_tok, start_pos,
                    (c_off_tok > 0 && start_pos == c_off_tok) ? token_ids : NULL, 0, c_len);
                eng->layers[l].override_engram_rows24 = NULL;
                if (est != DS_OK) return est;
            }
        }

        sc->cur_c_len     = c_len;
        sc->cur_start_pos = start_pos;
        int64_t bg_key[2] = { (int64_t)c_len, (int64_t)cfg->layers };
        uint64_t hits_before = eng->stats.hot_cache_hits;
        if (pc_breakable_run(sc->prefill_bg, eng->stream, bg_key, 2, 1, ds_pf_bg_body, sc) != PC_OK) {
            return ds_core_engine_prefill(eng, token_ids + c_off_tok, n_tokens - c_off_tok, 0, out_last_logits);
        }
        /* Normalize hot_cache_hits in case warmup incremented it during capture. */
        eng->stats.hot_cache_hits = hits_before + (uint64_t)eng->moe_layers_count * (uint64_t)(c_len * cfg->top_k);
        eng->stats.executed_layer_tokens += (uint64_t)cfg->layers * (uint64_t)c_len;

        if (eng->dspark.active) {
            int is_final = (c_off_tok + c_len >= n_tokens) ? 1 : 0;
            DsStatus dst = ds_dspark_seed_taps_span(eng, start_pos, c_len, is_final);
            if (dst != DS_OK) return dst;
        }
        ds_advance_engram_history(eng, token_ids + c_off_tok, c_len);
        c_off_tok += c_len;
    }

    if (cfg->use_shared_idx_owners && !getenv("DS_NO_PREFILL_PROMOTE")) {
        ds_promote_hot_slots_now(eng);
    }
    eng->stats.prefill_tokens_total += (uint64_t)n_tokens;
    return ds_readout_slot(eng, last_chunk_len - 1, eng->x_hc_a, eng->carry_a, out_last_logits);
}

size_t ds_gpu_vram_free_bytes(void) {
    PcDeviceInfo info;
    size_t free_b = 0, total_b = 0;
    if (pc_open(&info) != PC_OK) return 0u;
    if (pc_memory(&free_b, &total_b) != PC_OK) return 0u;
    return free_b;
}

/* Online DSpark speculative cost calibration using device %globaltimer under CC
   (avoiding unreliable cuEventElapsedTime timestamps and host bounce-buffer jitter). */
DsStatus ds_cuda_calibrate_spec_cost(DsEngine *eng, int32_t seed_tok, float conf_threshold,
                                     double *out_draft_ms, double *out_verify_ms) {
    if (!eng || !out_draft_ms || !out_verify_ms) return DS_ERR_ARG;
    *out_draft_ms  = 0.0;
    *out_verify_ms = 0.0;
    if (!eng->dspark.active) return DS_OK;

    int32_t draft_ids[5] = {0};
    float   draft_conf[5] = {0};
    int     draft_k = 0;
    int32_t emitted[8] = {0};
    int     n_emitted = 0;

    if (pc_is_confidential_compute()) {
        PcBuffer gt_buf = 0;
        if (pc_alloc(4u * sizeof(uint64_t), &gt_buf) != PC_OK) return DS_ERR_MEMORY;
        uint64_t stamps[4] = {0, 0, 0, 0};
        DsStatus st = DS_OK;
        if (pc_record_globaltimer(gt_buf, 0, eng->stream) != PC_OK) st = DS_ERR_DEVICE;
        if (st == DS_OK) st = ds_engine_dspark_draft(eng, seed_tok, conf_threshold, draft_ids, draft_conf, &draft_k);
        if (st == DS_OK && pc_record_globaltimer(gt_buf, 1, eng->stream) != PC_OK) st = DS_ERR_DEVICE;
        if (st == DS_OK && pc_record_globaltimer(gt_buf, 2, eng->stream) != PC_OK) st = DS_ERR_DEVICE;
        if (st == DS_OK) st = ds_engine_speculative_step(eng, seed_tok, draft_ids, draft_k > 0 ? draft_k : 1, emitted, &n_emitted, NULL);
        if (st == DS_OK && pc_record_globaltimer(gt_buf, 3, eng->stream) != PC_OK) st = DS_ERR_DEVICE;
        if (st == DS_OK) {
            pthread_mutex_lock(&g_ds_cc_mu);
            PcAsyncD2HWorker *w = g_ds_cc_worker;
            pthread_mutex_unlock(&g_ds_cc_mu);
            PcStatus rs = w ? pc_cc_worker_d2h_sync(w, eng->stream, stamps, gt_buf, sizeof(stamps))
                            : pc_download(stamps, gt_buf, sizeof(stamps), eng->stream);
            if (rs != PC_OK || (!w && pc_sync_stream(eng->stream) != PC_OK)) st = DS_ERR_DEVICE;
        }
        (void)pc_free(gt_buf);
        if (st != DS_OK) return st;
        *out_draft_ms  = (stamps[1] > stamps[0]) ? ((double)(stamps[1] - stamps[0]) * 1e-6) : 0.0;
        *out_verify_ms = (stamps[3] > stamps[2]) ? ((double)(stamps[3] - stamps[2]) * 1e-6) : 0.0;
        return DS_OK;
    }

    PcEvent ev0 = NULL, ev1 = NULL, ev2 = NULL, ev3 = NULL;
    if (pc_event(&ev0) != PC_OK || pc_event(&ev1) != PC_OK ||
        pc_event(&ev2) != PC_OK || pc_event(&ev3) != PC_OK) {
        if (ev0) pc_destroy_event(ev0);
        if (ev1) pc_destroy_event(ev1);
        if (ev2) pc_destroy_event(ev2);
        if (ev3) pc_destroy_event(ev3);
        return DS_ERR_DEVICE;
    }
    DsStatus st = DS_OK;
    (void)pc_record(ev0, eng->stream);
    st = ds_engine_dspark_draft(eng, seed_tok, conf_threshold, draft_ids, draft_conf, &draft_k);
    if (st == DS_OK) (void)pc_record(ev1, eng->stream);
    if (st == DS_OK) (void)pc_record(ev2, eng->stream);
    if (st == DS_OK) st = ds_engine_speculative_step(eng, seed_tok, draft_ids, draft_k > 0 ? draft_k : 1, emitted, &n_emitted, NULL);
    if (st == DS_OK) (void)pc_record(ev3, eng->stream);
    if (st == DS_OK && pc_sync_stream(eng->stream) == PC_OK) {
        double s_d = 0.0, s_v = 0.0;
        if (pc_event_seconds(ev0, ev1, &s_d) == PC_OK) *out_draft_ms = s_d * 1e3;
        if (pc_event_seconds(ev2, ev3, &s_v) == PC_OK) *out_verify_ms = s_v * 1e3;
    }
    pc_destroy_event(ev0);
    pc_destroy_event(ev1);
    pc_destroy_event(ev2);
    pc_destroy_event(ev3);
    return st;
}

static int dsg_find_device_warp_moe(int want_rpp, DsGpuKernel *out_k, DsGpuBuf *out_scratch) {
    int dev = pc_device_ordinal();
    int found = 0;
    pthread_mutex_lock(&g_ds_warp_moe_mu);
    for (int pass = 0; pass < 2 && !found; pass++) {
        for (size_t i = 0; i < DS_CUDA_WARP_MOE_SLOTS; i++) {
            DsWarpMoeSlot *sl = &g_ds_warp_moe_slots[i];
            if (!sl->mod) continue;
            if (pass == 0 && dev >= 0 && sl->device_ordinal != dev) continue;
            if (want_rpp) {
                if (!sl->k_rpp) continue;
                if (!sl->rpp_scratch) {
                    DsGpuBuf lazy_scr = 0;
                    if (pc_alloc(262144u, &lazy_scr) == PC_OK && lazy_scr) {
                        sl->rpp_scratch = lazy_scr;
                        __atomic_add_fetch(&g_ds_warp_moe_epoch, 1u, __ATOMIC_RELEASE);
                    }
                }
                if (!sl->rpp_scratch) continue;
                *out_k = sl->k_rpp;
                if (out_scratch) *out_scratch = sl->rpp_scratch;
                found = 1;
                break;
            } else {
                if (!sl->k_fin_wpt) continue;
                *out_k = sl->k_fin_wpt;
                found = 1;
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_ds_warp_moe_mu);
    return found;
}

DsStatus ds_cuda_route_permute_prepare(
    DsGpuStream st, int numel, int num_experts, int top_k,
    PcBuffer d_ids, PcBuffer d_table, int table_size,
    PcBuffer d_weights, PcBuffer d_scaled, float scale,
    PcBuffer d_offsets, PcBuffer d_src2dst
);
DsStatus ds_cuda_moe_finalize_warp_per_token(
    DsGpuStream st, int num_tokens, int hidden_dim, int hidden_dim_padded,
    int top_k, int max_permuted_rows,
    PcBuffer d_expanded_to_permuted, PcBuffer d_expert_weights,
    PcBuffer d_in_f32, PcBuffer d_shared_f32, PcBuffer d_out_f32
);
DsStatus ds_cuda_verify_multi_engine_warp_moe(
    const DsEngine *eng_ref, DsEngine *const *eng_ranks, int n_ranks,
    uint64_t *out_ref_rpp, uint64_t *out_ref_fin
);
DsStatus ds_cuda_verify_post_close_and_bg_cap(
    const DsEngine *eng_ref, uint64_t prev_ref_rpp, uint64_t prev_ref_fin,
    const DsModelConfig *cfg, const DsModelWeights *weights,
    const void *kernel_image, size_t kernel_image_bytes
);

DsStatus ds_cuda_route_permute_prepare(
    DsGpuStream st, int numel, int num_experts, int top_k,
    PcBuffer d_ids, PcBuffer d_table, int table_size,
    PcBuffer d_weights, PcBuffer d_scaled, float scale,
    PcBuffer d_offsets, PcBuffer d_src2dst
) {
    DsGpuKernel k_rpp = NULL;
    DsGpuBuf rpp_scratch = 0;
    if (!dsg_find_device_warp_moe(1, &k_rpp, &rpp_scratch)) return DS_ERR_COMPILE;
    if (numel <= 0 || numel > 4096 || num_experts <= 0 || num_experts > 510) return DS_ERR_ARG;
    int has_table = (d_table != 0 && table_size > 0) ? 1 : 0;
    int has_wts   = (d_weights != 0 && d_scaled != 0) ? 1 : 0;
    int chunks    = (numel + 31) >> 5;
    int tot_cb    = chunks * (num_experts + 2);
    DsGpuArg rargs[17] = {
        dsg_arg_int(numel), dsg_arg_int(num_experts), dsg_arg_int(top_k > 0 ? top_k : 1),
        dsg_arg_int(has_table), dsg_arg_int(has_table ? table_size : 0),
        dsg_arg_int(has_wts), dsg_arg_int(0), dsg_arg_f32(scale),
        dsg_arg_view(d_ids, 0, numel),
        dsg_arg_view(has_table ? d_table : d_ids, 0, has_table ? table_size : 1),
        dsg_arg_view(has_wts ? d_weights : d_ids, 0, has_wts ? numel : 1),
        dsg_arg_view(rpp_scratch, 0, tot_cb),
        dsg_arg_view(d_offsets, 0, num_experts + 1),
        dsg_arg_view(d_src2dst, 0, numel),
        dsg_arg_view(has_wts ? d_scaled : d_src2dst, 0, numel),
        dsg_arg_view(d_src2dst, 0, numel),
        dsg_arg_view(d_src2dst, 0, numel)
    };
    return dsg_launch_raw(st, k_rpp, 1, 1024, rargs, 17);
}

DsStatus ds_cuda_moe_finalize_warp_per_token(
    DsGpuStream st, int num_tokens, int hidden_dim, int hidden_dim_padded,
    int top_k, int max_permuted_rows,
    PcBuffer d_expanded_to_permuted, PcBuffer d_expert_weights,
    PcBuffer d_in_f32, PcBuffer d_shared_f32, PcBuffer d_out_f32
) {
    DsGpuKernel k_fin_wpt = NULL;
    if (!dsg_find_device_warp_moe(0, &k_fin_wpt, NULL)) return DS_ERR_COMPILE;
    if (num_tokens <= 0 || hidden_dim <= 0 || (hidden_dim & 3) != 0 || (hidden_dim_padded & 3) != 0 || top_k < 0 || top_k > 32) {
        return DS_ERR_ARG;
    }
    int nslices = dsg_calc_finalize_slices(num_tokens, hidden_dim);
    int64_t fin_items = (((int64_t)num_tokens + 7) >> 3) * (int64_t)nslices;
    int has_wts = (d_expert_weights != 0) ? 1 : 0;
    int has_sh  = (d_shared_f32 != 0) ? 1 : 0;
    int64_t in_cnt = (max_permuted_rows > 0) ? ((int64_t)max_permuted_rows * hidden_dim_padded) : 4;
    DsGpuArg fargs[13] = {
        dsg_arg_int(num_tokens), dsg_arg_int(hidden_dim), dsg_arg_int(hidden_dim_padded),
        dsg_arg_int(top_k), dsg_arg_int(nslices),
        dsg_arg_int(has_wts), dsg_arg_int(has_sh), dsg_arg_int(max_permuted_rows),
        dsg_arg_view(d_expanded_to_permuted, 0, (int64_t)num_tokens * (top_k > 0 ? top_k : 1)),
        dsg_arg_view(has_wts ? d_expert_weights : d_out_f32, 0, has_wts ? ((int64_t)num_tokens * top_k) : 1),
        dsg_arg_view(d_in_f32, 0, in_cnt),
        dsg_arg_view(has_sh ? d_shared_f32 : d_out_f32, 0, has_sh ? ((int64_t)num_tokens * hidden_dim) : 1),
        dsg_arg_view(d_out_f32, 0, (int64_t)num_tokens * hidden_dim)
    };
    return dsg_launch_raw(st, k_fin_wpt, fin_items, 256, fargs, 13);
}

DsStatus ds_cuda_verify_multi_engine_warp_moe(
    const DsEngine *eng_ref, DsEngine *const *eng_ranks, int n_ranks,
    uint64_t *out_ref_rpp, uint64_t *out_ref_fin
) {
    if (!eng_ref || !eng_ref->module || !eng_ranks || n_ranks < 1 || n_ranks > 16) return DS_ERR_ARG;
    int wm_on = dsg_warp_moe_enabled();
    DsGpuBuf seen_scr[17];
    int n_seen = 0;

    pthread_mutex_lock(&g_ds_warp_moe_mu);
    const DsWarpMoeSlot *ref_sl = NULL;
    for (size_t i = 0; i < DS_CUDA_WARP_MOE_SLOTS; i++) {
        if (g_ds_warp_moe_slots[i].mod == eng_ref->module) {
            ref_sl = &g_ds_warp_moe_slots[i];
            break;
        }
    }
    if (!ref_sl || !ref_sl->k_rpp || !ref_sl->k_fin_wpt || !ref_sl->rpp_scratch) {
        pthread_mutex_unlock(&g_ds_warp_moe_mu);
        ds_set_err("eng_ref missing active per-module warp MoE slot");
        return DS_ERR_ADMIT;
    }
    uint64_t ref_rpp = __atomic_load_n(&ref_sl->rpp_launches, __ATOMIC_RELAXED);
    uint64_t ref_fin = __atomic_load_n(&ref_sl->fin_wpt_launches, __ATOMIC_RELAXED);
    if (wm_on && (ref_rpp < 2u || ref_fin < 2u)) {
        pthread_mutex_unlock(&g_ds_warp_moe_mu);
        ds_set_err("eng_ref warp MoE launches clobbered (rpp=%llu fin=%llu)",
                   (unsigned long long)ref_rpp, (unsigned long long)ref_fin);
        return DS_ERR_ADMIT;
    }
    seen_scr[n_seen++] = ref_sl->rpp_scratch;

    for (int r = 0; r < n_ranks; r++) {
        if (!eng_ranks[r] || !eng_ranks[r]->module || eng_ranks[r]->module == eng_ref->module) {
            pthread_mutex_unlock(&g_ds_warp_moe_mu);
            ds_set_err("rank %d missing distinct DsGpuModule", r);
            return DS_ERR_ADMIT;
        }
        const DsWarpMoeSlot *rk_sl = NULL;
        for (size_t i = 0; i < DS_CUDA_WARP_MOE_SLOTS; i++) {
            if (g_ds_warp_moe_slots[i].mod == eng_ranks[r]->module) {
                rk_sl = &g_ds_warp_moe_slots[i];
                break;
            }
        }
        if (!rk_sl || !rk_sl->k_rpp || !rk_sl->k_fin_wpt || !rk_sl->rpp_scratch) {
            pthread_mutex_unlock(&g_ds_warp_moe_mu);
            ds_set_err("rank %d missing active per-module warp MoE slot", r);
            return DS_ERR_ADMIT;
        }
        for (int p = 0; p < n_seen; p++) {
            if (seen_scr[p] == rk_sl->rpp_scratch) {
                pthread_mutex_unlock(&g_ds_warp_moe_mu);
                ds_set_err("rank %d shares rpp_scratch with sibling engine %d", r, p);
                return DS_ERR_ADMIT;
            }
        }
        seen_scr[n_seen++] = rk_sl->rpp_scratch;
        uint64_t rk_rpp = __atomic_load_n(&rk_sl->rpp_launches, __ATOMIC_RELAXED);
        uint64_t rk_fin = __atomic_load_n(&rk_sl->fin_wpt_launches, __ATOMIC_RELAXED);
        if (wm_on && (rk_rpp < 1u || rk_fin < 2u)) {
            pthread_mutex_unlock(&g_ds_warp_moe_mu);
            ds_set_err("rank %d warp MoE launches clobbered (rpp=%llu fin=%llu)",
                       r, (unsigned long long)rk_rpp, (unsigned long long)rk_fin);
            return DS_ERR_ADMIT;
        }
    }
    pthread_mutex_unlock(&g_ds_warp_moe_mu);

    if (out_ref_rpp) *out_ref_rpp = ref_rpp;
    if (out_ref_fin) *out_ref_fin = ref_fin;
    return DS_OK;
}

DsStatus ds_cuda_verify_post_close_and_bg_cap(
    const DsEngine *eng_ref, uint64_t prev_ref_rpp, uint64_t prev_ref_fin,
    const DsModelConfig *cfg, const DsModelWeights *weights,
    const void *kernel_image, size_t kernel_image_bytes
) {
    if (!eng_ref || !eng_ref->module || !cfg || !weights || !kernel_image) return DS_ERR_ARG;
    int wm_on = dsg_warp_moe_enabled();

    /* 1. Verify closing sibling engines left ONLY `eng_ref`'s warp-MoE slot live & incrementing. */
    pthread_mutex_lock(&g_ds_warp_moe_mu);
    size_t active_wm = 0;
    const DsWarpMoeSlot *ref_sl = NULL;
    for (size_t i = 0; i < DS_CUDA_WARP_MOE_SLOTS; i++) {
        if (g_ds_warp_moe_slots[i].mod) {
            active_wm++;
            if (g_ds_warp_moe_slots[i].mod == eng_ref->module) ref_sl = &g_ds_warp_moe_slots[i];
        }
    }
    uint64_t post_rpp = ref_sl ? __atomic_load_n(&ref_sl->rpp_launches, __ATOMIC_RELAXED) : 0u;
    uint64_t post_fin = ref_sl ? __atomic_load_n(&ref_sl->fin_wpt_launches, __ATOMIC_RELAXED) : 0u;
    int ref_ok = (active_wm == 1u && ref_sl != NULL && ref_sl->rpp_scratch != 0 &&
                  (!wm_on || (post_rpp == prev_ref_rpp + 1u && post_fin == prev_ref_fin + 1u))) ? 1 : 0;
    pthread_mutex_unlock(&g_ds_warp_moe_mu);
    if (!ref_ok) {
        ds_set_err("post-close warp MoE check failed (active=%zu rpp=%llu->%llu fin=%llu->%llu)",
                   active_wm, (unsigned long long)prev_ref_rpp, (unsigned long long)post_rpp,
                   (unsigned long long)prev_ref_fin, (unsigned long long)post_fin);
        return DS_ERR_ADMIT;
    }

    /* 2. Verify `ds_engine_open` + readout + `ds_engine_close` under full `g_ds_bg_slots` capacity (#1270). */
    enum { BG_CAP = sizeof(g_ds_bg_slots) / sizeof(g_ds_bg_slots[0]) };
    uint8_t sentinel_mask[BG_CAP];
    memset(sentinel_mask, 0, sizeof(sentinel_mask));
    pthread_mutex_lock(&g_ds_bg_mu);
    for (size_t i = 0; i < BG_CAP; i++) {
        if (!g_ds_bg_slots[i].eng) {
            g_ds_bg_slots[i].eng = (DsEngine *)(uintptr_t)(0x100u + i);
            sentinel_mask[i] = 1u;
        }
    }
    pthread_mutex_unlock(&g_ds_bg_mu);

    DsEngine *eng_ovf = NULL;
    DsStatus ost = ds_engine_open(cfg, weights, kernel_image, kernel_image_bytes, &eng_ovf);
    if (ost == DS_OK && eng_ovf) {
        if (!eng_ovf->logits_buf || ds_cuda_is_shared_logits_buf(eng_ovf->logits_buf)) {
            ds_set_err("overflow DsEngine bound shared logits without sidecar slot");
            ost = DS_ERR_ADMIT;
        } else {
            float *lg_out = (float *)calloc((size_t)(cfg->vocab > 0 ? cfg->vocab : 1), sizeof(float));
            int32_t toks[2] = { 1, 2 };
            if (!lg_out) {
                ost = DS_ERR_MEMORY;
            } else {
                ost = ds_engine_prefill(eng_ovf, toks, 2, 0, lg_out);
                if (ost == DS_OK && (lg_out[0] != lg_out[0])) {
                    ds_set_err("overflow DsEngine readout produced NaN");
                    ost = DS_ERR_ADMIT;
                }
                free(lg_out);
            }
        }
        ds_engine_close(eng_ovf);
    }

    pthread_mutex_lock(&g_ds_bg_mu);
    for (size_t i = 0; i < BG_CAP; i++) {
        if (sentinel_mask[i]) {
            memset(&g_ds_bg_slots[i], 0, sizeof(g_ds_bg_slots[i]));
        }
    }
    pthread_mutex_unlock(&g_ds_bg_mu);
    return ost;
}

DsStatus ds_cuda_multigpu_ring_parity_and_bench(const void *kernel_image, size_t kernel_image_bytes, int run_bench);

#if defined(__linux__)
typedef struct {
    char internal[128];
} DsNcclUniqueId;

typedef struct {
    void *cuda_lib;
    void *cudart_lib;
    void *nccl_lib;
    int (*cuInit)(unsigned);
    int (*cuDeviceGetCount)(int *);
    int (*cuDeviceGet)(int *, int);
    int (*cuDeviceGetName)(char *, int, int);
    int (*cuDeviceGetAttribute)(int *, int, int);
    int (*cuDevicePrimaryCtxRetain)(void **, int);
    int (*cuDevicePrimaryCtxRelease)(int);
    int (*cuCtxSetCurrent)(void *);
    int (*cuDeviceCanAccessPeer)(int *, int, int);
    int (*cuCtxEnablePeerAccess)(void *, unsigned);
    int (*cuMemAlloc)(uint64_t *, size_t);
    int (*cuMemFree)(uint64_t);
    int (*cuMemcpyHtoDAsync)(uint64_t, const void *, size_t, void *);
    int (*cuMemcpyDtoHAsync)(void *, uint64_t, size_t, void *);
    int (*cuStreamCreate)(void **, unsigned);
    int (*cuStreamSynchronize)(void *);
    int (*cuStreamDestroy)(void *);
    int (*cuStreamWaitEvent)(void *, void *, unsigned);
    int (*cuEventCreate)(void **, unsigned);
    int (*cuEventRecord)(void *, void *);
    int (*cuEventDestroy)(void *);
    int (*cuModuleLoadDataEx)(void **, const void *, unsigned, void *, void **);
    int (*cuModuleUnload)(void *);
    int (*cuModuleGetFunction)(void **, void *, const char *);
    int (*cuLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
    int (*cudaSetDevice)(int);
    int (*ncclGetVersion)(int *);
    int (*ncclGetUniqueId)(DsNcclUniqueId *);
    int (*ncclGroupStart)(void);
    int (*ncclGroupEnd)(void);
    int (*ncclCommInitRank)(void **, int, DsNcclUniqueId, int);
    int (*ncclCommDestroy)(void *);
    int (*ncclReduceScatter)(const void *, void *, size_t, int, int, void *, void *);
    int (*ncclAllReduce)(const void *, void *, size_t, int, int, void *, void *);
    const char *(*ncclGetErrorString)(int);
} DsMgpuSyms;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int             target;
    int             arrived;
    int             epoch;
} DsMgpuBarrier;

static void ds_mgpu_barrier_init(DsMgpuBarrier *b, int target) {
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
    b->target  = target;
    b->arrived = 0;
    b->epoch   = 0;
}

static void ds_mgpu_barrier_destroy(DsMgpuBarrier *b) {
    pthread_cond_destroy(&b->cv);
    pthread_mutex_destroy(&b->mu);
}

static void ds_mgpu_barrier_wait(DsMgpuBarrier *b) {
    pthread_mutex_lock(&b->mu);
    int ep = b->epoch;
    if (++b->arrived >= b->target) {
        b->arrived = 0;
        b->epoch++;
        pthread_cond_broadcast(&b->cv);
    } else {
        while (b->epoch == ep) {
            pthread_cond_wait(&b->cv, &b->mu);
        }
    }
    pthread_mutex_unlock(&b->mu);
}

static uint32_t ds_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t ds_rd_u64_le(const uint8_t *p) {
    return (uint64_t)ds_rd_u32_le(p) | ((uint64_t)ds_rd_u32_le(p + 4) << 32);
}

static const void *ds_ptxb_pick_slice(const uint8_t *img, size_t len, int dev_sm, int *out_is_cubin) {
    if (!img || len < PC_PTXB_HEADER_LEN || memcmp(img, PC_PTXB_MAGIC, PC_PTXB_MAGIC_LEN) != 0) return NULL;
    uint32_t count = ds_rd_u32_le(img + 8);
    if (count == 0 || count > PC_PTXB_MAX_COUNT || len < PC_PTXB_HEADER_LEN + (size_t)count * PC_PTXB_ENTRY_LEN) return NULL;
    const void *best_ptx = NULL;
    uint32_t best_ptx_sm = 0;
    for (uint32_t i = 0; i < count; i++) {
        const uint8_t *e = img + PC_PTXB_HEADER_LEN + (size_t)i * PC_PTXB_ENTRY_LEN;
        uint32_t sm    = ds_rd_u32_le(e + 0);
        uint32_t flags = ds_rd_u32_le(e + 4);
        uint64_t off   = ds_rd_u64_le(e + 8);
        uint64_t blen  = ds_rd_u64_le(e + 16);
        if (off > len || blen > len - off) continue;
        if (flags == PC_PTXB_FLAG_CUBIN && sm == (uint32_t)dev_sm) {
            if (out_is_cubin) *out_is_cubin = 1;
            return img + off;
        }
        if (flags == PC_PTXB_FLAG_PTX && sm <= (uint32_t)dev_sm && sm >= best_ptx_sm && off + blen < len) {
            best_ptx    = img + off;
            best_ptx_sm = sm;
        }
    }
    if (out_is_cubin) *out_is_cubin = 0;
    return best_ptx;
}

static int ds_load_mgpu_syms(DsMgpuSyms *s) {
    memset(s, 0, sizeof(*s));
    const char *cu_paths[] = { "libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/run/opengl-driver/lib/libcuda.so.1" };
    for (size_t i = 0; i < sizeof(cu_paths) / sizeof(cu_paths[0]) && !s->cuda_lib; i++) {
        s->cuda_lib = dlopen(cu_paths[i], RTLD_NOW | RTLD_LOCAL);
    }
    if (!s->cuda_lib) return 0;
    const char *rt_paths[] = { "libcudart.so.12", "/usr/local/cuda/lib64/libcudart.so.12", "libcudart.so" };
    for (size_t i = 0; i < sizeof(rt_paths) / sizeof(rt_paths[0]) && !s->cudart_lib; i++) {
        s->cudart_lib = dlopen(rt_paths[i], RTLD_LAZY | RTLD_LOCAL);
    }
    if (s->cudart_lib) *(void **)(&s->cudaSetDevice) = dlsym(s->cudart_lib, "cudaSetDevice");

    #define DS_LD_CU(field, name) do { \
        *(void **)(&s->field) = dlsym(s->cuda_lib, name); \
        if (!s->field) return 0; \
    } while (0)
    DS_LD_CU(cuInit,                 "cuInit");
    DS_LD_CU(cuDeviceGetCount,       "cuDeviceGetCount");
    DS_LD_CU(cuDeviceGet,            "cuDeviceGet");
    DS_LD_CU(cuDeviceGetName,        "cuDeviceGetName");
    DS_LD_CU(cuDeviceGetAttribute,   "cuDeviceGetAttribute");
    DS_LD_CU(cuDevicePrimaryCtxRetain,"cuDevicePrimaryCtxRetain");
    *(void **)(&s->cuDevicePrimaryCtxRelease) = dlsym(s->cuda_lib, "cuDevicePrimaryCtxRelease_v2");
    if (!s->cuDevicePrimaryCtxRelease) *(void **)(&s->cuDevicePrimaryCtxRelease) = dlsym(s->cuda_lib, "cuDevicePrimaryCtxRelease");
    if (!s->cuDevicePrimaryCtxRelease) return 0;
    DS_LD_CU(cuCtxSetCurrent,        "cuCtxSetCurrent");
    DS_LD_CU(cuDeviceCanAccessPeer,  "cuDeviceCanAccessPeer");
    DS_LD_CU(cuCtxEnablePeerAccess,  "cuCtxEnablePeerAccess");
    DS_LD_CU(cuMemAlloc,             "cuMemAlloc_v2");
    DS_LD_CU(cuMemFree,              "cuMemFree_v2");
    DS_LD_CU(cuMemcpyHtoDAsync,      "cuMemcpyHtoDAsync_v2");
    DS_LD_CU(cuMemcpyDtoHAsync,      "cuMemcpyDtoHAsync_v2");
    DS_LD_CU(cuStreamCreate,         "cuStreamCreate");
    DS_LD_CU(cuStreamSynchronize,    "cuStreamSynchronize");
    DS_LD_CU(cuStreamDestroy,        "cuStreamDestroy_v2");
    DS_LD_CU(cuStreamWaitEvent,      "cuStreamWaitEvent");
    DS_LD_CU(cuEventCreate,          "cuEventCreate");
    DS_LD_CU(cuEventRecord,          "cuEventRecord");
    DS_LD_CU(cuEventDestroy,         "cuEventDestroy_v2");
    DS_LD_CU(cuModuleLoadDataEx,     "cuModuleLoadDataEx");
    DS_LD_CU(cuModuleUnload,         "cuModuleUnload");
    DS_LD_CU(cuModuleGetFunction,    "cuModuleGetFunction");
    DS_LD_CU(cuLaunchKernel,         "cuLaunchKernel");
    #undef DS_LD_CU

    s->nccl_lib = ds_get_nccl_handle();
    if (!s->nccl_lib) return 1; /* CUDA loaded; caller checks nccl_lib */
    *(void **)(&s->ncclGetVersion)     = dlsym(s->nccl_lib, "ncclGetVersion");
    *(void **)(&s->ncclGetUniqueId)    = dlsym(s->nccl_lib, "ncclGetUniqueId");
    *(void **)(&s->ncclGroupStart)     = dlsym(s->nccl_lib, "ncclGroupStart");
    *(void **)(&s->ncclGroupEnd)       = dlsym(s->nccl_lib, "ncclGroupEnd");
    *(void **)(&s->ncclCommInitRank)   = dlsym(s->nccl_lib, "ncclCommInitRank");
    *(void **)(&s->ncclCommDestroy)    = dlsym(s->nccl_lib, "ncclCommDestroy");
    *(void **)(&s->ncclReduceScatter)  = dlsym(s->nccl_lib, "ncclReduceScatter");
    *(void **)(&s->ncclAllReduce)      = dlsym(s->nccl_lib, "ncclAllReduce");
    *(void **)(&s->ncclGetErrorString) = dlsym(s->nccl_lib, "ncclGetErrorString");
    if (!s->ncclGetUniqueId || !s->ncclGroupStart || !s->ncclGroupEnd ||
        !s->ncclCommInitRank || !s->ncclCommDestroy || !s->ncclReduceScatter || !s->ncclAllReduce) {
        s->nccl_lib = NULL;
    }
    return 1;
}

typedef struct {
    const DsMgpuSyms *syms;
    DsMgpuBarrier    *bar;
    int               W;
    int               max_slot;
    int               cols;
    int               probe_mode; /* 0: exact ring, 1: FP32/1-row mismatch, 2: rank-(W-1) max_slot mismatch */
    int               cycle_idx;  /* 0..5 directed K_4 cycle selector when W==4 */
    void             *ctx[8];
    void             *stream[8];
    void             *k_ring[8];
    void             *comm[8];
    uint64_t          d_send[8];
    uint64_t          d_recv_custom[8];
    uint64_t          d_recv_nccl[8];
    uint64_t          d_peer_ptrs[8];
    uint64_t          d_ar_i32[8];
} DsMgpuWorld;

typedef struct {
    DsMgpuWorld       *w;
    int                rank;
    DsStatus           st;
    DsRingParityResult res;
} DsMgpuRankTask;

static int64_t ds_encode_ring_step_mode(int W, int rank, int cycle_idx, int force_fp32) {
    if (force_fp32) return 0;
    if (W != 4 || cycle_idx <= 0 || cycle_idx >= 6) return 1;
    static const int k4_cycles[6][4] = {
        { 0, 1, 2, 3 },
        { 0, 1, 3, 2 },
        { 0, 2, 1, 3 },
        { 0, 2, 3, 1 },
        { 0, 3, 1, 2 },
        { 0, 3, 2, 1 }
    };
    const int *cyc = k4_cycles[cycle_idx];
    int pos = 0;
    for (int i = 0; i < 4; i++) {
        if (cyc[i] == rank) { pos = i; break; }
    }
    uint64_t nib = 0ULL;
    for (int s = 0; s < 4; s++) {
        uint64_t peer = (uint64_t)cyc[(pos + 1 + s) & 3];
        nib |= (peer & 15ULL) << (8 + 4 * s);
    }
    return (int64_t)(2ULL | nib);
}

static int ds_mgpu_launch_ring_kernel(
    const DsMgpuSyms *syms, void *k_fn, void *stream,
    int rank, int W, size_t recv_el, int64_t step_mode,
    uint64_t d_peer_ptrs, uint64_t d_dst
) {
    int64_t items = (int64_t)((recv_el + 2047u) / 2048u);
    if (items < 1) items = 1;
    if (items > 128) items = 128;
    int64_t a_items = items;
    int64_t a_nel   = (int64_t)recv_el;
    int64_t a_rank  = (int64_t)rank;
    int64_t a_w     = (int64_t)W;
    int64_t a_mode  = step_mode;
    struct { uint64_t data; int64_t count; } v_ptrs = { d_peer_ptrs, (int64_t)((size_t)W * sizeof(uint64_t)) };
    struct { uint64_t data; int64_t count; } v_dst  = { d_dst, (int64_t)recv_el };
    void *params[7] = { &a_items, &a_nel, &a_rank, &a_w, &a_mode, &v_ptrs, &v_dst };
    return syms->cuLaunchKernel(k_fn, (unsigned)items, 1u, 1u, 256u, 1u, 1u, 0u, stream, params, NULL);
}

static int ds_mgpu_custom_ring_cb(
    void *vctx, int rank, int world_size, int rows, int cols,
    const uint16_t *send_bf16, uint16_t *recv_bf16
) {
    DsMgpuRankTask *t = (DsMgpuRankTask *)vctx;
    DsMgpuWorld *w = t->w;
    const DsMgpuSyms *s = w->syms;
    size_t send_b  = (size_t)world_size * (size_t)rows * (size_t)cols * sizeof(uint16_t);
    size_t recv_el = (size_t)rows * (size_t)cols;
    if (s->cuCtxSetCurrent(w->ctx[rank]) != 0) return -1;
    if (s->cudaSetDevice) (void)s->cudaSetDevice(rank);
    if (s->cuMemcpyHtoDAsync(w->d_send[rank], send_bf16, send_b, w->stream[rank]) != 0 ||
        s->cuStreamSynchronize(w->stream[rank]) != 0) return -1;
    ds_mgpu_barrier_wait(w->bar);

    int force_fp32 = (w->probe_mode == 1 && world_size >= 4) ? 1 : 0;
    int64_t step_mode = ds_encode_ring_step_mode(world_size, rank, w->cycle_idx, force_fp32);
    if (ds_mgpu_launch_ring_kernel(s, w->k_ring[rank], w->stream[rank], rank, world_size,
                                   recv_el, step_mode, w->d_peer_ptrs[rank], w->d_recv_custom[rank]) != 0 ||
        s->cuMemcpyDtoHAsync(recv_bf16, w->d_recv_custom[rank], recv_el * sizeof(uint16_t), w->stream[rank]) != 0 ||
        s->cuStreamSynchronize(w->stream[rank]) != 0) {
        ds_mgpu_barrier_wait(w->bar);
        return -1;
    }
    ds_mgpu_barrier_wait(w->bar);

    if (w->probe_mode == 1 && world_size < 4 && rank == (world_size - 1)) {
        recv_bf16[0] ^= 1u; /* 1-ULP fault on W=2 (where 2-summand addition is associative) */
    } else if (w->probe_mode == 2 && rank == (world_size - 1) && rows == w->max_slot) {
        recv_bf16[recv_el - 1u] ^= 1u; /* single-rank max_slot-only 1-ULP fault */
    }
    return 0;
}

static int ds_mgpu_nccl_rs_cb(
    void *vctx, int rank, int world_size, int rows, int cols,
    const uint16_t *send_bf16, uint16_t *recv_bf16
) {
    DsMgpuRankTask *t = (DsMgpuRankTask *)vctx;
    DsMgpuWorld *w = t->w;
    const DsMgpuSyms *s = w->syms;
    size_t send_b  = (size_t)world_size * (size_t)rows * (size_t)cols * sizeof(uint16_t);
    size_t recv_el = (size_t)rows * (size_t)cols;
    if (s->cuCtxSetCurrent(w->ctx[rank]) != 0) return -1;
    if (s->cudaSetDevice) (void)s->cudaSetDevice(rank);
    if (s->cuMemcpyHtoDAsync(w->d_send[rank], send_bf16, send_b, w->stream[rank]) != 0 ||
        s->ncclReduceScatter((const void *)(uintptr_t)w->d_send[rank],
                             (void *)(uintptr_t)w->d_recv_nccl[rank],
                             recv_el, 9 /* ncclBfloat16 */, 0 /* ncclSum */,
                             w->comm[rank], w->stream[rank]) != 0 ||
        s->cuMemcpyDtoHAsync(recv_bf16, w->d_recv_nccl[rank], recv_el * sizeof(uint16_t), w->stream[rank]) != 0 ||
        s->cuStreamSynchronize(w->stream[rank]) != 0) {
        return -1;
    }
    return 0;
}

static int ds_mgpu_allreduce_max_cb(void *vctx, int rank, int world_size, int local_val, int *out_max) {
    (void)world_size;
    DsMgpuRankTask *t = (DsMgpuRankTask *)vctx;
    DsMgpuWorld *w = t->w;
    const DsMgpuSyms *s = w->syms;
    int32_t v = (int32_t)local_val;
    if (s->cuCtxSetCurrent(w->ctx[rank]) != 0) return -1;
    if (s->cudaSetDevice) (void)s->cudaSetDevice(rank);
    if (s->cuMemcpyHtoDAsync(w->d_ar_i32[rank], &v, sizeof(v), w->stream[rank]) != 0 ||
        s->ncclAllReduce((const void *)(uintptr_t)w->d_ar_i32[rank],
                         (void *)(uintptr_t)w->d_ar_i32[rank],
                         1u, 2 /* ncclInt32 */, 2 /* ncclMax */,
                         w->comm[rank], w->stream[rank]) != 0 ||
        s->cuMemcpyDtoHAsync(&v, w->d_ar_i32[rank], sizeof(v), w->stream[rank]) != 0 ||
        s->cuStreamSynchronize(w->stream[rank]) != 0) {
        return -1;
    }
    *out_max = (int)v;
    return 0;
}

static void *ds_mgpu_rank_worker(void *arg) {
    DsMgpuRankTask *t = (DsMgpuRankTask *)arg;
    DsMgpuWorld *w = t->w;
    if (w->syms->cuCtxSetCurrent(w->ctx[t->rank]) != 0) {
        t->st = DS_ERR_DEVICE;
        return NULL;
    }
    if (w->syms->cudaSetDevice) (void)w->syms->cudaSetDevice(t->rank);
    t->st = ds_verify_ring_reduce_scatter_parity(
        t->rank, w->W, w->max_slot, w->cols, 0, t,
        ds_mgpu_custom_ring_cb, ds_mgpu_nccl_rs_cb, ds_mgpu_allreduce_max_cb, &t->res
    );
    return NULL;
}

static DsStatus ds_run_mgpu_probe_once(DsMgpuWorld *w, DsRingParityResult out_res[8]) {
    DsMgpuRankTask tasks[8];
    pthread_t th[8];
    memset(tasks, 0, sizeof(tasks));
    for (int r = 0; r < w->W; r++) {
        tasks[r].w    = w;
        tasks[r].rank = r;
        tasks[r].st   = DS_ERR_DEVICE;
        if (pthread_create(&th[r], NULL, ds_mgpu_rank_worker, &tasks[r]) != 0) {
            for (int k = 0; k < r; k++) (void)pthread_join(th[k], NULL);
            return DS_ERR_DEVICE;
        }
    }
    DsStatus first_err = DS_OK;
    for (int r = 0; r < w->W; r++) {
        (void)pthread_join(th[r], NULL);
        if (tasks[r].st != DS_OK && first_err == DS_OK) first_err = tasks[r].st;
        out_res[r] = tasks[r].res;
    }
    return first_err;
}

static DsStatus ds_cuda_run_mgpu_world(
    const DsMgpuSyms *s, const uint8_t *kern_img, size_t kern_len,
    int W, int nccl_ver, int run_bench
) {
    const int cols = 5120;
    const int max_bench_rows = 64;
    int dev[8] = {0};
    void *ctx[8] = {0};
    int ctx_retained[8] = {0};
    void *mod[8] = {0};
    void *ev_ready[8] = {0};
    void *ev_done[8] = {0};
    DsMgpuWorld world;
    DsMgpuBarrier bar;
    memset(&world, 0, sizeof(world));
    world.syms = s;
    world.bar  = &bar;
    world.W    = W;
    world.cols = cols;
    ds_mgpu_barrier_init(&bar, W);

    DsStatus rc = DS_OK;
    int p2p_all = 1;
    char gpu0_name[128] = {0};
    int maj0 = 0, min0 = 0;

    for (int r = 0; r < W; r++) {
        if (s->cuDeviceGet(&dev[r], r) != 0 ||
            s->cuDevicePrimaryCtxRetain(&ctx[r], dev[r]) != 0) {
            ds_set_err("cuDevicePrimaryCtxRetain(gpu=%d) failed", r);
            rc = DS_ERR_DEVICE;
            goto cleanup;
        }
        ctx_retained[r] = 1;
        world.ctx[r] = ctx[r];
        if (r == 0) {
            (void)s->cuDeviceGetName(gpu0_name, (int)sizeof(gpu0_name), dev[0]);
            (void)s->cuDeviceGetAttribute(&maj0, PC_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev[0]);
            (void)s->cuDeviceGetAttribute(&min0, PC_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev[0]);
        }
    }

    for (int r = 0; r < W; r++) {
        if (s->cuCtxSetCurrent(ctx[r]) != 0) { rc = DS_ERR_DEVICE; goto cleanup; }
        for (int p = 0; p < W; p++) {
            if (r == p) continue;
            int can = 0;
            if (s->cuDeviceCanAccessPeer(&can, dev[r], dev[p]) != 0 || !can) {
                p2p_all = 0;
            } else {
                int prc = s->cuCtxEnablePeerAccess(ctx[p], 0u);
                if (prc != 0 && prc != 704 /* CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED */) {
                    p2p_all = 0;
                }
            }
        }
    }
    if (!p2p_all) {
        ds_set_err("NVLink/PCIe P2P access unavailable across W=%d CUDA GPUs", W);
        rc = DS_ERR_ADMIT;
        goto cleanup;
    }

    {
        DsNcclUniqueId uid;
        memset(&uid, 0, sizeof(uid));
        if (s->ncclGetUniqueId(&uid) != 0 || s->ncclGroupStart() != 0) {
            ds_set_err("ncclGetUniqueId/ncclGroupStart failed");
            rc = DS_ERR_DEVICE;
            goto cleanup;
        }
        for (int r = 0; r < W; r++) {
            (void)s->cuCtxSetCurrent(ctx[r]);
            if (s->cudaSetDevice) (void)s->cudaSetDevice(r);
            if (s->ncclCommInitRank(&world.comm[r], W, uid, r) != 0) {
                rc = DS_ERR_DEVICE;
            }
        }
        if (s->ncclGroupEnd() != 0 || rc != DS_OK) {
            ds_set_err("ncclCommInitRank(W=%d) failed", W);
            rc = DS_ERR_DEVICE;
            goto cleanup;
        }
    }

    {
        size_t send_cap_b = (size_t)W * (size_t)max_bench_rows * (size_t)cols * sizeof(uint16_t);
        size_t recv_cap_b = (size_t)max_bench_rows * (size_t)cols * sizeof(uint16_t);
        for (int r = 0; r < W; r++) {
            int maj = 0, min = 0, is_cubin = 0;
            (void)s->cuCtxSetCurrent(ctx[r]);
            if (s->cudaSetDevice) (void)s->cudaSetDevice(r);
            (void)s->cuDeviceGetAttribute(&maj, PC_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev[r]);
            (void)s->cuDeviceGetAttribute(&min, PC_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev[r]);
            const void *slice = ds_ptxb_pick_slice(kern_img, kern_len, maj * 10 + min, &is_cubin);
            if (!slice ||
                s->cuModuleLoadDataEx(&mod[r], slice, 0u, NULL, NULL) != 0 ||
                s->cuModuleGetFunction(&world.k_ring[r], mod[r], "ds_cuda_ring_reduce_scatter_bf16") != 0 ||
                s->cuStreamCreate(&world.stream[r], 0u) != 0 ||
                s->cuEventCreate(&ev_ready[r], 2u /* CU_EVENT_DISABLE_TIMING */) != 0 ||
                s->cuEventCreate(&ev_done[r], 2u /* CU_EVENT_DISABLE_TIMING */) != 0 ||
                s->cuMemAlloc(&world.d_send[r], send_cap_b) != 0 ||
                s->cuMemAlloc(&world.d_recv_custom[r], recv_cap_b) != 0 ||
                s->cuMemAlloc(&world.d_recv_nccl[r], recv_cap_b) != 0 ||
                s->cuMemAlloc(&world.d_peer_ptrs[r], (size_t)W * sizeof(uint64_t)) != 0 ||
                s->cuMemAlloc(&world.d_ar_i32[r], 16u) != 0) {
                ds_set_err("multi-GPU resource init failed on rank %d", r);
                rc = DS_ERR_DEVICE;
                goto cleanup;
            }
        }
        for (int r = 0; r < W; r++) {
            (void)s->cuCtxSetCurrent(ctx[r]);
            if (s->cuMemcpyHtoDAsync(world.d_peer_ptrs[r], world.d_send, (size_t)W * sizeof(uint64_t), world.stream[r]) != 0 ||
                s->cuStreamSynchronize(world.stream[r]) != 0) {
                rc = DS_ERR_DEVICE;
                goto cleanup;
            }
        }
    }

    printf("  [multi-gpu-1271] W=%d nccl_version=%d p2p_nvlink=1 gpu='%s' (sm_%d%d)\n",
           W, nccl_ver, gpu0_name, maj0, min0);

    /* 1. Startup bit-identical parity probe at max_slot = 16 and max_slot = 64 (cols = 5120). */
    {
        const int slots[2] = { 16, 64 };
        int best_cycle = 0;
        for (int si = 0; si < 2; si++) {
            world.max_slot   = slots[si];
            world.probe_mode = 0;
            world.cycle_idx  = best_cycle;
            DsRingParityResult rres[8];
            if (ds_run_mgpu_probe_once(&world, rres) != DS_OK) {
                ds_set_err("live ring parity probe failed (W=%d, max_slot=%d)", W, slots[si]);
                rc = DS_ERR_DEVICE;
                goto cleanup;
            }
            if (W == 4 && rres[0].global_max_mismatches > 0 && si == 0) {
                for (int cyc = 1; cyc < 6; cyc++) {
                    world.cycle_idx = cyc;
                    DsRingParityResult cand_res[8];
                    if (ds_run_mgpu_probe_once(&world, cand_res) == DS_OK &&
                        cand_res[0].global_max_mismatches == 0) {
                        best_cycle = cyc;
                        memcpy(rres, cand_res, sizeof(rres));
                        break;
                    }
                }
            }
            printf("  [multi-gpu-1271] W=%d cols=%d max_slot=%d: mismatches_1row=%d mismatches_max_slot=%d "
                   "global_max=%d custom_ring=%d nccl_fallback=%d cycle=%d\n",
                   W, cols, slots[si], rres[0].mismatches_1row, rres[0].mismatches_max_slot,
                   rres[0].global_max_mismatches, rres[0].custom_ring_enabled, rres[0].fallback_to_nccl, best_cycle);
            if (W == 2) {
                for (int r = 0; r < W; r++) {
                    if (rres[r].mismatches_1row != 0 || rres[r].mismatches_max_slot != 0 ||
                        !rres[r].custom_ring_enabled || rres[r].fallback_to_nccl) {
                        ds_set_err("W=2 live NVLink custom ring vs NCCL parity failed on rank %d", r);
                        rc = DS_ERR_ADMIT;
                        goto cleanup;
                    }
                }
            } else {
                int expect_en = (rres[0].global_max_mismatches == 0) ? 1 : 0;
                for (int r = 0; r < W; r++) {
                    if (rres[r].custom_ring_enabled != expect_en || rres[r].fallback_to_nccl != (1 - expect_en)) {
                        ds_set_err("W=%d inconsistent cross-rank fallback decision on rank %d", W, r);
                        rc = DS_ERR_ADMIT;
                        goto cleanup;
                    }
                }
            }
        }

        /* 2. Live mismatch injection -> verify unanimous NCCL fallback across all physical GPUs! */
        for (int fmode = 1; fmode <= 2; fmode++) {
            world.max_slot   = 16;
            world.probe_mode = fmode;
            world.cycle_idx  = best_cycle;
            DsRingParityResult fres[8];
            if (ds_run_mgpu_probe_once(&world, fres) != DS_OK) {
                ds_set_err("live ring fault-injection mode=%d failed (W=%d)", fmode, W);
                rc = DS_ERR_DEVICE;
                goto cleanup;
            }
            for (int r = 0; r < W; r++) {
                if (fres[r].custom_ring_enabled != 0 || fres[r].fallback_to_nccl != 1 || fres[r].global_max_mismatches <= 0) {
                    ds_set_err("W=%d fault mode=%d failed to trigger unanimous NCCL fallback on rank %d", W, fmode, r);
                    rc = DS_ERR_ADMIT;
                    goto cleanup;
                }
            }
            if (fmode == 2 && fres[0].mismatches_1row == 0 && fres[0].mismatches_max_slot == 0 &&
                fres[W - 1].mismatches_max_slot > 0) {
                printf("  [multi-gpu-1271] W=%d fault_mode=max_slot_rank%d: local_r0=0 local_r%d=%d -> unanimous nccl_fallback=1\n",
                       W, W - 1, W - 1, fres[W - 1].mismatches_max_slot);
            } else if (fmode == 1) {
                printf("  [multi-gpu-1271] W=%d fault_mode=order_sensitive_1row: global_mismatches=%d -> unanimous nccl_fallback=1\n",
                       W, fres[0].global_max_mismatches);
            }
        }

        /* 3. Serialized interleaved `ctl (ncclReduceScatter) -> cand (NVLink ring) -> ctl` latency & BW. */
        if (run_bench) {
            const int b_rows[5] = { 1, 4, 8, 16, 64 };
            const int reps = 7;
            const int iters = 200;
            printf("\n=== [Bench 1271-E (W=%d GPUs)] Multi-GPU NVLink Custom Ring vs `ncclReduceScatter` (`cols=%d` BF16) ===\n",
                   W, cols);
            printf("rows | send_per_gpu | ctl_pre_us | cand_us    | ctl_post_us | speedup | cand_busbw_gbs\n");
            printf("-----+--------------+------------+------------+-------------+---------+---------------\n");

            /* Seed valid BF16 data into d_send[0..W-1] once before timing. */
            size_t full_el = (size_t)W * (size_t)max_bench_rows * (size_t)cols;
            uint16_t *h_seed = (uint16_t *)malloc(full_el * sizeof(uint16_t));
            if (h_seed) {
                for (int r = 0; r < W; r++) {
                    ds_fill_ring_parity_probe_bf16(h_seed, r, W, max_bench_rows, cols);
                    (void)s->cuCtxSetCurrent(ctx[r]);
                    (void)s->cuMemcpyHtoDAsync(world.d_send[r], h_seed, full_el * sizeof(uint16_t), world.stream[r]);
                    (void)s->cuStreamSynchronize(world.stream[r]);
                }
                free(h_seed);
            }

            for (int bi = 0; bi < 5; bi++) {
                int rows = b_rows[bi];
                size_t recv_el = (size_t)rows * (size_t)cols;
                double t_pre[8], t_cnd[8], t_pst[8];

                for (int wv = -1; wv < reps; wv++) {
                    /* Wave leg 1: ctl_pre (`ncclReduceScatter`) */
                    for (int r = 0; r < W; r++) { (void)s->cuCtxSetCurrent(ctx[r]); (void)s->cuStreamSynchronize(world.stream[r]); }
                    double t0 = ds_core_mono_us();
                    for (int it = 0; it < iters; it++) {
                        (void)s->ncclGroupStart();
                        for (int r = 0; r < W; r++) {
                            (void)s->cuCtxSetCurrent(ctx[r]);
                            if (s->cudaSetDevice) (void)s->cudaSetDevice(r);
                            (void)s->ncclReduceScatter((const void *)(uintptr_t)world.d_send[r],
                                                       (void *)(uintptr_t)world.d_recv_nccl[r],
                                                       recv_el, 9, 0, world.comm[r], world.stream[r]);
                        }
                        (void)s->ncclGroupEnd();
                    }
                    for (int r = 0; r < W; r++) { (void)s->cuCtxSetCurrent(ctx[r]); (void)s->cuStreamSynchronize(world.stream[r]); }
                    double dt_pre = (ds_core_mono_us() - t0) / (double)iters;

                    /* Wave leg 2: cand (cross-GPU CUevent sync + `ds_cuda_ring_reduce_scatter_bf16`) */
                    t0 = ds_core_mono_us();
                    for (int it = 0; it < iters; it++) {
                        for (int r = 0; r < W; r++) {
                            (void)s->cuCtxSetCurrent(ctx[r]);
                            (void)s->cuEventRecord(ev_ready[r], world.stream[r]);
                        }
                        for (int r = 0; r < W; r++) {
                            (void)s->cuCtxSetCurrent(ctx[r]);
                            for (int p = 0; p < W; p++) {
                                if (p != r) (void)s->cuStreamWaitEvent(world.stream[r], ev_ready[p], 0u);
                            }
                            int64_t smode = ds_encode_ring_step_mode(W, r, best_cycle, 0);
                            (void)ds_mgpu_launch_ring_kernel(s, world.k_ring[r], world.stream[r], r, W,
                                                             recv_el, smode, world.d_peer_ptrs[r], world.d_recv_custom[r]);
                            (void)s->cuEventRecord(ev_done[r], world.stream[r]);
                        }
                        for (int r = 0; r < W; r++) {
                            (void)s->cuCtxSetCurrent(ctx[r]);
                            for (int p = 0; p < W; p++) {
                                if (p != r) (void)s->cuStreamWaitEvent(world.stream[r], ev_done[p], 0u);
                            }
                        }
                    }
                    for (int r = 0; r < W; r++) { (void)s->cuCtxSetCurrent(ctx[r]); (void)s->cuStreamSynchronize(world.stream[r]); }
                    double dt_cnd = (ds_core_mono_us() - t0) / (double)iters;

                    /* Wave leg 3: ctl_post (`ncclReduceScatter`) */
                    t0 = ds_core_mono_us();
                    for (int it = 0; it < iters; it++) {
                        (void)s->ncclGroupStart();
                        for (int r = 0; r < W; r++) {
                            (void)s->cuCtxSetCurrent(ctx[r]);
                            if (s->cudaSetDevice) (void)s->cudaSetDevice(r);
                            (void)s->ncclReduceScatter((const void *)(uintptr_t)world.d_send[r],
                                                       (void *)(uintptr_t)world.d_recv_nccl[r],
                                                       recv_el, 9, 0, world.comm[r], world.stream[r]);
                        }
                        (void)s->ncclGroupEnd();
                    }
                    for (int r = 0; r < W; r++) { (void)s->cuCtxSetCurrent(ctx[r]); (void)s->cuStreamSynchronize(world.stream[r]); }
                    double dt_pst = (ds_core_mono_us() - t0) / (double)iters;

                    if (wv >= 0) { t_pre[wv] = dt_pre; t_cnd[wv] = dt_cnd; t_pst[wv] = dt_pst; }
                }
                double m_pre = ds_core_median_us(t_pre, reps);
                double m_cnd = ds_core_median_us(t_cnd, reps);
                double m_pst = ds_core_median_us(t_pst, reps);
                double ctl_ref = (m_pre > m_pst) ? m_pre : m_pst;
                double send_bytes = (double)((size_t)W * recv_el * sizeof(uint16_t));
                /* Standard NCCL ReduceScatter busBW = algBW * (W - 1) / W = (W - 1) * recv_bytes / time */
                double bus_gbs = (m_cnd > 0.0)
                    ? (((double)(W - 1) * (double)(recv_el * sizeof(uint16_t))) / (m_cnd * 1e3))
                    : 0.0;
                char sz_s[24];
                snprintf(sz_s, sizeof(sz_s), "%.1f KiB", send_bytes / 1024.0);
                printf("%4d | %12s | %10.2f | %10.2f | %11.2f | %6.2fx | %10.2f GB/s\n",
                       rows, sz_s, m_pre, m_cnd, m_pst, (m_cnd > 0.0) ? (ctl_ref / m_cnd) : 0.0, bus_gbs);
            }
        }
    }

cleanup:
    for (int r = 0; r < W; r++) {
        if (ctx_retained[r]) {
            (void)s->cuCtxSetCurrent(ctx[r]);
            if (s->cudaSetDevice) (void)s->cudaSetDevice(r);
            if (world.comm[r]) (void)s->ncclCommDestroy(world.comm[r]);
            if (ev_ready[r]) (void)s->cuEventDestroy(ev_ready[r]);
            if (ev_done[r]) (void)s->cuEventDestroy(ev_done[r]);
            if (world.stream[r]) (void)s->cuStreamDestroy(world.stream[r]);
            if (world.d_send[r]) (void)s->cuMemFree(world.d_send[r]);
            if (world.d_recv_custom[r]) (void)s->cuMemFree(world.d_recv_custom[r]);
            if (world.d_recv_nccl[r]) (void)s->cuMemFree(world.d_recv_nccl[r]);
            if (world.d_peer_ptrs[r]) (void)s->cuMemFree(world.d_peer_ptrs[r]);
            if (world.d_ar_i32[r]) (void)s->cuMemFree(world.d_ar_i32[r]);
            if (mod[r]) (void)s->cuModuleUnload(mod[r]);
            (void)s->cuDevicePrimaryCtxRelease(dev[r]);
        }
    }
    if (s->cudaSetDevice) (void)s->cudaSetDevice(0);
    {
        PcDeviceInfo restore_info;
        (void)pc_open(&restore_info);
    }
    ds_mgpu_barrier_destroy(&bar);
    fflush(stdout);
    return rc;
}

DsStatus ds_cuda_multigpu_ring_parity_and_bench(const void *kernel_image, size_t kernel_image_bytes, int run_bench) {
    DsMgpuSyms syms;
    int req = 0;
    const char *req_ev = getenv("DS_REQUIRE_MULTIGPU_NCCL");
    if (req_ev && req_ev[0] && strcmp(req_ev, "0") != 0) req = 1;

    if (!ds_load_mgpu_syms(&syms) || syms.cuInit(0) != 0) {
        if (req) { ds_set_err("CUDA driver symbols unavailable for multi-GPU test"); return DS_ERR_ABSENT; }
        return DS_OK;
    }
    int ndev = 0;
    if (syms.cuDeviceGetCount(&ndev) != 0 || ndev < 2 || !syms.nccl_lib) {
        printf("  [multi-gpu-1271] skipped live NVLink+NCCL probe (cuda_devices=%d, libnccl=%d)\n",
               ndev, syms.nccl_lib ? 1 : 0);
        fflush(stdout);
        if (req) {
            ds_set_err("DS_REQUIRE_MULTIGPU_NCCL=1 refused: cuda_devices=%d libnccl=%d", ndev, syms.nccl_lib ? 1 : 0);
            return DS_ERR_ABSENT;
        }
        return DS_OK;
    }
    int nccl_ver = 0;
    if (syms.ncclGetVersion) (void)syms.ncclGetVersion(&nccl_ver);

    DsStatus st = ds_cuda_run_mgpu_world(&syms, (const uint8_t *)kernel_image, kernel_image_bytes, 2, nccl_ver, run_bench);
    if (st != DS_OK) return st;
    if (ndev >= 4) {
        st = ds_cuda_run_mgpu_world(&syms, (const uint8_t *)kernel_image, kernel_image_bytes, 4, nccl_ver, run_bench);
        if (st != DS_OK) return st;
    }
    return DS_OK;
}
#else
DsStatus ds_cuda_multigpu_ring_parity_and_bench(const void *kernel_image, size_t kernel_image_bytes, int run_bench) {
    (void)kernel_image;
    (void)kernel_image_bytes;
    (void)run_bench;
    return DS_OK;
}
#endif
