/* Firm reason: 5 (thin NVIDIA CUDA .ptxb host backend over cuda-host.c and deepseek-gpu-core.h; all kernels and #authority rules live in psionic/lib/deepseek/) */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include "cuda-host.h"
#include "cuda-cc-worker.h"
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
   Kept outside shared DSK_COUNT in deepseek-gpu-core.h so Metal stays untouched. */
static DsGpuKernel g_ds_k_rpp = NULL;
static DsGpuKernel g_ds_k_fin_wpt = NULL;
static DsGpuKernel g_ds_k_orig_dd = NULL;
static DsGpuKernel g_ds_k_orig_comb = NULL;
static DsGpuKernel g_ds_k_fused_rtr_disp = NULL;
static DsGpuBuf    g_ds_rpp_scratch = 0;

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
    pthread_mutex_lock(&g_ds_cc_mu);
    g_ds_active_streams = 0;
    ds_cc_teardown_locked();
    pthread_mutex_unlock(&g_ds_cc_mu);
    g_ds_k_rpp = NULL;
    g_ds_k_fin_wpt = NULL;
    g_ds_k_orig_dd = NULL;
    g_ds_k_orig_comb = NULL;
    g_ds_k_fused_rtr_disp = NULL;
    g_ds_rpp_scratch = 0;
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
    if (buf) (void)pc_free(buf);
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
    if (dsg_warp_moe_enabled()) {
        if (k && k == g_ds_k_orig_dd && nargs == 8 && g_ds_k_rpp && g_ds_rpp_scratch) {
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
                    dsg_arg_view(g_ds_rpp_scratch, 0, tot_cb),
                    dsg_arg_view(g_ds_rpp_scratch, 131072u, n_exp + 1),
                    args[7], args[5], args[4], args[6]
                };
                return dsg_launch_raw(st, g_ds_k_rpp, 1, 1024, rargs, 17);
            }
        }
        if (k && k == g_ds_k_orig_comb && nargs == 7 && g_ds_k_fin_wpt) {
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
                return dsg_launch_raw(st, g_ds_k_fin_wpt, fin_items, 256, fargs, 13);
            }
        }
        if (k && k == g_ds_k_fused_rtr_disp && nargs == 16 && g_ds_k_rpp && g_ds_rpp_scratch) {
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
                    dsg_arg_view(g_ds_rpp_scratch, 0, tot_cb),
                    dsg_arg_view(g_ds_rpp_scratch, 131072u, n_exp + 1),
                    args[13], args[11], args[10], args[12]
                };
                return dsg_launch_raw(st, g_ds_k_rpp, 1, 1024, rargs, 17);
            }
            return DS_OK;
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
    g_ds_k_orig_dd = NULL;
    g_ds_k_orig_comb = NULL;
    for (i = 0; i < count; i++) {
        ps = pc_kernel(*mod_out, names[i], &kernels_out[i]);
        if (ps != PC_OK) {
            ds_set_err("pc_kernel('%s') failed: %s", names[i], pc_log());
            (void)pc_unload(*mod_out);
            *mod_out = NULL;
            return DS_ERR_COMPILE;
        }
        if (strcmp(names[i], "ds_moe_direct_dispatch") == 0) g_ds_k_orig_dd = kernels_out[i];
        else if (strcmp(names[i], "ds_moe_combine") == 0) g_ds_k_orig_comb = kernels_out[i];
    }
    g_ds_k_rpp = NULL;
    g_ds_k_fin_wpt = NULL;
    (void)pc_kernel(*mod_out, "ds_route_permute_prepare", &g_ds_k_rpp);
    (void)pc_kernel(*mod_out, "ds_moe_finalize_warp_per_token", &g_ds_k_fin_wpt);
    if ((g_ds_k_rpp || g_ds_k_fin_wpt) && !g_ds_rpp_scratch) {
        if (pc_alloc(262144u, &g_ds_rpp_scratch) != PC_OK) {
            g_ds_rpp_scratch = 0;
        }
    }
    return DS_OK;
}

static void dsg_unload_count(DsGpuModule mod, DsGpuKernel *kernels, int count) {
    int i;
    for (i = 0; i < count; i++) kernels[i] = NULL;
    g_ds_k_rpp = NULL;
    g_ds_k_fin_wpt = NULL;
    g_ds_k_orig_dd = NULL;
    g_ds_k_orig_comb = NULL;
    g_ds_k_fused_rtr_disp = NULL;
    if (g_ds_rpp_scratch) {
        (void)pc_free(g_ds_rpp_scratch);
        g_ds_rpp_scratch = 0;
    }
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
    g_ds_k_fused_rtr_disp = out[5];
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

#include "deepseek-gpu-core.h"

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

DsStatus ds_cuda_route_permute_prepare(
    DsGpuStream st, int numel, int num_experts, int top_k,
    PcBuffer d_ids, PcBuffer d_table, int table_size,
    PcBuffer d_weights, PcBuffer d_scaled, float scale,
    PcBuffer d_offsets, PcBuffer d_src2dst
) {
    if (!g_ds_k_rpp || !g_ds_rpp_scratch) return DS_ERR_COMPILE;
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
        dsg_arg_view(g_ds_rpp_scratch, 0, tot_cb),
        dsg_arg_view(d_offsets, 0, num_experts + 1),
        dsg_arg_view(d_src2dst, 0, numel),
        dsg_arg_view(has_wts ? d_scaled : d_src2dst, 0, numel),
        dsg_arg_view(d_src2dst, 0, numel),
        dsg_arg_view(d_src2dst, 0, numel)
    };
    return dsg_launch_raw(st, g_ds_k_rpp, 1, 1024, rargs, 17);
}

DsStatus ds_cuda_moe_finalize_warp_per_token(
    DsGpuStream st, int num_tokens, int hidden_dim, int hidden_dim_padded,
    int top_k, int max_permuted_rows,
    PcBuffer d_expanded_to_permuted, PcBuffer d_expert_weights,
    PcBuffer d_in_f32, PcBuffer d_shared_f32, PcBuffer d_out_f32
) {
    if (!g_ds_k_fin_wpt) return DS_ERR_COMPILE;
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
    return dsg_launch_raw(st, g_ds_k_fin_wpt, fin_items, 256, fargs, 13);
}
