/* Firm reason: 5 (thin NVIDIA CUDA .ptxb host backend over cuda-host.c and deepseek-gpu-core.h; all kernels and #authority rules live in psionic/lib/deepseek/) */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include "cuda-host.h"
#include "deepseek-engine.h"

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

const char *ds_backend_name(void) {
    return "cuda-ptxb";
}

static DsStatus dsg_open_device(size_t *total_bytes_out, int *unified_out);

DsStatus ds_gpu_prewarm(void) {
    size_t tb = 0;
    int uni = 0;
    return dsg_open_device(&tb, &uni);
}

DsStatus ds_gpu_reset_context(void) {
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
    return DS_OK;
}

static DsStatus dsg_sync(DsGpuStream st) {
    PcStatus ps;
    if (!st) return DS_OK;
    ps = pc_sync_stream(st);
    if (ps != PC_OK) {
        ds_set_err("pc_sync_stream failed: %s", pc_log());
        return DS_ERR_DEVICE;
    }
    return DS_OK;
}

static void dsg_stream_destroy(DsGpuStream st) {
    if (st) (void)pc_destroy_stream(st);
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

static DsStatus dsg_launch(DsGpuStream st, DsGpuKernel k, int64_t items, int threads, const DsGpuArg *args, int nargs) {
    PcStatus ps;
    if (items <= 0) return DS_OK;
    ps = pc_launch_groups(k, items, threads, args, nargs, st);
    if (ps != PC_OK) {
        ds_set_err("pc_launch_groups failed: %s", pc_log());
        return DS_ERR_DEVICE;
    }
    return DS_OK;
}

static DsStatus dsg_compile_named(const void *img, size_t len, const char *const *names, int count, DsGpuModule *mod_out, DsGpuKernel *kernels_out) {
    double sec = 0.0;
    int i;
    PcStatus ps = pc_compile_bytes(img, len, "deepseek-kernels.ptxb", mod_out, &sec);
    if (ps != PC_OK) {
        ds_set_err("pc_compile_bytes failed (%d): %s", (int)ps, pc_log());
        return DS_ERR_COMPILE;
    }
    for (i = 0; i < count; i++) {
        ps = pc_kernel(*mod_out, names[i], &kernels_out[i]);
        if (ps != PC_OK) {
            ds_set_err("pc_kernel('%s') failed: %s", names[i], pc_log());
            (void)pc_unload(*mod_out);
            *mod_out = NULL;
            return DS_ERR_COMPILE;
        }
    }
    return DS_OK;
}

static void dsg_unload_count(DsGpuModule mod, DsGpuKernel *kernels, int count) {
    int i;
    for (i = 0; i < count; i++) kernels[i] = NULL;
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
