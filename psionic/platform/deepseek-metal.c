/* Firm reason: 5 (thin Apple Silicon Metal 4 host backend over metal-host.m and deepseek-gpu-core.h; all kernels and #authority rules live in psionic/lib/deepseek/) */
#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE

#include "metal-host.h"
#include "deepseek-engine.h"

#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

typedef PmBuffer DsGpuBuf;
typedef PmModule DsGpuModule;
typedef PmKernel DsGpuKernel;

typedef struct {
    PmBatch batch;
    int open;
} DsMetalStreamImpl;

typedef DsMetalStreamImpl *DsGpuStream;
typedef void *DsGpuEvent;
typedef PmArg DsGpuArg;
typedef void *DsGpuGraph;

static void ds_set_err(const char *fmt, ...);

const char *ds_backend_name(void) {
    return pm_is_m4() ? "metal4" : "metal";
}

DsStatus ds_gpu_prewarm(void) {
    return DS_OK;
}

DsStatus ds_gpu_reset_context(void) {
    return DS_OK;
}

static int dsg_supports_graph_capture(void) {
    return 0;
}

static int dsg_cuda_fast_tiling(void) {
    return 0;
}

static DsStatus dsg_capture_begin(DsGpuStream st) {
    (void)st;
    return DS_ERR_ADMIT;
}

static DsStatus dsg_capture_end(DsGpuStream st, DsGpuGraph *g_out) {
    (void)st;
    if (g_out) *g_out = NULL;
    return DS_ERR_ADMIT;
}

static DsStatus dsg_graph_replay(DsGpuGraph g_exec, DsGpuStream st) {
    (void)g_exec;
    (void)st;
    return DS_ERR_ADMIT;
}

static void dsg_graph_free(DsGpuGraph g_exec) {
    (void)g_exec;
}

static DsStatus dsg_open_device(size_t *total_bytes_out, int *unified_out) {
    PmDeviceInfo info;
    uint64_t hw_mem = 0;
    size_t len = sizeof(hw_mem);
    PmStatus st = pm_open(&info);
    if (st == PM_ABSENT) {
        ds_set_err("no Metal GPU device available");
        return DS_ERR_ABSENT;
    }
    if (st != PM_OK) {
        ds_set_err("pm_open failed: %s", pm_log());
        return DS_ERR_DEVICE;
    }
    if (sysctlbyname("hw.memsize", &hw_mem, &len, NULL, 0) != 0 || hw_mem == 0) {
        hw_mem = (uint64_t)info.working_set_bytes;
    }
    *total_bytes_out = info.unified_memory ? (size_t)hw_mem : info.working_set_bytes;
    *unified_out = info.unified_memory;
    return DS_OK;
}

static DsStatus dsg_stream_create(DsGpuStream *st_out) {
    DsMetalStreamImpl *s = (DsMetalStreamImpl *)calloc(1, sizeof(*s));
    if (!s) return DS_ERR_MEMORY;
    *st_out = s;
    return DS_OK;
}

static DsStatus dsg_sync(DsGpuStream st) {
    if (!st || !st->open) return DS_OK;
    {
        double sec = 0.0;
        PmStatus ps = pm_wait(st->batch, &sec);
        st->batch = NULL;
        st->open = 0;
        if (ps != PM_OK) {
            ds_set_err("pm_wait failed (%d): %s", (int)ps, pm_log());
            return DS_ERR_DEVICE;
        }
    }
    return DS_OK;
}

static void dsg_stream_destroy(DsGpuStream st) {
    if (!st) return;
    if (st->open && st->batch) pm_abort(st->batch);
    free(st);
}

static DsStatus dsg_event_create(DsGpuEvent *ev_out) {
    if (ev_out) *ev_out = NULL;
    return DS_OK;
}

static void dsg_event_destroy(DsGpuEvent ev) { (void)ev; }

static DsStatus dsg_event_record(DsGpuEvent ev, DsGpuStream st) {
    (void)ev;
    return dsg_sync(st);
}

static DsStatus dsg_stream_wait_event(DsGpuStream st, DsGpuEvent ev) {
    (void)st; (void)ev;
    return DS_OK;
}

static DsStatus dsg_alloc(size_t bytes, DsGpuBuf *buf_out) {
    size_t aligned = ((bytes > 0 ? bytes : 16u) + 15u) & ~(size_t)15u;
    PmStatus ps = pm_alloc(aligned, buf_out);
    if (ps != PM_OK) {
        ds_set_err("pm_alloc(%zu) failed: %s", aligned, pm_log());
        return DS_ERR_MEMORY;
    }
    return DS_OK;
}

static void dsg_free(DsGpuBuf buf) {
    if (buf) (void)pm_free(buf);
}

static DsStatus dsg_zero_buf(DsGpuBuf dst, size_t bytes, DsGpuStream st) {
    DsStatus ds = dsg_sync(st);
    if (ds != DS_OK) return ds;
    if (dst && bytes > 0) {
        uint8_t *p = (uint8_t *)pm_contents(dst);
        if (!p) return DS_ERR_MEMORY;
        memset(p, 0, bytes);
    }
    return DS_OK;
}

static void *dsg_host_alloc(size_t bytes, int *pinned_out) {
    if (pinned_out) *pinned_out = 0;
    return calloc(1, bytes > 0 ? bytes : 16u);
}

static void dsg_host_free(void *p, int pinned) {
    (void)pinned;
    free(p);
}

static DsStatus dsg_upload(DsGpuBuf dst, size_t dst_off, const void *src, size_t bytes, DsGpuStream st) {
    DsStatus ds = dsg_sync(st);
    if (ds != DS_OK) return ds;
    if (bytes > 0) {
        uint8_t *p = (uint8_t *)pm_contents(dst);
        if (!p) return DS_ERR_MEMORY;
        memcpy(p + dst_off, src, bytes);
    }
    return DS_OK;
}

static DsStatus dsg_download(void *dst, DsGpuBuf src, size_t src_off, size_t bytes, DsGpuStream st) {
    DsStatus ds = dsg_sync(st);
    if (ds != DS_OK) return ds;
    if (bytes > 0) {
        const uint8_t *p = (const uint8_t *)pm_contents(src);
        if (!p) return DS_ERR_MEMORY;
        memcpy(dst, p + src_off, bytes);
    }
    return DS_OK;
}

static DsStatus dsg_copy_d2d(DsGpuBuf dst, size_t dst_off, DsGpuBuf src, size_t src_off, size_t bytes, DsGpuStream st) {
    DsStatus ds = dsg_sync(st);
    if (ds != DS_OK) return ds;
    if (bytes > 0) {
        uint8_t *dp = (uint8_t *)pm_contents(dst);
        const uint8_t *sp = (const uint8_t *)pm_contents(src);
        if (!dp || !sp) return DS_ERR_MEMORY;
        memmove(dp + dst_off, sp + src_off, bytes);
    }
    return DS_OK;
}

static DsGpuArg dsg_arg_int(int64_t v) {
    PmArg a;
    memset(&a, 0, sizeof(a));
    a.kind = PM_ARG_INT;
    a.i = v;
    return a;
}

static DsGpuArg dsg_arg_f32(float v) {
    PmArg a;
    memset(&a, 0, sizeof(a));
    a.kind = PM_ARG_F32;
    a.f = (double)v;
    return a;
}

static DsGpuArg dsg_arg_view(DsGpuBuf buf, size_t byte_off, int64_t elem_count) {
    PmArg a;
    memset(&a, 0, sizeof(a));
    a.kind = PM_ARG_VIEW;
    a.buffer = buf;
    a.offset = (int64_t)byte_off;
    a.count = elem_count;
    return a;
}

static DsStatus dsg_launch(DsGpuStream st, DsGpuKernel k, int64_t items, int threads, const DsGpuArg *args, int nargs) {
    PmStatus ps;
    if (items <= 0) return DS_OK;
    if (!st->open) {
        ps = pm_begin(&st->batch);
        if (ps != PM_OK) {
            ds_set_err("pm_begin failed: %s", pm_log());
            return DS_ERR_DEVICE;
        }
        st->open = 1;
    }
    ps = pm_launch(st->batch, k, items, threads, threads, args, nargs);
    if (ps != PM_OK) {
        ds_set_err("pm_launch failed: %s", pm_log());
        return DS_ERR_DEVICE;
    }
    return DS_OK;
}

/* Forward declaration of G_DSK_NAMES from deepseek-gpu-core.h requires compiling after G_DSK_NAMES is visible:
   implement dsg_compile / dsg_unload right before including deepseek-gpu-core.h using extern/forward or after?
   Put G_DSK_NAMES lookup via pm_kernels_batch! */
static DsStatus dsg_compile_named(const void *img, size_t len, const char *const *names, int count, DsGpuModule *mod_out, DsGpuKernel *kernels_out) {
    double sec = 0.0;
    PmStatus ps = pm_compile((const char *)img, len, "deepseek-kernels.metal", mod_out, &sec);
    if (ps != PM_OK) {
        ds_set_err("pm_compile failed: %s", pm_log());
        return DS_ERR_COMPILE;
    }
    ps = pm_kernels_batch(*mod_out, names, count, kernels_out);
    if (ps != PM_OK) {
        ds_set_err("pm_kernels_batch failed: %s", pm_log());
        (void)pm_unload(*mod_out);
        *mod_out = NULL;
        return DS_ERR_COMPILE;
    }
    pm_commit_residency();
    return DS_OK;
}

static void dsg_unload_count(DsGpuModule mod, DsGpuKernel *kernels, int count) {
    int i;
    for (i = 0; i < count; i++) {
        if (kernels[i]) { (void)pm_kernel_free(kernels[i]); kernels[i] = NULL; }
    }
    if (mod) (void)pm_unload(mod);
}

static uint64_t dsg_buf_u64(DsGpuBuf buf, size_t byte_off) {
    (void)buf; (void)byte_off; return 0ULL;
}

static void dsg_try_load_pp_sg(DsGpuModule mod, DsGpuKernel *k_out) {
    (void)mod; *k_out = NULL;
}

static void dsg_try_load_fused(DsGpuModule mod, DsGpuKernel out[8]) {
    (void)mod;
    for (int i = 0; i < 8; i++) out[i] = NULL;
}

static void dsg_try_load_ring_rs(DsGpuModule mod, DsGpuKernel *k_out) {
    (void)mod;
    *k_out = NULL;
}

static DsStatus dsg_nccl_reduce_scatter_bf16(
    void *nccl_comm, DsGpuBuf send_buf, DsGpuBuf recv_buf, size_t recv_count, DsGpuStream st
) {
    (void)nccl_comm; (void)send_buf; (void)recv_buf; (void)recv_count; (void)st;
    return DS_ERR_ABSENT;
}

static DsStatus dsg_nccl_all_reduce_max_i32(void *nccl_comm, DsGpuBuf inout_buf, DsGpuStream st) {
    (void)nccl_comm; (void)inout_buf; (void)st;
    return DS_ERR_ABSENT;
}

#define dsg_compile(img, len, mod_out, k_out) dsg_compile_named((img), (len), G_DSK_NAMES, DSK_COUNT, (mod_out), (k_out))
#define dsg_unload(mod, k_arr)                dsg_unload_count((mod), (k_arr), DSK_COUNT)

#include "deepseek-gpu-core.h"

size_t ds_gpu_vram_free_bytes(void) {
    return 0u;
}
