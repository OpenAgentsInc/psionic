/* Firm reason: 5 (thin NVIDIA CUDA .ptxb host backend over cuda-host.c and deepseek-gpu-core.h; all kernels and #authority rules live in psionic/lib/deepseek/) */
#define _POSIX_C_SOURCE 200809L

#include "cuda-host.h"
#include "deepseek-engine.h"

#include <stdlib.h>
#include <string.h>

typedef PcBuffer DsGpuBuf;
typedef PcModule DsGpuModule;
typedef PcKernel DsGpuKernel;
typedef PcStream DsGpuStream;
typedef PcArg    DsGpuArg;

static void ds_set_err(const char *fmt, ...);

const char *ds_backend_name(void) {
    return "cuda-ptxb";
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

static DsStatus dsg_alloc(size_t bytes, DsGpuBuf *buf_out) {
    PcStatus ps = pc_alloc(bytes > 0 ? bytes : 16u, buf_out);
    if (ps != PC_OK) {
        ds_set_err("pc_alloc(%zu) failed: %s", bytes, pc_log());
        return DS_ERR_MEMORY;
    }
    return DS_OK;
}

static void dsg_free(DsGpuBuf buf) {
    if (buf) (void)pc_free(buf);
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

#define dsg_compile(img, len, mod_out, k_out) dsg_compile_named((img), (len), G_DSK_NAMES, DSK_COUNT, (mod_out), (k_out))
#define dsg_unload(mod, k_arr)                dsg_unload_count((mod), (k_arr), DSK_COUNT)

#include "deepseek-gpu-core.h"
