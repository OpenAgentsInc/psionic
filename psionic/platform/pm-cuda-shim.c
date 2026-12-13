/* Firm reason: 5 (C11 Linux NVIDIA CUDA implementation of Pm* device-effect API over cuda-host.c for cross-platform Psionic engines). */
#define _POSIX_C_SOURCE 200809L

#include "metal-host.h"
#include "cuda-host.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double pm_cuda_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline uint64_t pm_cuda_hash64_words(const void *ptr, size_t nbytes) {
    const uint64_t *w = (const uint64_t *)ptr;
    size_t nw = nbytes >> 3;
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < nw; i++) {
        h ^= w[i];
        h *= 0x100000001b3ULL;
    }
    const uint8_t *tail = (const uint8_t *)(w + nw);
    for (size_t i = 0; i < (nbytes & 7u); i++) {
        h ^= (uint64_t)tail[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

typedef struct {
    void    *host;
    PcBuffer dev;
    size_t   bytes;
    size_t   dev_dirty_bytes;
    size_t   synced_dl;
    uint64_t host_hash;
    int      has_host_hash;
    int      wrapped;
    int      readonly;
    int      host_dirty;
    int      dev_dirty;
} PmCudaBuf;

typedef struct {
    PcKernel pk;
    char     name[64];
} PmCudaKern;

typedef struct {
    PcStream stream;
} PmCudaBatch;

static int g_pm_cuda_ready = 0;
static char g_pm_dev_name[128] = "Host CPU";
static char g_pm_err_log[512] = "";
static _Atomic size_t g_pm_alloc_bytes = 0;
static PcStream g_pm_default_stream = NULL;

PmStatus pm_open(PmDeviceInfo *info) {
    PcDeviceInfo cdi;
    memset(&cdi, 0, sizeof(cdi));
    if (pc_open(&cdi) == PC_OK) {
        g_pm_cuda_ready = 1;
        snprintf(g_pm_dev_name, sizeof(g_pm_dev_name), "%s", cdi.name);
        if (!g_pm_default_stream) pc_stream(&g_pm_default_stream);
        if (info) {
            memset(info, 0, sizeof(*info));
            snprintf(info->name, sizeof(info->name), "%s", cdi.name);
            info->working_set_bytes = cdi.total_bytes;
            info->max_buffer_bytes = cdi.total_bytes;
            info->allocated_bytes = cdi.total_bytes - cdi.free_bytes;
        }
        return PM_OK;
    }
    snprintf(g_pm_err_log, sizeof(g_pm_err_log), "%s", pc_log());
    return PM_ABSENT;
}

const char *pm_log(void) { return g_pm_err_log[0] ? g_pm_err_log : pc_log(); }

PmStatus pm_memory(PmDeviceInfo *info) {
    if (!info) return PM_ARGUMENT;
    memset(info, 0, sizeof(*info));
    snprintf(info->name, sizeof(info->name), "%s", g_pm_dev_name);
    info->allocated_bytes = atomic_load_explicit(&g_pm_alloc_bytes, memory_order_relaxed);
    return PM_OK;
}

PmStatus pm_compile(const char *source, size_t length, const char *name, PmModule *module, double *seconds) {
    if (!g_pm_cuda_ready) return PM_ABSENT;
    PcModule m = NULL;
    if (pc_compile(source, length, name, &m, seconds) != PC_OK) {
        snprintf(g_pm_err_log, sizeof(g_pm_err_log), "%s", pc_log());
        return PM_COMPILE;
    }
    *module = (PmModule)m;
    return PM_OK;
}

PmStatus pm_compile_fast(const char *source, size_t length, const char *name, PmModule *module, double *seconds) {
    return pm_compile(source, length, name, module, seconds);
}

PmStatus pm_kernel(PmModule module, const char *name, PmKernel *kernel) {
    PmCudaKern *ck = (PmCudaKern *)calloc(1, sizeof(PmCudaKern));
    if (!ck) return PM_MEMORY;
    snprintf(ck->name, sizeof(ck->name), "%s", name);
    if (pc_kernel((PcModule)module, name, &ck->pk) != PC_OK) {
        snprintf(g_pm_err_log, sizeof(g_pm_err_log), "pc_kernel(%s): %s", name, pc_log());
        free(ck);
        return PM_COMPILE;
    }
    *kernel = (PmKernel)ck;
    return PM_OK;
}

PmStatus pm_kernels_batch(PmModule module, const char *const *names, int count, PmKernel *out_kernels) {
    for (int i = 0; i < count; i++) {
        PmStatus st = pm_kernel(module, names[i], &out_kernels[i]);
        if (st != PM_OK) return st;
    }
    return PM_OK;
}

PmStatus pm_kernel_free(PmKernel kernel) { free(kernel); return PM_OK; }

PmStatus pm_unload(PmModule module) {
    if (g_pm_cuda_ready && module) pc_unload((PcModule)module);
    return PM_OK;
}

PmStatus pm_alloc(size_t bytes, PmBuffer *buffer) {
    if (bytes == 0) bytes = 256;
    size_t aligned = (bytes + 255u) & ~(size_t)255u;
    PmCudaBuf *b = (PmCudaBuf *)calloc(1, sizeof(PmCudaBuf));
    if (!b) return PM_MEMORY;
    b->host = calloc(1, aligned);
    if (!b->host) { free(b); return PM_MEMORY; }
    b->bytes = aligned;
    if (g_pm_cuda_ready) {
        if (pc_alloc(aligned, &b->dev) != PC_OK) {
            snprintf(g_pm_err_log, sizeof(g_pm_err_log), "%s", pc_log());
            free(b->host);
            free(b);
            return PM_MEMORY;
        }
        pc_fill(b->dev, 0, aligned / 4u, g_pm_default_stream);
    }
    atomic_fetch_add_explicit(&g_pm_alloc_bytes, aligned, memory_order_relaxed);
    *buffer = (PmBuffer)b;
    return PM_OK;
}

PmStatus pm_alloc_unset(size_t bytes, PmBuffer *buffer) { return pm_alloc(bytes, buffer); }

PmStatus pm_wrap(void *bytes, size_t length, PmBuffer *buffer) {
    size_t aligned = (length + 255u) & ~(size_t)255u;
    PmCudaBuf *b = (PmCudaBuf *)calloc(1, sizeof(PmCudaBuf));
    if (!b) return PM_MEMORY;
    b->host = bytes;
    b->bytes = length;
    b->wrapped = 1;
    b->host_dirty = 1;
    if (g_pm_cuda_ready) {
        if (pc_alloc(aligned, &b->dev) != PC_OK) {
            snprintf(g_pm_err_log, sizeof(g_pm_err_log), "%s", pc_log());
            free(b);
            return PM_MEMORY;
        }
    }
    *buffer = (PmBuffer)b;
    return PM_OK;
}

void pm_mark_readonly(PmBuffer buffer) {
    if (!buffer) return;
    PmCudaBuf *b = (PmCudaBuf *)buffer;
    b->readonly = 1;
    if (g_pm_cuda_ready && b->host_dirty) {
        pc_upload(b->dev, b->host, b->bytes, g_pm_default_stream);
        pc_sync_stream(g_pm_default_stream);
        b->host_dirty = 0;
        b->dev_dirty = 0;
    }
}

PmStatus pm_zero_buffer(PmBuffer buffer, size_t offset, size_t bytes) {
    if (!buffer) return PM_ARGUMENT;
    PmCudaBuf *b = (PmCudaBuf *)buffer;
    if (offset + bytes > b->bytes) return PM_ARGUMENT;
    memset((uint8_t *)b->host + offset, 0, bytes);
    if (g_pm_cuda_ready) {
        if ((offset & 3u) == 0 && (bytes & 3u) == 0) {
            pc_fill(b->dev + offset, 0, bytes / 4u, g_pm_default_stream);
        } else {
            pc_upload(b->dev + offset, (const uint8_t *)b->host + offset, bytes, g_pm_default_stream);
        }
        b->dev_dirty = 0;
        b->dev_dirty_bytes = 0;
        b->host_dirty = 0;
        b->has_host_hash = 0;
    }
    return PM_OK;
}

PmStatus pm_free(PmBuffer buffer) {
    if (!buffer) return PM_OK;
    PmCudaBuf *b = (PmCudaBuf *)buffer;
    if (g_pm_cuda_ready && b->dev) pc_free(b->dev);
    if (!b->wrapped) free(b->host);
    atomic_fetch_sub_explicit(&g_pm_alloc_bytes, b->bytes, memory_order_relaxed);
    free(b);
    return PM_OK;
}

void *pm_contents(PmBuffer buffer) {
    if (!buffer) return NULL;
    PmCudaBuf *b = (PmCudaBuf *)buffer;
    if (g_pm_cuda_ready && b->dev_dirty) {
        size_t dl = (b->dev_dirty_bytes > 0 && b->dev_dirty_bytes < b->bytes) ? b->dev_dirty_bytes : b->bytes;
        pc_download(b->host, b->dev, dl, g_pm_default_stream);
        pc_sync_stream(g_pm_default_stream);
        b->dev_dirty = 0;
        b->dev_dirty_bytes = 0;
        if (!b->readonly && b->bytes > 262144u) {
            b->synced_dl = dl;
            b->host_hash = pm_cuda_hash64_words(b->host, dl);
            b->has_host_hash = 1;
        } else {
            b->has_host_hash = 0;
        }
    } else {
        b->has_host_hash = 0;
    }
    if (!b->readonly) b->host_dirty = 1;
    return b->host;
}

PmStatus pm_begin(PmBatch *batch) {
    PmCudaBatch *cb = (PmCudaBatch *)calloc(1, sizeof(PmCudaBatch));
    if (!cb) return PM_MEMORY;
    cb->stream = g_pm_default_stream;
    *batch = (PmBatch)cb;
    return PM_OK;
}

PmStatus pm_begin_concurrent(PmBatch *batch) { return pm_begin(batch); }
void pm_barrier(PmBatch batch) { (void)batch; }

PmStatus pm_launch(PmBatch batch, PmKernel kernel, int64_t items, int lanes, int block, const PmArg *args, int count) {
    if (!batch || !kernel) return PM_ARGUMENT;
    if (items <= 0) return PM_OK;
    if (!g_pm_cuda_ready) return PM_ABSENT;
    PmCudaBatch *cb = (PmCudaBatch *)batch;
    PmCudaKern *ck = (PmCudaKern *)kernel;
    PcArg pargs[32];
    if (count > 32) return PM_ARGUMENT;
    for (int i = 0; i < count; i++) {
        memset(&pargs[i], 0, sizeof(PcArg));
        if (args[i].kind == PM_ARG_INT) { pargs[i].kind = PC_ARG_INT; pargs[i].i = args[i].i; }
        else if (args[i].kind == PM_ARG_U32) { pargs[i].kind = PC_ARG_U32; pargs[i].i = args[i].i; }
        else if (args[i].kind == PM_ARG_F32) { pargs[i].kind = PC_ARG_F32; pargs[i].f = args[i].f; }
        else if (args[i].kind == PM_ARG_F64) { pargs[i].kind = PC_ARG_F64; pargs[i].f = args[i].f; }
        else if (args[i].kind == PM_ARG_VIEW) {
            PmCudaBuf *b = (PmCudaBuf *)args[i].buffer;
            if (!b) return PM_ARGUMENT;
            if (b->host_dirty) {
                if (!(b->has_host_hash &&
                      pm_cuda_hash64_words(b->host, b->synced_dl) == b->host_hash)) {
                    pc_upload(b->dev, b->host, b->bytes, cb->stream);
                }
                b->host_dirty = 0;
                b->has_host_hash = 0;
            }
            if (!b->readonly) {
                b->dev_dirty_bytes = b->bytes;
                b->dev_dirty = 1;
            }
            pargs[i].kind = PC_ARG_VIEW;
            pargs[i].data = b->dev + (uint64_t)args[i].offset;
            pargs[i].count = args[i].count;
        }
    }
    PcStatus st;
    if (lanes == 1) st = pc_launch(ck->pk, items, block > 0 ? block : 128, pargs, count, cb->stream);
    else if (lanes == 32) st = pc_launch_warps(ck->pk, items, block >= 32 ? block : 32, pargs, count, cb->stream);
    else st = pc_launch_groups(ck->pk, items, lanes, pargs, count, cb->stream);
    if (st != PC_OK) snprintf(g_pm_err_log, sizeof(g_pm_err_log), "%s", pc_log());
    return (st == PC_OK) ? PM_OK : PM_DEVICE;
}

PmStatus pm_wait(PmBatch batch, double *gpu_seconds) {
    if (!batch) return PM_ARGUMENT;
    PmCudaBatch *cb = (PmCudaBatch *)batch;
    double t0 = pm_cuda_now_ms();
    PcStatus st = g_pm_cuda_ready ? pc_sync_stream(cb->stream) : PC_OK;
    if (gpu_seconds) *gpu_seconds = (pm_cuda_now_ms() - t0) * 1e-3;
    if (st != PC_OK) snprintf(g_pm_err_log, sizeof(g_pm_err_log), "%s", pc_log());
    free(cb);
    return (st == PC_OK) ? PM_OK : PM_DEVICE;
}
