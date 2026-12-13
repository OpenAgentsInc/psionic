/* Firm reason: 5 (C11 native Apple Metal & Linux NVIDIA CUDA runtime for Sesame CSM-1B FP8 backbone+decoder, FP8 KV cache, LoRA hot-swap, WAV I/O, and SafeTensors mmap). */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#endif
#define _POSIX_C_SOURCE 200809L

#include "csm-internal.h"
#if !defined(__APPLE__)
#include "cuda-host.h"
#include <dlfcn.h>
#endif

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define CSM_B_DIM     2048
#define CSM_B_LAYERS  16
#define CSM_B_HEADS   32
#define CSM_B_KVH     8
#define CSM_B_HD      64
#define CSM_B_KVDIM   512
#define CSM_B_INTER   8192
#define CSM_B_MAXSEQ  2048

#define CSM_D_DIM     1024
#define CSM_D_LAYERS  4
#define CSM_D_HEADS   8
#define CSM_D_KVH     2
#define CSM_D_HD      128
#define CSM_D_KVDIM   256
#define CSM_D_INTER   8192
#define CSM_D_MAXSEQ  32

#define CSM_TVOCAB    128256
#define CSM_AVOCAB    2051
#define CSM_NCB       32
#define CSM_MAX_PREFILL_CHUNK 512

/* ---- Common Utilities ---- */

double csm_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

void csm_set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

#if !defined(__APPLE__)
/* ============================================================================
 * Linux NVIDIA CUDA Host Implementation of Pm* API + Portable BLAS SGEMM
 * Dynamically loads libcuda.so.1 / libnvrtc.so via cuda-host.c (zero CUDA headers).
 * Falls back cleanly to host memory when running unit tests on a CPU-only host.
 * ============================================================================ */

typedef void (*OpenBlasSgemmFn)(int, int, int, int, int, int, float, const float *, int, const float *, int, float, float *, int);
static OpenBlasSgemmFn g_sys_sgemm = NULL;
static pthread_once_t g_blas_once = PTHREAD_ONCE_INIT;

static void init_sys_blas(void) {
    const char *libs[] = {"libopenblas.so.0", "libblas.so.3", "libopenblas.so", NULL};
    for (int i = 0; libs[i]; i++) {
        void *h = dlopen(libs[i], RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            void *sym = dlsym(h, "cblas_sgemm");
            if (sym) {
                memcpy(&g_sys_sgemm, &sym, sizeof(sym));
                return;
            }
        }
    }
}

void csm_portable_sgemm(
    enum CBLAS_ORDER order,
    enum CBLAS_TRANSPOSE transA,
    enum CBLAS_TRANSPOSE transB,
    int M, int N, int K,
    float alpha,
    const float *A, int lda,
    const float *B, int ldb,
    float beta,
    float *C, int ldc
) {
    pthread_once(&g_blas_once, init_sys_blas);
    if (g_sys_sgemm) {
        g_sys_sgemm((int)order, (int)transA, (int)transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            if (transA == CblasNoTrans && transB == CblasTrans) {
                const float *ar = A + (size_t)m * (size_t)lda;
                const float *br = B + (size_t)n * (size_t)ldb;
                for (int k = 0; k < K; k++) sum += ar[k] * br[k];
            } else {
                for (int k = 0; k < K; k++) {
                    float av = (transA == CblasNoTrans) ? A[(size_t)m * (size_t)lda + (size_t)k] : A[(size_t)k * (size_t)lda + (size_t)m];
                    float bv = (transB == CblasNoTrans) ? B[(size_t)k * (size_t)ldb + (size_t)n] : B[(size_t)n * (size_t)ldb + (size_t)k];
                    sum += av * bv;
                }
            }
            float prev = (beta == 0.0f) ? 0.0f : (beta * C[(size_t)m * (size_t)ldc + (size_t)n]);
            C[(size_t)m * (size_t)ldc + (size_t)n] = prev + alpha * sum;
        }
    }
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
} CsmCudaBuf;

static inline uint64_t csm_hash64_words(const void *ptr, size_t nbytes) {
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
    PcKernel pk;
    char     name[64];
    int      is_warp_conv;
} CsmCudaKern;

typedef struct {
    PcStream stream;
} CsmCudaBatch;

static int g_pm_cuda_ready = 0;
static int g_pm_cuda_sm = 0;
static char g_pm_dev_name[128] = "Host CPU";
static char g_pm_err_log[512] = "";
static _Atomic size_t g_pm_alloc_bytes = 0;
static PcStream g_pm_default_stream = NULL;

PmStatus pm_open(PmDeviceInfo *info) {
    PcDeviceInfo cdi;
    memset(&cdi, 0, sizeof(cdi));
    if (pc_open(&cdi) == PC_OK) {
        g_pm_cuda_ready = 1;
        g_pm_cuda_sm = cdi.major * 10 + cdi.minor;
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
    g_pm_cuda_ready = 0;
    snprintf(g_pm_dev_name, sizeof(g_pm_dev_name), "Linux Host CPU");
    if (info) {
        memset(info, 0, sizeof(*info));
        snprintf(info->name, sizeof(info->name), "Linux Host CPU");
        info->working_set_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
        info->max_buffer_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    }
    return PM_OK;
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
    if (!g_pm_cuda_ready) { *module = (PmModule)(uintptr_t)1; if (seconds) *seconds = 0.0; return PM_OK; }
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
    CsmCudaKern *ck = (CsmCudaKern *)calloc(1, sizeof(CsmCudaKern));
    if (!ck) return PM_MEMORY;
    snprintf(ck->name, sizeof(ck->name), "%s", name);
    ck->is_warp_conv = (strcmp(name, "mimi_conv1d_causal") == 0 ||
                        strcmp(name, "mimi_conv_transpose1d_causal") == 0) ? 1 : 0;
    if (g_pm_cuda_ready && module != (PmModule)(uintptr_t)1) {
        if (pc_kernel((PcModule)module, name, &ck->pk) != PC_OK) {
            snprintf(g_pm_err_log, sizeof(g_pm_err_log), "pc_kernel(%s): %s", name, pc_log());
            free(ck);
            return PM_COMPILE;
        }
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
    if (g_pm_cuda_ready && module && module != (PmModule)(uintptr_t)1) pc_unload((PcModule)module);
    return PM_OK;
}

PmStatus pm_alloc(size_t bytes, PmBuffer *buffer) {
    if (bytes == 0) bytes = 256;
    size_t aligned = (bytes + 255u) & ~(size_t)255u;
    CsmCudaBuf *b = (CsmCudaBuf *)calloc(1, sizeof(CsmCudaBuf));
    if (!b) return PM_MEMORY;
    b->host = calloc(1, aligned);
    if (!b->host) { free(b); return PM_MEMORY; }
    b->bytes = aligned;
    b->host_dirty = 1;
    if (g_pm_cuda_ready) {
        if (pc_alloc(aligned, &b->dev) != PC_OK) {
            free(b->host); free(b);
            return PM_MEMORY;
        }
        pc_fill(b->dev, 0, aligned / 4u, g_pm_default_stream);
        b->host_dirty = 0;
    }
    atomic_fetch_add_explicit(&g_pm_alloc_bytes, aligned, memory_order_relaxed);
    *buffer = (PmBuffer)b;
    return PM_OK;
}

PmStatus pm_alloc_unset(size_t bytes, PmBuffer *buffer) { return pm_alloc(bytes, buffer); }

PmStatus pm_wrap(void *bytes, size_t length, PmBuffer *buffer) {
    CsmCudaBuf *b = (CsmCudaBuf *)calloc(1, sizeof(CsmCudaBuf));
    if (!b) return PM_MEMORY;
    b->host = bytes;
    b->bytes = length;
    b->wrapped = 1;
    b->host_dirty = 1;
    if (g_pm_cuda_ready) {
        if (pc_alloc(length, &b->dev) != PC_OK) { free(b); return PM_MEMORY; }
    }
    *buffer = (PmBuffer)b;
    return PM_OK;
}

void pm_mark_readonly(PmBuffer buffer) {
    if (!buffer) return;
    CsmCudaBuf *b = (CsmCudaBuf *)buffer;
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
    CsmCudaBuf *b = (CsmCudaBuf *)buffer;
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
    CsmCudaBuf *b = (CsmCudaBuf *)buffer;
    if (g_pm_cuda_ready && b->dev) pc_free(b->dev);
    if (!b->wrapped) free(b->host);
    atomic_fetch_sub_explicit(&g_pm_alloc_bytes, b->bytes, memory_order_relaxed);
    free(b);
    return PM_OK;
}

void *pm_contents(PmBuffer buffer) {
    if (!buffer) return NULL;
    CsmCudaBuf *b = (CsmCudaBuf *)buffer;
    if (g_pm_cuda_ready && b->dev_dirty) {
        size_t dl = (b->dev_dirty_bytes > 0 && b->dev_dirty_bytes < b->bytes) ? b->dev_dirty_bytes : b->bytes;
        pc_download(b->host, b->dev, dl, g_pm_default_stream);
        pc_sync_stream(g_pm_default_stream);
        b->dev_dirty = 0;
        b->dev_dirty_bytes = 0;
        if (!b->readonly && b->bytes > 262144u) {
            b->synced_dl = dl;
            b->host_hash = csm_hash64_words(b->host, dl);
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

static void csm_buf_write(PmBuffer buffer, size_t byte_off, const void *src, size_t nbytes) {
    if (!buffer || !src || nbytes == 0) return;
    CsmCudaBuf *b = (CsmCudaBuf *)buffer;
    if (byte_off + nbytes > b->bytes) return;
    memcpy((uint8_t *)b->host + byte_off, src, nbytes);
    if (g_pm_cuda_ready) {
        if (b->host_dirty) {
            pc_upload(b->dev, b->host, b->bytes, g_pm_default_stream);
            b->host_dirty = 0;
            b->has_host_hash = 0;
        } else {
            pc_upload(b->dev + byte_off, src, nbytes, g_pm_default_stream);
        }
    }
}

static void csm_buf_read(PmBuffer buffer, size_t byte_off, void *dst, size_t nbytes) {
    if (!buffer || !dst || nbytes == 0) return;
    CsmCudaBuf *b = (CsmCudaBuf *)buffer;
    if (byte_off + nbytes > b->bytes) return;
    if (g_pm_cuda_ready && b->dev_dirty) {
        pc_download(dst, b->dev + byte_off, nbytes, g_pm_default_stream);
        pc_sync_stream(g_pm_default_stream);
        memcpy((uint8_t *)b->host + byte_off, dst, nbytes);
        return;
    }
    memcpy(dst, (const uint8_t *)b->host + byte_off, nbytes);
}

PmStatus pm_begin(PmBatch *batch) {
    CsmCudaBatch *cb = (CsmCudaBatch *)calloc(1, sizeof(CsmCudaBatch));
    if (!cb) return PM_MEMORY;
    cb->stream = g_pm_default_stream;
    *batch = (PmBatch)cb;
    return PM_OK;
}

PmStatus pm_begin_concurrent(PmBatch *batch) { return pm_begin(batch); }
void pm_barrier(PmBatch batch) { (void)batch; /* CUDA stream executes sequentially in launch order */ }

PmStatus pm_launch(PmBatch batch, PmKernel kernel, int64_t items, int lanes, int block, const PmArg *args, int count) {
    if (!batch || !kernel) return PM_ARGUMENT;
    if (items <= 0) return PM_OK;
    if (!g_pm_cuda_ready) return PM_OK;
    CsmCudaBatch *cb = (CsmCudaBatch *)batch;
    CsmCudaKern *ck = (CsmCudaKern *)kernel;
    PcArg pargs[32];
    if (count > 32) return PM_ARGUMENT;
    for (int i = 0; i < count; i++) {
        memset(&pargs[i], 0, sizeof(PcArg));
        if (args[i].kind == PM_ARG_INT) { pargs[i].kind = PC_ARG_INT; pargs[i].i = args[i].i; }
        else if (args[i].kind == PM_ARG_U32) { pargs[i].kind = PC_ARG_U32; pargs[i].i = args[i].i; }
        else if (args[i].kind == PM_ARG_F32) { pargs[i].kind = PC_ARG_F32; pargs[i].f = args[i].f; }
        else if (args[i].kind == PM_ARG_F64) { pargs[i].kind = PC_ARG_F64; pargs[i].f = args[i].f; }
        else if (args[i].kind == PM_ARG_VIEW) {
            CsmCudaBuf *b = (CsmCudaBuf *)args[i].buffer;
            if (!b) return PM_ARGUMENT;
            size_t end_b = (size_t)args[i].offset + (size_t)args[i].count * 4u;
            if (end_b > b->bytes) end_b = b->bytes;
            if (b->host_dirty) {
                if (!(b->has_host_hash &&
                      csm_hash64_words(b->host, b->synced_dl) == b->host_hash)) {
                    pc_upload(b->dev, b->host, b->bytes, cb->stream);
                }
                b->host_dirty = 0;
                b->has_host_hash = 0;
            }
            if (!b->readonly) {
                if (!b->dev_dirty || end_b > b->dev_dirty_bytes) b->dev_dirty_bytes = end_b;
                b->dev_dirty = 1;
            }
            pargs[i].kind = PC_ARG_VIEW;
            pargs[i].data = b->dev + (uint64_t)args[i].offset;
            pargs[i].count = args[i].count;
        }
    }
    PcStatus st;
    if (ck->is_warp_conv) st = pc_launch_warps(ck->pk, items, 256, pargs, count, cb->stream);
    else if (lanes == 1) st = pc_launch(ck->pk, items, block > 0 ? block : 128, pargs, count, cb->stream);
    else if (lanes == 32) st = pc_launch_warps(ck->pk, items, block >= 32 ? block : 32, pargs, count, cb->stream);
    else st = pc_launch_groups(ck->pk, items, lanes, pargs, count, cb->stream);
    return (st == PC_OK) ? PM_OK : PM_DEVICE;
}

PmStatus pm_wait(PmBatch batch, double *gpu_seconds) {
    if (!batch) return PM_ARGUMENT;
    CsmCudaBatch *cb = (CsmCudaBatch *)batch;
    double t0 = csm_now_ms();
    PcStatus st = g_pm_cuda_ready ? pc_sync_stream(cb->stream) : PC_OK;
    if (gpu_seconds) *gpu_seconds = (csm_now_ms() - t0) * 1e-3;
    free(cb);
    return (st == PC_OK) ? PM_OK : PM_DEVICE;
}

/* ---- Embedded Zero-Header NVRTC CUDA Kernels for CSM-1B (FP8 E4M3 + BF16 + Q8S + FP8 KV) + Mimi + Smart Turn ---- */
static const char *g_csm_cuda_src =
"typedef unsigned char u8;\n"
"typedef signed char s8;\n"
"typedef unsigned short u16;\n"
"typedef unsigned int u32;\n"
"typedef long long i64;\n"
"struct V_u8  { u8 *data; i64 count; };\n"
"struct V_u16 { u16 *data; i64 count; };\n"
"struct V_u32 { u32 *data; i64 count; };\n"
"struct V_f32 { float *data; i64 count; };\n"
"\n"
"__device__ __forceinline__ float d_bf16(u16 h) { return __uint_as_float(((u32)h) << 16); }\n"
"__device__ __forceinline__ float d_f16(u16 h) {\n"
"    u32 sign = ((u32)(h & 0x8000u)) << 16;\n"
"    u32 exp = (h >> 10) & 0x1fu;\n"
"    u32 man = h & 0x03ffu;\n"
"    if (exp == 0u) {\n"
"        if (man == 0u) return __uint_as_float(sign);\n"
"        float m = (float)man * (1.0f / 16777216.0f);\n"
"        return sign ? -m : m;\n"
"    }\n"
"    if (exp == 31u) return __uint_as_float(sign | 0x7f800000u | (man << 13));\n"
"    return __uint_as_float(sign | ((exp + 112u) << 23) | (man << 13));\n"
"}\n"
"__device__ __forceinline__ u16 d_f32_to_f16(float x) {\n"
"    u32 b = __float_as_uint(x);\n"
"    u32 sign = (b >> 16) & 0x8000u;\n"
"    int exp = (int)((b >> 23) & 0xffu) - 127 + 15;\n"
"    u32 man = b & 0x7fffffu;\n"
"    if (exp <= 0) return (u16)sign;\n"
"    if (exp >= 31) return (u16)(sign | 0x7bffu);\n"
"    return (u16)(sign | ((u32)exp << 10) | (man >> 13));\n"
"}\n"
"__device__ __forceinline__ float d_e4m3(u32 c_in) {\n"
"    u32 c = c_in & 0xffu;\n"
"    u32 sign = (c & 0x80u) << 24;\n"
"    u32 exp = (c >> 3) & 0x0fu;\n"
"    u32 man = c & 0x07u;\n"
"    if (exp == 0u) {\n"
"        if (man == 0u) return __uint_as_float(sign);\n"
"        float m = (float)man * 0.001953125f;\n"
"        return sign ? -m : m;\n"
"    }\n"
"    if (exp == 15u && man == 7u) return sign ? -448.0f : 448.0f;\n"
"    return __uint_as_float(sign | ((exp + 120u) << 23) | (man << 20));\n"
"}\n"
"__device__ __forceinline__ u32 d_to_e4m3(float x) {\n"
"    u32 bits = __float_as_uint(x);\n"
"    u32 sign = (bits >> 24) & 0x80u;\n"
"    float ax = fabsf(x);\n"
"    if (!(ax > 0.0f)) return sign;\n"
"    if (ax >= 448.0f) return sign | 0x7eu;\n"
"    if (ax < 0.0009765625f) return sign;\n"
"    if (ax < 0.015625f) {\n"
"        int m = __float2int_rn(ax * 512.0f);\n"
"        if (m <= 0) return sign;\n"
"        if (m >= 8) return sign | 0x08u;\n"
"        return sign | (u32)m;\n"
"    }\n"
"    u32 abits = bits & 0x7fffffffu;\n"
"    int e4 = (int)(abits >> 23) - 120;\n"
"    u32 mant23 = abits & 0x7fffffu;\n"
"    u32 m3 = mant23 >> 20;\n"
"    u32 rem = mant23 & 0xfffffu;\n"
"    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) { m3++; if (m3 == 8u) { m3 = 0u; e4++; } }\n"
"    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) return sign | 0x7eu;\n"
"    return sign | ((u32)e4 << 3) | m3;\n"
"}\n"
"__device__ __forceinline__ float d_gelu(float x) {\n"
"    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));\n"
"}\n"
"\n"
"extern \"C\" __global__ void csm_rmsnorm_f32(i64 n_items, i64 rows, i64 dim, float eps, V_f32 x, V_f32 w, V_f32 out) {\n"
"    i64 r = blockIdx.x;\n"
"    if (r >= n_items || r >= rows) return;\n"
"    int tid = threadIdx.x;\n"
"    __shared__ float s_ss[4];\n"
"    const float *xr = x.data + r * dim;\n"
"    float ss = 0.0f;\n"
"    for (int c = tid; c < (int)dim; c += 128) { float v = xr[c]; ss += v * v; }\n"
"    for (int m = 16; m >= 1; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);\n"
"    if ((tid & 31) == 0) s_ss[tid >> 5] = ss;\n"
"    __syncthreads();\n"
"    if (tid < 32) {\n"
"        float v = (tid < 4) ? s_ss[tid] : 0.0f;\n"
"        v += __shfl_xor_sync(0xffffffffu, v, 2); v += __shfl_xor_sync(0xffffffffu, v, 1);\n"
"        if (tid == 0) s_ss[0] = rsqrtf(v / (float)dim + eps);\n"
"    }\n"
"    __syncthreads();\n"
"    float inv = s_ss[0];\n"
"    float *orow = out.data + r * dim;\n"
"    for (int c = tid; c < (int)dim; c += 128) orow[c] = xr[c] * inv * w.data[c];\n"
"}\n"
"\n"
"__device__ __forceinline__ void d_e4m3x4(u32 pk, float &o0, float &o1, float &o2, float &o3) {\n"
"#if __CUDA_ARCH__ >= 890\n"
"    u32 f01, f23;\n"
"    unsigned short lo = (unsigned short)(pk & 0xffffu);\n"
"    unsigned short hi = (unsigned short)(pk >> 16);\n"
"    asm(\"cvt.rn.f16x2.e4m3x2 %0, %1;\" : \"=r\"(f01) : \"h\"(lo));\n"
"    asm(\"cvt.rn.f16x2.e4m3x2 %0, %1;\" : \"=r\"(f23) : \"h\"(hi));\n"
"    unsigned short h0 = (unsigned short)(f01 & 0xffffu), h1 = (unsigned short)(f01 >> 16);\n"
"    unsigned short h2 = (unsigned short)(f23 & 0xffffu), h3 = (unsigned short)(f23 >> 16);\n"
"    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(o0) : \"h\"(h0));\n"
"    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(o1) : \"h\"(h1));\n"
"    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(o2) : \"h\"(h2));\n"
"    asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(o3) : \"h\"(h3));\n"
"#else\n"
"    o0 = d_e4m3(pk); o1 = d_e4m3(pk >> 8); o2 = d_e4m3(pk >> 16); o3 = d_e4m3(pk >> 24);\n"
"#endif\n"
"}\n"
"/* Native FP8 E4M3 MatVec (nb = 1..2 tokens, 16 rows per 256-thread CTA, single-barrier parallel x quant) */\n"
"extern \"C\" __global__ __launch_bounds__(256, 2) void csm_matvec_fp8(\n"
"    i64 n_ctas, i64 rows, i64 cols, i64 nb, i64 add, V_u32 qs, V_u16 ds, V_f32 x, V_f32 out\n"
") {\n"
"    i64 cta = blockIdx.x;\n"
"    if (cta >= n_ctas) return;\n"
"    int tid = threadIdx.x;\n"
"    int wid = tid >> 5, lane = tid & 31;\n"
"    __shared__ u32 sx_pk[2][2048];\n"
"    __shared__ float sx_sc[2][64];\n"
"    int groups = (int)(cols >> 7);\n"
"    int qwords = (int)(cols >> 2);\n"
"    int nbt = (int)nb <= 2 ? (int)nb : 2;\n"
"    /* All 8 warps quantize x across groups in parallel -> ONLY ONE __syncthreads() per matvec! */\n"
"    for (int g = wid; g < groups; g += 8) {\n"
"        for (int t = 0; t < nbt; t++) {\n"
"            float4 vx = reinterpret_cast<const float4 *>(x.data + (i64)t * cols + g * 128)[lane];\n"
"            float amax = fmaxf(fmaxf(fabsf(vx.x), fabsf(vx.y)), fmaxf(fabsf(vx.z), fabsf(vx.w)));\n"
"            for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));\n"
"            float xsc = amax / 448.0f;\n"
"            float xinv = (xsc > 0.0f) ? (1.0f / xsc) : 0.0f;\n"
"            sx_pk[t][g * 32 + lane] = d_to_e4m3(vx.x * xinv) | (d_to_e4m3(vx.y * xinv) << 8) |\n"
"                                      (d_to_e4m3(vx.z * xinv) << 16) | (d_to_e4m3(vx.w * xinv) << 24);\n"
"            if (lane == 0) sx_sc[t][g] = xsc;\n"
"        }\n"
"    }\n"
"    __syncthreads();\n"
"    i64 r0 = cta * 16 + wid * 2, r1 = r0 + 1;\n"
"    if (r0 >= rows) return;\n"
"    int hr1 = (r1 < rows);\n"
"    float acc0_0 = 0.0f, acc0_1 = 0.0f, acc1_0 = 0.0f, acc1_1 = 0.0f;\n"
"    const u32 *wq0 = qs.data + r0 * qwords;\n"
"    const u32 *wq1 = hr1 ? (qs.data + r1 * qwords) : wq0;\n"
"    const u16 *wd0 = ds.data + r0 * groups;\n"
"    const u16 *wd1 = hr1 ? (ds.data + r1 * groups) : wd0;\n"
"    for (int g = 0; g < groups; g++) {\n"
"        u32 ww0 = wq0[g * 32 + lane];\n"
"        u32 ww1 = hr1 ? wq1[g * 32 + lane] : 0u;\n"
"        float ws0 = d_f16(wd0[g]);\n"
"        float ws1 = hr1 ? d_f16(wd1[g]) : 0.0f;\n"
"        float w00, w01, w02, w03, w10, w11, w12, w13;\n"
"        d_e4m3x4(ww0, w00, w01, w02, w03);\n"
"        if (hr1) d_e4m3x4(ww1, w10, w11, w12, w13);\n"
"        float q0, q1, q2, q3;\n"
"        d_e4m3x4(sx_pk[0][g * 32 + lane], q0, q1, q2, q3);\n"
"        float sc0 = sx_sc[0][g];\n"
"        acc0_0 += (w00 * q0 + w01 * q1 + w02 * q2 + w03 * q3) * (ws0 * sc0);\n"
"        if (hr1) acc1_0 += (w10 * q0 + w11 * q1 + w12 * q2 + w13 * q3) * (ws1 * sc0);\n"
"        if (nbt > 1) {\n"
"            float p0, p1, p2, p3;\n"
"            d_e4m3x4(sx_pk[1][g * 32 + lane], p0, p1, p2, p3);\n"
"            float sc1 = sx_sc[1][g];\n"
"            acc0_1 += (w00 * p0 + w01 * p1 + w02 * p2 + w03 * p3) * (ws0 * sc1);\n"
"            if (hr1) acc1_1 += (w10 * p0 + w11 * p1 + w12 * p2 + w13 * p3) * (ws1 * sc1);\n"
"        }\n"
"    }\n"
"    for (int m = 16; m >= 1; m >>= 1) {\n"
"        acc0_0 += __shfl_xor_sync(0xffffffffu, acc0_0, m);\n"
"        acc1_0 += __shfl_xor_sync(0xffffffffu, acc1_0, m);\n"
"        if (nbt > 1) {\n"
"            acc0_1 += __shfl_xor_sync(0xffffffffu, acc0_1, m);\n"
"            acc1_1 += __shfl_xor_sync(0xffffffffu, acc1_1, m);\n"
"        }\n"
"    }\n"
"    if (lane == 0) {\n"
"        out.data[r0] = add ? (out.data[r0] + acc0_0) : acc0_0;\n"
"        if (hr1) out.data[r1] = add ? (out.data[r1] + acc1_0) : acc1_0;\n"
"        if (nbt > 1) {\n"
"            out.data[rows + r0] = add ? (out.data[rows + r0] + acc0_1) : acc0_1;\n"
"            if (hr1) out.data[rows + r1] = add ? (out.data[rows + r1] + acc1_1) : acc1_1;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"/* Native Batched FP8 E4M3 Tensor Core GEMM (64x32 tile per 128-thread CTA, m16n8k32 e4m3 MMA on sm_89+) */\n"
"extern \"C\" __global__ void csm_gemm_fp8(\n"
"    i64 n_tiles, i64 rows, i64 cols, i64 n_tok, i64 add, V_u32 qs, V_u16 ds, V_f32 x, V_f32 out\n"
") {\n"
"    i64 item = blockIdx.x;\n"
"    if (item >= n_tiles) return;\n"
"    i64 r_tiles = (rows + 31) >> 5;\n"
"    i64 m0 = (item / r_tiles) * 64;\n"
"    i64 n0 = (item % r_tiles) * 32;\n"
"    int tid = threadIdx.x;\n"
"    int warp_id = tid >> 5; /* 0..3 -> 4 warp rows x 16 = 64 */\n"
"    int lane = tid & 31;\n"
"    int warp_m = warp_id * 16;\n"
"    int gid = lane >> 2, tig = lane & 3;\n"
"    __shared__ u32 sm_a[64][36];\n"
"    __shared__ u32 sm_b[32][36];\n"
"    __shared__ float sm_as[64];\n"
"    __shared__ float sm_bs[32];\n"
"    float total[4][4];\n"
"    for (int ni = 0; ni < 4; ni++) for (int k = 0; k < 4; k++) total[ni][k] = 0.0f;\n"
"    int groups = (int)(cols >> 7);\n"
"    int qwords = (int)(cols >> 2);\n"
"    for (int g = 0; g < groups; g++) {\n"
"        /* Quantize 64 rows of x[:, g*128..(g+1)*128) dynamically using 4 warps */\n"
"        for (int r = warp_id; r < 64; r += 4) {\n"
"            i64 gm = m0 + r;\n"
"            float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;\n"
"            if (gm < n_tok) {\n"
"                const float *xp = x.data + gm * cols + g * 128 + lane * 4;\n"
"                x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];\n"
"            }\n"
"            float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));\n"
"            for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));\n"
"            float sc = amax / 448.0f;\n"
"            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;\n"
"            if (lane == 0) sm_as[r] = sc;\n"
"            sm_a[r][lane] = d_to_e4m3(x0*inv) | (d_to_e4m3(x1*inv)<<8) | (d_to_e4m3(x2*inv)<<16) | (d_to_e4m3(x3*inv)<<24);\n"
"        }\n"
"        for (int idx = tid; idx < 1024; idx += 128) {\n"
"            int r = idx >> 5, c = idx & 31;\n"
"            i64 gn = n0 + r;\n"
"            sm_b[r][c] = (gn < rows) ? qs.data[gn * qwords + g * 32 + c] : 0u;\n"
"        }\n"
"        if (tid < 32) {\n"
"            i64 gn = n0 + tid;\n"
"            sm_bs[tid] = (gn < rows) ? d_f16(ds.data[gn * groups + g]) : 0.0f;\n"
"        }\n"
"        __syncthreads();\n"
"#if __CUDA_ARCH__ >= 890\n"
"        float sub[4][4];\n"
"        for (int ni = 0; ni < 4; ni++) { sub[ni][0]=0; sub[ni][1]=0; sub[ni][2]=0; sub[ni][3]=0; }\n"
"        for (int ks = 0; ks < 4; ks++) {\n"
"            int co = ks * 8;\n"
"            u32 a0 = sm_a[warp_m + gid][co + tig], a1 = sm_a[warp_m + gid + 8][co + tig];\n"
"            u32 a2 = sm_a[warp_m + gid][co + 4 + tig], a3 = sm_a[warp_m + gid + 8][co + 4 + tig];\n"
"            for (int ni = 0; ni < 4; ni++) {\n"
"                int nb = ni * 8 + gid;\n"
"                u32 b0 = sm_b[nb][co + tig], b1 = sm_b[nb][co + 4 + tig];\n"
"                asm volatile(\n"
"                    \"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 \"\n"
"                    \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
"                    : \"+f\"(sub[ni][0]), \"+f\"(sub[ni][1]), \"+f\"(sub[ni][2]), \"+f\"(sub[ni][3])\n"
"                    : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n"
"            }\n"
"        }\n"
"        float sa0 = sm_as[warp_m + gid], sa1 = sm_as[warp_m + gid + 8];\n"
"        for (int ni = 0; ni < 4; ni++) {\n"
"            int nc0 = ni * 8 + tig * 2;\n"
"            float sb0 = sm_bs[nc0], sb1 = sm_bs[nc0 + 1];\n"
"            total[ni][0] += sub[ni][0]*(sa0*sb0); total[ni][1] += sub[ni][1]*(sa0*sb1);\n"
"            total[ni][2] += sub[ni][2]*(sa1*sb0); total[ni][3] += sub[ni][3]*(sa1*sb1);\n"
"        }\n"
"#else\n"
"        for (int ni = 0; ni < 4; ni++) {\n"
"            int nc0 = ni * 8 + tig * 2;\n"
"            int rm0 = warp_m + gid, rm1 = warp_m + gid + 8;\n"
"            float s00=0,s01=0,s10=0,s11=0;\n"
"            for (int c = 0; c < 32; c++) {\n"
"                u32 aw0=sm_a[rm0][c], aw1=sm_a[rm1][c], bw0=sm_b[nc0][c], bw1=sm_b[nc0+1][c];\n"
"                for (int b = 0; b < 32; b += 8) {\n"
"                    float x0=d_e4m3(aw0>>b), x1=d_e4m3(aw1>>b), w0=d_e4m3(bw0>>b), w1=d_e4m3(bw1>>b);\n"
"                    s00+=x0*w0; s01+=x0*w1; s10+=x1*w0; s11+=x1*w1;\n"
"                }\n"
"            }\n"
"            float sa0=sm_as[rm0], sa1=sm_as[rm1], sb0=sm_bs[nc0], sb1=sm_bs[nc0+1];\n"
"            total[ni][0]+=s00*(sa0*sb0); total[ni][1]+=s01*(sa0*sb1);\n"
"            total[ni][2]+=s10*(sa1*sb0); total[ni][3]+=s11*(sa1*sb1);\n"
"        }\n"
"#endif\n"
"        __syncthreads();\n"
"    }\n"
"    for (int ni = 0; ni < 4; ni++) {\n"
"        i64 r0 = m0 + warp_m + gid, r1 = r0 + 8;\n"
"        i64 c0 = n0 + ni * 8 + tig * 2, c1 = c0 + 1;\n"
"        if (r0 < n_tok && c0 < rows) out.data[r0*rows+c0] = add ? (out.data[r0*rows+c0]+total[ni][0]) : total[ni][0];\n"
"        if (r0 < n_tok && c1 < rows) out.data[r0*rows+c1] = add ? (out.data[r0*rows+c1]+total[ni][1]) : total[ni][1];\n"
"        if (r1 < n_tok && c0 < rows) out.data[r1*rows+c0] = add ? (out.data[r1*rows+c0]+total[ni][2]) : total[ni][2];\n"
"        if (r1 < n_tok && c1 < rows) out.data[r1*rows+c1] = add ? (out.data[r1*rows+c1]+total[ni][3]) : total[ni][3];\n"
"    }\n"
"}\n"
"\n"
"extern \"C\" __global__ void csm_gemm_bf16(i64 n_tiles, i64 rows, i64 cols, i64 n_tok, i64 add, V_u16 w, V_f32 x, V_f32 out) {\n"
"    i64 item = blockIdx.x; if (item >= n_tiles) return;\n"
"    i64 r_tiles = (rows + 31) >> 5;\n"
"    i64 t0 = (item / r_tiles) * 64, r0 = (item % r_tiles) * 32;\n"
"    int nt_loc = (int)(n_tok - t0);\n"
"    if (nt_loc > 0 && nt_loc <= 8 && (cols & 3) == 0) {\n"
"        int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, c4 = (int)(cols >> 2);\n"
"        for (int dr = 0; dr < 8; dr += 2) {\n"
"            i64 ra = r0 + wid * 8 + dr, rb = ra + 1;\n"
"            if (ra >= rows) break;\n"
"            int hrb = (rb < rows);\n"
"            float aa[8], ab[8];\n"
"            for (int t = 0; t < nt_loc; t++) { aa[t] = 0.0f; ab[t] = 0.0f; }\n"
"            const uint2 *wa2 = reinterpret_cast<const uint2 *>(w.data + ra * cols);\n"
"            const uint2 *wb2 = hrb ? reinterpret_cast<const uint2 *>(w.data + rb * cols) : wa2;\n"
"            for (int k4 = lane; k4 < c4; k4 += 32) {\n"
"                uint2 ua = wa2[k4], ub = hrb ? wb2[k4] : make_uint2(0u, 0u);\n"
"                float wa0 = d_bf16((u16)(ua.x & 0xffffu)), wa1 = d_bf16((u16)(ua.x >> 16));\n"
"                float wa2f = d_bf16((u16)(ua.y & 0xffffu)), wa3 = d_bf16((u16)(ua.y >> 16));\n"
"                float wb0 = d_bf16((u16)(ub.x & 0xffffu)), wb1 = d_bf16((u16)(ub.x >> 16));\n"
"                float wb2f = d_bf16((u16)(ub.y & 0xffffu)), wb3 = d_bf16((u16)(ub.y >> 16));\n"
"                for (int t = 0; t < nt_loc; t++) {\n"
"                    float4 vx = reinterpret_cast<const float4 *>(x.data + (t0 + t) * cols)[k4];\n"
"                    aa[t] += wa0*vx.x + wa1*vx.y + wa2f*vx.z + wa3*vx.w;\n"
"                    if (hrb) ab[t] += wb0*vx.x + wb1*vx.y + wb2f*vx.z + wb3*vx.w;\n"
"                }\n"
"            }\n"
"            for (int t = 0; t < nt_loc; t++) {\n"
"                float sa = aa[t], sb = ab[t];\n"
"                for (int m = 16; m >= 1; m >>= 1) { sa += __shfl_xor_sync(0xffffffffu, sa, m); sb += __shfl_xor_sync(0xffffffffu, sb, m); }\n"
"                if (lane == 0) {\n"
"                    i64 base = (t0 + t) * rows;\n"
"                    out.data[base + ra] = add ? (out.data[base + ra] + sa) : sa;\n"
"                    if (hrb) out.data[base + rb] = add ? (out.data[base + rb] + sb) : sb;\n"
"                }\n"
"            }\n"
"        }\n"
"        return;\n"
"    }\n"
"    int tid = threadIdx.x;\n"
"    for (int e = tid; e < 2048; e += 128) {\n"
"        i64 t = t0 + (e >> 5), r = r0 + (e & 31);\n"
"        if (t < n_tok && r < rows) {\n"
"            float s = 0.0f;\n"
"            const float *xr = x.data + t * cols;\n"
"            const u16 *wr = w.data + r * cols;\n"
"            for (int k = 0; k < (int)cols; k++) s += xr[k] * d_bf16(wr[k]);\n"
"            out.data[t * rows + r] = add ? (out.data[t * rows + r] + s) : s;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"extern \"C\" __global__ void csm_matvec_bf16(i64 n_groups, i64 rows, i64 cols, i64 add, V_u16 w, V_f32 x, V_f32 out) {\n"
"    int sg = threadIdx.x >> 5, lane = threadIdx.x & 31;\n"
"    i64 r0 = (i64)blockIdx.x * 8 + sg * 2;\n"
"    if (r0 >= rows) return;\n"
"    for (int dr = 0; dr < 2 && (r0 + dr) < rows; dr++) {\n"
"        i64 r = r0 + dr;\n"
"        float s = 0.0f;\n"
"        for (int k = lane; k < (int)cols; k += 32) s += x.data[k] * d_bf16(w.data[r * cols + k]);\n"
"        for (int m = 16; m >= 1; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);\n"
"        if (lane == 0) out.data[r] = add ? (out.data[r] + s) : s;\n"
"    }\n"
"}\n"
"\n"
"extern \"C\" __global__ void csm_proj2_q8s(i64 n_warps, i64 rows, i64 cols, i64 nb, V_u32 qs, V_u16 ds, V_f32 x, V_f32 out) {\n"
"    i64 w_idx = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    if (w_idx >= n_warps) return;\n"
"    i64 r0 = w_idx * 2;\n"
"    int blocks = (int)(cols >> 5);\n"
"    for (int dr = 0; dr < 2 && (r0 + dr) < rows; dr++) {\n"
"        i64 r = r0 + dr;\n"
"        for (int t = 0; t < (int)nb; t++) {\n"
"            float s = 0.0f;\n"
"            for (int b = lane; b < blocks; b += 32) {\n"
"                float d = d_f16(ds.data[r * blocks + b]);\n"
"                const u32 *qp = qs.data + (r * blocks + b) * 8;\n"
"                const float *xp = x.data + (i64)t * cols + b * 32;\n"
"                float bs = 0.0f;\n"
"                for (int w = 0; w < 8; w++) {\n"
"                    u32 pk = qp[w];\n"
"                    bs += (float)(s8)(pk & 0xffu) * xp[w*4+0] + (float)(s8)((pk>>8)&0xffu) * xp[w*4+1] +\n"
"                          (float)(s8)((pk>>16)&0xffu) * xp[w*4+2] + (float)(s8)((pk>>24)&0xffu) * xp[w*4+3];\n"
"                }\n"
"                s += bs * d;\n"
"            }\n"
"            for (int m = 16; m >= 1; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);\n"
"            if (lane == 0) out.data[(i64)t * rows + r] = s;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"extern \"C\" __global__ void csm_gemm_q8s(i64 n_tiles, i64 rows, i64 cols, i64 n_tok, i64 add, V_u32 qs, V_u16 ds, V_f32 x, V_f32 out) {\n"
"    i64 item = blockIdx.x; if (item >= n_tiles) return;\n"
"    i64 rt = (rows + 31) >> 5; i64 t0 = (item / rt) * 64, r0 = (item % rt) * 32;\n"
"    int blocks = (int)(cols >> 5);\n"
"    for (int e = threadIdx.x; e < 2048; e += 128) {\n"
"        i64 t = t0 + (e >> 5), r = r0 + (e & 31);\n"
"        if (t < n_tok && r < rows) {\n"
"            float s = 0.0f;\n"
"            for (int b = 0; b < blocks; b++) {\n"
"                float d = d_f16(ds.data[r * blocks + b]);\n"
"                const u32 *qp = qs.data + (r * blocks + b) * 8;\n"
"                const float *xp = x.data + t * cols + b * 32;\n"
"                float bs = 0.0f;\n"
"                for (int w = 0; w < 8; w++) {\n"
"                    u32 pk = qp[w];\n"
"                    bs += (float)(s8)(pk&0xffu)*xp[w*4] + (float)(s8)((pk>>8)&0xffu)*xp[w*4+1] +\n"
"                          (float)(s8)((pk>>16)&0xffu)*xp[w*4+2] + (float)(s8)((pk>>24)&0xffu)*xp[w*4+3];\n"
"                }\n"
"                s += bs * d;\n"
"            }\n"
"            out.data[t * rows + r] = add ? (out.data[t * rows + r] + s) : s;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"extern \"C\" __global__ void csm_matvec_q8_0(i64 n, i64 r, i64 c, i64 a, V_u16 w, V_f32 x, V_f32 o) { (void)n;(void)r;(void)c;(void)a;(void)w;(void)x;(void)o; }\n"
"extern \"C\" __global__ void csm_gemm_q8_0(i64 n, i64 r, i64 c, i64 t, i64 a, V_u16 w, V_f32 x, V_f32 o) { (void)n;(void)r;(void)c;(void)t;(void)a;(void)w;(void)x;(void)o; }\n"
"\n"
"extern \"C\" __global__ void csm_rope_interleaved(i64 n_items, i64 heads, i64 hd, i64 pos_off, V_f32 cos_t, V_f32 sin_t, V_f32 buf) {\n"
"    i64 it = (i64)blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (it >= n_items) return;\n"
"    i64 t = it / heads, h = it % heads, half = hd >> 1;\n"
"    i64 pos = pos_off + t;\n"
"    float *v = buf.data + (t * heads + h) * hd;\n"
"    const float *cs = cos_t.data + pos * half, *sn = sin_t.data + pos * half;\n"
"    for (int j = 0; j < (int)half; j++) {\n"
"        float x0 = v[2*j], x1 = v[2*j+1];\n"
"        v[2*j] = x0*cs[j] - x1*sn[j]; v[2*j+1] = x0*sn[j] + x1*cs[j];\n"
"    }\n"
"}\n"
"\n"
"extern \"C\" __global__ void csm_kv_store(i64 n_items, i64 pos_off, i64 kv_dim, V_f32 ki, V_f32 vi, V_f32 kc, V_f32 vc) {\n"
"    i64 it = (i64)blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (it >= n_items) return;\n"
"    kc.data[pos_off * kv_dim + it] = ki.data[it];\n"
"    vc.data[pos_off * kv_dim + it] = vi.data[it];\n"
"}\n"
"\n"
"/* Native FP8 E4M3 KV Store: 1 warp per (t, kv_head) quantizes hd=64 into E4M3 bytes + F16 scale at byte 1048576 */\n"
"extern \"C\" __global__ void csm_kv_store_fp8(i64 n_warps, i64 pos_off, i64 kv_heads, i64 hd, V_f32 ki, V_f32 vi, V_u8 kc, V_u8 vc) {\n"
"    i64 w_idx = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    if (w_idx >= n_warps) return;\n"
"    i64 t = w_idx / kv_heads, h = w_idx % kv_heads;\n"
"    i64 kv_dim = kv_heads * hd;\n"
"    i64 pos = pos_off + t;\n"
"    const float *kp = ki.data + t * kv_dim + h * hd;\n"
"    const float *vp = vi.data + t * kv_dim + h * hd;\n"
"    float k0 = kp[lane], k1 = kp[lane + 32], v0 = vp[lane], v1 = vp[lane + 32];\n"
"    float km = fmaxf(fabsf(k0), fabsf(k1)), vm = fmaxf(fabsf(v0), fabsf(v1));\n"
"    for (int m = 16; m >= 1; m >>= 1) {\n"
"        km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, m));\n"
"        vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, m));\n"
"    }\n"
"    float ks = km / 448.0f, vs = vm / 448.0f;\n"
"    float kinv = (ks > 0.0f) ? (1.0f / ks) : 0.0f, vinv = (vs > 0.0f) ? (1.0f / vs) : 0.0f;\n"
"    u8 *kd = kc.data + pos * kv_dim + h * hd;\n"
"    u8 *vd = vc.data + pos * kv_dim + h * hd;\n"
"    kd[lane] = (u8)d_to_e4m3(k0 * kinv); kd[lane + 32] = (u8)d_to_e4m3(k1 * kinv);\n"
"    vd[lane] = (u8)d_to_e4m3(v0 * vinv); vd[lane + 32] = (u8)d_to_e4m3(v1 * vinv);\n"
"    if (lane == 0) {\n"
"        u16 *ksc = (u16 *)(kc.data + 1048576); u16 *vsc = (u16 *)(vc.data + 1048576);\n"
"        ksc[pos * kv_heads + h] = d_f32_to_f16(ks);\n"
"        vsc[pos * kv_heads + h] = d_f32_to_f16(vs);\n"
"    }\n"
"}\n"
"\n"
"extern \"C\" __global__ void csm_gqa_prefill(i64 n_items, i64 n_tok, i64 pos_off, i64 qh, i64 kvh, i64 hd, V_f32 q, V_f32 kc, V_f32 vc, V_f32 out) {\n"
"    i64 it = (i64)blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (it >= n_items) return;\n"
"    i64 t = it / qh, h = it % qh, kh = (h * kvh) / qh;\n"
"    i64 qd = qh * hd, kvd = kvh * hd, max_p = pos_off + t;\n"
"    const float *qv = q.data + t * qd + h * hd;\n"
"    float sc = rsqrtf((float)hd), best = -1e30f, denom = 0.0f;\n"
"    float acc[128]; for (int d = 0; d < (int)hd; d++) acc[d] = 0.0f;\n"
"    for (i64 p = 0; p <= max_p; p++) {\n"
"        const float *kv = kc.data + p * kvd + kh * hd;\n"
"        float dot = 0.0f; for (int d = 0; d < (int)hd; d++) dot += qv[d] * kv[d];\n"
"        dot *= sc;\n"
"        float m_new = fmaxf(best, dot), fac = expf(best - m_new), w = expf(dot - m_new);\n"
"        denom = denom * fac + w; best = m_new;\n"
"        const float *vv = vc.data + p * kvd + kh * hd;\n"
"        for (int d = 0; d < (int)hd; d++) acc[d] = acc[d] * fac + w * vv[d];\n"
"    }\n"
"    float inv = 1.0f / denom;\n"
"    float *ov = out.data + t * qd + h * hd;\n"
"    for (int d = 0; d < (int)hd; d++) ov[d] = acc[d] * inv;\n"
"}\n"
"\n"
"extern \"C\" __global__ void csm_gqa_prefill_fp8(i64 n_items, i64 n_tok, i64 pos_off, i64 qh, i64 kvh, i64 hd, V_f32 q, V_u8 kc, V_u8 vc, V_f32 out) {\n"
"    i64 it = (i64)blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (it >= n_items) return;\n"
"    i64 t = it / qh, h = it % qh, kh = (h * kvh) / qh;\n"
"    i64 qd = qh * hd, kvd = kvh * hd, max_p = pos_off + t;\n"
"    const float *qv = q.data + t * qd + h * hd;\n"
"    const u16 *ksc = (const u16 *)(kc.data + 1048576), *vsc = (const u16 *)(vc.data + 1048576);\n"
"    float sc = rsqrtf((float)hd), best = -1e30f, denom = 0.0f;\n"
"    float acc[64]; for (int d = 0; d < 64; d++) acc[d] = 0.0f;\n"
"    for (i64 p = 0; p <= max_p; p++) {\n"
"        const u8 *kv = kc.data + p * kvd + kh * hd;\n"
"        float ks = d_f16(ksc[p * kvh + kh]);\n"
"        float dot = 0.0f; for (int d = 0; d < 64; d++) dot += qv[d] * d_e4m3(kv[d]);\n"
"        dot *= (ks * sc);\n"
"        float m_new = fmaxf(best, dot), fac = expf(best - m_new), w = expf(dot - m_new);\n"
"        denom = denom * fac + w; best = m_new;\n"
"        const u8 *vv = vc.data + p * kvd + kh * hd;\n"
"        float vs = d_f16(vsc[p * kvh + kh]) * w;\n"
"        for (int d = 0; d < 64; d++) acc[d] = acc[d] * fac + vs * d_e4m3(vv[d]);\n"
"    }\n"
"    float inv = 1.0f / denom;\n"
"    float *ov = out.data + t * qd + h * hd;\n"
"    for (int d = 0; d < 64; d++) ov[d] = acc[d] * inv;\n"
"}\n"
"\n"
"extern \"C\" __global__ void csm_gqa_decode(i64 n_warps, i64 pos, i64 qh, i64 kvh, i64 hd, V_f32 q, V_f32 kc, V_f32 vc, V_f32 out) {\n"
"    i64 h = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    if (h >= n_warps || h >= qh) return;\n"
"    i64 kh = (h * kvh) / qh, kvd = kvh * hd;\n"
"    const float *qv = q.data + h * hd;\n"
"    float sc = rsqrtf((float)hd), best = -1e30f, denom = 0.0f;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"    float q0 = qv[lane]*sc, q1 = qv[lane+32]*sc;\n"
"    float q2 = (hd > 64) ? qv[lane+64]*sc : 0.0f, q3 = (hd > 64) ? qv[lane+96]*sc : 0.0f;\n"
"    for (i64 p = 0; p <= pos; p++) {\n"
"        const float *kv = kc.data + p * kvd + kh * hd;\n"
"        float dot = q0 * kv[lane] + q1 * kv[lane+32];\n"
"        if (hd > 64) dot += q2 * kv[lane+64] + q3 * kv[lane+96];\n"
"        for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);\n"
"        float mn = fmaxf(best, dot), fac = expf(best - mn), w = expf(dot - mn);\n"
"        denom = denom * fac + w; best = mn;\n"
"        const float *vv = vc.data + p * kvd + kh * hd;\n"
"        a0 = a0 * fac + w * vv[lane]; a1 = a1 * fac + w * vv[lane+32];\n"
"        if (hd > 64) { a2 = a2 * fac + w * vv[lane+64]; a3 = a3 * fac + w * vv[lane+96]; }\n"
"    }\n"
"    float inv = 1.0f / denom;\n"
"    float *ov = out.data + h * hd;\n"
"    ov[lane] = a0 * inv; ov[lane+32] = a1 * inv;\n"
"    if (hd > 64) { ov[lane+64] = a2 * inv; ov[lane+96] = a3 * inv; }\n"
"}\n"
"\n"
"extern \"C\" __global__ void csm_gqa_decode_fp8(i64 n_warps, i64 pos, i64 qh, i64 kvh, i64 hd, V_f32 q, V_u8 kc, V_u8 vc, V_f32 out) {\n"
"    i64 h = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    if (h >= n_warps || h >= qh) return;\n"
"    i64 kh = (h * kvh) / qh, kvd = kvh * hd;\n"
"    const float *qv = q.data + h * hd;\n"
"    const u16 *ksc = (const u16 *)(kc.data + 1048576), *vsc = (const u16 *)(vc.data + 1048576);\n"
"    float sc = rsqrtf((float)hd), best = -1e30f, denom = 0.0f;\n"
"    float a0 = 0.0f, a1 = 0.0f;\n"
"    float q0 = qv[lane] * sc, q1 = qv[lane + 32] * sc;\n"
"    for (i64 p = 0; p <= pos; p++) {\n"
"        const u8 *kv = kc.data + p * kvd + kh * 64;\n"
"        float ks = d_f16(ksc[p * kvh + kh]);\n"
"        float dot = (q0 * d_e4m3(kv[lane]) + q1 * d_e4m3(kv[lane + 32])) * ks;\n"
"        for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);\n"
"        float mn = fmaxf(best, dot), fac = expf(best - mn), w = expf(dot - mn);\n"
"        denom = denom * fac + w; best = mn;\n"
"        const u8 *vv = vc.data + p * kvd + kh * 64;\n"
"        float vs = d_f16(vsc[p * kvh + kh]) * w;\n"
"        a0 = a0 * fac + vs * d_e4m3(vv[lane]);\n"
"        a1 = a1 * fac + vs * d_e4m3(vv[lane + 32]);\n"
"    }\n"
"    float inv = 1.0f / denom;\n"
"    out.data[h * 64 + lane] = a0 * inv;\n"
"    out.data[h * 64 + lane + 32] = a1 * inv;\n"
"}\n"
"\n"
"__device__ __forceinline__ u16 d_f32_to_bf16(float x) {\n"
"    u32 u = __float_as_uint(x);\n"
"    return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);\n"
"}\n"
"extern \"C\" __global__ void csm_kv_store_bf16(i64 n_items, i64 pos_off, i64 kv_dim, V_f32 ki, V_f32 vi, V_u16 kc, V_u16 vc) {\n"
"    i64 it = (i64)blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (it >= n_items) return;\n"
"    kc.data[pos_off * kv_dim + it] = d_f32_to_bf16(ki.data[it]);\n"
"    vc.data[pos_off * kv_dim + it] = d_f32_to_bf16(vi.data[it]);\n"
"}\n"
"extern \"C\" __global__ void csm_gqa_prefill_bf16(i64 n_items, i64 n_tok, i64 pos_off, i64 qh, i64 kvh, i64 hd, V_f32 q, V_u16 kc, V_u16 vc, V_f32 out) {\n"
"    i64 it = (i64)blockIdx.x * blockDim.x + threadIdx.x;\n"
"    if (it >= n_items) return;\n"
"    i64 t = it / qh, h = it % qh, kh = (h * kvh) / qh;\n"
"    i64 qd = qh * hd, kvd = kvh * hd, max_p = pos_off + t;\n"
"    const float *qv = q.data + t * qd + h * hd;\n"
"    float sc = rsqrtf((float)hd), best = -1e30f, denom = 0.0f;\n"
"    float acc[64]; for (int d = 0; d < 64; d++) acc[d] = 0.0f;\n"
"    for (i64 p = 0; p <= max_p; p++) {\n"
"        const u16 *kv = kc.data + p * kvd + kh * hd;\n"
"        float dot = 0.0f; for (int d = 0; d < 64; d++) dot += qv[d] * d_bf16(kv[d]);\n"
"        dot *= sc;\n"
"        float m_new = fmaxf(best, dot), fac = expf(best - m_new), w = expf(dot - m_new);\n"
"        denom = denom * fac + w; best = m_new;\n"
"        const u16 *vv = vc.data + p * kvd + kh * hd;\n"
"        for (int d = 0; d < 64; d++) acc[d] = acc[d] * fac + w * d_bf16(vv[d]);\n"
"    }\n"
"    float inv = 1.0f / denom;\n"
"    float *ov = out.data + t * qd + h * hd;\n"
"    for (int d = 0; d < 64; d++) ov[d] = acc[d] * inv;\n"
"}\n"
"extern \"C\" __global__ void csm_gqa_decode_bf16(i64 n_warps, i64 pos, i64 qh, i64 kvh, i64 hd, V_f32 q, V_u16 kc, V_u16 vc, V_f32 out) {\n"
"    i64 h = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    if (h >= n_warps || h >= qh) return;\n"
"    i64 kh = (h * kvh) / qh, kvd = kvh * hd;\n"
"    const float *qv = q.data + h * hd;\n"
"    float sc = rsqrtf((float)hd), best = -1e30f, denom = 0.0f;\n"
"    float a0 = 0.0f, a1 = 0.0f;\n"
"    float q0 = qv[lane] * sc, q1 = qv[lane + 32] * sc;\n"
"    for (i64 p = 0; p <= pos; p++) {\n"
"        const u16 *kv = kc.data + p * kvd + kh * 64;\n"
"        float dot = q0 * d_bf16(kv[lane]) + q1 * d_bf16(kv[lane + 32]);\n"
"        for (int m = 16; m >= 1; m >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, m);\n"
"        float mn = fmaxf(best, dot), fac = expf(best - mn), w = expf(dot - mn);\n"
"        denom = denom * fac + w; best = mn;\n"
"        const u16 *vv = vc.data + p * kvd + kh * 64;\n"
"        a0 = a0 * fac + w * d_bf16(vv[lane]);\n"
"        a1 = a1 * fac + w * d_bf16(vv[lane + 32]);\n"
"    }\n"
"    float inv = 1.0f / denom;\n"
"    out.data[h * 64 + lane] = a0 * inv;\n"
"    out.data[h * 64 + lane + 32] = a1 * inv;\n"
"}\n"
"\n"
"extern \"C\" __global__ void csm_swiglu_mul(i64 n, V_f32 g, V_f32 u, V_f32 o) {\n"
"    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;\n"
"    float v = g.data[i]; o.data[i] = (v / (1.0f + expf(-v))) * u.data[i];\n"
"}\n"
"extern \"C\" __global__ void csm_vec_add_scale(i64 n, i64 smod, float sc, V_f32 s, V_f32 d) {\n"
"    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;\n"
"    d.data[i] += sc * s.data[i % smod];\n"
"}\n"
"extern \"C\" __global__ void csm_lora_a(i64 nw, i64 rank, i64 in_d, V_f32 a, V_f32 x, V_f32 tmp) {\n"
"    i64 w = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5; int lane = threadIdx.x & 31;\n"
"    if (w >= nw) return;\n"
"    i64 t = w / rank, r = w % rank; float s = 0.0f;\n"
"    for (int k = lane; k < (int)in_d; k += 32) s += x.data[t * in_d + k] * a.data[r * in_d + k];\n"
"    for (int m = 16; m >= 1; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);\n"
"    if (lane == 0) tmp.data[w] = s;\n"
"}\n"
"extern \"C\" __global__ void csm_lora_b_add(i64 n, i64 out_d, i64 rank, float sc, V_f32 b, V_f32 tmp, V_f32 out) {\n"
"    i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;\n"
"    i64 t = i / out_d, o = i % out_d; float s = 0.0f;\n"
"    for (int r = 0; r < (int)rank; r++) s += tmp.data[t * rank + r] * b.data[o * rank + r];\n"
"    out.data[i] += sc * s;\n"
"}\n"
"extern \"C\" __global__ void mimi_ln_f32(i64 n_items, i64 rows, i64 dim, float eps, V_f32 x, V_f32 w, V_f32 b, V_f32 out) {\n"
"    i64 r = blockIdx.x; if (r >= n_items || r >= rows) return;\n"
"    int tid = threadIdx.x; __shared__ float sm[4];\n"
"    const float *xr = x.data + r * dim; float sum = 0.0f;\n"
"    for (int c = tid; c < (int)dim; c += 128) sum += xr[c];\n"
"    for (int m = 16; m >= 1; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);\n"
"    if ((tid & 31) == 0) sm[tid >> 5] = sum;\n"
"    __syncthreads();\n"
"    if (tid == 0) sm[0] = (sm[0] + sm[1] + sm[2] + sm[3]) / (float)dim;\n"
"    __syncthreads();\n"
"    float mean = sm[0], vs = 0.0f;\n"
"    for (int c = tid; c < (int)dim; c += 128) { float dv = xr[c] - mean; vs += dv * dv; }\n"
"    for (int m = 16; m >= 1; m >>= 1) vs += __shfl_xor_sync(0xffffffffu, vs, m);\n"
"    if ((tid & 31) == 0) sm[tid >> 5] = vs;\n"
"    __syncthreads();\n"
"    if (tid == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / (float)dim + eps);\n"
"    __syncthreads();\n"
"    float inv = sm[0]; float *orow = out.data + r * dim;\n"
"    for (int c = tid; c < (int)dim; c += 128) orow[c] = (xr[c] - mean) * inv * w.data[c] + b.data[c];\n"
"}\n"
"extern \"C\" __global__ void mimi_gemm_f32(i64 nt, i64 rows, i64 cols, i64 n_tok, i64 hb, i64 add, V_f32 w, V_f32 b, V_f32 x, V_f32 out) {\n"
"    i64 it = blockIdx.x; if (it >= nt) return;\n"
"    i64 rt = (rows + 31) >> 5; i64 t0 = (it / rt) * 64, r0 = (it % rt) * 32;\n"
"    int nt_loc = (int)(n_tok - t0);\n"
"    if (nt_loc > 0 && nt_loc <= 8 && (cols & 3) == 0) {\n"
"        int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, c4 = (int)(cols >> 2);\n"
"        for (int dr = 0; dr < 8; dr += 2) {\n"
"            i64 ra = r0 + wid * 8 + dr, rb = ra + 1;\n"
"            if (ra >= rows) break;\n"
"            int hrb = (rb < rows);\n"
"            float aa[8], ab[8];\n"
"            for (int t = 0; t < nt_loc; t++) { aa[t] = 0.0f; ab[t] = 0.0f; }\n"
"            const float4 *wa4 = reinterpret_cast<const float4 *>(w.data + ra * cols);\n"
"            const float4 *wb4 = hrb ? reinterpret_cast<const float4 *>(w.data + rb * cols) : wa4;\n"
"            for (int k4 = lane; k4 < c4; k4 += 32) {\n"
"                float4 va = wa4[k4], vb = hrb ? wb4[k4] : make_float4(0.f, 0.f, 0.f, 0.f);\n"
"                for (int t = 0; t < nt_loc; t++) {\n"
"                    float4 vx = reinterpret_cast<const float4 *>(x.data + (t0 + t) * cols)[k4];\n"
"                    aa[t] += va.x*vx.x + va.y*vx.y + va.z*vx.z + va.w*vx.w;\n"
"                    if (hrb) ab[t] += vb.x*vx.x + vb.y*vx.y + vb.z*vx.z + vb.w*vx.w;\n"
"                }\n"
"            }\n"
"            float ba = hb ? b.data[ra] : 0.0f, bb = (hrb && hb) ? b.data[rb] : 0.0f;\n"
"            for (int t = 0; t < nt_loc; t++) {\n"
"                float sa = aa[t], sb = ab[t];\n"
"                for (int m = 16; m >= 1; m >>= 1) { sa += __shfl_xor_sync(0xffffffffu, sa, m); sb += __shfl_xor_sync(0xffffffffu, sb, m); }\n"
"                if (lane == 0) {\n"
"                    i64 base = (t0 + t) * rows;\n"
"                    out.data[base + ra] = (add ? out.data[base + ra] : 0.0f) + sa + ba;\n"
"                    if (hrb) out.data[base + rb] = (add ? out.data[base + rb] : 0.0f) + sb + bb;\n"
"                }\n"
"            }\n"
"        }\n"
"        return;\n"
"    }\n"
"    __shared__ float sx[32][33], sw[32][33];\n"
"    int tid = threadIdx.x, lr = tid >> 3, lc = tid & 7;\n"
"    for (int sub_m = 0; sub_m < 2; sub_m++) {\n"
"        i64 tm0 = t0 + sub_m * 32;\n"
"        if (tm0 >= n_tok) break;\n"
"        float acc[2][4] = {{0}};\n"
"        for (int k0 = 0; k0 < (int)cols; k0 += 32) {\n"
"            for (int u = 0; u < 8; u++) {\n"
"                int idx = tid + u * 128, tr = idx >> 5, tc = idx & 31;\n"
"                sx[tr][tc] = (tm0 + tr < n_tok && k0 + tc < cols) ? x.data[(tm0 + tr) * cols + k0 + tc] : 0.0f;\n"
"                sw[tr][tc] = (r0  + tr < rows  && k0 + tc < cols) ? w.data[(r0  + tr) * cols + k0 + tc] : 0.0f;\n"
"            }\n"
"            __syncthreads();\n"
"            for (int kk = 0; kk < 32; kk++) {\n"
"                float x0 = sx[lr][kk], x1 = sx[lr + 16][kk];\n"
"                for (int j = 0; j < 4; j++) {\n"
"                    float wv = sw[lc * 4 + j][kk];\n"
"                    acc[0][j] += x0 * wv; acc[1][j] += x1 * wv;\n"
"                }\n"
"            }\n"
"            __syncthreads();\n"
"        }\n"
"        for (int m = 0; m < 2; m++) {\n"
"            i64 gt = tm0 + lr + m * 16;\n"
"            if (gt < n_tok) {\n"
"                for (int j = 0; j < 4; j++) {\n"
"                    i64 gr = r0 + lc * 4 + j;\n"
"                    if (gr < rows) {\n"
"                        float v = acc[m][j] + (hb ? b.data[gr] : 0.0f);\n"
"                        out.data[gt * rows + gr] = add ? (out.data[gt * rows + gr] + v) : v;\n"
"                    }\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"extern \"C\" __global__ void mimi_rope_half(i64 n, i64 heads, i64 hd, i64 pos_off, float theta, V_f32 buf) {\n"
"    i64 it = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (it >= n) return;\n"
"    i64 t = it / heads, h = it % heads, half = hd >> 1, pos = pos_off + t;\n"
"    float *v = buf.data + (t * heads + h) * hd;\n"
"    for (int j = 0; j < (int)half; j++) {\n"
"        float ang = (float)pos / powf(theta, (float)(2 * j) / (float)hd);\n"
"        float cs = cosf(ang), sn = sinf(ang), x0 = v[j], x1 = v[j + half];\n"
"        v[j] = x0 * cs - x1 * sn; v[j + half] = x1 * cs + x0 * sn;\n"
"    }\n"
"}\n"
"extern \"C\" __global__ void mimi_attn_window(i64 n, i64 n_tok, i64 pos_off, i64 win, i64 heads, i64 hd, V_f32 q, V_f32 kc, V_f32 vc, V_f32 out) {\n"
"    i64 it = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (it >= n) return;\n"
"    i64 t = it / heads, h = it % heads, dim = heads * hd, p_end = pos_off + t;\n"
"    i64 p_beg = (p_end - win + 1 > 0) ? (p_end - win + 1) : 0;\n"
"    const float *qv = q.data + t * dim + h * hd;\n"
"    float sc = rsqrtf((float)hd), best = -1e30f, denom = 0.0f;\n"
"    float acc[64]; for (int d = 0; d < (int)hd; d++) acc[d] = 0.0f;\n"
"    for (i64 p = p_beg; p <= p_end; p++) {\n"
"        const float *kv = kc.data + p * dim + h * hd;\n"
"        float dot = 0.0f; for (int d = 0; d < (int)hd; d++) dot += qv[d] * kv[d];\n"
"        dot *= sc;\n"
"        float mn = fmaxf(best, dot), fac = expf(best - mn), w = expf(dot - mn);\n"
"        denom = denom * fac + w; best = mn;\n"
"        const float *vv = vc.data + p * dim + h * hd;\n"
"        for (int d = 0; d < (int)hd; d++) acc[d] = acc[d] * fac + w * vv[d];\n"
"    }\n"
"    float inv = 1.0f / denom; float *ov = out.data + t * dim + h * hd;\n"
"    for (int d = 0; d < (int)hd; d++) ov[d] = acc[d] * inv;\n"
"}\n"
"extern \"C\" __global__ void mimi_gelu(i64 n, V_f32 x, V_f32 o) { i64 i = (i64)blockIdx.x*blockDim.x+threadIdx.x; if (i < n) o.data[i] = d_gelu(x.data[i]); }\n"
"extern \"C\" __global__ void mimi_elu(i64 n, V_f32 x, V_f32 o)  { i64 i = (i64)blockIdx.x*blockDim.x+threadIdx.x; if (i < n) { float v = x.data[i]; o.data[i] = v >= 0.0f ? v : (expf(v) - 1.0f); } }\n"
"extern \"C\" __global__ void mimi_layerscale_add(i64 n, i64 dim, V_f32 sc, V_f32 s, V_f32 d) { i64 i = (i64)blockIdx.x*blockDim.x+threadIdx.x; if (i < n) d.data[i] += sc.data[i % dim] * s.data[i]; }\n"
"extern \"C\" __global__ void mimi_transpose_2d(i64 n, i64 rows, i64 cols, V_f32 s, V_f32 d) { i64 i = (i64)blockIdx.x*blockDim.x+threadIdx.x; if (i < n) { i64 r = i / cols, c = i % cols; d.data[c * rows + r] = s.data[i]; } }\n"
"extern \"C\" __global__ void mimi_conv1d_causal(i64 n, i64 ic_n, i64 oc_n, i64 il, i64 ol, i64 cl, i64 k, i64 st, i64 hb, i64 add, V_f32 xc, V_f32 x, V_f32 w, V_f32 b, V_f32 o) {\n"
"    i64 it = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    if (it >= n) return;\n"
"    i64 oc = it / ol, ot = it % ol, ts = ot * st - cl, w_oc = oc * ic_n * k;\n"
"    float sum = 0.0f;\n"
"    i64 taps = ic_n * k;\n"
"    for (i64 tap = lane; tap < taps; tap += 32) {\n"
"        i64 ic = tap / k, j = tap % k;\n"
"        i64 idx = ts + j; float xv = 0.0f;\n"
"        if (idx < 0) { i64 ci = cl + idx; if (ci >= 0 && ci < cl) xv = xc.data[ic * cl + ci]; }\n"
"        else if (idx < il) xv = x.data[ic * il + idx];\n"
"        sum += xv * w.data[w_oc + tap];\n"
"    }\n"
"    for (int m = 16; m >= 1; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);\n"
"    if (lane == 0) {\n"
"        float acc = sum + (hb ? b.data[oc] : 0.0f);\n"
"        o.data[it] = add ? (o.data[it] + acc) : acc;\n"
"    }\n"
"}\n"
"extern \"C\" __global__ void mimi_conv_transpose1d_causal(i64 n, i64 ic_n, i64 oc_n, i64 il, i64 st, i64 gr, i64 hb, V_f32 xp, V_f32 x, V_f32 w, V_f32 b, V_f32 o) {\n"
"    i64 it = ((i64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;\n"
"    int lane = threadIdx.x & 31;\n"
"    if (it >= n) return;\n"
"    i64 ol = il * st, oc = it / ol, ot = it % ol, q = ot / st, r = ot % st, k = st * 2;\n"
"    if (gr == ic_n) {\n"
"        if (lane == 0) {\n"
"            float acc = hb ? b.data[oc] : 0.0f;\n"
"            float x_cur = x.data[oc * il + q];\n"
"            float x_prv = (q > 0) ? x.data[oc * il + q - 1] : xp.data[oc];\n"
"            acc += x_cur * w.data[oc * k + r] + x_prv * w.data[oc * k + st + r];\n"
"            o.data[it] = acc;\n"
"        }\n"
"    } else {\n"
"        float sum = 0.0f;\n"
"        for (i64 ic = lane; ic < ic_n; ic += 32) {\n"
"            float x_cur = x.data[ic * il + q];\n"
"            float x_prv = (q > 0) ? x.data[ic * il + q - 1] : xp.data[ic];\n"
"            i64 wb = (ic * oc_n + oc) * k;\n"
"            sum += x_cur * w.data[wb + r] + x_prv * w.data[wb + st + r];\n"
"        }\n"
"        for (int m = 16; m >= 1; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);\n"
"        if (lane == 0) o.data[it] = sum + (hb ? b.data[oc] : 0.0f);\n"
"    }\n"
"}\n"
"extern \"C\" __global__ void st_conv1d_k3_gelu(i64 n, i64 ic, i64 oc, i64 il, i64 ol, i64 st, V_f32 x, V_f32 w, V_f32 b, V_f32 o) { (void)n;(void)ic;(void)oc;(void)il;(void)ol;(void)st;(void)x;(void)w;(void)b;(void)o; }\n"
"extern \"C\" __global__ void st_bidir_attn(i64 n, i64 nt, i64 h, i64 hd, V_f32 q, V_f32 k, V_f32 v, V_f32 o) { (void)n;(void)nt;(void)h;(void)hd;(void)q;(void)k;(void)v;(void)o; }\n"
"/* Device-side Top-K Codebook Sampler + BF16 Audio Embedding Gather (eliminates 31 host-device syncs/frame) */\n"
"extern \"C\" __global__ void csm_sample_cb_embed(\n"
"    i64 n_groups, i64 step, i64 vocab, i64 topk, float temp, float u01,\n"
"    V_f32 logits, V_u16 audio_emb, V_u32 out_codes, V_f32 d_in_2048\n"
") {\n"
"    (void)n_groups;\n"
"    __shared__ int s_code;\n"
"    if (threadIdx.x == 0) {\n"
"        int chosen = 0;\n"
"        if (temp <= 1e-4f || topk <= 1) {\n"
"            float bv = logits.data[0];\n"
"            for (int i = 1; i < (int)vocab; i++) {\n"
"                float v = logits.data[i];\n"
"                if (v > bv) { bv = v; chosen = i; }\n"
"            }\n"
"        } else {\n"
"            int k = (int)topk;\n"
"            if (k > 64) k = 64;\n"
"            if (k > (int)vocab) k = (int)vocab;\n"
"            int idx[64];\n"
"            float val[64];\n"
"            for (int i = 0; i < k; i++) { idx[i] = i; val[i] = logits.data[i]; }\n"
"            int min_p = 0;\n"
"            for (int i = 1; i < k; i++) if (val[i] < val[min_p]) min_p = i;\n"
"            for (int i = k; i < (int)vocab; i++) {\n"
"                float lv = logits.data[i];\n"
"                if (lv > val[min_p]) {\n"
"                    val[min_p] = lv; idx[min_p] = i; min_p = 0;\n"
"                    for (int j = 1; j < k; j++) if (val[j] < val[min_p]) min_p = j;\n"
"                }\n"
"            }\n"
"            float mx = val[0];\n"
"            for (int i = 1; i < k; i++) if (val[i] > mx) mx = val[i];\n"
"            float inv_t = 1.0f / temp, sum = 0.0f, probs[64];\n"
"            for (int i = 0; i < k; i++) { probs[i] = expf((val[i] - mx) * inv_t); sum += probs[i]; }\n"
"            float target = u01 * sum, cdf = 0.0f;\n"
"            chosen = idx[k - 1];\n"
"            for (int i = 0; i < k; i++) { cdf += probs[i]; if (target <= cdf) { chosen = idx[i]; break; } }\n"
"        }\n"
"        s_code = chosen;\n"
"        out_codes.data[step] = (u32)chosen;\n"
"    }\n"
"    __syncthreads();\n"
"    if (step < 31) {\n"
"        i64 e_idx = (i64)s_code + step * 2051;\n"
"        const u16 *er = audio_emb.data + e_idx * 2048;\n"
"        float *dst = d_in_2048.data + ((step == 0) ? 2048 : 0);\n"
"        for (int d = threadIdx.x; d < 2048; d += 128) dst[d] = d_bf16(er[d]);\n"
"    }\n"
"}\n";
#else
static void csm_buf_write(PmBuffer buffer, size_t byte_off, const void *src, size_t nbytes) {
    if (!buffer || !src || nbytes == 0) return;
    memcpy((uint8_t *)pm_contents(buffer) + byte_off, src, nbytes);
}
static void csm_buf_read(PmBuffer buffer, size_t byte_off, void *dst, size_t nbytes) {
    if (!buffer || !dst || nbytes == 0) return;
    memcpy(dst, (const uint8_t *)pm_contents(buffer) + byte_off, nbytes);
}
#endif

/* ---- SafeTensors mmap Parser ---- */

static const char *st_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *st_str(const char *p, const char *end, char *out, size_t cap) {
    p = st_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < end) c = *p++;
        if (out && n + 1 < cap) out[n++] = c;
    }
    if (p >= end || *p != '"') return NULL;
    if (out && cap > 0) out[n] = '\0';
    return p + 1;
}

static const char *st_skip(const char *p, const char *end) {
    p = st_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return st_str(p, end, NULL, 0);
    if (*p == '{') {
        p = st_ws(p + 1, end);
        if (p < end && *p == '}') return p + 1;
        while (p < end) {
            p = st_str(p, end, NULL, 0);
            if (!p) return NULL;
            p = st_ws(p, end);
            if (p >= end || *p != ':') return NULL;
            p = st_skip(p + 1, end);
            if (!p) return NULL;
            p = st_ws(p, end);
            if (p < end && *p == ',') { p++; continue; }
            if (p < end && *p == '}') return p + 1;
            return NULL;
        }
        return NULL;
    }
    if (*p == '[') {
        p = st_ws(p + 1, end);
        if (p < end && *p == ']') return p + 1;
        while (p < end) {
            p = st_skip(p, end);
            if (!p) return NULL;
            p = st_ws(p, end);
            if (p < end && *p == ',') { p++; continue; }
            if (p < end && *p == ']') return p + 1;
            return NULL;
        }
        return NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static const char *st_i64(const char *p, const char *end, int64_t *out) {
    p = st_ws(p, end);
    if (p >= end) return NULL;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    if (p >= end || *p < '0' || *p > '9') return NULL;
    int64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); p++; }
    *out = neg ? -v : v;
    return p;
}

int csm_st_open(CsmStFile *sf, const char *path, char *err, size_t errcap) {
    memset(sf, 0, sizeof(*sf));
    sf->fd = open(path, O_RDONLY);
    if (sf->fd < 0) { csm_set_err(err, errcap, "open %s: %s", path, strerror(errno)); return -1; }
    struct stat sb;
    if (fstat(sf->fd, &sb) != 0 || sb.st_size < 16) {
        close(sf->fd); sf->fd = -1;
        csm_set_err(err, errcap, "invalid safetensors file: %s", path);
        return -1;
    }
    sf->file_size = (size_t)sb.st_size;
    sf->mapped_len = sf->file_size;
    sf->mapped = (uint8_t *)mmap(NULL, sf->mapped_len, PROT_READ, MAP_PRIVATE, sf->fd, 0);
    if (sf->mapped == MAP_FAILED) {
        sf->mapped = NULL; close(sf->fd); sf->fd = -1;
        csm_set_err(err, errcap, "mmap %s failed", path);
        return -1;
    }
    uint64_t hlen = 0;
    memcpy(&hlen, sf->mapped, 8);
    if (hlen < 2 || 8 + hlen > sf->file_size) {
        csm_st_close(sf);
        csm_set_err(err, errcap, "corrupt safetensors header len in %s", path);
        return -1;
    }
    sf->data_base = 8 + (size_t)hlen;
    const char *p = (const char *)(sf->mapped + 8);
    const char *end = p + hlen;
    p = st_ws(p, end);
    if (p >= end || *p != '{') { csm_st_close(sf); csm_set_err(err, errcap, "bad safetensors json"); return -1; }
    p = st_ws(p + 1, end);

    int cap = 512;
    sf->tensors = (CsmStTensor *)calloc((size_t)cap, sizeof(CsmStTensor));
    while (p < end && *p != '}') {
        char key[192];
        p = st_str(p, end, key, sizeof(key));
        if (!p) { csm_st_close(sf); csm_set_err(err, errcap, "bad safetensors key"); return -1; }
        p = st_ws(p, end);
        if (p >= end || *p != ':') { csm_st_close(sf); return -1; }
        p = st_ws(p + 1, end);
        if (strcmp(key, "__metadata__") == 0) {
            p = st_skip(p, end);
        } else {
            if (p >= end || *p != '{') { csm_st_close(sf); return -1; }
            p = st_ws(p + 1, end);
            CsmStTensor t;
            memset(&t, 0, sizeof(t));
            snprintf(t.name, sizeof(t.name), "%s", key);
            int64_t off0 = 0, off1 = 0;
            while (p < end && *p != '}') {
                char fk[64];
                p = st_str(p, end, fk, sizeof(fk));
                if (!p) { csm_st_close(sf); return -1; }
                p = st_ws(p, end);
                if (p >= end || *p != ':') { csm_st_close(sf); return -1; }
                p = st_ws(p + 1, end);
                if (strcmp(fk, "dtype") == 0) {
                    char dt[32];
                    p = st_str(p, end, dt, sizeof(dt));
                    if (strcmp(dt, "F32") == 0) t.dtype = CSM_ST_DTYPE_F32;
                    else if (strcmp(dt, "F16") == 0) t.dtype = CSM_ST_DTYPE_F16;
                    else if (strcmp(dt, "BF16") == 0) t.dtype = CSM_ST_DTYPE_BF16;
                    else if (strcmp(dt, "I64") == 0) t.dtype = CSM_ST_DTYPE_I64;
                    else if (strcmp(dt, "F8_E4M3") == 0) t.dtype = CSM_ST_DTYPE_F8_E4M3;
                } else if (strcmp(fk, "shape") == 0) {
                    if (*p != '[') { csm_st_close(sf); return -1; }
                    p = st_ws(p + 1, end);
                    while (p < end && *p != ']') {
                        int64_t d = 0;
                        p = st_i64(p, end, &d);
                        if (!p) { csm_st_close(sf); return -1; }
                        if (t.ndim < 4) t.shape[t.ndim++] = d;
                        p = st_ws(p, end);
                        if (p < end && *p == ',') p = st_ws(p + 1, end);
                    }
                    if (p < end && *p == ']') p++;
                } else if (strcmp(fk, "data_offsets") == 0) {
                    if (*p != '[') { csm_st_close(sf); return -1; }
                    p = st_i64(p + 1, end, &off0);
                    p = st_ws(p, end);
                    if (p < end && *p == ',') p++;
                    p = st_i64(p, end, &off1);
                    p = st_ws(p, end);
                    if (p < end && *p == ']') p++;
                } else {
                    p = st_skip(p, end);
                }
                p = st_ws(p, end);
                if (p < end && *p == ',') p = st_ws(p + 1, end);
            }
            if (p < end && *p == '}') p++;
            t.data_offset = sf->data_base + (size_t)off0;
            t.byte_len = (size_t)(off1 - off0);
            if (t.data_offset + t.byte_len <= sf->file_size) {
                if (sf->count >= cap) {
                    cap *= 2;
                    sf->tensors = (CsmStTensor *)realloc(sf->tensors, (size_t)cap * sizeof(CsmStTensor));
                }
                sf->tensors[sf->count++] = t;
            }
        }
        p = st_ws(p, end);
        if (p < end && *p == ',') p = st_ws(p + 1, end);
    }
    return 0;
}

void csm_st_close(CsmStFile *sf) {
    if (!sf) return;
    if (sf->mapped) munmap(sf->mapped, sf->mapped_len);
    if (sf->fd >= 0) close(sf->fd);
    free(sf->tensors);
    memset(sf, 0, sizeof(*sf));
    sf->fd = -1;
}

const CsmStTensor *csm_st_find(const CsmStFile *sf, const char *name) {
    for (int i = 0; i < sf->count; i++) {
        if (strcmp(sf->tensors[i].name, name) == 0) return &sf->tensors[i];
    }
    return NULL;
}

int csm_st_read_f32(const CsmStFile *sf, const CsmStTensor *t, float *dst, size_t elems) {
    if (!sf || !t || !dst) return -1;
    const uint8_t *src = sf->mapped + t->data_offset;
    if (t->dtype == CSM_ST_DTYPE_F32) {
        if (t->byte_len < elems * 4) return -1;
        memcpy(dst, src, elems * 4);
        return 0;
    }
    if (t->dtype == CSM_ST_DTYPE_BF16) {
        if (t->byte_len < elems * 2) return -1;
        for (size_t i = 0; i < elems; i++) {
            uint16_t hv;
            memcpy(&hv, src + i * 2u, 2u);
            dst[i] = csm_bf16_to_f32(hv);
        }
        return 0;
    }
    if (t->dtype == CSM_ST_DTYPE_F16) {
        if (t->byte_len < elems * 2) return -1;
        for (size_t i = 0; i < elems; i++) {
            uint16_t hv;
            memcpy(&hv, src + i * 2u, 2u);
            dst[i] = csm_f16_to_f32(hv);
        }
        return 0;
    }
    if (t->dtype == CSM_ST_DTYPE_F8_E4M3) {
        if (t->byte_len < elems) return -1;
        for (size_t i = 0; i < elems; i++) {
            dst[i] = csm_fp8_e4m3_to_f32(src[i]);
        }
        return 0;
    }
    return -1;
}

/* ---- WAV Decode / Resample / Encode ---- */

static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); }
static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static void wr_u16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)(v & 0xff); p[1] = (uint8_t)(v >> 8); }
static void wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xff); p[1] = (uint8_t)((v >> 8) & 0xff);
    p[2] = (uint8_t)((v >> 16) & 0xff); p[3] = (uint8_t)((v >> 24) & 0xff);
}

static float *resample_sinc(const float *in, size_t in_len, int in_sr, int out_sr, size_t *out_len) {
    if (in_sr == out_sr) {
        float *cp = (float *)malloc(in_len * sizeof(float));
        if (!cp) return NULL;
        memcpy(cp, in, in_len * sizeof(float));
        *out_len = in_len;
        return cp;
    }
    double ratio = (double)out_sr / (double)in_sr;
    size_t n_out = (size_t)llround((double)in_len * ratio);
    if (n_out == 0) n_out = 1;
    float *out = (float *)malloc(n_out * sizeof(float));
    if (!out) return NULL;
    double cutoff = ratio < 1.0 ? ratio * 0.92 : 0.92;
    const int half_w = 16;
    const double pi = 3.14159265358979323846;

    for (size_t i = 0; i < n_out; i++) {
        double src_pos = (double)i / ratio;
        int64_t center = (int64_t)floor(src_pos);
        double acc = 0.0;
        double wsum = 0.0;
        for (int k = -half_w; k <= half_w; k++) {
            int64_t idx = center + k;
            if (idx < 0 || (size_t)idx >= in_len) continue;
            double d = src_pos - (double)idx;
            double x = d * cutoff;
            double sinc = (fabs(x) < 1e-8) ? 1.0 : sin(pi * x) / (pi * x);
            double win = 0.54 + 0.46 * cos(pi * d / (double)half_w); /* Hamming window */
            double w = sinc * win;
            acc += (double)in[idx] * w;
            wsum += w;
        }
        out[i] = (wsum > 1e-9) ? (float)(acc / wsum) : 0.0f;
    }
    *out_len = n_out;
    return out;
}

int csm_wav_decode(
    const uint8_t *wav_bytes,
    size_t wav_len,
    int target_sr,
    float **out_samples,
    size_t *out_count,
    char *err,
    size_t errcap
) {
    if (!wav_bytes || wav_len < 44 || memcmp(wav_bytes, "RIFF", 4) != 0 || memcmp(wav_bytes + 8, "WAVE", 4) != 0) {
        csm_set_err(err, errcap, "invalid RIFF WAVE header");
        return -1;
    }
    uint16_t audio_fmt = 0, channels = 0, bps = 0;
    uint32_t sample_rate = 0;
    const uint8_t *data_ptr = NULL;
    size_t data_len = 0;
    size_t pos = 12;
    while (pos + 8 <= wav_len) {
        uint32_t csz = rd_u32(wav_bytes + pos + 4);
        if (memcmp(wav_bytes + pos, "fmt ", 4) == 0 && pos + 8 + 16 <= wav_len) {
            const uint8_t *f = wav_bytes + pos + 8;
            audio_fmt = rd_u16(f + 0);
            channels = rd_u16(f + 2);
            sample_rate = rd_u32(f + 4);
            bps = rd_u16(f + 14);
        } else if (memcmp(wav_bytes + pos, "data", 4) == 0) {
            data_ptr = wav_bytes + pos + 8;
            size_t avail = wav_len - (pos + 8);
            data_len = (csz == 0xFFFFFFFFu || csz > avail) ? avail : csz;
            break;
        }
        pos += 8 + (size_t)csz + (csz & 1u);
    }
    if (!data_ptr || channels == 0 || sample_rate == 0 || (audio_fmt != 1 && audio_fmt != 3)) {
        csm_set_err(err, errcap, "unsupported WAV format (fmt=%u ch=%u sr=%u bps=%u)", audio_fmt, channels, sample_rate, bps);
        return -1;
    }
    size_t bytes_per_sample = bps / 8;
    if (bytes_per_sample == 0) return -1;
    size_t frame_bytes = bytes_per_sample * channels;
    size_t n_frames = data_len / frame_bytes;
    float *mono = (float *)malloc(n_frames * sizeof(float));
    if (!mono) return -1;

    for (size_t i = 0; i < n_frames; i++) {
        double sum = 0.0;
        for (uint16_t ch = 0; ch < channels; ch++) {
            const uint8_t *p = data_ptr + i * frame_bytes + ch * bytes_per_sample;
            float v = 0.0f;
            if (audio_fmt == 3 && bps == 32) {
                memcpy(&v, p, 4);
            } else if (bps == 16) {
                int16_t s = (int16_t)rd_u16(p);
                v = (float)s / 32768.0f;
            } else if (bps == 24) {
                int32_t s = (int32_t)(p[0] | (p[1] << 8) | (p[2] << 16));
                if (s & 0x800000) s |= ~0xFFFFFF;
                v = (float)s / 8388608.0f;
            } else if (bps == 32) {
                int32_t s = (int32_t)rd_u32(p);
                v = (float)((double)s / 2147483648.0);
            } else if (bps == 8) {
                v = ((float)p[0] - 128.0f) / 128.0f;
            }
            sum += v;
        }
        mono[i] = (float)(sum / (double)channels);
    }

    if (target_sr > 0 && (int)sample_rate != target_sr) {
        float *rs = resample_sinc(mono, n_frames, (int)sample_rate, target_sr, out_count);
        free(mono);
        if (!rs) return -1;
        *out_samples = rs;
    } else {
        *out_samples = mono;
        *out_count = n_frames;
    }
    return 0;
}

void csm_wav_write_header(uint8_t hdr[44], uint32_t data_bytes, int sample_rate) {
    memcpy(hdr + 0, "RIFF", 4);
    wr_u32(hdr + 4, data_bytes == 0xFFFFFFFFu ? 0xFFFFFFFFu : (36u + data_bytes));
    memcpy(hdr + 8, "WAVEfmt ", 8);
    wr_u32(hdr + 16, 16u);
    wr_u16(hdr + 20, 1u);
    wr_u16(hdr + 22, 1u);
    wr_u32(hdr + 24, (uint32_t)sample_rate);
    wr_u32(hdr + 28, (uint32_t)(sample_rate * 2));
    wr_u16(hdr + 32, 2u);
    wr_u16(hdr + 34, 16u);
    memcpy(hdr + 36, "data", 4);
    wr_u32(hdr + 40, data_bytes);
}

int csm_wav_encode_pcm16(
    const float *samples,
    size_t sample_count,
    int sample_rate,
    uint8_t **out_wav,
    size_t *out_len
) {
    size_t data_bytes = sample_count * 2u;
    uint8_t *buf = (uint8_t *)malloc(44u + data_bytes);
    if (!buf) return -1;
    csm_wav_write_header(buf, (uint32_t)data_bytes, sample_rate);
    uint8_t *dst = buf + 44;
    for (size_t i = 0; i < sample_count; i++) {
        float s = samples[i];
        if (s > 1.0f) s = 1.0f;
        if (s < -1.0f) s = -1.0f;
        int v = (s < 0.0f) ? (int)lrintf(s * 32768.0f) : (int)lrintf(s * 32767.0f);
        if (v < -32768) v = -32768;
        if (v > 32767) v = 32767;
        wr_u16(dst + i * 2u, (uint16_t)(int16_t)v);
    }
    *out_wav = buf;
    *out_len = 44u + data_bytes;
    return 0;
}

/* ---- CSM-1B Structures ---- */

typedef struct {
    size_t qs_off;   /* byte offset of u32 packed s8x4 / fp8x4 in w_bf16 */
    int64_t qs_elems;/* count of u32 words (or u16 words for BF16) */
    size_t ds_off;   /* byte offset of u16 f16 scales in w_bf16 */
    int64_t ds_elems;/* count of u16 scales */
    size_t cpu_off;  /* element offset in e->cpu_w_f32 when e->cpu_exec == 1 */
} Bf16Slice;

typedef struct {
    size_t off;      /* byte offset in w_f32 */
    int64_t elems;
} F32Slice;

typedef struct {
    F32Slice ln1;
    F32Slice ln2;
    Bf16Slice q, k, v, o;
    Bf16Slice gate, up, down;
} CsmLayerW;

/* Attention-only LoRA binding for one (is_decoder, layer, target_kind) */
typedef struct {
    int active;
    int rank;
    int in_dim;
    int out_dim;
    float alpha_scale; /* alpha / rank */
    size_t a_off;      /* byte offset in lora_w_buf */
    size_t b_off;
} CsmLoraSlot;

/* Cached built-in voice prompt KV snapshot */
#define CSM_MAX_PROMPTS 8
#define CSM_MAX_SLOTS   32
#define CSM_KV_F32      0
#define CSM_KV_FP8      1
#define CSM_KV_BF16     2
#define CSM_FP8_KV_SCALE_OFF   1048576ULL /* 2048 * 512 bytes of E4M3 codes */
#define CSM_FP8_KV_LAYER_BYTES 1081344ULL /* 1048576 + 2048 * 8 * 2 bytes of F16 scales */

typedef struct {
    char name[64];
    int speaker_id;
    char text[1024];
    char wav_path[1024];
    int32_t *audio_codes;   /* [n_frames * 32] */
    int n_audio_frames;
    int kv_ready;
    int kv_len;             /* total backbone prefix tokens (text + audio + eos) */
    uint8_t *k_snap[CSM_B_LAYERS];
    uint8_t *v_snap[CSM_B_LAYERS];
    uint16_t *k_sc_snap[CSM_B_LAYERS];
    uint16_t *v_sc_snap[CSM_B_LAYERS];
} CsmPromptCache;

typedef struct {
    int in_use;
    PmBuffer b_kc[CSM_B_LAYERS];
    PmBuffer b_vc[CSM_B_LAYERS];
    float last_h[CSM_B_DIM];
    float cb0_logits[CSM_AVOCAB];
} CsmStreamSlot;

struct CsmEngine {
    pthread_mutex_t mu;
    pthread_cond_t  gpu_cv;
    uint64_t        gpu_ticket_next;
    uint64_t        gpu_ticket_serving;
    pthread_mutex_t slot_mu;
    pthread_cond_t  slot_cv;
    pthread_mutex_t info_mu;
    _Atomic uint64_t cancel_epoch;
    CsmEngineInfo info_snap;
    double last_ttfa_ms;
    double last_rtf;
    uint64_t completed_speaks;
    uint64_t aborted_speaks;
    _Atomic uint64_t underruns_total;
    char device_name[128];
    char backend_name[32];
    char csm_dir[1024];
    CsmKernels k;
    CsmTokenizer *tok;
    CsmMimi *mimi;
    CsmSmartTurn *st;

    int quant_mode;         /* CSM_QUANT_Q8_0, CSM_QUANT_FP8_E4M3, CSM_QUANT_BF16 */
    int kv_mode;            /* CSM_KV_F32, CSM_KV_FP8, CSM_KV_BF16 */
    int cpu_exec;           /* 1 when running host FP8/BF16 reference (synthetic or CPU-only) */
    int synthetic_layers;
    int num_b_layers;
    int num_d_layers;
    int tvocab_loaded;
    int max_slots;
    _Atomic int active_slots;
    size_t kv_slot_bytes;
    int mimi_owner_slot;

    size_t weight_bytes;
    size_t resident_bytes;
    float *cpu_w_f32;
    size_t cpu_w_cur;
    size_t cpu_w_cap;

    /* CSM-1B GPU weights */
    PmBuffer w_bf16;
    PmBuffer w_f32;
    CsmLayerW b_layers[CSM_B_LAYERS];
    F32Slice b_norm;
    Bf16Slice cb0_head;       /* [2051, 2048] */
    Bf16Slice proj;           /* [1024, 2048] */
    CsmLayerW d_layers[CSM_D_LAYERS];
    F32Slice d_norm;
    Bf16Slice audio_heads[31]; /* each transposed [2051, 1024] */

    /* Precomputed Llama-3.2 Scaled RoPE tables on GPU */
    F32Slice b_rope_cos, b_rope_sin; /* [2048, 32] */
    F32Slice d_rope_cos, d_rope_sin; /* [32, 64] */

    /* Embeddings on CPU (unified RAM, instant gather+sum) */
    uint16_t *text_emb_bf16;  /* [tvocab_loaded, 2048] BF16 */
    float *audio_emb_f32;     /* [65632, 2048] F32 */

    /* Per-stream backbone KV cache slots & currently bound KV pointers */
    CsmStreamSlot slots[CSM_MAX_SLOTS];
    PmBuffer *b_kc;
    PmBuffer *b_vc;

    /* Backbone scratch on GPU */
    PmBuffer b_x;             /* [CSM_MAX_PREFILL_CHUNK, 2048] */
    PmBuffer b_norm_out;      /* [CSM_MAX_PREFILL_CHUNK, 2048] */
    PmBuffer b_q;             /* [CSM_MAX_PREFILL_CHUNK, 2048] */
    PmBuffer b_k;             /* [CSM_MAX_PREFILL_CHUNK, 512] */
    PmBuffer b_v;             /* [CSM_MAX_PREFILL_CHUNK, 512] */
    PmBuffer b_attn;          /* [CSM_MAX_PREFILL_CHUNK, 2048] */
    PmBuffer b_gate;          /* [CSM_MAX_PREFILL_CHUNK, 8192] */
    PmBuffer b_up;            /* [CSM_MAX_PREFILL_CHUNK, 8192] */
    PmBuffer b_last_h;        /* [2048] */
    PmBuffer b_cb0_logits;    /* [2051] */

    /* Depth decoder KV cache & scratch on GPU */
    PmBuffer d_kc[CSM_D_LAYERS];
    PmBuffer d_vc[CSM_D_LAYERS];
    PmBuffer d_in_2048;       /* [2, 2048] */
    PmBuffer d_x;             /* [2, 1024] */
    PmBuffer d_norm_out;      /* [2, 1024] */
    PmBuffer d_q;             /* [2, 1024] */
    PmBuffer d_k;             /* [2, 256] */
    PmBuffer d_v;             /* [2, 256] */
    PmBuffer d_attn;          /* [2, 1024] */
    PmBuffer d_gate;          /* [2, 8192] */
    PmBuffer d_up;            /* [2, 8192] */
    PmBuffer d_logits;        /* [2051] */
    PmBuffer d_audio_emb_bf16;/* [65632, 2048] BF16 on GPU for zero-sync 32-step depth decoding */
    PmBuffer d_frame_codes;   /* [32] u32 sampled codebook IDs per frame */

    /* Attention-only (Q/K/V/O) LoRA hot-swap state */
    PmBuffer lora_w_buf;
    PmBuffer lora_tmp;        /* [CSM_MAX_PREFILL_CHUNK, 64] */
    CsmLoraSlot b_lora[CSM_B_LAYERS][4]; /* 0=q, 1=k, 2=v, 3=o */
    CsmLoraSlot d_lora[CSM_D_LAYERS][4];
    int lora_pairs;
    float lora_scale;
    char active_lora_id[128];
    char active_lora_path[512];

    /* Zero-reload residual-stream steering vectors (per backbone layer) */
    PmBuffer steer_buf;       /* [16, 2048] */
    float steer_scale[CSM_B_LAYERS];
    /* 4-axis contrast persona vectors + Speech Null-Space directional abliteration */
    float *persona_vecs;      /* [CSM_PERSONA_COUNT * CSM_B_LAYERS * CSM_B_DIM] */
    float *abliterate_vecs;   /* [CSM_B_LAYERS * CSM_B_DIM] */
    uint32_t persona_layer_mask[CSM_PERSONA_COUNT];
    uint32_t abliterate_layer_mask;
    float persona_scales[CSM_PERSONA_COUNT];
    float abliterate_scale;
    int legacy_steer_active;
    char steering_bundle_id[128];

    /* Built-in voice prompt cache */
    CsmPromptCache prompts[CSM_MAX_PROMPTS];
    int num_prompts;
};

static inline void csm_gpu_lock(CsmEngine *e) {
    pthread_mutex_lock(&e->mu);
    uint64_t my = e->gpu_ticket_next++;
    while (my != e->gpu_ticket_serving) {
        pthread_cond_wait(&e->gpu_cv, &e->mu);
    }
}

static inline void csm_gpu_unlock(CsmEngine *e) {
    e->gpu_ticket_serving++;
    pthread_cond_broadcast(&e->gpu_cv);
    pthread_mutex_unlock(&e->mu);
}

static int csm_acquire_slot(CsmEngine *e) {
    pthread_mutex_lock(&e->slot_mu);
    while (1) {
        for (int s = 0; s < e->max_slots; s++) {
            if (!e->slots[s].in_use) {
                e->slots[s].in_use = 1;
                atomic_fetch_add_explicit(&e->active_slots, 1, memory_order_relaxed);
                pthread_mutex_unlock(&e->slot_mu);
                return s;
            }
        }
        pthread_cond_wait(&e->slot_cv, &e->slot_mu);
    }
}

static void csm_release_slot(CsmEngine *e, int s) {
    if (s < 0 || s >= e->max_slots) return;
    pthread_mutex_lock(&e->slot_mu);
    if (e->slots[s].in_use) {
        e->slots[s].in_use = 0;
        atomic_fetch_sub_explicit(&e->active_slots, 1, memory_order_relaxed);
        pthread_cond_signal(&e->slot_cv);
    }
    pthread_mutex_unlock(&e->slot_mu);
}

static inline void csm_bind_slot_locked(CsmEngine *e, int s) {
    e->b_kc = e->slots[s].b_kc;
    e->b_vc = e->slots[s].b_vc;
}

/* ---- RoPE Table Builder (Llama-3.2 Scaled RoPE, exact torchtune / mlx-audio formula) ---- */
static void build_llama3_rope(float *cos_out, float *sin_out, int max_seq, int hd) {
    int half = hd / 2;
    const double base = 500000.0;
    const double scale_factor = 32.0;
    const double low_freq_factor = 1.0;
    const double high_freq_factor = 4.0;
    const double old_ctx = 8192.0;
    const double pi = 3.14159265358979323846;

    double theta[64];
    for (int j = 0; j < half; j++) {
        double freq = 1.0 / pow(base, (double)(2 * j) / (double)hd);
        double wavelen = 2.0 * pi / freq;
        double low = old_ctx / low_freq_factor;
        double high = old_ctx / high_freq_factor;
        if (wavelen < high) {
            theta[j] = freq;
        } else if (wavelen > low) {
            theta[j] = freq / scale_factor;
        } else {
            double smooth = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
            if (smooth < 0.0) smooth = 0.0;
            if (smooth > 1.0) smooth = 1.0;
            theta[j] = (1.0 - smooth) * (freq / scale_factor) + smooth * freq;
        }
    }
    for (int pos = 0; pos < max_seq; pos++) {
        for (int j = 0; j < half; j++) {
            double ang = (double)pos * theta[j];
            cos_out[pos * half + j] = (float)cos(ang);
            sin_out[pos * half + j] = (float)sin(ang);
        }
    }
}

/* ---- Pack F32 matrix [rows, cols] -> Split-Q8S / Native FP8 E4M3 (group 128) / BF16 ---- */
static uint16_t f32_to_f16_q(float x) {
    return csm_f32_to_f16(x);
}

static void pack_row_q8s(const float *src, int rows, int cols, uint32_t *qs_dst, uint16_t *ds_dst) {
    int blocks = cols >> 5;
    for (int r = 0; r < rows; r++) {
        const float *row = src + (size_t)r * (size_t)cols;
        for (int b = 0; b < blocks; b++) {
            const float *p = row + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                float a = fabsf(p[i]);
                if (a > amax) amax = a;
            }
            float d = amax / 127.0f;
            float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int bi = r * blocks + b;
            ds_dst[bi] = f32_to_f16_q(d);
            int8_t *qb = (int8_t *)(qs_dst + (size_t)bi * 8u);
            for (int i = 0; i < 32; i++) {
                int v = (int)lrintf(p[i] * inv);
                if (v < -127) v = -127;
                if (v > 127) v = 127;
                qb[i] = (int8_t)v;
            }
        }
    }
}

static void pack_row_fp8_e4m3(const float *src, int rows, int cols, uint32_t *qs_dst, uint16_t *ds_dst) {
    int groups = cols >> 7;
    int qwords = cols >> 2;
    for (int r = 0; r < rows; r++) {
        const float *row = src + (size_t)r * (size_t)cols;
        uint32_t *qrow = qs_dst + (size_t)r * (size_t)qwords;
        for (int g = 0; g < groups; g++) {
            const float *p = row + g * 128;
            float amax = 0.0f;
            for (int i = 0; i < 128; i++) {
                float a = fabsf(p[i]);
                if (a > amax) amax = a;
            }
            float sc = amax / 448.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            ds_dst[(size_t)r * (size_t)groups + (size_t)g] = csm_f32_to_f16(sc);
            for (int w = 0; w < 32; w++) {
                uint32_t c0 = csm_f32_to_fp8_e4m3(p[w * 4 + 0] * inv);
                uint32_t c1 = csm_f32_to_fp8_e4m3(p[w * 4 + 1] * inv);
                uint32_t c2 = csm_f32_to_fp8_e4m3(p[w * 4 + 2] * inv);
                uint32_t c3 = csm_f32_to_fp8_e4m3(p[w * 4 + 3] * inv);
                qrow[g * 32 + w] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
            }
        }
    }
}

static void store_q8s_matrix(const float *src, int rows, int cols, uint8_t *base, size_t *cur, Bf16Slice *out) {
    size_t n_blocks = (size_t)rows * (size_t)(cols >> 5);
    size_t qs_words = n_blocks * 8u;
    size_t q_al = (*cur + 255u) & ~(size_t)255u;
    size_t d_al = (q_al + qs_words * sizeof(uint32_t) + 255u) & ~(size_t)255u;
    pack_row_q8s(src, rows, cols, (uint32_t *)(base + q_al), (uint16_t *)(base + d_al));
    out->qs_off = q_al;
    out->qs_elems = (int64_t)qs_words;
    out->ds_off = d_al;
    out->ds_elems = (int64_t)n_blocks;
    *cur = d_al + n_blocks * sizeof(uint16_t);
}

static void store_fp8_matrix(const float *src, int rows, int cols, uint8_t *base, size_t *cur, Bf16Slice *out) {
    size_t n_groups = (size_t)rows * (size_t)(cols >> 7);
    size_t qs_words = (size_t)rows * (size_t)(cols >> 2);
    size_t q_al = (*cur + 255u) & ~(size_t)255u;
    size_t d_al = (q_al + qs_words * sizeof(uint32_t) + 255u) & ~(size_t)255u;
    pack_row_fp8_e4m3(src, rows, cols, (uint32_t *)(base + q_al), (uint16_t *)(base + d_al));
    out->qs_off = q_al;
    out->qs_elems = (int64_t)qs_words;
    out->ds_off = d_al;
    out->ds_elems = (int64_t)n_groups;
    *cur = d_al + n_groups * sizeof(uint16_t);
}

static void store_bf16_matrix(const float *src, int rows, int cols, uint8_t *base, size_t *cur, Bf16Slice *out) {
    size_t elems = (size_t)rows * (size_t)cols;
    size_t q_al = (*cur + 255u) & ~(size_t)255u;
    uint16_t *dst = (uint16_t *)(base + q_al);
    for (size_t i = 0; i < elems; i++) dst[i] = csm_f32_to_bf16(src[i]);
    out->qs_off = q_al;
    out->qs_elems = (int64_t)elems;
    out->ds_off = q_al;
    out->ds_elems = 0;
    *cur = q_al + elems * sizeof(uint16_t);
}

static void store_weight_matrix(CsmEngine *e, const float *src, int rows, int cols, uint8_t *base, size_t *cur, Bf16Slice *out) {
    if (e->quant_mode == CSM_QUANT_FP8_E4M3) {
        store_fp8_matrix(src, rows, cols, base, cur, out);
    } else if (e->quant_mode == CSM_QUANT_BF16) {
        store_bf16_matrix(src, rows, cols, base, cur, out);
    } else {
        store_q8s_matrix(src, rows, cols, base, cur, out);
    }
    out->cpu_off = 0;
    if (e->cpu_exec && e->cpu_w_f32) {
        size_t need = (size_t)rows * (size_t)cols;
        if (e->cpu_w_cur + need <= e->cpu_w_cap) {
            out->cpu_off = e->cpu_w_cur;
            float *wdst = e->cpu_w_f32 + out->cpu_off;
            e->cpu_w_cur += need;
            if (e->quant_mode == CSM_QUANT_FP8_E4M3) {
                int groups = cols >> 7;
                int qwords = cols >> 2;
                const uint32_t *qs = (const uint32_t *)(base + out->qs_off);
                const uint16_t *ds = (const uint16_t *)(base + out->ds_off);
                for (int r = 0; r < rows; r++) {
                    const uint32_t *wr = qs + (size_t)r * (size_t)qwords;
                    const uint16_t *ws = ds + (size_t)r * (size_t)groups;
                    float *rp = wdst + (size_t)r * (size_t)cols;
                    for (int g = 0; g < groups; g++) {
                        float wsc = csm_f16_to_f32(ws[g]);
                        for (int w_i = 0; w_i < 32; w_i++) {
                            uint32_t pk = wr[g * 32 + w_i];
                            rp[g * 128 + w_i * 4 + 0] = csm_fp8_e4m3_to_f32((uint8_t)(pk & 0xffu)) * wsc;
                            rp[g * 128 + w_i * 4 + 1] = csm_fp8_e4m3_to_f32((uint8_t)((pk >> 8) & 0xffu)) * wsc;
                            rp[g * 128 + w_i * 4 + 2] = csm_fp8_e4m3_to_f32((uint8_t)((pk >> 16) & 0xffu)) * wsc;
                            rp[g * 128 + w_i * 4 + 3] = csm_fp8_e4m3_to_f32((uint8_t)((pk >> 24) & 0xffu)) * wsc;
                        }
                    }
                }
            } else if (e->quant_mode == CSM_QUANT_BF16) {
                const uint16_t *wb = (const uint16_t *)(base + out->qs_off);
                for (size_t i = 0; i < need; i++) wdst[i] = csm_bf16_to_f32(wb[i]);
            } else {
                int blocks = cols >> 5;
                const uint32_t *qs = (const uint32_t *)(base + out->qs_off);
                const uint16_t *ds = (const uint16_t *)(base + out->ds_off);
                for (int r = 0; r < rows; r++) {
                    float *rp = wdst + (size_t)r * (size_t)cols;
                    for (int b = 0; b < blocks; b++) {
                        float d = csm_f16_to_f32(ds[r * blocks + b]);
                        const int8_t *qb = (const int8_t *)(qs + (size_t)(r * blocks + b) * 8u);
                        for (int i = 0; i < 32; i++) rp[b * 32 + i] = (float)qb[i] * d;
                    }
                }
            }
        }
    }
}

static int up_bf16(CsmEngine *e, const CsmStFile *sf, const char *name, uint8_t *base, size_t *cur, int transpose_2d, Bf16Slice *out, char *err, size_t errcap) {
    const CsmStTensor *t = csm_st_find(sf, name);
    if (!t || t->ndim != 2) { csm_set_err(err, errcap, "csm missing 2D tensor: %s", name); return -1; }
    int64_t R = t->shape[0], C = t->shape[1];
    size_t elems = (size_t)R * (size_t)C;
    float *tmp = (float *)malloc(elems * sizeof(float));
    if (!tmp) return -1;
    if (csm_st_read_f32(sf, t, tmp, elems) != 0) { free(tmp); return -1; }
    if (transpose_2d) {
        float *tr = (float *)malloc(elems * sizeof(float));
        if (!tr) { free(tmp); return -1; }
        for (int64_t r = 0; r < R; r++)
            for (int64_t c = 0; c < C; c++)
                tr[c * R + r] = tmp[r * C + c];
        store_weight_matrix(e, tr, (int)C, (int)R, base, cur, out);
        free(tr);
    } else {
        store_weight_matrix(e, tmp, (int)R, (int)C, base, cur, out);
    }
    free(tmp);
    return 0;
}

static int up_f32(const CsmStFile *sf, const char *name, uint8_t *base, size_t *cur, F32Slice *out, char *err, size_t errcap) {
    const CsmStTensor *t = csm_st_find(sf, name);
    if (!t) { csm_set_err(err, errcap, "csm missing tensor: %s", name); return -1; }
    size_t elems = 1;
    for (int i = 0; i < t->ndim; i++) elems *= (size_t)t->shape[i];
    size_t al = (*cur + 255u) & ~(size_t)255u;
    if (csm_st_read_f32(sf, t, (float *)(base + al), elems) != 0) return -1;
    out->off = al;
    out->elems = (int64_t)elems;
    *cur = al + elems * sizeof(float);
    return 0;
}

static int load_csm_kernels(CsmKernels *k, const char *kernel_path, char *err, size_t errcap) {
#if !defined(__APPLE__)
    (void)kernel_path;
    double comp_s = 0.0;
    if (pm_compile_fast(g_csm_cuda_src, strlen(g_csm_cuda_src), "csm-cuda-kernels", &k->mod, &comp_s) != PM_OK) {
        csm_set_err(err, errcap, "CUDA NVRTC compile failed: %s", pm_log());
        return -1;
    }
    static const char *names[36] = {
        "csm_rmsnorm_f32", "csm_gemm_bf16", "csm_matvec_bf16", "csm_gemm_q8_0", "csm_matvec_q8_0",
        "csm_proj2_q8s", "csm_gemm_q8s", "csm_rope_interleaved", "csm_kv_store", "csm_gqa_prefill",
        "csm_gqa_decode", "csm_swiglu_mul", "csm_vec_add_scale", "csm_lora_a", "csm_lora_b_add",
        "mimi_ln_f32", "mimi_gemm_f32", "mimi_rope_half", "mimi_attn_window", "mimi_gelu",
        "mimi_elu", "mimi_layerscale_add", "mimi_transpose_2d", "mimi_conv1d_causal", "mimi_conv_transpose1d_causal",
        "st_conv1d_k3_gelu", "st_bidir_attn",
        "csm_matvec_fp8", "csm_gemm_fp8", "csm_kv_store_fp8", "csm_gqa_prefill_fp8", "csm_gqa_decode_fp8",
        "csm_kv_store_bf16", "csm_gqa_prefill_bf16", "csm_gqa_decode_bf16", "csm_sample_cb_embed"
    };
    PmKernel out[36] = {0};
    if (pm_kernels_batch(k->mod, names, 36, out) != PM_OK) {
        csm_set_err(err, errcap, "CUDA kernel lookup failed: %s", pm_log());
        return -1;
    }
    k->k_rmsnorm                    = out[0];
    k->k_gemm_bf16                  = out[1];
    k->k_matvec_bf16                = out[2];
    k->k_gemm_q8_0                  = out[3];
    k->k_matvec_q8_0                = out[4];
    k->k_proj2_q8s                  = out[5];
    k->k_gemm_q8s                   = out[6];
    k->k_rope_interleaved           = out[7];
    k->k_kv_store                   = out[8];
    k->k_gqa_prefill                = out[9];
    k->k_gqa_decode                 = out[10];
    k->k_swiglu_mul                 = out[11];
    k->k_vec_add_scale              = out[12];
    k->k_lora_a                     = out[13];
    k->k_lora_b_add                 = out[14];
    k->k_mimi_ln                    = out[15];
    k->k_mimi_gemm_f32              = out[16];
    k->k_mimi_rope_half             = out[17];
    k->k_mimi_attn_window           = out[18];
    k->k_mimi_gelu                  = out[19];
    k->k_mimi_elu                   = out[20];
    k->k_mimi_layerscale_add        = out[21];
    k->k_mimi_transpose_2d          = out[22];
    k->k_mimi_conv1d_causal         = out[23];
    k->k_mimi_conv_transpose1d_causal = out[24];
    k->k_st_conv1d_k3_gelu          = out[25];
    k->k_st_bidir_attn              = out[26];
    k->k_matvec_fp8                 = out[27];
    k->k_gemm_fp8                   = out[28];
    k->k_kv_store_fp8               = out[29];
    k->k_gqa_prefill_fp8            = out[30];
    k->k_gqa_decode_fp8             = out[31];
    k->k_kv_store_bf16              = out[32];
    k->k_gqa_prefill_bf16           = out[33];
    k->k_gqa_decode_bf16            = out[34];
    k->k_sample_cb_embed            = out[35];
    return 0;
#else
    FILE *fp = fopen(kernel_path, "rb");
    if (!fp) { csm_set_err(err, errcap, "open kernel file %s: %s", kernel_path, strerror(errno)); return -1; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *src = (char *)malloc((size_t)sz + 1);
    if (!src || fread(src, 1, (size_t)sz, fp) != (size_t)sz) { free(src); fclose(fp); return -1; }
    fclose(fp);
    src[sz] = '\0';

    double comp_s = 0.0;
    if (pm_compile_fast(src, (size_t)sz, "csm-kernels", &k->mod, &comp_s) != PM_OK) {
        free(src);
        csm_set_err(err, errcap, "Metal compile failed: %s", pm_log());
        return -1;
    }
    free(src);

    static const char *names[27] = {
        "csm_rmsnorm_f32",
        "csm_gemm_bf16",
        "csm_matvec_bf16",
        "csm_gemm_q8_0",
        "csm_matvec_q8_0",
        "csm_proj2_q8s",
        "csm_gemm_q8s",
        "csm_rope_interleaved",
        "csm_kv_store",
        "csm_gqa_prefill",
        "csm_gqa_decode",
        "csm_swiglu_mul",
        "csm_vec_add_scale",
        "csm_lora_a",
        "csm_lora_b_add",
        "mimi_ln_f32",
        "mimi_gemm_f32",
        "mimi_rope_half",
        "mimi_attn_window",
        "mimi_gelu",
        "mimi_elu",
        "mimi_layerscale_add",
        "mimi_transpose_2d",
        "mimi_conv1d_causal",
        "mimi_conv_transpose1d_causal",
        "st_conv1d_k3_gelu",
        "st_bidir_attn"
    };
    PmKernel out[27] = {0};
    if (pm_kernels_batch(k->mod, names, 27, out) != PM_OK) {
        csm_set_err(err, errcap, "Metal pipeline build failed: %s", pm_log());
        return -1;
    }
    k->k_rmsnorm                    = out[0];
    k->k_gemm_bf16                  = out[1];
    k->k_matvec_bf16                = out[2];
    k->k_gemm_q8_0                  = out[3];
    k->k_matvec_q8_0                = out[4];
    k->k_proj2_q8s                  = out[5];
    k->k_gemm_q8s                   = out[6];
    k->k_rope_interleaved           = out[7];
    k->k_kv_store                   = out[8];
    k->k_gqa_prefill                = out[9];
    k->k_gqa_decode                 = out[10];
    k->k_swiglu_mul                 = out[11];
    k->k_vec_add_scale              = out[12];
    k->k_lora_a                     = out[13];
    k->k_lora_b_add                 = out[14];
    k->k_mimi_ln                    = out[15];
    k->k_mimi_gemm_f32              = out[16];
    k->k_mimi_rope_half             = out[17];
    k->k_mimi_attn_window           = out[18];
    k->k_mimi_gelu                  = out[19];
    k->k_mimi_elu                   = out[20];
    k->k_mimi_layerscale_add        = out[21];
    k->k_mimi_transpose_2d          = out[22];
    k->k_mimi_conv1d_causal         = out[23];
    k->k_mimi_conv_transpose1d_causal = out[24];
    k->k_st_conv1d_k3_gelu          = out[25];
    k->k_st_bidir_attn              = out[26];
    return 0;
#endif
}

static int resolve_tokenizer_path(const char *csm_dir, const char *explicit_path, char *out, size_t cap) {
    struct stat sb;
    if (explicit_path && explicit_path[0] && stat(explicit_path, &sb) == 0) {
        snprintf(out, cap, "%s", explicit_path);
        return 0;
    }
    if (csm_dir && csm_dir[0]) {
        snprintf(out, cap, "%s/tokenizer.json", csm_dir);
        if (stat(out, &sb) == 0) return 0;
    }

    const char *home = getenv("HOME");
    if (home) {
        char base[1024];
        snprintf(base, sizeof(base), "%s/.cache/huggingface/hub/models--unsloth--Llama-3.2-1B/snapshots", home);
        DIR *d = opendir(base);
        if (d) {
            struct dirent *de;
            while ((de = readdir(d)) != NULL) {
                if (de->d_name[0] == '.') continue;
                snprintf(out, cap, "%s/%s/tokenizer.json", base, de->d_name);
                if (stat(out, &sb) == 0) { closedir(d); return 0; }
            }
            closedir(d);
        }
    }
    return -1;
}

static int encode_segment_tokens(const CsmEngine *e, int speaker_id, const char *text, int32_t **out_ids, int *out_len) {
    if (e->tok) {
        return csm_tok_encode_segment(e->tok, speaker_id, text, out_ids, out_len);
    }
    if (!text) return -1;
    size_t slen = strlen(text);
    int n = (int)(slen > 256 ? 256 : slen) + 3;
    int32_t *ids = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!ids) return -1;
    ids[0] = 1;
    ids[1] = 2 + (speaker_id & 3);
    for (int i = 0; i < n - 3; i++) {
        ids[2 + i] = 8 + (((unsigned char)text[i]) % (e->tvocab_loaded - 16));
    }
    ids[n - 1] = 3;
    *out_ids = ids;
    *out_len = n;
    return 0;
}

/* ---- Built-in Sesame CSM-1B Prompts ---- */
static const char *PROMPT_CONV_A_TEXT =
    "like revising for an exam I'd have to try and like keep up the momentum because I'd "
    "start really early I'd be like okay I'm gonna start revising now and then like "
    "you're revising for ages and then I just like start losing steam I didn't do that "
    "for the exam we had recently to be fair that was a more of a last minute scenario "
    "but like yeah I'm trying to like yeah I noticed this yesterday that like Mondays I "
    "sort of start the day with this not like a panic but like a";

static const char *PROMPT_CONV_B_TEXT =
    "like a super Mario level. Like it's very like high detail. And like, once you get "
    "into the park, it just like, everything looks like a computer game and they have all "
    "these, like, you know, if, if there's like a, you know, like in a Mario game, they "
    "will have like a question block. And if you like, you know, punch it, a coin will "
    "come out. So like everyone, when they come into the park, they get like this little "
    "bracelet and then you can go punching question blocks around.";

static const char *PROMPT_READ_A_TEXT =
    "And Lake turned round upon me, a little abruptly, with his odd yellowish eyes, a little "
    "like those of the sea eagle, and the ghost of his smile that flickered on his singularly "
    "pale face, with a stern and insidious look, confronted me.";

static const char *PROMPT_READ_B_TEXT =
    "He was such a big boy that he wore high boots and carried a jackknife. He gazed and "
    "gazed at the cap, and could not keep from fingering the blue tassel.";

static const char *PROMPT_READ_C_TEXT =
    "All passed so quickly. There was so much going on around him. The tree quite forgot to "
    "look to himself.";

static const char *PROMPT_READ_D_TEXT =
    "Suddenly I was back in the old days before you felt we ought to drift apart. It was some "
    "trick, the way your eyebrows raised.";

static void add_builtin_prompt(CsmEngine *e, const char *name, int spk, const char *txt, const char *rel_wav) {
    if (e->num_prompts >= CSM_MAX_PROMPTS) return;
    struct stat sb;
    char p[1024];
    snprintf(p, sizeof(p), "%s/prompts/%s", e->csm_dir, rel_wav);
    if (stat(p, &sb) != 0) return;
    CsmPromptCache *pc = &e->prompts[e->num_prompts++];
    snprintf(pc->name, sizeof(pc->name), "%s", name);
    pc->speaker_id = spk;
    snprintf(pc->text, sizeof(pc->text), "%s", txt);
    snprintf(pc->wav_path, sizeof(pc->wav_path), "%s", p);
}

static void register_builtin_prompts(CsmEngine *e) {
    add_builtin_prompt(e, "conversational_a", 0, PROMPT_CONV_A_TEXT, "conversational_a.wav");
    add_builtin_prompt(e, "conversational_b", 1, PROMPT_CONV_B_TEXT, "conversational_b.wav");
    add_builtin_prompt(e, "read_speech_a", 0, PROMPT_READ_A_TEXT, "read_speech_a.wav");
    add_builtin_prompt(e, "read_speech_b", 1, PROMPT_READ_B_TEXT, "read_speech_b.wav");
    add_builtin_prompt(e, "read_speech_c", 0, PROMPT_READ_C_TEXT, "read_speech_c.wav");
    add_builtin_prompt(e, "read_speech_d", 0, PROMPT_READ_D_TEXT, "read_speech_d.wav");
}

static void invalidate_prompt_kv_caches(CsmEngine *e) {
    for (int i = 0; i < e->num_prompts; i++) {
        e->prompts[i].kv_ready = 0;
        e->prompts[i].kv_len = 0;
        for (int l = 0; l < CSM_B_LAYERS; l++) {
            free(e->prompts[i].k_snap[l]); e->prompts[i].k_snap[l] = NULL;
            free(e->prompts[i].v_snap[l]); e->prompts[i].v_snap[l] = NULL;
            free(e->prompts[i].k_sc_snap[l]); e->prompts[i].k_sc_snap[l] = NULL;
            free(e->prompts[i].v_sc_snap[l]); e->prompts[i].v_sc_snap[l] = NULL;
        }
    }
}

/* ---- Host Reference Execution (used for FP8/BF16 synthetic tests on macOS or CPU-only hosts) ---- */
static void cpu_rmsnorm_f32(const float *x, const float *w, float *out, int n_tok, int dim, float eps) {
    for (int t = 0; t < n_tok; t++) {
        const float *xr = x + (size_t)t * (size_t)dim;
        float *orow = out + (size_t)t * (size_t)dim;
        float ss = 0.0f;
        for (int i = 0; i < dim; i++) ss += xr[i] * xr[i];
        float inv = 1.0f / sqrtf(ss / (float)dim + eps);
        for (int i = 0; i < dim; i++) orow[i] = xr[i] * inv * w[i];
    }
}

static void cpu_linear_exec(
    const CsmEngine *e, int n_tok, int rows, int cols, int add, Bf16Slice w,
    const float *x, float *out, const CsmLoraSlot *lora
) {
    static float s_fp8_lut[256];
    if (s_fp8_lut[0x38] == 0.0f) {
        for (int c = 0; c < 256; c++) s_fp8_lut[c] = csm_fp8_e4m3_to_f32((uint8_t)c);
    }
    const float *w_dq = e->cpu_w_f32 + w.cpu_off;
    if (e->quant_mode == CSM_QUANT_FP8_E4M3) {
        int groups = cols >> 7;
        float x_stack[2 * CSM_B_INTER];
        float *x_q = ((size_t)n_tok * (size_t)cols <= 2u * CSM_B_INTER)
                   ? x_stack : (float *)malloc((size_t)n_tok * (size_t)cols * sizeof(float));
        for (int t = 0; t < n_tok; t++) {
            for (int g = 0; g < groups; g++) {
                const float *xp = x + (size_t)t * (size_t)cols + (size_t)g * 128u;
                float amax = 0.0f;
                for (int i = 0; i < 128; i++) { float a = fabsf(xp[i]); if (a > amax) amax = a; }
                float sc = amax / 448.0f;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                float *xqp = x_q + (size_t)t * (size_t)cols + (size_t)g * 128u;
                for (int i = 0; i < 128; i++) xqp[i] = s_fp8_lut[csm_f32_to_fp8_e4m3(xp[i] * inv)] * sc;
            }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    n_tok, rows, cols, 1.0f, x_q, cols, w_dq, cols, add ? 1.0f : 0.0f, out, rows);
        if (x_q != x_stack) free(x_q);
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    n_tok, rows, cols, 1.0f, x, cols, w_dq, cols, add ? 1.0f : 0.0f, out, rows);
    }
    if (lora && lora->active && e->lora_scale != 0.0f && e->lora_w_buf) {
        const float *la = (const float *)((const uint8_t *)pm_contents(e->lora_w_buf) + lora->a_off);
        const float *lb = (const float *)((const uint8_t *)pm_contents(e->lora_w_buf) + lora->b_off);
        float eff = e->lora_scale * lora->alpha_scale;
        float tmp_r[64];
        for (int t = 0; t < n_tok; t++) {
            const float *xt = x + (size_t)t * (size_t)lora->in_dim;
            for (int rk = 0; rk < lora->rank; rk++) {
                float s = 0.0f;
                for (int k = 0; k < lora->in_dim; k++) s += xt[k] * la[(size_t)rk * (size_t)lora->in_dim + (size_t)k];
                tmp_r[rk] = s;
            }
            for (int o = 0; o < lora->out_dim; o++) {
                float s = 0.0f;
                for (int rk = 0; rk < lora->rank; rk++) s += tmp_r[rk] * lb[(size_t)o * (size_t)lora->rank + (size_t)rk];
                out[(size_t)t * (size_t)lora->out_dim + (size_t)o] += eff * s;
            }
        }
    }
}

static void cpu_rope_interleaved(float *buf, int n_tok, int heads, int hd, int pos_off, const float *cos_t, const float *sin_t) {
    int half = hd >> 1;
    for (int t = 0; t < n_tok; t++) {
        int pos = pos_off + t;
        const float *cs = cos_t + (size_t)pos * (size_t)half;
        const float *sn = sin_t + (size_t)pos * (size_t)half;
        for (int h = 0; h < heads; h++) {
            float *v = buf + ((size_t)t * (size_t)heads + (size_t)h) * (size_t)hd;
            for (int j = 0; j < half; j++) {
                float x0 = v[2 * j], x1 = v[2 * j + 1];
                v[2 * j]     = x0 * cs[j] - x1 * sn[j];
                v[2 * j + 1] = x1 * cs[j] + x0 * sn[j];
            }
        }
    }
}

/* ---- Linear + Optional LoRA Dispatch Helper (FP8 Tensor Core / BF16 / Split-Q8S) ---- */
static void dispatch_linear_q8s(
    PmBatch batch,
    const CsmEngine *e,
    int n_tok,
    int rows,
    int cols,
    int add,
    Bf16Slice w,
    PmBuffer x_buf,
    int64_t x_off,
    PmBuffer out_buf,
    int64_t out_off,
    PmBuffer tmp_add_buf, /* scratch buffer of size [n_tok, rows] used when add!=0 && n_tok<=8 */
    const CsmLoraSlot *lora
) {
    if (e->quant_mode == CSM_QUANT_FP8_E4M3) {
        if (n_tok <= 2) {
#if defined(CSM_LINUX_CUDA)
            (void)tmp_add_buf;
            PmArg a[] = {
                csm_arg_int(rows), csm_arg_int(cols), csm_arg_int(n_tok), csm_arg_int(add),
                csm_arg_view(e->w_bf16, (int64_t)w.qs_off, w.qs_elems),
                csm_arg_view(e->w_bf16, (int64_t)w.ds_off, w.ds_elems),
                csm_arg_view(x_buf, x_off, (int64_t)n_tok * cols),
                csm_arg_view(out_buf, out_off, (int64_t)n_tok * rows)
            };
            pm_launch(batch, e->k.k_matvec_fp8, (rows + 15) / 16, 256, 256, a, 8);
#else
            PmBuffer dst = (add != 0 && tmp_add_buf != NULL) ? tmp_add_buf : out_buf;
            int64_t doff = (add != 0 && tmp_add_buf != NULL) ? 0 : out_off;
            PmArg a[] = {
                csm_arg_int(rows), csm_arg_int(cols), csm_arg_int(n_tok),
                csm_arg_view(e->w_bf16, (int64_t)w.qs_off, w.qs_elems),
                csm_arg_view(e->w_bf16, (int64_t)w.ds_off, w.ds_elems),
                csm_arg_view(x_buf, x_off, (int64_t)n_tok * cols),
                csm_arg_view(dst, doff, (int64_t)n_tok * rows)
            };
            pm_launch(batch, e->k.k_matvec_fp8, (rows + 1) / 2, 32, 128, a, 7);
            if (add != 0 && tmp_add_buf != NULL) {
                pm_barrier(batch);
                PmArg va[] = {
                    csm_arg_int((int64_t)n_tok * rows), csm_arg_f32(1.0f),
                    csm_arg_view(tmp_add_buf, 0, (int64_t)n_tok * rows),
                    csm_arg_view(out_buf, out_off, (int64_t)n_tok * rows)
                };
                pm_launch(batch, e->k.k_vec_add_scale, (int64_t)n_tok * rows, 1, 128, va, 4);
            }
#endif
        } else {
            int tt = (n_tok + 63) / 64;
            int rt = (rows + 31) / 32;
            PmArg a[] = {
                csm_arg_int(rows), csm_arg_int(cols), csm_arg_int(n_tok), csm_arg_int(add),
                csm_arg_view(e->w_bf16, (int64_t)w.qs_off, w.qs_elems),
                csm_arg_view(e->w_bf16, (int64_t)w.ds_off, w.ds_elems),
                csm_arg_view(x_buf, x_off, (int64_t)n_tok * cols),
                csm_arg_view(out_buf, out_off, (int64_t)n_tok * rows)
            };
            pm_launch(batch, e->k.k_gemm_fp8, tt * rt, 128, 128, a, 8);
        }
    } else if (e->quant_mode == CSM_QUANT_BF16) {
        if (n_tok == 1) {
            PmArg a[] = {
                csm_arg_int(rows), csm_arg_int(cols), csm_arg_int(add),
                csm_arg_view(e->w_bf16, (int64_t)w.qs_off, w.qs_elems),
                csm_arg_view(x_buf, x_off, cols),
                csm_arg_view(out_buf, out_off, rows)
            };
            pm_launch(batch, e->k.k_matvec_bf16, (rows + 7) / 8, 128, 128, a, 6);
        } else {
            int tt = (n_tok + 63) / 64;
            int rt = (rows + 31) / 32;
            PmArg a[] = {
                csm_arg_int(rows), csm_arg_int(cols), csm_arg_int(n_tok), csm_arg_int(add),
                csm_arg_view(e->w_bf16, (int64_t)w.qs_off, w.qs_elems),
                csm_arg_view(x_buf, x_off, (int64_t)n_tok * cols),
                csm_arg_view(out_buf, out_off, (int64_t)n_tok * rows)
            };
            pm_launch(batch, e->k.k_gemm_bf16, tt * rt, 128, 128, a, 7);
        }
    } else if (n_tok <= 8) {
        PmBuffer dst = (add != 0 && tmp_add_buf != NULL) ? tmp_add_buf : out_buf;
        int64_t doff = (add != 0 && tmp_add_buf != NULL) ? 0 : out_off;
        PmArg a[] = {
            csm_arg_int(rows), csm_arg_int(cols), csm_arg_int(n_tok),
            csm_arg_view(e->w_bf16, (int64_t)w.qs_off, w.qs_elems),
            csm_arg_view(e->w_bf16, (int64_t)w.ds_off, w.ds_elems),
            csm_arg_view(x_buf, x_off, (int64_t)n_tok * cols),
            csm_arg_view(dst, doff, (int64_t)n_tok * rows)
        };
        pm_launch(batch, e->k.k_proj2_q8s, (rows + 1) / 2, 32, 128, a, 7);
        if (add != 0 && tmp_add_buf != NULL) {
            pm_barrier(batch);
            PmArg va[] = {
                csm_arg_int((int64_t)n_tok * rows), csm_arg_f32(1.0f),
                csm_arg_view(tmp_add_buf, 0, (int64_t)n_tok * rows),
                csm_arg_view(out_buf, out_off, (int64_t)n_tok * rows)
            };
            pm_launch(batch, e->k.k_vec_add_scale, (int64_t)n_tok * rows, 1, 128, va, 4);
        }
    } else {
        int tt = (n_tok + 63) / 64;
        int rt = (rows + 31) / 32;
        PmArg a[] = {
            csm_arg_int(rows), csm_arg_int(cols), csm_arg_int(n_tok), csm_arg_int(add),
            csm_arg_view(e->w_bf16, (int64_t)w.qs_off, w.qs_elems),
            csm_arg_view(e->w_bf16, (int64_t)w.ds_off, w.ds_elems),
            csm_arg_view(x_buf, x_off, (int64_t)n_tok * cols),
            csm_arg_view(out_buf, out_off, (int64_t)n_tok * rows)
        };
        pm_launch(batch, e->k.k_gemm_q8s, tt * rt, 128, 128, a, 8);
    }
    if (lora && lora->active && e->lora_scale != 0.0f && e->lora_w_buf) {
        pm_barrier(batch);
        float eff_scale = e->lora_scale * lora->alpha_scale;
        PmArg la[] = {
            csm_arg_int(lora->rank), csm_arg_int(lora->in_dim),
            csm_arg_view(e->lora_w_buf, (int64_t)lora->a_off, (int64_t)lora->rank * lora->in_dim),
            csm_arg_view(x_buf, x_off, (int64_t)n_tok * lora->in_dim),
            csm_arg_view(e->lora_tmp, 0, (int64_t)n_tok * lora->rank)
        };
        pm_launch(batch, e->k.k_lora_a, (int64_t)n_tok * lora->rank, 32, 32, la, 5);
        pm_barrier(batch);
        PmArg lb[] = {
            csm_arg_int(lora->out_dim), csm_arg_int(lora->rank), csm_arg_f32(eff_scale),
            csm_arg_view(e->lora_w_buf, (int64_t)lora->b_off, (int64_t)lora->out_dim * lora->rank),
            csm_arg_view(e->lora_tmp, 0, (int64_t)n_tok * lora->rank),
            csm_arg_view(out_buf, out_off, (int64_t)n_tok * lora->out_dim)
        };
        pm_launch(batch, e->k.k_lora_b_add, (int64_t)n_tok * lora->out_dim, 1, 128, lb, 6);
    }
}

#define dispatch_linear_bf16(b, e, nt, r, c, add, w, xb, xo, ob, oo, lr) \
    dispatch_linear_q8s(b, e, nt, r, c, add, w, xb, xo, ob, oo, ((r) == CSM_B_DIM ? (e)->b_norm_out : (e)->d_norm_out), lr)

static inline int check_barge_in(const CsmSpeakOptions *o, const CsmEngine *e, uint64_t start_epoch);

static int cpu_backbone_chunk(
    CsmEngine *e, int n_tok, int pos_offset, int compute_cb0,
    const CsmSpeakOptions *abort_opts, uint64_t start_epoch, int *out_barge_in,
    float (*capture_sum_h)[CSM_B_DIM]
) {
    const uint8_t *fbase = (const uint8_t *)pm_contents(e->w_f32);
    float *bx = (float *)pm_contents(e->b_x);
    float *bn = (float *)pm_contents(e->b_norm_out);
    float *bq = (float *)pm_contents(e->b_q);
    float *bk = (float *)pm_contents(e->b_k);
    float *bv = (float *)pm_contents(e->b_v);
    float *ba = (float *)pm_contents(e->b_attn);
    float *bg = (float *)pm_contents(e->b_gate);
    float *bu = (float *)pm_contents(e->b_up);
    const float *rcos = (const float *)(fbase + e->b_rope_cos.off);
    const float *rsin = (const float *)(fbase + e->b_rope_sin.off);

    for (int l = 0; l < e->num_b_layers; l++) {
        if (abort_opts && check_barge_in(abort_opts, e, start_epoch)) {
            if (out_barge_in) *out_barge_in = 1;
            return -1;
        }
        const CsmLayerW *lw = &e->b_layers[l];
        cpu_rmsnorm_f32(bx, (const float *)(fbase + lw->ln1.off), bn, n_tok, CSM_B_DIM, 1e-5f);
        cpu_linear_exec(e, n_tok, CSM_B_DIM, CSM_B_DIM, 0, lw->q, bn, bq, &e->b_lora[l][0]);
        cpu_linear_exec(e, n_tok, CSM_B_KVDIM, CSM_B_DIM, 0, lw->k, bn, bk, &e->b_lora[l][1]);
        cpu_linear_exec(e, n_tok, CSM_B_KVDIM, CSM_B_DIM, 0, lw->v, bn, bv, &e->b_lora[l][2]);
        cpu_rope_interleaved(bq, n_tok, CSM_B_HEADS, CSM_B_HD, pos_offset, rcos, rsin);
        cpu_rope_interleaved(bk, n_tok, CSM_B_KVH, CSM_B_HD, pos_offset, rcos, rsin);

        uint8_t *kc_raw = (uint8_t *)pm_contents(e->b_kc[l]);
        uint8_t *vc_raw = (uint8_t *)pm_contents(e->b_vc[l]);
        if (e->kv_mode == CSM_KV_FP8) {
            uint16_t *ksc = (uint16_t *)(kc_raw + CSM_FP8_KV_SCALE_OFF);
            uint16_t *vsc = (uint16_t *)(vc_raw + CSM_FP8_KV_SCALE_OFF);
            for (int t = 0; t < n_tok; t++) {
                int pos = pos_offset + t;
                for (int kh = 0; kh < CSM_B_KVH; kh++) {
                    const float *kp = bk + (size_t)(t * CSM_B_KVDIM + kh * CSM_B_HD);
                    const float *vp = bv + (size_t)(t * CSM_B_KVDIM + kh * CSM_B_HD);
                    float km = 0.0f, vm = 0.0f;
                    for (int d = 0; d < CSM_B_HD; d++) {
                        if (fabsf(kp[d]) > km) km = fabsf(kp[d]);
                        if (fabsf(vp[d]) > vm) vm = fabsf(vp[d]);
                    }
                    float ks = km / 448.0f, vs = vm / 448.0f;
                    float kinv = ks > 0.0f ? (1.0f / ks) : 0.0f;
                    float vinv = vs > 0.0f ? (1.0f / vs) : 0.0f;
                    uint8_t *kd = kc_raw + (size_t)pos * CSM_B_KVDIM + (size_t)kh * CSM_B_HD;
                    uint8_t *vd = vc_raw + (size_t)pos * CSM_B_KVDIM + (size_t)kh * CSM_B_HD;
                    for (int d = 0; d < CSM_B_HD; d++) {
                        kd[d] = csm_f32_to_fp8_e4m3(kp[d] * kinv);
                        vd[d] = csm_f32_to_fp8_e4m3(vp[d] * vinv);
                    }
                    ksc[pos * CSM_B_KVH + kh] = csm_f32_to_f16(ks);
                    vsc[pos * CSM_B_KVH + kh] = csm_f32_to_f16(vs);
                }
            }
            float sc = 1.0f / sqrtf((float)CSM_B_HD);
            for (int t = 0; t < n_tok; t++) {
                int max_p = pos_offset + t;
                for (int h = 0; h < CSM_B_HEADS; h++) {
                    int kh = (h * CSM_B_KVH) / CSM_B_HEADS;
                    const float *qv = bq + (size_t)(t * CSM_B_DIM + h * CSM_B_HD);
                    float best = -1e30f, denom = 0.0f, acc[64] = {0};
                    for (int p = 0; p <= max_p; p++) {
                        const uint8_t *kv = kc_raw + (size_t)p * CSM_B_KVDIM + (size_t)kh * CSM_B_HD;
                        float ks = csm_f16_to_f32(ksc[p * CSM_B_KVH + kh]);
                        float dot = 0.0f;
                        for (int d = 0; d < CSM_B_HD; d++) dot += qv[d] * csm_fp8_e4m3_to_f32(kv[d]);
                        dot *= (ks * sc);
                        float mn = dot > best ? dot : best;
                        float fac = expf(best - mn), w = expf(dot - mn);
                        denom = denom * fac + w; best = mn;
                        const uint8_t *vv = vc_raw + (size_t)p * CSM_B_KVDIM + (size_t)kh * CSM_B_HD;
                        float vs = csm_f16_to_f32(vsc[p * CSM_B_KVH + kh]) * w;
                        for (int d = 0; d < CSM_B_HD; d++) acc[d] = acc[d] * fac + vs * csm_fp8_e4m3_to_f32(vv[d]);
                    }
                    float inv = 1.0f / denom;
                    float *ov = ba + (size_t)(t * CSM_B_DIM + h * CSM_B_HD);
                    for (int d = 0; d < CSM_B_HD; d++) ov[d] = acc[d] * inv;
                }
            }
        } else if (e->kv_mode == CSM_KV_BF16) {
            uint16_t *kc16 = (uint16_t *)kc_raw;
            uint16_t *vc16 = (uint16_t *)vc_raw;
            for (int i = 0; i < n_tok * CSM_B_KVDIM; i++) {
                kc16[(size_t)pos_offset * CSM_B_KVDIM + (size_t)i] = csm_f32_to_bf16(bk[i]);
                vc16[(size_t)pos_offset * CSM_B_KVDIM + (size_t)i] = csm_f32_to_bf16(bv[i]);
            }
            float sc = 1.0f / sqrtf((float)CSM_B_HD);
            for (int t = 0; t < n_tok; t++) {
                int max_p = pos_offset + t;
                for (int h = 0; h < CSM_B_HEADS; h++) {
                    int kh = (h * CSM_B_KVH) / CSM_B_HEADS;
                    const float *qv = bq + (size_t)(t * CSM_B_DIM + h * CSM_B_HD);
                    float best = -1e30f, denom = 0.0f, acc[64] = {0};
                    for (int p = 0; p <= max_p; p++) {
                        const uint16_t *kv = kc16 + (size_t)p * CSM_B_KVDIM + (size_t)kh * CSM_B_HD;
                        float dot = 0.0f;
                        for (int d = 0; d < CSM_B_HD; d++) dot += qv[d] * csm_bf16_to_f32(kv[d]);
                        dot *= sc;
                        float mn = dot > best ? dot : best;
                        float fac = expf(best - mn), w = expf(dot - mn);
                        denom = denom * fac + w; best = mn;
                        const uint16_t *vv = vc16 + (size_t)p * CSM_B_KVDIM + (size_t)kh * CSM_B_HD;
                        for (int d = 0; d < CSM_B_HD; d++) acc[d] = acc[d] * fac + w * csm_bf16_to_f32(vv[d]);
                    }
                    float inv = 1.0f / denom;
                    float *ov = ba + (size_t)(t * CSM_B_DIM + h * CSM_B_HD);
                    for (int d = 0; d < CSM_B_HD; d++) ov[d] = acc[d] * inv;
                }
            }
        } else {
            float *kcf = (float *)kc_raw;
            float *vcf = (float *)vc_raw;
            memcpy(kcf + (size_t)pos_offset * CSM_B_KVDIM, bk, (size_t)n_tok * CSM_B_KVDIM * sizeof(float));
            memcpy(vcf + (size_t)pos_offset * CSM_B_KVDIM, bv, (size_t)n_tok * CSM_B_KVDIM * sizeof(float));
            float sc = 1.0f / sqrtf((float)CSM_B_HD);
            for (int t = 0; t < n_tok; t++) {
                int max_p = pos_offset + t;
                for (int h = 0; h < CSM_B_HEADS; h++) {
                    int kh = (h * CSM_B_KVH) / CSM_B_HEADS;
                    const float *qv = bq + (size_t)(t * CSM_B_DIM + h * CSM_B_HD);
                    float best = -1e30f, denom = 0.0f, acc[64] = {0};
                    for (int p = 0; p <= max_p; p++) {
                        const float *kv = kcf + (size_t)p * CSM_B_KVDIM + (size_t)kh * CSM_B_HD;
                        float dot = 0.0f;
                        for (int d = 0; d < CSM_B_HD; d++) dot += qv[d] * kv[d];
                        dot *= sc;
                        float mn = dot > best ? dot : best;
                        float fac = expf(best - mn), w = expf(dot - mn);
                        denom = denom * fac + w; best = mn;
                        const float *vv = vcf + (size_t)p * CSM_B_KVDIM + (size_t)kh * CSM_B_HD;
                        for (int d = 0; d < CSM_B_HD; d++) acc[d] = acc[d] * fac + w * vv[d];
                    }
                    float inv = 1.0f / denom;
                    float *ov = ba + (size_t)(t * CSM_B_DIM + h * CSM_B_HD);
                    for (int d = 0; d < CSM_B_HD; d++) ov[d] = acc[d] * inv;
                }
            }
        }

        cpu_linear_exec(e, n_tok, CSM_B_DIM, CSM_B_DIM, 1, lw->o, ba, bx, &e->b_lora[l][3]);
        cpu_rmsnorm_f32(bx, (const float *)(fbase + lw->ln2.off), bn, n_tok, CSM_B_DIM, 1e-5f);
        cpu_linear_exec(e, n_tok, CSM_B_INTER, CSM_B_DIM, 0, lw->gate, bn, bg, NULL);
        cpu_linear_exec(e, n_tok, CSM_B_INTER, CSM_B_DIM, 0, lw->up, bn, bu, NULL);
        for (int i = 0; i < n_tok * CSM_B_INTER; i++) {
            float v = bg[i];
            bg[i] = (v / (1.0f + expf(-v))) * bu[i];
        }
        cpu_linear_exec(e, n_tok, CSM_B_DIM, CSM_B_INTER, 1, lw->down, bg, bx, NULL);

        if (e->steer_scale[l] != 0.0f && e->steer_buf) {
            const float *sv = (const float *)pm_contents(e->steer_buf) + (size_t)l * CSM_B_DIM;
            float ssc = e->steer_scale[l];
            for (int t = 0; t < n_tok; t++)
                for (int d = 0; d < CSM_B_DIM; d++)
                    bx[(size_t)t * CSM_B_DIM + (size_t)d] += ssc * sv[d];
        }
        if (capture_sum_h) {
            for (int t = 0; t < n_tok; t++)
                for (int d = 0; d < CSM_B_DIM; d++)
                    capture_sum_h[l][d] += bx[(size_t)t * CSM_B_DIM + (size_t)d];
        }
    }

    if (compute_cb0) {
        float *lh = (float *)pm_contents(e->b_last_h);
        float *lg = (float *)pm_contents(e->b_cb0_logits);
        cpu_rmsnorm_f32(bx + (size_t)(n_tok - 1) * CSM_B_DIM, (const float *)(fbase + e->b_norm.off), lh, 1, CSM_B_DIM, 1e-5f);
        cpu_linear_exec(e, 1, CSM_AVOCAB, CSM_B_DIM, 0, e->cb0_head, lh, lg, NULL);
    }
    return 0;
}

static int cpu_decoder_step(CsmEngine *e, int n_tok, int pos_offset, int head_idx) {
    const uint8_t *fbase = (const uint8_t *)pm_contents(e->w_f32);
    const float *din = (const float *)pm_contents(e->d_in_2048);
    float *dx = (float *)pm_contents(e->d_x);
    float *dn = (float *)pm_contents(e->d_norm_out);
    float *dq = (float *)pm_contents(e->d_q);
    float *dk = (float *)pm_contents(e->d_k);
    float *dv = (float *)pm_contents(e->d_v);
    float *da = (float *)pm_contents(e->d_attn);
    float *dg = (float *)pm_contents(e->d_gate);
    float *du = (float *)pm_contents(e->d_up);
    const float *rcos = (const float *)(fbase + e->d_rope_cos.off);
    const float *rsin = (const float *)(fbase + e->d_rope_sin.off);

    cpu_linear_exec(e, n_tok, CSM_D_DIM, CSM_B_DIM, 0, e->proj, din, dx, NULL);
    for (int l = 0; l < e->num_d_layers; l++) {
        const CsmLayerW *lw = &e->d_layers[l];
        cpu_rmsnorm_f32(dx, (const float *)(fbase + lw->ln1.off), dn, n_tok, CSM_D_DIM, 1e-5f);
        cpu_linear_exec(e, n_tok, CSM_D_DIM, CSM_D_DIM, 0, lw->q, dn, dq, &e->d_lora[l][0]);
        cpu_linear_exec(e, n_tok, CSM_D_KVDIM, CSM_D_DIM, 0, lw->k, dn, dk, &e->d_lora[l][1]);
        cpu_linear_exec(e, n_tok, CSM_D_KVDIM, CSM_D_DIM, 0, lw->v, dn, dv, &e->d_lora[l][2]);
        cpu_rope_interleaved(dq, n_tok, CSM_D_HEADS, CSM_D_HD, pos_offset, rcos, rsin);
        cpu_rope_interleaved(dk, n_tok, CSM_D_KVH, CSM_D_HD, pos_offset, rcos, rsin);

        float *kcf = (float *)pm_contents(e->d_kc[l]);
        float *vcf = (float *)pm_contents(e->d_vc[l]);
        memcpy(kcf + (size_t)pos_offset * CSM_D_KVDIM, dk, (size_t)n_tok * CSM_D_KVDIM * sizeof(float));
        memcpy(vcf + (size_t)pos_offset * CSM_D_KVDIM, dv, (size_t)n_tok * CSM_D_KVDIM * sizeof(float));

        float sc = 1.0f / sqrtf((float)CSM_D_HD);
        for (int t = 0; t < n_tok; t++) {
            int max_p = pos_offset + t;
            for (int h = 0; h < CSM_D_HEADS; h++) {
                int kh = (h * CSM_D_KVH) / CSM_D_HEADS;
                const float *qv = dq + (size_t)(t * CSM_D_DIM + h * CSM_D_HD);
                float best = -1e30f, denom = 0.0f, acc[128] = {0};
                for (int p = 0; p <= max_p; p++) {
                    const float *kv = kcf + (size_t)p * CSM_D_KVDIM + (size_t)kh * CSM_D_HD;
                    float dot = 0.0f;
                    for (int d = 0; d < CSM_D_HD; d++) dot += qv[d] * kv[d];
                    dot *= sc;
                    float mn = dot > best ? dot : best;
                    float fac = expf(best - mn), w = expf(dot - mn);
                    denom = denom * fac + w; best = mn;
                    const float *vv = vcf + (size_t)p * CSM_D_KVDIM + (size_t)kh * CSM_D_HD;
                    for (int d = 0; d < CSM_D_HD; d++) acc[d] = acc[d] * fac + w * vv[d];
                }
                float inv = 1.0f / denom;
                float *ov = da + (size_t)(t * CSM_D_DIM + h * CSM_D_HD);
                for (int d = 0; d < CSM_D_HD; d++) ov[d] = acc[d] * inv;
            }
        }
        cpu_linear_exec(e, n_tok, CSM_D_DIM, CSM_D_DIM, 1, lw->o, da, dx, &e->d_lora[l][3]);
        cpu_rmsnorm_f32(dx, (const float *)(fbase + lw->ln2.off), dn, n_tok, CSM_D_DIM, 1e-5f);
        cpu_linear_exec(e, n_tok, CSM_D_INTER, CSM_D_DIM, 0, lw->gate, dn, dg, NULL);
        cpu_linear_exec(e, n_tok, CSM_D_INTER, CSM_D_DIM, 0, lw->up, dn, du, NULL);
        for (int i = 0; i < n_tok * CSM_D_INTER; i++) {
            float v = dg[i];
            dg[i] = (v / (1.0f + expf(-v))) * du[i];
        }
        cpu_linear_exec(e, n_tok, CSM_D_DIM, CSM_D_INTER, 1, lw->down, dg, dx, NULL);
    }
    cpu_rmsnorm_f32(dx + (size_t)(n_tok - 1) * CSM_D_DIM, (const float *)(fbase + e->d_norm.off), dn, 1, CSM_D_DIM, 1e-5f);
    cpu_linear_exec(e, 1, CSM_AVOCAB, CSM_D_DIM, 0, e->audio_heads[head_idx], dn, (float *)pm_contents(e->d_logits), NULL);
    return 0;
}

/* ---- Run Backbone Forward on `n_tok` embeddings already in `e->b_x` at `pos_offset` ---- */
/* If `compute_cb0 != 0`, copies final hidden state of last token into `e->b_last_h` and computes `e->b_cb0_logits`. */
static int run_backbone_chunk_ex(
    CsmEngine *e,
    int n_tok,
    int pos_offset,
    int compute_cb0,
    const CsmSpeakOptions *abort_opts,
    uint64_t start_epoch,
    int *out_barge_in,
    float (*capture_sum_h)[CSM_B_DIM],
    char *err,
    size_t errcap
) {
    if (e->cpu_exec) {
        return cpu_backbone_chunk(e, n_tok, pos_offset, compute_cb0, abort_opts, start_epoch, out_barge_in, capture_sum_h);
    }
    PmBatch batch = NULL;
    if (pm_begin_concurrent(&batch) != PM_OK) { csm_set_err(err, errcap, "backbone pm_begin failed"); return -1; }
    int64_t kv_cap = (e->kv_mode == CSM_KV_FP8) ? (int64_t)CSM_FP8_KV_LAYER_BYTES : ((int64_t)CSM_B_MAXSEQ * CSM_B_KVDIM);

    for (int l = 0; l < e->num_b_layers; l++) {
        const CsmLayerW *lw = &e->b_layers[l];
        /* Input RMSNorm */
        {
            PmArg a[] = {
                csm_arg_int(n_tok), csm_arg_int(CSM_B_DIM), csm_arg_f32(1e-5f),
                csm_arg_view(e->b_x, 0, (int64_t)n_tok * CSM_B_DIM),
                csm_arg_view(e->w_f32, (int64_t)lw->ln1.off, lw->ln1.elems),
                csm_arg_view(e->b_norm_out, 0, (int64_t)n_tok * CSM_B_DIM)
            };
            pm_launch(batch, e->k.k_rmsnorm, n_tok, 128, 128, a, 6);
        }
        pm_barrier(batch);
        /* Q, K, V in parallel */
        dispatch_linear_bf16(batch, e, n_tok, CSM_B_DIM, CSM_B_DIM, 0, lw->q, e->b_norm_out, 0, e->b_q, 0, &e->b_lora[l][0]);
        dispatch_linear_bf16(batch, e, n_tok, CSM_B_KVDIM, CSM_B_DIM, 0, lw->k, e->b_norm_out, 0, e->b_k, 0, &e->b_lora[l][1]);
        dispatch_linear_bf16(batch, e, n_tok, CSM_B_KVDIM, CSM_B_DIM, 0, lw->v, e->b_norm_out, 0, e->b_v, 0, &e->b_lora[l][2]);
        pm_barrier(batch);

        /* Interleaved Llama-3.2 Scaled RoPE on Q & K in parallel */
        {
            PmArg rq[] = {
                csm_arg_int(CSM_B_HEADS), csm_arg_int(CSM_B_HD), csm_arg_int(pos_offset),
                csm_arg_view(e->w_f32, (int64_t)e->b_rope_cos.off, e->b_rope_cos.elems),
                csm_arg_view(e->w_f32, (int64_t)e->b_rope_sin.off, e->b_rope_sin.elems),
                csm_arg_view(e->b_q, 0, (int64_t)n_tok * CSM_B_DIM)
            };
            pm_launch(batch, e->k.k_rope_interleaved, (int64_t)n_tok * CSM_B_HEADS, 1, 128, rq, 6);
            PmArg rk[] = {
                csm_arg_int(CSM_B_KVH), csm_arg_int(CSM_B_HD), csm_arg_int(pos_offset),
                csm_arg_view(e->w_f32, (int64_t)e->b_rope_cos.off, e->b_rope_cos.elems),
                csm_arg_view(e->w_f32, (int64_t)e->b_rope_sin.off, e->b_rope_sin.elems),
                csm_arg_view(e->b_k, 0, (int64_t)n_tok * CSM_B_KVDIM)
            };
            pm_launch(batch, e->k.k_rope_interleaved, (int64_t)n_tok * CSM_B_KVH, 1, 128, rk, 6);
        }
        pm_barrier(batch);
        /* Store K, V & Causal GQA (Native FP8 E4M3 / BF16 / F32 KV cache) */
        if (e->kv_mode == CSM_KV_FP8) {
            PmArg sk[] = {
                csm_arg_int(pos_offset), csm_arg_int(CSM_B_KVH), csm_arg_int(CSM_B_HD),
                csm_arg_view(e->b_k, 0, (int64_t)n_tok * CSM_B_KVDIM),
                csm_arg_view(e->b_v, 0, (int64_t)n_tok * CSM_B_KVDIM),
                csm_arg_view(e->b_kc[l], 0, kv_cap),
                csm_arg_view(e->b_vc[l], 0, kv_cap)
            };
            pm_launch(batch, e->k.k_kv_store_fp8, (int64_t)n_tok * CSM_B_KVH, 32, 128, sk, 7);
            pm_barrier(batch);
            if (n_tok == 1) {
                PmArg aa[] = {
                    csm_arg_int(pos_offset), csm_arg_int(CSM_B_HEADS), csm_arg_int(CSM_B_KVH), csm_arg_int(CSM_B_HD),
                    csm_arg_view(e->b_q, 0, CSM_B_DIM),
                    csm_arg_view(e->b_kc[l], 0, kv_cap),
                    csm_arg_view(e->b_vc[l], 0, kv_cap),
                    csm_arg_view(e->b_attn, 0, CSM_B_DIM)
                };
                pm_launch(batch, e->k.k_gqa_decode_fp8, CSM_B_HEADS, 32, 32, aa, 8);
            } else {
                PmArg aa[] = {
                    csm_arg_int(n_tok), csm_arg_int(pos_offset), csm_arg_int(CSM_B_HEADS), csm_arg_int(CSM_B_KVH), csm_arg_int(CSM_B_HD),
                    csm_arg_view(e->b_q, 0, (int64_t)n_tok * CSM_B_DIM),
                    csm_arg_view(e->b_kc[l], 0, kv_cap),
                    csm_arg_view(e->b_vc[l], 0, kv_cap),
                    csm_arg_view(e->b_attn, 0, (int64_t)n_tok * CSM_B_DIM)
                };
                pm_launch(batch, e->k.k_gqa_prefill_fp8, (int64_t)CSM_B_HEADS * n_tok, 1, 128, aa, 9);
            }
        } else if (e->kv_mode == CSM_KV_BF16) {
            PmArg sk[] = {
                csm_arg_int(pos_offset), csm_arg_int(CSM_B_KVDIM),
                csm_arg_view(e->b_k, 0, (int64_t)n_tok * CSM_B_KVDIM),
                csm_arg_view(e->b_v, 0, (int64_t)n_tok * CSM_B_KVDIM),
                csm_arg_view(e->b_kc[l], 0, kv_cap),
                csm_arg_view(e->b_vc[l], 0, kv_cap)
            };
            pm_launch(batch, e->k.k_kv_store_bf16, (int64_t)n_tok * CSM_B_KVDIM, 1, 128, sk, 6);
            pm_barrier(batch);
            if (n_tok == 1) {
                PmArg aa[] = {
                    csm_arg_int(pos_offset), csm_arg_int(CSM_B_HEADS), csm_arg_int(CSM_B_KVH), csm_arg_int(CSM_B_HD),
                    csm_arg_view(e->b_q, 0, CSM_B_DIM),
                    csm_arg_view(e->b_kc[l], 0, kv_cap),
                    csm_arg_view(e->b_vc[l], 0, kv_cap),
                    csm_arg_view(e->b_attn, 0, CSM_B_DIM)
                };
                pm_launch(batch, e->k.k_gqa_decode_bf16, CSM_B_HEADS, 32, 32, aa, 8);
            } else {
                PmArg aa[] = {
                    csm_arg_int(n_tok), csm_arg_int(pos_offset), csm_arg_int(CSM_B_HEADS), csm_arg_int(CSM_B_KVH), csm_arg_int(CSM_B_HD),
                    csm_arg_view(e->b_q, 0, (int64_t)n_tok * CSM_B_DIM),
                    csm_arg_view(e->b_kc[l], 0, kv_cap),
                    csm_arg_view(e->b_vc[l], 0, kv_cap),
                    csm_arg_view(e->b_attn, 0, (int64_t)n_tok * CSM_B_DIM)
                };
                pm_launch(batch, e->k.k_gqa_prefill_bf16, (int64_t)CSM_B_HEADS * n_tok, 1, 128, aa, 9);
            }
        } else {
            PmArg sk[] = {
                csm_arg_int(pos_offset), csm_arg_int(CSM_B_KVDIM),
                csm_arg_view(e->b_k, 0, (int64_t)n_tok * CSM_B_KVDIM),
                csm_arg_view(e->b_v, 0, (int64_t)n_tok * CSM_B_KVDIM),
                csm_arg_view(e->b_kc[l], 0, kv_cap),
                csm_arg_view(e->b_vc[l], 0, kv_cap)
            };
            pm_launch(batch, e->k.k_kv_store, (int64_t)n_tok * CSM_B_KVDIM, 1, 128, sk, 6);
            pm_barrier(batch);
            if (n_tok == 1) {
                PmArg aa[] = {
                    csm_arg_int(pos_offset), csm_arg_int(CSM_B_HEADS), csm_arg_int(CSM_B_KVH), csm_arg_int(CSM_B_HD),
                    csm_arg_view(e->b_q, 0, CSM_B_DIM),
                    csm_arg_view(e->b_kc[l], 0, kv_cap),
                    csm_arg_view(e->b_vc[l], 0, kv_cap),
                    csm_arg_view(e->b_attn, 0, CSM_B_DIM)
                };
                pm_launch(batch, e->k.k_gqa_decode, CSM_B_HEADS, 32, 32, aa, 8);
            } else {
                PmArg aa[] = {
                    csm_arg_int(n_tok), csm_arg_int(pos_offset), csm_arg_int(CSM_B_HEADS), csm_arg_int(CSM_B_KVH), csm_arg_int(CSM_B_HD),
                    csm_arg_view(e->b_q, 0, (int64_t)n_tok * CSM_B_DIM),
                    csm_arg_view(e->b_kc[l], 0, kv_cap),
                    csm_arg_view(e->b_vc[l], 0, kv_cap),
                    csm_arg_view(e->b_attn, 0, (int64_t)n_tok * CSM_B_DIM)
                };
                pm_launch(batch, e->k.k_gqa_prefill, (int64_t)CSM_B_HEADS * n_tok, 1, 128, aa, 9);
            }
        }
        pm_barrier(batch);
        /* O proj + residual add */
        dispatch_linear_bf16(batch, e, n_tok, CSM_B_DIM, CSM_B_DIM, 1, lw->o, e->b_attn, 0, e->b_x, 0, &e->b_lora[l][3]);
        pm_barrier(batch);

        /* Post-attention RMSNorm */
        {
            PmArg a[] = {
                csm_arg_int(n_tok), csm_arg_int(CSM_B_DIM), csm_arg_f32(1e-5f),
                csm_arg_view(e->b_x, 0, (int64_t)n_tok * CSM_B_DIM),
                csm_arg_view(e->w_f32, (int64_t)lw->ln2.off, lw->ln2.elems),
                csm_arg_view(e->b_norm_out, 0, (int64_t)n_tok * CSM_B_DIM)
            };
            pm_launch(batch, e->k.k_rmsnorm, n_tok, 128, 128, a, 6);
        }
        pm_barrier(batch);
        /* SwiGLU FFN: gate & up in parallel -> silu(gate)*up -> down + residual add */
        dispatch_linear_bf16(batch, e, n_tok, CSM_B_INTER, CSM_B_DIM, 0, lw->gate, e->b_norm_out, 0, e->b_gate, 0, NULL);
        dispatch_linear_bf16(batch, e, n_tok, CSM_B_INTER, CSM_B_DIM, 0, lw->up, e->b_norm_out, 0, e->b_up, 0, NULL);
        pm_barrier(batch);
        {
            PmArg as[] = {
                csm_arg_view(e->b_gate, 0, (int64_t)n_tok * CSM_B_INTER),
                csm_arg_view(e->b_up, 0, (int64_t)n_tok * CSM_B_INTER),
                csm_arg_view(e->b_gate, 0, (int64_t)n_tok * CSM_B_INTER)
            };
            pm_launch(batch, e->k.k_swiglu_mul, (int64_t)n_tok * CSM_B_INTER, 1, 128, as, 3);
        }
        pm_barrier(batch);
        dispatch_linear_bf16(batch, e, n_tok, CSM_B_DIM, CSM_B_INTER, 1, lw->down, e->b_gate, 0, e->b_x, 0, NULL);
        pm_barrier(batch);

        /* Optional zero-reload residual-stream steering vector */
        if (e->steer_scale[l] != 0.0f && e->steer_buf) {
            PmArg ast[] = {
                csm_arg_int(CSM_B_DIM), csm_arg_f32(e->steer_scale[l]),
                csm_arg_view(e->steer_buf, (int64_t)l * CSM_B_DIM * (int64_t)sizeof(float), CSM_B_DIM),
                csm_arg_view(e->b_x, 0, (int64_t)n_tok * CSM_B_DIM)
            };
            pm_launch(batch, e->k.k_vec_add_scale, (int64_t)n_tok * CSM_B_DIM, 1, 128, ast, 4);
            pm_barrier(batch);
        }

        /* Optional per-layer hidden-state capture (used only by /v1/hidden extraction) */
        if (capture_sum_h) {
            if (pm_wait(batch, NULL) != PM_OK) {
                csm_set_err(err, errcap, "backbone capture wait failed: %s", pm_log());
                return -1;
            }
            float *hx_tmp = (float *)malloc((size_t)n_tok * CSM_B_DIM * sizeof(float));
            csm_buf_read(e->b_x, 0, hx_tmp, (size_t)n_tok * CSM_B_DIM * sizeof(float));
            float *dst = capture_sum_h[l];
            for (int t = 0; t < n_tok; t++) {
                const float *row = hx_tmp + (size_t)t * CSM_B_DIM;
                for (int d = 0; d < CSM_B_DIM; d++) dst[d] += row[d];
            }
            free(hx_tmp);
            batch = NULL;
            if (pm_begin_concurrent(&batch) != PM_OK) {
                csm_set_err(err, errcap, "backbone capture pm_begin failed");
                return -1;
            }
        }

        /* Preemption check runs between backbone and decoder (< 5 ms granularity on CUDA) */
        if (e->cpu_exec && abort_opts && n_tok == 1 && ((l & 3) == 3) && l + 1 < e->num_b_layers) {
            if (pm_wait(batch, NULL) != PM_OK) {
                csm_set_err(err, errcap, "backbone GPU batch failed: %s", pm_log());
                return -1;
            }
            if (check_barge_in(abort_opts, e, start_epoch)) {
                if (out_barge_in) *out_barge_in = 1;
                return -1;
            }
            batch = NULL;
            if (pm_begin_concurrent(&batch) != PM_OK) {
                csm_set_err(err, errcap, "backbone pm_begin failed");
                return -1;
            }
        }
    }

    if (compute_cb0) {
        int64_t last_off = (int64_t)(n_tok - 1) * CSM_B_DIM * (int64_t)sizeof(float);
        PmArg an[] = {
            csm_arg_int(1), csm_arg_int(CSM_B_DIM), csm_arg_f32(1e-5f),
            csm_arg_view(e->b_x, last_off, CSM_B_DIM),
            csm_arg_view(e->w_f32, (int64_t)e->b_norm.off, e->b_norm.elems),
            csm_arg_view(e->b_last_h, 0, CSM_B_DIM)
        };
        pm_launch(batch, e->k.k_rmsnorm, 1, 128, 128, an, 6);
        pm_barrier(batch);
        dispatch_linear_bf16(batch, e, 1, CSM_AVOCAB, CSM_B_DIM, 0, e->cb0_head, e->b_last_h, 0, e->b_cb0_logits, 0, NULL);
    }

    if (pm_wait(batch, NULL) != PM_OK) {
        csm_set_err(err, errcap, "backbone GPU batch failed: %s", pm_log());
        return -1;
    }
    return 0;
}

static int run_backbone_chunk(CsmEngine *e, int n_tok, int pos_offset, int compute_cb0, char *err, size_t errcap) {
    return run_backbone_chunk_ex(e, n_tok, pos_offset, compute_cb0, NULL, 0, NULL, NULL, err, errcap);
}

/* ---- Encode One Depth Decoder Step onto an Open `PmBatch` (no host sync!) ---- */
static void encode_decoder_step_on_batch(PmBatch batch, CsmEngine *e, int n_tok, int pos_offset, int head_idx) {
    int64_t kv_cap = (int64_t)CSM_D_MAXSEQ * CSM_D_KVDIM;

    /* Project [n_tok, 2048] -> d_x [n_tok, 1024] in ONE batched launch (nb = 1 or 2) */
    dispatch_linear_bf16(batch, e, n_tok, CSM_D_DIM, CSM_B_DIM, 0, e->proj, e->d_in_2048, 0, e->d_x, 0, NULL);
    pm_barrier(batch);

    for (int l = 0; l < e->num_d_layers; l++) {
        const CsmLayerW *lw = &e->d_layers[l];
        PmArg an1[] = {
            csm_arg_int(n_tok), csm_arg_int(CSM_D_DIM), csm_arg_f32(1e-5f),
            csm_arg_view(e->d_x, 0, (int64_t)n_tok * CSM_D_DIM),
            csm_arg_view(e->w_f32, (int64_t)lw->ln1.off, lw->ln1.elems),
            csm_arg_view(e->d_norm_out, 0, (int64_t)n_tok * CSM_D_DIM)
        };
        pm_launch(batch, e->k.k_rmsnorm, n_tok, 128, 128, an1, 6);
        pm_barrier(batch);

        dispatch_linear_bf16(batch, e, n_tok, CSM_D_DIM, CSM_D_DIM, 0, lw->q, e->d_norm_out, 0, e->d_q, 0, &e->d_lora[l][0]);
        dispatch_linear_bf16(batch, e, n_tok, CSM_D_KVDIM, CSM_D_DIM, 0, lw->k, e->d_norm_out, 0, e->d_k, 0, &e->d_lora[l][1]);
        dispatch_linear_bf16(batch, e, n_tok, CSM_D_KVDIM, CSM_D_DIM, 0, lw->v, e->d_norm_out, 0, e->d_v, 0, &e->d_lora[l][2]);
        pm_barrier(batch);

        PmArg rq[] = {
            csm_arg_int(CSM_D_HEADS), csm_arg_int(CSM_D_HD), csm_arg_int(pos_offset),
            csm_arg_view(e->w_f32, (int64_t)e->d_rope_cos.off, e->d_rope_cos.elems),
            csm_arg_view(e->w_f32, (int64_t)e->d_rope_sin.off, e->d_rope_sin.elems),
            csm_arg_view(e->d_q, 0, (int64_t)n_tok * CSM_D_DIM)
        };
        pm_launch(batch, e->k.k_rope_interleaved, (int64_t)n_tok * CSM_D_HEADS, 1, 128, rq, 6);
        PmArg rk[] = {
            csm_arg_int(CSM_D_KVH), csm_arg_int(CSM_D_HD), csm_arg_int(pos_offset),
            csm_arg_view(e->w_f32, (int64_t)e->d_rope_cos.off, e->d_rope_cos.elems),
            csm_arg_view(e->w_f32, (int64_t)e->d_rope_sin.off, e->d_rope_sin.elems),
            csm_arg_view(e->d_k, 0, (int64_t)n_tok * CSM_D_KVDIM)
        };
        pm_launch(batch, e->k.k_rope_interleaved, (int64_t)n_tok * CSM_D_KVH, 1, 128, rk, 6);
        pm_barrier(batch);

        PmArg sk[] = {
            csm_arg_int(pos_offset), csm_arg_int(CSM_D_KVDIM),
            csm_arg_view(e->d_k, 0, (int64_t)n_tok * CSM_D_KVDIM),
            csm_arg_view(e->d_v, 0, (int64_t)n_tok * CSM_D_KVDIM),
            csm_arg_view(e->d_kc[l], 0, kv_cap),
            csm_arg_view(e->d_vc[l], 0, kv_cap)
        };
        pm_launch(batch, e->k.k_kv_store, (int64_t)n_tok * CSM_D_KVDIM, 1, 128, sk, 6);
        pm_barrier(batch);

        if (n_tok == 1) {
            PmArg aa[] = {
                csm_arg_int(pos_offset), csm_arg_int(CSM_D_HEADS), csm_arg_int(CSM_D_KVH), csm_arg_int(CSM_D_HD),
                csm_arg_view(e->d_q, 0, CSM_D_DIM),
                csm_arg_view(e->d_kc[l], 0, kv_cap),
                csm_arg_view(e->d_vc[l], 0, kv_cap),
                csm_arg_view(e->d_attn, 0, CSM_D_DIM)
            };
            pm_launch(batch, e->k.k_gqa_decode, CSM_D_HEADS, 32, 32, aa, 8);
        } else {
            PmArg aa[] = {
                csm_arg_int(n_tok), csm_arg_int(pos_offset), csm_arg_int(CSM_D_HEADS), csm_arg_int(CSM_D_KVH), csm_arg_int(CSM_D_HD),
                csm_arg_view(e->d_q, 0, (int64_t)n_tok * CSM_D_DIM),
                csm_arg_view(e->d_kc[l], 0, kv_cap),
                csm_arg_view(e->d_vc[l], 0, kv_cap),
                csm_arg_view(e->d_attn, 0, (int64_t)n_tok * CSM_D_DIM)
            };
            pm_launch(batch, e->k.k_gqa_prefill, (int64_t)CSM_D_HEADS * n_tok, 1, 128, aa, 9);
        }
        pm_barrier(batch);

        dispatch_linear_bf16(batch, e, n_tok, CSM_D_DIM, CSM_D_DIM, 1, lw->o, e->d_attn, 0, e->d_x, 0, &e->d_lora[l][3]);
        pm_barrier(batch);

        PmArg an2[] = {
            csm_arg_int(n_tok), csm_arg_int(CSM_D_DIM), csm_arg_f32(1e-5f),
            csm_arg_view(e->d_x, 0, (int64_t)n_tok * CSM_D_DIM),
            csm_arg_view(e->w_f32, (int64_t)lw->ln2.off, lw->ln2.elems),
            csm_arg_view(e->d_norm_out, 0, (int64_t)n_tok * CSM_D_DIM)
        };
        pm_launch(batch, e->k.k_rmsnorm, n_tok, 128, 128, an2, 6);
        pm_barrier(batch);

        dispatch_linear_bf16(batch, e, n_tok, CSM_D_INTER, CSM_D_DIM, 0, lw->gate, e->d_norm_out, 0, e->d_gate, 0, NULL);
        dispatch_linear_bf16(batch, e, n_tok, CSM_D_INTER, CSM_D_DIM, 0, lw->up, e->d_norm_out, 0, e->d_up, 0, NULL);
        pm_barrier(batch);
        PmArg as[] = {
            csm_arg_view(e->d_gate, 0, (int64_t)n_tok * CSM_D_INTER),
            csm_arg_view(e->d_up, 0, (int64_t)n_tok * CSM_D_INTER),
            csm_arg_view(e->d_gate, 0, (int64_t)n_tok * CSM_D_INTER)
        };
        pm_launch(batch, e->k.k_swiglu_mul, (int64_t)n_tok * CSM_D_INTER, 1, 128, as, 3);
        pm_barrier(batch);

        dispatch_linear_bf16(batch, e, n_tok, CSM_D_DIM, CSM_D_INTER, 1, lw->down, e->d_gate, 0, e->d_x, 0, NULL);
        pm_barrier(batch);
    }

    int64_t last_off = (int64_t)(n_tok - 1) * CSM_D_DIM * (int64_t)sizeof(float);
    PmArg anf[] = {
        csm_arg_int(1), csm_arg_int(CSM_D_DIM), csm_arg_f32(1e-5f),
        csm_arg_view(e->d_x, last_off, CSM_D_DIM),
        csm_arg_view(e->w_f32, (int64_t)e->d_norm.off, e->d_norm.elems),
        csm_arg_view(e->d_norm_out, 0, CSM_D_DIM)
    };
    pm_launch(batch, e->k.k_rmsnorm, 1, 128, 128, anf, 6);
    pm_barrier(batch);
    dispatch_linear_bf16(batch, e, 1, CSM_AVOCAB, CSM_D_DIM, 0, e->audio_heads[head_idx], e->d_norm_out, 0, e->d_logits, 0, NULL);
    pm_barrier(batch);
}

/* ---- Run Depth Decoder for `n_tok` (2 at step 0, 1 at steps 1..30) -> logits for `head_idx` ---- */
static int run_decoder_step(CsmEngine *e, int n_tok, int pos_offset, int head_idx, char *err, size_t errcap) {
    if (e->cpu_exec) {
        return cpu_decoder_step(e, n_tok, pos_offset, head_idx);
    }
    PmBatch batch = NULL;
    if (pm_begin_concurrent(&batch) != PM_OK) { csm_set_err(err, errcap, "decoder pm_begin failed"); return -1; }
    encode_decoder_step_on_batch(batch, e, n_tok, pos_offset, head_idx);
    if (pm_wait(batch, NULL) != PM_OK) {
        csm_set_err(err, errcap, "decoder GPU batch failed: %s", pm_log());
        return -1;
    }
    return 0;
}

/* ---- Embedding & KV Snapshot Helpers ---- */
static void fill_text_embed(const CsmEngine *e, int32_t token_id, float *dst) {
    if (token_id < 0 || token_id >= e->tvocab_loaded) token_id = 0;
    const uint16_t *row = e->text_emb_bf16 + (size_t)token_id * CSM_B_DIM;
    for (int i = 0; i < CSM_B_DIM; i++) dst[i] = csm_bf16_to_f32(row[i]);
}

static void fill_audio_frame_embed(const CsmEngine *e, const int32_t codes[32], float *dst) {
    memset(dst, 0, CSM_B_DIM * sizeof(float));
    for (int cb = 0; cb < 32; cb++) {
        int64_t idx = csm_audio_embed_index(cb, codes[cb]);
        if (idx < 0) continue;
        const float *row = e->audio_emb_f32 + (size_t)idx * CSM_B_DIM;
        for (int i = 0; i < CSM_B_DIM; i++) dst[i] += row[i];
    }
}

static void synth_mimi_decode_codes(const int32_t *codes, int cnt, int start_frame, float *out_pcm) {
    const float sr = 24000.0f;
    const float two_pi = 6.283185307179586f;
    for (int f = 0; f < cnt; f++) {
        int c0 = codes[f * 32 + 0] & 2047;
        int c1 = codes[f * 32 + 1] & 2047;
        float f0 = 130.0f + (float)(c0 % 180);
        float f1 = 320.0f + (float)(c1 % 260);
        int base_s = (start_frame + f) * 1920;
        for (int s = 0; s < 1920; s++) {
            float t = (float)(base_s + s) / sr;
            out_pcm[f * 1920 + s] = 0.22f * sinf(two_pi * f0 * t) + 0.09f * sinf(two_pi * f1 * t);
        }
    }
}

static int prefill_embeddings(CsmEngine *e, const float *embs, int n_tok, int *cur_pos, int compute_last_cb0, char *err, size_t errcap) {
    int max_chunk = (n_tok <= 32) ? 8 : CSM_MAX_PREFILL_CHUNK;
    int off = 0;
    while (off < n_tok) {
        int chunk = n_tok - off;
        if (chunk > max_chunk) chunk = max_chunk;
        int is_last = (off + chunk == n_tok);
        csm_buf_write(e->b_x, 0, embs + (size_t)off * CSM_B_DIM, (size_t)chunk * CSM_B_DIM * sizeof(float));
        if (run_backbone_chunk(e, chunk, *cur_pos, is_last && compute_last_cb0, err, errcap) != 0) return -1;
        *cur_pos += chunk;
        off += chunk;
    }
    return 0;
}

static void save_prompt_kv_snap(CsmEngine *e, CsmPromptCache *pc, int pos) {
    size_t elem_sz = (e->kv_mode == CSM_KV_FP8) ? 1u : (e->kv_mode == CSM_KV_BF16 ? 2u : 4u);
    size_t kv_bytes = (size_t)pos * CSM_B_KVDIM * elem_sz;
    size_t sc_bytes = (size_t)pos * CSM_B_KVH * sizeof(uint16_t);
    for (int l = 0; l < e->num_b_layers; l++) {
        pc->k_snap[l] = (uint8_t *)malloc(kv_bytes);
        pc->v_snap[l] = (uint8_t *)malloc(kv_bytes);
        csm_buf_read(e->b_kc[l], 0, pc->k_snap[l], kv_bytes);
        csm_buf_read(e->b_vc[l], 0, pc->v_snap[l], kv_bytes);
        if (e->kv_mode == CSM_KV_FP8) {
            pc->k_sc_snap[l] = (uint16_t *)malloc(sc_bytes);
            pc->v_sc_snap[l] = (uint16_t *)malloc(sc_bytes);
            csm_buf_read(e->b_kc[l], CSM_FP8_KV_SCALE_OFF, pc->k_sc_snap[l], sc_bytes);
            csm_buf_read(e->b_vc[l], CSM_FP8_KV_SCALE_OFF, pc->v_sc_snap[l], sc_bytes);
        }
    }
    pc->kv_len = pos;
    pc->kv_ready = 1;
}

static void restore_prompt_kv_snap(CsmEngine *e, const CsmPromptCache *pc) {
    size_t elem_sz = (e->kv_mode == CSM_KV_FP8) ? 1u : (e->kv_mode == CSM_KV_BF16 ? 2u : 4u);
    size_t kv_bytes = (size_t)pc->kv_len * CSM_B_KVDIM * elem_sz;
    size_t sc_bytes = (size_t)pc->kv_len * CSM_B_KVH * sizeof(uint16_t);
    for (int l = 0; l < e->num_b_layers; l++) {
        csm_buf_write(e->b_kc[l], 0, pc->k_snap[l], kv_bytes);
        csm_buf_write(e->b_vc[l], 0, pc->v_snap[l], kv_bytes);
        if (e->kv_mode == CSM_KV_FP8 && pc->k_sc_snap[l] && pc->v_sc_snap[l]) {
            csm_buf_write(e->b_kc[l], CSM_FP8_KV_SCALE_OFF, pc->k_sc_snap[l], sc_bytes);
            csm_buf_write(e->b_vc[l], CSM_FP8_KV_SCALE_OFF, pc->v_sc_snap[l], sc_bytes);
        }
    }
}

/* ---- Ensure Built-in Voice Prompt KV Snapshot Is Ready ---- */
static int ensure_prompt_kv(CsmEngine *e, CsmPromptCache *pc, char *err, size_t errcap) {
    if (pc->kv_ready) return 0;
    if (!e->mimi) return -1;
    if (!pc->audio_codes) {
        FILE *fp = fopen(pc->wav_path, "rb");
        if (!fp) { csm_set_err(err, errcap, "open prompt wav %s failed", pc->wav_path); return -1; }
        fseek(fp, 0, SEEK_END);
        long sz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        uint8_t *wbuf = (uint8_t *)malloc((size_t)sz);
        if (!wbuf || fread(wbuf, 1, (size_t)sz, fp) != (size_t)sz) { free(wbuf); fclose(fp); return -1; }
        fclose(fp);
        float *pcm = NULL;
        size_t pcm_len = 0;
        int rc = csm_wav_decode(wbuf, (size_t)sz, 24000, &pcm, &pcm_len, err, errcap);
        free(wbuf);
        if (rc != 0) return -1;
        rc = csm_mimi_encode(e->mimi, pcm, pcm_len, &pc->audio_codes, &pc->n_audio_frames, err, errcap);
        free(pcm);
        if (rc != 0) return -1;
    }

    int32_t *tids = NULL;
    int tlen = 0;
    if (encode_segment_tokens(e, pc->speaker_id, pc->text, &tids, &tlen) != 0) return -1;

    int total = tlen + pc->n_audio_frames + 1; /* text + audio frames + audio EOS frame */
    float *embs = (float *)malloc((size_t)total * CSM_B_DIM * sizeof(float));
    if (!embs) { free(tids); return -1; }
    for (int i = 0; i < tlen; i++) fill_text_embed(e, tids[i], embs + (size_t)i * CSM_B_DIM);
    for (int f = 0; f < pc->n_audio_frames; f++) {
        fill_audio_frame_embed(e, pc->audio_codes + f * 32, embs + (size_t)(tlen + f) * CSM_B_DIM);
    }
    int32_t eos_codes[32] = {0};
    fill_audio_frame_embed(e, eos_codes, embs + (size_t)(tlen + pc->n_audio_frames) * CSM_B_DIM);
    free(tids);

    int pos = 0;
    int rc = prefill_embeddings(e, embs, total, &pos, 0, err, errcap);
    free(embs);
    if (rc != 0) return -1;

    save_prompt_kv_snap(e, pc, pos);
    return 0;
}

/* ---- Top-k Temperature Sampler (xorshift64*) ---- */
static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static int sample_topk_f32(const float *logits, int vocab, int topk, float temp, uint64_t *rng) {
    if (temp <= 1e-4f || topk <= 1) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < vocab; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }
    if (topk > vocab) topk = vocab;
    int idx[256] = {0};
    float val[256] = {0};
    int k = topk < 256 ? topk : 256;
    /* Maintain top-k min-scan */
    for (int i = 0; i < k; i++) { idx[i] = i; val[i] = logits[i]; }
    int min_p = 0;
    for (int i = 1; i < k; i++) if (val[i] < val[min_p]) min_p = i;
    for (int i = k; i < vocab; i++) {
        if (logits[i] > val[min_p]) {
            val[min_p] = logits[i];
            idx[min_p] = i;
            min_p = 0;
            for (int j = 1; j < k; j++) if (val[j] < val[min_p]) min_p = j;
        }
    }
    float mx = val[0];
    for (int i = 1; i < k; i++) if (val[i] > mx) mx = val[i];
    double sum = 0.0;
    double probs[256];
    float inv_t = 1.0f / temp;
    for (int i = 0; i < k; i++) {
        probs[i] = exp((double)((val[i] - mx) * inv_t));
        sum += probs[i];
    }
    double u = ((double)(rng_next(rng) >> 11) / (double)(1ULL << 53)) * sum;
    double cdf = 0.0;
    for (int i = 0; i < k; i++) {
        cdf += probs[i];
        if (u <= cdf) return idx[i];
    }
    return idx[k - 1];
}

/* ---- Deterministic Synthetic Fixture Initializer (for fast offline unit & ASan parity tests) ---- */
static void fill_synth_mat(float *dst, int rows, int cols, uint64_t *seed, float scale) {
    size_t n = (size_t)rows * (size_t)cols;
    for (size_t i = 0; i < n; i++) {
        int32_t r = (int32_t)(rng_next(seed) & 0xffffu) - 32768;
        dst[i] = ((float)r / 32768.0f) * scale;
    }
}

static int init_synthetic_csm_weights(CsmEngine *e, uint8_t *bbase, size_t *bcur, uint8_t *fbase, size_t *fcur) {
    uint64_t seed = 0x517cc1b727220a95ULL;
    e->tvocab_loaded = 512;
    e->text_emb_bf16 = (uint16_t *)malloc((size_t)e->tvocab_loaded * CSM_B_DIM * sizeof(uint16_t));
    e->audio_emb_f32 = (float *)calloc((size_t)CSM_NCB * CSM_AVOCAB * CSM_B_DIM, sizeof(float));
    if (!e->text_emb_bf16 || !e->audio_emb_f32) return -1;

    for (size_t i = 0; i < (size_t)e->tvocab_loaded * CSM_B_DIM; i++) {
        int32_t r = (int32_t)(rng_next(&seed) & 0xffffu) - 32768;
        e->text_emb_bf16[i] = csm_f32_to_bf16(((float)r / 32768.0f) * 0.12f);
    }
    /* Populate first 64 entries per codebook in audio_emb_f32 so init takes < 5 ms */
    for (int cb = 0; cb < CSM_NCB; cb++) {
        for (int tok = 0; tok < 64; tok++) {
            int64_t idx = csm_audio_embed_index(cb, tok);
            if (idx < 0) continue;
            float *row = e->audio_emb_f32 + (size_t)idx * CSM_B_DIM;
            for (int d = 0; d < CSM_B_DIM; d++) {
                int32_t r = (int32_t)(rng_next(&seed) & 0xffffu) - 32768;
                row[d] = ((float)r / 32768.0f) * 0.04f;
            }
        }
    }

    size_t max_elems = (size_t)CSM_B_INTER * CSM_B_DIM;
    float *tmp = (float *)malloc(max_elems * sizeof(float));
    if (!tmp) return -1;

    for (int l = 0; l < e->num_b_layers; l++) {
        CsmLayerW *lw = &e->b_layers[l];
        size_t al = (*fcur + 255u) & ~(size_t)255u;
        float *ln1 = (float *)(fbase + al);
        for (int i = 0; i < CSM_B_DIM; i++) ln1[i] = 1.0f;
        lw->ln1.off = al; lw->ln1.elems = CSM_B_DIM;
        al = (al + CSM_B_DIM * 4u + 255u) & ~(size_t)255u;
        float *ln2 = (float *)(fbase + al);
        for (int i = 0; i < CSM_B_DIM; i++) ln2[i] = 1.0f;
        lw->ln2.off = al; lw->ln2.elems = CSM_B_DIM;
        *fcur = al + CSM_B_DIM * 4u;

        fill_synth_mat(tmp, CSM_B_DIM, CSM_B_DIM, &seed, 0.03f);
        store_weight_matrix(e, tmp, CSM_B_DIM, CSM_B_DIM, bbase, bcur, &lw->q);
        fill_synth_mat(tmp, CSM_B_KVDIM, CSM_B_DIM, &seed, 0.03f);
        store_weight_matrix(e, tmp, CSM_B_KVDIM, CSM_B_DIM, bbase, bcur, &lw->k);
        fill_synth_mat(tmp, CSM_B_KVDIM, CSM_B_DIM, &seed, 0.03f);
        store_weight_matrix(e, tmp, CSM_B_KVDIM, CSM_B_DIM, bbase, bcur, &lw->v);
        fill_synth_mat(tmp, CSM_B_DIM, CSM_B_DIM, &seed, 0.02f);
        store_weight_matrix(e, tmp, CSM_B_DIM, CSM_B_DIM, bbase, bcur, &lw->o);
        fill_synth_mat(tmp, CSM_B_INTER, CSM_B_DIM, &seed, 0.025f);
        store_weight_matrix(e, tmp, CSM_B_INTER, CSM_B_DIM, bbase, bcur, &lw->gate);
        fill_synth_mat(tmp, CSM_B_INTER, CSM_B_DIM, &seed, 0.025f);
        store_weight_matrix(e, tmp, CSM_B_INTER, CSM_B_DIM, bbase, bcur, &lw->up);
        fill_synth_mat(tmp, CSM_B_DIM, CSM_B_INTER, &seed, 0.015f);
        store_weight_matrix(e, tmp, CSM_B_DIM, CSM_B_INTER, bbase, bcur, &lw->down);
    }

    {
        size_t al = (*fcur + 255u) & ~(size_t)255u;
        float *bn = (float *)(fbase + al);
        for (int i = 0; i < CSM_B_DIM; i++) bn[i] = 1.0f;
        e->b_norm.off = al; e->b_norm.elems = CSM_B_DIM;
        *fcur = al + CSM_B_DIM * 4u;
    }
    fill_synth_mat(tmp, CSM_AVOCAB, CSM_B_DIM, &seed, 0.04f);
    /* Attenuate EOS row 0 in synthetic fixture so deterministic utterances generate requested duration */
    memset(tmp, 0, CSM_B_DIM * sizeof(float));
    store_weight_matrix(e, tmp, CSM_AVOCAB, CSM_B_DIM, bbase, bcur, &e->cb0_head);

    fill_synth_mat(tmp, CSM_D_DIM, CSM_B_DIM, &seed, 0.03f);
    store_weight_matrix(e, tmp, CSM_D_DIM, CSM_B_DIM, bbase, bcur, &e->proj);

    for (int l = 0; l < e->num_d_layers; l++) {
        CsmLayerW *lw = &e->d_layers[l];
        size_t al = (*fcur + 255u) & ~(size_t)255u;
        float *ln1 = (float *)(fbase + al);
        for (int i = 0; i < CSM_D_DIM; i++) ln1[i] = 1.0f;
        lw->ln1.off = al; lw->ln1.elems = CSM_D_DIM;
        al = (al + CSM_D_DIM * 4u + 255u) & ~(size_t)255u;
        float *ln2 = (float *)(fbase + al);
        for (int i = 0; i < CSM_D_DIM; i++) ln2[i] = 1.0f;
        lw->ln2.off = al; lw->ln2.elems = CSM_D_DIM;
        *fcur = al + CSM_D_DIM * 4u;

        fill_synth_mat(tmp, CSM_D_DIM, CSM_D_DIM, &seed, 0.03f);
        store_weight_matrix(e, tmp, CSM_D_DIM, CSM_D_DIM, bbase, bcur, &lw->q);
        fill_synth_mat(tmp, CSM_D_KVDIM, CSM_D_DIM, &seed, 0.03f);
        store_weight_matrix(e, tmp, CSM_D_KVDIM, CSM_D_DIM, bbase, bcur, &lw->k);
        fill_synth_mat(tmp, CSM_D_KVDIM, CSM_D_DIM, &seed, 0.03f);
        store_weight_matrix(e, tmp, CSM_D_KVDIM, CSM_D_DIM, bbase, bcur, &lw->v);
        fill_synth_mat(tmp, CSM_D_DIM, CSM_D_DIM, &seed, 0.02f);
        store_weight_matrix(e, tmp, CSM_D_DIM, CSM_D_DIM, bbase, bcur, &lw->o);
        fill_synth_mat(tmp, CSM_D_INTER, CSM_D_DIM, &seed, 0.025f);
        store_weight_matrix(e, tmp, CSM_D_INTER, CSM_D_DIM, bbase, bcur, &lw->gate);
        fill_synth_mat(tmp, CSM_D_INTER, CSM_D_DIM, &seed, 0.025f);
        store_weight_matrix(e, tmp, CSM_D_INTER, CSM_D_DIM, bbase, bcur, &lw->up);
        fill_synth_mat(tmp, CSM_D_DIM, CSM_D_INTER, &seed, 0.015f);
        store_weight_matrix(e, tmp, CSM_D_DIM, CSM_D_INTER, bbase, bcur, &lw->down);
    }
    {
        size_t al = (*fcur + 255u) & ~(size_t)255u;
        float *dn = (float *)(fbase + al);
        for (int i = 0; i < CSM_D_DIM; i++) dn[i] = 1.0f;
        e->d_norm.off = al; e->d_norm.elems = CSM_D_DIM;
        *fcur = al + CSM_D_DIM * 4u;
    }
    for (int i = 0; i < 31; i++) {
        fill_synth_mat(tmp, CSM_AVOCAB, CSM_D_DIM, &seed, 0.03f);
        memset(tmp, 0, CSM_D_DIM * sizeof(float));
        store_weight_matrix(e, tmp, CSM_AVOCAB, CSM_D_DIM, bbase, bcur, &e->audio_heads[i]);
    }
    free(tmp);
    return 0;
}

/* ---- Open / Close Engine ---- */

static void sync_info_locked(CsmEngine *e);

CsmEngine *csm_engine_open_ex(
    const char *csm_dir,
    const char *mimi_dir,
    const char *smart_turn_path,
    const char *tokenizer_path,
    const char *kernel_path,
    const CsmOpenOptions *open_opts,
    char *err,
    size_t errcap
) {
    PmDeviceInfo dev;
    memset(&dev, 0, sizeof(dev));
    if (pm_open(&dev) != PM_OK) {
        csm_set_err(err, errcap, "GPU device open failed: %s", pm_log());
        return NULL;
    }

    CsmEngine *e = (CsmEngine *)calloc(1, sizeof(CsmEngine));
    if (!e) return NULL;
    pthread_mutex_init(&e->mu, NULL);
    pthread_cond_init(&e->gpu_cv, NULL);
    pthread_mutex_init(&e->slot_mu, NULL);
    pthread_cond_init(&e->slot_cv, NULL);
    pthread_mutex_init(&e->info_mu, NULL);
    atomic_init(&e->cancel_epoch, 0);
    atomic_init(&e->active_slots, 0);
    atomic_init(&e->underruns_total, 0);
    e->mimi_owner_slot = -1;
    snprintf(e->device_name, sizeof(e->device_name), "%s", dev.name);
    if (csm_dir) snprintf(e->csm_dir, sizeof(e->csm_dir), "%s", csm_dir);

    /* Default quant & KV modes: FP8 E4M3 weights + FP8 E4M3 KV on Linux CUDA, Split-Q8S + F32 KV on Apple Metal */
#if !defined(__APPLE__)
    e->quant_mode = CSM_QUANT_FP8_E4M3;
    e->kv_mode = CSM_KV_FP8;
    snprintf(e->backend_name, sizeof(e->backend_name), "%s", g_pm_cuda_ready ? "cuda-fp8" : "cpu");
    e->cpu_exec = g_pm_cuda_ready ? 0 : 1;
#else
    e->quant_mode = CSM_QUANT_Q8_0;
    e->kv_mode = CSM_KV_F32;
    snprintf(e->backend_name, sizeof(e->backend_name), "metal");
    e->cpu_exec = 0;
#endif
    const char *env_q = getenv("PSIONIC_CSM_QUANT");
    if (env_q) {
        if (strcasecmp(env_q, "fp8") == 0) { e->quant_mode = CSM_QUANT_FP8_E4M3; e->kv_mode = CSM_KV_FP8; }
        else if (strcasecmp(env_q, "bf16") == 0) { e->quant_mode = CSM_QUANT_BF16; e->kv_mode = CSM_KV_BF16; }
        else if (strcasecmp(env_q, "q8_0") == 0) { e->quant_mode = CSM_QUANT_Q8_0; }
    }
    if (open_opts) {
        e->quant_mode = open_opts->quant_mode;
        if (open_opts->kv_fp8 == 1) e->kv_mode = CSM_KV_FP8;
        else if (open_opts->kv_fp8 == 2) e->kv_mode = CSM_KV_BF16;
        else e->kv_mode = CSM_KV_F32;
        e->synthetic_layers = open_opts->synthetic_layers;
    }
#if defined(__APPLE__)
    /* On Apple Silicon, synthetic unit tests or explicit FP8/BF16 KV run via exact host reference without touching csm-kernels.metal */
    if (e->synthetic_layers > 0 || e->quant_mode == CSM_QUANT_FP8_E4M3 || e->quant_mode == CSM_QUANT_BF16 || e->kv_mode != CSM_KV_F32) {
        e->cpu_exec = 1;
    }
#endif

    e->num_b_layers = (e->synthetic_layers > 0 && e->synthetic_layers < CSM_B_LAYERS) ? e->synthetic_layers : CSM_B_LAYERS;
    e->num_d_layers = (e->synthetic_layers > 0 && e->synthetic_layers < CSM_D_LAYERS) ? e->synthetic_layers : CSM_D_LAYERS;

    int req_slots = open_opts ? open_opts->max_slots : 0;
    if (req_slots <= 0) {
        if (e->synthetic_layers > 0) req_slots = (e->kv_mode == CSM_KV_FP8) ? 8 : 4;
        else req_slots = (e->kv_mode == CSM_KV_FP8) ? 16 : 8;
    }
    if (req_slots > CSM_MAX_SLOTS) req_slots = CSM_MAX_SLOTS;
    e->max_slots = req_slots;

    if (!e->cpu_exec) {
        if (load_csm_kernels(&e->k, kernel_path, err, errcap) != 0) { csm_engine_close(e); return NULL; }
    } else {
        size_t b_elems = (size_t)e->num_b_layers * 66ULL * 1024ULL * 1024ULL;
        size_t d_elems = (size_t)e->num_d_layers * 30ULL * 1024ULL * 1024ULL + 80ULL * 1024ULL * 1024ULL;
        e->cpu_w_cap = b_elems + d_elems;
        e->cpu_w_f32 = (float *)malloc(e->cpu_w_cap * sizeof(float));
        if (!e->cpu_w_f32) { csm_engine_close(e); return NULL; }
    }

    size_t bf16_cap;
    if (e->synthetic_layers > 0) {
        size_t mult = (e->quant_mode == CSM_QUANT_BF16) ? 2u : 1u;
        bf16_cap = (size_t)(160ULL + (size_t)e->num_b_layers * 110ULL) * mult * 1024ULL * 1024ULL;
    } else {
        bf16_cap = (e->quant_mode == CSM_QUANT_BF16) ? (2650ULL * 1024ULL * 1024ULL) : (1400ULL * 1024ULL * 1024ULL);
    }
    size_t f32_cap = 4ULL * 1024ULL * 1024ULL;
    if (pm_alloc(bf16_cap, &e->w_bf16) != PM_OK || pm_alloc(f32_cap, &e->w_f32) != PM_OK) {
        csm_set_err(err, errcap, "GPU alloc failed for CSM-1B weights");
        csm_engine_close(e);
        return NULL;
    }
    uint8_t *bbase = (uint8_t *)pm_contents(e->w_bf16);
    uint8_t *fbase = (uint8_t *)pm_contents(e->w_f32);
    size_t bcur = 0, fcur = 0;

    if (e->synthetic_layers > 0) {
        char tok_path[1024];
        if (resolve_tokenizer_path(csm_dir, tokenizer_path, tok_path, sizeof(tok_path)) == 0) {
            e->tok = csm_tok_load(tok_path, err, errcap);
        }
        if (init_synthetic_csm_weights(e, bbase, &bcur, fbase, &fcur) != 0) goto fail_no_st;
    } else {
        char tok_path[1024];
        if (resolve_tokenizer_path(csm_dir, tokenizer_path, tok_path, sizeof(tok_path)) != 0) {
            csm_set_err(err, errcap, "could not find Llama-3.2 tokenizer.json");
            csm_engine_close(e);
            return NULL;
        }
        e->tok = csm_tok_load(tok_path, err, errcap);
        if (!e->tok) { csm_engine_close(e); return NULL; }

        char st_path[1024];
        snprintf(st_path, sizeof(st_path), "%s/model.safetensors", csm_dir);
        CsmStFile sf;
        if (csm_st_open(&sf, st_path, err, errcap) != 0) { csm_engine_close(e); return NULL; }

        const int hf_csm = (csm_st_find(&sf, "embed_text_tokens.weight") != NULL);
        const CsmStTensor *tte = csm_st_find(&sf, hf_csm ? "embed_text_tokens.weight" : "text_embeddings.weight");
        const CsmStTensor *tae = csm_st_find(&sf, hf_csm ? "depth_decoder.model.embed_tokens.weight" : "audio_embeddings.weight");
        if (!tte || !tae) {
            csm_st_close(&sf); csm_set_err(err, errcap, "csm missing embedding tables"); csm_engine_close(e); return NULL;
        }
        e->tvocab_loaded = CSM_TVOCAB;
        e->text_emb_bf16 = (uint16_t *)malloc((size_t)CSM_TVOCAB * CSM_B_DIM * sizeof(uint16_t));
        e->audio_emb_f32 = (float *)malloc((size_t)CSM_NCB * CSM_AVOCAB * CSM_B_DIM * sizeof(float));
        if (!e->text_emb_bf16 || !e->audio_emb_f32) { csm_st_close(&sf); csm_engine_close(e); return NULL; }
        {
            /* Read text_embeddings regardless of F32/F16/BF16/FP8 SafeTensors dtype */
            if (tte->dtype == CSM_ST_DTYPE_BF16) {
                memcpy(e->text_emb_bf16, sf.mapped + tte->data_offset, (size_t)CSM_TVOCAB * CSM_B_DIM * sizeof(uint16_t));
            } else {
                size_t total_te = (size_t)CSM_TVOCAB * CSM_B_DIM;
                float *te_f32 = (float *)malloc(total_te * sizeof(float));
                if (!te_f32 || csm_st_read_f32(&sf, tte, te_f32, total_te) != 0) {
                    free(te_f32); csm_st_close(&sf); csm_engine_close(e); return NULL;
                }
                for (size_t i = 0; i < total_te; i++) e->text_emb_bf16[i] = csm_f32_to_bf16(te_f32[i]);
                free(te_f32);
            }
            if (csm_st_read_f32(&sf, tae, e->audio_emb_f32, (size_t)CSM_NCB * CSM_AVOCAB * CSM_B_DIM) != 0) {
                csm_st_close(&sf); csm_engine_close(e); return NULL;
            }
        }

        const char *b_pfx = hf_csm ? "backbone_model.layers" : "backbone.layers";
        const char *d_pfx = hf_csm ? "depth_decoder.model.layers" : "decoder.layers";
        char nm[192];
        for (int l = 0; l < CSM_B_LAYERS; l++) {
            CsmLayerW *lw = &e->b_layers[l];
            snprintf(nm, sizeof(nm), "%s.%d.input_layernorm.weight", b_pfx, l);
            if (up_f32(&sf, nm, fbase, &fcur, &lw->ln1, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.post_attention_layernorm.weight", b_pfx, l);
            if (up_f32(&sf, nm, fbase, &fcur, &lw->ln2, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.self_attn.q_proj.weight", b_pfx, l);
            if (up_bf16(e, &sf, nm, bbase, &bcur, 0, &lw->q, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.self_attn.k_proj.weight", b_pfx, l);
            if (up_bf16(e, &sf, nm, bbase, &bcur, 0, &lw->k, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.self_attn.v_proj.weight", b_pfx, l);
            if (up_bf16(e, &sf, nm, bbase, &bcur, 0, &lw->v, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.self_attn.o_proj.weight", b_pfx, l);
            if (up_bf16(e, &sf, nm, bbase, &bcur, 0, &lw->o, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.mlp.gate_proj.weight", b_pfx, l);
            if (up_bf16(e, &sf, nm, bbase, &bcur, 0, &lw->gate, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.mlp.up_proj.weight", b_pfx, l);
            if (up_bf16(e, &sf, nm, bbase, &bcur, 0, &lw->up, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.mlp.down_proj.weight", b_pfx, l);
            if (up_bf16(e, &sf, nm, bbase, &bcur, 0, &lw->down, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
        }
        if (up_f32(&sf, hf_csm ? "backbone_model.norm.weight" : "backbone.norm.weight", fbase, &fcur, &e->b_norm, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
        if (up_bf16(e, &sf, hf_csm ? "lm_head.weight" : "codebook0_head.weight", bbase, &bcur, 0, &e->cb0_head, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
        if (up_bf16(e, &sf, hf_csm ? "depth_decoder.model.inputs_embeds_projector.weight" : "projection.weight", bbase, &bcur, 0, &e->proj, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }

        for (int l = 0; l < CSM_D_LAYERS; l++) {
            CsmLayerW *lw = &e->d_layers[l];
            snprintf(nm, sizeof(nm), "%s.%d.input_layernorm.weight", d_pfx, l);
            if (up_f32(&sf, nm, fbase, &fcur, &lw->ln1, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.post_attention_layernorm.weight", d_pfx, l);
            if (up_f32(&sf, nm, fbase, &fcur, &lw->ln2, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.self_attn.q_proj.weight", d_pfx, l);
            if (up_bf16(e, &sf, nm, bbase, &bcur, 0, &lw->q, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.self_attn.k_proj.weight", d_pfx, l);
            if (up_bf16(e, &sf, nm, bbase, &bcur, 0, &lw->k, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.self_attn.v_proj.weight", d_pfx, l);
            if (up_bf16(e, &sf, nm, bbase, &bcur, 0, &lw->v, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.self_attn.o_proj.weight", d_pfx, l);
            if (up_bf16(e, &sf, nm, bbase, &bcur, 0, &lw->o, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.mlp.gate_proj.weight", d_pfx, l);
            if (up_bf16(e, &sf, nm, bbase, &bcur, 0, &lw->gate, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.mlp.up_proj.weight", d_pfx, l);
            if (up_bf16(e, &sf, nm, bbase, &bcur, 0, &lw->up, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
            snprintf(nm, sizeof(nm), "%s.%d.mlp.down_proj.weight", d_pfx, l);
            if (up_bf16(e, &sf, nm, bbase, &bcur, 0, &lw->down, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }
        }
        if (up_f32(&sf, hf_csm ? "depth_decoder.model.norm.weight" : "decoder.norm.weight", fbase, &fcur, &e->d_norm, err, errcap) != 0) { csm_st_close(&sf); goto fail_no_st; }

        /* audio_head: [31, 1024, 2051] -> transpose each [1024, 2051] slice to [2051, 1024] */
        {
            const CsmStTensor *tah = csm_st_find(&sf, hf_csm ? "depth_decoder.codebooks_head.weight" : "audio_head");
            if (!tah) { csm_st_close(&sf); csm_set_err(err, errcap, "csm missing audio_head"); goto fail_no_st; }
            size_t total_ah = 31u * (size_t)CSM_D_DIM * (size_t)CSM_AVOCAB;
            float *ah_f32 = (float *)malloc(total_ah * sizeof(float));
            float *tr = (float *)malloc((size_t)CSM_AVOCAB * CSM_D_DIM * sizeof(float));
            if (!ah_f32 || !tr || csm_st_read_f32(&sf, tah, ah_f32, total_ah) != 0) {
                free(ah_f32); free(tr); csm_st_close(&sf); goto fail_no_st;
            }
            for (int i = 0; i < 31; i++) {
                const float *sl = ah_f32 + (size_t)i * CSM_D_DIM * CSM_AVOCAB;
                for (int r = 0; r < CSM_D_DIM; r++)
                    for (int c = 0; c < CSM_AVOCAB; c++)
                        tr[c * CSM_D_DIM + r] = sl[r * CSM_AVOCAB + c];
                store_weight_matrix(e, tr, CSM_AVOCAB, CSM_D_DIM, bbase, &bcur, &e->audio_heads[i]);
            }
            free(ah_f32);
            free(tr);
        }
        csm_st_close(&sf);
    }

    /* Precompute Llama-3.2 Scaled RoPE tables into w_f32 */
    {
        size_t al = (fcur + 255u) & ~(size_t)255u;
        float *bc = (float *)(fbase + al);
        e->b_rope_cos.off = al; e->b_rope_cos.elems = CSM_B_MAXSEQ * (CSM_B_HD / 2);
        al = (al + (size_t)e->b_rope_cos.elems * 4u + 255u) & ~(size_t)255u;
        float *bs = (float *)(fbase + al);
        e->b_rope_sin.off = al; e->b_rope_sin.elems = CSM_B_MAXSEQ * (CSM_B_HD / 2);
        build_llama3_rope(bc, bs, CSM_B_MAXSEQ, CSM_B_HD);
        al = (al + (size_t)e->b_rope_sin.elems * 4u + 255u) & ~(size_t)255u;

        float *dc = (float *)(fbase + al);
        e->d_rope_cos.off = al; e->d_rope_cos.elems = CSM_D_MAXSEQ * (CSM_D_HD / 2);
        al = (al + (size_t)e->d_rope_cos.elems * 4u + 255u) & ~(size_t)255u;
        float *ds = (float *)(fbase + al);
        e->d_rope_sin.off = al; e->d_rope_sin.elems = CSM_D_MAXSEQ * (CSM_D_HD / 2);
        build_llama3_rope(dc, ds, CSM_D_MAXSEQ, CSM_D_HD);
        fcur = al + (size_t)e->d_rope_sin.elems * 4u;
    }

    pm_mark_readonly(e->w_bf16);
    pm_mark_readonly(e->w_f32);
    e->weight_bytes = bcur + fcur;

    /* Allocate Multi-Slot Backbone KV caches (FP8 E4M3 = 1.08 MB/buf, BF16 = 2.10 MB/buf, F32 = 4.19 MB/buf) */
    size_t kv_buf_bytes = (e->kv_mode == CSM_KV_FP8) ? (size_t)CSM_FP8_KV_LAYER_BYTES
                        : (e->kv_mode == CSM_KV_BF16 ? ((size_t)CSM_B_MAXSEQ * CSM_B_KVDIM * 2u)
                                                     : ((size_t)CSM_B_MAXSEQ * CSM_B_KVDIM * 4u));
    e->kv_slot_bytes = kv_buf_bytes * (size_t)CSM_B_LAYERS * 2u;
    for (int s = 0; s < e->max_slots; s++) {
        for (int l = 0; l < e->num_b_layers; l++) {
            if (pm_alloc(kv_buf_bytes, &e->slots[s].b_kc[l]) != PM_OK ||
                pm_alloc(kv_buf_bytes, &e->slots[s].b_vc[l]) != PM_OK) goto fail_no_st;
        }
    }
    csm_bind_slot_locked(e, 0);

    for (int l = 0; l < e->num_d_layers; l++) {
        if (pm_alloc((size_t)CSM_D_MAXSEQ * CSM_D_KVDIM * 4u, &e->d_kc[l]) != PM_OK ||
            pm_alloc((size_t)CSM_D_MAXSEQ * CSM_D_KVDIM * 4u, &e->d_vc[l]) != PM_OK) goto fail_no_st;
    }
    if (pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_DIM * 4u, &e->b_x) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_DIM * 4u, &e->b_norm_out) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_DIM * 4u, &e->b_q) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_KVDIM * 4u, &e->b_k) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_KVDIM * 4u, &e->b_v) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_DIM * 4u, &e->b_attn) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_INTER * 4u, &e->b_gate) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * CSM_B_INTER * 4u, &e->b_up) != PM_OK ||
        pm_alloc((size_t)CSM_B_DIM * 4u, &e->b_last_h) != PM_OK ||
        pm_alloc((size_t)CSM_AVOCAB * 4u, &e->b_cb0_logits) != PM_OK ||
        pm_alloc((size_t)2 * CSM_B_DIM * 4u, &e->d_in_2048) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_DIM * 4u, &e->d_x) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_DIM * 4u, &e->d_norm_out) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_DIM * 4u, &e->d_q) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_KVDIM * 4u, &e->d_k) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_KVDIM * 4u, &e->d_v) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_DIM * 4u, &e->d_attn) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_INTER * 4u, &e->d_gate) != PM_OK ||
        pm_alloc((size_t)2 * CSM_D_INTER * 4u, &e->d_up) != PM_OK ||
        pm_alloc((size_t)CSM_AVOCAB * 4u, &e->d_logits) != PM_OK ||
        pm_alloc((size_t)CSM_MAX_PREFILL_CHUNK * 64u * 4u, &e->lora_tmp) != PM_OK ||
        pm_alloc((size_t)CSM_B_LAYERS * CSM_B_DIM * 4u, &e->steer_buf) != PM_OK) {
        csm_set_err(err, errcap, "GPU scratch alloc failed for CSM-1B");
        goto fail_no_st;
    }
#if defined(CSM_LINUX_CUDA)
    if (!e->cpu_exec && e->k.k_sample_cb_embed && e->audio_emb_f32) {
        size_t ae_elems = (size_t)CSM_NCB * CSM_AVOCAB * CSM_B_DIM;
        if (pm_alloc(ae_elems * sizeof(uint16_t), &e->d_audio_emb_bf16) == PM_OK &&
            pm_alloc(32u * sizeof(uint32_t), &e->d_frame_codes) == PM_OK) {
            uint16_t *ae_dst = (uint16_t *)pm_contents(e->d_audio_emb_bf16);
            if (e->synthetic_layers > 0) {
                for (int cb = 0; cb < CSM_NCB; cb++) {
                    for (int tok = 0; tok < 64; tok++) {
                        int64_t idx = csm_audio_embed_index(cb, tok);
                        const float *sr = e->audio_emb_f32 + (size_t)idx * CSM_B_DIM;
                        uint16_t *dr = ae_dst + (size_t)idx * CSM_B_DIM;
                        for (int d = 0; d < CSM_B_DIM; d++) dr[d] = csm_f32_to_bf16(sr[d]);
                    }
                }
            } else {
                for (size_t i = 0; i < ae_elems; i++) ae_dst[i] = csm_f32_to_bf16(e->audio_emb_f32[i]);
            }
            pm_mark_readonly(e->d_audio_emb_bf16);
        }
    }
#endif

    /* Load Mimi 24 kHz 32-RVQ codec (optional in synthetic unit-test mode) */
    if (e->synthetic_layers == 0 || (mimi_dir && mimi_dir[0] && !e->cpu_exec)) {
        size_t mimi_wb = 0;
        e->mimi = csm_mimi_load(mimi_dir, &e->k, &mimi_wb, err, errcap);
        if (!e->mimi && e->synthetic_layers == 0) goto fail_no_st;
        if (e->mimi) e->weight_bytes += mimi_wb;
    }

    /* Optional Smart Turn v3.2 EOU */
    if (!e->cpu_exec && smart_turn_path && smart_turn_path[0]) {
        char st_file[1024];
        struct stat sb;
        if (stat(smart_turn_path, &sb) == 0 && S_ISDIR(sb.st_mode)) {
            snprintf(st_file, sizeof(st_file), "%s/smart-turn-v3.2-gpu.onnx", smart_turn_path);
        } else {
            snprintf(st_file, sizeof(st_file), "%s", smart_turn_path);
        }
        if (stat(st_file, &sb) == 0) {
            size_t st_wb = 0;
            e->st = csm_smart_turn_load(st_file, &e->k, &st_wb, err, errcap);
            if (e->st) e->weight_bytes += st_wb;
        }
    }

    if (e->mimi) register_builtin_prompts(e);
    sync_info_locked(e);
    return e;

fail_no_st:
    csm_engine_close(e);
    return NULL;
}

CsmEngine *csm_engine_open(
    const char *csm_dir,
    const char *mimi_dir,
    const char *smart_turn_path,
    const char *tokenizer_path,
    const char *kernel_path,
    char *err,
    size_t errcap
) {
    return csm_engine_open_ex(csm_dir, mimi_dir, smart_turn_path, tokenizer_path, kernel_path, NULL, err, errcap);
}

void csm_engine_close(CsmEngine *e) {
    if (!e) return;
    invalidate_prompt_kv_caches(e);
    for (int i = 0; i < e->num_prompts; i++) free(e->prompts[i].audio_codes);
    if (e->st) csm_smart_turn_free(e->st);
    if (e->mimi) csm_mimi_free(e->mimi);
    if (e->tok) csm_tok_free(e->tok);
    free(e->text_emb_bf16);
    free(e->audio_emb_f32);
    free(e->cpu_w_f32);
    if (e->w_bf16) pm_free(e->w_bf16);
    if (e->w_f32) pm_free(e->w_f32);
    for (int s = 0; s < CSM_MAX_SLOTS; s++) {
        for (int l = 0; l < CSM_B_LAYERS; l++) {
            if (e->slots[s].b_kc[l]) pm_free(e->slots[s].b_kc[l]);
            if (e->slots[s].b_vc[l]) pm_free(e->slots[s].b_vc[l]);
        }
    }
    for (int l = 0; l < CSM_D_LAYERS; l++) {
        if (e->d_kc[l]) pm_free(e->d_kc[l]);
        if (e->d_vc[l]) pm_free(e->d_vc[l]);
    }
    if (e->b_x) pm_free(e->b_x); if (e->b_norm_out) pm_free(e->b_norm_out);
    if (e->b_q) pm_free(e->b_q); if (e->b_k) pm_free(e->b_k); if (e->b_v) pm_free(e->b_v);
    if (e->b_attn) pm_free(e->b_attn); if (e->b_gate) pm_free(e->b_gate); if (e->b_up) pm_free(e->b_up);
    if (e->b_last_h) pm_free(e->b_last_h); if (e->b_cb0_logits) pm_free(e->b_cb0_logits);
    if (e->d_in_2048) pm_free(e->d_in_2048); if (e->d_x) pm_free(e->d_x); if (e->d_norm_out) pm_free(e->d_norm_out);
    if (e->d_q) pm_free(e->d_q); if (e->d_k) pm_free(e->d_k); if (e->d_v) pm_free(e->d_v);
    if (e->d_attn) pm_free(e->d_attn); if (e->d_gate) pm_free(e->d_gate); if (e->d_up) pm_free(e->d_up);
    if (e->d_logits) pm_free(e->d_logits);
    if (e->d_audio_emb_bf16) pm_free(e->d_audio_emb_bf16);
    if (e->d_frame_codes) pm_free(e->d_frame_codes);
    if (e->lora_w_buf) pm_free(e->lora_w_buf);
    if (e->lora_tmp) pm_free(e->lora_tmp);
    if (e->steer_buf) pm_free(e->steer_buf);
    free(e->persona_vecs);
    free(e->abliterate_vecs);
#if !defined(__APPLE__)
    pm_kernel_free(e->k.k_rmsnorm); pm_kernel_free(e->k.k_gemm_bf16); pm_kernel_free(e->k.k_matvec_bf16);
    pm_kernel_free(e->k.k_gemm_q8_0); pm_kernel_free(e->k.k_matvec_q8_0); pm_kernel_free(e->k.k_proj2_q8s);
    pm_kernel_free(e->k.k_gemm_q8s); pm_kernel_free(e->k.k_rope_interleaved); pm_kernel_free(e->k.k_kv_store);
    pm_kernel_free(e->k.k_gqa_prefill); pm_kernel_free(e->k.k_gqa_decode); pm_kernel_free(e->k.k_swiglu_mul);
    pm_kernel_free(e->k.k_vec_add_scale); pm_kernel_free(e->k.k_lora_a); pm_kernel_free(e->k.k_lora_b_add);
    pm_kernel_free(e->k.k_mimi_ln); pm_kernel_free(e->k.k_mimi_gemm_f32); pm_kernel_free(e->k.k_mimi_rope_half);
    pm_kernel_free(e->k.k_mimi_attn_window); pm_kernel_free(e->k.k_mimi_gelu); pm_kernel_free(e->k.k_mimi_elu);
    pm_kernel_free(e->k.k_mimi_layerscale_add); pm_kernel_free(e->k.k_mimi_transpose_2d);
    pm_kernel_free(e->k.k_mimi_conv1d_causal); pm_kernel_free(e->k.k_mimi_conv_transpose1d_causal);
    pm_kernel_free(e->k.k_st_conv1d_k3_gelu); pm_kernel_free(e->k.k_st_bidir_attn);
    pm_kernel_free(e->k.k_matvec_fp8); pm_kernel_free(e->k.k_gemm_fp8); pm_kernel_free(e->k.k_kv_store_fp8);
    pm_kernel_free(e->k.k_gqa_prefill_fp8); pm_kernel_free(e->k.k_gqa_decode_fp8);
    pm_kernel_free(e->k.k_kv_store_bf16); pm_kernel_free(e->k.k_gqa_prefill_bf16); pm_kernel_free(e->k.k_gqa_decode_bf16);
    pm_kernel_free(e->k.k_sample_cb_embed);
#endif
    if (e->k.mod) pm_unload(e->k.mod);
    pthread_mutex_destroy(&e->info_mu);
    pthread_cond_destroy(&e->slot_cv);
    pthread_mutex_destroy(&e->slot_mu);
    pthread_cond_destroy(&e->gpu_cv);
    pthread_mutex_destroy(&e->mu);
    free(e);
}

static void sync_info_locked(CsmEngine *e) {
    PmDeviceInfo dev = {0};
    if (pm_memory(&dev) == PM_OK) e->resident_bytes = dev.allocated_bytes;
    CsmEngineInfo snap;
    memset(&snap, 0, sizeof(snap));
    snprintf(snap.model, sizeof(snap.model), "csm-1b");
    snprintf(snap.backend, sizeof(snap.backend), "%s", e->backend_name[0] ? e->backend_name : "metal");
    snprintf(snap.device_name, sizeof(snap.device_name), "%s", e->device_name);
    snap.loaded = 1;
    snap.mimi_loaded = e->mimi ? 1 : 0;
    snap.smart_turn_loaded = e->st ? 1 : 0;
    snap.weight_bytes = e->weight_bytes;
    snap.resident_bytes = e->resident_bytes;
    snap.mem_mb = (double)e->resident_bytes / (1024.0 * 1024.0);
    snap.ttfa_ms = e->last_ttfa_ms;
    snap.rtf = e->last_rtf;
    snap.completed_speaks = e->completed_speaks;
    snap.aborted_speaks = e->aborted_speaks;
    snprintf(snap.active_lora_id, sizeof(snap.active_lora_id), "%s", e->active_lora_id);
    snprintf(snap.active_lora_path, sizeof(snap.active_lora_path), "%s", e->active_lora_path);
    snap.active_lora_scale = e->lora_scale;
    snap.lora_pairs = e->lora_pairs;
    int cached = 0;
    for (int i = 0; i < e->num_prompts; i++) if (e->prompts[i].kv_ready) cached++;
    snap.cached_prompts = cached;
    int pmask = 0;
    for (int p = 0; p < CSM_PERSONA_COUNT; p++) {
        snap.persona_scales[p] = e->persona_scales[p];
        if (e->persona_layer_mask[p] != 0) pmask |= (1 << p);
    }
    snap.persona_loaded_mask = pmask;
    snap.abliterate_scale = e->abliterate_scale;
    snap.abliterate_loaded = e->abliterate_layer_mask != 0 ? 1 : 0;
    snprintf(snap.steering_bundle_id, sizeof(snap.steering_bundle_id), "%s", e->steering_bundle_id);
    snprintf(snap.weight_dtype, sizeof(snap.weight_dtype), "%s",
             e->quant_mode == CSM_QUANT_FP8_E4M3 ? "fp8_e4m3" : (e->quant_mode == CSM_QUANT_BF16 ? "bf16" : "q8_0"));
    snprintf(snap.kv_dtype, sizeof(snap.kv_dtype), "%s",
             e->kv_mode == CSM_KV_FP8 ? "fp8_e4m3" : (e->kv_mode == CSM_KV_BF16 ? "bf16" : "f32"));
    snap.max_slots = e->max_slots;
    snap.active_slots = atomic_load_explicit(&e->active_slots, memory_order_relaxed);
    snap.kv_slot_bytes = e->kv_slot_bytes;
    snap.underruns_total = atomic_load_explicit(&e->underruns_total, memory_order_relaxed);
    pthread_mutex_lock(&e->info_mu);
    e->info_snap = snap;
    pthread_mutex_unlock(&e->info_mu);
}

/* Non-blocking telemetry read: never waits on GPU generation mutex `e->mu`. */
void csm_engine_get_info(CsmEngine *e, CsmEngineInfo *out) {
    if (!e || !out) return;
    pthread_mutex_lock(&e->info_mu);
    *out = e->info_snap;
    pthread_mutex_unlock(&e->info_mu);
    out->active_slots = atomic_load_explicit(&e->active_slots, memory_order_relaxed);
    out->underruns_total = atomic_load_explicit(&e->underruns_total, memory_order_relaxed);
    PmDeviceInfo dev = {0};
    if (pm_memory(&dev) == PM_OK) {
        out->resident_bytes = dev.allocated_bytes;
        out->mem_mb = (double)dev.allocated_bytes / (1024.0 * 1024.0);
    }
}

void csm_engine_request_cancel(CsmEngine *e) {
    if (!e) return;
    atomic_fetch_add_explicit(&e->cancel_epoch, 1u, memory_order_relaxed);
}

/* ---- Select Built-in Voice Prompt ---- */
static CsmPromptCache *select_builtin_prompt(CsmEngine *e, const char *voice, int *speaker_id) {
    if (voice && (strcasecmp(voice, "none") == 0 || strcasecmp(voice, "raw") == 0)) return NULL;
    const char *want = NULL;
    if (voice && voice[0]) {
        for (int i = 0; i < e->num_prompts; i++) {
            if (strcasecmp(e->prompts[i].name, voice) == 0) {
                *speaker_id = e->prompts[i].speaker_id;
                return &e->prompts[i];
            }
        }
        if (strcasecmp(voice, "sarah") == 0 || strcasecmp(voice, "sulafat") == 0 || strcasecmp(voice, "tara") == 0) {
            want = "read_speech_d";
        } else if (strcasecmp(voice, "conversational_b") == 0 || strcasecmp(voice, "leo") == 0 ||
                   strcasecmp(voice, "dan") == 0 || strcasecmp(voice, "zac") == 0 ||
                   strcasecmp(voice, "male") == 0 || strcmp(voice, "1") == 0) {
            want = "conversational_b";
        }
    } else if (*speaker_id == 1) {
        want = "conversational_b";
    }
    if (!want) want = "read_speech_d";
    for (int i = 0; i < e->num_prompts; i++) {
        if (strcmp(e->prompts[i].name, want) == 0) {
            *speaker_id = e->prompts[i].speaker_id;
            return &e->prompts[i];
        }
    }
    if (e->num_prompts > 0) {
        *speaker_id = e->prompts[0].speaker_id;
        return &e->prompts[0];
    }
    return NULL;
}

int csm_engine_warmup_prompt(CsmEngine *e, const char *voice, char *err, size_t errcap) {
    if (!e) return -1;
    csm_gpu_lock(e);
    csm_bind_slot_locked(e, 0);
    int spk = 0;
    CsmPromptCache *pc = select_builtin_prompt(e, voice ? voice : "conversational_a", &spk);
    int rc = 0;
    if (pc) rc = ensure_prompt_kv(e, pc, err, errcap);
    sync_info_locked(e);
    csm_gpu_unlock(e);
    if (rc == 0) {
        CsmSpeakOptions wo = {0};
        wo.voice = voice ? voice : "conversational_a";
        wo.use_default_prompt = 1;
        wo.max_audio_length_ms = 160;
        wo.seed = 1;
        CsmSpeakResult wr = {0};
        if (csm_engine_speak(e, "Hi.", &wo, NULL, NULL, 0, &wr, err, errcap) == 0) {
            csm_speak_result_free(&wr);
        }
        csm_gpu_lock(e);
        e->completed_speaks = 0;
        e->aborted_speaks = 0;
        atomic_store_explicit(&e->underruns_total, 0u, memory_order_relaxed);
        e->last_ttfa_ms = 0.0;
        e->last_rtf = 0.0;
        sync_info_locked(e);
        csm_gpu_unlock(e);
    }
    return rc;
}

static inline int check_barge_in(const CsmSpeakOptions *o, const CsmEngine *e, uint64_t start_epoch) {
    if (o->abort_flag && *o->abort_flag != 0) return 1;
    if (atomic_load_explicit(&e->cancel_epoch, memory_order_relaxed) != start_epoch) return 1;
    if (o->should_abort_fn && o->should_abort_fn(o->abort_ctx) != 0) return 1;
    return 0;
}

/* ---- Speak (Full CSM-1B + Streaming Mimi 24 kHz) ---- */

static int admit_persona_scale_f32(float raw, float *out_clamped) {
    int non_fin = (isnan(raw) || isinf(raw)) ? 1 : 0;
    int64_t raw_milli = 0;
    if (!non_fin) {
        double scaled = (double)raw * 1000.0;
        if (scaled > 1e6) scaled = 1e6;
        if (scaled < -1e6) scaled = -1e6;
        raw_milli = (int64_t)llround(scaled);
    }
    int64_t adm = csm_admit_persona_scale_milli(non_fin, raw_milli);
    if (adm <= -100000) return -1;
    *out_clamped = (float)((double)adm / 1000.0);
    return 0;
}

static int admit_abliterate_scale_f32(float raw, float *out_clamped) {
    int non_fin = (isnan(raw) || isinf(raw)) ? 1 : 0;
    int64_t raw_milli = 0;
    if (!non_fin) {
        double scaled = (double)raw * 1000.0;
        if (scaled > 1e6) scaled = 1e6;
        if (scaled < -1e6) scaled = -1e6;
        raw_milli = (int64_t)llround(scaled);
    }
    int64_t adm = csm_admit_abliterate_scale_milli(non_fin, raw_milli);
    if (adm <= -100000) return -1;
    *out_clamped = (float)((double)adm / 1000.0);
    return 0;
}

static void recompose_persona_steering_locked(CsmEngine *e, const float scales[CSM_PERSONA_COUNT], float ab_scale) {
    if (!e || !e->steer_buf) return;
    if (e->legacy_steer_active) return;
    float *base = (float *)pm_contents(e->steer_buf);
    for (int l = 0; l < CSM_B_LAYERS; l++) {
        float *dst = base + (size_t)l * CSM_B_DIM;
        int any = 0;
        if (csm_is_middle_layer(l, CSM_B_LAYERS) == 1) {
            for (int p = 0; p < CSM_PERSONA_COUNT; p++) {
                if (scales[p] != 0.0f && e->persona_vecs && ((e->persona_layer_mask[p] >> l) & 1u)) {
                    const float *src = e->persona_vecs + ((size_t)p * CSM_B_LAYERS + (size_t)l) * CSM_B_DIM;
                    float c = scales[p];
                    if (!any) {
                        for (int d = 0; d < CSM_B_DIM; d++) dst[d] = c * src[d];
                        any = 1;
                    } else {
                        for (int d = 0; d < CSM_B_DIM; d++) dst[d] += c * src[d];
                    }
                }
            }
            if (ab_scale != 0.0f && e->abliterate_vecs && ((e->abliterate_layer_mask >> l) & 1u)) {
                const float *src = e->abliterate_vecs + (size_t)l * CSM_B_DIM;
                float neg = -ab_scale;
                if (!any) {
                    for (int d = 0; d < CSM_B_DIM; d++) dst[d] = neg * src[d];
                    any = 1;
                } else {
                    for (int d = 0; d < CSM_B_DIM; d++) dst[d] += neg * src[d];
                }
            }
        }
        e->steer_scale[l] = any ? 1.0f : 0.0f;
    }
}

int csm_engine_speak(
    CsmEngine *e,
    const char *text,
    const CsmSpeakOptions *opts,
    CsmAudioChunkFn chunk_cb,
    void *chunk_ctx,
    int capture_pcm,
    CsmSpeakResult *out_res,
    char *err,
    size_t errcap
) {
    if (!e || !text || !text[0] || !out_res) { csm_set_err(err, errcap, "missing text or result"); return -1; }
    memset(out_res, 0, sizeof(*out_res));

    CsmSpeakOptions o = {0};
    if (opts) o = *opts;
    else o.use_default_prompt = 1;
    if (o.temperature <= 0.0f) o.temperature = 0.75f;
    if (o.topk <= 0) o.topk = 35;
    if (o.max_audio_length_ms <= 0) o.max_audio_length_ms = 15000;
    int req_chunk_frames = o.stream_chunk_frames;
    int max_chunk_buf = (int)csm_schedule_mimi_chunk(1, req_chunk_frames, 64);
    if (max_chunk_buf < 8) max_chunk_buf = 8;

    float req_persona_scales[CSM_PERSONA_COUNT] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (o.has_persona_scales) {
        for (int p = 0; p < CSM_PERSONA_COUNT; p++) {
            if (admit_persona_scale_f32(o.persona_scales[p], &req_persona_scales[p]) != 0) {
                csm_set_err(err, errcap, "non-finite persona_scales[%d] rejected", p);
                return -1;
            }
        }
    }

    uint64_t rng = o.seed ? o.seed : ((uint64_t)time(NULL) ^ ((uint64_t)(uintptr_t)&o << 13) ^ 0x9e3779b97f4a7c15ULL);
    if (rng == 0) rng = 1;

    int slot_id = csm_acquire_slot(e);
    out_res->slot_id = slot_id;
    CsmStreamSlot *slot_ptr = &e->slots[slot_id];

    csm_gpu_lock(e);
    csm_bind_slot_locked(e, slot_id);
    uint64_t start_epoch = atomic_load_explicit(&e->cancel_epoch, memory_order_relaxed);
    double t0 = csm_now_ms();

    int cur_pos = 0;
    int speaker_id = o.speaker_id;

    /* Tokenize target utterance upfront so #authority Segment[] ring eviction reserves exact room */
    int32_t *gen_ids = NULL;
    int gen_tlen = 0;
    if (o.num_segments <= 0 && o.use_default_prompt) {
        CsmPromptCache *pc_peek = select_builtin_prompt(e, o.voice, &speaker_id);
        (void)pc_peek;
    }
    if (encode_segment_tokens(e, speaker_id, text, &gen_ids, &gen_tlen) != 0 || gen_tlen <= 0) {
        free(gen_ids);
        csm_gpu_unlock(e);
        csm_release_slot(e, slot_id);
        csm_set_err(err, errcap, "failed to tokenize input text");
        return -1;
    }

    /* 1. Prepare prompt context (either explicit multi-turn Segment[] with bounded ring eviction, or cached built-in voice prompt) */
    if (o.num_segments > 0 && o.segments) {
        const CsmSegment *in_segs = o.segments;
        int n_in = o.num_segments;
        int pre_evicted = 0;
        if (n_in > 64) {
            pre_evicted = n_in - 64;
            in_segs += pre_evicted;
            n_in = 64;
        }

        typedef struct {
            int32_t *tids;
            int tlen;
            const int32_t *codes;
            int32_t *owned_codes;
            int n_af;
            int footprint;
        } PrepSeg;

        PrepSeg prep[64];
        memset(prep, 0, sizeof(prep));
        int64_t fps[64];
        int valid_n = 0;

        for (int s = 0; s < n_in; s++) {
            const CsmSegment *seg = &in_segs[s];
            int32_t *tids = NULL;
            int tlen = 0;
            if (seg->text && seg->text[0]) {
                if (encode_segment_tokens(e, seg->speaker_id, seg->text, &tids, &tlen) != 0) {
                    for (int j = 0; j < valid_n; j++) { free(prep[j].tids); free(prep[j].owned_codes); }
                    free(gen_ids);
                    csm_gpu_unlock(e);
                    csm_release_slot(e, slot_id);
                    csm_set_err(err, errcap, "segment %d tokenization failed", s);
                    return -1;
                }
            }
            const int32_t *codes = seg->codes;
            int n_af = seg->n_frames;
            int32_t *owned_codes = NULL;
            if (!codes && seg->audio_24k && seg->audio_len > 0 && e->mimi) {
                if (csm_mimi_encode(e->mimi, seg->audio_24k, seg->audio_len, &owned_codes, &n_af, err, errcap) != 0) {
                    free(tids);
                    for (int j = 0; j < valid_n; j++) { free(prep[j].tids); free(prep[j].owned_codes); }
                    free(gen_ids);
                    csm_gpu_unlock(e);
                    csm_release_slot(e, slot_id);
                    return -1;
                }
                codes = owned_codes;
            }
            int64_t fp = csm_segment_token_footprint(tlen, (codes && n_af > 0) ? n_af : 0);
            if (fp <= 0) {
                free(tids);
                free(owned_codes);
                continue;
            }
            prep[valid_n].tids = tids;
            prep[valid_n].tlen = tlen;
            prep[valid_n].codes = codes;
            prep[valid_n].owned_codes = owned_codes;
            prep[valid_n].n_af = (codes && n_af > 0) ? n_af : 0;
            prep[valid_n].footprint = (int)fp;
            fps[valid_n] = fp;
            valid_n++;
        }

        int64_t reserve = 32;
        if (gen_tlen + reserve > CSM_B_MAXSEQ) reserve = 1;
        coax_v_s64 fp_slice = { fps, (int64_t)valid_n };
        int64_t keep_start = csm_evict_segment_ring(fp_slice, (int64_t)gen_tlen, reserve);
        if (keep_start < 0) {
            for (int j = 0; j < valid_n; j++) { free(prep[j].tids); free(prep[j].owned_codes); }
            free(gen_ids);
            csm_gpu_unlock(e);
            csm_release_slot(e, slot_id);
            csm_set_err(err, errcap, "target prompt exceeds CSM-1B 2048 context");
            return -1;
        }
        out_res->evicted_segments = pre_evicted + (int)keep_start;
        for (int j = 0; j < (int)keep_start; j++) {
            free(prep[j].tids);
            free(prep[j].owned_codes);
        }

        for (int s = (int)keep_start; s < valid_n; s++) {
            if (check_barge_in(&o, e, start_epoch)) {
                for (int j = s; j < valid_n; j++) { free(prep[j].tids); free(prep[j].owned_codes); }
                free(gen_ids);
                e->aborted_speaks++;
                sync_info_locked(e);
                csm_gpu_unlock(e);
                csm_release_slot(e, slot_id);
                out_res->aborted = 1;
                return -1;
            }
            int seg_toks = prep[s].footprint;
            float *embs = (float *)malloc((size_t)seg_toks * CSM_B_DIM * sizeof(float));
            for (int i = 0; i < prep[s].tlen; i++) fill_text_embed(e, prep[s].tids[i], embs + (size_t)i * CSM_B_DIM);
            if (prep[s].codes && prep[s].n_af > 0) {
                for (int f = 0; f < prep[s].n_af; f++) {
                    fill_audio_frame_embed(e, prep[s].codes + f * 32, embs + (size_t)(prep[s].tlen + f) * CSM_B_DIM);
                }
                int32_t eos_c[32] = {0};
                fill_audio_frame_embed(e, eos_c, embs + (size_t)(prep[s].tlen + prep[s].n_af) * CSM_B_DIM);
            }
            int rc = prefill_embeddings(e, embs, seg_toks, &cur_pos, 0, err, errcap);
            free(embs);
            free(prep[s].tids);
            free(prep[s].owned_codes);
            if (rc != 0) {
                for (int j = s + 1; j < valid_n; j++) { free(prep[j].tids); free(prep[j].owned_codes); }
                free(gen_ids);
                csm_gpu_unlock(e);
                csm_release_slot(e, slot_id);
                return -1;
            }
        }
    } else if (o.use_default_prompt) {
        CsmPromptCache *pc = select_builtin_prompt(e, o.voice, &speaker_id);
        if (pc) {
            int was_cold = !pc->kv_ready;
            if (ensure_prompt_kv(e, pc, err, errcap) != 0) {
                free(gen_ids);
                csm_gpu_unlock(e);
                csm_release_slot(e, slot_id);
                return -1;
            }
            if (was_cold) sync_info_locked(e);
            csm_bind_slot_locked(e, slot_id);
            restore_prompt_kv_snap(e, pc);
            cur_pos = pc->kv_len;
        }
    }

    /* 2. Prefill target text into slot's backbone KV cache */
    int max_frames = (int)csm_plan_max_frames(cur_pos + gen_tlen, o.max_audio_length_ms);
    if (max_frames <= 0) {
        free(gen_ids);
        csm_gpu_unlock(e);
        csm_release_slot(e, slot_id);
        csm_set_err(err, errcap, "prompt too long for CSM-1B 2048 context");
        return -1;
    }

    float *gen_embs = (float *)malloc((size_t)gen_tlen * CSM_B_DIM * sizeof(float));
    for (int i = 0; i < gen_tlen; i++) fill_text_embed(e, gen_ids[i], gen_embs + (size_t)i * CSM_B_DIM);
    free(gen_ids);

    if (o.has_persona_scales) {
        recompose_persona_steering_locked(e, req_persona_scales, e->abliterate_scale);
    }

    if (prefill_embeddings(e, gen_embs, gen_tlen, &cur_pos, 1, err, errcap) != 0) {
        if (o.has_persona_scales) recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
        free(gen_embs);
        csm_gpu_unlock(e);
        csm_release_slot(e, slot_id);
        return -1;
    }
    free(gen_embs);
    csm_buf_read(e->b_last_h, 0, slot_ptr->last_h, CSM_B_DIM * sizeof(float));
    csm_buf_read(e->b_cb0_logits, 0, slot_ptr->cb0_logits, CSM_AVOCAB * sizeof(float));
    if (o.has_persona_scales) {
        recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
    }
    double t_prefill = csm_now_ms();
    out_res->prefill_ms = t_prefill - t0;
    if (e->mimi && e->mimi_owner_slot == slot_id) {
        csm_mimi_stream_reset(e->mimi);
        e->mimi_owner_slot = -1;
    }
    /* Release GPU lock immediately after prefill so concurrent /v1/ws/speak streams interleave frame-by-frame! */
    csm_gpu_unlock(e);

    /* 3. Autoregressive frame generation + streaming Mimi 24 kHz decode */
    int32_t *all_codes = (int32_t *)malloc((size_t)max_frames * 32u * sizeof(int32_t));
    float *pcm_cap = capture_pcm ? (float *)malloc((size_t)max_frames * 1920u * sizeof(float)) : NULL;
    float *chunk_pcm = (float *)malloc((size_t)max_chunk_buf * 1920u * sizeof(float));
    float *warm_pcm = (float *)malloc(2u * 1920u * sizeof(float));
    if (!all_codes || (capture_pcm && !pcm_cap) || !chunk_pcm || !warm_pcm) {
        free(all_codes); free(pcm_cap); free(chunk_pcm); free(warm_pcm);
        csm_release_slot(e, slot_id);
        csm_set_err(err, errcap, "OOM allocating generation buffers");
        return -1;
    }

    int n_gen = 0;
    int decoded_frames = 0;
    int first_chunk_emitted = 0;
    int underruns = 0;
    double playout_deadline_ms = 0.0;
    double mimi_ms = 0.0;
    int hit_eos = 0;
    int aborted = 0;
    int barge_in_cancelled = 0;
    float d_in_host[2 * CSM_B_DIM];
    float d_lg_host[CSM_AVOCAB];
    float emb1_host[CSM_B_DIM];

    for (int f = 0; f < max_frames; f++) {
        if (check_barge_in(&o, e, start_epoch)) { aborted = 1; barge_in_cancelled = 1; break; }

        csm_gpu_lock(e);
        csm_bind_slot_locked(e, slot_id);
        if (o.has_persona_scales) {
            recompose_persona_steering_locked(e, req_persona_scales, e->abliterate_scale);
        }

        if (f > 0) {
            fill_audio_frame_embed(e, all_codes + (f - 1) * 32, emb1_host);
            csm_buf_write(e->b_x, 0, emb1_host, CSM_B_DIM * sizeof(float));
            if (run_backbone_chunk_ex(e, 1, cur_pos, 1, &o, start_epoch, &barge_in_cancelled, NULL, err, errcap) != 0) {
                if (o.has_persona_scales) recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
                csm_gpu_unlock(e);
                aborted = 1;
                break;
            }
            cur_pos++;
            csm_buf_read(e->b_last_h, 0, slot_ptr->last_h, CSM_B_DIM * sizeof(float));
            csm_buf_read(e->b_cb0_logits, 0, slot_ptr->cb0_logits, CSM_AVOCAB * sizeof(float));
            if (check_barge_in(&o, e, start_epoch)) {
                if (o.has_persona_scales) recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
                csm_gpu_unlock(e);
                aborted = 1;
                barge_in_cancelled = 1;
                break;
            }
        }

        int32_t frame[32];
        frame[0] = sample_topk_f32(slot_ptr->cb0_logits, CSM_AVOCAB, o.topk, o.temperature, &rng);

        float dec_temp = o.temperature * 0.8f;
        int dec_topk = o.topk < 30 ? o.topk : 30;
        memcpy(d_in_host, slot_ptr->last_h, CSM_B_DIM * sizeof(float));
        int64_t idx0 = csm_audio_embed_index(0, frame[0]);
        memcpy(d_in_host + CSM_B_DIM, e->audio_emb_f32 + (size_t)idx0 * CSM_B_DIM, CSM_B_DIM * sizeof(float));
        csm_buf_write(e->d_in_2048, 0, d_in_host, 2u * CSM_B_DIM * sizeof(float));
        if (!e->cpu_exec && e->k.k_sample_cb_embed && e->d_audio_emb_bf16 && e->d_frame_codes) {
            PmBatch dec_batch = NULL;
            if (pm_begin_concurrent(&dec_batch) != PM_OK) {
                if (o.has_persona_scales) recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
                csm_gpu_unlock(e);
                aborted = 1;
                break;
            }
            encode_decoder_step_on_batch(dec_batch, e, 2, 0, 0);
            for (int cb = 1; cb < 32; cb++) {
                float u01 = (dec_temp <= 1e-4f || dec_topk <= 1)
                          ? 0.0f
                          : (float)((double)(rng_next(&rng) >> 11) / (double)(1ULL << 53));
                PmArg sa[] = {
                    csm_arg_int(cb), csm_arg_int(CSM_AVOCAB), csm_arg_int(dec_topk),
                    csm_arg_f32(dec_temp), csm_arg_f32(u01),
                    csm_arg_view(e->d_logits, 0, CSM_AVOCAB),
                    csm_arg_view(e->d_audio_emb_bf16, 0, (int64_t)CSM_NCB * CSM_AVOCAB * CSM_B_DIM),
                    csm_arg_view(e->d_frame_codes, 0, 32),
                    csm_arg_view(e->d_in_2048, 0, 2 * CSM_B_DIM)
                };
                pm_launch(dec_batch, e->k.k_sample_cb_embed, 1, 128, 128, sa, 9);
                pm_barrier(dec_batch);
                if (cb < 31) {
                    encode_decoder_step_on_batch(dec_batch, e, 1, cb + 1, cb);
                }
            }
            if (pm_wait(dec_batch, NULL) != PM_OK) {
                if (o.has_persona_scales) recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
                csm_gpu_unlock(e);
                aborted = 1;
                break;
            }
            int32_t gpu_codes[32] = {0};
            csm_buf_read(e->d_frame_codes, 0, gpu_codes, 32 * sizeof(int32_t));
            for (int cb = 1; cb < 32; cb++) frame[cb] = gpu_codes[cb];
        } else {
            if (run_decoder_step(e, 2, 0, 0, err, errcap) != 0) {
                if (o.has_persona_scales) recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
                csm_gpu_unlock(e);
                aborted = 1;
                break;
            }
            csm_buf_read(e->d_logits, 0, d_lg_host, CSM_AVOCAB * sizeof(float));
            frame[1] = sample_topk_f32(d_lg_host, CSM_AVOCAB, dec_topk, dec_temp, &rng);

            for (int cb = 2; cb < 32; cb++) {
                if ((cb & 1) == 0 && check_barge_in(&o, e, start_epoch)) { aborted = 1; barge_in_cancelled = 1; break; }
                int64_t idx = csm_audio_embed_index(cb - 1, frame[cb - 1]);
                csm_buf_write(e->d_in_2048, 0, e->audio_emb_f32 + (size_t)idx * CSM_B_DIM, CSM_B_DIM * sizeof(float));
                if (run_decoder_step(e, 1, cb, cb - 1, err, errcap) != 0) { aborted = 1; break; }
                csm_buf_read(e->d_logits, 0, d_lg_host, CSM_AVOCAB * sizeof(float));
                frame[cb] = sample_topk_f32(d_lg_host, CSM_AVOCAB, dec_topk, dec_temp, &rng);
            }
        }
        if (o.has_persona_scales) {
            recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
        }
        if (aborted) {
            csm_gpu_unlock(e);
            break;
        }

        int all_zero = 1;
        for (int cb = 0; cb < 32; cb++) {
            if (frame[cb] != 0) { all_zero = 0; break; }
        }
        if (all_zero) {
            csm_gpu_unlock(e);
            hit_eos = 1;
            break;
        }
        memcpy(all_codes + n_gen * 32, frame, 32 * sizeof(int32_t));
        n_gen++;

        int target_chunk = (int)csm_schedule_mimi_chunk(
            first_chunk_emitted ? 1 : 0,
            req_chunk_frames,
            max_frames - decoded_frames
        );
        /* Emit chunk 0 after 1 frame (80 ms) on GPU for < 120 ms TTFB across single & concurrent streams,
           and never hold a ready frame waiting for a larger batch when playout cushion is tight! */
        int active_cur = atomic_load_explicit(&e->active_slots, memory_order_relaxed);
        if (active_cur < 1) active_cur = 1;
        if (!first_chunk_emitted && !e->cpu_exec && target_chunk > 1) {
            target_chunk = 1;
        } else if (first_chunk_emitted && target_chunk > 1 &&
                   (csm_now_ms() + 30.0 * (double)active_cur * (double)(target_chunk - 1) > playout_deadline_ms)) {
            target_chunk = 1;
        }

        int emit_cnt = 0;
        if (target_chunk > 0 && n_gen - decoded_frames >= target_chunk) {
            emit_cnt = n_gen - decoded_frames;
            double tm0 = csm_now_ms();
            if (e->mimi) {
                if (e->mimi_owner_slot != slot_id) {
                    csm_mimi_stream_reset(e->mimi);
                    int overlap = decoded_frames < 2 ? decoded_frames : 2;
                    if (overlap > 0) {
                        (void)csm_mimi_stream_decode_step(e->mimi, all_codes + (decoded_frames - overlap) * 32, overlap, warm_pcm, err, errcap);
                    }
                    e->mimi_owner_slot = slot_id;
                }
                if (csm_mimi_stream_decode_step(e->mimi, all_codes + decoded_frames * 32, emit_cnt, chunk_pcm, err, errcap) != 0) {
                    csm_gpu_unlock(e);
                    aborted = 1;
                    break;
                }
            } else {
                synth_mimi_decode_codes(all_codes + decoded_frames * 32, emit_cnt, decoded_frames, chunk_pcm);
            }
            mimi_ms += (csm_now_ms() - tm0);
        }
        /* Unlock GPU BEFORE network callback and between frames for deterministic round-robin concurrency! */
        csm_gpu_unlock(e);

        if (emit_cnt > 0) {
            double t_emit = csm_now_ms();
            if (!first_chunk_emitted) {
                out_res->ttfa_ms = t_emit - t0;
                playout_deadline_ms = t_emit + (double)emit_cnt * 80.0;
                first_chunk_emitted = 1;
            } else {
                if (!e->cpu_exec && t_emit > playout_deadline_ms + 8.0) {
                    underruns++;
                    playout_deadline_ms = t_emit + (double)emit_cnt * 80.0;
                } else {
                    playout_deadline_ms += (double)emit_cnt * 80.0;
                }
            }
            if (pcm_cap) {
                memcpy(pcm_cap + (size_t)decoded_frames * 1920u, chunk_pcm, (size_t)emit_cnt * 1920u * sizeof(float));
            }
            if (chunk_cb) {
                if (chunk_cb(chunk_pcm, (size_t)emit_cnt * 1920u, decoded_frames, chunk_ctx) != 0) {
                    aborted = 1;
                    barge_in_cancelled = 1;
                    break;
                }
            }
            decoded_frames += emit_cnt;
        }
    }

    /* Flush remaining decoded frames */
    if (!aborted && n_gen > decoded_frames) {
        int cnt = n_gen - decoded_frames;
        int ok_flush = 1;
        csm_gpu_lock(e);
        double tm0 = csm_now_ms();
        if (e->mimi) {
            if (e->mimi_owner_slot != slot_id) {
                csm_mimi_stream_reset(e->mimi);
                int overlap = decoded_frames < 2 ? decoded_frames : 2;
                if (overlap > 0) {
                    (void)csm_mimi_stream_decode_step(e->mimi, all_codes + (decoded_frames - overlap) * 32, overlap, warm_pcm, err, errcap);
                }
                e->mimi_owner_slot = slot_id;
            }
            if (csm_mimi_stream_decode_step(e->mimi, all_codes + decoded_frames * 32, cnt, chunk_pcm, err, errcap) != 0) ok_flush = 0;
        } else {
            synth_mimi_decode_codes(all_codes + decoded_frames * 32, cnt, decoded_frames, chunk_pcm);
        }
        mimi_ms += (csm_now_ms() - tm0);
        csm_gpu_unlock(e);

        if (ok_flush) {
            double t_emit = csm_now_ms();
            if (!first_chunk_emitted) {
                out_res->ttfa_ms = t_emit - t0;
                first_chunk_emitted = 1;
            } else if (!e->cpu_exec && t_emit > playout_deadline_ms + 8.0) {
                underruns++;
            }
            if (pcm_cap) {
                memcpy(pcm_cap + (size_t)decoded_frames * 1920u, chunk_pcm, (size_t)cnt * 1920u * sizeof(float));
            }
            if (chunk_cb) {
                chunk_cb(chunk_pcm, (size_t)cnt * 1920u, decoded_frames, chunk_ctx);
            }
            decoded_frames += cnt;
        }
    }

    double t_end = csm_now_ms();
    free(all_codes);
    free(chunk_pcm);
    free(warm_pcm);
    csm_release_slot(e, slot_id);

    out_res->aborted = barge_in_cancelled;
    out_res->underruns = underruns;
    if (underruns > 0) {
        atomic_fetch_add_explicit(&e->underruns_total, (uint64_t)underruns, memory_order_relaxed);
    }

    csm_gpu_lock(e);
    if (aborted && decoded_frames == 0) {
        if (barge_in_cancelled) e->aborted_speaks++;
        sync_info_locked(e);
        csm_gpu_unlock(e);
        free(pcm_cap);
        return -1;
    }

    out_res->pcm_24k = pcm_cap;
    out_res->sample_count = (size_t)decoded_frames * 1920u;
    out_res->num_frames = decoded_frames;
    out_res->mimi_ms = mimi_ms;
    out_res->total_ms = t_end - t0;
    out_res->decode_ms = out_res->total_ms - out_res->prefill_ms - mimi_ms;
    if (out_res->decode_ms < 0.0) out_res->decode_ms = 0.0;
    double audio_ms = (double)decoded_frames * 80.0;
    out_res->rtf = (audio_ms > 0.0) ? (out_res->total_ms / audio_ms) : 0.0;
    out_res->hit_eos = hit_eos;

    if (barge_in_cancelled) {
        e->aborted_speaks++;
    } else {
        e->completed_speaks++;
        e->last_ttfa_ms = out_res->ttfa_ms;
        e->last_rtf = out_res->rtf;
    }
    sync_info_locked(e);
    csm_gpu_unlock(e);
    return 0;
}

void csm_speak_result_free(CsmSpeakResult *res) {
    if (!res) return;
    free(res->pcm_24k);
    memset(res, 0, sizeof(*res));
}

int csm_engine_mimi_encode(
    CsmEngine *e,
    const float *pcm_24k,
    size_t sample_count,
    int32_t **out_codes,
    int *out_frames,
    char *err,
    size_t errcap
) {
    if (!e || !e->mimi) { csm_set_err(err, errcap, "Mimi codec not loaded"); return -1; }
    csm_gpu_lock(e);
    int rc = csm_mimi_encode(e->mimi, pcm_24k, sample_count, out_codes, out_frames, err, errcap);
    csm_gpu_unlock(e);
    return rc;
}

int csm_engine_mimi_decode(
    CsmEngine *e,
    const int32_t *codes,
    int n_frames,
    float **out_pcm_24k,
    size_t *out_samples,
    char *err,
    size_t errcap
) {
    if (!e || !codes || n_frames <= 0 || !out_pcm_24k || !out_samples) return -1;
    float *pcm = (float *)malloc((size_t)n_frames * 1920u * sizeof(float));
    if (!pcm) return -1;
    if (!e->mimi) {
        synth_mimi_decode_codes(codes, n_frames, 0, pcm);
        *out_pcm_24k = pcm;
        *out_samples = (size_t)n_frames * 1920u;
        return 0;
    }
    csm_gpu_lock(e);
    csm_mimi_stream_reset(e->mimi);
    e->mimi_owner_slot = -1;
    int rc = csm_mimi_stream_decode_step(e->mimi, codes, n_frames, pcm, err, errcap);
    csm_gpu_unlock(e);
    if (rc != 0) { free(pcm); return -1; }
    *out_pcm_24k = pcm;
    *out_samples = (size_t)n_frames * 1920u;
    return 0;
}

/* ---- Attention-Only (Q/K/V/O) LoRA Hot-Swap (SafeTensors & GGUF v3) ---- */

static float sanitize_lora_scale(float scale) {
    int non_fin = (isnan(scale) || isinf(scale)) ? 1 : 0;
    int64_t raw_milli = non_fin ? 0 : (int64_t)llround((double)scale * 1000.0);
    int64_t clamped = csm_clamp_lora_scale_milli(non_fin, raw_milli);
    if (non_fin || clamped <= 0 || scale <= 0.0f) return 0.0f;
    if (clamped >= 2000 || scale >= 2.0f) return 2.0f;
    return scale;
}

static int parse_lora_name(const char *name, int *is_dec, int *layer, int *kind, int *is_b) {
    *is_dec = 0; *layer = -1; *kind = -1; *is_b = -1;
    if (strstr(name, "lora_A") || strstr(name, "lora_a")) *is_b = 0;
    else if (strstr(name, "lora_B") || strstr(name, "lora_b")) *is_b = 1;
    else return -1;

    const char *p = strstr(name, "decoder.layers.");
    if (p) { *is_dec = 1; p += 15; }
    else if ((p = strstr(name, "backbone.layers.")) != NULL) { *is_dec = 0; p += 16; }
    else if ((p = strstr(name, "blk.")) != NULL) { *is_dec = 0; p += 4; }
    else if ((p = strstr(name, "layers.")) != NULL) { *is_dec = 0; p += 7; }
    else return -1;

    if (!isdigit((unsigned char)*p)) return -1;
    *layer = (int)strtol(p, NULL, 10);

    if (strstr(name, "q_proj") || strstr(name, "attn_q")) *kind = 0;
    else if (strstr(name, "k_proj") || strstr(name, "attn_k")) *kind = 1;
    else if (strstr(name, "v_proj") || strstr(name, "attn_v")) *kind = 2;
    else if (strstr(name, "o_proj") || strstr(name, "attn_output") || strstr(name, "attn_o")) *kind = 3;
    else return -1;

    return 0;
}

static float read_adapter_alpha_from_dir(const char *lora_path) {
    char cfg[1024];
    snprintf(cfg, sizeof(cfg), "%s", lora_path);
    char *sl = strrchr(cfg, '/');
    if (!sl) return -1.0f;
    snprintf(sl + 1, sizeof(cfg) - (size_t)(sl + 1 - cfg), "adapter_config.json");
    FILE *fp = fopen(cfg, "rb");
    if (!fp) return -1.0f;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    const char *p = strstr(buf, "\"lora_alpha\"");
    if (!p) return -1.0f;
    p = strchr(p, ':');
    if (!p) return -1.0f;
    return (float)strtod(p + 1, NULL);
}

/* Minimal GGUF v3 LoRA reader (for attention-only F32/F16/BF16 lora_a/lora_b tensors) */
typedef struct {
    char name[192];
    int64_t dims[2];
    uint32_t ggml_type;
    uint64_t offset;
} GgufLoRaT;

static int load_lora_gguf(CsmEngine *e, const char *path, const char *id, float scale, char *err, size_t errcap) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { csm_set_err(err, errcap, "open gguf lora %s: %s", path, strerror(errno)); return -1; }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 32) { close(fd); return -1; }
    size_t fsz = (size_t)sb.st_size;
    uint8_t *map = (uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); return -1; }
    if (memcmp(map, "GGUF", 4) != 0) { munmap(map, fsz); close(fd); csm_set_err(err, errcap, "not a GGUF file"); return -1; }

    size_t pos = 8; /* skip magic + version */
    uint64_t n_tensors = 0, n_kv = 0;
    memcpy(&n_tensors, map + pos, 8); pos += 8;
    memcpy(&n_kv, map + pos, 8); pos += 8;
    float gguf_alpha = -1.0f;
    uint32_t alignment = 32;

    for (uint64_t i = 0; i < n_kv && pos + 12 <= fsz; i++) {
        uint64_t klen = 0; memcpy(&klen, map + pos, 8); pos += 8;
        if (pos + klen + 4 > fsz) break;
        const char *ks = (const char *)(map + pos); pos += (size_t)klen;
        uint32_t vt = 0; memcpy(&vt, map + pos, 4); pos += 4;
        if (vt == 8) { /* string */
            uint64_t sl = 0; memcpy(&sl, map + pos, 8); pos += 8 + (size_t)sl;
        } else if (vt == 6) { /* f32 */
            float fv = 0.0f; memcpy(&fv, map + pos, 4); pos += 4;
            if (klen == 18 && memcmp(ks, "adapter.lora.alpha", 18) == 0) gguf_alpha = fv;
        } else if (vt == 4 || vt == 5) { /* u32/i32 */
            uint32_t uv = 0; memcpy(&uv, map + pos, 4); pos += 4;
            if (klen == 17 && memcmp(ks, "general.alignment", 17) == 0 && uv > 0) alignment = uv;
        } else if (vt == 0 || vt == 1 || vt == 7) { pos += 1; }
        else if (vt == 2 || vt == 3) { pos += 2; }
        else if (vt == 10 || vt == 11 || vt == 12) { pos += 8; }
        else if (vt == 9) { /* array */
            uint32_t at = 0; uint64_t alen = 0;
            memcpy(&at, map + pos, 4); pos += 4;
            memcpy(&alen, map + pos, 8); pos += 8;
            for (uint64_t j = 0; j < alen && pos < fsz; j++) {
                if (at == 8) { uint64_t sl = 0; memcpy(&sl, map + pos, 8); pos += 8 + (size_t)sl; }
                else if (at == 0 || at == 1 || at == 7) pos += 1;
                else if (at == 2 || at == 3) pos += 2;
                else if (at == 4 || at == 5 || at == 6) pos += 4;
                else pos += 8;
            }
        }
    }

    GgufLoRaT *ts = (GgufLoRaT *)calloc((size_t)n_tensors, sizeof(GgufLoRaT));
    for (uint64_t i = 0; i < n_tensors && pos + 16 <= fsz; i++) {
        uint64_t nl = 0; memcpy(&nl, map + pos, 8); pos += 8;
        size_t cp = nl < sizeof(ts[i].name) - 1 ? (size_t)nl : sizeof(ts[i].name) - 1;
        memcpy(ts[i].name, map + pos, cp); ts[i].name[cp] = '\0'; pos += (size_t)nl;
        uint32_t nd = 0; memcpy(&nd, map + pos, 4); pos += 4;
        ts[i].dims[0] = ts[i].dims[1] = 1;
        for (uint32_t d = 0; d < nd; d++) {
            uint64_t dm = 0; memcpy(&dm, map + pos, 8); pos += 8;
            if (d < 2) ts[i].dims[d] = (int64_t)dm;
        }
        memcpy(&ts[i].ggml_type, map + pos, 4); pos += 4;
        memcpy(&ts[i].offset, map + pos, 8); pos += 8;
    }
    size_t data_base = (pos + alignment - 1) & ~((size_t)alignment - 1);

    /* Pair A and B tensors */
    typedef struct { int has_a, has_b; int ia, ib; } PairIdx;
    PairIdx b_p[CSM_B_LAYERS][4]; memset(b_p, 0, sizeof(b_p));
    PairIdx d_p[CSM_D_LAYERS][4]; memset(d_p, 0, sizeof(d_p));
    for (uint64_t i = 0; i < n_tensors; i++) {
        int is_d = 0, ly = -1, kd = -1, is_b = -1;
        if (parse_lora_name(ts[i].name, &is_d, &ly, &kd, &is_b) != 0) continue;
        PairIdx *slot = (is_d == 0 && ly >= 0 && ly < CSM_B_LAYERS) ? &b_p[ly][kd] :
                        (is_d == 1 && ly >= 0 && ly < CSM_D_LAYERS) ? &d_p[ly][kd] : NULL;
        if (!slot) continue;
        if (is_b == 0) { slot->has_a = 1; slot->ia = (int)i; }
        else { slot->has_b = 1; slot->ib = (int)i; }
    }

    size_t total_bytes = 0;
    int pairs = 0;
    for (int d = 0; d < 2; d++) {
        int nl = d == 0 ? CSM_B_LAYERS : CSM_D_LAYERS;
        for (int l = 0; l < nl; l++) {
            for (int kd = 0; kd < 4; kd++) {
                PairIdx *p = d == 0 ? &b_p[l][kd] : &d_p[l][kd];
                if (!p->has_a || !p->has_b) continue;
                /* GGUF ne[0]=cols, ne[1]=rows: A is [in_dim, rank], B is [rank, out_dim] */
                int in_d = (int)ts[p->ia].dims[0], rk = (int)ts[p->ia].dims[1];
                int out_d = (int)ts[p->ib].dims[1];
                if (csm_admit_lora_target(d, l, kd, rk, in_d, out_d) != COAX_CsmStatus_ok) continue;
                total_bytes += (((size_t)rk * in_d * 4u + 255u) & ~255u) + (((size_t)out_d * rk * 4u + 255u) & ~255u);
                pairs++;
            }
        }
    }
    if (pairs == 0) {
        free(ts); munmap(map, fsz); close(fd);
        csm_set_err(err, errcap, "no compatible CSM-1B Q/K/V/O LoRA pairs found in GGUF");
        return -1;
    }

    PmBuffer wbuf = NULL;
    if (pm_alloc(total_bytes, &wbuf) != PM_OK) { free(ts); munmap(map, fsz); close(fd); return -1; }
    uint8_t *dst_base = (uint8_t *)pm_contents(wbuf);
    size_t cur = 0;

    CsmLoraSlot nb[CSM_B_LAYERS][4]; memset(nb, 0, sizeof(nb));
    CsmLoraSlot nd[CSM_D_LAYERS][4]; memset(nd, 0, sizeof(nd));
    for (int d = 0; d < 2; d++) {
        int nl = d == 0 ? CSM_B_LAYERS : CSM_D_LAYERS;
        for (int l = 0; l < nl; l++) {
            for (int kd = 0; kd < 4; kd++) {
                PairIdx *p = d == 0 ? &b_p[l][kd] : &d_p[l][kd];
                if (!p->has_a || !p->has_b) continue;
                int in_d = (int)ts[p->ia].dims[0], rk = (int)ts[p->ia].dims[1];
                int out_d = (int)ts[p->ib].dims[1];
                if (csm_admit_lora_target(d, l, kd, rk, in_d, out_d) != COAX_CsmStatus_ok) continue;
                CsmLoraSlot *sl = d == 0 ? &nb[l][kd] : &nd[l][kd];
                sl->active = 1; sl->rank = rk; sl->in_dim = in_d; sl->out_dim = out_d;
                sl->alpha_scale = (gguf_alpha > 0.0f) ? (gguf_alpha / (float)rk) : 1.0f;

                /* Upload A [rk, in_d] */
                size_t ae = (size_t)rk * in_d;
                sl->a_off = cur;
                float *da = (float *)(dst_base + cur);
                const uint8_t *sa = map + data_base + ts[p->ia].offset;
                if (ts[p->ia].ggml_type == 0) memcpy(da, sa, ae * 4u);
                else if (ts[p->ia].ggml_type == 1) for (size_t i = 0; i < ae; i++) { uint16_t hv; memcpy(&hv, sa + i * 2u, 2u); da[i] = csm_f16_to_f32(hv); }
                else if (ts[p->ia].ggml_type == 30) for (size_t i = 0; i < ae; i++) { uint16_t hv; memcpy(&hv, sa + i * 2u, 2u); da[i] = csm_bf16_to_f32(hv); }
                cur = (cur + ae * 4u + 255u) & ~255u;

                /* Upload B [out_d, rk] */
                size_t be = (size_t)out_d * rk;
                sl->b_off = cur;
                float *db = (float *)(dst_base + cur);
                const uint8_t *sb_ptr = map + data_base + ts[p->ib].offset;
                if (ts[p->ib].ggml_type == 0) memcpy(db, sb_ptr, be * 4u);
                else if (ts[p->ib].ggml_type == 1) for (size_t i = 0; i < be; i++) { uint16_t hv; memcpy(&hv, sb_ptr + i * 2u, 2u); db[i] = csm_f16_to_f32(hv); }
                else if (ts[p->ib].ggml_type == 30) for (size_t i = 0; i < be; i++) { uint16_t hv; memcpy(&hv, sb_ptr + i * 2u, 2u); db[i] = csm_bf16_to_f32(hv); }
                cur = (cur + be * 4u + 255u) & ~255u;
            }
        }
    }
    free(ts); munmap(map, fsz); close(fd);

    if (e->lora_w_buf) pm_free(e->lora_w_buf);
    e->lora_w_buf = wbuf;
    memcpy(e->b_lora, nb, sizeof(nb));
    memcpy(e->d_lora, nd, sizeof(nd));
    e->lora_pairs = pairs;
    e->lora_scale = sanitize_lora_scale(scale);
    snprintf(e->active_lora_path, sizeof(e->active_lora_path), "%s", path);
    snprintf(e->active_lora_id, sizeof(e->active_lora_id), "%s", (id && id[0]) ? id : path);
    invalidate_prompt_kv_caches(e);
    sync_info_locked(e);
    return 0;
}

int csm_engine_lora_load(
    CsmEngine *e,
    const char *path,
    const char *id,
    float scale,
    char *err,
    size_t errcap
) {
    if (!e || !path || !path[0]) { csm_set_err(err, errcap, "missing LoRA path"); return -1; }
    csm_gpu_lock(e);

    size_t plen = strlen(path);
    if (plen > 5 && strcmp(path + plen - 5, ".gguf") == 0) {
        int rc = load_lora_gguf(e, path, id, scale, err, errcap);
        csm_gpu_unlock(e);
        return rc;
    }

    /* SafeTensors PEFT LoRA loader */
    CsmStFile sf;
    if (csm_st_open(&sf, path, err, errcap) != 0) {
        csm_gpu_unlock(e);
        return -1;
    }
    float alpha = read_adapter_alpha_from_dir(path);

    typedef struct { const CsmStTensor *a, *b; } StPair;
    StPair bp[CSM_B_LAYERS][4]; memset(bp, 0, sizeof(bp));
    StPair dp[CSM_D_LAYERS][4]; memset(dp, 0, sizeof(dp));
    for (int i = 0; i < sf.count; i++) {
        int is_d = 0, ly = -1, kd = -1, is_b = -1;
        if (parse_lora_name(sf.tensors[i].name, &is_d, &ly, &kd, &is_b) != 0) continue;
        StPair *sl = (is_d == 0 && ly >= 0 && ly < CSM_B_LAYERS) ? &bp[ly][kd] :
                     (is_d == 1 && ly >= 0 && ly < CSM_D_LAYERS) ? &dp[ly][kd] : NULL;
        if (!sl) continue;
        if (is_b == 0) sl->a = &sf.tensors[i]; else sl->b = &sf.tensors[i];
    }

    size_t total_bytes = 0;
    int pairs = 0;
    for (int d = 0; d < 2; d++) {
        int nl = d == 0 ? CSM_B_LAYERS : CSM_D_LAYERS;
        for (int l = 0; l < nl; l++) {
            for (int kd = 0; kd < 4; kd++) {
                StPair *p = d == 0 ? &bp[l][kd] : &dp[l][kd];
                if (!p->a || !p->b || p->a->ndim != 2 || p->b->ndim != 2) continue;
                int rk = (int)p->a->shape[0], in_d = (int)p->a->shape[1];
                int out_d = (int)p->b->shape[0];
                if ((int)p->b->shape[1] != rk) continue;
                if (csm_admit_lora_target(d, l, kd, rk, in_d, out_d) != COAX_CsmStatus_ok) continue;
                total_bytes += (((size_t)rk * in_d * 4u + 255u) & ~255u) + (((size_t)out_d * rk * 4u + 255u) & ~255u);
                pairs++;
            }
        }
    }
    if (pairs == 0) {
        csm_st_close(&sf);
        csm_gpu_unlock(e);
        csm_set_err(err, errcap, "no compatible CSM-1B Q/K/V/O LoRA pairs found in safetensors");
        return -1;
    }

    PmBuffer wbuf = NULL;
    if (pm_alloc(total_bytes, &wbuf) != PM_OK) {
        csm_st_close(&sf);
        csm_gpu_unlock(e);
        csm_set_err(err, errcap, "GPU alloc failed for LoRA");
        return -1;
    }
    uint8_t *dst_base = (uint8_t *)pm_contents(wbuf);
    size_t cur = 0;
    CsmLoraSlot nb[CSM_B_LAYERS][4]; memset(nb, 0, sizeof(nb));
    CsmLoraSlot nd[CSM_D_LAYERS][4]; memset(nd, 0, sizeof(nd));

    for (int d = 0; d < 2; d++) {
        int nl = d == 0 ? CSM_B_LAYERS : CSM_D_LAYERS;
        for (int l = 0; l < nl; l++) {
            for (int kd = 0; kd < 4; kd++) {
                StPair *p = d == 0 ? &bp[l][kd] : &dp[l][kd];
                if (!p->a || !p->b || p->a->ndim != 2 || p->b->ndim != 2) continue;
                int rk = (int)p->a->shape[0], in_d = (int)p->a->shape[1], out_d = (int)p->b->shape[0];
                if ((int)p->b->shape[1] != rk) continue;
                if (csm_admit_lora_target(d, l, kd, rk, in_d, out_d) != COAX_CsmStatus_ok) continue;
                CsmLoraSlot *sl = d == 0 ? &nb[l][kd] : &nd[l][kd];
                sl->active = 1; sl->rank = rk; sl->in_dim = in_d; sl->out_dim = out_d;
                sl->alpha_scale = (alpha > 0.0f) ? (alpha / (float)rk) : 1.0f;

                size_t ae = (size_t)rk * in_d;
                sl->a_off = cur;
                csm_st_read_f32(&sf, p->a, (float *)(dst_base + cur), ae);
                cur = (cur + ae * 4u + 255u) & ~255u;

                size_t be = (size_t)out_d * rk;
                sl->b_off = cur;
                csm_st_read_f32(&sf, p->b, (float *)(dst_base + cur), be);
                cur = (cur + be * 4u + 255u) & ~255u;
            }
        }
    }
    csm_st_close(&sf);

    if (e->lora_w_buf) pm_free(e->lora_w_buf);
    e->lora_w_buf = wbuf;
    memcpy(e->b_lora, nb, sizeof(nb));
    memcpy(e->d_lora, nd, sizeof(nd));
    e->lora_pairs = pairs;
    e->lora_scale = sanitize_lora_scale(scale);
    snprintf(e->active_lora_path, sizeof(e->active_lora_path), "%s", path);
    snprintf(e->active_lora_id, sizeof(e->active_lora_id), "%s", (id && id[0]) ? id : path);
    invalidate_prompt_kv_caches(e);
    sync_info_locked(e);
    csm_gpu_unlock(e);
    return 0;
}

int csm_engine_lora_set_scale(CsmEngine *e, float scale, char *err, size_t errcap) {
    if (!e) return -1;
    csm_gpu_lock(e);
    int non_fin = (isnan(scale) || isinf(scale)) ? 1 : 0;
    int64_t raw_milli = non_fin ? 0 : (int64_t)llround((double)scale * 1000.0);
    if (csm_admit_lora_hotswap(e->lora_pairs > 0 ? 1 : 0, 1, 0, raw_milli) < 0) {
        csm_gpu_unlock(e);
        csm_set_err(err, errcap, "no active LoRA adapter loaded");
        return -1;
    }
    e->lora_scale = sanitize_lora_scale(scale);
    invalidate_prompt_kv_caches(e);
    sync_info_locked(e);
    csm_gpu_unlock(e);
    return 0;
}

void csm_engine_lora_unload(CsmEngine *e) {
    if (!e) return;
    csm_gpu_lock(e);
    if (e->lora_w_buf) { pm_free(e->lora_w_buf); e->lora_w_buf = NULL; }
    memset(e->b_lora, 0, sizeof(e->b_lora));
    memset(e->d_lora, 0, sizeof(e->d_lora));
    e->lora_pairs = 0;
    e->lora_scale = 0.0f;
    e->active_lora_id[0] = '\0';
    e->active_lora_path[0] = '\0';
    invalidate_prompt_kv_caches(e);
    sync_info_locked(e);
    csm_gpu_unlock(e);
}

int csm_engine_set_steering(CsmEngine *e, int layer_idx, const float *vec_2048, float scale, char *err, size_t errcap) {
    if (!e || layer_idx < 0 || layer_idx >= CSM_B_LAYERS || !vec_2048) {
        csm_set_err(err, errcap, "invalid steering layer or vector");
        return -1;
    }
    if (isnan(scale) || isinf(scale)) {
        csm_set_err(err, errcap, "non-finite steering scale rejected");
        return -1;
    }
    csm_gpu_lock(e);
    float *dst = (float *)pm_contents(e->steer_buf) + (size_t)layer_idx * CSM_B_DIM;
    memcpy(dst, vec_2048, CSM_B_DIM * sizeof(float));
    e->steer_scale[layer_idx] = scale;
    e->legacy_steer_active = 1;
    invalidate_prompt_kv_caches(e);
    csm_gpu_unlock(e);
    return 0;
}

void csm_engine_clear_steering(CsmEngine *e) {
    if (!e) return;
    csm_gpu_lock(e);
    memset(e->steer_scale, 0, sizeof(e->steer_scale));
    e->legacy_steer_active = 0;
    invalidate_prompt_kv_caches(e);
    csm_gpu_unlock(e);
}

int csm_engine_set_persona_vector(
    CsmEngine *e,
    int persona_idx,
    int layer_idx,
    const float *vec_2048,
    char *err,
    size_t errcap
) {
    if (!e || persona_idx < 0 || persona_idx >= CSM_PERSONA_COUNT || layer_idx < 0 || layer_idx >= CSM_B_LAYERS || !vec_2048) {
        csm_set_err(err, errcap, "invalid persona_idx, layer_idx, or vector");
        return -1;
    }
    for (int d = 0; d < CSM_B_DIM; d++) {
        if (isnan(vec_2048[d]) || isinf(vec_2048[d])) {
            csm_set_err(err, errcap, "non-finite element in persona vector");
            return -1;
        }
    }
    csm_gpu_lock(e);
    if (!e->persona_vecs) {
        e->persona_vecs = (float *)calloc((size_t)CSM_PERSONA_COUNT * CSM_B_LAYERS * CSM_B_DIM, sizeof(float));
        if (!e->persona_vecs) {
            csm_gpu_unlock(e);
            csm_set_err(err, errcap, "OOM allocating persona vector table");
            return -1;
        }
    }
    float *dst = e->persona_vecs + ((size_t)persona_idx * CSM_B_LAYERS + (size_t)layer_idx) * CSM_B_DIM;
    memcpy(dst, vec_2048, CSM_B_DIM * sizeof(float));
    e->persona_layer_mask[persona_idx] |= (1u << layer_idx);
    e->legacy_steer_active = 0;
    recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
    sync_info_locked(e);
    csm_gpu_unlock(e);
    return 0;
}

int csm_engine_set_persona_scales(
    CsmEngine *e,
    const float scales[CSM_PERSONA_COUNT],
    char *err,
    size_t errcap
) {
    if (!e || !scales) {
        csm_set_err(err, errcap, "missing engine or persona scales");
        return -1;
    }
    float clamped[CSM_PERSONA_COUNT];
    for (int p = 0; p < CSM_PERSONA_COUNT; p++) {
        if (admit_persona_scale_f32(scales[p], &clamped[p]) != 0) {
            csm_set_err(err, errcap, "non-finite persona_scales[%d] rejected", p);
            return -1;
        }
    }
    csm_gpu_lock(e);
    for (int p = 0; p < CSM_PERSONA_COUNT; p++) e->persona_scales[p] = clamped[p];
    e->legacy_steer_active = 0;
    recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
    sync_info_locked(e);
    csm_gpu_unlock(e);
    return 0;
}

int csm_engine_set_abliteration(
    CsmEngine *e,
    int layer_idx,
    const float *vec_2048,
    float scale,
    char *err,
    size_t errcap
) {
    if (!e) { csm_set_err(err, errcap, "missing engine"); return -1; }
    float clamped_scale = 0.0f;
    if (admit_abliterate_scale_f32(scale, &clamped_scale) != 0) {
        csm_set_err(err, errcap, "non-finite abliterate scale rejected");
        return -1;
    }
    if (layer_idx >= 0) {
        if (layer_idx >= CSM_B_LAYERS || !vec_2048) {
            csm_set_err(err, errcap, "invalid abliteration layer or vector");
            return -1;
        }
        for (int d = 0; d < CSM_B_DIM; d++) {
            if (isnan(vec_2048[d]) || isinf(vec_2048[d])) {
                csm_set_err(err, errcap, "non-finite element in abliteration vector");
                return -1;
            }
        }
    }
    csm_gpu_lock(e);
    if (layer_idx >= 0) {
        if (!e->abliterate_vecs) {
            e->abliterate_vecs = (float *)calloc((size_t)CSM_B_LAYERS * CSM_B_DIM, sizeof(float));
            if (!e->abliterate_vecs) {
                csm_gpu_unlock(e);
                csm_set_err(err, errcap, "OOM allocating abliteration vector table");
                return -1;
            }
        }
        memcpy(e->abliterate_vecs + (size_t)layer_idx * CSM_B_DIM, vec_2048, CSM_B_DIM * sizeof(float));
        e->abliterate_layer_mask |= (1u << layer_idx);
    }
    e->abliterate_scale = clamped_scale;
    e->legacy_steer_active = 0;
    recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
    sync_info_locked(e);
    csm_gpu_unlock(e);
    return 0;
}

int csm_engine_load_steering_bundle(
    CsmEngine *e,
    const char *path,
    char *err,
    size_t errcap
) {
    if (!e || !path || !path[0]) { csm_set_err(err, errcap, "missing steering bundle path"); return -1; }
    FILE *fp = fopen(path, "rb");
    if (!fp) { csm_set_err(err, errcap, "failed to open steering bundle: %s", path); return -1; }

    uint8_t hdr[96];
    if (fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        fclose(fp);
        csm_set_err(err, errcap, "truncated PSV1 header");
        return -1;
    }
    if (memcmp(hdr, "PSV1", 4) != 0) {
        fclose(fp);
        csm_set_err(err, errcap, "invalid steering bundle magic (expected PSV1)");
        return -1;
    }
    uint32_t n_personas = 0, n_layers = 0, dim = 0;
    uint32_t layer_mask = 0, persona_mask = 0, has_ab = 0;
    float def_ab_scale = 0.0f;
    memcpy(&n_personas, hdr + 4, 4);
    memcpy(&n_layers, hdr + 8, 4);
    memcpy(&dim, hdr + 12, 4);
    char bundle_id[65];
    memcpy(bundle_id, hdr + 16, 64);
    bundle_id[64] = '\0';
    memcpy(&layer_mask, hdr + 80, 4);
    memcpy(&persona_mask, hdr + 84, 4);
    memcpy(&has_ab, hdr + 88, 4);
    memcpy(&def_ab_scale, hdr + 92, 4);

    if (n_personas != CSM_PERSONA_COUNT || n_layers != CSM_B_LAYERS || dim != CSM_B_DIM) {
        fclose(fp);
        csm_set_err(err, errcap, "PSV1 shape mismatch (%u, %u, %u)", n_personas, n_layers, dim);
        return -1;
    }
    float clamped_ab = 0.0f;
    if (admit_abliterate_scale_f32(def_ab_scale, &clamped_ab) != 0) {
        fclose(fp);
        csm_set_err(err, errcap, "PSV1 non-finite default_abliterate_scale");
        return -1;
    }

    float *pvecs = (float *)calloc((size_t)CSM_PERSONA_COUNT * CSM_B_LAYERS * CSM_B_DIM, sizeof(float));
    float *abvecs = has_ab ? (float *)calloc((size_t)CSM_B_LAYERS * CSM_B_DIM, sizeof(float)) : NULL;
    if (!pvecs || (has_ab && !abvecs)) {
        free(pvecs); free(abvecs); fclose(fp);
        csm_set_err(err, errcap, "OOM loading PSV1 steering bundle");
        return -1;
    }

    uint32_t pmasks[CSM_PERSONA_COUNT] = {0, 0, 0, 0};
    uint32_t abmask = 0;
    for (int p = 0; p < CSM_PERSONA_COUNT; p++) {
        if (!((persona_mask >> p) & 1u)) continue;
        for (int l = 0; l < CSM_B_LAYERS; l++) {
            if (!((layer_mask >> l) & 1u)) continue;
            float *dst = pvecs + ((size_t)p * CSM_B_LAYERS + (size_t)l) * CSM_B_DIM;
            if (fread(dst, sizeof(float), CSM_B_DIM, fp) != CSM_B_DIM) {
                free(pvecs); free(abvecs); fclose(fp);
                csm_set_err(err, errcap, "truncated PSV1 persona vector (p=%d, l=%d)", p, l);
                return -1;
            }
            for (int d = 0; d < CSM_B_DIM; d++) {
                if (isnan(dst[d]) || isinf(dst[d])) {
                    free(pvecs); free(abvecs); fclose(fp);
                    csm_set_err(err, errcap, "non-finite element in PSV1 persona vector");
                    return -1;
                }
            }
            pmasks[p] |= (1u << l);
        }
    }
    if (has_ab) {
        for (int l = 0; l < CSM_B_LAYERS; l++) {
            if (!((layer_mask >> l) & 1u)) continue;
            float *dst = abvecs + (size_t)l * CSM_B_DIM;
            if (fread(dst, sizeof(float), CSM_B_DIM, fp) != CSM_B_DIM) {
                free(pvecs); free(abvecs); fclose(fp);
                csm_set_err(err, errcap, "truncated PSV1 abliteration vector (l=%d)", l);
                return -1;
            }
            for (int d = 0; d < CSM_B_DIM; d++) {
                if (isnan(dst[d]) || isinf(dst[d])) {
                    free(pvecs); free(abvecs); fclose(fp);
                    csm_set_err(err, errcap, "non-finite element in PSV1 abliteration vector");
                    return -1;
                }
            }
            abmask |= (1u << l);
        }
    }
    fclose(fp);

    csm_gpu_lock(e);
    free(e->persona_vecs);
    free(e->abliterate_vecs);
    e->persona_vecs = pvecs;
    e->abliterate_vecs = abvecs;
    for (int p = 0; p < CSM_PERSONA_COUNT; p++) e->persona_layer_mask[p] = pmasks[p];
    e->abliterate_layer_mask = abmask;
    e->abliterate_scale = has_ab ? clamped_ab : 0.0f;
    snprintf(e->steering_bundle_id, sizeof(e->steering_bundle_id), "%s", bundle_id[0] ? bundle_id : path);
    e->legacy_steer_active = 0;
    recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
    sync_info_locked(e);
    csm_gpu_unlock(e);
    return 0;
}

void csm_engine_clear_persona_steering(CsmEngine *e, int unload_vectors) {
    if (!e) return;
    csm_gpu_lock(e);
    memset(e->persona_scales, 0, sizeof(e->persona_scales));
    e->abliterate_scale = 0.0f;
    if (unload_vectors) {
        free(e->persona_vecs); e->persona_vecs = NULL;
        free(e->abliterate_vecs); e->abliterate_vecs = NULL;
        memset(e->persona_layer_mask, 0, sizeof(e->persona_layer_mask));
        e->abliterate_layer_mask = 0;
        e->steering_bundle_id[0] = '\0';
    }
    e->legacy_steer_active = 0;
    recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
    sync_info_locked(e);
    csm_gpu_unlock(e);
}

int csm_engine_extract_hidden(
    CsmEngine *e,
    const char *text,
    const CsmSpeakOptions *opts,
    float out_layer_h[CSM_BACKBONE_LAYERS][CSM_BACKBONE_DIM],
    float out_cb0_logits[CSM_AUDIO_VOCAB],
    char *err,
    size_t errcap
) {
    if (!e || !text || !text[0] || !out_layer_h) {
        csm_set_err(err, errcap, "missing engine, text, or out_layer_h");
        return -1;
    }
    CsmSpeakOptions o = {0};
    if (opts) o = *opts;
    else o.use_default_prompt = 1;

    float req_persona_scales[CSM_PERSONA_COUNT] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (o.has_persona_scales) {
        for (int p = 0; p < CSM_PERSONA_COUNT; p++) {
            if (admit_persona_scale_f32(o.persona_scales[p], &req_persona_scales[p]) != 0) {
                csm_set_err(err, errcap, "non-finite persona_scales[%d] rejected", p);
                return -1;
            }
        }
    }

    int slot_id = csm_acquire_slot(e);
    csm_gpu_lock(e);
    csm_bind_slot_locked(e, slot_id);
    int cur_pos = 0;
    int speaker_id = o.speaker_id;

    if (o.use_default_prompt) {
        CsmPromptCache *pc = select_builtin_prompt(e, o.voice, &speaker_id);
        if (pc) {
            if (ensure_prompt_kv(e, pc, err, errcap) != 0) {
                csm_gpu_unlock(e);
                csm_release_slot(e, slot_id);
                return -1;
            }
            csm_bind_slot_locked(e, slot_id);
            restore_prompt_kv_snap(e, pc);
            cur_pos = pc->kv_len;
        }
    }

    int32_t *gen_ids = NULL;
    int gen_tlen = 0;
    if (encode_segment_tokens(e, speaker_id, text, &gen_ids, &gen_tlen) != 0 || gen_tlen <= 0) {
        free(gen_ids);
        csm_gpu_unlock(e);
        csm_release_slot(e, slot_id);
        csm_set_err(err, errcap, "failed to tokenize text for hidden extraction");
        return -1;
    }
    if (cur_pos + gen_tlen >= CSM_B_MAXSEQ) {
        free(gen_ids);
        csm_gpu_unlock(e);
        csm_release_slot(e, slot_id);
        csm_set_err(err, errcap, "text exceeds CSM-1B 2048 context");
        return -1;
    }

    float *gen_embs = (float *)malloc((size_t)gen_tlen * CSM_B_DIM * sizeof(float));
    if (!gen_embs) {
        free(gen_ids);
        csm_gpu_unlock(e);
        csm_release_slot(e, slot_id);
        csm_set_err(err, errcap, "OOM allocating hidden extraction embeddings");
        return -1;
    }
    for (int i = 0; i < gen_tlen; i++) fill_text_embed(e, gen_ids[i], gen_embs + (size_t)i * CSM_B_DIM);
    free(gen_ids);

    memset(out_layer_h, 0, sizeof(float) * CSM_B_LAYERS * CSM_B_DIM);
    if (o.has_persona_scales) {
        recompose_persona_steering_locked(e, req_persona_scales, e->abliterate_scale);
    }

    int max_chunk = (gen_tlen <= 32) ? 8 : CSM_MAX_PREFILL_CHUNK;
    int off = 0;
    int rc = 0;
    while (off < gen_tlen) {
        int chunk = gen_tlen - off;
        if (chunk > max_chunk) chunk = max_chunk;
        int is_last = (off + chunk == gen_tlen);
        csm_buf_write(e->b_x, 0, gen_embs + (size_t)off * CSM_B_DIM, (size_t)chunk * CSM_B_DIM * sizeof(float));
        rc = run_backbone_chunk_ex(
            e, chunk, cur_pos, (is_last && out_cb0_logits != NULL) ? 1 : 0,
            NULL, 0, NULL, out_layer_h, err, errcap
        );
        if (rc != 0) break;
        cur_pos += chunk;
        off += chunk;
    }

    if (rc == 0) {
        float inv_n = 1.0f / (float)gen_tlen;
        for (int l = 0; l < CSM_B_LAYERS; l++) {
            for (int d = 0; d < CSM_B_DIM; d++) out_layer_h[l][d] *= inv_n;
        }
        if (out_cb0_logits) {
            csm_buf_read(e->b_cb0_logits, 0, out_cb0_logits, CSM_AVOCAB * sizeof(float));
        }
    }

    if (o.has_persona_scales) {
        recompose_persona_steering_locked(e, e->persona_scales, e->abliterate_scale);
    }
    free(gen_embs);
    csm_gpu_unlock(e);
    csm_release_slot(e, slot_id);
    return rc;
}

int csm_engine_smart_turn(
    CsmEngine *e,
    const float *pcm_16k,
    size_t sample_count,
    CsmSmartTurnResult *out_res,
    char *err,
    size_t errcap
) {
    if (!e || !e->st) { csm_set_err(err, errcap, "Smart Turn v3.2 model not loaded"); return -1; }
    csm_gpu_lock(e);
    int rc = csm_smart_turn_infer(e->st, pcm_16k, sample_count, out_res, err, errcap);
    csm_gpu_unlock(e);
    return rc;
}
