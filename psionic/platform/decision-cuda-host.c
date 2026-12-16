/* Firm reason: 5 (NVIDIA CUDA compute host for psionic-decision-serve via dynamic libcuda/libnvrtc). */
#define _POSIX_C_SOURCE 200809L
#include "decision-cuda-host.h"
#include "decision-cuda-kernels.h"

#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int      CUresult;
typedef int      CUdevice;
typedef void    *CUcontext;
typedef void    *CUmodule;
typedef void    *CUfunction;
typedef void    *CUstream;
typedef uint64_t CUdeviceptr;
typedef int      nvrtcResult;
typedef void    *nvrtcProgram;

typedef struct {
    CUdeviceptr data;
    CUdeviceptr blk_scales;
    float scale;
    int fmt;
} NdCudaMatBuf;

typedef struct {
    CUdeviceptr attn_norm, ffn_norm;
    NdCudaMatBuf wq, wk, wv, wo, w1, w2, w3;
} NdCudaLayerBufs;

struct NdCudaEngine {
    void *libcuda;
    void *libnvrtc;
    CUdevice dev;
    CUcontext ctx;
    CUmodule mod;
    CUstream stream;
    int major, minor;
    char dev_name[128];

    CUresult (*cuInit)(unsigned);
    CUresult (*cuDeviceGetCount)(int *);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDeviceGetName)(char *, int, CUdevice);
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuModuleLoadDataEx)(CUmodule *, const void *, unsigned, void *, void **);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
    CUresult (*cuStreamCreate)(CUstream *, unsigned);
    CUresult (*cuStreamDestroy)(CUstream);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuLaunchKernel)(
        CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
        unsigned, CUstream, void **, void **
    );

    CUfunction f_embed, f_rmsnorm, f_gemm, f_gemm_fp8, f_gemm_nvfp4, f_gemm_tc;
    CUfunction f_rope, f_attn, f_attn_flash, f_swiglu, f_readout;

    NdCudaModelDesc desc;
    CUdeviceptr b_embed, b_final_norm, b_lm_head, b_freqs;
    NdCudaLayerBufs *layers;

    int scratch_tokens, scratch_cands;
    CUdeviceptr b_tok, b_pos, b_seg;
    CUdeviceptr b_x, b_norm, b_q, b_k, b_v, b_attn_o, b_gate, b_up;
    CUdeviceptr b_rrows, b_cids, b_logits;
};

static void set_err(char *err, size_t cap, const char *msg) {
    if (err && cap > 0) snprintf(err, cap, "%s", msg ? msg : "cuda error");
}

static void free_dev(NdCudaEngine *e, CUdeviceptr *p) {
    if (*p) { e->cuMemFree(*p); *p = 0; }
}

static size_t mat_data_bytes(size_t rows, size_t cols, int fmt) {
    if (fmt == 1) return rows * cols * 4;
    if (fmt == 2) return rows * (cols / 32) * 34;
    if (fmt == 3) return rows * (cols / 32) * 18;
    if (fmt == 4) return rows * cols;
    if (fmt == 5) return rows * (cols / 2);
    return rows * cols * 2;
}

static int upload_dev(NdCudaEngine *e, CUdeviceptr *dst, const void *src, size_t bytes) {
    if (bytes == 0) bytes = 4;
    if (e->cuMemAlloc(dst, bytes) != 0) return -1;
    if (src) {
        const uint8_t *p = (const uint8_t *)src;
        size_t off = 0;
        const size_t chunk = 64u * 1024u * 1024u;
        while (off < bytes) {
            size_t n = (bytes - off < chunk) ? (bytes - off) : chunk;
            if (e->cuMemcpyHtoDAsync(*dst + (CUdeviceptr)off, p + off, n, e->stream) != 0) return -1;
            if (bytes > chunk && e->cuStreamSynchronize(e->stream) != 0) return -1;
            off += n;
        }
    }
    return 0;
}

static int upload_mat(NdCudaEngine *e, NdCudaMatBuf *dst, const NdCudaMatDesc *src, size_t rows, size_t cols) {
    memset(dst, 0, sizeof(*dst));
    dst->fmt = src->fmt;
    dst->scale = src->scale;
    if (upload_dev(e, &dst->data, src->data, mat_data_bytes(rows, cols, src->fmt)) != 0) return -1;
    if (src->fmt == 5) {
        size_t sbytes = rows * (cols / 16);
        if (upload_dev(e, &dst->blk_scales, src->blk_scales, sbytes) != 0) return -1;
    }
    return 0;
}

static void *load_sym(void *lib, const char *a, const char *b) {
    void *p = dlsym(lib, a);
    if (!p && b) p = dlsym(lib, b);
    return p;
}

NdCudaEngine *nd_cuda_open(char *err, size_t errcap) {
    void *lc = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lc) lc = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
    if (!lc) { set_err(err, errcap, "libcuda.so.1 not available"); return NULL; }

    const char *nvrtc_paths[] = {
        "libnvrtc.so",
        "libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda-12/lib64/libnvrtc.so",
        NULL
    };
    void *ln = NULL;
    for (int i = 0; nvrtc_paths[i] && !ln; i++) ln = dlopen(nvrtc_paths[i], RTLD_NOW | RTLD_LOCAL);
    if (!ln) { dlclose(lc); set_err(err, errcap, "libnvrtc.so not available"); return NULL; }

    NdCudaEngine *e = (NdCudaEngine *)calloc(1, sizeof(NdCudaEngine));
    if (!e) { dlclose(ln); dlclose(lc); set_err(err, errcap, "oom"); return NULL; }
    e->libcuda = lc;
    e->libnvrtc = ln;

#define SYM(field, n1, n2) do { \
    void *_s = load_sym(lc, n1, n2); \
    if (!_s) { set_err(err, errcap, "missing CUDA symbol " n1); nd_cuda_close(e); return NULL; } \
    memcpy(&e->field, &_s, sizeof(void *)); \
} while (0)
    SYM(cuInit, "cuInit", NULL);
    SYM(cuDeviceGetCount, "cuDeviceGetCount", NULL);
    SYM(cuDeviceGet, "cuDeviceGet", NULL);
    SYM(cuDeviceGetName, "cuDeviceGetName", NULL);
    SYM(cuDeviceGetAttribute, "cuDeviceGetAttribute", NULL);
    SYM(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain", NULL);
    SYM(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease", NULL);
    SYM(cuCtxSetCurrent, "cuCtxSetCurrent", NULL);
    SYM(cuModuleLoadDataEx, "cuModuleLoadDataEx", NULL);
    SYM(cuModuleUnload, "cuModuleUnload", NULL);
    SYM(cuModuleGetFunction, "cuModuleGetFunction", NULL);
    SYM(cuMemAlloc, "cuMemAlloc_v2", "cuMemAlloc");
    SYM(cuMemFree, "cuMemFree_v2", "cuMemFree");
    SYM(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
    SYM(cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync");
    SYM(cuStreamCreate, "cuStreamCreate", NULL);
    SYM(cuStreamDestroy, "cuStreamDestroy_v2", "cuStreamDestroy");
    SYM(cuStreamSynchronize, "cuStreamSynchronize", NULL);
    SYM(cuLaunchKernel, "cuLaunchKernel", NULL);
#undef SYM

    nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram *, const char *, const char *, int, const char *const *, const char *const *) = NULL;
    nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char *const *) = NULL;
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t *) = NULL;
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char *) = NULL;
    nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t *) = NULL;
    nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char *) = NULL;
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram *) = NULL;
#define NSYM(var, name) do { \
    void *_s = dlsym(ln, name); \
    if (!_s) { set_err(err, errcap, "missing NVRTC symbol " name); nd_cuda_close(e); return NULL; } \
    memcpy(&var, &_s, sizeof(void *)); \
} while (0)
    NSYM(nvrtcCreateProgram, "nvrtcCreateProgram");
    NSYM(nvrtcCompileProgram, "nvrtcCompileProgram");
    NSYM(nvrtcGetPTXSize, "nvrtcGetPTXSize");
    NSYM(nvrtcGetPTX, "nvrtcGetPTX");
    NSYM(nvrtcGetProgramLogSize, "nvrtcGetProgramLogSize");
    NSYM(nvrtcGetProgramLog, "nvrtcGetProgramLog");
    NSYM(nvrtcDestroyProgram, "nvrtcDestroyProgram");
#undef NSYM

    int count = 0;
    if (e->cuInit(0) != 0 || e->cuDeviceGetCount(&count) != 0 || count < 1) {
        set_err(err, errcap, "no CUDA GPU device");
        nd_cuda_close(e);
        return NULL;
    }
    CUresult r1 = e->cuDeviceGet(&e->dev, 0);
    CUresult r2 = (r1 == 0) ? e->cuDevicePrimaryCtxRetain(&e->ctx, e->dev) : -1;
    CUresult r3 = (r2 == 0) ? e->cuCtxSetCurrent(e->ctx) : -1;
    CUresult r4 = (r3 == 0) ? e->cuStreamCreate(&e->stream, 0) : -1;
    if (r1 != 0 || r2 != 0 || r3 != 0 || r4 != 0) {
        char msg[128];
        snprintf(msg, sizeof(msg), "CUDA context/stream init failed (dev=%d ctx=%d set=%d stream=%d)", r1, r2, r3, r4);
        set_err(err, errcap, msg);
        nd_cuda_close(e);
        return NULL;
    }
    e->cuDeviceGetAttribute(&e->major, 75, e->dev); /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR */
    e->cuDeviceGetAttribute(&e->minor, 76, e->dev); /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR */
    char raw_name[96] = "NVIDIA GPU";
    e->cuDeviceGetName(raw_name, sizeof(raw_name), e->dev);
    snprintf(e->dev_name, sizeof(e->dev_name), "%s (sm_%d%d)", raw_name, e->major, e->minor);

    /* Compile embedded CUDA kernels via NVRTC targeting the live device arch. */
    nvrtcProgram prog = NULL;
    if (nvrtcCreateProgram(&prog, g_decision_cuda_src, "decision.cu", 0, NULL, NULL) != 0) {
        set_err(err, errcap, "nvrtcCreateProgram failed");
        nd_cuda_close(e);
        return NULL;
    }
    char arch_opt[64];
    snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", e->major, e->minor);
    const char *opts[2] = { arch_opt, "--use_fast_math" };
    if (nvrtcCompileProgram(prog, 2, opts) != 0) {
        size_t lsz = 0;
        nvrtcGetProgramLogSize(prog, &lsz);
        char *log = (char *)calloc(lsz + 1, 1);
        if (log) {
            nvrtcGetProgramLog(prog, log);
            snprintf(err, errcap, "NVRTC compile failed: %.200s", log);
            free(log);
        } else {
            set_err(err, errcap, "NVRTC compile failed");
        }
        nvrtcDestroyProgram(&prog);
        nd_cuda_close(e);
        return NULL;
    }
    size_t ptx_sz = 0;
    nvrtcGetPTXSize(prog, &ptx_sz);
    char *ptx = (char *)malloc(ptx_sz + 1);
    if (!ptx) { nvrtcDestroyProgram(&prog); nd_cuda_close(e); set_err(err, errcap, "oom"); return NULL; }
    nvrtcGetPTX(prog, ptx);
    ptx[ptx_sz] = '\0';
    nvrtcDestroyProgram(&prog);

    CUresult mr = e->cuModuleLoadDataEx(&e->mod, ptx, 0, NULL, NULL);
    free(ptx);
    if (mr != 0) {
        set_err(err, errcap, "cuModuleLoadDataEx failed");
        nd_cuda_close(e);
        return NULL;
    }

#define KFN(field, name) do { \
    if (e->cuModuleGetFunction(&e->field, e->mod, name) != 0) { \
        set_err(err, errcap, "missing CUDA kernel " name); \
        nd_cuda_close(e); \
        return NULL; \
    } \
} while (0)
    KFN(f_embed,      "nd_embed");
    KFN(f_rmsnorm,    "nd_rmsnorm");
    KFN(f_gemm,       "nd_gemm");
    KFN(f_gemm_fp8,   "nd_gemm_fp8");
    KFN(f_gemm_nvfp4, "nd_gemm_nvfp4");
    KFN(f_gemm_tc,    "nd_gemm_tc_64x64");
    KFN(f_rope,       "nd_rope_half");
    KFN(f_attn,       "nd_attn_decision");
    KFN(f_attn_flash, "nd_attn_decision_flash");
    KFN(f_swiglu,     "nd_swiglu");
    KFN(f_readout,    "nd_readout_cand");
#undef KFN
    return e;
}

static void free_mat(NdCudaEngine *e, NdCudaMatBuf *m) {
    free_dev(e, &m->data);
    free_dev(e, &m->blk_scales);
}

void nd_cuda_close(NdCudaEngine *e) {
    if (!e) return;
    if (e->ctx && e->cuCtxSetCurrent) e->cuCtxSetCurrent(e->ctx);
    if (e->layers) {
        for (int l = 0; l < e->desc.layers; l++) {
            free_dev(e, &e->layers[l].attn_norm);
            free_dev(e, &e->layers[l].ffn_norm);
            free_mat(e, &e->layers[l].wq);
            free_mat(e, &e->layers[l].wk);
            free_mat(e, &e->layers[l].wv);
            free_mat(e, &e->layers[l].wo);
            free_mat(e, &e->layers[l].w1);
            free_mat(e, &e->layers[l].w2);
            free_mat(e, &e->layers[l].w3);
        }
        free(e->layers);
    }
    free_dev(e, &e->b_embed); free_dev(e, &e->b_final_norm);
    free_dev(e, &e->b_lm_head); free_dev(e, &e->b_freqs);
    free_dev(e, &e->b_tok); free_dev(e, &e->b_pos); free_dev(e, &e->b_seg);
    free_dev(e, &e->b_x); free_dev(e, &e->b_norm);
    free_dev(e, &e->b_q); free_dev(e, &e->b_k); free_dev(e, &e->b_v);
    free_dev(e, &e->b_attn_o); free_dev(e, &e->b_gate); free_dev(e, &e->b_up);
    free_dev(e, &e->b_rrows); free_dev(e, &e->b_cids); free_dev(e, &e->b_logits);
    if (e->mod && e->cuModuleUnload) e->cuModuleUnload(e->mod);
    if (e->stream && e->cuStreamDestroy) e->cuStreamDestroy(e->stream);
    if (e->ctx && e->cuDevicePrimaryCtxRelease) e->cuDevicePrimaryCtxRelease(e->dev);
    if (e->libnvrtc) dlclose(e->libnvrtc);
    if (e->libcuda) dlclose(e->libcuda);
    free(e);
}

const char *nd_cuda_device_name(const NdCudaEngine *eng) {
    return eng ? eng->dev_name : "none";
}

int nd_cuda_load_weights(
    NdCudaEngine *e,
    const NdCudaModelDesc *desc,
    const void *embed_tokens,
    const NdCudaLayerPtrs *layers,
    const void *final_norm,
    const void *lm_head,
    const float *rope_freqs,
    char *err,
    size_t errcap
) {
    if (!e || !desc) { set_err(err, errcap, "invalid args"); return -1; }
    e->cuCtxSetCurrent(e->ctx);
    e->desc = *desc;
    size_t eb = desc->is_f32 ? 4 : 2;
    size_t d = (size_t)desc->width;
    size_t qdim = (size_t)desc->heads * (size_t)desc->head_dim;
    size_t kvdim = (size_t)desc->kv_heads * (size_t)desc->head_dim;
    size_t h = (size_t)desc->hidden;
    size_t v = (size_t)desc->vocab;

    if (upload_dev(e, &e->b_embed, embed_tokens, v * d * eb) != 0 ||
        upload_dev(e, &e->b_final_norm, final_norm, d * eb) != 0 ||
        upload_dev(e, &e->b_lm_head, lm_head, v * d * eb) != 0 ||
        upload_dev(e, &e->b_freqs, rope_freqs, ((size_t)desc->head_dim / 2) * sizeof(float)) != 0) {
        set_err(err, errcap, "CUDA core weight upload failed");
        return -1;
    }
    e->layers = (NdCudaLayerBufs *)calloc((size_t)desc->layers, sizeof(NdCudaLayerBufs));
    if (!e->layers) { set_err(err, errcap, "oom"); return -1; }
    for (int l = 0; l < desc->layers; l++) {
        if (upload_dev(e, &e->layers[l].attn_norm, layers[l].attn_norm, d * eb) != 0 ||
            upload_dev(e, &e->layers[l].ffn_norm, layers[l].ffn_norm, d * eb) != 0 ||
            upload_mat(e, &e->layers[l].wq, &layers[l].wq, qdim, d) != 0 ||
            upload_mat(e, &e->layers[l].wk, &layers[l].wk, kvdim, d) != 0 ||
            upload_mat(e, &e->layers[l].wv, &layers[l].wv, kvdim, d) != 0 ||
            upload_mat(e, &e->layers[l].wo, &layers[l].wo, d, qdim) != 0 ||
            upload_mat(e, &e->layers[l].w1, &layers[l].w1, h, d) != 0 ||
            upload_mat(e, &e->layers[l].w2, &layers[l].w2, d, h) != 0 ||
            upload_mat(e, &e->layers[l].w3, &layers[l].w3, h, d) != 0) {
            set_err(err, errcap, "CUDA layer weight upload failed");
            return -1;
        }
    }
    if (e->cuStreamSynchronize(e->stream) != 0) {
        set_err(err, errcap, "CUDA weight sync failed");
        return -1;
    }
    return 0;
}

static int ensure_scratch(NdCudaEngine *e, int n_tokens, int total_cands, char *err, size_t errcap) {
    if (n_tokens > e->scratch_tokens) {
        int cap = n_tokens < 256 ? 256 : n_tokens;
        size_t d = (size_t)e->desc.width;
        size_t qdim = (size_t)e->desc.heads * (size_t)e->desc.head_dim;
        size_t kvdim = (size_t)e->desc.kv_heads * (size_t)e->desc.head_dim;
        size_t h = (size_t)e->desc.hidden;
        free_dev(e, &e->b_tok); free_dev(e, &e->b_pos); free_dev(e, &e->b_seg);
        free_dev(e, &e->b_x); free_dev(e, &e->b_norm);
        free_dev(e, &e->b_q); free_dev(e, &e->b_k); free_dev(e, &e->b_v);
        free_dev(e, &e->b_attn_o); free_dev(e, &e->b_gate); free_dev(e, &e->b_up);
        if (e->cuMemAlloc(&e->b_tok, (size_t)cap * sizeof(int32_t)) != 0 ||
            e->cuMemAlloc(&e->b_pos, (size_t)cap * sizeof(int32_t)) != 0 ||
            e->cuMemAlloc(&e->b_seg, (size_t)cap * sizeof(int32_t)) != 0 ||
            e->cuMemAlloc(&e->b_x, (size_t)cap * d * sizeof(float)) != 0 ||
            e->cuMemAlloc(&e->b_norm, (size_t)cap * d * sizeof(float)) != 0 ||
            e->cuMemAlloc(&e->b_q, (size_t)cap * qdim * sizeof(float)) != 0 ||
            e->cuMemAlloc(&e->b_k, (size_t)cap * kvdim * sizeof(float)) != 0 ||
            e->cuMemAlloc(&e->b_v, (size_t)cap * kvdim * sizeof(float)) != 0 ||
            e->cuMemAlloc(&e->b_attn_o, (size_t)cap * qdim * sizeof(float)) != 0 ||
            e->cuMemAlloc(&e->b_gate, (size_t)cap * h * sizeof(float)) != 0 ||
            e->cuMemAlloc(&e->b_up, (size_t)cap * h * sizeof(float)) != 0) {
            set_err(err, errcap, "CUDA scratch allocation failed");
            return -1;
        }
        e->scratch_tokens = cap;
    }
    if (total_cands > e->scratch_cands) {
        int cap = total_cands < 256 ? 256 : total_cands;
        free_dev(e, &e->b_rrows); free_dev(e, &e->b_cids); free_dev(e, &e->b_logits);
        if (e->cuMemAlloc(&e->b_rrows, (size_t)cap * sizeof(int32_t)) != 0 ||
            e->cuMemAlloc(&e->b_cids, (size_t)cap * sizeof(int32_t)) != 0 ||
            e->cuMemAlloc(&e->b_logits, (size_t)cap * sizeof(float)) != 0) {
            set_err(err, errcap, "CUDA readout scratch allocation failed");
            return -1;
        }
        e->scratch_cands = cap;
    }
    return 0;
}

static int launch_gemm(
    NdCudaEngine *e, CUdeviceptr X, const NdCudaMatBuf *W, CUdeviceptr Y,
    uint32_t T, uint32_t N, uint32_t K, uint32_t add_res
) {
    uint32_t fmt = (uint32_t)W->fmt;
    if (T >= 8u && (K & 31u) == 0u) {
        CUdeviceptr wd = W->data, ws = W->blk_scales;
        float sc = W->scale;
        void *args[] = { &X, &wd, &ws, &sc, &Y, &T, &N, &K, &add_res, &fmt };
        return e->cuLaunchKernel(
            e->f_gemm_tc, (N + 63u) / 64u, (T + 63u) / 64u, 1u,
            128u, 1u, 1u, 0u, e->stream, args, NULL
        );
    }
    if (fmt == 4u) {
        CUdeviceptr wd = W->data;
        float sc = W->scale;
        void *args[] = { &X, &wd, &sc, &Y, &T, &N, &K, &add_res };
        return e->cuLaunchKernel(
            e->f_gemm_fp8, (N + 3u) / 4u, T, 1u, 128u, 1u, 1u, 0u, e->stream, args, NULL
        );
    }
    if (fmt == 5u) {
        CUdeviceptr wd = W->data, ws = W->blk_scales;
        float sc = W->scale;
        void *args[] = { &X, &wd, &ws, &sc, &Y, &T, &N, &K, &add_res };
        return e->cuLaunchKernel(
            e->f_gemm_nvfp4, (N + 3u) / 4u, T, 1u, 128u, 1u, 1u, 0u, e->stream, args, NULL
        );
    }
    CUdeviceptr wd = W->data;
    void *args[] = { &X, &wd, &wd, &Y, &T, &N, &K, &add_res, &fmt };
    return e->cuLaunchKernel(
        e->f_gemm, (N + 3u) / 4u, T, 1u, 128u, 1u, 1u, 0u, e->stream, args, NULL
    );
}

int nd_cuda_forward(
    NdCudaEngine *e,
    const int32_t *token_ids,
    const int32_t *pos_ids,
    const int32_t *seg_ids,
    int n_tokens,
    int layout,
    const int32_t *readout_rows,
    const int32_t *cand_ids,
    int total_cands,
    float *out_logits,
    char *err,
    size_t errcap
) {
    if (!e || n_tokens < 1 || total_cands < 1) {
        set_err(err, errcap, "invalid forward dimensions");
        return -1;
    }
    e->cuCtxSetCurrent(e->ctx);
    if (ensure_scratch(e, n_tokens, total_cands, err, errcap) != 0) return -1;

    if (e->cuMemcpyHtoDAsync(e->b_tok, token_ids, (size_t)n_tokens * sizeof(int32_t), e->stream) != 0 ||
        e->cuMemcpyHtoDAsync(e->b_pos, pos_ids, (size_t)n_tokens * sizeof(int32_t), e->stream) != 0 ||
        e->cuMemcpyHtoDAsync(e->b_seg, seg_ids, (size_t)n_tokens * sizeof(int32_t), e->stream) != 0 ||
        e->cuMemcpyHtoDAsync(e->b_rrows, readout_rows, (size_t)total_cands * sizeof(int32_t), e->stream) != 0 ||
        e->cuMemcpyHtoDAsync(e->b_cids, cand_ids, (size_t)total_cands * sizeof(int32_t), e->stream) != 0) {
        set_err(err, errcap, "CUDA HtoD upload failed");
        return -1;
    }

    uint32_t T = (uint32_t)n_tokens;
    uint32_t D = (uint32_t)e->desc.width;
    uint32_t H = (uint32_t)e->desc.heads;
    uint32_t KVH = (uint32_t)e->desc.kv_heads;
    uint32_t HD = (uint32_t)e->desc.head_dim;
    uint32_t QDIM = H * HD;
    uint32_t KVDIM = KVH * HD;
    uint32_t HID = (uint32_t)e->desc.hidden;
    uint32_t VOC = (uint32_t)e->desc.vocab;
    uint32_t ISF32 = (uint32_t)e->desc.is_f32;
    uint32_t LAY = (uint32_t)layout;
    uint32_t ORIG_MAX = (uint32_t)e->desc.orig_max_pos;
    float EPS = e->desc.rms_eps;
    float L4B = e->desc.llama4_beta;
    float ASCALE = 1.0f / sqrtf((float)HD);

    /* 1. Embedding gather */
    {
        void *args[] = { &e->b_embed, &e->b_embed, &e->b_tok, &e->b_x, &T, &D, &VOC, &ISF32 };
        uint32_t tot = T * D;
        if (e->cuLaunchKernel(e->f_embed, (tot + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, 0u, e->stream, args, NULL) != 0) {
            set_err(err, errcap, "CUDA nd_embed launch failed"); return -1;
        }
    }

    /* 2. Transformer layers */
    for (int l = 0; l < e->desc.layers; l++) {
        NdCudaLayerBufs *ly = &e->layers[l];
        {
            void *args[] = { &e->b_x, &ly->attn_norm, &ly->attn_norm, &e->b_norm, &T, &D, &EPS, &ISF32 };
            if (e->cuLaunchKernel(e->f_rmsnorm, T, 1u, 1u, 256u, 1u, 1u, 0u, e->stream, args, NULL) != 0) {
                set_err(err, errcap, "CUDA nd_rmsnorm failed"); return -1;
            }
        }
        if (launch_gemm(e, e->b_norm, &ly->wq, e->b_q, T, QDIM, D, 0u) != 0 ||
            launch_gemm(e, e->b_norm, &ly->wk, e->b_k, T, KVDIM, D, 0u) != 0 ||
            launch_gemm(e, e->b_norm, &ly->wv, e->b_v, T, KVDIM, D, 0u) != 0) {
            set_err(err, errcap, "CUDA QKV gemm failed"); return -1;
        }
        {
            uint32_t aq = 1u, ak = 0u;
            uint32_t tot_q = T * H * (HD / 2u);
            void *args_q[] = { &e->b_q, &e->b_pos, &e->b_freqs, &T, &H, &HD, &aq, &ORIG_MAX, &L4B };
            if (e->cuLaunchKernel(e->f_rope, (tot_q + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, 0u, e->stream, args_q, NULL) != 0) {
                set_err(err, errcap, "CUDA nd_rope Q failed"); return -1;
            }
            uint32_t tot_k = T * KVH * (HD / 2u);
            void *args_k[] = { &e->b_k, &e->b_pos, &e->b_freqs, &T, &KVH, &HD, &ak, &ORIG_MAX, &L4B };
            if (e->cuLaunchKernel(e->f_rope, (tot_k + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, 0u, e->stream, args_k, NULL) != 0) {
                set_err(err, errcap, "CUDA nd_rope K failed"); return -1;
            }
        }
        {
            void *args[] = { &e->b_q, &e->b_k, &e->b_v, &e->b_seg, &e->b_attn_o, &T, &H, &KVH, &HD, &LAY, &ASCALE };
            if (HD == 128u && T >= 16u) {
                if (e->cuLaunchKernel(e->f_attn_flash, H, (T + 3u) / 4u, 1u, 128u, 1u, 1u, 0u, e->stream, args, NULL) != 0) {
                    set_err(err, errcap, "CUDA nd_attn_flash failed"); return -1;
                }
            } else {
                if (e->cuLaunchKernel(e->f_attn, H, T, 1u, 32u, 1u, 1u, 0u, e->stream, args, NULL) != 0) {
                    set_err(err, errcap, "CUDA nd_attn failed"); return -1;
                }
            }
        }
        if (launch_gemm(e, e->b_attn_o, &ly->wo, e->b_x, T, D, QDIM, 1u) != 0) {
            set_err(err, errcap, "CUDA wo gemm failed"); return -1;
        }
        {
            void *args[] = { &e->b_x, &ly->ffn_norm, &ly->ffn_norm, &e->b_norm, &T, &D, &EPS, &ISF32 };
            if (e->cuLaunchKernel(e->f_rmsnorm, T, 1u, 1u, 256u, 1u, 1u, 0u, e->stream, args, NULL) != 0) {
                set_err(err, errcap, "CUDA ffn rmsnorm failed"); return -1;
            }
        }
        if (launch_gemm(e, e->b_norm, &ly->w1, e->b_gate, T, HID, D, 0u) != 0 ||
            launch_gemm(e, e->b_norm, &ly->w3, e->b_up,   T, HID, D, 0u) != 0) {
            set_err(err, errcap, "CUDA MLP w1/w3 gemm failed"); return -1;
        }
        {
            uint32_t tot = T * HID;
            void *args[] = { &e->b_gate, &e->b_up, &tot };
            if (e->cuLaunchKernel(e->f_swiglu, (tot + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, 0u, e->stream, args, NULL) != 0) {
                set_err(err, errcap, "CUDA nd_swiglu failed"); return -1;
            }
        }
        if (launch_gemm(e, e->b_gate, &ly->w2, e->b_x, T, D, HID, 1u) != 0) {
            set_err(err, errcap, "CUDA MLP w2 gemm failed"); return -1;
        }
    }

    /* 3. Final RMSNorm */
    {
        void *args[] = { &e->b_x, &e->b_final_norm, &e->b_final_norm, &e->b_norm, &T, &D, &EPS, &ISF32 };
        if (e->cuLaunchKernel(e->f_rmsnorm, T, 1u, 1u, 256u, 1u, 1u, 0u, e->stream, args, NULL) != 0) {
            set_err(err, errcap, "CUDA final rmsnorm failed"); return -1;
        }
    }

    /* 4. Sparse candidate-only LM head readout */
    {
        uint32_t nc = (uint32_t)total_cands;
        void *args[] = { &e->b_norm, &e->b_lm_head, &e->b_lm_head, &e->b_rrows, &e->b_cids, &e->b_logits, &nc, &D, &VOC, &ISF32 };
        if (e->cuLaunchKernel(e->f_readout, nc, 1u, 1u, 32u, 1u, 1u, 0u, e->stream, args, NULL) != 0) {
            set_err(err, errcap, "CUDA nd_readout_cand failed"); return -1;
        }
    }

    if (e->cuMemcpyDtoHAsync(out_logits, e->b_logits, (size_t)total_cands * sizeof(float), e->stream) != 0 ||
        e->cuStreamSynchronize(e->stream) != 0) {
        set_err(err, errcap, "CUDA DtoH sync failed");
        return -1;
    }
    return 0;
}
