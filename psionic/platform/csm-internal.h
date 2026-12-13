/* Firm reason: 5 (internal shared declarations for native Psionic Metal CSM-1B + Mimi + Smart Turn runtime). */
#ifndef PSIONIC_CSM_INTERNAL_H
#define PSIONIC_CSM_INTERNAL_H

#include "csm-engine.h"
#include "csm-coax.h"
#include "metal-host.h"

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

/* ---- Timing & Error Helpers ---- */
double csm_now_ms(void);
void csm_set_err(char *err, size_t cap, const char *fmt, ...);

static inline uint16_t csm_f32_to_bf16(float x) {
    uint32_t u;
    __builtin_memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7fffu + lsb;
    return (uint16_t)((u + bias) >> 16);
}

static inline float csm_bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float csm_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x03ffu;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((man & 0x0400u) == 0) { man <<= 1; exp--; }
            man &= 0x03ffu;
            u = sign | ((exp + 127 - 15) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (man << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t csm_f32_to_f16(float x) {
    uint32_t bits;
    __builtin_memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = (int)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t man = bits & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        return (uint16_t)(sign | (man >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
    uint32_t h = ((uint32_t)exp << 10) | (man >> 13);
    if ((man & 0x1fffu) > 0x1000u || ((man & 0x1fffu) == 0x1000u && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}

/* ---- SafeTensors mmap reader ---- */
#define CSM_ST_DTYPE_F32     0
#define CSM_ST_DTYPE_F16     1
#define CSM_ST_DTYPE_BF16    2
#define CSM_ST_DTYPE_I64     3
#define CSM_ST_DTYPE_F8_E4M3 4

static inline float csm_fp8_e4m3_to_f32(uint8_t c) {
    uint32_t sign = ((uint32_t)(c & 0x80u)) << 24;
    uint32_t exp = (c >> 3) & 0x0fu;
    uint32_t man = c & 0x07u;
    if (exp == 0u) {
        if (man == 0u) {
            float z;
            __builtin_memcpy(&z, &sign, sizeof(z));
            return z;
        }
        float m = (float)man * 0.001953125f;
        return sign ? -m : m;
    }
    if (exp == 15u && man == 7u) return sign ? -448.0f : 448.0f;
    uint32_t u = sign | ((exp + 120u) << 23) | (man << 20);
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint8_t csm_f32_to_fp8_e4m3(float x) {
    uint32_t bits;
    __builtin_memcpy(&bits, &x, sizeof(bits));
    uint8_t sign = (bits >> 31) ? 0x80u : 0x00u;
    float ax = x < 0.0f ? -x : x;
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7eu);
    if (ax < 0.0009765625f) return sign;
    if (ax < 0.015625f) {
        float sc = ax * 512.0f;
        int m = (int)sc;
        float frac = sc - (float)m;
        if (frac > 0.5f || (frac == 0.5f && (m & 1))) m++;
        if (m <= 0) return sign;
        if (m >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)m);
    }
    uint32_t abits = bits & 0x7fffffffu;
    int fexp = (int)(abits >> 23) - 127;
    int e4 = fexp + 7;
    uint32_t mant23 = abits & 0x7fffffu;
    uint32_t m3 = mant23 >> 20;
    uint32_t rem = mant23 & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        m3 += 1u;
        if (m3 == 8u) { m3 = 0u; e4 += 1; }
    }
    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) return (uint8_t)(sign | 0x7eu);
    return (uint8_t)(sign | ((uint8_t)e4 << 3) | (uint8_t)m3);
}

#if !defined(__APPLE__)
#include <math.h>
enum CBLAS_ORDER { CblasRowMajor = 101 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112 };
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
);
#define cblas_sgemm csm_portable_sgemm

static inline void vvtanhf(float *y, const float *x, const int *n) {
    int count = n ? *n : 0;
    for (int i = 0; i < count; i++) y[i] = tanhf(x[i]);
}

static inline void vvexpf(float *y, const float *x, const int *n) {
    int count = n ? *n : 0;
    for (int i = 0; i < count; i++) y[i] = expf(x[i]);
}
#endif

typedef struct {
    char name[192];
    int dtype;
    int ndim;
    int64_t shape[4];
    size_t data_offset;
    size_t byte_len;
} CsmStTensor;

typedef struct {
    int fd;
    uint8_t *mapped;
    size_t file_size;
    size_t mapped_len;
    size_t data_base;
    CsmStTensor *tensors;
    int count;
} CsmStFile;

int csm_st_open(CsmStFile *sf, const char *path, char *err, size_t errcap);
void csm_st_close(CsmStFile *sf);
const CsmStTensor *csm_st_find(const CsmStFile *sf, const char *name);
int csm_st_read_f32(const CsmStFile *sf, const CsmStTensor *t, float *dst, size_t elems);

/* ---- Metal Kernel Table ---- */
typedef struct {
    PmModule mod;
    /* CSM-1B kernels */
    PmKernel k_rmsnorm;
    PmKernel k_gemm_bf16;
    PmKernel k_matvec_bf16;
    PmKernel k_gemm_q8_0;
    PmKernel k_matvec_q8_0;
    PmKernel k_proj2_q8s;
    PmKernel k_gemm_q8s;
    PmKernel k_rope_interleaved;
    PmKernel k_kv_store;
    PmKernel k_gqa_prefill;
    PmKernel k_gqa_decode;
    PmKernel k_swiglu_mul;
    PmKernel k_vec_add_scale;
    PmKernel k_lora_a;
    PmKernel k_lora_b_add;
    /* Mimi & Smart Turn kernels */
    PmKernel k_mimi_ln;
    PmKernel k_mimi_gemm_f32;
    PmKernel k_mimi_rope_half;
    PmKernel k_mimi_attn_window;
    PmKernel k_mimi_gelu;
    PmKernel k_mimi_elu;
    PmKernel k_mimi_layerscale_add;
    PmKernel k_mimi_transpose_2d;
    PmKernel k_mimi_conv1d_causal;
    PmKernel k_mimi_conv_transpose1d_causal;
    PmKernel k_st_conv1d_k3_gelu;
    PmKernel k_st_bidir_attn;
    /* Native CUDA FP8 E4M3 & BF16 KV kernels */
    PmKernel k_matvec_fp8;
    PmKernel k_gemm_fp8;
    PmKernel k_kv_store_fp8;
    PmKernel k_gqa_prefill_fp8;
    PmKernel k_gqa_decode_fp8;
    PmKernel k_kv_store_bf16;
    PmKernel k_gqa_prefill_bf16;
    PmKernel k_gqa_decode_bf16;
    PmKernel k_sample_cb_embed;
} CsmKernels;

static inline PmArg csm_arg_int(int64_t v) {
    PmArg a = {0}; a.kind = PM_ARG_INT; a.i = v; return a;
}
static inline PmArg csm_arg_f32(float v) {
    PmArg a = {0}; a.kind = PM_ARG_F32; a.f = (double)v; return a;
}
static inline PmArg csm_arg_view(PmBuffer buf, int64_t byte_off, int64_t count) {
    PmArg a = {0}; a.kind = PM_ARG_VIEW; a.buffer = buf; a.offset = byte_off; a.count = count; return a;
}

/* ---- Tokenizer (Llama-3.2 ByteLevel BPE) ---- */
typedef struct CsmTokenizer CsmTokenizer;
CsmTokenizer *csm_tok_load(const char *tokenizer_json_path, char *err, size_t errcap);
void csm_tok_free(CsmTokenizer *tok);
/* Encodes "[speaker_id]text" wrapped with BOS (128000) and EOS (128001). */
int csm_tok_encode_segment(
    const CsmTokenizer *tok,
    int speaker_id,
    const char *text,
    int32_t **out_ids,
    int *out_len
);

/* ---- Mimi 24 kHz 32-RVQ Metal Engine ---- */
typedef struct CsmMimi CsmMimi;
CsmMimi *csm_mimi_load(
    const char *mimi_dir,
    const CsmKernels *k,
    size_t *out_weight_bytes,
    char *err,
    size_t errcap
);
void csm_mimi_free(CsmMimi *m);
void csm_mimi_stream_reset(CsmMimi *m);
/* Decode `n_frames` (1..64) of 32 codebooks [n_frames * 32] in streaming mode -> `n_frames * 1920` f32 samples. */
int csm_mimi_stream_decode_step(
    CsmMimi *m,
    const int32_t *codes,
    int n_frames,
    float *out_pcm,
    char *err,
    size_t errcap
);
/* Batch encode 24 kHz mono f32 audio -> [n_frames * 32] Mimi codes. */
int csm_mimi_encode(
    CsmMimi *m,
    const float *pcm_24k,
    size_t sample_count,
    int32_t **out_codes,
    int *out_frames,
    char *err,
    size_t errcap
);

/* ---- Smart Turn v3.2 Whisper-Tiny EOU Engine ---- */
typedef struct CsmSmartTurn CsmSmartTurn;
CsmSmartTurn *csm_smart_turn_load(
    const char *onnx_path,
    const CsmKernels *k,
    size_t *out_weight_bytes,
    char *err,
    size_t errcap
);
void csm_smart_turn_free(CsmSmartTurn *st);
int csm_smart_turn_infer(
    CsmSmartTurn *st,
    const float *pcm_16k,
    size_t sample_count,
    CsmSmartTurnResult *out_res,
    char *err,
    size_t errcap
);

#endif /* PSIONIC_CSM_INTERNAL_H */
