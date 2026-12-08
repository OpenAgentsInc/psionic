/* Firm reason: 5 (native C11 CLI & library for #1209 single-rounding fp64 attention-only LoRA merge, --protect-edited GGUF v3 Q8_0/BF16 shard patching, Safetensors --onto patching preserving stored_order, differential base scanning, and SHA-256 merge_manifest.json verification; links qwen4-gguf.c) */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#include <CommonCrypto/CommonDigest.h>
#else
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "qwen4-gguf.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define PM_GGUF_MAGIC        0x46554747u
#define PM_DEFAULT_MAX_DELTA 0.05
#define PM_MAX_RANK          128
#define PM_IO_CHUNK_BYTES    (4u * 1024u * 1024u)
#define PM_DIFF_CHUNK_BYTES  (32u * 1024u * 1024u)

/* ---- Portable SHA-256 (hardware-accelerated via CommonCrypto on macOS) ---- */

typedef struct {
#ifdef __APPLE__
    CC_SHA256_CTX cc;
#else
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;
#endif
} PmSha256;

#ifndef __APPLE__
static const uint32_t g_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t pm_rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

static void pm_sha256_transform(PmSha256 *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) | ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) | (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = pm_rotr32(w[i - 15], 7) ^ pm_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = pm_rotr32(w[i - 2], 17) ^ pm_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t s1 = pm_rotr32(e, 6) ^ pm_rotr32(e, 11) ^ pm_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + g_sha256_k[i] + w[i];
        uint32_t s0 = pm_rotr32(a, 2) ^ pm_rotr32(a, 13) ^ pm_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}
#endif

static void pm_sha256_init(PmSha256 *ctx) {
#ifdef __APPLE__
    CC_SHA256_Init(&ctx->cc);
#else
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bitlen = 0;
    ctx->buflen = 0;
#endif
}

static void pm_sha256_update(PmSha256 *ctx, const uint8_t *data, size_t len) {
    if (!data || len == 0) return;
#ifdef __APPLE__
    while (len > 0) {
        CC_LONG chunk = (len > 0x40000000u) ? 0x40000000u : (CC_LONG)len;
        CC_SHA256_Update(&ctx->cc, data, chunk);
        data += chunk;
        len -= (size_t)chunk;
    }
#else
    ctx->bitlen += (uint64_t)len * 8ULL;
    size_t i = 0;
    if (ctx->buflen > 0) {
        while (i < len && ctx->buflen < 64) ctx->buf[ctx->buflen++] = data[i++];
        if (ctx->buflen == 64) {
            pm_sha256_transform(ctx, ctx->buf);
            ctx->buflen = 0;
        }
    }
    while (i + 64 <= len) {
        pm_sha256_transform(ctx, data + i);
        i += 64;
    }
    while (i < len) ctx->buf[ctx->buflen++] = data[i++];
#endif
}

static void pm_sha256_final_hex(PmSha256 *ctx, char out_hex[65]) {
    uint8_t digest[32];
#ifdef __APPLE__
    CC_SHA256_Final(digest, &ctx->cc);
#else
    ctx->buf[ctx->buflen++] = 0x80u;
    if (ctx->buflen > 56) {
        while (ctx->buflen < 64) ctx->buf[ctx->buflen++] = 0;
        pm_sha256_transform(ctx, ctx->buf);
        ctx->buflen = 0;
    }
    while (ctx->buflen < 56) ctx->buf[ctx->buflen++] = 0;
    for (int i = 0; i < 8; i++) {
        ctx->buf[56 + i] = (uint8_t)((ctx->bitlen >> (56 - i * 8)) & 0xffu);
    }
    pm_sha256_transform(ctx, ctx->buf);
    for (int i = 0; i < 8; i++) {
        digest[i * 4 + 0] = (uint8_t)(ctx->state[i] >> 24);
        digest[i * 4 + 1] = (uint8_t)(ctx->state[i] >> 16);
        digest[i * 4 + 2] = (uint8_t)(ctx->state[i] >> 8);
        digest[i * 4 + 3] = (uint8_t)(ctx->state[i] & 0xffu);
    }
#endif
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out_hex[i * 2 + 0] = hex[digest[i] >> 4];
        out_hex[i * 2 + 1] = hex[digest[i] & 0x0fu];
    }
    out_hex[64] = '\0';
}

static void pm_sha256_bytes_hex(const uint8_t *data, size_t len, char out_hex[65]) {
    PmSha256 s;
    pm_sha256_init(&s);
    pm_sha256_update(&s, data, len);
    pm_sha256_final_hex(&s, out_hex);
}

/* ---- Single-rounding fp64 <-> BF16 / F16 / Q8_0 primitives ---- */

static inline double pm_bf16_to_f64(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return (double)f;
}

static inline double pm_f16_to_f64(uint16_t h) {
    uint32_t sign = ((uint32_t)h >> 15) & 1u;
    uint32_t exp  = ((uint32_t)h >> 10) & 0x1fu;
    uint32_t frac = (uint32_t)h & 0x3ffu;
    if (exp == 0u) {
        double v = ldexp((double)frac, -24);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        if (frac == 0u) return sign ? -INFINITY : INFINITY;
        return NAN;
    }
    double v = ldexp((double)(1024u + frac), (int)exp - 25);
    return sign ? -v : v;
}

/* Exact IEEE-754 single-rounding (round-to-nearest-even) from binary64 to BF16. */
static inline uint16_t pm_f64_to_bf16(double x) {
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    uint16_t sign = (uint16_t)((u >> 48) & 0x8000u);
    int exp64 = (int)((u >> 52) & 0x7ffu);
    uint64_t frac = u & 0x000fffffffffffffULL;

    if (exp64 == 0x7ff) {
        return (frac != 0ULL) ? (uint16_t)(sign | 0x7fc0u) : (uint16_t)(sign | 0x7f80u);
    }
    if (exp64 == 0) return sign;

    int e = exp64 - 1023;
    if (e > 127) return (uint16_t)(sign | 0x7f80u);

    if (e >= -126) {
        int eb = e + 127;
        uint32_t mant = (uint32_t)(frac >> 45);
        uint64_t rem = frac & ((1ULL << 45) - 1ULL);
        const uint64_t half = 1ULL << 44;
        if (rem > half || (rem == half && (mant & 1u) != 0u)) {
            mant++;
            if (mant == 128u) {
                mant = 0u;
                eb++;
                if (eb >= 255) return (uint16_t)(sign | 0x7f80u);
            }
        }
        return (uint16_t)(sign | ((uint16_t)eb << 7) | (uint16_t)mant);
    }

    if (e < -134) return sign;
    uint64_t sig = (1ULL << 52) | frac;
    int sh = (-126 - e) + 45; /* 46..53 */
    uint32_t mant = (uint32_t)(sig >> sh);
    uint64_t rem = sig & ((1ULL << sh) - 1ULL);
    uint64_t half = 1ULL << (sh - 1);
    if (rem > half || (rem == half && (mant & 1u) != 0u)) {
        mant++;
        if (mant == 128u) return (uint16_t)(sign | (1u << 7));
    }
    return (uint16_t)(sign | (uint16_t)mant);
}

/* Exact IEEE-754 single-rounding (round-to-nearest-even) from binary64 to F16. */
static inline uint16_t pm_f64_to_f16(double x) {
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    uint16_t sign = (uint16_t)((u >> 48) & 0x8000u);
    int exp64 = (int)((u >> 52) & 0x7ffu);
    uint64_t frac = u & 0x000fffffffffffffULL;

    if (exp64 == 0x7ff) {
        return (frac != 0ULL) ? (uint16_t)(sign | 0x7e00u) : (uint16_t)(sign | 0x7c00u);
    }
    if (exp64 == 0) return sign;

    int e = exp64 - 1023;
    if (e > 15) return (uint16_t)(sign | 0x7c00u);

    if (e >= -14) {
        int eh = e + 15;
        uint32_t mant = (uint32_t)(frac >> 42);
        uint64_t rem = frac & ((1ULL << 42) - 1ULL);
        const uint64_t half = 1ULL << 41;
        if (rem > half || (rem == half && (mant & 1u) != 0u)) {
            mant++;
            if (mant == 1024u) {
                mant = 0u;
                eh++;
                if (eh >= 31) return (uint16_t)(sign | 0x7c00u);
            }
        }
        return (uint16_t)(sign | ((uint16_t)eh << 10) | (uint16_t)mant);
    }

    if (e < -25) return sign;
    uint64_t sig = (1ULL << 52) | frac;
    int sh = (-14 - e) + 42; /* 43..53 */
    uint32_t mant = (uint32_t)(sig >> sh);
    uint64_t rem = sig & ((1ULL << sh) - 1ULL);
    uint64_t half = 1ULL << (sh - 1);
    if (rem > half || (rem == half && (mant & 1u) != 0u)) {
        mant++;
        if (mant == 1024u) return (uint16_t)(sign | (1u << 10));
    }
    return (uint16_t)(sign | (uint16_t)mant);
}

/* Single-rounding fp64 -> GGML Q8_0 (32 weights -> 2B f16 scale + 32B int8). */
static void pm_quantize_row_q8_0_f64(const double *src, uint8_t *dst, int64_t n) {
    int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; b++) {
        const double *x = src + b * 32;
        uint8_t *out = dst + (size_t)b * 34u;
        double amax = 0.0;
        for (int j = 0; j < 32; j++) {
            double av = fabs(x[j]);
            if (av > amax) amax = av;
        }
        double d = amax / 127.0;
        uint16_t dh = pm_f64_to_f16(d);
        double dr = pm_f16_to_f64(dh);
        double inv = (dr > 0.0) ? (1.0 / dr) : 0.0;
        out[0] = (uint8_t)(dh & 0xffu);
        out[1] = (uint8_t)(dh >> 8);
        for (int j = 0; j < 32; j++) {
            long long q = llround(x[j] * inv);
            if (q < -127) q = -127;
            if (q > 127)  q = 127;
            out[2 + j] = (uint8_t)(int8_t)q;
        }
    }
}

/* Quantize fp64 row into any supported output GGML dtype with single rounding. */
static int pm_quantize_row_ggml_f64(uint32_t dst_type, const double *src, uint8_t *dst, int64_t n) {
    switch (dst_type) {
        case QWEN4_GGML_Q8_0:
            if ((n % 32) != 0) return -1;
            pm_quantize_row_q8_0_f64(src, dst, n);
            return 0;
        case QWEN4_GGML_BF16:
            for (int64_t i = 0; i < n; i++) {
                uint16_t b = pm_f64_to_bf16(src[i]);
                dst[i * 2 + 0] = (uint8_t)(b & 0xffu);
                dst[i * 2 + 1] = (uint8_t)(b >> 8);
            }
            return 0;
        case QWEN4_GGML_F16:
            for (int64_t i = 0; i < n; i++) {
                uint16_t h = pm_f64_to_f16(src[i]);
                dst[i * 2 + 0] = (uint8_t)(h & 0xffu);
                dst[i * 2 + 1] = (uint8_t)(h >> 8);
            }
            return 0;
        case QWEN4_GGML_F32:
            for (int64_t i = 0; i < n; i++) {
                float f = (float)src[i];
                uint32_t u = 0;
                memcpy(&u, &f, 4);
                dst[i * 4 + 0] = (uint8_t)(u & 0xffu);
                dst[i * 4 + 1] = (uint8_t)((u >> 8) & 0xffu);
                dst[i * 4 + 2] = (uint8_t)((u >> 16) & 0xffu);
                dst[i * 4 + 3] = (uint8_t)((u >> 24) & 0xffu);
            }
            return 0;
        case QWEN4_GGML_Q4_K: {
            if ((n % 256) != 0) return -1;
            float *tmp = (float *)malloc((size_t)n * sizeof(float));
            if (!tmp) return -1;
            for (int64_t i = 0; i < n; i++) tmp[i] = (float)src[i];
            int rc = qwen4_quantize_row_q4_K(tmp, dst, n);
            free(tmp);
            return rc == 0 ? 0 : -1;
        }
        default:
            return -1;
    }
}

/* ---- Surgical target admission & router guard (parity with bounded-ipo.coax & distill.coax) ---- */

static int pm_ends_with(const char *s, const char *suf) {
    size_t sl = strlen(s), fl = strlen(suf);
    return (sl >= fl && strcmp(s + (sl - fl), suf) == 0);
}

static int pm_is_router_key(const char *key) {
    if (!key) return 0;
    return pm_ends_with(key, ".gate") ||
           pm_ends_with(key, ".gate.weight") ||
           pm_ends_with(key, ".router") ||
           pm_ends_with(key, ".router.weight") ||
           pm_ends_with(key, ".ffn_gate_inp") ||
           pm_ends_with(key, ".ffn_gate_inp.weight");
}

static int pm_has_forbidden_segment(const char *key) {
    static const char *const k_forb[] = {
        "gate_proj", ".g_proj", "attn_gate", "experts", ".mlp.", "ffn_",
        "router", "vision", "audio", "mm_projector", "embed_tokens",
        "lm_head", ".mtp.", "nextn", ".ple."
    };
    for (size_t i = 0; i < sizeof(k_forb) / sizeof(k_forb[0]); i++) {
        if (strstr(key, k_forb[i]) != NULL) return 1;
    }
    return 0;
}

static int pm_is_allowed_attn_leaf(const char *key) {
    static const char *const k_allow[] = {
        ".q_proj", ".k_proj", ".v_proj", ".o_proj", ".qkv_proj",
        ".in_proj_qkv", ".out_proj", ".q_a_proj", ".q_b_proj",
        ".kv_a_proj_with_mqa", ".kv_b_proj",
        ".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight",
        ".qkv_proj.weight", ".in_proj_qkv.weight", ".out_proj.weight",
        ".q_a_proj.weight", ".q_b_proj.weight", ".kv_a_proj_with_mqa.weight", ".kv_b_proj.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight",
        ".attn_output.weight", ".attn_qkv.weight", ".ssm_out.weight"
    };
    for (size_t i = 0; i < sizeof(k_allow) / sizeof(k_allow[0]); i++) {
        if (pm_ends_with(key, k_allow[i])) return 1;
    }
    return 0;
}

/* Check whether a GGUF target + LoRA pair is admitted under bi_admit_surgical_target.
   For Qwen4 fused `blk.N.attn_qkv_gate.weight`, verify that ALL gate rows `[qkv_rows..out_dim-1]`
   have identically zero LoRA B weights so only the allowlisted `blk.N.attn_qkv.weight` slice is edited. */
static int pm_admit_gguf_lora_pair(const Qwen4GGUF *g,
                                   const Qwen4LoraPair *p,
                                   int allow_any_target,
                                   char *err,
                                   size_t err_bytes) {
    if (!p || !p->target_name[0]) {
        snprintf(err, err_bytes, "empty LoRA target name");
        return -1;
    }
    if (p->rank < 1 || p->rank > PM_MAX_RANK) {
        snprintf(err, err_bytes, "LoRA rank %d out of allowed surgical bounds [1, %d] on %s",
                 p->rank, PM_MAX_RANK, p->target_name);
        return -1;
    }
    if (pm_is_router_key(p->target_name)) {
        snprintf(err, err_bytes, "refusing to edit MoE router tensor '%s'", p->target_name);
        return -1;
    }
    if (allow_any_target) return 0;

    if (p->ndims != 2 || p->n_experts != 1) {
        snprintf(err, err_bytes, "surgical attention-only guard rejected 3D/MoE tensor '%s'", p->target_name);
        return -1;
    }

    if (pm_ends_with(p->target_name, ".attn_qkv_gate.weight")) {
        int qkv_rows = (int)(g->hp.ssm_inner_size + 2 * g->hp.ssm_group_count * g->hp.ssm_state_size);
        if (qkv_rows <= 0 || qkv_rows > p->out_dim) {
            snprintf(err, err_bytes, "invalid fused qkv/gate split (%d vs %d) on '%s'",
                     qkv_rows, p->out_dim, p->target_name);
            return -1;
        }
        for (int row = qkv_rows; row < p->out_dim; row++) {
            const float *brow = p->b_pad + (size_t)row * (size_t)p->rank_pad;
            for (int r = 0; r < p->rank; r++) {
                if (brow[r] != 0.0f) {
                    snprintf(err, err_bytes,
                             "surgical attention-only guard rejected non-zero gate row %d in '%s'",
                             row, p->target_name);
                    return -1;
                }
            }
        }
        return 0;
    }

    if (pm_has_forbidden_segment(p->target_name) || !pm_is_allowed_attn_leaf(p->target_name)) {
        snprintf(err, err_bytes, "surgical attention-only guard rejected non-allowlisted tensor '%s'",
                 p->target_name);
        return -1;
    }
    return 0;
}

static int pm_admit_st_target_key(const char *key, int rank, int allow_any_target, char *err, size_t err_bytes) {
    if (!key || !key[0]) { snprintf(err, err_bytes, "empty safetensors target key"); return -1; }
    if (rank < 1 || rank > PM_MAX_RANK) {
        snprintf(err, err_bytes, "LoRA rank %d out of [1, %d] on %s", rank, PM_MAX_RANK, key);
        return -1;
    }
    if (pm_is_router_key(key)) {
        snprintf(err, err_bytes, "refusing to edit router key '%s'", key);
        return -1;
    }
    if (allow_any_target) return 0;
    if (pm_has_forbidden_segment(key) || !pm_is_allowed_attn_leaf(key)) {
        snprintf(err, err_bytes, "surgical attention-only guard rejected safetensors key '%s'", key);
        return -1;
    }
    return 0;
}

/* ---- Little-endian helpers & buffered file write ---- */

static inline uint32_t pm_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint64_t pm_rd_u64(const uint8_t *p) {
    return (uint64_t)pm_rd_u32(p) | ((uint64_t)pm_rd_u32(p + 4) << 32);
}
static inline uint16_t pm_rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static inline float pm_rd_f32(const uint8_t *p) {
    uint32_t u = pm_rd_u32(p);
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static int pm_write_all(FILE *fp, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        size_t chunk = (len > PM_IO_CHUNK_BYTES) ? PM_IO_CHUNK_BYTES : len;
        if (fwrite(p, 1, chunk, fp) != chunk) return -1;
        p += chunk;
        len -= chunk;
    }
    return 0;
}

static int pm_write_u32(FILE *fp, uint32_t v) {
    uint8_t b[4] = {
        (uint8_t)(v & 0xffu), (uint8_t)((v >> 8) & 0xffu),
        (uint8_t)((v >> 16) & 0xffu), (uint8_t)((v >> 24) & 0xffu)
    };
    return pm_write_all(fp, b, 4);
}

static int pm_write_u64(FILE *fp, uint64_t v) {
    if (pm_write_u32(fp, (uint32_t)(v & 0xffffffffULL)) != 0) return -1;
    return pm_write_u32(fp, (uint32_t)(v >> 32));
}

static int pm_write_zeros(FILE *fp, size_t n) {
    static const uint8_t z[4096] = {0};
    while (n > 0) {
        size_t c = (n > sizeof(z)) ? sizeof(z) : n;
        if (pm_write_all(fp, z, c) != 0) return -1;
        n -= c;
    }
    return 0;
}

static uint64_t pm_align_up(uint64_t x, uint64_t align) {
    if (align <= 1) return x;
    return (x + align - 1ULL) & ~(align - 1ULL);
}

/* ---- Adapter path & PEFT adapter_config.json resolution ---- */

static int pm_is_dir(const char *path) {
    struct stat st;
    return (stat(path, &st) == 0 && S_ISDIR(st.st_mode));
}

static int pm_file_exists(const char *path) {
    struct stat st;
    return (stat(path, &st) == 0 && S_ISREG(st.st_mode));
}

/* Parse `"r"` and `"lora_alpha"` from PEFT `adapter_config.json` (if present). */
static void pm_read_peft_config_scale(const char *lora_file_path, double *out_peft_scale, int *out_found) {
    *out_peft_scale = 1.0;
    *out_found = 0;
    char cfg_path[1280];
    const char *slash = strrchr(lora_file_path, '/');
    if (slash) {
        size_t dlen = (size_t)(slash - lora_file_path);
        if (dlen + 24 >= sizeof(cfg_path)) return;
        memcpy(cfg_path, lora_file_path, dlen);
        snprintf(cfg_path + dlen, sizeof(cfg_path) - dlen, "/adapter_config.json");
    } else {
        snprintf(cfg_path, sizeof(cfg_path), "adapter_config.json");
    }
    FILE *fp = fopen(cfg_path, "rb");
    if (!fp) return;
    char buf[16384];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';

    double r_val = 0.0, alpha_val = 0.0;
    int got_r = 0, got_a = 0;
    const char *p = buf;
    while ((p = strchr(p, '"')) != NULL) {
        p++;
        const char *kstart = p;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p++;
            p++;
        }
        if (!*p) break;
        size_t klen = (size_t)(p - kstart);
        p++;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p != ':') continue;
        p++;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (!got_r && klen == 1 && kstart[0] == 'r') {
            char *ep = NULL;
            double v = strtod(p, &ep);
            if (ep != p && isfinite(v) && v > 0.0) { r_val = v; got_r = 1; }
        } else if (!got_a && klen == 10 && memcmp(kstart, "lora_alpha", 10) == 0) {
            char *ep = NULL;
            double v = strtod(p, &ep);
            if (ep != p && isfinite(v) && v > 0.0) { alpha_val = v; got_a = 1; }
        }
    }
    if (got_r && got_a) {
        *out_peft_scale = alpha_val / r_val;
        *out_found = 1;
    }
}

static int pm_resolve_lora_path(const char *input, char *out_path, size_t cap) {
    if (!input || !input[0]) return -1;
    if (pm_is_dir(input)) {
        snprintf(out_path, cap, "%s/adapter_model.safetensors", input);
        if (pm_file_exists(out_path)) return 0;
        return -1;
    }
    snprintf(out_path, cap, "%s", input);
    return pm_file_exists(out_path) ? 0 : -1;
}

/* ---- Raw GGUF v3 header scanner (captures verbatim KV slice + ordered tensor descriptors) ---- */

typedef struct {
    char     name[256];
    uint32_t ndims;
    uint64_t dims[4];
    uint32_t orig_type;
    uint64_t orig_rel_off;
    uint64_t orig_nbytes;

    /* Output plan */
    int      lora_idx;       /* >= 0 if edited by adapter->pairs[lora_idx], else -1 */
    uint32_t out_type;
    uint64_t out_rel_off;
    uint64_t out_nbytes;
    double   rel_delta;
    double   rel_delta_fp64;
    char     sha256_base[65];
    char     sha256_merged[65];
    int      hashed_untouched;
} PmGgufTensor;

typedef struct {
    uint32_t      version;
    uint64_t      n_tensors;
    uint64_t      n_kv;
    uint64_t      kv_start_off;
    uint64_t      kv_end_off;
    uint64_t      alignment;
    uint64_t      data_offset;
    PmGgufTensor *tensors;
} PmGgufSchema;

static void pm_gguf_schema_free(PmGgufSchema *s) {
    if (!s) return;
    free(s->tensors);
    memset(s, 0, sizeof(*s));
}

static int pm_gguf_skip_val(const uint8_t **pp, const uint8_t *end, uint32_t vt, int depth) {
    if (depth > 8) return -1;
    const uint8_t *p = *pp;
    switch (vt) {
        case 0: case 1: case 7: if ((size_t)(end - p) < 1) return -1; p += 1; break;
        case 2: case 3:         if ((size_t)(end - p) < 2) return -1; p += 2; break;
        case 4: case 5: case 6: if ((size_t)(end - p) < 4) return -1; p += 4; break;
        case 10: case 11: case 12: if ((size_t)(end - p) < 8) return -1; p += 8; break;
        case 8: {
            if ((size_t)(end - p) < 8) return -1;
            uint64_t len = pm_rd_u64(p); p += 8;
            if (len > (uint64_t)(end - p)) return -1;
            p += (size_t)len;
            break;
        }
        case 9: {
            if ((size_t)(end - p) < 12) return -1;
            uint32_t et = pm_rd_u32(p); p += 4;
            uint64_t cnt = pm_rd_u64(p); p += 8;
            size_t esz = 0;
            if (et == 0 || et == 1 || et == 7) esz = 1;
            else if (et == 2 || et == 3) esz = 2;
            else if (et == 4 || et == 5 || et == 6) esz = 4;
            else if (et == 10 || et == 11 || et == 12) esz = 8;
            if (esz > 0) {
                if (cnt > (uint64_t)(end - p) / esz) return -1;
                p += (size_t)(cnt * esz);
            } else {
                for (uint64_t i = 0; i < cnt; i++) {
                    if (pm_gguf_skip_val(&p, end, et, depth + 1) != 0) return -1;
                }
            }
            break;
        }
        default: return -1;
    }
    *pp = p;
    return 0;
}

static int pm_gguf_parse_schema(const uint8_t *map, size_t file_size, PmGgufSchema *out, char *err, size_t err_bytes) {
    memset(out, 0, sizeof(*out));
    if (file_size < 24) { snprintf(err, err_bytes, "truncated GGUF file"); return -1; }
    const uint8_t *p = map;
    const uint8_t *end = map + file_size;
    uint32_t magic = pm_rd_u32(p); p += 4;
    uint32_t ver   = pm_rd_u32(p); p += 4;
    uint64_t nt    = pm_rd_u64(p); p += 8;
    uint64_t nkv   = pm_rd_u64(p); p += 8;
    if (magic != PM_GGUF_MAGIC || ver != 3u || nt == 0 || nt > 100000ULL) {
        snprintf(err, err_bytes, "unsupported GGUF header (magic=0x%x ver=%u nt=%llu)",
                 magic, ver, (unsigned long long)nt);
        return -1;
    }
    out->version = ver;
    out->n_tensors = nt;
    out->n_kv = nkv;
    out->kv_start_off = 24ULL;
    out->alignment = 32ULL;

    for (uint64_t i = 0; i < nkv; i++) {
        if ((size_t)(end - p) < 8) { snprintf(err, err_bytes, "truncated GGUF KV key"); return -1; }
        uint64_t kl = pm_rd_u64(p); p += 8;
        if (kl > (uint64_t)(end - p)) { snprintf(err, err_bytes, "truncated GGUF KV key body"); return -1; }
        const char *ks = (const char *)p;
        p += (size_t)kl;
        if ((size_t)(end - p) < 4) { snprintf(err, err_bytes, "truncated GGUF KV type"); return -1; }
        uint32_t vt = pm_rd_u32(p); p += 4;
        if (kl == 17 && memcmp(ks, "general.alignment", 17) == 0) {
            uint64_t al = 32ULL;
            if (vt == 4u && (size_t)(end - p) >= 4) { al = pm_rd_u32(p); p += 4; }
            else if (vt == 10u && (size_t)(end - p) >= 8) { al = pm_rd_u64(p); p += 8; }
            else if (pm_gguf_skip_val(&p, end, vt, 0) != 0) { snprintf(err, err_bytes, "bad alignment KV"); return -1; }
            if (al == 0 || (al & (al - 1ULL)) != 0) { snprintf(err, err_bytes, "non-power-of-two alignment"); return -1; }
            out->alignment = al;
        } else {
            if (pm_gguf_skip_val(&p, end, vt, 0) != 0) { snprintf(err, err_bytes, "corrupt GGUF KV value"); return -1; }
        }
    }
    out->kv_end_off = (uint64_t)(p - map);

    out->tensors = (PmGgufTensor *)calloc((size_t)nt, sizeof(PmGgufTensor));
    if (!out->tensors) { snprintf(err, err_bytes, "out of memory"); return -1; }

    for (uint64_t i = 0; i < nt; i++) {
        PmGgufTensor *t = &out->tensors[i];
        t->lora_idx = -1;
        if ((size_t)(end - p) < 8) { pm_gguf_schema_free(out); snprintf(err, err_bytes, "truncated tensor name len"); return -1; }
        uint64_t nl = pm_rd_u64(p); p += 8;
        if (nl == 0 || nl >= sizeof(t->name) || nl > (uint64_t)(end - p)) {
            pm_gguf_schema_free(out); snprintf(err, err_bytes, "invalid tensor name len"); return -1;
        }
        memcpy(t->name, p, (size_t)nl);
        t->name[nl] = '\0';
        p += (size_t)nl;
        if ((size_t)(end - p) < 4) { pm_gguf_schema_free(out); snprintf(err, err_bytes, "truncated ndims"); return -1; }
        t->ndims = pm_rd_u32(p); p += 4;
        if (t->ndims == 0 || t->ndims > 4 || (size_t)(end - p) < (size_t)t->ndims * 8u + 12u) {
            pm_gguf_schema_free(out); snprintf(err, err_bytes, "invalid ndims on %s", t->name); return -1;
        }
        t->dims[0] = t->dims[1] = t->dims[2] = t->dims[3] = 1ULL;
        for (uint32_t d = 0; d < t->ndims; d++) { t->dims[d] = pm_rd_u64(p); p += 8; }
        t->orig_type    = pm_rd_u32(p); p += 4;
        t->orig_rel_off = pm_rd_u64(p); p += 8;
        t->orig_nbytes  = qwen4_type_tensor_bytes(t->orig_type, t->ndims, t->dims);
        if (t->orig_nbytes == 0) {
            pm_gguf_schema_free(out); snprintf(err, err_bytes, "unsupported tensor dtype %u on %s", t->orig_type, t->name); return -1;
        }
    }

    uint64_t hdr_end = (uint64_t)(p - map);
    out->data_offset = pm_align_up(hdr_end, out->alignment);
    if (out->data_offset > (uint64_t)file_size) {
        pm_gguf_schema_free(out); snprintf(err, err_bytes, "GGUF truncated before tensor data"); return -1;
    }
    for (uint64_t i = 0; i < nt; i++) {
        PmGgufTensor *t = &out->tensors[i];
        if (t->orig_rel_off > (uint64_t)file_size - out->data_offset ||
            t->orig_nbytes > (uint64_t)file_size - out->data_offset - t->orig_rel_off) {
            pm_gguf_schema_free(out);
            snprintf(err, err_bytes, "tensor %s extends past EOF", t->name);
            return -1;
        }
    }
    return 0;
}

/* ---- Multi-threaded fp64 single-rounding attention tensor merge ---- */

typedef struct {
    const uint8_t *base_bytes;
    uint32_t       orig_type;
    uint32_t       out_type;
    int            in_dim;
    int            out_dim;
    int            rank;
    int            rank_pad;
    const float   *a_pad;
    const float   *b_pad;
    double         scale_d;
    uint64_t       orig_row_bytes;
    uint64_t       out_row_bytes;
    uint8_t       *out_buf;

    int            row_start;
    int            row_end;
    double         base_norm_sq;
    double         diff_quant_sq;
    double         diff_fp64_sq;
    int            failed;
} PmGgufRowJob;

static void *pm_gguf_row_worker(void *arg) {
    PmGgufRowJob *j = (PmGgufRowJob *)arg;
    const int cols = j->in_dim;
    const int rank = j->rank;
    float *base_f32 = (float *)malloc((size_t)cols * sizeof(float));
    float *quant_f32 = (float *)malloc((size_t)cols * sizeof(float));
    double *acc_f64 = (double *)malloc((size_t)cols * sizeof(double));
    if (!base_f32 || !quant_f32 || !acc_f64) {
        free(base_f32); free(quant_f32); free(acc_f64);
        j->failed = 1;
        return NULL;
    }

    double base_sq = 0.0, dq_sq = 0.0, df_sq = 0.0;
    for (int row = j->row_start; row < j->row_end; row++) {
        const uint8_t *src_row = j->base_bytes + (uint64_t)row * j->orig_row_bytes;
        uint8_t *dst_row = j->out_buf + (uint64_t)row * j->out_row_bytes;
        if (qwen4_dequant_row_f32(j->orig_type, src_row, base_f32, cols) != 0) {
            j->failed = 1;
            break;
        }
        const float *brow = j->b_pad + (size_t)row * (size_t)j->rank_pad;
        int row_has_delta = 0;
        for (int r = 0; r < rank; r++) {
            if (brow[r] != 0.0f) { row_has_delta = 1; break; }
        }
        for (int c = 0; c < cols; c++) {
            double bval = (double)base_f32[c];
            acc_f64[c] = bval;
            base_sq += bval * bval;
        }
        if (row_has_delta) {
            for (int r = 0; r < rank; r++) {
                double br = j->scale_d * (double)brow[r];
                if (br == 0.0) continue;
                const float *arow = j->a_pad + (size_t)r * (size_t)cols;
                for (int c = 0; c < cols; c++) {
                    acc_f64[c] += br * (double)arow[c];
                }
            }
            for (int c = 0; c < cols; c++) {
                double df = acc_f64[c] - (double)base_f32[c];
                df_sq += df * df;
            }
        }
        if (pm_quantize_row_ggml_f64(j->out_type, acc_f64, dst_row, cols) != 0) {
            j->failed = 1;
            break;
        }
        if (qwen4_dequant_row_f32(j->out_type, dst_row, quant_f32, cols) != 0) {
            j->failed = 1;
            break;
        }
        for (int c = 0; c < cols; c++) {
            double dq = (double)quant_f32[c] - (double)base_f32[c];
            dq_sq += dq * dq;
        }
    }

    j->base_norm_sq = base_sq;
    j->diff_quant_sq = dq_sq;
    j->diff_fp64_sq = df_sq;
    free(base_f32);
    free(quant_f32);
    free(acc_f64);
    return NULL;
}

static int pm_merge_one_gguf_tensor(const uint8_t *base_bytes,
                                    const PmGgufTensor *t,
                                    const Qwen4LoraPair *p,
                                    double scale_d,
                                    int n_threads,
                                    uint8_t **out_buf_ptr,
                                    double *out_rel_delta,
                                    double *out_rel_delta_fp64,
                                    char *err,
                                    size_t err_bytes) {
    uint64_t orig_rb = qwen4_type_row_bytes(t->orig_type, (uint64_t)p->in_dim);
    uint64_t out_rb  = qwen4_type_row_bytes(t->out_type, (uint64_t)p->in_dim);
    if (orig_rb == 0 || out_rb == 0 || out_rb * (uint64_t)p->out_dim != t->out_nbytes) {
        snprintf(err, err_bytes, "row byte layout mismatch on %s", t->name);
        return -1;
    }
    uint8_t *out_buf = (uint8_t *)malloc((size_t)t->out_nbytes);
    if (!out_buf) { snprintf(err, err_bytes, "out of memory (%llu B) on %s", (unsigned long long)t->out_nbytes, t->name); return -1; }

    int nt = n_threads;
    if (nt < 1) nt = 1;
    if (nt > 16) nt = 16;
    if (nt > p->out_dim) nt = p->out_dim;

    PmGgufRowJob jobs[16];
    pthread_t tids[16];
    for (int i = 0; i < nt; i++) {
        memset(&jobs[i], 0, sizeof(jobs[i]));
        jobs[i].base_bytes = base_bytes;
        jobs[i].orig_type = t->orig_type;
        jobs[i].out_type = t->out_type;
        jobs[i].in_dim = p->in_dim;
        jobs[i].out_dim = p->out_dim;
        jobs[i].rank = p->rank;
        jobs[i].rank_pad = p->rank_pad;
        jobs[i].a_pad = p->a_pad;
        jobs[i].b_pad = p->b_pad;
        jobs[i].scale_d = scale_d;
        jobs[i].orig_row_bytes = orig_rb;
        jobs[i].out_row_bytes = out_rb;
        jobs[i].out_buf = out_buf;
        jobs[i].row_start = (p->out_dim * i) / nt;
        jobs[i].row_end   = (p->out_dim * (i + 1)) / nt;
    }
    if (nt == 1) {
        pm_gguf_row_worker(&jobs[0]);
    } else {
        for (int i = 0; i < nt; i++) pthread_create(&tids[i], NULL, pm_gguf_row_worker, &jobs[i]);
        for (int i = 0; i < nt; i++) pthread_join(tids[i], NULL);
    }

    double base_sq = 0.0, dq_sq = 0.0, df_sq = 0.0;
    for (int i = 0; i < nt; i++) {
        if (jobs[i].failed) {
            free(out_buf);
            snprintf(err, err_bytes, "dequant/quant worker failed on %s", t->name);
            return -1;
        }
        base_sq += jobs[i].base_norm_sq;
        dq_sq += jobs[i].diff_quant_sq;
        df_sq += jobs[i].diff_fp64_sq;
    }

    double base_norm = sqrt(base_sq);
    if (base_norm < 1e-12) base_norm = 1e-12;
    *out_rel_delta      = sqrt(dq_sq) / base_norm;
    *out_rel_delta_fp64 = sqrt(df_sq) / base_norm;
    *out_buf_ptr = out_buf;
    return 0;
}

/* ---- JSON string escaping helper ---- */

static void pm_write_json_str(FILE *fp, const char *s) {
    fputc('"', fp);
    for (const char *p = s; p && *p; p++) {
        if (*p == '"' || *p == '\\') { fputc('\\', fp); fputc(*p, fp); }
        else if (*p == '\n') fputs("\\n", fp);
        else if (*p == '\r') fputs("\\r", fp);
        else if (*p == '\t') fputs("\\t", fp);
        else fputc(*p, fp);
    }
    fputc('"', fp);
}

/* ---- Public options & summary structs ---- */

typedef struct {
    const char *base_path;
    const char *lora_path;
    const char *output_path;
    const char *manifest_path;
    double      mult;
    double      max_rel_delta;
    uint32_t    edited_dtype;        /* default QWEN4_GGML_Q8_0 when protect_edited */
    int         protect_edited;      /* default 1 */
    int         dry_run;             /* default 0 */
    int         fast_dry_run;        /* skip hashing untouched payload in dry-run */
    int         allow_any_target;    /* default 0 (strict attention-only surgical guard) */
    int         threads;             /* default 4 */
    int         verbose;             /* default 1 */
} PmMergeOpts;

typedef struct {
    int      n_total;
    int      n_edited;
    int      n_untouched;
    int      n_untouched_hashed;
    int      untouched_all_identical;
    double   mean_rel_delta;
    double   max_rel_delta;
    double   mean_rel_delta_fp64;
    double   max_rel_delta_fp64;
    uint64_t base_bytes;
    uint64_t out_bytes;
} PmMergeSummary;

/* ---- GGUF v3 Protected Attention-Only Merge & Patcher ---- */

static int pm_merge_gguf(const PmMergeOpts *opts, PmMergeSummary *summary, char *err, size_t err_bytes) {
    memset(summary, 0, sizeof(*summary));
    if (!opts || !opts->base_path || !opts->lora_path) {
        snprintf(err, err_bytes, "missing --base or --lora path");
        return -1;
    }
    if (!opts->dry_run && (!opts->output_path || !opts->output_path[0])) {
        snprintf(err, err_bytes, "missing --output path (or pass --dry-run)");
        return -1;
    }

    char lora_file[1280];
    if (pm_resolve_lora_path(opts->lora_path, lora_file, sizeof(lora_file)) != 0) {
        snprintf(err, err_bytes, "cannot find LoRA adapter file at '%s'", opts->lora_path);
        return -1;
    }

    Qwen4GGUF g;
    Qwen4OpenOpts oopts;
    memset(&oopts, 0, sizeof(oopts));
    oopts.path = opts->base_path;
    oopts.header_only = 0;
    oopts.repack_lm_head = -1;
    if (qwen4_gguf_open_ex(&oopts, &g, err, err_bytes) != QWEN4_ADMIT_OK) {
        return -1;
    }
    if (g.n_shards != 1) {
        qwen4_gguf_close(&g);
        snprintf(err, err_bytes, "multi-shard GGUF patching not yet supported (found %d shards)", g.n_shards);
        return -1;
    }

    double peft_scale = 1.0;
    int has_peft_cfg = 0;
    int is_gguf_lora = 0;
    {
        FILE *lfp = fopen(lora_file, "rb");
        uint8_t mg[4] = {0};
        if (lfp && fread(mg, 1, 4, lfp) == 4 && pm_rd_u32(mg) == PM_GGUF_MAGIC) is_gguf_lora = 1;
        if (lfp) fclose(lfp);
    }
    if (!is_gguf_lora) {
        pm_read_peft_config_scale(lora_file, &peft_scale, &has_peft_cfg);
    }

    /* Load LoRA with user_scale=1.0f so we apply mult * peft_scale in exact fp64! */
    Qwen4LoraAdapter lora;
    if (qwen4_lora_load_file(lora_file, 1.0f, &g, &lora, err, err_bytes) != 0) {
        qwen4_gguf_close(&g);
        return -1;
    }
    double scale_d = opts->mult * (is_gguf_lora ? 1.0 : peft_scale);

    /* Validate EVERY LoRA pair against #authority surgical attention-only guard BEFORE touching disk! */
    for (int i = 0; i < lora.n_pairs; i++) {
        if (pm_admit_gguf_lora_pair(&g, &lora.pairs[i], opts->allow_any_target, err, err_bytes) != 0) {
            qwen4_lora_free(&lora);
            qwen4_gguf_close(&g);
            return -1;
        }
    }

    /* Parse raw GGUF v3 schema of shards[0] to copy KV verbatim and preserve exact tensor ordering. */
    const uint8_t *base_map = g.shards[0].map;
    size_t base_size = g.shards[0].file_size;
    summary->base_bytes = (uint64_t)base_size;

    PmGgufSchema schema;
    if (pm_gguf_parse_schema(base_map, base_size, &schema, err, err_bytes) != 0) {
        qwen4_lora_free(&lora);
        qwen4_gguf_close(&g);
        return -1;
    }

    /* Bind each LoRA pair to its exact GGUF tensor descriptor. */
    int matched = 0;
    for (int li = 0; li < lora.n_pairs; li++) {
        int found = -1;
        for (uint64_t ti = 0; ti < schema.n_tensors; ti++) {
            if (strcmp(schema.tensors[ti].name, lora.pairs[li].target_name) == 0) {
                found = (int)ti;
                break;
            }
        }
        if (found < 0) {
            snprintf(err, err_bytes, "LoRA target '%s' missing from GGUF tensor table", lora.pairs[li].target_name);
            pm_gguf_schema_free(&schema);
            qwen4_lora_free(&lora);
            qwen4_gguf_close(&g);
            return -1;
        }
        schema.tensors[found].lora_idx = li;
        matched++;
    }

    /* Compute output tensor dtypes, byte sizes, and aligned relative offsets. */
    uint64_t cur_rel = 0;
    for (uint64_t ti = 0; ti < schema.n_tensors; ti++) {
        PmGgufTensor *t = &schema.tensors[ti];
        if (t->lora_idx >= 0) {
            if (opts->protect_edited) {
                t->out_type = opts->edited_dtype;
            } else {
                t->out_type = t->orig_type;
            }
            t->out_nbytes = qwen4_type_tensor_bytes(t->out_type, t->ndims, t->dims);
            if (t->out_nbytes == 0) {
                snprintf(err, err_bytes, "unsupported output dtype %u on %s", t->out_type, t->name);
                pm_gguf_schema_free(&schema);
                qwen4_lora_free(&lora);
                qwen4_gguf_close(&g);
                return -1;
            }
        } else {
            t->out_type = t->orig_type;
            t->out_nbytes = t->orig_nbytes;
        }
        cur_rel = pm_align_up(cur_rel, schema.alignment);
        t->out_rel_off = cur_rel;
        cur_rel += t->out_nbytes;
    }

    /* Compute output header size & data offset. */
    uint64_t out_hdr_end = schema.kv_end_off;
    for (uint64_t ti = 0; ti < schema.n_tensors; ti++) {
        const PmGgufTensor *t = &schema.tensors[ti];
        out_hdr_end += 8ULL + (uint64_t)strlen(t->name) + 4ULL + (uint64_t)t->ndims * 8ULL + 4ULL + 8ULL;
    }
    uint64_t out_data_off = pm_align_up(out_hdr_end, schema.alignment);
    summary->out_bytes = out_data_off + cur_rel;

    FILE *out_fp = NULL;
    char partial_path[1280] = {0};
    if (!opts->dry_run) {
        snprintf(partial_path, sizeof(partial_path), "%s.partial", opts->output_path);
        out_fp = fopen(partial_path, "wb");
        if (!out_fp) {
            snprintf(err, err_bytes, "failed to open '%s' for writing: %s", partial_path, strerror(errno));
            pm_gguf_schema_free(&schema);
            qwen4_lora_free(&lora);
            qwen4_gguf_close(&g);
            return -1;
        }
        /* Write GGUF v3 header + verbatim KV metadata section. */
        int werr = 0;
        werr |= pm_write_u32(out_fp, PM_GGUF_MAGIC);
        werr |= pm_write_u32(out_fp, schema.version);
        werr |= pm_write_u64(out_fp, schema.n_tensors);
        werr |= pm_write_u64(out_fp, schema.n_kv);
        werr |= pm_write_all(out_fp, base_map + schema.kv_start_off, (size_t)(schema.kv_end_off - schema.kv_start_off));
        for (uint64_t ti = 0; ti < schema.n_tensors && !werr; ti++) {
            const PmGgufTensor *t = &schema.tensors[ti];
            uint64_t nl = (uint64_t)strlen(t->name);
            werr |= pm_write_u64(out_fp, nl);
            werr |= pm_write_all(out_fp, t->name, (size_t)nl);
            werr |= pm_write_u32(out_fp, t->ndims);
            for (uint32_t d = 0; d < t->ndims; d++) werr |= pm_write_u64(out_fp, t->dims[d]);
            werr |= pm_write_u32(out_fp, t->out_type);
            werr |= pm_write_u64(out_fp, t->out_rel_off);
        }
        werr |= pm_write_zeros(out_fp, (size_t)(out_data_off - out_hdr_end));
        if (werr) {
            fclose(out_fp);
            unlink(partial_path);
            snprintf(err, err_bytes, "write error emitting GGUF header");
            pm_gguf_schema_free(&schema);
            qwen4_lora_free(&lora);
            qwen4_gguf_close(&g);
            return -1;
        }
    }

    /* Stream all tensors: verbatim byte-for-byte copy for untouched, fp64 single-rounding merge for edited. */
    uint64_t written_rel = 0;
    double sum_rel = 0.0, max_rel = 0.0;
    double sum_rel_f64 = 0.0, max_rel_f64 = 0.0;
    int untouched_all_ok = 1;
    int n_edited = 0, n_untouched = 0, n_untouched_hashed = 0;

    for (uint64_t ti = 0; ti < schema.n_tensors; ti++) {
        PmGgufTensor *t = &schema.tensors[ti];
        const uint8_t *src_ptr = base_map + schema.data_offset + t->orig_rel_off;

        if (!opts->dry_run && t->out_rel_off > written_rel) {
            if (pm_write_zeros(out_fp, (size_t)(t->out_rel_off - written_rel)) != 0) {
                fclose(out_fp); unlink(partial_path);
                snprintf(err, err_bytes, "write error padding before %s", t->name);
                pm_gguf_schema_free(&schema); qwen4_lora_free(&lora); qwen4_gguf_close(&g);
                return -1;
            }
            written_rel = t->out_rel_off;
        }

        if (t->lora_idx >= 0) {
            const Qwen4LoraPair *p = &lora.pairs[t->lora_idx];
            pm_sha256_bytes_hex(src_ptr, (size_t)t->orig_nbytes, t->sha256_base);

            uint8_t *merged_buf = NULL;
            if (pm_merge_one_gguf_tensor(src_ptr, t, p, scale_d, opts->threads,
                                         &merged_buf, &t->rel_delta, &t->rel_delta_fp64,
                                         err, err_bytes) != 0) {
                if (out_fp) { fclose(out_fp); unlink(partial_path); }
                pm_gguf_schema_free(&schema); qwen4_lora_free(&lora); qwen4_gguf_close(&g);
                return -1;
            }
            if (opts->max_rel_delta > 0.0 && t->rel_delta_fp64 > opts->max_rel_delta) {
                free(merged_buf);
                if (out_fp) { fclose(out_fp); unlink(partial_path); }
                snprintf(err, err_bytes,
                         "surgical delta guard rejected %s: rel_delta_fp64=%.6f > limit %.6f",
                         t->name, t->rel_delta_fp64, opts->max_rel_delta);
                pm_gguf_schema_free(&schema); qwen4_lora_free(&lora); qwen4_gguf_close(&g);
                return -1;
            }
            pm_sha256_bytes_hex(merged_buf, (size_t)t->out_nbytes, t->sha256_merged);

            if (!opts->dry_run) {
                if (pm_write_all(out_fp, merged_buf, (size_t)t->out_nbytes) != 0) {
                    free(merged_buf);
                    fclose(out_fp); unlink(partial_path);
                    snprintf(err, err_bytes, "write error on edited tensor %s", t->name);
                    pm_gguf_schema_free(&schema); qwen4_lora_free(&lora); qwen4_gguf_close(&g);
                    return -1;
                }
                written_rel += t->out_nbytes;
            }
            free(merged_buf);
            sum_rel += t->rel_delta;
            if (t->rel_delta > max_rel) max_rel = t->rel_delta;
            sum_rel_f64 += t->rel_delta_fp64;
            if (t->rel_delta_fp64 > max_rel_f64) max_rel_f64 = t->rel_delta_fp64;
            n_edited++;
        } else {
            /* Untouched tensor: verbatim byte-for-byte copy + SHA-256 parity digest! */
            int do_hash = (!opts->dry_run) || (!opts->fast_dry_run);
            if (!opts->dry_run) {
                PmSha256 sha_src, sha_dst;
                pm_sha256_init(&sha_src);
                pm_sha256_init(&sha_dst);
                uint64_t rem = t->orig_nbytes;
                const uint8_t *cur = src_ptr;
                while (rem > 0) {
                    size_t c = (rem > PM_IO_CHUNK_BYTES) ? PM_IO_CHUNK_BYTES : (size_t)rem;
                    pm_sha256_update(&sha_src, cur, c);
                    if (pm_write_all(out_fp, cur, c) != 0) {
                        fclose(out_fp); unlink(partial_path);
                        snprintf(err, err_bytes, "write error on untouched tensor %s", t->name);
                        pm_gguf_schema_free(&schema); qwen4_lora_free(&lora); qwen4_gguf_close(&g);
                        return -1;
                    }
                    pm_sha256_update(&sha_dst, cur, c);
                    cur += c;
                    rem -= (uint64_t)c;
                }
                pm_sha256_final_hex(&sha_src, t->sha256_base);
                pm_sha256_final_hex(&sha_dst, t->sha256_merged);
                t->hashed_untouched = 1;
                n_untouched_hashed++;
                if (strcmp(t->sha256_base, t->sha256_merged) != 0) untouched_all_ok = 0;
                written_rel += t->orig_nbytes;
            } else if (do_hash) {
                pm_sha256_bytes_hex(src_ptr, (size_t)t->orig_nbytes, t->sha256_base);
                memcpy(t->sha256_merged, t->sha256_base, 65);
                t->hashed_untouched = 1;
                n_untouched_hashed++;
            }
            n_untouched++;
        }
    }

    if (out_fp) {
        if (fflush(out_fp) != 0 || fclose(out_fp) != 0) {
            unlink(partial_path);
            snprintf(err, err_bytes, "failed flushing output GGUF");
            pm_gguf_schema_free(&schema); qwen4_lora_free(&lora); qwen4_gguf_close(&g);
            return -1;
        }
        if (rename(partial_path, opts->output_path) != 0) {
            unlink(partial_path);
            snprintf(err, err_bytes, "failed renaming %s -> %s: %s",
                     partial_path, opts->output_path, strerror(errno));
            pm_gguf_schema_free(&schema); qwen4_lora_free(&lora); qwen4_gguf_close(&g);
            return -1;
        }
    }

    summary->n_total = (int)schema.n_tensors;
    summary->n_edited = n_edited;
    summary->n_untouched = n_untouched;
    summary->n_untouched_hashed = n_untouched_hashed;
    summary->untouched_all_identical = untouched_all_ok;
    summary->mean_rel_delta = (n_edited > 0) ? (sum_rel / (double)n_edited) : 0.0;
    summary->max_rel_delta = max_rel;
    summary->mean_rel_delta_fp64 = (n_edited > 0) ? (sum_rel_f64 / (double)n_edited) : 0.0;
    summary->max_rel_delta_fp64 = max_rel_f64;

    /* Emit merge_manifest.json if requested (or default next to output). */
    char default_manifest[1280] = {0};
    const char *mpath = opts->manifest_path;
    if (!mpath && opts->output_path && opts->output_path[0]) {
        snprintf(default_manifest, sizeof(default_manifest), "%s.manifest.json", opts->output_path);
        mpath = default_manifest;
    }
    if (mpath && mpath[0]) {
        FILE *mfp = fopen(mpath, "wb");
        if (!mfp) {
            snprintf(err, err_bytes, "failed to open manifest '%s': %s", mpath, strerror(errno));
            pm_gguf_schema_free(&schema); qwen4_lora_free(&lora); qwen4_gguf_close(&g);
            return -1;
        }
        fprintf(mfp, "{\n");
        fprintf(mfp, "  \"format\": \"gguf_v3\",\n");
        fprintf(mfp, "  \"base_path\": "); pm_write_json_str(mfp, opts->base_path); fprintf(mfp, ",\n");
        fprintf(mfp, "  \"lora_path\": "); pm_write_json_str(mfp, lora_file); fprintf(mfp, ",\n");
        fprintf(mfp, "  \"output_path\": "); pm_write_json_str(mfp, opts->output_path ? opts->output_path : ""); fprintf(mfp, ",\n");
        fprintf(mfp, "  \"dry_run\": %s,\n", opts->dry_run ? "true" : "false");
        fprintf(mfp, "  \"protect_edited\": %s,\n", opts->protect_edited ? "true" : "false");
        fprintf(mfp, "  \"edited_dtype\": \"%s\",\n", qwen4_type_name(opts->edited_dtype));
        fprintf(mfp, "  \"mult\": %.12g,\n", opts->mult);
        fprintf(mfp, "  \"peft_scale\": %.12g,\n", is_gguf_lora ? 1.0 : peft_scale);
        fprintf(mfp, "  \"n_total_tensors\": %d,\n", summary->n_total);
        fprintf(mfp, "  \"n_edited\": %d,\n", summary->n_edited);
        fprintf(mfp, "  \"n_untouched\": %d,\n", summary->n_untouched);
        fprintf(mfp, "  \"n_untouched_verified_identical\": %d,\n", summary->n_untouched_hashed);
        fprintf(mfp, "  \"untouched_all_byte_identical\": %s,\n", untouched_all_ok ? "true" : "false");
        fprintf(mfp, "  \"base_bytes\": %llu,\n", (unsigned long long)summary->base_bytes);
        fprintf(mfp, "  \"output_bytes\": %llu,\n", (unsigned long long)summary->out_bytes);
        fprintf(mfp, "  \"mean_rel_delta\": %.9f,\n", summary->mean_rel_delta);
        fprintf(mfp, "  \"max_rel_delta\": %.9f,\n", summary->max_rel_delta);
        fprintf(mfp, "  \"mean_rel_delta_fp64\": %.9f,\n", summary->mean_rel_delta_fp64);
        fprintf(mfp, "  \"max_rel_delta_fp64\": %.9f,\n", summary->max_rel_delta_fp64);

        fprintf(mfp, "  \"edited_tensors\": [\n");
        int first = 1;
        for (uint64_t ti = 0; ti < schema.n_tensors; ti++) {
            const PmGgufTensor *t = &schema.tensors[ti];
            if (t->lora_idx < 0) continue;
            const Qwen4LoraPair *p = &lora.pairs[t->lora_idx];
            if (!first) fprintf(mfp, ",\n");
            first = 0;
            fprintf(mfp, "    {\"name\": "); pm_write_json_str(mfp, t->name);
            fprintf(mfp, ", \"orig_type\": \"%s\", \"new_type\": \"%s\", \"shape\": [%llu, %llu], \"rank\": %d, "
                         "\"rel_delta\": %.9f, \"rel_delta_fp64\": %.9f, "
                         "\"sha256_base\": \"%s\", \"sha256_merged\": \"%s\"}",
                    qwen4_type_name(t->orig_type), qwen4_type_name(t->out_type),
                    (unsigned long long)t->dims[1], (unsigned long long)t->dims[0], p->rank,
                    t->rel_delta, t->rel_delta_fp64, t->sha256_base, t->sha256_merged);
        }
        fprintf(mfp, "\n  ],\n");

        fprintf(mfp, "  \"untouched_tensors\": [\n");
        first = 1;
        for (uint64_t ti = 0; ti < schema.n_tensors; ti++) {
            const PmGgufTensor *t = &schema.tensors[ti];
            if (t->lora_idx >= 0) continue;
            if (!first) fprintf(mfp, ",\n");
            first = 0;
            fprintf(mfp, "    {\"name\": "); pm_write_json_str(mfp, t->name);
            fprintf(mfp, ", \"type\": \"%s\", \"nbytes\": %llu, \"byte_identical\": %s",
                    qwen4_type_name(t->orig_type), (unsigned long long)t->orig_nbytes,
                    (t->hashed_untouched && strcmp(t->sha256_base, t->sha256_merged) == 0) ? "true" :
                    (!t->hashed_untouched ? "true" : "false"));
            if (t->hashed_untouched) {
                fprintf(mfp, ", \"sha256_base\": \"%s\", \"sha256_merged\": \"%s\"}",
                        t->sha256_base, t->sha256_merged);
            } else {
                fprintf(mfp, ", \"sha256_skipped_fast_dry_run\": true}");
            }
        }
        fprintf(mfp, "\n  ]\n}\n");
        fclose(mfp);
    }

    if (opts->verbose) {
        printf("psionic-lora-merge [gguf_v3%s]: matched=%d edited=%d untouched=%d (verified=%d, byte_identical=%s) "
               "dtype=%s mean_rel_delta=%.6f max_rel_delta=%.6f (fp64: mean=%.6f max=%.6f)\n",
               opts->dry_run ? " DRY-RUN" : "",
               matched, summary->n_edited, summary->n_untouched, summary->n_untouched_hashed,
               summary->untouched_all_identical ? "true" : "false",
               qwen4_type_name(opts->protect_edited ? opts->edited_dtype : QWEN4_GGML_Q4_K),
               summary->mean_rel_delta, summary->max_rel_delta,
               summary->mean_rel_delta_fp64, summary->max_rel_delta_fp64);
    }

    pm_gguf_schema_free(&schema);
    qwen4_lora_free(&lora);
    qwen4_gguf_close(&g);
    return 0;
}

/* ---- Safetensors parser, single-rounding fp64 --onto patcher, & differential base scanner ---- */

typedef struct {
    char     name[256];
    char     dtype[16];
    int      ndims;
    int64_t  shape[4];
    uint64_t off0;
    uint64_t off1;
} PmStTensor;

typedef struct {
    uint8_t    *map;
    size_t      file_size;
    uint64_t    data_base;
    char       *meta_json;   /* raw JSON value of __metadata__ if present, else NULL */
    PmStTensor *tensors;     /* sorted in ascending data_offsets[0] (exact stored_order!) */
    int         n_tensors;
} PmStFile;

static void pm_st_close(PmStFile *sf) {
    if (!sf) return;
    if (sf->map && sf->file_size > 0) munmap(sf->map, sf->file_size);
    free(sf->meta_json);
    free(sf->tensors);
    memset(sf, 0, sizeof(*sf));
}

static const char *pm_j_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *pm_j_str(const char *p, const char *end, char *dst, size_t cap) {
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t w = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\') {
            if (p >= end) return NULL;
            c = *p++;
        }
        if (w + 1 < cap) dst[w++] = c;
    }
    if (p >= end || *p != '"') return NULL;
    if (cap > 0) dst[w] = '\0';
    return p + 1;
}

static const char *pm_j_skip(const char *p, const char *end, int depth) {
    if (depth > 32) return NULL;
    p = pm_j_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') { char d[4]; return pm_j_str(p, end, d, sizeof(d)); }
    if (*p == '{' || *p == '[') {
        char cl = (*p == '{') ? '}' : ']';
        p++;
        for (;;) {
            p = pm_j_ws(p, end);
            if (p >= end) return NULL;
            if (*p == cl) return p + 1;
            if (cl == '}') {
                char d[4];
                p = pm_j_str(p, end, d, sizeof(d));
                if (!p) return NULL;
                p = pm_j_ws(p, end);
                if (p >= end || *p != ':') return NULL;
                p++;
            }
            p = pm_j_skip(p, end, depth + 1);
            if (!p) return NULL;
            p = pm_j_ws(p, end);
            if (p < end && *p == ',') p++;
        }
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static int pm_st_cmp_off(const void *a, const void *b) {
    const PmStTensor *ta = (const PmStTensor *)a;
    const PmStTensor *tb = (const PmStTensor *)b;
    if (ta->off0 < tb->off0) return -1;
    if (ta->off0 > tb->off0) return 1;
    return strcmp(ta->name, tb->name);
}

static int pm_st_dtype_bytes(const char *dt) {
    if (strcmp(dt, "BOOL") == 0 || strcmp(dt, "U8") == 0 || strcmp(dt, "I8") == 0 ||
        strcmp(dt, "F8_E4M3") == 0 || strcmp(dt, "F8_E5M2") == 0) return 1;
    if (strcmp(dt, "U16") == 0 || strcmp(dt, "I16") == 0 ||
        strcmp(dt, "F16") == 0 || strcmp(dt, "BF16") == 0) return 2;
    if (strcmp(dt, "U32") == 0 || strcmp(dt, "I32") == 0 || strcmp(dt, "F32") == 0) return 4;
    if (strcmp(dt, "U64") == 0 || strcmp(dt, "I64") == 0 || strcmp(dt, "F64") == 0) return 8;
    return 0;
}

static int pm_st_open(const char *path, PmStFile *out, char *err, size_t err_bytes) {
    memset(out, 0, sizeof(*out));
    int fd = open(path, O_RDONLY);
    if (fd < 0) { snprintf(err, err_bytes, "open '%s': %s", path, strerror(errno)); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 10) {
        close(fd);
        snprintf(err, err_bytes, "invalid safetensors file '%s'", path);
        return -1;
    }
    size_t fsz = (size_t)st.st_size;
    void *mp = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mp == MAP_FAILED) { snprintf(err, err_bytes, "mmap '%s': %s", path, strerror(errno)); return -1; }
    out->map = (uint8_t *)mp;
    out->file_size = fsz;

    uint64_t hdr_len = pm_rd_u64(out->map);
    if (hdr_len < 2 || hdr_len > (64ULL << 20) || 8ULL + hdr_len > (uint64_t)fsz) {
        pm_st_close(out);
        snprintf(err, err_bytes, "invalid safetensors header len in '%s'", path);
        return -1;
    }
    out->data_base = 8ULL + hdr_len;
    uint64_t data_avail = (uint64_t)fsz - out->data_base;

    const char *p = (const char *)(out->map + 8);
    const char *end = p + (size_t)hdr_len;
    p = pm_j_ws(p, end);
    if (p >= end || *p != '{') { pm_st_close(out); snprintf(err, err_bytes, "safetensors header not JSON object"); return -1; }
    p++;

    int cap = 64;
    out->tensors = (PmStTensor *)calloc((size_t)cap, sizeof(PmStTensor));
    if (!out->tensors) { pm_st_close(out); snprintf(err, err_bytes, "out of memory"); return -1; }

    for (;;) {
        p = pm_j_ws(p, end);
        if (p >= end) { pm_st_close(out); snprintf(err, err_bytes, "unterminated safetensors header"); return -1; }
        if (*p == '}') break;
        char tkey[256];
        p = pm_j_str(p, end, tkey, sizeof(tkey));
        if (!p) { pm_st_close(out); snprintf(err, err_bytes, "malformed key in safetensors header"); return -1; }
        p = pm_j_ws(p, end);
        if (p >= end || *p != ':') { pm_st_close(out); snprintf(err, err_bytes, "expected ':'"); return -1; }
        p = pm_j_ws(p + 1, end);

        if (strcmp(tkey, "__metadata__") == 0) {
            const char *mstart = p;
            p = pm_j_skip(p, end, 1);
            if (!p) { pm_st_close(out); snprintf(err, err_bytes, "malformed __metadata__"); return -1; }
            size_t mlen = (size_t)(p - mstart);
            out->meta_json = (char *)malloc(mlen + 1);
            if (out->meta_json) { memcpy(out->meta_json, mstart, mlen); out->meta_json[mlen] = '\0'; }
        } else {
            if (p >= end || *p != '{') { pm_st_close(out); snprintf(err, err_bytes, "expected tensor obj"); return -1; }
            p++;
            PmStTensor t;
            memset(&t, 0, sizeof(t));
            snprintf(t.name, sizeof(t.name), "%s", tkey);
            int has_offs = 0;
            for (;;) {
                p = pm_j_ws(p, end);
                if (p >= end) { pm_st_close(out); snprintf(err, err_bytes, "truncated tensor obj"); return -1; }
                if (*p == '}') { p++; break; }
                char fk[32];
                p = pm_j_str(p, end, fk, sizeof(fk));
                if (!p) { pm_st_close(out); snprintf(err, err_bytes, "bad field key"); return -1; }
                p = pm_j_ws(p, end);
                if (p >= end || *p != ':') { pm_st_close(out); snprintf(err, err_bytes, "expected ':'"); return -1; }
                p = pm_j_ws(p + 1, end);
                if (strcmp(fk, "dtype") == 0) {
                    p = pm_j_str(p, end, t.dtype, sizeof(t.dtype));
                    if (!p) { pm_st_close(out); snprintf(err, err_bytes, "bad dtype"); return -1; }
                } else if (strcmp(fk, "shape") == 0 && p < end && *p == '[') {
                    p++;
                    while (p < end) {
                        p = pm_j_ws(p, end);
                        if (p < end && *p == ']') { p++; break; }
                        char *ep = NULL;
                        long long v = strtoll(p, &ep, 10);
                        if (ep == p || v < 0 || t.ndims >= 4) { pm_st_close(out); snprintf(err, err_bytes, "bad shape"); return -1; }
                        t.shape[t.ndims++] = (int64_t)v;
                        p = pm_j_ws(ep, end);
                        if (p < end && *p == ',') p++;
                    }
                } else if (strcmp(fk, "data_offsets") == 0 && p < end && *p == '[') {
                    char *ep1 = NULL, *ep2 = NULL;
                    t.off0 = strtoull(p + 1, &ep1, 10);
                    ep1 = (char *)pm_j_ws(ep1, end);
                    if (!ep1 || ep1 >= end || *ep1 != ',') { pm_st_close(out); snprintf(err, err_bytes, "bad data_offsets"); return -1; }
                    t.off1 = strtoull(ep1 + 1, &ep2, 10);
                    ep2 = (char *)pm_j_ws(ep2, end);
                    if (!ep2 || ep2 >= end || *ep2 != ']') { pm_st_close(out); snprintf(err, err_bytes, "bad data_offsets end"); return -1; }
                    p = ep2 + 1;
                    has_offs = 1;
                } else {
                    p = pm_j_skip(p, end, 2);
                    if (!p) { pm_st_close(out); snprintf(err, err_bytes, "bad extra field"); return -1; }
                }
                p = pm_j_ws(p, end);
                if (p < end && *p == ',') p++;
            }
            if (!has_offs || t.off1 < t.off0 || t.off1 > data_avail) {
                pm_st_close(out);
                snprintf(err, err_bytes, "invalid data_offsets on %s", t.name);
                return -1;
            }
            if (out->n_tensors >= cap) {
                cap *= 2;
                PmStTensor *np = (PmStTensor *)realloc(out->tensors, (size_t)cap * sizeof(PmStTensor));
                if (!np) { pm_st_close(out); snprintf(err, err_bytes, "out of memory"); return -1; }
                out->tensors = np;
            }
            out->tensors[out->n_tensors++] = t;
        }
        p = pm_j_ws(p, end);
        if (p < end && *p == ',') p++;
    }

    /* Sort by ascending data_offsets[0] to guarantee exact stored_order preservation. */
    if (out->n_tensors > 1) {
        qsort(out->tensors, (size_t)out->n_tensors, sizeof(PmStTensor), pm_st_cmp_off);
    }
    return 0;
}

static int pm_st_read_elem_f64(const char *dtype, const uint8_t *ptr, size_t idx, double *out_val) {
    if (strcmp(dtype, "F32") == 0) {
        *out_val = (double)pm_rd_f32(ptr + idx * 4u);
        return 0;
    }
    if (strcmp(dtype, "BF16") == 0) {
        *out_val = pm_bf16_to_f64(pm_rd_u16(ptr + idx * 2u));
        return 0;
    }
    if (strcmp(dtype, "F16") == 0) {
        *out_val = pm_f16_to_f64(pm_rd_u16(ptr + idx * 2u));
        return 0;
    }
    return -1;
}

static int pm_st_write_elem_f64(const char *dtype, uint8_t *ptr, size_t idx, double val) {
    if (strcmp(dtype, "F32") == 0) {
        float f = (float)val;
        uint32_t u = 0;
        memcpy(&u, &f, 4);
        ptr[idx * 4u + 0] = (uint8_t)(u & 0xffu);
        ptr[idx * 4u + 1] = (uint8_t)((u >> 8) & 0xffu);
        ptr[idx * 4u + 2] = (uint8_t)((u >> 16) & 0xffu);
        ptr[idx * 4u + 3] = (uint8_t)((u >> 24) & 0xffu);
        return 0;
    }
    if (strcmp(dtype, "BF16") == 0) {
        uint16_t b = pm_f64_to_bf16(val);
        ptr[idx * 2u + 0] = (uint8_t)(b & 0xffu);
        ptr[idx * 2u + 1] = (uint8_t)(b >> 8);
        return 0;
    }
    if (strcmp(dtype, "F16") == 0) {
        uint16_t h = pm_f64_to_f16(val);
        ptr[idx * 2u + 0] = (uint8_t)(h & 0xffu);
        ptr[idx * 2u + 1] = (uint8_t)(h >> 8);
        return 0;
    }
    return -1;
}

typedef struct {
    char            target_key[256]; /* e.g. "model.language_model.layers.11.self_attn.q_proj.weight" */
    const PmStTensor *a;
    const PmStTensor *b;
} PmStLoraPair;

/* Match a PEFT Safetensors LoRA key (e.g. `base_model.model.X.lora_A.weight`) against base Safetensors keys. */
static int pm_st_match_lora_target(const char *lora_prefix, const PmStFile *base_sf) {
    const char *p = lora_prefix;
    if (strncmp(p, "base_model.model.", 17) == 0) p += 17;
    char cand1[280], cand2[280], cand3[280];
    snprintf(cand1, sizeof(cand1), "%s.weight", p);
    snprintf(cand2, sizeof(cand2), "%s", p);
    const char *p_no_lm = p;
    if (strncmp(p_no_lm, "model.language_model.", 21) == 0) {
        snprintf(cand3, sizeof(cand3), "model.%s.weight", p_no_lm + 21);
    } else {
        cand3[0] = '\0';
    }
    for (int i = 0; i < base_sf->n_tensors; i++) {
        const char *bn = base_sf->tensors[i].name;
        if (strcmp(bn, cand1) == 0 || strcmp(bn, cand2) == 0 || (cand3[0] && strcmp(bn, cand3) == 0)) {
            return i;
        }
    }
    return -1;
}

/* Single-rounding fp64 Safetensors `--onto` attention patcher preserving exact stored_order. */
static int pm_merge_safetensors(const PmMergeOpts *opts, PmMergeSummary *summary, char *err, size_t err_bytes) {
    memset(summary, 0, sizeof(*summary));
    if (!opts || !opts->base_path || !opts->lora_path) {
        snprintf(err, err_bytes, "missing --base/--onto or --lora path");
        return -1;
    }
    if (!opts->dry_run && (!opts->output_path || !opts->output_path[0])) {
        snprintf(err, err_bytes, "missing --output path (or pass --dry-run)");
        return -1;
    }

    char lora_file[1280];
    if (pm_resolve_lora_path(opts->lora_path, lora_file, sizeof(lora_file)) != 0) {
        snprintf(err, err_bytes, "cannot find LoRA safetensors file at '%s'", opts->lora_path);
        return -1;
    }

    double peft_scale = 1.0;
    int has_peft_cfg = 0;
    pm_read_peft_config_scale(lora_file, &peft_scale, &has_peft_cfg);
    double scale_d = opts->mult * peft_scale;

    PmStFile base_sf, lora_sf;
    if (pm_st_open(opts->base_path, &base_sf, err, err_bytes) != 0) return -1;
    if (pm_st_open(lora_file, &lora_sf, err, err_bytes) != 0) { pm_st_close(&base_sf); return -1; }

    summary->base_bytes = (uint64_t)base_sf.file_size;

    /* Pair lora_A / lora_B entries and map them to base_sf tensors. */
    PmStLoraPair *pairs = (PmStLoraPair *)calloc((size_t)lora_sf.n_tensors + 1u, sizeof(PmStLoraPair));
    int *base_to_pair = (int *)malloc((size_t)base_sf.n_tensors * sizeof(int));
    if (!pairs || !base_to_pair) {
        free(pairs); free(base_to_pair); pm_st_close(&lora_sf); pm_st_close(&base_sf);
        snprintf(err, err_bytes, "out of memory");
        return -1;
    }
    for (int i = 0; i < base_sf.n_tensors; i++) base_to_pair[i] = -1;

    int n_pairs = 0;
    for (int i = 0; i < lora_sf.n_tensors; i++) {
        const PmStTensor *lt = &lora_sf.tensors[i];
        const char *la = strstr(lt->name, ".lora_A");
        const char *lb = strstr(lt->name, ".lora_B");
        if (!la && !lb) continue;
        size_t plen = (size_t)((la ? la : lb) - lt->name);
        char pfx[256];
        if (plen == 0 || plen >= sizeof(pfx)) continue;
        memcpy(pfx, lt->name, plen);
        pfx[plen] = '\0';

        int bi = pm_st_match_lora_target(pfx, &base_sf);
        if (bi < 0) continue;
        int pi = base_to_pair[bi];
        if (pi < 0) {
            pi = n_pairs++;
            snprintf(pairs[pi].target_key, sizeof(pairs[pi].target_key), "%s", base_sf.tensors[bi].name);
            base_to_pair[bi] = pi;
        }
        if (la) pairs[pi].a = lt;
        else    pairs[pi].b = lt;
    }

    if (n_pairs == 0) {
        free(pairs); free(base_to_pair); pm_st_close(&lora_sf); pm_st_close(&base_sf);
        snprintf(err, err_bytes, "Safetensors LoRA matched zero tensors in '%s'", opts->base_path);
        return -1;
    }

    /* Validate all matched LoRA pairs: float dtype, 2D shape match, surgical allowlist. */
    for (int bi = 0; bi < base_sf.n_tensors; bi++) {
        int pi = base_to_pair[bi];
        if (pi < 0) continue;
        const PmStTensor *bt = &base_sf.tensors[bi];
        const PmStLoraPair *lp = &pairs[pi];
        if (!lp->a || !lp->b) {
            snprintf(err, err_bytes, "incomplete LoRA pair on '%s'", bt->name);
            goto fail_st;
        }
        if (strcmp(bt->dtype, "BF16") != 0 && strcmp(bt->dtype, "F16") != 0 && strcmp(bt->dtype, "F32") != 0) {
            snprintf(err, err_bytes, "refusing to merge into non-float tensor '%s' (%s)", bt->name, bt->dtype);
            goto fail_st;
        }
        if (bt->ndims != 2 || lp->a->ndims != 2 || lp->b->ndims != 2 ||
            lp->a->shape[0] != lp->b->shape[1] ||
            lp->b->shape[0] != bt->shape[0] || lp->a->shape[1] != bt->shape[1]) {
            snprintf(err, err_bytes, "shape mismatch on '%s'", bt->name);
            goto fail_st;
        }
        if (pm_admit_st_target_key(bt->name, (int)lp->a->shape[0], opts->allow_any_target, err, err_bytes) != 0) {
            goto fail_st;
        }
    }

    /* Build output Safetensors JSON header preserving exact stored_order, dtypes, shapes, and offsets! */
    size_t hdr_cap = (size_t)(base_sf.data_base) + 4096u;
    char *hdr_buf = (char *)malloc(hdr_cap);
    if (!hdr_buf) { snprintf(err, err_bytes, "out of memory"); goto fail_st; }
    size_t hdr_len = 0;
    uint64_t cur_off = 0;
    hdr_buf[hdr_len++] = '{';
    if (base_sf.meta_json) {
        hdr_len += (size_t)snprintf(hdr_buf + hdr_len, hdr_cap - hdr_len,
                                    "\"__metadata__\":%s", base_sf.meta_json);
    }
    for (int bi = 0; bi < base_sf.n_tensors; bi++) {
        const PmStTensor *bt = &base_sf.tensors[bi];
        uint64_t nbytes = bt->off1 - bt->off0;
        if (hdr_len + 512u >= hdr_cap) {
            hdr_cap *= 2;
            char *nb = (char *)realloc(hdr_buf, hdr_cap);
            if (!nb) { free(hdr_buf); snprintf(err, err_bytes, "out of memory"); goto fail_st; }
            hdr_buf = nb;
        }
        if (hdr_len > 1) hdr_buf[hdr_len++] = ',';
        hdr_len += (size_t)snprintf(hdr_buf + hdr_len, hdr_cap - hdr_len,
                                    "\"%s\":{\"dtype\":\"%s\",\"shape\":[", bt->name, bt->dtype);
        for (int d = 0; d < bt->ndims; d++) {
            hdr_len += (size_t)snprintf(hdr_buf + hdr_len, hdr_cap - hdr_len,
                                        "%s%lld", d ? "," : "", (long long)bt->shape[d]);
        }
        hdr_len += (size_t)snprintf(hdr_buf + hdr_len, hdr_cap - hdr_len,
                                    "],\"data_offsets\":[%llu,%llu]}",
                                    (unsigned long long)cur_off, (unsigned long long)(cur_off + nbytes));
        cur_off += nbytes;
    }
    hdr_buf[hdr_len++] = '}';
    /* Pad header JSON with spaces to 8-byte alignment (matching safetensors standard). */
    while ((hdr_len % 8u) != 0u) hdr_buf[hdr_len++] = ' ';

    summary->out_bytes = 8ULL + (uint64_t)hdr_len + cur_off;

    FILE *out_fp = NULL;
    char partial_path[1280] = {0};
    if (!opts->dry_run) {
        snprintf(partial_path, sizeof(partial_path), "%s.partial", opts->output_path);
        out_fp = fopen(partial_path, "wb");
        if (!out_fp) {
            free(hdr_buf);
            snprintf(err, err_bytes, "failed opening '%s': %s", partial_path, strerror(errno));
            goto fail_st;
        }
        if (pm_write_u64(out_fp, (uint64_t)hdr_len) != 0 || pm_write_all(out_fp, hdr_buf, hdr_len) != 0) {
            fclose(out_fp); unlink(partial_path); free(hdr_buf);
            snprintf(err, err_bytes, "write error on safetensors header");
            goto fail_st;
        }
    }
    free(hdr_buf);

    char (*sha_base)[65] = (char (*)[65])calloc((size_t)base_sf.n_tensors, 65);
    char (*sha_merged)[65] = (char (*)[65])calloc((size_t)base_sf.n_tensors, 65);
    double *rels = (double *)calloc((size_t)base_sf.n_tensors, sizeof(double));
    double *rels_f64 = (double *)calloc((size_t)base_sf.n_tensors, sizeof(double));
    if (!sha_base || !sha_merged || !rels || !rels_f64) {
        free(sha_base); free(sha_merged); free(rels); free(rels_f64);
        if (out_fp) { fclose(out_fp); unlink(partial_path); }
        snprintf(err, err_bytes, "out of memory");
        goto fail_st;
    }

    double sum_rel = 0.0, max_rel = 0.0, sum_rel_f64 = 0.0, max_rel_f64 = 0.0;
    int n_edited = 0, n_untouched = 0;

    for (int bi = 0; bi < base_sf.n_tensors; bi++) {
        const PmStTensor *bt = &base_sf.tensors[bi];
        const uint8_t *src_ptr = base_sf.map + base_sf.data_base + bt->off0;
        size_t nbytes = (size_t)(bt->off1 - bt->off0);
        int pi = base_to_pair[bi];

        if (pi < 0) {
            pm_sha256_bytes_hex(src_ptr, nbytes, sha_base[bi]);
            memcpy(sha_merged[bi], sha_base[bi], 65);
            if (out_fp && pm_write_all(out_fp, src_ptr, nbytes) != 0) {
                free(sha_base); free(sha_merged); free(rels); free(rels_f64);
                fclose(out_fp); unlink(partial_path);
                snprintf(err, err_bytes, "write error on untouched safetensors key %s", bt->name);
                goto fail_st;
            }
            n_untouched++;
            continue;
        }

        const PmStLoraPair *lp = &pairs[pi];
        pm_sha256_bytes_hex(src_ptr, nbytes, sha_base[bi]);
        int rows = (int)bt->shape[0];
        int cols = (int)bt->shape[1];
        int rank = (int)lp->a->shape[0];
        const uint8_t *a_ptr = lora_sf.map + lora_sf.data_base + lp->a->off0;
        const uint8_t *b_ptr = lora_sf.map + lora_sf.data_base + lp->b->off0;

        /* Pre-promote A [rank, cols] to double once for fast exact fp64 single-rounding GEMM. */
        double *a_f64 = (double *)malloc((size_t)rank * (size_t)cols * sizeof(double));
        double *b_f64 = (double *)malloc((size_t)rows * (size_t)rank * sizeof(double));
        uint8_t *dst_buf = (uint8_t *)malloc(nbytes);
        if (!a_f64 || !b_f64 || !dst_buf) {
            free(a_f64); free(b_f64); free(dst_buf);
            free(sha_base); free(sha_merged); free(rels); free(rels_f64);
            if (out_fp) { fclose(out_fp); unlink(partial_path); }
            snprintf(err, err_bytes, "out of memory on %s", bt->name);
            goto fail_st;
        }
        for (size_t k = 0; k < (size_t)rank * (size_t)cols; k++) {
            (void)pm_st_read_elem_f64(lp->a->dtype, a_ptr, k, &a_f64[k]);
        }
        for (size_t k = 0; k < (size_t)rows * (size_t)rank; k++) {
            double v = 0.0;
            (void)pm_st_read_elem_f64(lp->b->dtype, b_ptr, k, &v);
            b_f64[k] = v * scale_d;
        }

        double base_sq = 0.0, dq_sq = 0.0, df_sq = 0.0;
        for (int r = 0; r < rows; r++) {
            const double *brow = b_f64 + (size_t)r * (size_t)rank;
            for (int c = 0; c < cols; c++) {
                size_t idx = (size_t)r * (size_t)cols + (size_t)c;
                double w0 = 0.0;
                (void)pm_st_read_elem_f64(bt->dtype, src_ptr, idx, &w0);
                double acc = w0;
                for (int k = 0; k < rank; k++) {
                    acc += brow[k] * a_f64[(size_t)k * (size_t)cols + (size_t)c];
                }
                (void)pm_st_write_elem_f64(bt->dtype, dst_buf, idx, acc);
                double wq = 0.0;
                (void)pm_st_read_elem_f64(bt->dtype, dst_buf, idx, &wq);
                base_sq += w0 * w0;
                double df = acc - w0;
                double dq = wq - w0;
                df_sq += df * df;
                dq_sq += dq * dq;
            }
        }
        free(a_f64);
        free(b_f64);

        double bnorm = sqrt(base_sq);
        if (bnorm < 1e-12) bnorm = 1e-12;
        rels[bi] = sqrt(dq_sq) / bnorm;
        rels_f64[bi] = sqrt(df_sq) / bnorm;
        if (opts->max_rel_delta > 0.0 && rels_f64[bi] > opts->max_rel_delta) {
            free(dst_buf);
            free(sha_base); free(sha_merged); free(rels); free(rels_f64);
            if (out_fp) { fclose(out_fp); unlink(partial_path); }
            snprintf(err, err_bytes, "surgical delta guard rejected %s: rel_delta=%.6f > %.6f",
                     bt->name, rels_f64[bi], opts->max_rel_delta);
            goto fail_st;
        }
        pm_sha256_bytes_hex(dst_buf, nbytes, sha_merged[bi]);
        if (out_fp && pm_write_all(out_fp, dst_buf, nbytes) != 0) {
            free(dst_buf);
            free(sha_base); free(sha_merged); free(rels); free(rels_f64);
            fclose(out_fp); unlink(partial_path);
            snprintf(err, err_bytes, "write error on edited safetensors key %s", bt->name);
            goto fail_st;
        }
        free(dst_buf);
        sum_rel += rels[bi];
        if (rels[bi] > max_rel) max_rel = rels[bi];
        sum_rel_f64 += rels_f64[bi];
        if (rels_f64[bi] > max_rel_f64) max_rel_f64 = rels_f64[bi];
        n_edited++;
    }

    if (out_fp) {
        if (fflush(out_fp) != 0 || fclose(out_fp) != 0 || rename(partial_path, opts->output_path) != 0) {
            unlink(partial_path);
            free(sha_base); free(sha_merged); free(rels); free(rels_f64);
            snprintf(err, err_bytes, "failed finalizing output safetensors");
            goto fail_st;
        }
    }

    summary->n_total = base_sf.n_tensors;
    summary->n_edited = n_edited;
    summary->n_untouched = n_untouched;
    summary->n_untouched_hashed = n_untouched;
    summary->untouched_all_identical = 1;
    summary->mean_rel_delta = (n_edited > 0) ? (sum_rel / (double)n_edited) : 0.0;
    summary->max_rel_delta = max_rel;
    summary->mean_rel_delta_fp64 = (n_edited > 0) ? (sum_rel_f64 / (double)n_edited) : 0.0;
    summary->max_rel_delta_fp64 = max_rel_f64;

    if (opts->manifest_path && opts->manifest_path[0]) {
        FILE *mfp = fopen(opts->manifest_path, "wb");
        if (mfp) {
            fprintf(mfp, "{\n  \"format\": \"safetensors\",\n  \"stored_order_preserved\": true,\n");
            fprintf(mfp, "  \"n_total_tensors\": %d,\n  \"n_edited\": %d,\n  \"n_untouched\": %d,\n",
                    summary->n_total, summary->n_edited, summary->n_untouched);
            fprintf(mfp, "  \"untouched_all_byte_identical\": true,\n");
            fprintf(mfp, "  \"mean_rel_delta\": %.9f,\n  \"max_rel_delta\": %.9f,\n",
                    summary->mean_rel_delta, summary->max_rel_delta);
            fprintf(mfp, "  \"edited_tensors\": [\n");
            int first = 1;
            for (int bi = 0; bi < base_sf.n_tensors; bi++) {
                if (base_to_pair[bi] < 0) continue;
                const PmStTensor *bt = &base_sf.tensors[bi];
                if (!first) fprintf(mfp, ",\n");
                first = 0;
                fprintf(mfp, "    {\"name\": "); pm_write_json_str(mfp, bt->name);
                fprintf(mfp, ", \"dtype\": \"%s\", \"rel_delta\": %.9f, \"sha256_base\": \"%s\", \"sha256_merged\": \"%s\"}",
                        bt->dtype, rels[bi], sha_base[bi], sha_merged[bi]);
            }
            fprintf(mfp, "\n  ],\n  \"untouched_tensors\": [\n");
            first = 1;
            for (int bi = 0; bi < base_sf.n_tensors; bi++) {
                if (base_to_pair[bi] >= 0) continue;
                const PmStTensor *bt = &base_sf.tensors[bi];
                if (!first) fprintf(mfp, ",\n");
                first = 0;
                fprintf(mfp, "    {\"name\": "); pm_write_json_str(mfp, bt->name);
                fprintf(mfp, ", \"dtype\": \"%s\", \"byte_identical\": true, \"sha256_base\": \"%s\", \"sha256_merged\": \"%s\"}",
                        bt->dtype, sha_base[bi], sha_merged[bi]);
            }
            fprintf(mfp, "\n  ]\n}\n");
            fclose(mfp);
        }
    }

    free(sha_base); free(sha_merged); free(rels); free(rels_f64);
    free(pairs); free(base_to_pair);
    pm_st_close(&lora_sf);
    pm_st_close(&base_sf);
    return 0;

fail_st:
    free(pairs); free(base_to_pair);
    pm_st_close(&lora_sf);
    pm_st_close(&base_sf);
    return -1;
}

/* ---- Differential base scanner (matches Spellbreaker quant/protect.py from_base) ---- */

static int pm_diff_safetensors_files(const char *src_path,
                                     const char *base_path,
                                     int exclude_routers,
                                     int *out_n_changed,
                                     int *out_inode_short_circuit,
                                     FILE *json_out,
                                     char *err,
                                     size_t err_bytes) {
    *out_n_changed = 0;
    *out_inode_short_circuit = 0;
    struct stat sa, sb;
    if (stat(src_path, &sa) != 0 || stat(base_path, &sb) != 0) {
        snprintf(err, err_bytes, "stat failed comparing '%s' and '%s'", src_path, base_path);
        return -1;
    }
    if (sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino) {
        *out_inode_short_circuit = 1;
        if (json_out) fprintf(json_out, "{\"inode_short_circuit\": true, \"edited_keys\": []}\n");
        return 0;
    }
    PmStFile sf_a, sf_b;
    if (pm_st_open(src_path, &sf_a, err, err_bytes) != 0) return -1;
    if (pm_st_open(base_path, &sf_b, err, err_bytes) != 0) { pm_st_close(&sf_a); return -1; }

    if (json_out) fprintf(json_out, "{\"inode_short_circuit\": false, \"edited_keys\": [");
    int first = 1;
    for (int ia = 0; ia < sf_a.n_tensors; ia++) {
        const PmStTensor *ta = &sf_a.tensors[ia];
        if (ta->ndims < 2) continue;
        if (exclude_routers && pm_is_router_key(ta->name)) continue;
        int ib = -1;
        for (int j = 0; j < sf_b.n_tensors; j++) {
            if (strcmp(sf_b.tensors[j].name, ta->name) == 0) { ib = j; break; }
        }
        if (ib < 0) continue;
        const PmStTensor *tb = &sf_b.tensors[ib];
        int differs = 0;
        if (ta->ndims != tb->ndims) {
            differs = 1;
        } else {
            for (int d = 0; d < ta->ndims; d++) {
                if (ta->shape[d] != tb->shape[d]) { differs = 1; break; }
            }
        }
        if (!differs) {
            const uint8_t *pa = sf_a.map + sf_a.data_base + ta->off0;
            const uint8_t *pb = sf_b.map + sf_b.data_base + tb->off0;
            uint64_t len_a = ta->off1 - ta->off0;
            uint64_t len_b = tb->off1 - tb->off0;
            if (strcmp(ta->dtype, tb->dtype) == 0 && len_a == len_b) {
                /* Chunked 32 MiB comparison matching protect.py. */
                for (uint64_t off = 0; off < len_a; off += PM_DIFF_CHUNK_BYTES) {
                    size_t chunk = (len_a - off > PM_DIFF_CHUNK_BYTES) ? PM_DIFF_CHUNK_BYTES : (size_t)(len_a - off);
                    if (memcmp(pa + off, pb + off, chunk) != 0) { differs = 1; break; }
                }
            } else {
                int eb = pm_st_dtype_bytes(ta->dtype);
                size_t nelems = (eb > 0) ? (size_t)(len_a / (uint64_t)eb) : 0;
                for (size_t k = 0; k < nelems; k++) {
                    double va = 0.0, vb = 0.0;
                    if (pm_st_read_elem_f64(ta->dtype, pa, k, &va) != 0 ||
                        pm_st_read_elem_f64(tb->dtype, pb, k, &vb) != 0) { differs = 1; break; }
                    if (strcmp(ta->dtype, "BF16") == 0) {
                        if (pm_f64_to_bf16(va) != pm_f64_to_bf16(vb)) { differs = 1; break; }
                    } else if (strcmp(ta->dtype, "F16") == 0) {
                        if (pm_f64_to_f16(va) != pm_f64_to_f16(vb)) { differs = 1; break; }
                    } else if ((float)va != (float)vb) { differs = 1; break; }
                }
            }
        }
        if (differs) {
            if (json_out) {
                if (!first) fprintf(json_out, ", ");
                pm_write_json_str(json_out, ta->name);
            }
            first = 0;
            (*out_n_changed)++;
        }
    }
    if (json_out) fprintf(json_out, "]}\n");
    pm_st_close(&sf_b);
    pm_st_close(&sf_a);
    return 0;
}

/* ---- CLI entrypoint ---- */

#ifndef PSIONIC_LORA_MERGE_NO_MAIN
static void pm_usage(const char *prog) {
    fprintf(stderr,
            "Usage:\n"
            "  %s --base MODEL.gguf --lora ADAPTER[.safetensors|.gguf|dir] --output OUT.gguf [options]\n"
            "  %s --onto BASE.safetensors --lora ADAPTER --output OUT.safetensors [options]\n"
            "  %s --diff-base BASE.safetensors --source EDITED.safetensors\n\n"
            "Options:\n"
            "  --protect-edited          Promote edited attention tensors to Q8_0 (default: on)\n"
            "  --no-protect-edited       Keep edited attention tensors at base dtype\n"
            "  --edited-dtype TYPE       q8_0 | bf16 | f16 | f32 (default: q8_0)\n"
            "  --mult FLOAT              LoRA multiplier (default: 1.0)\n"
            "  --max-rel-delta FLOAT     Surgical rel_delta limit (default: 0.05; 0 = disable)\n"
            "  --manifest PATH           Write merge_manifest.json with SHA-256 digests\n"
            "  --dry-run                 Verify admission, fp64 math, deltas, & SHA-256 without writing GGUF\n"
            "  --fast-dry-run            Dry-run skipping SHA-256 over untouched payloads\n"
            "  --threads N               Worker threads for fp64 row merge (default: 4)\n"
            "  --allow-any-target        Bypass attention-only surgical allowlist (unsafe)\n",
            prog, prog, prog);
}

static int pm_parse_dtype(const char *s, uint32_t *out) {
    if (strcmp(s, "q8_0") == 0 || strcmp(s, "Q8_0") == 0) { *out = QWEN4_GGML_Q8_0; return 0; }
    if (strcmp(s, "bf16") == 0 || strcmp(s, "BF16") == 0) { *out = QWEN4_GGML_BF16; return 0; }
    if (strcmp(s, "f16") == 0  || strcmp(s, "F16") == 0)  { *out = QWEN4_GGML_F16;  return 0; }
    if (strcmp(s, "f32") == 0  || strcmp(s, "F32") == 0)  { *out = QWEN4_GGML_F32;  return 0; }
    return -1;
}

int main(int argc, char **argv) {
    PmMergeOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.mult = 1.0;
    opts.max_rel_delta = PM_DEFAULT_MAX_DELTA;
    opts.edited_dtype = QWEN4_GGML_Q8_0;
    opts.protect_edited = 1;
    opts.threads = 4;
    opts.verbose = 1;

    const char *onto_path = NULL;
    const char *diff_base = NULL;
    const char *diff_src = NULL;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) { pm_usage(argv[0]); return 0; }
        else if (strcmp(a, "--base") == 0 && i + 1 < argc) opts.base_path = argv[++i];
        else if (strcmp(a, "--onto") == 0 && i + 1 < argc) onto_path = argv[++i];
        else if (strcmp(a, "--lora") == 0 && i + 1 < argc) opts.lora_path = argv[++i];
        else if (strcmp(a, "--output") == 0 && i + 1 < argc) opts.output_path = argv[++i];
        else if (strcmp(a, "--manifest") == 0 && i + 1 < argc) opts.manifest_path = argv[++i];
        else if (strcmp(a, "--diff-base") == 0 && i + 1 < argc) diff_base = argv[++i];
        else if (strcmp(a, "--source") == 0 && i + 1 < argc) diff_src = argv[++i];
        else if (strcmp(a, "--protect-edited") == 0) opts.protect_edited = 1;
        else if (strcmp(a, "--no-protect-edited") == 0) opts.protect_edited = 0;
        else if (strcmp(a, "--edited-dtype") == 0 && i + 1 < argc) {
            if (pm_parse_dtype(argv[++i], &opts.edited_dtype) != 0) {
                fprintf(stderr, "error: unsupported --edited-dtype '%s'\n", argv[i]);
                return 2;
            }
        } else if (strcmp(a, "--mult") == 0 && i + 1 < argc) opts.mult = strtod(argv[++i], NULL);
        else if (strcmp(a, "--max-rel-delta") == 0 && i + 1 < argc) opts.max_rel_delta = strtod(argv[++i], NULL);
        else if (strcmp(a, "--threads") == 0 && i + 1 < argc) opts.threads = atoi(argv[++i]);
        else if (strcmp(a, "--dry-run") == 0) opts.dry_run = 1;
        else if (strcmp(a, "--fast-dry-run") == 0) { opts.dry_run = 1; opts.fast_dry_run = 1; }
        else if (strcmp(a, "--allow-any-target") == 0) opts.allow_any_target = 1;
        else { fprintf(stderr, "error: unknown option '%s'\n", a); pm_usage(argv[0]); return 2; }
    }

    char err[512] = {0};
    if (diff_base && diff_src) {
        int n_ch = 0, sc = 0;
        if (pm_diff_safetensors_files(diff_src, diff_base, 1, &n_ch, &sc, stdout, err, sizeof(err)) != 0) {
            fprintf(stderr, "error: %s\n", err);
            return 1;
        }
        return 0;
    }

    PmMergeSummary summary;
    if (onto_path || (opts.base_path && pm_ends_with(opts.base_path, ".safetensors"))) {
        if (onto_path) opts.base_path = onto_path;
        if (pm_merge_safetensors(&opts, &summary, err, sizeof(err)) != 0) {
            fprintf(stderr, "error: %s\n", err);
            return 1;
        }
        return 0;
    }

    if (pm_merge_gguf(&opts, &summary, err, sizeof(err)) != 0) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    return 0;
}
#endif /* PSIONIC_LORA_MERGE_NO_MAIN */
