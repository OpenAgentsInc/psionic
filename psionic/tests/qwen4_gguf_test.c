/* Firm reason: 5 (pure-C11 unit & integration test for psionic/platform/qwen4-gguf.{h,c}:
   verifies bit-accurate CPU dequantization across all 18+ GGML formats, synthetic
   single-file & multi-shard GGUF v3 loading with merged/split variants, lazy PLE
   mmap MADV_RANDOM/MADV_WILLNEED prefetch + scaled gather, companion MTP & mmproj
   attachment, every hyperparameter/shard/PLE refusal code, Coax #authority ABI
   parity when linked with gguf-admit.c, and real HuggingFace GGUF v3 headers/models). */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "qwen4-gguf.h"

#ifdef QWEN4_LINK_COAX_ADMIT
#include "qwen4-gguf-admit.h"
#endif

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                     \
    do {                                                                          \
        double _va = (double)(a), _vb = (double)(b);                              \
        if (!isfinite(_va) || fabs(_va - _vb) > (tol)) {                          \
            fprintf(stderr, "FAIL %s:%d: %.8f != %.8f (tol=%.8f)\n",              \
                    __FILE__, __LINE__, _va, _vb, (double)(tol));                 \
            return 1;                                                             \
        }                                                                         \
    } while (0)

/* ---- Minimal GGUF v3 writer for synthetic single-file & multi-shard tests ---- */

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} ByteBuf;

static void bb_init(ByteBuf *b) {
    b->cap = 65536;
    b->len = 0;
    b->buf = (uint8_t *)calloc(b->cap, 1);
}

static void bb_free(ByteBuf *b) {
    free(b->buf);
    b->buf = NULL;
    b->len = b->cap = 0;
}

static void bb_reserve(ByteBuf *b, size_t add) {
    if (b->len + add <= b->cap) return;
    size_t ncap = b->cap ? b->cap : 4096;
    while (ncap < b->len + add) ncap *= 2;
    b->buf = (uint8_t *)realloc(b->buf, ncap);
    memset(b->buf + b->cap, 0, ncap - b->cap);
    b->cap = ncap;
}

static void bb_bytes(ByteBuf *b, const void *src, size_t n) {
    bb_reserve(b, n);
    if (src) memcpy(b->buf + b->len, src, n);
    else memset(b->buf + b->len, 0, n);
    b->len += n;
}

static void bb_u8(ByteBuf *b, uint8_t v) { bb_bytes(b, &v, 1); }

static void bb_u32(ByteBuf *b, uint32_t v) {
    uint8_t a[4] = {
        (uint8_t)(v & 0xffu), (uint8_t)((v >> 8) & 0xffu),
        (uint8_t)((v >> 16) & 0xffu), (uint8_t)((v >> 24) & 0xffu)
    };
    bb_bytes(b, a, 4);
}

static void bb_i32(ByteBuf *b, int32_t v) {
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    bb_u32(b, u);
}

static void bb_u64(ByteBuf *b, uint64_t v) {
    bb_u32(b, (uint32_t)(v & 0xffffffffULL));
    bb_u32(b, (uint32_t)(v >> 32));
}

static void bb_f32(ByteBuf *b, float v) {
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    bb_u32(b, u);
}

static void bb_str(ByteBuf *b, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    bb_u64(b, l);
    bb_bytes(b, s, (size_t)l);
}

static void kv_str(ByteBuf *b, const char *k, const char *v) {
    bb_str(b, k); bb_u32(b, 8u); bb_str(b, v);
}

static void kv_u32(ByteBuf *b, const char *k, uint32_t v) {
    bb_str(b, k); bb_u32(b, 4u); bb_u32(b, v);
}

static void kv_f32(ByteBuf *b, const char *k, float v) {
    bb_str(b, k); bb_u32(b, 6u); bb_f32(b, v);
}

static void kv_bool(ByteBuf *b, const char *k, int v) {
    bb_str(b, k); bb_u32(b, 7u); bb_u8(b, v ? 1u : 0u);
}

static void kv_arr_u32(ByteBuf *b, const char *k, const uint32_t *vals, size_t n) {
    bb_str(b, k); bb_u32(b, 9u); bb_u32(b, 4u); bb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) bb_u32(b, vals[i]);
}

static void kv_arr_i32(ByteBuf *b, const char *k, const int32_t *vals, size_t n) {
    bb_str(b, k); bb_u32(b, 9u); bb_u32(b, 5u); bb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) bb_i32(b, vals[i]);
}

static void kv_arr_u64(ByteBuf *b, const char *k, const uint64_t *vals, size_t n) {
    bb_str(b, k); bb_u32(b, 9u); bb_u32(b, 10u); bb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) bb_u64(b, vals[i]);
}

static void kv_arr_bool(ByteBuf *b, const char *k, const uint8_t *vals, size_t n) {
    bb_str(b, k); bb_u32(b, 9u); bb_u32(b, 7u); bb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) bb_u8(b, vals[i] ? 1u : 0u);
}

static void kv_arr_f32(ByteBuf *b, const char *k, const float *vals, size_t n) {
    bb_str(b, k); bb_u32(b, 9u); bb_u32(b, 6u); bb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) bb_f32(b, vals[i]);
}

static void kv_arr_str(ByteBuf *b, const char *k, const char *const *vals, size_t n) {
    bb_str(b, k); bb_u32(b, 9u); bb_u32(b, 8u); bb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) bb_str(b, vals[i]);
}

typedef struct {
    char        name[96];
    uint32_t    ndims;
    uint64_t    dims[4];
    uint32_t    type;
    const void *payload; /* NULL => zero-fill */
} SynTensor;

static int write_gguf_file(const char *path,
                           uint32_t version,
                           uint64_t n_kv,
                           const ByteBuf *kv_buf,
                           const SynTensor *tensors,
                           size_t n_tensors,
                           int truncate_after_header) {
    ByteBuf out;
    bb_init(&out);
    bb_u32(&out, 0x46554747u);
    bb_u32(&out, version);
    bb_u64(&out, (uint64_t)n_tensors);
    bb_u64(&out, n_kv);
    bb_bytes(&out, kv_buf->buf, kv_buf->len);

    uint64_t rel_off = 0;
    for (size_t i = 0; i < n_tensors; i++) {
        const SynTensor *t = &tensors[i];
        bb_str(&out, t->name);
        bb_u32(&out, t->ndims);
        for (uint32_t d = 0; d < t->ndims; d++) bb_u64(&out, t->dims[d]);
        bb_u32(&out, t->type);
        bb_u64(&out, rel_off);
        uint64_t nb = qwen4_type_tensor_bytes(t->type, t->ndims, t->dims);
        rel_off = (rel_off + nb + 31ULL) & ~31ULL;
    }

    size_t aligned_hdr = (out.len + 31u) & ~31u;
    if (aligned_hdr > out.len) bb_bytes(&out, NULL, aligned_hdr - out.len);

    if (!truncate_after_header) {
        uint64_t cur = 0;
        for (size_t i = 0; i < n_tensors; i++) {
            const SynTensor *t = &tensors[i];
            uint64_t nb = qwen4_type_tensor_bytes(t->type, t->ndims, t->dims);
            bb_bytes(&out, t->payload, (size_t)nb);
            cur += nb;
            uint64_t next = (cur + 31ULL) & ~31ULL;
            if (next > cur) {
                bb_bytes(&out, NULL, (size_t)(next - cur));
                cur = next;
            }
        }
    }

    FILE *fp = fopen(path, "wb");
    if (!fp) { bb_free(&out); return 1; }
    size_t wr = fwrite(out.buf, 1, out.len, fp);
    fclose(fp);
    int ok = (wr == out.len) ? 0 : 1;
    bb_free(&out);
    return ok;
}

/* FP16 & BF16 bit helpers for deterministic block construction */
static uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, 4);
    return (uint16_t)(u >> 16);
}

/* Exact IEEE FP16 constants: 0x3c00 = 1.0, 0x3800 = 0.5, 0x3400 = 0.25, 0x4000 = 2.0 */
#define FP16_ONE     0x3c00u
#define FP16_HALF    0x3800u
#define FP16_QUARTER 0x3400u
#define FP16_TWO     0x4000u

/* ---- Test 1: Bit-accurate dequantization for all 18+ GGML formats ---- */

static int test_dequant_all_formats(void) {
    float out[256];

    /* Invalid / misaligned lengths refused */
    uint8_t dummy[256] = {0};
    CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q5_0, dummy, out, 31) != 0);
    CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q4_K, dummy, out, 128) != 0);
    CHECK(qwen4_dequant_row_f32(99u, dummy, out, 32) != 0);
    CHECK(qwen4_dequant_row_f32(QWEN4_GGML_F32, NULL, out, 4) != 0);
    CHECK(qwen4_dequant_row_f32(QWEN4_GGML_F32, dummy, out, 0) == 0);

    /* F32 */
    {
        float src[4] = { -3.5f, 0.0f, 1.25f, 42.0f };
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_F32, (const uint8_t *)src, out, 4) == 0);
        for (int i = 0; i < 4; i++) CHECK_NEAR(out[i], src[i], 0.0);
    }

    /* F16 (normal, -0.5, subnormal 1 * 2^-24) & BF16 */
    {
        uint16_t h[4] = { FP16_ONE, 0xb800u /* -0.5 */, 0x0001u /* 2^-24 */, FP16_TWO };
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_F16, (const uint8_t *)h, out, 4) == 0);
        CHECK_NEAR(out[0], 1.0f, 0.0);
        CHECK_NEAR(out[1], -0.5f, 0.0);
        CHECK_NEAR(out[2], ldexpf(1.0f, -24), 0.0);
        CHECK_NEAR(out[3], 2.0f, 0.0);

        uint16_t bf[2] = { f32_to_bf16(-6.5f), f32_to_bf16(3.25f) };
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_BF16, (const uint8_t *)bf, out, 2) == 0);
        CHECK_NEAR(out[0], -6.5f, 0.0);
        CHECK_NEAR(out[1], 3.25f, 0.0);
    }

    /* Q4_0 (18B/32): d=0.5, nibbles -> (q - 8)*d */
    {
        uint8_t b[18] = {0};
        b[0] = (uint8_t)(FP16_HALF & 0xffu); b[1] = (uint8_t)(FP16_HALF >> 8);
        for (int j = 0; j < 16; j++) b[2 + j] = (uint8_t)((j & 0x0fu) | (((15 - j) & 0x0fu) << 4));
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q4_0, b, out, 32) == 0);
        for (int j = 0; j < 16; j++) {
            CHECK_NEAR(out[j],      (float)(j - 8) * 0.5f, 0.0);
            CHECK_NEAR(out[j + 16], (float)((15 - j) - 8) * 0.5f, 0.0);
        }
    }

    /* Q5_0 (22B/32): d=0.25, qh bit j (low 16) and bit j+16 (high 16) -> ((nib | xh) - 16)*d */
    {
        uint8_t b[22] = {0};
        b[0] = (uint8_t)(FP16_QUARTER & 0xffu); b[1] = (uint8_t)(FP16_QUARTER >> 8);
        uint32_t qh = 0xaaaa5555u; /* even low lanes get +16, odd high lanes get +16 */
        memcpy(b + 2, &qh, 4);
        for (int j = 0; j < 16; j++) b[6 + j] = (uint8_t)((j & 0x0fu) | ((j & 0x0fu) << 4));
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q5_0, b, out, 32) == 0);
        for (int j = 0; j < 16; j++) {
            int hi0 = ((qh >> j) & 1u) ? 16 : 0;
            int hi1 = ((qh >> (j + 16)) & 1u) ? 16 : 0;
            CHECK_NEAR(out[j],      (float)((j | hi0) - 16) * 0.25f, 0.0);
            CHECK_NEAR(out[j + 16], (float)((j | hi1) - 16) * 0.25f, 0.0);
        }
    }

    /* Q8_0 (34B/32) & IQ4_NL (18B/32) */
    {
        uint8_t q8[34] = {0};
        q8[0] = (uint8_t)(FP16_HALF & 0xffu); q8[1] = (uint8_t)(FP16_HALF >> 8);
        for (int j = 0; j < 32; j++) q8[2 + j] = (uint8_t)(int8_t)(j - 16);
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q8_0, q8, out, 32) == 0);
        for (int j = 0; j < 32; j++) CHECK_NEAR(out[j], (float)(j - 16) * 0.5f, 0.0);

        uint8_t iq4[18] = {0};
        iq4[0] = (uint8_t)(FP16_QUARTER & 0xffu); iq4[1] = (uint8_t)(FP16_QUARTER >> 8);
        const int8_t *kv = qwen4_type_iq4nl_table();
        for (int j = 0; j < 16; j++) iq4[2 + j] = (uint8_t)(j | ((15 - j) << 4));
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_IQ4_NL, iq4, out, 32) == 0);
        for (int j = 0; j < 16; j++) {
            CHECK_NEAR(out[j],      (float)kv[j] * 0.25f, 0.0);
            CHECK_NEAR(out[j + 16], (float)kv[15 - j] * 0.25f, 0.0);
        }
    }

    /* Q2_K (84B), Q3_K (110B), Q4_K (144B), Q5_K (176B), Q6_K (210B) */
    {
        /* Q4_K: d=1.0, dmin=0.5, scale[0]=3, min[0]=2 -> y[0..31] = 3*(q&15) - 1.0 */
        uint8_t q4k[144] = {0};
        q4k[0] = (uint8_t)(FP16_ONE & 0xffu);  q4k[1] = (uint8_t)(FP16_ONE >> 8);
        q4k[2] = (uint8_t)(FP16_HALF & 0xffu); q4k[3] = (uint8_t)(FP16_HALF >> 8);
        q4k[4] = 3;  /* sc[0] = 3 */
        q4k[8] = 2;  /* m[0]  = 2 */
        q4k[5] = 5;  /* sc[1] = 5 */
        q4k[9] = 4;  /* m[1]  = 4 */
        for (int l = 0; l < 32; l++) q4k[16 + l] = (uint8_t)((l & 15) | (((31 - l) & 15) << 4));
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q4_K, q4k, out, 256) == 0);
        for (int l = 0; l < 32; l++) {
            CHECK_NEAR(out[l],      3.0f * (float)(l & 15) - 1.0f, 0.0);
            CHECK_NEAR(out[32 + l], 5.0f * (float)((31 - l) & 15) - 2.0f, 0.0);
        }

        /* Q6_K: d=0.5, sc[0]=2 -> y[0] = 0.5 * 2 * (q1 - 32) */
        uint8_t q6k[210] = {0};
        q6k[208] = (uint8_t)(FP16_HALF & 0xffu); q6k[209] = (uint8_t)(FP16_HALF >> 8);
        q6k[0] = 0x0au;   /* ql[0] low=10 */
        q6k[128] = 0x02u; /* qh[0] bits0..1 = 2 -> q1 = (10 | 32) - 32 = 10 */
        q6k[192] = 3;     /* sc[0] = 3 -> 0.5 * 3 * 10 = 15.0 */
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q6_K, q6k, out, 256) == 0);
        CHECK_NEAR(out[0], 15.0f, 0.0);

        /* Q2_K, Q3_K, Q5_K smoke + finite exactness */
        uint8_t q2k[84] = {0};
        q2k[80] = (uint8_t)(FP16_ONE & 0xffu); q2k[81] = (uint8_t)(FP16_ONE >> 8);
        q2k[0] = 0x12u; /* dl=2, ml=1*0=0 */
        q2k[16] = 0x03u;
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q2_K, q2k, out, 256) == 0);
        CHECK_NEAR(out[0], 6.0f, 0.0);

        uint8_t q3k[110] = {0};
        q3k[108] = (uint8_t)(FP16_ONE & 0xffu); q3k[109] = (uint8_t)(FP16_ONE >> 8);
        q3k[0] = 0xffu;  /* hm bit 0 set -> no -4 offset */
        q3k[32] = 0x03u; /* qv = 3 */
        q3k[96] = 0x02u; q3k[104] = 0x02u; /* sc[0] = 2 | (2<<4) = 34 -> 34 - 32 = 2 */
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q3_K, q3k, out, 256) == 0);
        CHECK_NEAR(out[0], 6.0f, 0.0);

        uint8_t q5k[176] = {0};
        q5k[0] = (uint8_t)(FP16_ONE & 0xffu); q5k[1] = (uint8_t)(FP16_ONE >> 8);
        q5k[4] = 2;  /* sc[0] = 2 */
        q5k[16] = 1; /* qh[0] bit0 = 1 (+16) */
        q5k[48] = 5; /* ql[0] low = 5 -> 21 * 2 = 42 */
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q5_K, q5k, out, 256) == 0);
        CHECK_NEAR(out[0], 42.0f, 0.0);
    }

    /* IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS */
    {
        size_t grid_cnt = 0;
        const uint32_t *grids = qwen4_type_grid_table(&grid_cnt);
        CHECK(grid_cnt == QWEN4_GRID_TOTAL_U32 && grids[0] == 0x08080808u);

        /* IQ2_XXS: d=1.0, a0=0 (gidx=0 -> gv=8), a1=(1<<28) (scale=(0.5+1)*0.25=0.375, signs=0 -> +1) -> 8*0.375=3.0 */
        uint8_t iq2xxs[66] = {0};
        iq2xxs[0] = (uint8_t)(FP16_ONE & 0xffu); iq2xxs[1] = (uint8_t)(FP16_ONE >> 8);
        uint32_t a1 = 1u << 28;
        memcpy(iq2xxs + 6, &a1, 4);
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_IQ2_XXS, iq2xxs, out, 256) == 0);
        CHECK_NEAR(out[0], 3.0f, 0.0);

        /* IQ2_XS: d=1.0, scales[0]=1 -> db0=(0.5+1)*0.25=0.375, qw=0 (gidx=0 -> gv=8) -> 3.0 */
        uint8_t iq2xs[74] = {0};
        iq2xs[0] = (uint8_t)(FP16_ONE & 0xffu); iq2xs[1] = (uint8_t)(FP16_ONE >> 8);
        iq2xs[66] = 0x01u;
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_IQ2_XS, iq2xs, out, 256) == 0);
        CHECK_NEAR(out[0], 3.0f, 0.0);

        /* IQ2_S: d=1.0, scales[0]=1 -> db0=0.375, gidx=0 (gv=8), signs_p[0]=1 (lane 0 neg, lane 1 pos) -> -3.0, +3.0 */
        uint8_t iq2s[82] = {0};
        iq2s[0] = (uint8_t)(FP16_ONE & 0xffu); iq2s[1] = (uint8_t)(FP16_ONE >> 8);
        iq2s[34] = 0x01u;
        iq2s[74] = 0x01u;
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_IQ2_S, iq2s, out, 256) == 0);
        CHECK_NEAR(out[0], -3.0f, 0.0);
        CHECK_NEAR(out[1],  3.0f, 0.0);

        /* IQ3_XXS: d=1.0, qs=0 (grid 0x04040404 -> gv=4), aux32=(1<<28) -> db=(0.5+1)*0.5=0.75 -> 4*0.75=3.0 */
        uint8_t iq3xxs[98] = {0};
        iq3xxs[0] = (uint8_t)(FP16_ONE & 0xffu); iq3xxs[1] = (uint8_t)(FP16_ONE >> 8);
        memcpy(iq3xxs + 66, &a1, 4);
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_IQ3_XXS, iq3xxs, out, 256) == 0);
        CHECK_NEAR(out[0], 3.0f, 0.0);

        /* IQ3_S: d=1.0, scales[0]=1 -> db=1+2=3.0, idx1=0 (grid 0x01010101 -> gv=1) -> 3.0 */
        uint8_t iq3s[110] = {0};
        iq3s[0] = (uint8_t)(FP16_ONE & 0xffu); iq3s[1] = (uint8_t)(FP16_ONE >> 8);
        iq3s[106] = 0x01u;
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_IQ3_S, iq3s, out, 256) == 0);
        CHECK_NEAR(out[0], 3.0f, 0.0);

        /* IQ4_XS: d=0.5, ls=34 (sh=2, sl=2) -> dl=0.5*(34-32)=1.0, qs[0]=0x80 -> kv[0]=-127, kv[8]=1 */
        uint8_t iq4xs[136] = {0};
        iq4xs[0] = (uint8_t)(FP16_HALF & 0xffu); iq4xs[1] = (uint8_t)(FP16_HALF >> 8);
        iq4xs[2] = 0x02u; /* sh bits0..1 = 2 -> 32 */
        iq4xs[4] = 0x02u; /* sl low = 2 -> ls = 34 */
        iq4xs[8] = 0x80u; /* low=0 (-127), high=8 (+1) */
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_IQ4_XS, iq4xs, out, 256) == 0);
        CHECK_NEAR(out[0],  -127.0f, 0.0);
        CHECK_NEAR(out[16],    1.0f, 0.0);
    }

    return 0;
}

/* ---- Synthetic Qwen4 miniature model generator (merged, split, 2-shard, MTP, PLE) ---- */

typedef struct {
    uint32_t block_count;
    uint32_t nextn_layers;
    uint32_t hc_count;
    uint32_t hc_lowrank;
    int32_t  compress_qsa;
    int32_t  compress_recr;
    uint32_t top_k;
    int      n_ple_layers;
    uint32_t ple_layer;
    uint64_t ple_head_offset_last;
    uint64_t ple_head_vocab_last;
    uint64_t ple_rows;
    uint32_t ple_type;
    int      with_ple_scale;
    uint32_t ple_scale_type;
    float    ple_scale_val;
    int      use_split_tensors;
    int      use_alias_ple_key;
    int      omit_recurrent_arr;
    int      omit_output_weight;
    const char *arch;
} SynModelCfg;

static SynModelCfg default_syn_cfg(void) {
    SynModelCfg c;
    memset(&c, 0, sizeof c);
    c.block_count = 4;
    c.nextn_layers = 0;
    c.hc_count = 4;
    c.hc_lowrank = 64;
    c.compress_qsa = 4;
    c.compress_recr = 0;
    c.top_k = 8;
    c.n_ple_layers = 1;
    c.ple_layer = 1;
    c.ple_head_offset_last = 60;
    c.ple_head_vocab_last = 20;
    c.ple_rows = 96;
    c.ple_type = QWEN4_GGML_Q5_0;
    c.ple_scale_type = QWEN4_GGML_F32;
    c.ple_scale_val = 1.0f;
    c.arch = "qwen4exp";
    return c;
}

static void add_t1(SynTensor *arr, size_t *n, const char *name, uint64_t d0, uint32_t type, const void *p) {
    SynTensor *t = &arr[(*n)++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->ndims = 1; t->dims[0] = d0; t->type = type; t->payload = p;
}

static void add_t2(SynTensor *arr, size_t *n, const char *name, uint64_t d0, uint64_t d1, uint32_t type, const void *p) {
    SynTensor *t = &arr[(*n)++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->ndims = 2; t->dims[0] = d0; t->dims[1] = d1; t->type = type; t->payload = p;
}

static void add_t3p(SynTensor *arr, size_t *n, const char *name, uint64_t d0, uint64_t d1, uint64_t d2, uint32_t type, const void *p) {
    SynTensor *t = &arr[(*n)++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->ndims = 3; t->dims[0] = d0; t->dims[1] = d1; t->dims[2] = d2; t->type = type; t->payload = p;
}

static void add_t3(SynTensor *arr, size_t *n, const char *name, uint64_t d0, uint64_t d1, uint64_t d2, uint32_t type) {
    add_t3p(arr, n, name, d0, d1, d2, type, NULL);
}

/* Miniature Qwen4 dimensions: n_embd=256 (multiple of 256 so every K-quant is valid!),
   n_vocab=64, hc=4 -> hc_dim=1024, key_length=64, n_head=4, n_head_kv=2,
   ple_ngram=3, ple_heads_per_ngram=2 -> ple_n_heads=4, ple_head_dim=256 (Q4_K/Q6_K/Q5_0/IQ4_NL/BF16 all valid!). */
static size_t build_syn_model(const SynModelCfg *c,
                              ByteBuf *kv,
                              uint64_t *out_nkv,
                              SynTensor *tensors,
                              const void *ple_payload,
                              const float *ple_scale_ptr,
                              int split_mode /* 0=all, 1=shard0(no PLE), 2=shard1(only PLE), 3=companion_mtp */) {
    bb_init(kv);
    uint64_t nkv = 0;

    const uint64_t n_embd = 256;
    const uint64_t n_vocab = 64;
    const uint64_t hc = c->hc_count ? c->hc_count : 4;
    const uint64_t hc_dim = hc * n_embd;
    const uint64_t hc_lr = c->hc_lowrank;
    const uint64_t hc_lr_t = hc_lr ? hc_lr : 64;
    const uint32_t n_all = c->block_count;
    const uint32_t n_trunk = n_all - c->nextn_layers;

    if (split_mode == 2) {
        kv_u32(kv, "split.no", 1); nkv++;
        kv_u32(kv, "split.count", 2); nkv++;
    } else {
        kv_str(kv, "general.architecture", c->arch); nkv++;
        kv_str(kv, "general.name", "Qwen4-Synthetic"); nkv++;
        kv_u32(kv, "qwen4exp.block_count", n_all); nkv++;
        if (c->nextn_layers > 0) {
            kv_u32(kv, "qwen4exp.nextn_predict_layers", c->nextn_layers); nkv++;
        }
        kv_u32(kv, "qwen4exp.context_length", 4096); nkv++;
        kv_u32(kv, "qwen4exp.embedding_length", (uint32_t)n_embd); nkv++;
        kv_u32(kv, "qwen4exp.attention.head_count", 4); nkv++;
        kv_u32(kv, "qwen4exp.attention.head_count_kv", 2); nkv++;
        kv_u32(kv, "qwen4exp.attention.key_length", 64); nkv++;
        kv_u32(kv, "qwen4exp.attention.value_length", 64); nkv++;
        kv_f32(kv, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f); nkv++;
        kv_u32(kv, "qwen4exp.rope.dimension_count", 32); nkv++;
        kv_f32(kv, "qwen4exp.rope.freq_base", 10000000.0f); nkv++;
        int32_t rsec[4] = { 6, 6, 4, 0 };
        kv_arr_i32(kv, "qwen4exp.rope.dimension_sections", rsec, 4); nkv++;
        kv_u32(kv, "qwen4exp.expert_count", 4); nkv++;
        kv_u32(kv, "qwen4exp.expert_used_count", 2); nkv++;
        kv_u32(kv, "qwen4exp.expert_feed_forward_length", 256); nkv++;
        kv_u32(kv, "qwen4exp.expert_shared_feed_forward_length", 256); nkv++;
        kv_u32(kv, "qwen4exp.ssm.conv_kernel", 4); nkv++;
        kv_u32(kv, "qwen4exp.ssm.state_size", 64); nkv++;
        kv_u32(kv, "qwen4exp.ssm.group_count", 2); nkv++;
        kv_u32(kv, "qwen4exp.ssm.time_step_rank", 4); nkv++;
        kv_u32(kv, "qwen4exp.ssm.inner_size", 256); nkv++;
        kv_u32(kv, "qwen4exp.full_attention_interval", 4); nkv++;

        uint8_t recr[16] = {0};
        int32_t cr[16] = {0};
        for (uint32_t i = 0; i < n_all; i++) {
            recr[i] = (i < n_trunk && ((i + 1) % 4 != 0)) ? 1u : 0u;
            cr[i] = recr[i] ? c->compress_recr : c->compress_qsa;
        }
        if (!c->omit_recurrent_arr) {
            kv_arr_bool(kv, "qwen4exp.attention.recurrent_layers", recr, n_all); nkv++;
        }
        kv_u32(kv, "qwen4exp.hyper_connection.count", (uint32_t)hc); nkv++;
        kv_u32(kv, "qwen4exp.hyper_connection.low_rank", (uint32_t)hc_lr); nkv++;
        kv_u32(kv, "qwen4exp.attention.indexer.head_count", 2); nkv++;
        kv_u32(kv, "qwen4exp.attention.indexer.key_length", 32); nkv++;
        kv_u32(kv, "qwen4exp.attention.indexer.top_k", c->top_k); nkv++;
        kv_arr_i32(kv, "qwen4exp.attention.compress_ratios", cr, n_all); nkv++;

        if (split_mode != 3 && c->n_ple_layers > 0) {
            uint32_t pl[2] = { c->ple_layer, 2 };
            kv_arr_u32(kv, "qwen4exp.ple.layers", pl, (size_t)c->n_ple_layers); nkv++;
            kv_u32(kv, "qwen4exp.ple.ngram_size", 3); nkv++;
            kv_u32(kv, "qwen4exp.ple.heads_per_ngram", 2); nkv++;
            kv_u32(kv, "qwen4exp.ple.conv_kernel", 4); nkv++;
            kv_u32(kv, "qwen4exp.ple.eos_token_id", 2); nkv++;
            kv_u32(kv, "qwen4exp.ple.image_token_id", 5); nkv++;
            kv_u32(kv, c->use_alias_ple_key ? "qwen4exp.embedding_length_per_layer"
                                            : "qwen4exp.embedding_length_per_layer_input", 256); nkv++;
            uint64_t mult[3] = { 17ULL, 31ULL, 47ULL };
            uint64_t offs[4] = { 0, 20, 40, c->ple_head_offset_last };
            uint64_t vocs[4] = { 20, 20, 20, c->ple_head_vocab_last };
            kv_arr_u64(kv, "qwen4exp.ple.layer_multipliers", mult, 3); nkv++;
            kv_arr_u64(kv, "qwen4exp.ple.head_offsets", offs, 4); nkv++;
            kv_arr_u64(kv, "qwen4exp.ple.head_vocab_sizes", vocs, 4); nkv++;
        }

        const char *toks[64];
        for (size_t ti = 0; ti < 64; ti++) toks[ti] = "a";
        kv_arr_str(kv, "tokenizer.ggml.tokens", toks, 64); nkv++;
    }

    size_t nt = 0;
    if (split_mode == 2) {
        add_t2(tensors, &nt, "per_layer_token_embd.weight", 256, c->ple_rows, c->ple_type, ple_payload);
        if (c->with_ple_scale) {
            add_t1(tensors, &nt, "per_layer_token_embd.scale", 1, c->ple_scale_type, ple_scale_ptr);
        }
        *out_nkv = nkv;
        return nt;
    }

    add_t2(tensors, &nt, "token_embd.weight", n_embd, n_vocab, QWEN4_GGML_Q4_K, NULL);
    if (!c->omit_output_weight) {
        add_t2(tensors, &nt, "output.weight", n_embd, n_vocab, QWEN4_GGML_Q6_K, NULL);
    }
    if (split_mode != 3) {
        if (c->use_split_tensors) {
            add_t2(tensors, &nt, "output_hc_norm.weight", n_embd, hc, QWEN4_GGML_F32, NULL);
        } else {
            add_t1(tensors, &nt, "output_hc_norm.weight", hc_dim, QWEN4_GGML_F32, NULL);
        }
        add_t2(tensors, &nt, "output_hc_down.weight", hc_dim, hc_lr_t, QWEN4_GGML_BF16, NULL);
        add_t2(tensors, &nt, "output_hc_up.weight", hc_lr_t, hc_dim, QWEN4_GGML_BF16, NULL);
    }
    if (split_mode == 0 && c->n_ple_layers == 1) {
        add_t2(tensors, &nt, "per_layer_token_embd.weight", 256, c->ple_rows, c->ple_type, ple_payload);
        if (c->with_ple_scale) {
            add_t1(tensors, &nt, "per_layer_token_embd.scale", 1, c->ple_scale_type, ple_scale_ptr);
        }
    }

    uint32_t l_start = (split_mode == 3) ? n_trunk : 0;
    for (uint32_t il = l_start; il < n_all; il++) {
        char nm[96];
        int is_rec = (il < n_trunk && ((il + 1) % 4 != 0)) ? 1 : 0;

        snprintf(nm, sizeof nm, "blk.%u.hc_attn_norm.weight", il);
        add_t1(tensors, &nt, nm, hc_dim, QWEN4_GGML_F32, NULL);
        snprintf(nm, sizeof nm, "blk.%u.hc_attn_up.weight", il);
        add_t2(tensors, &nt, nm, hc_lr_t, hc_dim, QWEN4_GGML_BF16, NULL);

        snprintf(nm, sizeof nm, "blk.%u.hc_ffn_norm.weight", il);
        add_t1(tensors, &nt, nm, hc_dim, QWEN4_GGML_F32, NULL);
        snprintf(nm, sizeof nm, "blk.%u.hc_ffn_up.weight", il);
        add_t2(tensors, &nt, nm, hc_lr_t, hc_dim, QWEN4_GGML_BF16, NULL);

        if (c->use_split_tensors) {
            snprintf(nm, sizeof nm, "blk.%u.hc_attn_down.weight", il);
            add_t2(tensors, &nt, nm, hc_dim, hc_lr_t, QWEN4_GGML_BF16, NULL);
            snprintf(nm, sizeof nm, "blk.%u.hc_attn_inject.weight", il);
            add_t2(tensors, &nt, nm, hc_dim, hc, QWEN4_GGML_BF16, NULL);
            snprintf(nm, sizeof nm, "blk.%u.hc_ffn_down.weight", il);
            add_t2(tensors, &nt, nm, hc_dim, hc_lr_t, QWEN4_GGML_BF16, NULL);
            snprintf(nm, sizeof nm, "blk.%u.hc_ffn_inject.weight", il);
            add_t2(tensors, &nt, nm, hc_dim, hc, QWEN4_GGML_BF16, NULL);
        } else {
            snprintf(nm, sizeof nm, "blk.%u.hc_attn_down_inject.weight", il);
            add_t2(tensors, &nt, nm, hc_dim, hc_lr_t + hc, QWEN4_GGML_BF16, NULL);
            snprintf(nm, sizeof nm, "blk.%u.hc_ffn_down_inject.weight", il);
            add_t2(tensors, &nt, nm, hc_dim, hc_lr_t + hc, QWEN4_GGML_BF16, NULL);
        }

        if (is_rec) {
            /* key_dim=64*2=128, val_dim=64*4=256, conv_dim=512 */
            if (c->use_split_tensors) {
                snprintf(nm, sizeof nm, "blk.%u.attn_qkv.weight", il);
                add_t2(tensors, &nt, nm, n_embd, 512, QWEN4_GGML_Q4_K, NULL);
                snprintf(nm, sizeof nm, "blk.%u.attn_gate.weight", il);
                add_t2(tensors, &nt, nm, n_embd, 256, QWEN4_GGML_Q4_K, NULL);
                snprintf(nm, sizeof nm, "blk.%u.ssm_beta.weight", il);
                add_t2(tensors, &nt, nm, n_embd, 4, QWEN4_GGML_BF16, NULL);
                snprintf(nm, sizeof nm, "blk.%u.ssm_alpha.weight", il);
                add_t2(tensors, &nt, nm, n_embd, 4, QWEN4_GGML_BF16, NULL);
            } else {
                snprintf(nm, sizeof nm, "blk.%u.attn_qkv_gate.weight", il);
                add_t2(tensors, &nt, nm, n_embd, 768, QWEN4_GGML_Q6_K, NULL);
                snprintf(nm, sizeof nm, "blk.%u.ssm_beta_alpha.weight", il);
                add_t2(tensors, &nt, nm, n_embd, 8, QWEN4_GGML_BF16, NULL);
            }
            snprintf(nm, sizeof nm, "blk.%u.ssm_conv1d.weight", il);
            add_t2(tensors, &nt, nm, 4, 512, QWEN4_GGML_F32, NULL);
            snprintf(nm, sizeof nm, "blk.%u.ssm_dt.bias", il);
            add_t1(tensors, &nt, nm, 4, QWEN4_GGML_F32, NULL);
            snprintf(nm, sizeof nm, "blk.%u.ssm_a", il);
            add_t1(tensors, &nt, nm, 4, QWEN4_GGML_F32, NULL);
            snprintf(nm, sizeof nm, "blk.%u.ssm_norm.weight", il);
            add_t1(tensors, &nt, nm, 64, QWEN4_GGML_F32, NULL);
            snprintf(nm, sizeof nm, "blk.%u.ssm_out.weight", il);
            add_t2(tensors, &nt, nm, 256, n_embd, QWEN4_GGML_Q4_K, NULL);
        } else {
            /* q_gate_dim=64*4*2=512, k_dim=128, v_dim=128, out_in=256 */
            if (c->use_split_tensors) {
                snprintf(nm, sizeof nm, "blk.%u.attn_qkv.weight", il);
                add_t2(tensors, &nt, nm, n_embd, 768, QWEN4_GGML_Q4_K, NULL);
            } else {
                snprintf(nm, sizeof nm, "blk.%u.attn_q.weight", il);
                add_t2(tensors, &nt, nm, n_embd, 512, QWEN4_GGML_Q4_K, NULL);
                snprintf(nm, sizeof nm, "blk.%u.attn_k.weight", il);
                add_t2(tensors, &nt, nm, n_embd, 128, QWEN4_GGML_Q4_K, NULL);
                snprintf(nm, sizeof nm, "blk.%u.attn_v.weight", il);
                add_t2(tensors, &nt, nm, n_embd, 128, QWEN4_GGML_Q6_K, NULL);
            }
            snprintf(nm, sizeof nm, "blk.%u.attn_output.weight", il);
            add_t2(tensors, &nt, nm, 256, n_embd, QWEN4_GGML_Q4_K, NULL);
            snprintf(nm, sizeof nm, "blk.%u.attn_q_norm.weight", il);
            add_t1(tensors, &nt, nm, 64, QWEN4_GGML_F32, NULL);
            snprintf(nm, sizeof nm, "blk.%u.attn_k_norm.weight", il);
            add_t1(tensors, &nt, nm, 64, QWEN4_GGML_F32, NULL);

            snprintf(nm, sizeof nm, "blk.%u.indexer.q_proj.weight", il);
            add_t2(tensors, &nt, nm, n_embd, 64, QWEN4_GGML_BF16, NULL);
            snprintf(nm, sizeof nm, "blk.%u.indexer.k_proj.weight", il);
            add_t2(tensors, &nt, nm, n_embd, 32, QWEN4_GGML_BF16, NULL);
            snprintf(nm, sizeof nm, "blk.%u.indexer.q_norm.weight", il);
            add_t1(tensors, &nt, nm, 32, QWEN4_GGML_F32, NULL);
            snprintf(nm, sizeof nm, "blk.%u.indexer.k_norm.weight", il);
            add_t1(tensors, &nt, nm, 32, QWEN4_GGML_F32, NULL);
        }

        if (split_mode != 3 && c->n_ple_layers == 1 && il == c->ple_layer) {
            /* ple_emb_dim = 256 * 4 = 1024 */
            snprintf(nm, sizeof nm, "blk.%u.ple_key.weight", il);
            add_t2(tensors, &nt, nm, 1024, hc_dim, QWEN4_GGML_Q4_K, NULL);
            snprintf(nm, sizeof nm, "blk.%u.ple_value.weight", il);
            add_t2(tensors, &nt, nm, 1024, n_embd, QWEN4_GGML_Q4_K, NULL);
            snprintf(nm, sizeof nm, "blk.%u.ple_norm_key.weight", il);
            add_t1(tensors, &nt, nm, hc_dim, QWEN4_GGML_F32, NULL);
            snprintf(nm, sizeof nm, "blk.%u.ple_norm_query.weight", il);
            add_t1(tensors, &nt, nm, hc_dim, QWEN4_GGML_F32, NULL);
            snprintf(nm, sizeof nm, "blk.%u.ple_norm_conv.weight", il);
            add_t1(tensors, &nt, nm, hc_dim, QWEN4_GGML_F32, NULL);
            snprintf(nm, sizeof nm, "blk.%u.ple_conv1d.weight", il);
            if (c->use_split_tensors) {
                add_t3(tensors, &nt, nm, 4, 1, hc_dim, QWEN4_GGML_BF16);
            } else {
                add_t2(tensors, &nt, nm, 4, hc_dim, QWEN4_GGML_BF16, NULL);
            }
        }

        snprintf(nm, sizeof nm, "blk.%u.ffn_gate_inp.weight", il);
        add_t2(tensors, &nt, nm, n_embd, 4, QWEN4_GGML_F32, NULL);
        snprintf(nm, sizeof nm, "blk.%u.ffn_down_exps.weight", il);
        add_t3(tensors, &nt, nm, 256, n_embd, 4, QWEN4_GGML_Q6_K);
        if (c->use_split_tensors) {
            snprintf(nm, sizeof nm, "blk.%u.ffn_gate_up_exps.weight", il);
            add_t3(tensors, &nt, nm, n_embd, 512, 4, QWEN4_GGML_Q4_K);
        } else {
            snprintf(nm, sizeof nm, "blk.%u.ffn_gate_exps.weight", il);
            add_t3(tensors, &nt, nm, n_embd, 256, 4, QWEN4_GGML_Q4_K);
            snprintf(nm, sizeof nm, "blk.%u.ffn_up_exps.weight", il);
            add_t3(tensors, &nt, nm, n_embd, 256, 4, QWEN4_GGML_Q4_K);
        }
        snprintf(nm, sizeof nm, "blk.%u.ffn_gate_inp_shexp.weight", il);
        add_t1(tensors, &nt, nm, n_embd, QWEN4_GGML_F32, NULL);
        snprintf(nm, sizeof nm, "blk.%u.ffn_gate_shexp.weight", il);
        add_t2(tensors, &nt, nm, n_embd, 256, QWEN4_GGML_Q4_K, NULL);
        snprintf(nm, sizeof nm, "blk.%u.ffn_up_shexp.weight", il);
        add_t2(tensors, &nt, nm, n_embd, 256, QWEN4_GGML_Q4_K, NULL);
        snprintf(nm, sizeof nm, "blk.%u.ffn_down_shexp.weight", il);
        add_t2(tensors, &nt, nm, 256, n_embd, QWEN4_GGML_Q6_K, NULL);

        if (il >= n_trunk) {
            snprintf(nm, sizeof nm, "blk.%u.nextn.eh_proj.weight", il);
            add_t2(tensors, &nt, nm, 2 * n_embd, n_embd, QWEN4_GGML_Q4_K, NULL);
            snprintf(nm, sizeof nm, "blk.%u.nextn.enorm.weight", il);
            add_t1(tensors, &nt, nm, n_embd, QWEN4_GGML_F32, NULL);
            snprintf(nm, sizeof nm, "blk.%u.nextn.hnorm.weight", il);
            add_t1(tensors, &nt, nm, hc_dim, QWEN4_GGML_F32, NULL);
            snprintf(nm, sizeof nm, "blk.%u.nextn.hc_head_norm.weight", il);
            add_t1(tensors, &nt, nm, hc_dim, QWEN4_GGML_F32, NULL);
            snprintf(nm, sizeof nm, "blk.%u.nextn.hc_head_down.weight", il);
            add_t2(tensors, &nt, nm, hc_dim, hc_lr, QWEN4_GGML_BF16, NULL);
            snprintf(nm, sizeof nm, "blk.%u.nextn.hc_head_up.weight", il);
            add_t2(tensors, &nt, nm, hc_lr, hc_dim, QWEN4_GGML_BF16, NULL);
        }
    }

    if (split_mode == 1) {
        kv_u32(kv, "split.no", 0); nkv++;
        kv_u32(kv, "split.count", 2); nkv++;
        kv_u32(kv, "split.tensors.count", (uint32_t)(nt + 1)); nkv++;
    }

    *out_nkv = nkv;
    return nt;
}

/* Encode row r (256 elems) into Q5_0, IQ4_NL, Q4_K, Q6_K, or BF16 with unique deterministic values. */
static void fill_ple_row_bytes(uint32_t type, int row_idx, uint8_t *dst_row) {
    uint64_t rb = qwen4_type_row_bytes(type, 256);
    memset(dst_row, 0, (size_t)rb);
    int tag = (row_idx % 11) + 1; /* 1..11 */

    if (type == QWEN4_GGML_BF16) {
        for (int i = 0; i < 256; i++) {
            uint16_t bf = f32_to_bf16((float)tag * 0.5f + (float)(i & 7) * 0.125f);
            dst_row[i * 2]     = (uint8_t)(bf & 0xffu);
            dst_row[i * 2 + 1] = (uint8_t)(bf >> 8);
        }
    } else if (type == QWEN4_GGML_Q5_0) {
        for (int b = 0; b < 8; b++) {
            uint8_t *p = dst_row + b * 22;
            p[0] = (uint8_t)(FP16_HALF & 0xffu); p[1] = (uint8_t)(FP16_HALF >> 8);
            uint32_t qh = (b & 1) ? 0xffffffffu : 0u;
            memcpy(p + 2, &qh, 4);
            for (int j = 0; j < 16; j++) p[6 + j] = (uint8_t)((tag & 15) | (((j + tag) & 15) << 4));
        }
    } else if (type == QWEN4_GGML_IQ4_NL) {
        for (int b = 0; b < 8; b++) {
            uint8_t *p = dst_row + b * 18;
            p[0] = (uint8_t)(FP16_QUARTER & 0xffu); p[1] = (uint8_t)(FP16_QUARTER >> 8);
            for (int j = 0; j < 16; j++) p[2 + j] = (uint8_t)((tag & 15) | (((b + j) & 15) << 4));
        }
    } else if (type == QWEN4_GGML_Q4_K) {
        dst_row[0] = (uint8_t)(FP16_HALF & 0xffu); dst_row[1] = (uint8_t)(FP16_HALF >> 8);
        dst_row[2] = (uint8_t)(FP16_QUARTER & 0xffu); dst_row[3] = (uint8_t)(FP16_QUARTER >> 8);
        for (int s = 0; s < 4; s++) { dst_row[4 + s] = (uint8_t)tag; dst_row[8 + s] = 1u; }
        for (int l = 0; l < 128; l++) dst_row[16 + l] = (uint8_t)(((l + tag) & 15) | (((l * 3 + tag) & 15) << 4));
    } else if (type == QWEN4_GGML_Q6_K) {
        dst_row[208] = (uint8_t)(FP16_HALF & 0xffu); dst_row[209] = (uint8_t)(FP16_HALF >> 8);
        for (int s = 0; s < 16; s++) dst_row[192 + s] = (uint8_t)(int8_t)tag;
        for (int l = 0; l < 128; l++) dst_row[l] = (uint8_t)(((l + tag) & 15) | (((l + 2 * tag) & 15) << 4));
    }
}

static int test_synthetic_ple_and_splits(const char *tmpdir) {
    const uint32_t ple_types[5] = {
        QWEN4_GGML_Q5_0, QWEN4_GGML_IQ4_NL, QWEN4_GGML_Q4_K, QWEN4_GGML_Q6_K, QWEN4_GGML_BF16
    };
    char err[256];

    /* 1. Single-file PLE lazy mmap gather across Q5_0, IQ4_NL, Q4_K, Q6_K, BF16 (+ optional scale) */
    for (int ti = 0; ti < 5; ti++) {
        SynModelCfg cfg = default_syn_cfg();
        cfg.ple_type = ple_types[ti];
        cfg.use_split_tensors = (ti & 1);
        cfg.use_alias_ple_key = (ti == 1);
        cfg.omit_recurrent_arr = (ti == 2);
        cfg.omit_output_weight = (ti == 3);
        cfg.with_ple_scale = (ti == 4);
        cfg.ple_scale_val = 0.25f;

        uint64_t row_b = qwen4_type_row_bytes(cfg.ple_type, 256);
        uint8_t *ple_buf = (uint8_t *)calloc((size_t)cfg.ple_rows, (size_t)row_b);
        CHECK(ple_buf != NULL);
        for (int r = 0; r < (int)cfg.ple_rows; r++) {
            fill_ple_row_bytes(cfg.ple_type, r, ple_buf + (size_t)r * (size_t)row_b);
        }

        ByteBuf kv;
        uint64_t nkv = 0;
        SynTensor *tensors = (SynTensor *)calloc(256, sizeof(SynTensor));
        size_t nt = build_syn_model(&cfg, &kv, &nkv, tensors, ple_buf, &cfg.ple_scale_val, 0);

        char path[1024];
        snprintf(path, sizeof path, "%s/single_t%d.gguf", tmpdir, ti);
        CHECK(write_gguf_file(path, 3, nkv, &kv, tensors, nt, 0) == 0);
        bb_free(&kv);
        free(tensors);

        Qwen4GGUF g;
        CHECK(qwen4_gguf_open(path, &g, err, sizeof err) == QWEN4_ADMIT_OK);
        CHECK(g.per_layer_tok_embd.host_lazy == 1);
        CHECK(g.ple_mmap_bytes == cfg.ple_rows * row_b + (cfg.with_ple_scale ? 4ULL : 0ULL));
        CHECK(g.trunk_gpu_bytes > 0 && g.gpu_resident_weights_bytes == g.trunk_gpu_bytes);
        if (cfg.omit_output_weight) CHECK(g.output_tied == 1);

        /* Compute n-gram PLE rows via host hash (EOS=2 resets window; image_token=5 for embd) */
        int32_t toks[2] = { 10, 12 };
        uint8_t is_embd[2] = { 0, 1 };
        int32_t prev[4] = { 2 /* EOS cut */, 7, 10, -1 };
        int32_t rows[8] = {0};
        CHECK(qwen4_ple_hash_ngram_rows(&g, toks, is_embd, 2, prev, rows) == QWEN4_ADMIT_OK);
        for (int k = 0; k < 8; k++) CHECK(rows[k] >= 0 && rows[k] < (int32_t)cfg.ple_rows);

        float gathered[8 * 256];
        float expected[256];
        CHECK(qwen4_ple_gather_f32(&g, rows, 8, 1, gathered, err, sizeof err) == QWEN4_ADMIT_OK);
        float scale = cfg.with_ple_scale ? 0.25f : 1.0f;
        for (int k = 0; k < 8; k++) {
            CHECK(qwen4_dequant_row_f32(cfg.ple_type,
                                        ple_buf + (size_t)rows[k] * (size_t)row_b,
                                        expected, 256) == 0);
            for (int d = 0; d < 256; d++) {
                CHECK_NEAR(gathered[k * 256 + d], expected[d] * scale, 1e-6);
            }
        }

        /* Out-of-bounds row index preserves destination buffer atomically */
        gathered[0] = 777.0f;
        int32_t bad_rows[2] = { 0, (int32_t)cfg.ple_rows };
        CHECK(qwen4_ple_gather_f32(&g, bad_rows, 2, 1, gathered, err, sizeof err) == QWEN4_ADMIT_BAD_PLE_RANGE);
        CHECK_NEAR(gathered[0], 777.0f, 0.0);
        bad_rows[1] = -1;
        CHECK(qwen4_ple_prefetch_rows(&g, bad_rows, 2) == QWEN4_ADMIT_BAD_PLE_RANGE);

        qwen4_gguf_close(&g);
        free(ple_buf);
    }

    /* 2. Two-shard split GGUF v3 (-00001-of-00002.gguf + -00002-of-00002.gguf) with embedded MTP */
    {
        SynModelCfg cfg = default_syn_cfg();
        cfg.block_count = 5;
        cfg.nextn_layers = 1;
        cfg.ple_type = QWEN4_GGML_IQ4_NL;

        uint64_t row_b = qwen4_type_row_bytes(QWEN4_GGML_IQ4_NL, 256);
        uint8_t *ple_buf = (uint8_t *)calloc((size_t)cfg.ple_rows, (size_t)row_b);
        for (int r = 0; r < (int)cfg.ple_rows; r++) {
            fill_ple_row_bytes(QWEN4_GGML_IQ4_NL, r, ple_buf + (size_t)r * (size_t)row_b);
        }

        ByteBuf kv1, kv2;
        uint64_t nkv1 = 0, nkv2 = 0;
        SynTensor *t1 = (SynTensor *)calloc(256, sizeof(SynTensor));
        SynTensor *t2 = (SynTensor *)calloc(8, sizeof(SynTensor));
        size_t nt1 = build_syn_model(&cfg, &kv1, &nkv1, t1, NULL, NULL, 1);
        size_t nt2 = build_syn_model(&cfg, &kv2, &nkv2, t2, ple_buf, NULL, 2);

        char s1[1024], s2[1024];
        snprintf(s1, sizeof s1, "%s/split-00001-of-00002.gguf", tmpdir);
        snprintf(s2, sizeof s2, "%s/split-00002-of-00002.gguf", tmpdir);
        CHECK(write_gguf_file(s1, 3, nkv1, &kv1, t1, nt1, 0) == 0);
        CHECK(write_gguf_file(s2, 3, nkv2, &kv2, t2, nt2, 0) == 0);
        bb_free(&kv1); bb_free(&kv2); free(t1); free(t2);

        /* Auto-discovery from shard 1 AND from shard 2 */
        Qwen4GGUF g;
        CHECK(qwen4_gguf_open(s1, &g, err, sizeof err) == QWEN4_ADMIT_OK);
        CHECK(g.n_shards == 2 && g.hp.n_layer == 4 && g.hp.n_layer_nextn == 1 && g.hp.n_layer_all == 5);
        CHECK(g.per_layer_tok_embd.shard_idx == 1 && g.mtp_gpu_bytes > 0);
        int32_t r_idx[2] = { 0, 95 };
        float out[512], exp0[256], exp95[256];
        CHECK(qwen4_ple_gather_f32(&g, r_idx, 2, 1, out, err, sizeof err) == QWEN4_ADMIT_OK);
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_IQ4_NL, ple_buf, exp0, 256) == 0);
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_IQ4_NL, ple_buf + 95 * row_b, exp95, 256) == 0);
        for (int d = 0; d < 256; d++) {
            CHECK_NEAR(out[d], exp0[d], 1e-6);
            CHECK_NEAR(out[256 + d], exp95[d], 1e-6);
        }
        qwen4_gguf_close(&g);

        CHECK(qwen4_gguf_open(s2, &g, err, sizeof err) == QWEN4_ADMIT_OK);
        CHECK(g.n_shards == 2 && g.total_tensors == nt1 + nt2);
        qwen4_gguf_close(&g);

        free(ple_buf);
    }

    /* 3. Companion MTP + Companion mmproj attachment & GPU vs PLE budget planning */
    {
        SynModelCfg base_cfg = default_syn_cfg();
        ByteBuf kv_base; uint64_t nkv_base = 0;
        SynTensor *t_base = (SynTensor *)calloc(256, sizeof(SynTensor));
        size_t nt_base = build_syn_model(&base_cfg, &kv_base, &nkv_base, t_base, NULL, NULL, 0);
        char base_path[1024], mtp_path[1024], mm_path[1024];
        snprintf(base_path, sizeof base_path, "%s/base.gguf", tmpdir);
        snprintf(mtp_path, sizeof mtp_path, "%s/mtp.gguf", tmpdir);
        snprintf(mm_path, sizeof mm_path, "%s/mmproj.gguf", tmpdir);
        CHECK(write_gguf_file(base_path, 3, nkv_base, &kv_base, t_base, nt_base, 0) == 0);
        bb_free(&kv_base); free(t_base);

        SynModelCfg mtp_cfg = default_syn_cfg();
        mtp_cfg.block_count = 5;
        mtp_cfg.nextn_layers = 1;
        ByteBuf kv_mtp; uint64_t nkv_mtp = 0;
        SynTensor *t_mtp = (SynTensor *)calloc(64, sizeof(SynTensor));
        size_t nt_mtp = build_syn_model(&mtp_cfg, &kv_mtp, &nkv_mtp, t_mtp, NULL, NULL, 3);
        CHECK(write_gguf_file(mtp_path, 3, nkv_mtp, &kv_mtp, t_mtp, nt_mtp, 0) == 0);
        bb_free(&kv_mtp); free(t_mtp);

        /* Synthetic miniature mmproj */
        ByteBuf kv_mm; bb_init(&kv_mm); uint64_t nkv_mm = 0;
        kv_str(&kv_mm, "general.architecture", "clip"); nkv_mm++;
        kv_str(&kv_mm, "general.type", "mmproj"); nkv_mm++;
        kv_bool(&kv_mm, "clip.has_vision_encoder", 1); nkv_mm++;
        kv_bool(&kv_mm, "clip.use_gelu", 1); nkv_mm++;
        kv_str(&kv_mm, "clip.projector_type", "qwen3vl_merger"); nkv_mm++;
        kv_u32(&kv_mm, "clip.vision.projection_dim", 256); nkv_mm++;
        kv_u32(&kv_mm, "clip.vision.image_size", 64); nkv_mm++;
        kv_u32(&kv_mm, "clip.vision.patch_size", 16); nkv_mm++;
        kv_u32(&kv_mm, "clip.vision.embedding_length", 64); nkv_mm++;
        kv_u32(&kv_mm, "clip.vision.feed_forward_length", 128); nkv_mm++;
        kv_u32(&kv_mm, "clip.vision.block_count", 1); nkv_mm++;
        kv_u32(&kv_mm, "clip.vision.attention.head_count", 4); nkv_mm++;
        kv_u32(&kv_mm, "clip.vision.spatial_merge_size", 2); nkv_mm++;
        float m3[3] = { 0.5f, 0.5f, 0.5f };
        kv_arr_f32(&kv_mm, "clip.vision.image_mean", m3, 3); nkv_mm++;
        kv_arr_f32(&kv_mm, "clip.vision.image_std", m3, 3); nkv_mm++;
        SynTensor t_mm[24]; size_t nt_mm = 0;
        add_t2(t_mm, &nt_mm, "v.patch_embd.weight", 64, 64, QWEN4_GGML_F32, NULL);
        add_t1(t_mm, &nt_mm, "v.patch_embd.bias", 64, QWEN4_GGML_F32, NULL);
        add_t2(t_mm, &nt_mm, "v.position_embd.weight", 64, 16, QWEN4_GGML_F32, NULL);
        add_t1(t_mm, &nt_mm, "v.post_ln.weight", 64, QWEN4_GGML_F32, NULL);
        add_t1(t_mm, &nt_mm, "v.post_ln.bias", 64, QWEN4_GGML_F32, NULL);
        add_t2(t_mm, &nt_mm, "mm.0.weight", 256, 256, QWEN4_GGML_BF16, NULL);
        add_t1(t_mm, &nt_mm, "mm.0.bias", 256, QWEN4_GGML_F32, NULL);
        add_t2(t_mm, &nt_mm, "mm.2.weight", 256, 256, QWEN4_GGML_BF16, NULL);
        add_t1(t_mm, &nt_mm, "mm.2.bias", 256, QWEN4_GGML_F32, NULL);
        add_t1(t_mm, &nt_mm, "v.blk.0.ln1.weight", 64, QWEN4_GGML_F32, NULL);
        add_t1(t_mm, &nt_mm, "v.blk.0.ln1.bias", 64, QWEN4_GGML_F32, NULL);
        add_t1(t_mm, &nt_mm, "v.blk.0.ln2.weight", 64, QWEN4_GGML_F32, NULL);
        add_t1(t_mm, &nt_mm, "v.blk.0.ln2.bias", 64, QWEN4_GGML_F32, NULL);
        add_t2(t_mm, &nt_mm, "v.blk.0.attn_qkv.weight", 64, 192, QWEN4_GGML_BF16, NULL);
        add_t1(t_mm, &nt_mm, "v.blk.0.attn_qkv.bias", 192, QWEN4_GGML_F32, NULL);
        add_t2(t_mm, &nt_mm, "v.blk.0.attn_out.weight", 64, 64, QWEN4_GGML_BF16, NULL);
        add_t1(t_mm, &nt_mm, "v.blk.0.attn_out.bias", 64, QWEN4_GGML_F32, NULL);
        add_t2(t_mm, &nt_mm, "v.blk.0.ffn_up.weight", 64, 128, QWEN4_GGML_BF16, NULL);
        add_t1(t_mm, &nt_mm, "v.blk.0.ffn_up.bias", 128, QWEN4_GGML_F32, NULL);
        add_t2(t_mm, &nt_mm, "v.blk.0.ffn_down.weight", 128, 64, QWEN4_GGML_BF16, NULL);
        add_t1(t_mm, &nt_mm, "v.blk.0.ffn_down.bias", 64, QWEN4_GGML_F32, NULL);
        CHECK(write_gguf_file(mm_path, 3, nkv_mm, &kv_mm, t_mm, nt_mm, 0) == 0);
        bb_free(&kv_mm);

        Qwen4GGUF g;
        CHECK(qwen4_gguf_open(base_path, &g, err, sizeof err) == QWEN4_ADMIT_OK);
        CHECK(qwen4_gguf_attach_mtp(&g, mtp_path, 0, err, sizeof err) == QWEN4_ADMIT_OK);
        CHECK(g.has_companion_mtp == 1 && g.hp.n_layer_nextn == 1 && g.mtp_gpu_bytes > 0);
        CHECK(g.mtp_gpu_bytes < g.mtp_file_tensor_bytes); /* tok_embd & output deduplicated */
        CHECK(qwen4_gguf_attach_mtp(&g, mtp_path, 0, err, sizeof err) == QWEN4_ADMIT_BAD_MTP);

        CHECK(qwen4_gguf_attach_mmproj(&g, mm_path, 0, err, sizeof err) == QWEN4_ADMIT_OK);
        CHECK(g.has_mmproj == 1 && g.mmproj_gpu_bytes > 0);
        CHECK(qwen4_gguf_attach_mmproj(&g, mm_path, 0, err, sizeof err) == QWEN4_ADMIT_BAD_MMPROJ);

        Qwen4MemoryBudget bud;
        CHECK(qwen4_gguf_plan_budget(&g, 64 * 1024 * 1024ULL, 0, 512, 2, 2, 4096, 4096, &bud) == QWEN4_BUDGET_OK);
        CHECK(bud.gpu_resident_weights_bytes == g.trunk_gpu_bytes + g.mtp_gpu_bytes + g.mmproj_gpu_bytes);
        CHECK(bud.ple_mmap_bytes == g.ple_mmap_bytes);
        CHECK(bud.total_checkpoint_bytes == bud.gpu_resident_weights_bytes + bud.ple_mmap_bytes);
        CHECK(qwen4_gguf_plan_budget(&g, bud.gpu_resident_bytes - 1, 0, 512, 2, 2, 4096, 4096, &bud) == QWEN4_BUDGET_GPU_EXCEEDED);
        CHECK(qwen4_gguf_plan_budget(&g, 64 * 1024 * 1024ULL, g.ple_mmap_bytes - 1, 512, 2, 2, 4096, 4096, &bud) == QWEN4_BUDGET_MMAP_EXCEEDED);

        qwen4_gguf_close(&g);
    }

    return 0;
}

/* ---- Test 3: Deterministic Refusal Matrix ---- */

static int run_expect_refusal(const char *tmpdir, int case_id, uint32_t ver,
                              const SynModelCfg *cfg, int trunc_hdr, Qwen4AdmitCode want) {
    ByteBuf kv;
    uint64_t nkv = 0;
    SynTensor *tensors = (SynTensor *)calloc(256, sizeof(SynTensor));
    size_t nt = build_syn_model(cfg, &kv, &nkv, tensors, NULL, &cfg->ple_scale_val, 0);
    char path[1024], err[256];
    snprintf(path, sizeof path, "%s/refuse_%d.gguf", tmpdir, case_id);
    CHECK(write_gguf_file(path, ver, nkv, &kv, tensors, nt, trunc_hdr) == 0);
    bb_free(&kv);
    free(tensors);

    Qwen4GGUF g;
    int got = qwen4_gguf_open(path, &g, err, sizeof err);
    if (got == QWEN4_ADMIT_OK) qwen4_gguf_close(&g);
    if (got != (int)want) {
        fprintf(stderr, "case %d: got=%d (%s) want=%d (%s) err=%s\n",
                case_id, got, qwen4_admit_code_name((Qwen4AdmitCode)got),
                (int)want, qwen4_admit_code_name(want), err);
    }
    CHECK(got == (int)want);
    return 0;
}

static int test_refusals(const char *tmpdir) {
    SynModelCfg c;

    /* GGUF v2 refused */
    c = default_syn_cfg();
    CHECK(run_expect_refusal(tmpdir, 1, 2, &c, 0, QWEN4_ADMIT_BAD_GGUF_VERSION) == 0);

    /* Wrong architecture refused */
    c = default_syn_cfg(); c.arch = "llama";
    CHECK(run_expect_refusal(tmpdir, 2, 3, &c, 0, QWEN4_ADMIT_BAD_ARCH) == 0);

    /* hc_count <= 1 refused */
    c = default_syn_cfg(); c.hc_count = 1;
    CHECK(run_expect_refusal(tmpdir, 3, 3, &c, 0, QWEN4_ADMIT_BAD_HC) == 0);

    /* hc_lowrank == 0 refused */
    c = default_syn_cfg(); c.hc_lowrank = 0;
    CHECK(run_expect_refusal(tmpdir, 4, 3, &c, 0, QWEN4_ADMIT_BAD_HC) == 0);

    /* compress_ratio == 1 refused */
    c = default_syn_cfg(); c.compress_qsa = 1;
    CHECK(run_expect_refusal(tmpdir, 5, 3, &c, 0, QWEN4_ADMIT_BAD_COMPRESS_RATIO) == 0);

    /* top_k % compress_ratio != 0 refused */
    c = default_syn_cfg(); c.compress_qsa = 3; c.top_k = 8;
    CHECK(run_expect_refusal(tmpdir, 6, 3, &c, 0, QWEN4_ADMIT_BAD_COMPRESS_RATIO) == 0);

    /* Non-zero compress_ratio on recurrent layer refused */
    c = default_syn_cfg(); c.compress_recr = 4;
    CHECK(run_expect_refusal(tmpdir, 7, 3, &c, 0, QWEN4_ADMIT_BAD_COMPRESS_RATIO) == 0);

    /* n_ple > 1 refused */
    c = default_syn_cfg(); c.n_ple_layers = 2;
    CHECK(run_expect_refusal(tmpdir, 8, 3, &c, 0, QWEN4_ADMIT_BAD_PLE_COUNT) == 0);

    /* ple_layer on full-attention layer (blk.3) refused */
    c = default_syn_cfg(); c.ple_layer = 3;
    CHECK(run_expect_refusal(tmpdir, 9, 3, &c, 0, QWEN4_ADMIT_BAD_PLE_LAYER) == 0);

    /* ple_layer >= n_layer refused */
    c = default_syn_cfg(); c.ple_layer = 4;
    CHECK(run_expect_refusal(tmpdir, 10, 3, &c, 0, QWEN4_ADMIT_BAD_PLE_LAYER) == 0);

    /* ple_head_offsets[h] + ple_head_vocab_sizes[h] > INT32_MAX refused */
    c = default_syn_cfg();
    c.ple_head_offset_last = (uint64_t)INT32_MAX - 5ULL;
    c.ple_head_vocab_last = 10ULL;
    CHECK(run_expect_refusal(tmpdir, 11, 3, &c, 0, QWEN4_ADMIT_BAD_PLE_RANGE) == 0);

    /* ple_rows < ple_min_rows refused */
    c = default_syn_cfg();
    c.ple_rows = 79; /* ple_min_rows = 60 + 20 = 80 */
    CHECK(run_expect_refusal(tmpdir, 12, 3, &c, 0, QWEN4_ADMIT_BAD_PLE_RANGE) == 0);

    /* Non-F32 per_layer_token_embd.scale refused */
    c = default_syn_cfg();
    c.with_ple_scale = 1;
    c.ple_scale_type = QWEN4_GGML_BF16;
    CHECK(run_expect_refusal(tmpdir, 13, 3, &c, 0, QWEN4_ADMIT_BAD_TENSOR_SCHEMA) == 0);

    /* Truncated payload refused in full mode, admitted in header_only mode, and gather refused in header_only mode */
    c = default_syn_cfg();
    CHECK(run_expect_refusal(tmpdir, 14, 3, &c, 1, QWEN4_ADMIT_BAD_TENSOR_EXTENT) == 0);
    {
        char path[1024], err[256];
        snprintf(path, sizeof path, "%s/refuse_14.gguf", tmpdir);
        Qwen4OpenOpts opts = { path, NULL, 0, 1, 0 };
        Qwen4GGUF g;
        CHECK(qwen4_gguf_open_ex(&opts, &g, err, sizeof err) == QWEN4_ADMIT_OK);
        int32_t r0 = 0;
        float dst[256];
        CHECK(qwen4_ple_gather_f32(&g, &r0, 1, 1, dst, err, sizeof err) == QWEN4_ADMIT_BAD_TENSOR_EXTENT);
        qwen4_gguf_close(&g);
    }

#ifdef QWEN4_LINK_COAX_ADMIT
    /* Verify C<->Coax #authority admission & budget ABI parity */
    {
        coax_t_Qwen4ShardInput sh;
        memset(&sh, 0, sizeof sh);
        sh.shard_count = 1;
        sh.shard_tensor_counts.e[0] = 882;
        coax_t_Qwen4Hparams chp;
        memset(&chp, 0, sizeof chp);
        chp.n_layer = 40;
        chp.context_length = 1048576;
        chp.n_embd = 2048;
        chp.n_vocab = 248320;
        chp.n_head = 16;
        chp.n_head_kv = 2;
        chp.key_length = 256;
        chp.value_length = 256;
        chp.rope_dim = 64;
        chp.rope_sections.e[0] = 11;
        chp.rope_sections.e[1] = 11;
        chp.rope_sections.e[2] = 10;
        chp.rope_sections.e[3] = 0;
        chp.n_expert = 256;
        chp.n_expert_used = 8;
        chp.n_ff_exp = 512;
        chp.n_ff_shexp = 512;
        chp.ssm_conv_kernel = 4;
        chp.ssm_state_size = 128;
        chp.ssm_group_count = 16;
        chp.ssm_dt_rank = 32;
        chp.ssm_inner_size = 4096;
        chp.hc_count = 4;
        chp.hc_lowrank = 256;
        chp.indexer_head_count = 4;
        chp.indexer_key_length = 128;
        chp.indexer_top_k = 2048;
        for (int i = 0; i < 40; i++) {
            chp.is_recurrent.e[i] = ((i + 1) % 4 != 0);
            chp.compress_ratios.e[i] = chp.is_recurrent.e[i] ? 0 : 4;
        }
        chp.n_ple = 1;
        chp.ple_layer = 1;
        chp.ple_ngram_size = 3;
        chp.ple_heads_per_ngram = 8;
        chp.ple_conv_kernel = 4;
        chp.ple_head_dim = 128;
        chp.ple_eos_token_id = 248044;
        chp.ple_image_token_id = 248056;
        chp.ple_multipliers_len = 3;
        chp.ple_offsets_len = 16;
        chp.ple_vocabs_len = 16;
        chp.ple_layer_multipliers.e[0] = 439971;
        chp.ple_layer_multipliers.e[1] = 861221;
        chp.ple_layer_multipliers.e[2] = 135379;
        for (int h = 0; h < 16; h++) {
            chp.ple_head_offsets.e[h] = h * 10000000LL;
            chp.ple_head_vocab_sizes.e[h] = 10000000LL;
        }
        chp.ple_rows = 160003584;

        coax_t_Qwen4AdmitPlan plan = qwen4_admit_gguf(3, 1, sh, chp);
        CHECK(plan.status == COAX_Qwen4AdmitStatus_ok && plan.hc_dim == 8192 && plan.ple_n_heads == 16);

        coax_t_Qwen4BudgetSpec bspec;
        memset(&bspec, 0, sizeof bspec);
        bspec.gpu_vram_limit_bytes = 32LL * 1024 * 1024 * 1024;
        bspec.host_mmap_limit_bytes = 0;
        bspec.trunk_gpu_bytes = 21916594688LL;
        bspec.mtp_gpu_bytes = 574721024LL;
        bspec.mmproj_gpu_bytes = 902802368LL;
        bspec.kv_cache_gpu_bytes = qwen4_hybrid_state_bytes(chp, 8192, 2, 2);
        bspec.scratch_gpu_bytes = 512LL * 1024 * 1024;
        bspec.margin_gpu_bytes = 512LL * 1024 * 1024;
        bspec.ple_mmap_bytes = 14080315392LL;
        coax_t_Qwen4Budget bud = qwen4_admit_budget(bspec);
        CHECK(bud.status == COAX_Qwen4BudgetStatus_ok && bud.ple_mmap_bytes == 14080315392LL);

        chp.hc_count = 1;
        CHECK(qwen4_admit_gguf(3, 1, sh, chp).status == (uint8_t)QWEN4_ADMIT_BAD_HC);
    }
#endif

    return 0;
}

/* ---- Test 4: Real HuggingFace 24MB/4MB GGUF headers & companion MTP / mmproj ---- */

static int file_exists(const char *p) {
    struct stat st;
    return p && p[0] && stat(p, &st) == 0 && st.st_size >= 64;
}

static int test_real_headers_and_models(const char *headers_dir, const char *models_dir) {
    char q4km_path[1024], s1_path[1024], s2_path[1024], err[512];
    snprintf(q4km_path, sizeof q4km_path, "%s/q4km_head_24m.bin", headers_dir);
    snprintf(s1_path, sizeof s1_path, "%s/udiq2xs_s1_head_24m.bin", headers_dir);
    snprintf(s2_path, sizeof s2_path, "%s/udiq2xs_s2_head_4m.bin", headers_dir);

    CHECK(file_exists(q4km_path));
    CHECK(file_exists(s1_path));
    CHECK(file_exists(s2_path));

    /* 1. ggml-org Qwen4-35B-A3B-Q4_K_M header + real Q6_K row dequantization */
    Qwen4GGUF q4;
    Qwen4OpenOpts opts_q4 = { q4km_path, NULL, 0, 1, 0 };
    CHECK(qwen4_gguf_open_ex(&opts_q4, &q4, err, sizeof err) == QWEN4_ADMIT_OK);
    CHECK(q4.n_shards == 1 && q4.total_tensors == 882);
    CHECK(q4.hp.n_layer == 40 && q4.hp.n_layer_nextn == 0 && q4.hp.n_layer_all == 40);
    CHECK(q4.hp.context_length == 1048576 && q4.hp.n_embd == 2048 && q4.hp.n_vocab == 248320);
    CHECK(q4.hp.hc_count == 4 && q4.hp.hc_lowrank == 256 && q4.hp.hc_dim == 8192);
    CHECK(q4.hp.indexer_head_count == 4 && q4.hp.indexer_key_length == 128 && q4.hp.indexer_top_k == 2048);
    CHECK(q4.hp.indexer_kpool == 4);
    CHECK(q4.hp.n_ple == 1 && q4.hp.ple_layer == 1 && q4.hp.ple_n_heads == 16 && q4.hp.ple_head_dim == 128);
    CHECK(q4.hp.ple_min_rows == 160003086 && q4.hp.ple_rows == 160003584);
    CHECK(q4.per_layer_tok_embd.type == QWEN4_GGML_Q5_0 && q4.per_layer_tok_embd.host_lazy == 1);
    CHECK(q4.trunk_gpu_bytes == 21916594688ULL);
    CHECK(q4.ple_mmap_bytes == 14080315392ULL);
    CHECK(q4.layers[1].ple_key.present && q4.layers[1].ple_conv1d.present);
    CHECK(q4.layers[3].indexer_q_proj.present && !q4.layers[0].indexer_q_proj.present);

    /* Dequantize first row of real output.weight (Q6_K, offset=11,005,056 < 24 MiB) */
    {
        const uint8_t *row0 = q4.shards[0].map + q4.output.offset;
        float row_f32[2048];
        CHECK(q4.output.offset + 2048 / 256 * 210 <= q4.shards[0].file_size);
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q6_K, row0, row_f32, 2048) == 0);
        double energy = 0.0;
        for (int i = 0; i < 2048; i++) {
            CHECK(isfinite(row_f32[i]));
            energy += (double)row_f32[i] * (double)row_f32[i];
        }
        CHECK(energy > 0.0);
    }

    /* Optional real companion MTP & mmproj GGUF verification (full file mode!) */
    if (models_dir && models_dir[0]) {
        char mtp_real[1024], mm_real[1024];
        snprintf(mtp_real, sizeof mtp_real, "%s/mtp-Qwen4-35B-A3B-Q4_K_M.gguf", models_dir);
        snprintf(mm_real, sizeof mm_real, "%s/mmproj-Qwen4-35B-A3B-BF16.gguf", models_dir);
        if (file_exists(mtp_real)) {
            CHECK(qwen4_gguf_attach_mtp(&q4, mtp_real, 0, err, sizeof err) == QWEN4_ADMIT_OK);
            CHECK(q4.mtp_gpu_bytes == 574721024ULL);
            CHECK(q4.mtp_file_tensor_bytes == 1277963264ULL);
            CHECK(q4.layers[40].nextn.eh_proj.present && q4.layers[40].nextn.eh_proj.data != NULL);
            float eh0[4096];
            CHECK(qwen4_dequant_row_f32(q4.layers[40].nextn.eh_proj.type,
                                        q4.layers[40].nextn.eh_proj.data, eh0, 4096) == 0);
            CHECK(isfinite(eh0[0]) && isfinite(eh0[4095]));
            printf("  [real] attached companion MTP: unique_blk=%llu B (%.2f MiB)\n",
                   (unsigned long long)q4.mtp_gpu_bytes, (double)q4.mtp_gpu_bytes / (1024.0 * 1024.0));
        }
        if (file_exists(mm_real)) {
            CHECK(qwen4_gguf_attach_mmproj(&q4, mm_real, 0, err, sizeof err) == QWEN4_ADMIT_OK);
            CHECK(q4.mmproj.hp.block_count == 27 && q4.mmproj.hp.projection_dim == 2048);
            CHECK(q4.mmproj.patch_embd_weight_1.present == 1);
            CHECK(q4.mmproj_gpu_bytes == 902802368ULL);
            printf("  [real] attached companion mmproj: %llu B (%.2f MiB), 27 vision blocks\n",
                   (unsigned long long)q4.mmproj_gpu_bytes, (double)q4.mmproj_gpu_bytes / (1024.0 * 1024.0));
        }
    }

    Qwen4MemoryBudget bud32;
    CHECK(qwen4_gguf_plan_budget(&q4, 32ULL * 1024 * 1024 * 1024, 0, 8192, 2, 2,
                                 512ULL * 1024 * 1024, 512ULL * 1024 * 1024, &bud32) == QWEN4_BUDGET_OK);
    printf("  [real] ggml-org Q4_K_M admitted: gpu_resident=%llu B (%.2f GiB), ple_mmap=%llu B (%.2f GiB)\n",
           (unsigned long long)bud32.gpu_resident_bytes,
           (double)bud32.gpu_resident_bytes / (1024.0 * 1024.0 * 1024.0),
           (unsigned long long)bud32.ple_mmap_bytes,
           (double)bud32.ple_mmap_bytes / (1024.0 * 1024.0 * 1024.0));
    qwen4_gguf_close(&q4);

    /* 2. Unsloth 2-shard UD-IQ2_XS headers + real IQ4_NL PLE row gather from shard 2 prefix */
    const char *shards[2] = { s1_path, s2_path };
    Qwen4OpenOpts opts_ud = { NULL, shards, 2, 1, 0 };
    Qwen4GGUF ud;
    CHECK(qwen4_gguf_open_ex(&opts_ud, &ud, err, sizeof err) == QWEN4_ADMIT_OK);
    CHECK(ud.n_shards == 2 && ud.total_tensors == 912);
    CHECK(ud.hp.n_layer == 40 && ud.hp.n_layer_nextn == 1 && ud.hp.n_layer_all == 41);
    CHECK(ud.per_layer_tok_embd.shard_idx == 1 && ud.per_layer_tok_embd.type == QWEN4_GGML_IQ4_NL);
    CHECK(ud.trunk_gpu_bytes + ud.mtp_gpu_bytes == 12943101440ULL);
    CHECK(ud.ple_mmap_bytes == 11520258048ULL);

    /* Shard 2 (4 MiB) contains the first >58,000 real IQ4_NL PLE rows starting at data_offset=192! */
    {
        const uint8_t *s2_ple = ud.shards[1].map + ud.per_layer_tok_embd.offset;
        CHECK(ud.per_layer_tok_embd.offset + 100 * 72 <= ud.shards[1].file_size);
        float ple_row[128];
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_IQ4_NL, s2_ple + 42 * 72, ple_row, 128) == 0);
        double e = 0.0;
        for (int i = 0; i < 128; i++) {
            CHECK(isfinite(ple_row[i]));
            e += (double)ple_row[i] * (double)ple_row[i];
        }
        CHECK(e > 0.0);
    }
    printf("  [real] Unsloth 2-shard UD-IQ2_XS admitted: gpu_weights=%llu B (%.2f GiB), ple_mmap=%llu B (%.2f GiB)\n",
           (unsigned long long)ud.gpu_resident_weights_bytes,
           (double)ud.gpu_resident_weights_bytes / (1024.0 * 1024.0 * 1024.0),
           (unsigned long long)ud.ple_mmap_bytes,
           (double)ud.ple_mmap_bytes / (1024.0 * 1024.0 * 1024.0));
    qwen4_gguf_close(&ud);

    /* 3. Full 34 GiB Qwen4-35B-A3B-Q4_K_M.gguf lazy-mmap open + 16-head n-gram PLE gather (header_only=0!) */
    if (models_dir && models_dir[0]) {
        char full_q4_path[1024];
        snprintf(full_q4_path, sizeof full_q4_path, "%s/Qwen4-35B-A3B-Q4_K_M.gguf", models_dir);
        struct stat fst;
        if (stat(full_q4_path, &fst) == 0 && (uint64_t)fst.st_size >= 34000000000ULL) {
            Qwen4GGUF full_q4;
            CHECK(qwen4_gguf_open(full_q4_path, &full_q4, err, sizeof err) == QWEN4_ADMIT_OK);
            CHECK(full_q4.header_only == 0 && full_q4.per_layer_tok_embd.data != NULL);
            CHECK(full_q4.per_layer_tok_embd.host_lazy == 1);
            const int32_t toks[2] = { 151644, 872 };
            const uint8_t is_embd[2] = { 0, 0 };
            const int32_t prev[4] = { -1, -1, -1, 151644 };
            int32_t rows[32];
            CHECK(qwen4_ple_hash_ngram_rows(&full_q4, toks, is_embd, 2, prev, rows) == 0);
            for (int r = 0; r < 32; r++) {
                CHECK(rows[r] >= 0 && rows[r] < (int32_t)full_q4.hp.ple_rows);
            }
            float ple_f32[32 * 128];
            CHECK(qwen4_ple_gather_f32(&full_q4, rows, 32, 1, ple_f32, err, sizeof err) == QWEN4_ADMIT_OK);
            double ple_energy = 0.0;
            for (int i = 0; i < 32 * 128; i++) {
                CHECK(isfinite(ple_f32[i]));
                ple_energy += (double)ple_f32[i] * (double)ple_f32[i];
            }
            CHECK(ple_energy > 0.0);
            printf("  [real] full 34 GiB Q4_K_M lazy-mmap PLE gather: 32 Q5_0 rows (%.4f L2^2)\n", ple_energy);
            qwen4_gguf_close(&full_q4);
        }
    }

    return 0;
}

/* ---- Test 5: GGUF v3 MoE-LoRA split->fused 2D fusion, 3D routed MoE, & optional MTP skip ---- */

static int test_lora_split_fusion_and_3d_moe(const char *tmpdir) {
    char base_path[1024], lora_path[1024], err[512];
    snprintf(base_path, sizeof base_path, "%s/fused_base.gguf", tmpdir);
    snprintf(lora_path, sizeof lora_path, "%s/moe_lora_v3.gguf", tmpdir);

    /* Build a fused-tensor 4-layer Qwen4 GGUF (hc_attn_down_inject, attn_qkv_gate, ssm_beta_alpha, 3D ffn_*_exps) */
    SynModelCfg cfg = default_syn_cfg();
    cfg.use_split_tensors = 0;
    ByteBuf bkv;
    uint64_t bnkv = 0;
    SynTensor *bt = (SynTensor *)calloc(256, sizeof(SynTensor));
    CHECK(bt != NULL);
    size_t bnt = build_syn_model(&cfg, &bkv, &bnkv, bt, NULL, NULL, 0);
    CHECK(write_gguf_file(base_path, 3, bnkv, &bkv, bt, bnt, 0) == 0);
    bb_free(&bkv);
    free(bt);

    Qwen4GGUF base;
    CHECK(qwen4_gguf_open(base_path, &base, err, sizeof err) == QWEN4_ADMIT_OK);
    CHECK(base.layers[0].hc_attn_down_inject.present && !base.layers[0].hc_attn_down.present);
    CHECK(base.layers[0].attn_qkv_gate.present && !base.layers[0].attn_qkv.present);
    CHECK(base.layers[0].ssm_beta_alpha.present && !base.layers[0].ssm_beta.present);
    CHECK(base.layers[0].ffn_gate_exps.present && base.layers[0].ffn_gate_exps.ndims == 3);

    /* Build GGUF v3 adapter matching pt_qwen4_export_lora_gguf:
       - split blk.0.hc_attn_down (1024->64, r=4) + blk.0.hc_attn_inject (1024->4, r=4) -> fused 1024->68 (r=8)
       - split blk.0.ssm_beta (256->4, r=4) + blk.0.ssm_alpha (256->4, r=4) -> fused 256->8 (r=8)
       - 3D routed blk.0.ffn_gate_exps (256->256x4, r_exp=2) with psionic.lora.alpha_exp = 8.0
       - companion MTP blk.4.attn_q (256->512, r=4) cleanly skipped since base has n_layer_all == 4 */
    const int r_attn = 4, r_exp = 2, n_exp = 4;
    const float alpha_attn = 16.0f, alpha_exp = 8.0f, user_scale = 0.5f;
    float hc_dn_a[4 * 1024], hc_dn_b[64 * 4], hc_in_a[4 * 1024], hc_in_b[4 * 4];
    float ba_b_a[4 * 256], ba_b_b[4 * 4], ba_a_a[4 * 256], ba_a_b[4 * 4];
    float exp_a[4 * 2 * 256], exp_b[4 * 256 * 2];
    float mtp_a[4 * 256], mtp_b[512 * 4];

    for (size_t i = 0; i < sizeof(hc_dn_a) / 4; i++) hc_dn_a[i] = 0.01f * (float)((int)(i % 13) - 6);
    for (size_t i = 0; i < sizeof(hc_dn_b) / 4; i++) hc_dn_b[i] = 0.02f * (float)((int)(i % 11) - 5);
    for (size_t i = 0; i < sizeof(hc_in_a) / 4; i++) hc_in_a[i] = 0.03f * (float)((int)(i % 7) - 3);
    for (size_t i = 0; i < sizeof(hc_in_b) / 4; i++) hc_in_b[i] = 0.04f * (float)((int)(i % 5) - 2);
    for (size_t i = 0; i < sizeof(ba_b_a) / 4; i++)  ba_b_a[i]  = 0.05f * (float)((int)(i % 9) - 4);
    for (size_t i = 0; i < sizeof(ba_b_b) / 4; i++)  ba_b_b[i]  = 0.06f * (float)((int)(i % 7) - 3);
    for (size_t i = 0; i < sizeof(ba_a_a) / 4; i++)  ba_a_a[i]  = -0.02f * (float)((int)(i % 11) - 5);
    for (size_t i = 0; i < sizeof(ba_a_b) / 4; i++)  ba_a_b[i]  = 0.07f * (float)((int)(i % 5) - 2);
    for (size_t i = 0; i < sizeof(exp_a) / 4; i++)   exp_a[i]   = 0.015f * (float)((int)(i % 17) - 8);
    for (size_t i = 0; i < sizeof(exp_b) / 4; i++)   exp_b[i]   = 0.025f * (float)((int)(i % 13) - 6);
    for (size_t i = 0; i < sizeof(mtp_a) / 4; i++)   mtp_a[i]   = 0.01f;
    for (size_t i = 0; i < sizeof(mtp_b) / 4; i++)   mtp_b[i]   = 0.01f;

    ByteBuf lkv;
    bb_init(&lkv);
    uint64_t lnkv = 0;
    kv_str(&lkv, "general.architecture", "qwen4exp"); lnkv++;
    kv_str(&lkv, "general.type", "adapter"); lnkv++;
    kv_str(&lkv, "adapter.type", "lora"); lnkv++;
    kv_f32(&lkv, "adapter.lora.alpha", alpha_attn); lnkv++;
    kv_f32(&lkv, "psionic.lora.alpha_exp", alpha_exp); lnkv++;
    kv_u32(&lkv, "general.alignment", 32); lnkv++;

    SynTensor lt[16];
    size_t lnt = 0;
    add_t2(lt, &lnt, "blk.0.hc_attn_down.weight.lora_a",   1024, r_attn, QWEN4_GGML_F32, hc_dn_a);
    add_t2(lt, &lnt, "blk.0.hc_attn_down.weight.lora_b",   r_attn, 64,   QWEN4_GGML_F32, hc_dn_b);
    add_t2(lt, &lnt, "blk.0.hc_attn_inject.weight.lora_a", 1024, r_attn, QWEN4_GGML_F32, hc_in_a);
    add_t2(lt, &lnt, "blk.0.hc_attn_inject.weight.lora_b", r_attn, 4,    QWEN4_GGML_F32, hc_in_b);
    add_t2(lt, &lnt, "blk.0.ssm_beta.weight.lora_a",       256,  r_attn, QWEN4_GGML_F32, ba_b_a);
    add_t2(lt, &lnt, "blk.0.ssm_beta.weight.lora_b",       r_attn, 4,    QWEN4_GGML_F32, ba_b_b);
    add_t2(lt, &lnt, "blk.0.ssm_alpha.weight.lora_a",      256,  r_attn, QWEN4_GGML_F32, ba_a_a);
    add_t2(lt, &lnt, "blk.0.ssm_alpha.weight.lora_b",      r_attn, 4,    QWEN4_GGML_F32, ba_a_b);
    add_t3p(lt, &lnt, "blk.0.ffn_gate_exps.weight.lora_a", 256,  r_exp, n_exp, QWEN4_GGML_F32, exp_a);
    add_t3p(lt, &lnt, "blk.0.ffn_gate_exps.weight.lora_b", r_exp, 256,  n_exp, QWEN4_GGML_F32, exp_b);
    add_t2(lt, &lnt, "blk.4.attn_q.weight.lora_a",         256,  r_attn, QWEN4_GGML_F32, mtp_a);
    add_t2(lt, &lnt, "blk.4.attn_q.weight.lora_b",         r_attn, 512,  QWEN4_GGML_F32, mtp_b);
    CHECK(write_gguf_file(lora_path, 3, lnkv, &lkv, lt, lnt, 0) == 0);
    bb_free(&lkv);

    Qwen4LoraAdapter ad;
    CHECK(qwen4_lora_load_file(lora_path, user_scale, &base, &ad, err, sizeof err) == 0);
    CHECK(ad.n_pairs == 3 && ad.skipped_mtp_pairs == 1);
    CHECK_NEAR(ad.alpha, alpha_attn, 1e-6);
    CHECK_NEAR(ad.alpha_exp, alpha_exp, 1e-6);

    /* Verify fused blk.0.hc_attn_down_inject.weight produces exact [y_down; y_inject] for arbitrary x! */
    const Qwen4LoraPair *p_hc = NULL, *p_ba = NULL, *p_ex = NULL;
    for (int i = 0; i < ad.n_pairs; i++) {
        if (!strcmp(ad.pairs[i].target_name, "blk.0.hc_attn_down_inject.weight")) p_hc = &ad.pairs[i];
        else if (!strcmp(ad.pairs[i].target_name, "blk.0.ssm_beta_alpha.weight")) p_ba = &ad.pairs[i];
        else if (!strcmp(ad.pairs[i].target_name, "blk.0.ffn_gate_exps.weight"))  p_ex = &ad.pairs[i];
    }
    CHECK(p_hc && p_hc->ndims == 2 && p_hc->n_experts == 1 && p_hc->in_dim == 1024 && p_hc->out_dim == 68 && p_hc->rank == 8 && p_hc->rank_pad == 32);
    CHECK(p_ba && p_ba->ndims == 2 && p_ba->n_experts == 1 && p_ba->in_dim == 256  && p_ba->out_dim == 8  && p_ba->rank == 8 && p_ba->rank_pad == 32);
    CHECK(p_ex && p_ex->ndims == 3 && p_ex->n_experts == 4 && p_ex->in_dim == 256  && p_ex->out_dim == 256 && p_ex->rank == 2 && p_ex->rank_pad == 8);

    float x_hc[1024];
    for (int j = 0; j < 1024; j++) x_hc[j] = 0.05f * (float)((j % 19) - 9);
    float u_f[32] = {0};
    for (int r = 0; r < 32; r++) {
        float acc = 0.0f;
        for (int j = 0; j < 1024; j++) acc += p_hc->a_pad[r * 1024 + j] * x_hc[j];
        u_f[r] = acc;
    }
    const float sc_attn = user_scale * (alpha_attn / (float)r_attn);
    for (int o = 0; o < 68; o++) {
        float got = 0.0f;
        for (int r = 0; r < 32; r++) got += p_hc->b_pad[o * 32 + r] * u_f[r];
        float want = 0.0f;
        if (o < 64) {
            for (int r = 0; r < 4; r++) {
                float u = 0.0f;
                for (int j = 0; j < 1024; j++) u += hc_dn_a[r * 1024 + j] * x_hc[j];
                want += (sc_attn * hc_dn_b[o * 4 + r]) * u;
            }
        } else {
            int oi = o - 64;
            for (int r = 0; r < 4; r++) {
                float u = 0.0f;
                for (int j = 0; j < 1024; j++) u += hc_in_a[r * 1024 + j] * x_hc[j];
                want += (sc_attn * hc_in_b[oi * 4 + r]) * u;
            }
        }
        CHECK_NEAR(got, want, 1e-5);
    }

    /* Verify 3D routed MoE expert slice e=2 matches user_scale * (alpha_exp / r_exp) * B_2 @ (A_2 @ x)! */
    const float sc_exp = user_scale * (alpha_exp / (float)r_exp);
    for (int ex = 0; ex < 4; ex++) {
        int rp = p_ex->rank_pad;
        float u_e[32] = {0};
        const float *ae_pad = p_ex->a_pad + (size_t)ex * (size_t)rp * 256u;
        const float *be_pad = p_ex->b_pad + (size_t)ex * 256u * (size_t)rp;
        for (int r = 0; r < rp; r++) {
            float acc = 0.0f;
            for (int j = 0; j < 256; j++) acc += ae_pad[r * 256 + j] * x_hc[j];
            u_e[r] = acc;
        }
        for (int o = 0; o < 256; o++) {
            float got = 0.0f;
            for (int r = 0; r < rp; r++) got += be_pad[o * rp + r] * u_e[r];
            float want = 0.0f;
            for (int r = 0; r < r_exp; r++) {
                float u = 0.0f;
                for (int j = 0; j < 256; j++) u += exp_a[(ex * r_exp + r) * 256 + j] * x_hc[j];
                want += (sc_exp * exp_b[(ex * 256 + o) * r_exp + r]) * u;
            }
            CHECK_NEAR(got, want, 1e-5);
        }
    }

    qwen4_lora_free(&ad);
    qwen4_gguf_close(&base);
    return 0;
}

/* Verify Spellbreaker-style PEFT Safetensors attention-only LoRA loading (`Issue #1205`):
   - `base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_{A,B}.weight`
     folds cleanly into slot 0 of fused `blk.0.attn_qkv_gate.weight` (leaving `attn_gate` untouched).
   - `base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_{A,B}.weight`
     binds directly to `blk.0.ssm_out.weight` with default scale `1.0` (`alpha == 0 -> r`). */
static int test_spellbreaker_safetensors_attention_lora(const char *tmpdir) {
    char base_path[1024], st_path[1024], err[512];
    snprintf(base_path, sizeof base_path, "%s/sb_base.gguf", tmpdir);
    snprintf(st_path, sizeof st_path, "%s/adapter_model.safetensors", tmpdir);

    SynModelCfg cfg = default_syn_cfg();
    cfg.use_split_tensors = 0;
    ByteBuf bkv;
    uint64_t bnkv = 0;
    SynTensor *bt = (SynTensor *)calloc(256, sizeof(SynTensor));
    CHECK(bt != NULL);
    size_t bnt = build_syn_model(&cfg, &bkv, &bnkv, bt, NULL, NULL, 0);
    CHECK(write_gguf_file(base_path, 3, bnkv, &bkv, bt, bnt, 0) == 0);
    bb_free(&bkv);
    free(bt);

    Qwen4GGUF base;
    CHECK(qwen4_gguf_open(base_path, &base, err, sizeof err) == 0);
    CHECK(base.layers[0].attn_qkv_gate.present && !base.layers[0].attn_qkv.present);
    CHECK(base.layers[0].ssm_out.present);

    const int r = 4;
    const int d_in = (int)base.hp.n_embd;               /* 256 */
    const int ssm_inner = (int)base.hp.ssm_inner_size;  /* 256 */
    const int conv_dim = ssm_inner + 2 * (int)base.hp.ssm_group_count * (int)base.hp.ssm_state_size; /* 512 */
    const int total_qkvg = conv_dim + ssm_inner;        /* 768 */

    float *qkv_a = (float *)calloc((size_t)r * (size_t)d_in, sizeof(float));
    float *qkv_b = (float *)calloc((size_t)conv_dim * (size_t)r, sizeof(float));
    float *out_a = (float *)calloc((size_t)r * (size_t)ssm_inner, sizeof(float));
    float *out_b = (float *)calloc((size_t)d_in * (size_t)r, sizeof(float));
    CHECK(qkv_a && qkv_b && out_a && out_b);

    for (int i = 0; i < r * d_in; i++) qkv_a[i] = ((i % 9) - 4) * 0.03f;
    for (int i = 0; i < conv_dim * r; i++) qkv_b[i] = ((i % 7) - 3) * 0.02f;
    for (int i = 0; i < r * ssm_inner; i++) out_a[i] = ((i % 5) - 2) * 0.04f;
    for (int i = 0; i < d_in * r; i++) out_b[i] = ((i % 11) - 5) * 0.015f;

    uint64_t b0 = (uint64_t)r * (uint64_t)d_in * 4u;
    uint64_t b1 = (uint64_t)conv_dim * (uint64_t)r * 4u;
    uint64_t b2 = (uint64_t)r * (uint64_t)ssm_inner * 4u;
    uint64_t b3 = (uint64_t)d_in * (uint64_t)r * 4u;
    uint64_t o0 = 0, o1 = b0, o2 = o1 + b1, o3 = o2 + b2, o4 = o3 + b3;

    char hdr[2048];
    int hlen = snprintf(hdr, sizeof hdr,
        "{\"__metadata__\":{\"format\":\"pt\"},"
        "\"base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight\":"
        "{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%llu,%llu]},"
        "\"base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_B.weight\":"
        "{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%llu,%llu]},"
        "\"base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.weight\":"
        "{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%llu,%llu]},"
        "\"base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_B.weight\":"
        "{\"dtype\":\"F32\",\"shape\":[%d,%d],\"data_offsets\":[%llu,%llu]}}",
        r, d_in, (unsigned long long)o0, (unsigned long long)o1,
        conv_dim, r, (unsigned long long)o1, (unsigned long long)o2,
        r, ssm_inner, (unsigned long long)o2, (unsigned long long)o3,
        d_in, r, (unsigned long long)o3, (unsigned long long)o4);
    CHECK(hlen > 0 && hlen < (int)sizeof hdr);

    FILE *fp = fopen(st_path, "wb");
    CHECK(fp != NULL);
    uint64_t hlen_u64 = (uint64_t)hlen;
    CHECK(fwrite(&hlen_u64, 8, 1, fp) == 1);
    CHECK(fwrite(hdr, 1, (size_t)hlen, fp) == (size_t)hlen);
    CHECK(fwrite(qkv_a, 1, (size_t)b0, fp) == (size_t)b0);
    CHECK(fwrite(qkv_b, 1, (size_t)b1, fp) == (size_t)b1);
    CHECK(fwrite(out_a, 1, (size_t)b2, fp) == (size_t)b2);
    CHECK(fwrite(out_b, 1, (size_t)b3, fp) == (size_t)b3);
    fclose(fp);

    Qwen4LoraAdapter ad;
    CHECK(qwen4_lora_load_file(st_path, 1.0f, &base, &ad, err, sizeof err) == 0);
    CHECK(ad.n_pairs == 2);

    const Qwen4LoraPair *p_qkvg = NULL, *p_out = NULL;
    for (int i = 0; i < ad.n_pairs; i++) {
        if (strcmp(ad.pairs[i].target_name, "blk.0.attn_qkv_gate.weight") == 0) p_qkvg = &ad.pairs[i];
        if (strcmp(ad.pairs[i].target_name, "blk.0.ssm_out.weight") == 0) p_out = &ad.pairs[i];
    }
    CHECK(p_qkvg != NULL && p_out != NULL);
    CHECK(p_qkvg->ndims == 2 && p_qkvg->in_dim == d_in && p_qkvg->out_dim == total_qkvg && p_qkvg->rank == r);
    CHECK(p_out->ndims == 2 && p_out->in_dim == ssm_inner && p_out->out_dim == d_in && p_out->rank == r);

    /* Verify slot 0 (`[0..conv_dim)`) matches `qkv_b @ (qkv_a @ x)` and slot 1 (`attn_gate`) is exact 0.0! */
    float x_in[256];
    for (int i = 0; i < d_in; i++) x_in[i] = ((i % 13) - 6) * 0.1f;
    float u_pad[64] = {0};
    for (int k = 0; k < p_qkvg->rank_pad; k++) {
        float acc = 0.0f;
        for (int j = 0; j < d_in; j++) acc += p_qkvg->a_pad[k * d_in + j] * x_in[j];
        u_pad[k] = acc;
    }
    for (int o = 0; o < total_qkvg; o++) {
        float got = 0.0f;
        for (int k = 0; k < p_qkvg->rank_pad; k++) got += p_qkvg->b_pad[o * p_qkvg->rank_pad + k] * u_pad[k];
        float want = 0.0f;
        if (o < conv_dim) {
            for (int k = 0; k < r; k++) {
                float u = 0.0f;
                for (int j = 0; j < d_in; j++) u += qkv_a[k * d_in + j] * x_in[j];
                want += qkv_b[o * r + k] * u;
            }
        }
        CHECK_NEAR(got, want, 1e-5);
    }

    free(qkv_a); free(qkv_b); free(out_a); free(out_b);
    qwen4_lora_free(&ad);
    qwen4_gguf_close(&base);
    return 0;
}

int main(int argc, char **argv) {
    const char *headers_dir = getenv("QWEN4_REAL_HEADERS_DIR");
    const char *models_dir = getenv("QWEN4_REAL_MODELS_DIR");
    for (int i = 1; i + 1 < argc; i++) {
        if (!strcmp(argv[i], "--real-headers-dir")) headers_dir = argv[++i];
        else if (!strcmp(argv[i], "--real-models-dir")) models_dir = argv[++i];
    }

    char tpl[] = "/tmp/psionic-qwen4-gguf-XXXXXX";
    char *tmpdir = mkdtemp(tpl);
    CHECK(tmpdir != NULL);

    int rc = 0;
    if (rc == 0) rc = test_dequant_all_formats();
    if (rc == 0) rc = test_synthetic_ple_and_splits(tmpdir);
    if (rc == 0) rc = test_refusals(tmpdir);
    if (rc == 0) rc = test_lora_split_fusion_and_3d_moe(tmpdir);
    if (rc == 0) rc = test_spellbreaker_safetensors_attention_lora(tmpdir);
    if (rc == 0 && headers_dir && headers_dir[0]) {
        rc = test_real_headers_and_models(headers_dir, models_dir);
    }

    char cmd[1100];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", tmpdir);
    (void)system(cmd);

    if (rc == 0) {
        printf("qwen4_gguf_test: ALL CHECKS PASSED\n");
    }
    return rc;
}
