/* Firm reason: 5 (PBD-02 / psionic#1290 C11 + Metal 4 GPU + CUDA kernel verification suite for 10,000-vector Q1.31 Philox Gumbel bit-exactness under #pragma METAL fp contract(fast) vs -ffp-contract=off, 1-ULP logit near-ties, and deterministic all-masked QWEN4_TOK_IM_END EOS fallback across all stage-2 argmax kernels and Qwen4Session). */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "../platform/qwen4-session.h"
#include "../platform/metal-host.h"

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/select.h>
#include <time.h>
#include <unistd.h>

/* Scalar #ref_of & CUDA kernel wrappers exported via ld -r -exported_symbol '_c_*' */
typedef struct { float    *data; int64_t count; } pbd_v_f32;
typedef struct { uint32_t *data; int64_t count; } pbd_v_u32;
typedef struct { int32_t  *data; int64_t count; } pbd_v_s32;

static inline pbd_v_f32 vf32(float *p, int64_t n)    { pbd_v_f32 v = { p, n }; return v; }
static inline pbd_v_u32 vu32(uint32_t *p, int64_t n) { pbd_v_u32 v = { p, n }; return v; }
static inline pbd_v_s32 vs32(int32_t *p, int64_t n)  { pbd_v_s32 v = { p, n }; return v; }

extern int32_t c_q4k_philox_gumbel_q31(uint32_t k0, uint32_t k1, uint32_t step_u, uint32_t row_u, uint32_t tok_u);
extern float   c_q4k_philox_gumbel(uint32_t k0, uint32_t k1, uint32_t step_u, uint32_t row_u, uint32_t tok_u);
extern void    c_q4k_gumbel_s1_ref(int64_t item, int64_t n_rows, int64_t n_vocab, int64_t n_blocks,
                                   float inv_temp, float min_p_cut, int64_t seed_lo, int64_t seed_hi, int64_t step_id,
                                   pbd_v_f32 logits, pbd_v_f32 part_val, pbd_v_u32 part_idx);
extern void    c_q4k_argmax_s2_ref(int64_t item, int64_t n_rows, int64_t n_vocab, int64_t n_blocks,
                                   uint32_t fallback_eos_id,
                                   pbd_v_f32 part_val, pbd_v_u32 part_idx,
                                   pbd_v_u32 out_argmax, pbd_v_u32 out_eos_fb);

extern int32_t c_q4_philox_gumbel_q31(uint32_t k0, uint32_t k1, uint32_t step_u, uint32_t row_u, uint32_t tok_u);
extern float   c_q4_philox_gumbel(uint32_t k0, uint32_t k1, uint32_t step_u, uint32_t row_u, uint32_t tok_u);
extern void    c_q4_gumbel_s1(int64_t item, int64_t n_rows, int64_t n_vocab, int64_t n_blocks, int64_t logits_off,
                              float inv_temp, float min_p_cut, int64_t seed_lo, int64_t seed_hi, int64_t step_id,
                              pbd_v_f32 logits, pbd_v_f32 part_val, pbd_v_s32 part_idx, pbd_v_f32 part_sum);
extern void    c_q4_argmax_s1(int64_t item, int64_t vocab_size, int64_t n_chunks, int64_t logits_off,
                              pbd_v_f32 logits, pbd_v_f32 chunk_vals, pbd_v_s32 chunk_ids);
extern void    c_q4_argmax_s2(int64_t item, int64_t n_chunks, int64_t n_vocab, uint32_t fallback_eos_id,
                              pbd_v_f32 chunk_vals, pbd_v_s32 chunk_ids,
                              pbd_v_s32 out_tok, pbd_v_u32 out_eos_fb);
extern void    c_q4_argmax_conf_s1(int64_t item, int64_t n_rows, int64_t n_vocab, int64_t n_blocks, int64_t logits_off,
                                   pbd_v_f32 logits, pbd_v_f32 part_val, pbd_v_s32 part_idx, pbd_v_f32 part_sum);
extern void    c_q4_argmax_conf_s2(int64_t item, int64_t n_rows, int64_t n_vocab, int64_t n_blocks, int64_t has_dvocab,
                                   uint32_t fallback_eos_id,
                                   pbd_v_f32 part_val, pbd_v_s32 part_idx, pbd_v_f32 part_sum, pbd_v_u32 dvocab_ids,
                                   pbd_v_s32 out_argmax, pbd_v_f32 out_prob, pbd_v_u32 out_eos_fb);
extern void    c_q4_argmax_conf_s2_stop(int64_t item, int64_t step_idx, int64_t n_vocab, int64_t n_blocks,
                                        int64_t has_dvocab, int64_t hc_dim, uint32_t fallback_eos_id,
                                        pbd_v_f32 part_val, pbd_v_s32 part_idx, pbd_v_f32 part_sum, pbd_v_u32 dvocab_ids,
                                        pbd_v_f32 res_cur_in, pbd_v_f32 mtp_draft_h_out,
                                        pbd_v_s32 draft_ctrl, pbd_v_f32 draft_fstate, pbd_v_u32 out_eos_fb);

#define CHECK(cond)                                                                     \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

static inline PmArg p_i(int64_t v)    { PmArg a = { PM_ARG_INT, v, 0.0, NULL, 0, 0 }; return a; }
static inline PmArg p_u32(uint32_t v) { PmArg a = { PM_ARG_U32, (int64_t)v, 0.0, NULL, 0, 0 }; return a; }
static inline PmArg p_f(float v)      { PmArg a = { PM_ARG_F32, 0, (double)v, NULL, 0, 0 }; return a; }
static inline PmArg p_v(PmBuffer b, int64_t elems) { PmArg a = { PM_ARG_VIEW, 0, 0.0, b, 0, elems }; return a; }

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static uint32_t f32_to_bits(float v) {
    uint32_t b = 0;
    memcpy(&b, &v, 4);
    return b;
}

static float bits_to_f32(uint32_t b) {
    float v = 0.0f;
    memcpy(&v, &b, 4);
    return v;
}

static uint16_t f32_to_fp16_bits(float val) {
    uint32_t b = f32_to_bits(val);
    uint32_t sign = (b >> 16) & 0x8000u;
    int exp = (int)((b >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = (b >> 13) & 0x3ffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static uint16_t f32_to_bf16_bits(float val) {
    uint32_t b = f32_to_bits(val);
    return (uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

/* ---- Minimal Admitted Synthetic qwen4exp GGUF v3 Builder ---- */

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} ByteBuf;

static void bb_init(ByteBuf *b, size_t init_cap) {
    b->cap = init_cap ? init_cap : 65536u;
    b->len = 0;
    b->buf = (uint8_t *)calloc(b->cap, 1u);
}

static void bb_free(ByteBuf *b) {
    free(b->buf);
    b->buf = NULL;
    b->len = b->cap = 0;
}

static void bb_reserve(ByteBuf *b, size_t add) {
    if (b->len + add <= b->cap) return;
    size_t ncap = b->cap ? b->cap : 65536u;
    while (ncap < b->len + add) ncap *= 2u;
    uint8_t *np = (uint8_t *)realloc(b->buf, ncap);
    if (!np) abort();
    memset(np + b->cap, 0, ncap - b->cap);
    b->buf = np;
    b->cap = ncap;
}

static void bb_bytes(ByteBuf *b, const void *src, size_t n) {
    bb_reserve(b, n);
    if (src) memcpy(b->buf + b->len, src, n);
    else memset(b->buf + b->len, 0, n);
    b->len += n;
}

static void bb_u8(ByteBuf *b, uint8_t v)   { bb_bytes(b, &v, 1u); }
static void bb_u32(ByteBuf *b, uint32_t v) { bb_bytes(b, &v, 4u); }
static void bb_i32(ByteBuf *b, int32_t v)  { bb_bytes(b, &v, 4u); }
static void bb_u64(ByteBuf *b, uint64_t v) { bb_bytes(b, &v, 8u); }
static void bb_f32(ByteBuf *b, float v)    { bb_bytes(b, &v, 4u); }

static void bb_str_n(ByteBuf *b, const char *s, size_t n) {
    bb_u64(b, (uint64_t)n);
    bb_bytes(b, s, n);
}

static void bb_str(ByteBuf *b, const char *s) {
    bb_str_n(b, s, strlen(s));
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
static void kv_arr_u32(ByteBuf *b, const char *k, const uint32_t *vals, size_t n) {
    bb_str(b, k); bb_u32(b, 9u); bb_u32(b, 4u); bb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) bb_u32(b, vals[i]);
}
static void kv_arr_i32(ByteBuf *b, const char *k, const int32_t *vals, size_t n) {
    bb_str(b, k); bb_u32(b, 9u); bb_u32(b, 5u); bb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) bb_i32(b, vals[i]);
}
static void kv_arr_bool(ByteBuf *b, const char *k, const uint8_t *vals, size_t n) {
    bb_str(b, k); bb_u32(b, 9u); bb_u32(b, 7u); bb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) bb_u8(b, vals[i] ? 1u : 0u);
}

static size_t encode_gpt2_byte(uint8_t byte_val, char out[4]) {
    if ((byte_val >= 0x21u && byte_val <= 0x7Eu) ||
        (byte_val >= 0xA1u && byte_val <= 0xACu) ||
        (byte_val >= 0xAEu && byte_val <= 0xFFu)) {
        if (byte_val < 0x80u) {
            out[0] = (char)byte_val;
            return 1u;
        }
        out[0] = (char)(0xC0u | (byte_val >> 6));
        out[1] = (char)(0x80u | (byte_val & 0x3Fu));
        return 2u;
    }
    int idx = 0;
    for (int b = 0; b < (int)byte_val; b++) {
        if (!((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF))) {
            idx++;
        }
    }
    uint32_t cp = 0x100u + (uint32_t)idx;
    out[0] = (char)(0xC0u | (cp >> 6));
    out[1] = (char)(0x80u | (cp & 0x3Fu));
    return 2u;
}

static void emit_qwen4_vocab_kv(ByteBuf *kv) {
    static const char *const k_specials[33] = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<|object_ref_start|>", "<|object_ref_end|>",
        "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>",
        "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
        "<tool_call>", "</tool_call>",
        "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
        "<|repo_name|>", "<|file_sep|>",
        "<tool_response>", "</tool_response>",
        "<think>", "</think>",
        "<|audio_start|>", "<|audio_end|>",
        "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>", "<|audio_pad|>"
    };
    bb_str(kv, "tokenizer.ggml.tokens");
    bb_u32(kv, 9u);
    bb_u32(kv, 8u);
    bb_u64(kv, (uint64_t)QWEN4_VOCAB_SIZE);
    for (uint32_t id = 0; id < QWEN4_VOCAB_SIZE; id++) {
        if (id < 256u) {
            uint8_t raw_b = (uint8_t)id;
            if (id == 10u) raw_b = 198u;
            else if (id == 198u) raw_b = 10u;
            char g[4];
            size_t gl = encode_gpt2_byte(raw_b, g);
            bb_str_n(kv, g, gl);
        } else if (id < QWEN4_NUM_BASE_TOKENS) {
            char tbuf[16];
            int n = snprintf(tbuf, sizeof(tbuf), "tok%06u", id);
            bb_str_n(kv, tbuf, (size_t)n);
        } else if (id < QWEN4_FIRST_RESERVED_TOKEN) {
            bb_str(kv, k_specials[id - QWEN4_NUM_BASE_TOKENS]);
        } else {
            char rbuf[32];
            int n = snprintf(rbuf, sizeof(rbuf), "<|reserved_token_%u|>", id);
            bb_str_n(kv, rbuf, (size_t)n);
        }
    }
}

typedef struct {
    char     name[96];
    uint32_t ndims;
    uint64_t dims[4];
    uint32_t type;
    uint32_t seed;
} SynSpec;

static void push_t1(SynSpec *sp, size_t *n, const char *name, uint64_t d0, uint32_t type, uint32_t seed) {
    SynSpec *t = &sp[(*n)++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndims = 1; t->dims[0] = d0; t->type = type; t->seed = seed;
}

static void push_t2(SynSpec *sp, size_t *n, const char *name, uint64_t d0, uint64_t d1, uint32_t type, uint32_t seed) {
    SynSpec *t = &sp[(*n)++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndims = 2; t->dims[0] = d0; t->dims[1] = d1; t->type = type; t->seed = seed;
}

static void push_t3(SynSpec *sp, size_t *n, const char *name, uint64_t d0, uint64_t d1, uint64_t d2, uint32_t type, uint32_t seed) {
    SynSpec *t = &sp[(*n)++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndims = 3; t->dims[0] = d0; t->dims[1] = d1; t->dims[2] = d2; t->type = type; t->seed = seed;
}

static void fill_tensor_row(uint32_t type, uint64_t cols, uint32_t seed, uint64_t row_idx, uint8_t *dst) {
    uint32_t st = 0x9e3779b9u ^ (seed * 0x85ebca6bu) ^ ((uint32_t)(row_idx + 1u) * 0xc2b2ae3du);
    #define NXT_U32() (st ^= st << 13, st ^= st >> 17, st ^= st << 5, st)
    if (type == QWEN4_GGML_F32) {
        float *fp = (float *)dst;
        for (uint64_t i = 0; i < cols; i++) {
            float v = ((float)((int)(NXT_U32() & 255u) - 128)) * 0.00390625f;
            if (cols <= 256u && seed >= 900u) v = 0.85f + 0.05f * (float)(i & 3u);
            if (seed == 950u) v = -0.15f - 0.02f * (float)(i & 7u);
            fp[i] = v;
        }
    } else if (type == QWEN4_GGML_BF16) {
        uint16_t *hp = (uint16_t *)dst;
        for (uint64_t i = 0; i < cols; i++) {
            float v = ((float)((int)(NXT_U32() & 127u) - 64)) * 0.0078125f;
            hp[i] = f32_to_bf16_bits(v);
        }
    } else if (type == QWEN4_GGML_Q8_0) {
        uint64_t nb = cols / 32u;
        uint16_t hd = f32_to_fp16_bits(0.015625f);
        for (uint64_t b = 0; b < nb; b++) {
            uint8_t *p = dst + b * 34u;
            memcpy(p, &hd, 2u);
            for (int j = 0; j < 32; j++) p[2 + j] = (uint8_t)(int8_t)(((int)(NXT_U32() & 31u)) - 16);
        }
    } else if (type == QWEN4_GGML_Q4_K) {
        uint64_t nb = cols / 256u;
        uint16_t hd = f32_to_fp16_bits(0.03125f);
        uint16_t hm = f32_to_fp16_bits(0.0078125f);
        for (uint64_t b = 0; b < nb; b++) {
            uint8_t *p = dst + b * 144u;
            memcpy(p, &hd, 2u);
            memcpy(p + 2, &hm, 2u);
            for (int s = 0; s < 12; s++) p[4 + s] = (uint8_t)(1u + (NXT_U32() & 7u));
            for (int j = 0; j < 128; j++) p[16 + j] = (uint8_t)(NXT_U32() & 0xffu);
        }
    } else if (type == QWEN4_GGML_IQ2_XXS) {
        uint64_t nb = cols / 256u;
        /* Give token 300 ("tok000300", non-JSON) a dominant scale so unconstrained top-1 is 300
           with a >40-nat logit gap over '{' and whitespace for stochastic min_p conflict tests! */
        uint16_t hd = f32_to_fp16_bits((seed == 11u && row_idx == 300u) ? 48.0f : 0.03125f);
        for (uint64_t b = 0; b < nb; b++) {
            uint8_t *p = dst + b * 66u;
            memcpy(p, &hd, 2u);
            for (int q = 0; q < 8; q++) {
                uint32_t a0 = NXT_U32() & 0x3f3f3f3fu;
                uint32_t r0 = NXT_U32();
                uint32_t r1 = NXT_U32();
                uint32_t a1 = ((1u + (r0 & 7u)) << 28) | (r1 & 0x0fffffffu);
                memcpy(p + 2 + q * 8, &a0, 4u);
                memcpy(p + 6 + q * 8, &a1, 4u);
            }
        }
    }
    #undef NXT_U32
}

static int write_synthetic_qwen4_gguf(const char *path) {
    const uint32_t n_all   = 1u;
    const uint32_t n_embd  = 2048u;
    const uint32_t hc      = 4u;
    const uint32_t hc_lr   = 256u;
    const uint32_t hc_dim  = hc * n_embd;
    const uint32_t n_exp   = 256u;
    const uint32_t n_ff_e  = 4u;

    ByteBuf kv;
    bb_init(&kv, 4u << 20);
    uint64_t n_kv = 0;

    kv_str(&kv, "general.architecture", "qwen4exp"); n_kv++;
    kv_u32(&kv, "qwen4exp.context_length", 4096u); n_kv++;
    kv_u32(&kv, "qwen4exp.embedding_length", n_embd); n_kv++;
    kv_u32(&kv, "qwen4exp.block_count", n_all); n_kv++;
    kv_u32(&kv, "qwen4exp.attention.head_count", 16u); n_kv++;
    kv_u32(&kv, "qwen4exp.attention.head_count_kv", 2u); n_kv++;
    kv_u32(&kv, "qwen4exp.attention.key_length", 256u); n_kv++;
    kv_u32(&kv, "qwen4exp.attention.value_length", 256u); n_kv++;
    kv_f32(&kv, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f); n_kv++;
    kv_u32(&kv, "qwen4exp.rope.dimension_count", 64u); n_kv++;
    kv_f32(&kv, "qwen4exp.rope.freq_base", 10000000.0f); n_kv++;
    uint32_t rsec[4] = { 11u, 11u, 10u, 0u };
    kv_arr_u32(&kv, "qwen4exp.rope.dimension_sections", rsec, 4u); n_kv++;
    kv_u32(&kv, "qwen4exp.expert_count", n_exp); n_kv++;
    kv_u32(&kv, "qwen4exp.expert_used_count", 8u); n_kv++;
    kv_u32(&kv, "qwen4exp.expert_feed_forward_length", n_ff_e); n_kv++;
    kv_u32(&kv, "qwen4exp.expert_shared_feed_forward_length", 256u); n_kv++;
    kv_f32(&kv, "qwen4exp.expert_weights_scale", 1.0f); n_kv++;
    kv_u32(&kv, "qwen4exp.ssm.conv_kernel", 4u); n_kv++;
    kv_u32(&kv, "qwen4exp.ssm.state_size", 128u); n_kv++;
    kv_u32(&kv, "qwen4exp.ssm.group_count", 16u); n_kv++;
    kv_u32(&kv, "qwen4exp.ssm.time_step_rank", 32u); n_kv++;
    kv_u32(&kv, "qwen4exp.ssm.inner_size", 4096u); n_kv++;
    uint8_t tiled_v[1] = { 1u };
    kv_arr_bool(&kv, "qwen4exp.ssm.tiled_v_order", tiled_v, 1u); n_kv++;
    uint8_t recr[1] = { 1u };
    kv_arr_bool(&kv, "qwen4exp.attention.recurrent_layers", recr, 1u); n_kv++;
    kv_u32(&kv, "qwen4exp.hyper_connection.count", hc); n_kv++;
    kv_u32(&kv, "qwen4exp.hyper_connection.low_rank", hc_lr); n_kv++;
    kv_u32(&kv, "qwen4exp.attention.indexer.head_count", 4u); n_kv++;
    kv_u32(&kv, "qwen4exp.attention.indexer.key_length", 128u); n_kv++;
    kv_u32(&kv, "qwen4exp.attention.indexer.top_k", 64u); n_kv++;
    int32_t cr[1] = { 0 };
    kv_arr_i32(&kv, "qwen4exp.attention.compress_ratios", cr, 1u); n_kv++;
    emit_qwen4_vocab_kv(&kv); n_kv++;

    SynSpec *sp = (SynSpec *)calloc(64u, sizeof(SynSpec));
    size_t nt = 0;
    push_t2(sp, &nt, "token_embd.weight", n_embd, QWEN4_VOCAB_SIZE, QWEN4_GGML_IQ2_XXS, 11u);
    push_t1(sp, &nt, "output_hc_norm.weight", hc_dim, QWEN4_GGML_F32, 901u);
    push_t2(sp, &nt, "blk.0.ssm_beta_alpha.weight", n_embd, 64u, QWEN4_GGML_BF16, 106u);
    push_t3(sp, &nt, "blk.0.ffn_gate_exps.weight", n_embd, n_ff_e, n_exp, QWEN4_GGML_BF16, 120u);
    push_t3(sp, &nt, "blk.0.ffn_up_exps.weight", n_embd, n_ff_e, n_exp, QWEN4_GGML_BF16, 121u);
    push_t3(sp, &nt, "blk.0.ffn_down_exps.weight", n_ff_e, n_embd, n_exp, QWEN4_GGML_BF16, 122u);
    const size_t split_persist_idx = nt;

    push_t2(sp, &nt, "output_hc_down.weight", hc_dim, hc_lr, QWEN4_GGML_BF16, 12u);
    push_t2(sp, &nt, "output_hc_up.weight", hc_lr, hc_dim, QWEN4_GGML_BF16, 13u);
    push_t1(sp, &nt, "blk.0.hc_attn_norm.weight", hc_dim, QWEN4_GGML_F32, 902u);
    push_t2(sp, &nt, "blk.0.hc_attn_down_inject.weight", hc_dim, hc_lr + hc, QWEN4_GGML_BF16, 101u);
    push_t2(sp, &nt, "blk.0.hc_attn_up.weight", hc_lr, hc_dim, QWEN4_GGML_BF16, 102u);
    push_t1(sp, &nt, "blk.0.hc_ffn_norm.weight", hc_dim, QWEN4_GGML_F32, 910u);
    push_t2(sp, &nt, "blk.0.hc_ffn_down_inject.weight", hc_dim, hc_lr + hc, QWEN4_GGML_BF16, 103u);
    push_t2(sp, &nt, "blk.0.hc_ffn_up.weight", hc_lr, hc_dim, QWEN4_GGML_BF16, 104u);
    push_t2(sp, &nt, "blk.0.attn_qkv_gate.weight", n_embd, 12288u, QWEN4_GGML_Q4_K, 105u);
    push_t2(sp, &nt, "blk.0.ssm_conv1d.weight", 4u, 8192u, QWEN4_GGML_F32, 107u);
    push_t1(sp, &nt, "blk.0.ssm_dt.bias", 32u, QWEN4_GGML_F32, 108u);
    push_t1(sp, &nt, "blk.0.ssm_a", 32u, QWEN4_GGML_F32, 950u);
    push_t1(sp, &nt, "blk.0.ssm_norm.weight", 128u, QWEN4_GGML_F32, 920u);
    push_t2(sp, &nt, "blk.0.ssm_out.weight", 4096u, n_embd, QWEN4_GGML_Q8_0, 109u);
    push_t2(sp, &nt, "blk.0.ffn_gate_inp.weight", n_embd, n_exp, QWEN4_GGML_F32, 119u);
    push_t1(sp, &nt, "blk.0.ffn_gate_inp_shexp.weight", n_embd, QWEN4_GGML_F32, 123u);
    push_t2(sp, &nt, "blk.0.ffn_gate_shexp.weight", n_embd, 256u, QWEN4_GGML_Q4_K, 124u);
    push_t2(sp, &nt, "blk.0.ffn_up_shexp.weight", n_embd, 256u, QWEN4_GGML_Q4_K, 125u);
    push_t2(sp, &nt, "blk.0.ffn_down_shexp.weight", 256u, n_embd, QWEN4_GGML_Q8_0, 126u);

    ByteBuf hdr;
    bb_init(&hdr, kv.len + 65536u);
    bb_u32(&hdr, 0x46554747u);
    bb_u32(&hdr, 3u);
    bb_u64(&hdr, (uint64_t)nt);
    bb_u64(&hdr, n_kv);
    bb_bytes(&hdr, kv.buf, kv.len);
    bb_free(&kv);

    uint64_t rel_off = 0;
    for (size_t i = 0; i < nt; i++) {
        if (i == split_persist_idx) rel_off = (rel_off + 131072ULL + 16383ULL) & ~16383ULL;
        const SynSpec *t = &sp[i];
        bb_str(&hdr, t->name);
        bb_u32(&hdr, t->ndims);
        for (uint32_t d = 0; d < t->ndims; d++) bb_u64(&hdr, t->dims[d]);
        bb_u32(&hdr, t->type);
        bb_u64(&hdr, rel_off);
        uint64_t nb = qwen4_type_tensor_bytes(t->type, t->ndims, t->dims);
        rel_off = (rel_off + nb + 31ULL) & ~31ULL;
    }
    size_t aligned_hdr = (hdr.len + 31u) & ~31u;
    if (aligned_hdr > hdr.len) bb_bytes(&hdr, NULL, aligned_hdr - hdr.len);

    FILE *fp = fopen(path, "wb");
    if (!fp) { bb_free(&hdr); free(sp); return -1; }
    if (fwrite(hdr.buf, 1u, hdr.len, fp) != hdr.len) { fclose(fp); bb_free(&hdr); free(sp); return -1; }
    bb_free(&hdr);

    uint8_t zero_pad[4096] = {0};
    uint64_t cur = 0;
    for (size_t i = 0; i < nt; i++) {
        if (i == split_persist_idx) {
            uint64_t target_off = (cur + 131072ULL + 16383ULL) & ~16383ULL;
            while (cur < target_off) {
                size_t cz = (target_off - cur > sizeof(zero_pad)) ? sizeof(zero_pad) : (size_t)(target_off - cur);
                if (fwrite(zero_pad, 1u, cz, fp) != cz) { fclose(fp); free(sp); return -1; }
                cur += cz;
            }
        }
        const SynSpec *t = &sp[i];
        uint64_t cols = t->dims[0];
        uint64_t rows = 1u;
        for (uint32_t d = 1; d < t->ndims; d++) rows *= t->dims[d];
        uint64_t rb = qwen4_type_row_bytes(t->type, cols);
        uint8_t *bank = (uint8_t *)malloc(64u * (size_t)rb);
        uint8_t *spec_row = (uint8_t *)malloc((size_t)rb);
        for (uint64_t r = 0; r < 64u; r++) fill_tensor_row(t->type, cols, t->seed, r, bank + r * rb);
        for (uint64_t r = 0; r < rows; r++) {
            const uint8_t *src = bank + (r & 63u) * rb;
            if (t->seed == 11u && r == 300u) {
                fill_tensor_row(t->type, cols, t->seed, 300u, spec_row);
                src = spec_row;
            }
            if (fwrite(src, 1u, (size_t)rb, fp) != (size_t)rb) {
                free(spec_row); free(bank); fclose(fp); free(sp); return -1;
            }
        }
        free(spec_row);
        free(bank);
        cur += rows * rb;
        uint64_t next = (cur + 31ULL) & ~31ULL;
        if (next > cur) {
            if (fwrite(zero_pad, 1u, (size_t)(next - cur), fp) != (size_t)(next - cur)) {
                fclose(fp); free(sp); return -1;
            }
            cur = next;
        }
    }
    fclose(fp);
    free(sp);
    return 0;
}

static char *slurp_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    buf[sz] = '\0';
    return buf;
}

/* ---- 10,000-Vector Q1.31 Philox Gumbel & All-Masked EOS Bit-Exactness Suite ---- */

static int run_10k_kernel_parity_suite(const char *metal_src_path) {
    char *msl = slurp_file(metal_src_path);
    CHECK(msl != NULL);
    /* Verify the compiled Metal shader explicitly enables fp contract(fast) */
    CHECK(strstr(msl, "fp contract(fast)") != NULL);

    PmDeviceInfo dev_info;
    memset(&dev_info, 0, sizeof(dev_info));
    CHECK(pm_open(&dev_info) == PM_OK);
    PmModule mod = NULL;
    double comp_s = 0.0;
    CHECK(pm_compile_fast(msl, strlen(msl), "qwen4-kernels.metal", &mod, &comp_s) == PM_OK);
    free(msl);

    PmKernel k_gumbel_s1 = NULL, k_argmax_s1 = NULL, k_argmax_s2 = NULL;
    PmKernel k_conf_s1 = NULL, k_conf_s2 = NULL;
    CHECK(pm_kernel(mod, "q4k_gumbel_s1", &k_gumbel_s1) == PM_OK);
    CHECK(pm_kernel(mod, "q4k_argmax_s1", &k_argmax_s1) == PM_OK);
    CHECK(pm_kernel(mod, "q4k_argmax_s2", &k_argmax_s2) == PM_OK);
    CHECK(pm_kernel(mod, "q4k_argmax_conf_s1", &k_conf_s1) == PM_OK);
    CHECK(pm_kernel(mod, "q4k_argmax_conf_s2", &k_conf_s2) == PM_OK);

    /* 1. Direct Q1.31 Philox Gumbel accuracy & Metal==CUDA bit-exactness across 8,192 draws */
    double max_gumbel_abs_err = 0.0;
    for (uint32_t i = 0; i < 8192u; i++) {
        uint32_t k0 = 0x12345678u ^ (i * 2654435761u);
        uint32_t k1 = 0x9abcdef0u + i;
        int32_t g_m = c_q4k_philox_gumbel_q31(k0, k1, i & 63u, (i >> 6) & 7u, i * 17u + 3u);
        int32_t g_c = c_q4_philox_gumbel_q31(k0, k1, i & 63u, (i >> 6) & 7u, i * 17u + 3u);
        CHECK(g_m == g_c);
        float gf_m = c_q4k_philox_gumbel(k0, k1, i & 63u, (i >> 6) & 7u, i * 17u + 3u);
        float gf_c = c_q4_philox_gumbel(k0, k1, i & 63u, (i >> 6) & 7u, i * 17u + 3u);
        CHECK(f32_to_bits(gf_m) == f32_to_bits(gf_c));
        CHECK(isfinite(gf_m));
        double approx_nats = (double)g_m / 67108864.0;
        double err_f = fabs((double)gf_m - approx_nats);
        if (err_f > max_gumbel_abs_err) max_gumbel_abs_err = err_f;
    }
    CHECK(max_gumbel_abs_err < 2.0e-6);

    const int MAX_V = QWEN4_VOCAB_SIZE;
    const int MAX_B = 256;
    const uint32_t EOS_ID = (uint32_t)QWEN4_TOK_IM_END;

    PmBuffer b_logits = NULL, b_pval = NULL, b_pidx = NULL, b_psum = NULL;
    PmBuffer b_dvocab = NULL, b_out = NULL, b_prob = NULL, b_fb = NULL;
    CHECK(pm_alloc((size_t)MAX_V * sizeof(float), &b_logits) == PM_OK);
    CHECK(pm_alloc((size_t)MAX_B * sizeof(float), &b_pval) == PM_OK);
    CHECK(pm_alloc((size_t)MAX_B * sizeof(uint32_t), &b_pidx) == PM_OK);
    CHECK(pm_alloc((size_t)MAX_B * sizeof(float), &b_psum) == PM_OK);
    CHECK(pm_alloc(40960u * sizeof(uint32_t), &b_dvocab) == PM_OK);
    CHECK(pm_alloc(8u * sizeof(uint32_t), &b_out) == PM_OK);
    CHECK(pm_alloc(8u * sizeof(float), &b_prob) == PM_OK);
    CHECK(pm_alloc(8u * sizeof(uint32_t), &b_fb) == PM_OK);

    float    *ref_pval = (float *)calloc(MAX_B, sizeof(float));
    uint32_t *ref_pidx = (uint32_t *)calloc(MAX_B, sizeof(uint32_t));
    float    *cu_pval  = (float *)calloc(512, sizeof(float));
    int32_t  *cu_pidx  = (int32_t *)calloc(512, sizeof(int32_t));
    float    *cu_psum  = (float *)calloc(MAX_B, sizeof(float));

    uint32_t *dv_ptr = (uint32_t *)pm_contents(b_dvocab);
    for (int i = 0; i < 40960; i++) dv_ptr[i] = (uint32_t)(777 + i * 3);

    /* 2. Verify all 5 stage-2 argmax kernels on all-masked vectors (including has_dvocab=1 & stop) */
    {
        float *lg = (float *)pm_contents(b_logits);
        const int V_dv = 40960;
        const int nb_dv = 160;
        for (int m = 0; m < 4; m++) {
            float fill = (m == 0) ? -INFINITY : ((m == 1) ? -3.0e38f : ((m == 2) ? NAN : INFINITY));
            for (int i = 0; i < V_dv; i++) lg[i] = fill;

            /* Metal q4k_argmax_s1 + s2 */
            PmBatch b = NULL;
            double gs = 0.0;
            CHECK(pm_begin(&b) == PM_OK);
            PmArg a1[6] = { p_i(1), p_i(V_dv), p_i(nb_dv), p_v(b_logits, V_dv), p_v(b_pval, nb_dv), p_v(b_pidx, nb_dv) };
            PmArg a2[8] = { p_i(1), p_i(V_dv), p_i(nb_dv), p_u32(EOS_ID), p_v(b_pval, nb_dv), p_v(b_pidx, nb_dv), p_v(b_out, 1), p_v(b_fb, 1) };
            CHECK(pm_launch(b, k_argmax_s1, nb_dv, 256, 256, a1, 6) == PM_OK);
            pm_barrier(b);
            CHECK(pm_launch(b, k_argmax_s2, 1, 1, 32, a2, 8) == PM_OK);
            CHECK(pm_wait(b, &gs) == PM_OK);
            CHECK(((uint32_t *)pm_contents(b_out))[0] == EOS_ID);
            CHECK(((uint32_t *)pm_contents(b_fb))[0] == 1u);

            /* Metal q4k_argmax_conf_s1 + s2 (has_dvocab = 0 AND has_dvocab = 1; must NOT index dvocab_ids[0]=777!) */
            for (int hdv = 0; hdv <= 1; hdv++) {
                ((uint32_t *)pm_contents(b_out))[0] = 0u;
                ((uint32_t *)pm_contents(b_fb))[0] = 0u;
                CHECK(pm_begin(&b) == PM_OK);
                PmArg c1[7] = { p_i(1), p_i(V_dv), p_i(nb_dv), p_v(b_logits, V_dv), p_v(b_pval, nb_dv), p_v(b_pidx, nb_dv), p_v(b_psum, nb_dv) };
                PmArg c2[12] = { p_i(1), p_i(V_dv), p_i(nb_dv), p_i(hdv), p_u32(EOS_ID),
                                 p_v(b_pval, nb_dv), p_v(b_pidx, nb_dv), p_v(b_psum, nb_dv),
                                 p_v(b_dvocab, 40960), p_v(b_out, 1), p_v(b_prob, 1), p_v(b_fb, 1) };
                CHECK(pm_launch(b, k_conf_s1, nb_dv, 256, 256, c1, 7) == PM_OK);
                pm_barrier(b);
                CHECK(pm_launch(b, k_conf_s2, 1, 256, 256, c2, 12) == PM_OK);
                CHECK(pm_wait(b, &gs) == PM_OK);
                CHECK(((uint32_t *)pm_contents(b_out))[0] == EOS_ID);
                CHECK(((uint32_t *)pm_contents(b_fb))[0] == 1u);
                CHECK(isfinite(((float *)pm_contents(b_prob))[0]) && ((float *)pm_contents(b_prob))[0] == 0.0f);
            }

            /* CUDA q4_argmax_s1 + s2 */
            for (int b_i = 0; b_i < nb_dv; b_i++) {
                c_q4_argmax_s1(b_i, V_dv, nb_dv, 0, vf32(lg, V_dv), vf32(cu_pval, nb_dv), vs32(cu_pidx, nb_dv));
            }
            int32_t cu_tok = 0;
            uint32_t cu_fb = 0;
            c_q4_argmax_s2(0, nb_dv, V_dv, EOS_ID, vf32(cu_pval, nb_dv), vs32(cu_pidx, nb_dv),
                           vs32(&cu_tok, 1), vu32(&cu_fb, 1));
            CHECK(cu_tok == (int32_t)EOS_ID && cu_fb == 1u);

            /* CUDA q4_argmax_conf_s1 + s2 + s2_stop (has_dvocab = 0 AND 1) */
            for (int b_i = 0; b_i < nb_dv; b_i++) {
                c_q4_argmax_conf_s1(b_i, 1, V_dv, nb_dv, 0, vf32(lg, V_dv),
                                    vf32(cu_pval, 512), vs32(cu_pidx, 512), vf32(cu_psum, nb_dv));
            }
            for (int hdv = 0; hdv <= 1; hdv++) {
                int32_t ca_tok = 0;
                float   ca_pr  = -1.0f;
                uint32_t ca_fb = 0;
                c_q4_argmax_conf_s2(0, 1, V_dv, nb_dv, hdv, EOS_ID,
                                    vf32(cu_pval, 512), vs32(cu_pidx, 512), vf32(cu_psum, nb_dv),
                                    vu32(dv_ptr, 40960), vs32(&ca_tok, 1), vf32(&ca_pr, 1), vu32(&ca_fb, 1));
                CHECK(ca_tok == (int32_t)EOS_ID && ca_fb == 1u && ca_pr == 0.0f);

                float res_in[16] = {0}, mtp_out[16] = {0}, fstate[8] = { 1.0f, 0.0f, 0.1f, 0.1f, 0.1f, 0.1f, 0.0f, 0.0f };
                int32_t ctrl[24] = {0};
                ctrl[0] = 1;
                uint32_t st_fb = 0;
                c_q4_argmax_conf_s2_stop(0, 0, V_dv, nb_dv, hdv, 16, EOS_ID,
                                         vf32(cu_pval, 512), vs32(cu_pidx, 512), vf32(cu_psum, nb_dv),
                                         vu32(dv_ptr, 40960), vf32(res_in, 16), vf32(mtp_out, 16),
                                         vs32(ctrl, 24), vf32(fstate, 8), vu32(&st_fb, 1));
                CHECK(ctrl[9] == (int32_t)EOS_ID && ctrl[0] == 0 && st_fb == 1u);
            }
        }

        /* 2b. C3-05 (huge |z| at inv_temp=1e34 & 1-ULP at 2^36) and C3-06 (Metal 4 subnormal FLT_TRUE_MIN FTZ immunity) */
        for (int hc = 0; hc < 3; hc++) {
            const int V_h = 1024, nb_h = 8;
            float inv_t = (hc < 2) ? 1.0e34f : 1.0f;
            int win_tok = (hc == 0) ? 42 : ((hc == 1) ? 511 : 777);
            for (int i = 0; i < V_h; i++) {
                lg[i] = (hc == 0) ? 1.0f : ((hc == 1) ? 1.0e35f : 68719476736.0f);
            }
            lg[win_tok] = (hc == 0) ? 50.0f : ((hc == 1) ? 3.4028234e38f : 68719484928.0f);

            PmBatch b = NULL;
            double gs = 0.0;
            CHECK(pm_begin(&b) == PM_OK);
            PmArg g1[11] = { p_i(1), p_i(V_h), p_i(nb_h), p_f(inv_t), p_f(-1.5e38f),
                             p_i(123), p_i(456), p_i(7), p_v(b_logits, V_h), p_v(b_pval, nb_h), p_v(b_pidx, nb_h) };
            PmArg g2[8] = { p_i(1), p_i(V_h), p_i(nb_h), p_u32(EOS_ID), p_v(b_pval, nb_h), p_v(b_pidx, nb_h), p_v(b_out, 1), p_v(b_fb, 1) };
            CHECK(pm_launch(b, k_gumbel_s1, nb_h, 256, 256, g1, 11) == PM_OK);
            pm_barrier(b);
            CHECK(pm_launch(b, k_argmax_s2, 1, 1, 32, g2, 8) == PM_OK);
            CHECK(pm_wait(b, &gs) == PM_OK);
            CHECK(((uint32_t *)pm_contents(b_out))[0] == (uint32_t)win_tok && ((uint32_t *)pm_contents(b_fb))[0] == 0u);

            for (int b_i = 0; b_i < nb_h; b_i++) {
                c_q4_gumbel_s1(b_i, 1, V_h, nb_h, 0, inv_t, -1.5e38f, 123, 456, 7,
                               vf32(lg, V_h), vf32(cu_pval, nb_h), vs32(cu_pidx, nb_h), vf32(cu_psum, nb_h));
            }
            int32_t cu_t = -1; float cu_p = 0.0f; uint32_t cu_f = 1u;
            c_q4_argmax_conf_s2(0, 1, V_h, nb_h, 0, EOS_ID, vf32(cu_pval, nb_h), vs32(cu_pidx, nb_h),
                                vf32(cu_psum, nb_h), vu32(dv_ptr, 1), vs32(&cu_t, 1), vf32(&cu_p, 1), vu32(&cu_f, 1));
            CHECK(cu_t == win_tok && cu_f == 0u);
        }

        /* Subnormal FLT_TRUE_MIN (0x00000001) > 0.0f / -0.0f on Metal 4 argmax_s1 & argmax_conf_s1 */
        {
            const int V_s = 1024, nb_s = 8, win_s = 613;
            for (int i = 0; i < V_s; i++) lg[i] = (i & 1) ? -0.0f : 0.0f;
            lg[win_s] = bits_to_f32(1u);

            PmBatch b = NULL;
            double gs = 0.0;
            CHECK(pm_begin(&b) == PM_OK);
            PmArg a1[6] = { p_i(1), p_i(V_s), p_i(nb_s), p_v(b_logits, V_s), p_v(b_pval, nb_s), p_v(b_pidx, nb_s) };
            PmArg a2[8] = { p_i(1), p_i(V_s), p_i(nb_s), p_u32(EOS_ID), p_v(b_pval, nb_s), p_v(b_pidx, nb_s), p_v(b_out, 1), p_v(b_fb, 1) };
            CHECK(pm_launch(b, k_argmax_s1, nb_s, 256, 256, a1, 6) == PM_OK);
            pm_barrier(b);
            CHECK(pm_launch(b, k_argmax_s2, 1, 1, 32, a2, 8) == PM_OK);
            CHECK(pm_wait(b, &gs) == PM_OK);
            CHECK(((uint32_t *)pm_contents(b_out))[0] == (uint32_t)win_s && ((uint32_t *)pm_contents(b_fb))[0] == 0u);

            ((uint32_t *)pm_contents(b_out))[0] = 0u;
            CHECK(pm_begin(&b) == PM_OK);
            PmArg c1[7] = { p_i(1), p_i(V_s), p_i(nb_s), p_v(b_logits, V_s), p_v(b_pval, nb_s), p_v(b_pidx, nb_s), p_v(b_psum, nb_s) };
            PmArg c2[12] = { p_i(1), p_i(V_s), p_i(nb_s), p_i(0), p_u32(EOS_ID),
                             p_v(b_pval, nb_s), p_v(b_pidx, nb_s), p_v(b_psum, nb_s),
                             p_v(b_dvocab, 1), p_v(b_out, 1), p_v(b_prob, 1), p_v(b_fb, 1) };
            CHECK(pm_launch(b, k_conf_s1, nb_s, 256, 256, c1, 7) == PM_OK);
            pm_barrier(b);
            CHECK(pm_launch(b, k_conf_s2, 1, 256, 256, c2, 12) == PM_OK);
            CHECK(pm_wait(b, &gs) == PM_OK);
            CHECK(((uint32_t *)pm_contents(b_out))[0] == (uint32_t)win_s && ((uint32_t *)pm_contents(b_fb))[0] == 0u);
        }
    }

    /* 3. 10,000-vector seeded bit-exactness test:
          Scalar #ref_of CPU vs Metal 4 GPU (fp contract(fast)) vs CUDA kernel implementation */
    const int TOTAL_VECS = 10000;
    const int v_sizes[5] = { 32, 257, 1024, 2048, 4096 };
    const int b_counts[5] = { 1, 2, 8, 16, 64 };
    const float temps[5] = { 0.07f, 0.55f, 1.0f, 1.45f, 3.7f };

    uint64_t rng = 0x2026121900001290ULL;
    int exact_matches = 0;
    int near_tie_cases = 0;
    int all_masked_cases = 0;
    int full_vocab_cases = 0;

    float *lg = (float *)pm_contents(b_logits);
    for (int vec = 0; vec < TOTAL_VECS; vec++) {
        /* Include full 248,320-token vocab cases as well as fast dense/near-tie cases */
        int is_full_v = (vec < 32);
        int V = is_full_v ? QWEN4_VOCAB_SIZE : v_sizes[vec % 5];
        int nb = is_full_v ? 256 : b_counts[(vec / 5) % 5];
        if (nb > V) nb = V;

        float temp = temps[(vec / 25) % 5];
        float inv_temp = 1.0f / temp;
        float min_p_cut = -1.5e38f;

        int kind = vec % 10;
        if (kind == 0) {
            /* All-masked: -INF, Q4_NEG_INF, NaN, or min_p_cut above max */
            all_masked_cases++;
            int sub = (vec / 10) % 4;
            for (int i = 0; i < V; i++) {
                if (sub == 0) lg[i] = -INFINITY;
                else if (sub == 1) lg[i] = -3.0e38f;
                else if (sub == 2) lg[i] = (i & 1) ? NAN : -INFINITY;
                else lg[i] = -4.0f - (float)(i & 15) * 0.25f;
            }
            if (sub == 3) min_p_cut = -1.0f; /* strictly above all logits -> 0 valid */
        } else if (kind == 1 || kind == 2 || kind == 3) {
            /* Adversarial 1-ULP near-ties & exact ties around FMA rounding boundaries */
            near_tie_cases++;
            float anchor = ((float)((int)(xorshift64(&rng) % 4001ULL) - 2000)) * 0.03125f;
            uint32_t abits = f32_to_bits(anchor);
            for (int i = 0; i < V; i++) {
                int delta_ulp = (int)(xorshift64(&rng) % 5ULL) - 2;
                uint32_t ib = (uint32_t)((int32_t)abits + delta_ulp);
                float cand = bits_to_f32(ib);
                if (!isfinite(cand)) cand = anchor;
                lg[i] = cand;
            }
        } else if (kind == 4) {
            /* Identical logits everywhere -> pure Philox Gumbel Q1.31 tie-break */
            near_tie_cases++;
            float cval = ((vec & 1) ? 13.375f : -7.125f);
            for (int i = 0; i < V; i++) lg[i] = cval;
        } else {
            /* Wide dynamic-range logits with scattered -INF masks and optional min_p_cut */
            float gmax = -1.5e38f;
            for (int i = 0; i < V; i++) {
                uint64_t r = xorshift64(&rng);
                if ((r & 15ULL) == 0ULL) {
                    lg[i] = -INFINITY;
                } else {
                    float v = ((float)((int)(r & 65535ULL) - 32768)) * 0.001953125f;
                    lg[i] = v;
                    if (v > gmax) gmax = v;
                }
            }
            if ((vec & 1) && gmax > -1.0e38f) {
                min_p_cut = gmax - 2.5f;
            }
        }
        if (is_full_v) full_vocab_cases++;

        int32_t seed_lo = (int32_t)(uint32_t)xorshift64(&rng);
        int32_t seed_hi = (int32_t)(uint32_t)xorshift64(&rng);
        int32_t step_id = vec * 3 + 1;

        /* Path A: Scalar #ref_of CPU twin (1-block canonical & nb-block twin) */
        for (int b_i = 0; b_i < nb; b_i++) {
            c_q4k_gumbel_s1_ref(b_i, 1, V, nb, inv_temp, min_p_cut, seed_lo, seed_hi, step_id,
                                vf32(lg, V), vf32(ref_pval, nb), vu32(ref_pidx, nb));
        }
        uint32_t ref_tok = 0, ref_fb = 0;
        c_q4k_argmax_s2_ref(0, 1, V, nb, EOS_ID, vf32(ref_pval, nb), vu32(ref_pidx, nb),
                            vu32(&ref_tok, 1), vu32(&ref_fb, 1));

        /* Also verify n_blocks invariance against 1-block scalar reference */
        float    ref1_pv = 0.0f;
        uint32_t ref1_pi = 0, ref1_tok = 0, ref1_fb = 0;
        c_q4k_gumbel_s1_ref(0, 1, V, 1, inv_temp, min_p_cut, seed_lo, seed_hi, step_id,
                            vf32(lg, V), vf32(&ref1_pv, 1), vu32(&ref1_pi, 1));
        c_q4k_argmax_s2_ref(0, 1, V, 1, EOS_ID, vf32(&ref1_pv, 1), vu32(&ref1_pi, 1),
                            vu32(&ref1_tok, 1), vu32(&ref1_fb, 1));
        CHECK(ref_tok == ref1_tok && ref_fb == ref1_fb);

        /* Path B: Real Apple Silicon Metal 4 GPU (#pragma METAL fp contract(fast)) */
        PmBatch batch = NULL;
        double gpu_s = 0.0;
        CHECK(pm_begin(&batch) == PM_OK);
        PmArg g1[11] = {
            p_i(1), p_i(V), p_i(nb),
            p_f(inv_temp), p_f(min_p_cut),
            p_i(seed_lo), p_i(seed_hi), p_i(step_id),
            p_v(b_logits, V), p_v(b_pval, nb), p_v(b_pidx, nb)
        };
        PmArg g2[8] = {
            p_i(1), p_i(V), p_i(nb), p_u32(EOS_ID),
            p_v(b_pval, nb), p_v(b_pidx, nb), p_v(b_out, 1), p_v(b_fb, 1)
        };
        CHECK(pm_launch(batch, k_gumbel_s1, nb, 256, 256, g1, 11) == PM_OK);
        pm_barrier(batch);
        CHECK(pm_launch(batch, k_argmax_s2, 1, 1, 32, g2, 8) == PM_OK);
        CHECK(pm_wait(batch, &gpu_s) == PM_OK);
        uint32_t mtl_tok = ((const uint32_t *)pm_contents(b_out))[0];
        uint32_t mtl_fb  = ((const uint32_t *)pm_contents(b_fb))[0];

        /* Path C: CUDA kernel implementation (q4_gumbel_s1 + q4_argmax_conf_s2, -ffp-contract=off) */
        for (int b_i = 0; b_i < nb; b_i++) {
            c_q4_gumbel_s1(b_i, 1, V, nb, 0, inv_temp, min_p_cut, seed_lo, seed_hi, step_id,
                           vf32(lg, V), vf32(cu_pval, nb), vs32(cu_pidx, nb), vf32(cu_psum, nb));
        }
        int32_t  cu_tok = -1;
        float    cu_pr  = 0.0f;
        uint32_t cu_fb  = 0;
        c_q4_argmax_conf_s2(0, 1, V, nb, 0, EOS_ID,
                            vf32(cu_pval, nb), vs32(cu_pidx, nb), vf32(cu_psum, nb),
                            vu32(dv_ptr, 1), vs32(&cu_tok, 1), vf32(&cu_pr, 1), vu32(&cu_fb, 1));

        if (mtl_tok != ref_tok || (uint32_t)cu_tok != ref_tok || mtl_fb != ref_fb || cu_fb != ref_fb) {
            fprintf(stderr,
                    "[MISMATCH] vec=%d V=%d nb=%d kind=%d ref=(%u,fb=%u) metal=(%u,fb=%u) cuda=(%d,fb=%u)\n",
                    vec, V, nb, kind, ref_tok, ref_fb, mtl_tok, mtl_fb, cu_tok, cu_fb);
            return 1;
        }
        if (kind == 0) {
            CHECK(mtl_tok == EOS_ID && mtl_fb == 1u && mtl_tok != 0u);
        }
        exact_matches++;
    }

    printf("[PASS] PBD-02 10,000-vector Q1.31 GPU sampling parity: %d / %d (100.000%%) bit-exact "
           "(near_ties=%d, all_masked=%d, full_248k=%d, max_gumbel_err=%.3e nats)\n",
           exact_matches, TOTAL_VECS, near_tie_cases, all_masked_cases, full_vocab_cases, max_gumbel_abs_err);

    free(ref_pval); free(ref_pidx); free(cu_pval); free(cu_pidx); free(cu_psum);
    pm_free(b_logits); pm_free(b_pval); pm_free(b_pidx); pm_free(b_psum);
    pm_free(b_dvocab); pm_free(b_out); pm_free(b_prob); pm_free(b_fb);
    pm_kernel_free(k_gumbel_s1); pm_kernel_free(k_argmax_s1); pm_kernel_free(k_argmax_s2);
    pm_kernel_free(k_conf_s1); pm_kernel_free(k_conf_s2);
    pm_unload(mod);
    return 0;
}

/* ---- Real Qwen4Session All-Masked Sampling & Latch Verification ---- */

static int run_session_eos_suite(const char *metal_src_path, const char *gguf_path) {
    Qwen4SessionOpts cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.gguf_path = gguf_path;
    cfg.kernel_path = metal_src_path;
    cfg.max_ctx = 64;
    cfg.draft_k = 0;
    cfg.prefix_slots = 0;
    cfg.prefix_vram_mb = -1;
    cfg.prefix_ram_mb = -1;
    cfg.no_dflash = 1;

    char err[512] = {0};
    Qwen4Session *s = NULL;
    if (qwen4_session_open(&cfg, &s, err, sizeof(err)) != 0 || !s) {
        fprintf(stderr, "[FAIL] qwen4_session_open failed: %s\n", err);
        return 1;
    }
    CHECK(qwen4_session_consume_eos_fallback(s) == 0);

    const int V = qwen4_session_vocab_size(s);
    CHECK(V == QWEN4_VOCAB_SIZE);
    float *ext = (float *)malloc((size_t)V * sizeof(float));
    uint8_t *sp_mask = (uint8_t *)calloc((size_t)V, 1u);
    CHECK(ext != NULL && sp_mask != NULL);

    uint64_t rng = 42ULL;
    for (int mode = 0; mode < 5; mode++) {
        for (int i = 0; i < V; i++) {
            ext[i] = (mode == 0) ? -INFINITY : ((mode == 1) ? -3.0e38f : -5.0f);
            sp_mask[i] = 1u;
        }
        if (mode == 2) {
            for (int i = 0; i < V; i++) ext[i] = -3.0e38f;
            /* Only space token 32 unmasked in logits, while mask_indent masks space token 32 */
            ext[32] = 12.0f;
        } else if (mode == 3 || mode == 4) {
            for (int i = 0; i < V; i++) ext[i] = -3.0e38f;
        }
        CHECK(qwen4_set_external_logits(s, ext, V) == 0);

        Qwen4SampleParams sp;
        memset(&sp, 0, sizeof(sp));
        sp.top_p = 1.0f;
        int32_t rec_tok = 17;
        if (mode == 0) {
            sp.temperature = 0.0f; /* GPU greedy argmax */
        } else if (mode == 1) {
            sp.temperature = 0.8f; sp.top_k = 0; sp.top_p = 1.0f; sp.min_p = 0.0f; /* GPU Gumbel */
        } else if (mode == 2) {
            sp.temperature = 0.7f; sp.mask_indent = 1; sp.space_only_mask = sp_mask; /* CPU indent-mask empty */
        } else if (mode == 3) {
            sp.temperature = 0.9f; sp.top_k = 40; sp.top_p = 0.95f; /* GPU topk64 all-masked */
        } else {
            sp.temperature = 0.6f; sp.presence_penalty = 1.0f;
            sp.recent_tokens = &rec_tok; sp.n_recent_tokens = 1; /* Penalized GPU path */
        }
        int32_t tok = qwen4_sample(s, &sp, &rng);
        CHECK(tok == QWEN4_TOK_IM_END);
        CHECK(tok != 0);
        CHECK(qwen4_session_consume_eos_fallback(s) == 1);
        CHECK(qwen4_session_consume_eos_fallback(s) == 0);
    }

    free(sp_mask);
    free(ext);
    qwen4_session_close(s);
    printf("[PASS] PBD-02 Qwen4Session Metal 4 all-masked EOS fallback & latch verified across 5 sampling modes\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <qwen4-kernels.metal> <out-synth.gguf>\n", argv[0]);
        return 2;
    }
    const char *metal_path = argv[1];
    const char *gguf_path  = argv[2];

    CHECK(write_synthetic_qwen4_gguf(gguf_path) == 0);

    int rc = run_10k_kernel_parity_suite(metal_path);
    if (rc == 0) {
        rc = run_session_eos_suite(metal_path, gguf_path);
    }
    return rc;
}
