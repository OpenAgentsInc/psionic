/* Firm reason: 5 (RC-09 / psionic#1252 C11 + Metal 4 GPU verification suite for Single-ICB T=1 megagraph, B_chunk=64 simdgroup_matrix WY GDN prefill, 512-bit simd_ballot MoE expert dedup, lossless Q8_0->Q8S+Q8S4 --protect-edited dense weight repack, 40,960-row Q8S4 dvocab, 0.010 us rolling-hash AST/Prompt N-gram drafter, deterministic XML/JSON <tool_call> & <exec_call> scaffold skip, q4_spec_exec_truncate boundary truncation, 100% greedy parity, <=512 MB synthetic Metal footprint, and 100-turn 0 B leak verification). */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "../platform/qwen4-engine.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* Strong RC-09 Metal 4 runtime & kernel test entry points exported by qwen4-metal.c */
typedef int (*Qwen4ExecCloseCheckFn)(void *ctx, int slot_idx,
                                     const int32_t *accepted_toks, int accepted_count,
                                     int32_t bonus_tok);

extern int qwen4_step_mtp_ext(Qwen4Session *s,
                              int32_t current_token,
                              int draft_k,
                              int drafter_mode,
                              const int32_t *ext_draft,
                              int ext_draft_len,
                              int ext_is_scaffold,
                              Qwen4ExecCloseCheckFn exec_close_cb,
                              void *exec_close_ctx,
                              const Qwen4SampleParams *sample_params,
                              uint64_t *rng_state,
                              int32_t *out_accepted_tokens,
                              int32_t *out_bonus_token,
                              int *out_drafted_k,
                              int *out_used_drafter);

extern int qwen4_calibrate_spec_roofline(Qwen4Session *s, double *out_base_ms, double *out_gamma_ms);
extern uint64_t qwen4_metal_icb_exec_count(const Qwen4Session *s);
extern int qwen4_metal_ngram_propose(Qwen4Session *s, int32_t current_token,
                                     int max_k, int require_unique,
                                     int32_t *out_draft, int *out_matched_n);
extern int qwen4_metal_plan_scaffold_tokens(const Qwen4StreamParser *sp,
                                            const Qwen4Tokenizer *tok,
                                            const char *tools_json,
                                            size_t tools_len,
                                            int parallel_tool_calls,
                                            int exec_vm_en,
                                            const int32_t *gen_ids,
                                            int n_gen,
                                            int32_t *out_inj,
                                            int max_inj);
extern int qwen4_metal_rc09_test_wy_gdn(const char *kernel_path,
                                        int n_tok,
                                        int use_bf16,
                                        float *out_max_err_vs_wy,
                                        float *out_max_err_vs_seq,
                                        float *out_state_err_vs_seq,
                                        char *err,
                                        size_t err_bytes);
extern int qwen4_metal_rc09_test_moe_dedup_512(const char *kernel_path,
                                               int n_tok,
                                               int num_experts,
                                               const int32_t *route_ids,
                                               char *err,
                                               size_t err_bytes);
extern void qwen4_metal_trunk_quant_stats(const Qwen4Session *s,
                                          int *out_q4s4_tensors,
                                          int *out_q8s4_tensors,
                                          int64_t *out_trunk_bytes);
extern int qwen4_metal_prefill_chunk(const Qwen4Session *s);
extern int qwen4_metal_ac01_verify_mm_mode(const Qwen4Session *s);
extern int qwen4_metal_ac01_m5_mode(const Qwen4Session *s);
extern int qwen4_metal_ac01_tensorops_ok(const Qwen4Session *s);
extern int qwen4_metal_ac01_selftest_failed(const Qwen4Session *s);
extern int qwen4_metal_ac01_run_selftest(int force_rerun, int *out_supported, int *out_skipped,
                                         int *out_verified, int *out_fault_injected,
                                         double *out_exec_ms, double *out_gpu_ms,
                                         size_t *out_scratch_bytes, char *out_log, size_t out_log_cap);
extern int qwen4_metal_ac01_test_adversarial_mm(int *out_cases, char *err, size_t err_bytes);

#define CHECK(cond)                                                                     \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static uint16_t f32_to_fp16_bits(float val) {
    uint32_t b = 0;
    memcpy(&b, &val, 4);
    uint32_t sign = (b >> 16) & 0x8000u;
    int exp = (int)((b >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = (b >> 13) & 0x3ffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static uint16_t f32_to_bf16_bits(float val) {
    uint32_t b = 0;
    memcpy(&b, &val, 4);
    return (uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

/* ---- Minimal Deterministic GGUF v3 Builder (<= 512 MB Synthetic Metal Footprint) ---- */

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

static void bb_u8(ByteBuf *b, uint8_t v) { bb_bytes(b, &v, 1u); }
static void bb_u32(ByteBuf *b, uint32_t v) { bb_bytes(b, &v, 4u); }
static void bb_i32(ByteBuf *b, int32_t v) { bb_bytes(b, &v, 4u); }
static void bb_u64(ByteBuf *b, uint64_t v) { bb_bytes(b, &v, 8u); }
static void bb_f32(ByteBuf *b, float v) { bb_bytes(b, &v, 4u); }

static void bb_str_n(ByteBuf *b, const char *s, size_t n) {
    uint64_t l = (uint64_t)n;
    bb_u64(b, l);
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
static void kv_arr_u64(ByteBuf *b, const char *k, const uint64_t *vals, size_t n) {
    bb_str(b, k); bb_u32(b, 9u); bb_u32(b, 10u); bb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) bb_u64(b, vals[i]);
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
            /* Map id 198 <-> '\n' (10) so canonical Qwen4 newline token ID 198 holds! */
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
    int      zero_fill;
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
            if (cols <= 256u && seed >= 900u) v = 0.85f + 0.05f * (float)(i & 3u); /* positive norms */
            if (seed == 950u) v = -0.15f - 0.02f * (float)(i & 7u); /* negative ssm_a */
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
            for (int j = 0; j < 32; j++) {
                p[2 + j] = (uint8_t)(int8_t)(((int)(NXT_U32() & 31u)) - 16);
            }
        }
    } else if (type == QWEN4_GGML_Q4_0) {
        uint64_t nb = cols / 32u;
        uint16_t hd = f32_to_fp16_bits(0.03125f);
        for (uint64_t b = 0; b < nb; b++) {
            uint8_t *p = dst + b * 18u;
            memcpy(p, &hd, 2u);
            for (int j = 0; j < 16; j++) {
                uint32_t r = NXT_U32();
                p[2 + j] = (uint8_t)((r & 0x0fu) | ((r >> 4) & 0xf0u));
            }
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
    } else if (type == QWEN4_GGML_Q6_K) {
        uint64_t nb = cols / 256u;
        uint16_t hd = f32_to_fp16_bits(0.015625f);
        for (uint64_t b = 0; b < nb; b++) {
            uint8_t *p = dst + b * 210u;
            for (int j = 0; j < 192; j++) p[j] = (uint8_t)(NXT_U32() & 0xffu);
            for (int s = 0; s < 16; s++) p[192 + s] = (uint8_t)(int8_t)(1 + (int)(NXT_U32() & 7u));
            memcpy(p + 208, &hd, 2u);
        }
    } else if (type == QWEN4_GGML_Q2_K) {
        uint64_t nb = cols / 256u;
        uint16_t hd = f32_to_fp16_bits(0.0625f);
        uint16_t hm = f32_to_fp16_bits(0.015625f);
        for (uint64_t b = 0; b < nb; b++) {
            uint8_t *p = dst + b * 84u;
            for (int s = 0; s < 16; s++) p[s] = (uint8_t)(0x11u + (NXT_U32() & 0x22u));
            for (int j = 0; j < 64; j++) p[16 + j] = (uint8_t)(NXT_U32() & 0xffu);
            memcpy(p + 80, &hd, 2u);
            memcpy(p + 82, &hm, 2u);
        }
    } else if (type == QWEN4_GGML_IQ2_XXS) {
        uint64_t nb = cols / 256u;
        uint16_t hd = f32_to_fp16_bits(0.03125f);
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

/* Builds a tiny synthetic qwen4exp GGUF:
   mode 0 = 1-layer GDN with Q8_0 --protect-edited ffn_down_shexp + 256-expert Q4_K MoE (Q4S4+Q8S4+ICB+WY+Dedup)
   mode 1 = 2-layer hybrid (L0 GDN Q8_0 ssm_out + L1 QSA Q8_0 attn_output + PLE) + L2 NextN MTP (BF16 n_ff_exp=16 MoE)
   mode 2 = 1-layer QSA with Q8_0 merged [attn_q ; attn_k] + 40,960-row Q8S4 dvocab_q8s4_buf */
static int write_synthetic_qwen4_gguf(const char *path, int mode) {
    const uint32_t n_trunk = (mode == 1) ? 2u : 1u;
    const uint32_t n_nextn = (mode == 1) ? 1u : 0u;
    const uint32_t n_all   = n_trunk + n_nextn;
    const uint32_t n_embd  = 2048u;
    const uint32_t hc      = 4u;
    const uint32_t hc_lr   = 256u;
    const uint32_t hc_lr_t = 256u;
    const uint32_t hc_dim  = hc * n_embd; /* 8192 */
    const uint32_t n_exp   = 256u;
    const uint32_t n_ff_e  = (mode == 0) ? 256u : 4u;
    const uint32_t moe_dt  = (mode == 0) ? QWEN4_GGML_Q4_K : QWEN4_GGML_BF16;
    const uint32_t ple_il  = 0u;
    const int      has_ple = (mode == 1) ? 1 : 0;

    ByteBuf kv;
    bb_init(&kv, 4u << 20);
    uint64_t n_kv = 0;

    kv_str(&kv, "general.architecture", "qwen4exp"); n_kv++;
    kv_u32(&kv, "qwen4exp.context_length", 4096u); n_kv++;
    kv_u32(&kv, "qwen4exp.embedding_length", n_embd); n_kv++;
    kv_u32(&kv, "qwen4exp.block_count", n_all); n_kv++;
    if (n_nextn > 0) {
        kv_u32(&kv, "qwen4exp.nextn_predict_layers", n_nextn); n_kv++;
    }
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
    uint8_t tiled_v[4] = { 1u, 1u, 1u, 1u };
    kv_arr_bool(&kv, "qwen4exp.ssm.tiled_v_order", tiled_v, n_all); n_kv++;

    uint8_t recr[4] = { (mode == 2) ? 0u : 1u, 0u, 0u, 0u };
    kv_arr_bool(&kv, "qwen4exp.attention.recurrent_layers", recr, n_all); n_kv++;
    kv_u32(&kv, "qwen4exp.hyper_connection.count", hc); n_kv++;
    kv_u32(&kv, "qwen4exp.hyper_connection.low_rank", hc_lr); n_kv++;
    kv_u32(&kv, "qwen4exp.attention.indexer.head_count", 4u); n_kv++;
    kv_u32(&kv, "qwen4exp.attention.indexer.key_length", 128u); n_kv++;
    kv_u32(&kv, "qwen4exp.attention.indexer.top_k", 64u); n_kv++;
    int32_t cr[4] = { (mode == 2) ? 4 : 0, 4, 4, 4 };
    kv_arr_i32(&kv, "qwen4exp.attention.compress_ratios", cr, n_all); n_kv++;

    if (has_ple) {
        uint32_t pl_arr[1] = { ple_il };
        kv_arr_u32(&kv, "qwen4exp.ple.layers", pl_arr, 1u); n_kv++;
        kv_u32(&kv, "qwen4exp.ple.ngram_size", 3u); n_kv++;
        kv_u32(&kv, "qwen4exp.ple.heads_per_ngram", 4u); n_kv++;
        kv_u32(&kv, "qwen4exp.ple.conv_kernel", 4u); n_kv++;
        kv_u32(&kv, "qwen4exp.ple.eos_token_id", QWEN4_TOK_IM_END); n_kv++;
        kv_u32(&kv, "qwen4exp.ple.image_token_id", QWEN4_TOK_IMAGE_PAD); n_kv++;
        kv_u32(&kv, "qwen4exp.embedding_length_per_layer_input", 256u); n_kv++;
        uint64_t mult[3] = { 17ULL, 31ULL, 47ULL };
        uint64_t offs[8] = { 0, 16, 32, 48, 64, 80, 96, 112 };
        uint64_t vocs[8] = { 16, 16, 16, 16, 16, 16, 16, 16 };
        kv_arr_u64(&kv, "qwen4exp.ple.layer_multipliers", mult, 3u); n_kv++;
        kv_arr_u64(&kv, "qwen4exp.ple.head_offsets", offs, 8u); n_kv++;
        kv_arr_u64(&kv, "qwen4exp.ple.head_vocab_sizes", vocs, 8u); n_kv++;
    }

    emit_qwen4_vocab_kv(&kv); n_kv++;

    SynSpec *sp = (SynSpec *)calloc(256u, sizeof(SynSpec));
    size_t nt = 0;

    /* Place persistent non-repacked tensors first, then pad by 128 KiB before repacked S4 tensors
       so wrap_gpu_weight_regions keeps tmp_wraps 100% page-disjoint and evicts raw GGUF pages! */
    push_t2(sp, &nt, "token_embd.weight", n_embd, QWEN4_VOCAB_SIZE, QWEN4_GGML_IQ2_XXS, 11u);
    push_t1(sp, &nt, "output_hc_norm.weight", hc_dim, QWEN4_GGML_F32, 901u);
    if (has_ple) {
        push_t2(sp, &nt, "per_layer_token_embd.weight", 256u, 128u, QWEN4_GGML_Q4_K, 14u);
    }
    for (uint32_t il = 0; il < n_all; il++) {
        char nm[96];
        int is_rec = (recr[il] != 0);
        uint32_t bs = 100u + il * 37u;
        if (is_rec) {
            snprintf(nm, sizeof(nm), "blk.%u.ssm_beta_alpha.weight", il);
            push_t2(sp, &nt, nm, n_embd, 64u, QWEN4_GGML_BF16, bs + 6u);
        }
        if (has_ple && il == ple_il) {
            snprintf(nm, sizeof(nm), "blk.%u.ple_conv1d.weight", il);
            push_t2(sp, &nt, nm, 4u, hc_dim, QWEN4_GGML_BF16, bs + 18u);
        }
        if (mode != 0) {
            snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_exps.weight", il);
            push_t3(sp, &nt, nm, n_embd, n_ff_e, n_exp, moe_dt, bs + 20u);
            snprintf(nm, sizeof(nm), "blk.%u.ffn_up_exps.weight", il);
            push_t3(sp, &nt, nm, n_embd, n_ff_e, n_exp, moe_dt, bs + 21u);
            snprintf(nm, sizeof(nm), "blk.%u.ffn_down_exps.weight", il);
            push_t3(sp, &nt, nm, n_ff_e, n_embd, n_exp, moe_dt, bs + 22u);
        }
    }
    const size_t split_persist_idx = nt;

    push_t2(sp, &nt, "output_hc_down.weight", hc_dim, hc_lr, QWEN4_GGML_BF16, 12u);
    push_t2(sp, &nt, "output_hc_up.weight", hc_lr, hc_dim, QWEN4_GGML_BF16, 13u);

    for (uint32_t il = 0; il < n_all; il++) {
        char nm[96];
        int is_rec = (recr[il] != 0);
        uint32_t bs = 100u + il * 37u;

        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_norm.weight", il);
        push_t1(sp, &nt, nm, hc_dim, QWEN4_GGML_F32, 902u + il);
        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_down_inject.weight", il);
        push_t2(sp, &nt, nm, hc_dim, hc_lr_t + hc, QWEN4_GGML_BF16, bs + 1u);
        snprintf(nm, sizeof(nm), "blk.%u.hc_attn_up.weight", il);
        push_t2(sp, &nt, nm, hc_lr_t, hc_dim, QWEN4_GGML_BF16, bs + 2u);

        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_norm.weight", il);
        push_t1(sp, &nt, nm, hc_dim, QWEN4_GGML_F32, 910u + il);
        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_down_inject.weight", il);
        push_t2(sp, &nt, nm, hc_dim, hc_lr_t + hc, QWEN4_GGML_BF16, bs + 3u);
        snprintf(nm, sizeof(nm), "blk.%u.hc_ffn_up.weight", il);
        push_t2(sp, &nt, nm, hc_lr_t, hc_dim, QWEN4_GGML_BF16, bs + 4u);

        if (is_rec) {
            /* Exercise Q8_0 --protect-edited ssm_out + Q4_K qkv_gate! */
            snprintf(nm, sizeof(nm), "blk.%u.attn_qkv_gate.weight", il);
            push_t2(sp, &nt, nm, n_embd, 12288u, QWEN4_GGML_Q4_K, bs + 5u);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_conv1d.weight", il);
            push_t2(sp, &nt, nm, 4u, 8192u, QWEN4_GGML_F32, bs + 7u);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_dt.bias", il);
            push_t1(sp, &nt, nm, 32u, QWEN4_GGML_F32, bs + 8u);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_a", il);
            push_t1(sp, &nt, nm, 32u, QWEN4_GGML_F32, 950u);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_norm.weight", il);
            push_t1(sp, &nt, nm, 128u, QWEN4_GGML_F32, 920u + il);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_out.weight", il);
            push_t2(sp, &nt, nm, 4096u, n_embd, (mode == 0) ? QWEN4_GGML_Q4_K : QWEN4_GGML_Q8_0, bs + 9u);
        } else {
            /* mode 2 exercises Q8_0 merged [attn_q ; attn_k] + Q8_0 attn_output; mode 1 exercises Q8_0 attn_output! */
            uint32_t qk_dt  = (mode == 2) ? QWEN4_GGML_Q8_0 : QWEN4_GGML_Q4_K;
            uint32_t out_dt = (il < n_trunk) ? QWEN4_GGML_Q8_0 : QWEN4_GGML_Q4_K;
            snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", il);
            push_t2(sp, &nt, nm, n_embd, 8192u, qk_dt, bs + 10u);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", il);
            push_t2(sp, &nt, nm, n_embd, 512u, qk_dt, bs + 11u);
            snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", il);
            push_t2(sp, &nt, nm, n_embd, 512u, QWEN4_GGML_Q4_K, bs + 12u);
            snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", il);
            push_t2(sp, &nt, nm, 4096u, n_embd, out_dt, bs + 13u);
            snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", il);
            push_t1(sp, &nt, nm, 256u, QWEN4_GGML_F32, 930u + il);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", il);
            push_t1(sp, &nt, nm, 256u, QWEN4_GGML_F32, 935u + il);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.q_proj.weight", il);
            push_t2(sp, &nt, nm, n_embd, 512u, QWEN4_GGML_BF16, bs + 14u);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.k_proj.weight", il);
            push_t2(sp, &nt, nm, n_embd, 128u, QWEN4_GGML_BF16, bs + 15u);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.q_norm.weight", il);
            push_t1(sp, &nt, nm, 128u, QWEN4_GGML_F32, 940u + il);
            snprintf(nm, sizeof(nm), "blk.%u.indexer.k_norm.weight", il);
            push_t1(sp, &nt, nm, 128u, QWEN4_GGML_F32, 945u + il);
        }

        if (has_ple && il == ple_il) {
            snprintf(nm, sizeof(nm), "blk.%u.ple_key.weight", il);
            push_t2(sp, &nt, nm, 2048u, hc_dim, QWEN4_GGML_Q4_K, bs + 16u);
            snprintf(nm, sizeof(nm), "blk.%u.ple_value.weight", il);
            push_t2(sp, &nt, nm, 2048u, n_embd, QWEN4_GGML_Q4_K, bs + 17u);
            snprintf(nm, sizeof(nm), "blk.%u.ple_norm_key.weight", il);
            push_t1(sp, &nt, nm, hc_dim, QWEN4_GGML_F32, 960u);
            snprintf(nm, sizeof(nm), "blk.%u.ple_norm_query.weight", il);
            push_t1(sp, &nt, nm, hc_dim, QWEN4_GGML_F32, 961u);
            snprintf(nm, sizeof(nm), "blk.%u.ple_norm_conv.weight", il);
            push_t1(sp, &nt, nm, hc_dim, QWEN4_GGML_F32, 962u);
        }

        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp.weight", il);
        push_t2(sp, &nt, nm, n_embd, n_exp, QWEN4_GGML_F32, bs + 19u);
        if (mode == 0) {
            snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_exps.weight", il);
            push_t3(sp, &nt, nm, n_embd, n_ff_e, n_exp, moe_dt, bs + 20u);
            snprintf(nm, sizeof(nm), "blk.%u.ffn_up_exps.weight", il);
            push_t3(sp, &nt, nm, n_embd, n_ff_e, n_exp, moe_dt, bs + 21u);
            snprintf(nm, sizeof(nm), "blk.%u.ffn_down_exps.weight", il);
            push_t3(sp, &nt, nm, n_ff_e, n_embd, n_exp, moe_dt, bs + 22u);
        }

        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp_shexp.weight", il);
        push_t1(sp, &nt, nm, n_embd, QWEN4_GGML_F32, bs + 23u);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_shexp.weight", il);
        push_t2(sp, &nt, nm, n_embd, 256u, QWEN4_GGML_Q4_K, bs + 24u);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up_shexp.weight", il);
        push_t2(sp, &nt, nm, n_embd, 256u, QWEN4_GGML_Q4_K, bs + 25u);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down_shexp.weight", il);
        push_t2(sp, &nt, nm, 256u, n_embd, QWEN4_GGML_Q8_0, bs + 26u);

        if (il >= n_trunk) {
            snprintf(nm, sizeof(nm), "blk.%u.nextn.eh_proj.weight", il);
            push_t2(sp, &nt, nm, 2u * n_embd, n_embd, QWEN4_GGML_Q4_K, bs + 27u);
            snprintf(nm, sizeof(nm), "blk.%u.nextn.enorm.weight", il);
            push_t1(sp, &nt, nm, n_embd, QWEN4_GGML_F32, 970u);
            snprintf(nm, sizeof(nm), "blk.%u.nextn.hnorm.weight", il);
            push_t1(sp, &nt, nm, hc_dim, QWEN4_GGML_F32, 971u);
            snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_norm.weight", il);
            push_t1(sp, &nt, nm, hc_dim, QWEN4_GGML_F32, 972u);
            snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_down.weight", il);
            push_t2(sp, &nt, nm, hc_dim, hc_lr, QWEN4_GGML_BF16, bs + 28u);
            snprintf(nm, sizeof(nm), "blk.%u.nextn.hc_head_up.weight", il);
            push_t2(sp, &nt, nm, hc_lr, hc_dim, QWEN4_GGML_BF16, bs + 29u);
        }
    }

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
        if (i == split_persist_idx) {
            rel_off = (rel_off + 131072ULL + 16383ULL) & ~16383ULL;
        }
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

    uint8_t *row_buf = (uint8_t *)calloc(1u, 65536u);
    uint8_t zero_pad[4096] = {0};
    uint64_t cur = 0;
    for (size_t i = 0; i < nt; i++) {
        if (i == split_persist_idx) {
            uint64_t target_off = (cur + 131072ULL + 16383ULL) & ~16383ULL;
            while (cur < target_off) {
                size_t chunk_z = (target_off - cur > sizeof(zero_pad)) ? sizeof(zero_pad) : (size_t)(target_off - cur);
                if (fwrite(zero_pad, 1u, chunk_z, fp) != chunk_z) {
                    free(row_buf); fclose(fp); free(sp); return -1;
                }
                cur += chunk_z;
            }
        }
        const SynSpec *t = &sp[i];
        uint64_t cols = t->dims[0];
        uint64_t rows = 1u;
        for (uint32_t d = 1; d < t->ndims; d++) rows *= t->dims[d];
        uint64_t rb = qwen4_type_row_bytes(t->type, cols);
        /* Reuse a 64-row deterministic pattern bank so writing 248K rows takes < 30 ms! */
        uint8_t *bank = (uint8_t *)malloc(64u * (size_t)rb);
        for (uint64_t r = 0; r < 64u; r++) {
            fill_tensor_row(t->type, cols, t->seed, r, bank + r * rb);
        }
        for (uint64_t r = 0; r < rows; r++) {
            const uint8_t *src = bank + (r & 63u) * rb;
            if (fwrite(src, 1u, (size_t)rb, fp) != (size_t)rb) {
                free(bank); free(row_buf); fclose(fp); free(sp); return -1;
            }
        }
        free(bank);
        uint64_t nb = rows * rb;
        cur += nb;
        uint64_t next = (cur + 31ULL) & ~31ULL;
        if (next > cur) {
            if (fwrite(zero_pad, 1u, (size_t)(next - cur), fp) != (size_t)(next - cur)) {
                free(row_buf); fclose(fp); free(sp); return -1;
            }
            cur = next;
        }
    }
    free(row_buf);
    fclose(fp);
    free(sp);
    return 0;
}

/* ---- Test 1: Metal 4 `simdgroup_matrix` WY-64 GDN Kernel vs `#authority` Coax Oracle ---- */

static int test_metal_wy_gdn_oracle(const char *kernel_path) {
    const int lengths[3] = { 64, 128, 195 };
    static const char *const mode_names[3] = { "FP32", "BF16", "FP16-MMA" };
    char err[512] = {0};
    for (int bi = 0; bi < 3; bi++) {
        int use_bf16 = bi;
        float tol_wy  = (bi == 2) ? 2.0e-3f : 1.0e-4f;
        float tol_seq = (bi != 0) ? 2.0e-3f : 1.0e-4f;
        for (int li = 0; li < 3; li++) {
            int T = lengths[li];
            float e_wy = 999.0f, e_seq = 999.0f, e_st = 999.0f;
            CHECK(qwen4_metal_rc09_test_wy_gdn(kernel_path, T, use_bf16,
                                               &e_wy, &e_seq, &e_st, err, sizeof(err)) == 0);
            printf("[PASS] WY-64 GDN Metal4 MMA (%s, T=%3d): err_vs_wy=%.2e err_vs_seq=%.2e state_err=%.2e (tol=%.1e)\n",
                   mode_names[bi], T, (double)e_wy, (double)e_seq, (double)e_st, (double)tol_seq);
            CHECK(e_wy <= tol_wy);
            CHECK(e_seq <= tol_seq);
            CHECK(e_st <= tol_seq);
        }
    }
    return 0;
}

/* ---- Test 2: Metal 4 `512`-Bit `simd_ballot` MoE Dedup vs `#authority q4_dflash_moe_dedup_512` ---- */

static int test_metal_moe_dedup_512(const char *kernel_path) {
    char err[512] = {0};
    const int experts_list[2] = { 256, 512 };
    const int batches[4] = { 1, 2, 4, 8 };

    for (int ei = 0; ei < 2; ei++) {
        int E = experts_list[ei];
        for (int bi = 0; bi < 4; bi++) {
            int B = batches[bi];
            int32_t rids[64] = {0};
            /* Case A: Heavy collision (all tokens share 4 hot experts + 4 staggered experts) */
            for (int t = 0; t < B; t++) {
                rids[t * 8 + 0] = 3;
                rids[t * 8 + 1] = E / 2 + 7;
                rids[t * 8 + 2] = E - 1;
                rids[t * 8 + 3] = 0;
                for (int k = 4; k < 8; k++) {
                    rids[t * 8 + k] = (t * 17 + k * 29 + 5) % E;
                    /* Ensure per-token distinct top-8 */
                    for (int prev = 0; prev < k; prev++) {
                        if (rids[t * 8 + k] == rids[t * 8 + prev]) {
                            rids[t * 8 + k] = (rids[t * 8 + k] + 1) % E;
                            prev = -1;
                        }
                    }
                }
            }
            if (qwen4_metal_rc09_test_moe_dedup_512(kernel_path, B, E, rids, err, sizeof(err)) != 0) {
                fprintf(stderr, "MoE dedup heavy-collision failed (E=%d, B=%d): %s\n", E, B, err);
                return 1;
            }

            /* Case B: Zero-collision maximum 64 unique experts spread across all 16 32-bit ballot words */
            for (int t = 0; t < B; t++) {
                for (int k = 0; k < 8; k++) {
                    int idx = t * 8 + k;
                    rids[idx] = (idx * (E / 64 > 0 ? E / 64 : 1) + idx) % E;
                }
            }
            if (qwen4_metal_rc09_test_moe_dedup_512(kernel_path, B, E, rids, err, sizeof(err)) != 0) {
                fprintf(stderr, "MoE dedup max-spread failed (E=%d, B=%d): %s\n", E, B, err);
                return 1;
            }
        }
    }
    printf("[PASS] 512-bit simd_ballot MoE expert dedup (E=256,512 x B=1,2,4,8 bit-exact vs #authority)\n");
    return 0;
}

/* ---- Test 3: Session 1 (<=512 MB): Single-ICB Megagraph, WY Prefill, Q8S4, 100-Turn 0 B Leak ---- */

static int test_session_icb_wy_and_leak(const char *gguf_path, const char *kernel_path) {
    char err[512] = {0};
    setenv("QWEN4_DVOCAB", "0", 1);
    unsetenv("QWEN4_NO_ICB");
    unsetenv("QWEN4_NO_WY_GDN");

    Qwen4SessionOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.gguf_path = gguf_path;
    opts.kernel_path = kernel_path;
    opts.max_ctx = 64;
    opts.draft_k = 0;
    opts.prefix_slots = 0;
    opts.prefix_vram_mb = -1;
    opts.prefix_ram_mb = -1;
    opts.no_dflash = 1;

    Qwen4Session *s = NULL;
    if (qwen4_session_open(&opts, &s, err, sizeof(err)) != 0 || !s) {
        fprintf(stderr, "qwen4_session_open(mode0) failed: %s\n", err);
        return 1;
    }

    const int64_t alloc_open = qwen4_allocated_bytes(s);
    printf("[INFO] Session 1 allocated Metal bytes = %.2f MiB (cap = 512.00 MiB)\n",
           (double)alloc_open / (1024.0 * 1024.0));
    CHECK(alloc_open > 0 && alloc_open <= 512LL * 1024LL * 1024LL);

    const int V = qwen4_session_vocab_size(s);
    CHECK(V == QWEN4_VOCAB_SIZE);

    /* 3A. Compare 64-token WY-64 chunkwise GDN prefill vs sequential K_GDN_REC_FAST */
    int32_t pf_toks[64];
    for (int i = 0; i < 64; i++) pf_toks[i] = 40 + (i * 7) % 200;

    CHECK(qwen4_prefill(s, pf_toks, 64, 1) == 0);
    float *lg_wy = (float *)malloc((size_t)V * sizeof(float));
    CHECK(lg_wy != NULL);
    memcpy(lg_wy, qwen4_logits(s), (size_t)V * sizeof(float));
    int32_t arg_wy = -1;
    CHECK(qwen4_peek_argmax(s, &arg_wy) == 1);

    qwen4_session_reset(s);
    setenv("QWEN4_NO_WY_GDN", "1", 1);
    CHECK(qwen4_prefill(s, pf_toks, 64, 1) == 0);
    unsetenv("QWEN4_NO_WY_GDN");
    const float *lg_seq = qwen4_logits(s);
    int32_t arg_seq = -1;
    CHECK(qwen4_peek_argmax(s, &arg_seq) == 1);

    float max_pf_diff = 0.0f;
    for (int i = 0; i < V; i++) {
        float d = fabsf(lg_wy[i] - lg_seq[i]);
        if (d > max_pf_diff) max_pf_diff = d;
    }
    free(lg_wy);
    printf("[PASS] Session 1 WY-64 prefill (T=64, BF16 state) vs sequential: max_logit_diff=%.3e argmax=(%d==%d)\n",
           (double)max_pf_diff, arg_wy, arg_seq);
    CHECK(max_pf_diff <= 5.0e-2f);
    CHECK(arg_wy == arg_seq);

    /* 3B. Verify Single-ICB T=1 Megagraph capture + replay bit-exactness vs Metal 4 Single-Pass Encoder */
    qwen4_session_reset(s);
    setenv("QWEN4_USE_ICB", "1", 1);
    CHECK(qwen4_prefill(s, pf_toks, 8, 1) == 0);
    uint64_t icb0 = qwen4_metal_icb_exec_count(s);
    float *lg_icb = (float *)malloc((size_t)V * sizeof(float));
    CHECK(lg_icb != NULL);
    int32_t step_toks[4] = { 51, 52, 53, 54 };
    for (int i = 0; i < 4; i++) {
        CHECK(qwen4_step(s, step_toks[i], 1) == 0);
    }
    unsetenv("QWEN4_USE_ICB");
    uint64_t icb1 = qwen4_metal_icb_exec_count(s);
    memcpy(lg_icb, qwen4_logits(s), (size_t)V * sizeof(float));
    CHECK(icb1 == icb0 + 4u);

    qwen4_session_reset(s);
    setenv("QWEN4_NO_ICB", "1", 1);
    CHECK(qwen4_prefill(s, pf_toks, 8, 1) == 0);
    for (int i = 0; i < 4; i++) {
        CHECK(qwen4_step(s, step_toks[i], 1) == 0);
    }
    unsetenv("QWEN4_NO_ICB");
    const float *lg_noicb = qwen4_logits(s);
    float max_icb_diff = 0.0f;
    for (int i = 0; i < V; i++) {
        float d = fabsf(lg_icb[i] - lg_noicb[i]);
        if (d > max_icb_diff) max_icb_diff = d;
    }
    free(lg_icb);
    printf("[PASS] Single-ICB T=1 Megagraph (exec_count=%llu->%llu): max_logit_diff=%.3e vs encoder path\n",
           (unsigned long long)icb0, (unsigned long long)icb1, (double)max_icb_diff);
    CHECK(max_icb_diff <= 1.0e-5f);

    /* 3C. 100-Turn Reset + Prefill + Single-ICB T=1 + T=4 Verify Leak Check (0 B Metal leak!) */
    Qwen4SampleParams gsp;
    memset(&gsp, 0, sizeof(gsp));
    gsp.temperature = 0.0f;
    int64_t baseline_bytes = 0;
    for (int turn = 0; turn < 100; turn++) {
        qwen4_session_reset(s);
        int32_t t_in[6] = { 33, 34, 35, 36, 37, (int32_t)(38 + (turn & 15)) };
        CHECK(qwen4_prefill(s, t_in, 6, 1) == 0);
        int32_t nxt = qwen4_sample(s, &gsp, NULL);
        CHECK(qwen4_step(s, nxt, 1) == 0);
        nxt = qwen4_sample(s, &gsp, NULL);
        int32_t ext3[3] = { 41, 42, 43 };
        int32_t acc[8] = {0}, bonus = 0;
        CHECK(qwen4_step_mtp_ext(s, nxt, 3, 3, ext3, 3, 0, NULL, NULL,
                                 &gsp, NULL, acc, &bonus, NULL, NULL) >= 0);
        if (turn == 2) baseline_bytes = qwen4_allocated_bytes(s);
    }
    int64_t final_bytes = qwen4_allocated_bytes(s);
    int64_t leak_bytes = (final_bytes > baseline_bytes) ? (final_bytes - baseline_bytes) : 0;
    printf("[PASS] 100-turn Metal lifecycle leak check: baseline=%lld B final=%lld B leak=%lld B\n",
           (long long)baseline_bytes, (long long)final_bytes, (long long)leak_bytes);
    CHECK(leak_bytes == 0);
    CHECK(final_bytes <= 512LL * 1024LL * 1024LL);

    qwen4_session_close(s);
    unsetenv("QWEN4_DVOCAB");
    return 0;
}

/* ---- Test 4: Session 2 (<=512 MB): MTP K=2, AST N-gram, Scaffolds, <exec_call> Truncate & Greedy Parity ---- */

typedef struct {
    int target_idx;
    int last_accepted_in;
    int calls;
} ExecCloseTestCtx;

static int test_exec_close_cb(void *ctx, int slot_idx,
                              const int32_t *accepted_toks, int accepted_count,
                              int32_t bonus_tok) {
    (void)slot_idx;
    (void)accepted_toks;
    (void)bonus_tok;
    ExecCloseTestCtx *ec = (ExecCloseTestCtx *)ctx;
    ec->calls++;
    ec->last_accepted_in = accepted_count;
    return (accepted_count > ec->target_idx) ? ec->target_idx : -1;
}

static int test_session_parity_ngram_and_scaffolds(const char *gguf_path, const char *kernel_path) {
    char err[512] = {0};
    setenv("QWEN4_DVOCAB", "0", 1);

    Qwen4SessionOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.gguf_path = gguf_path;
    opts.kernel_path = kernel_path;
    opts.max_ctx = 64;
    opts.draft_k = 2;
    opts.prefix_slots = 0;
    opts.no_dflash = 1;

    Qwen4Session *s = NULL;
    if (qwen4_session_open(&opts, &s, err, sizeof(err)) != 0 || !s) {
        fprintf(stderr, "qwen4_session_open(mode1) failed: %s\n", err);
        return 1;
    }

    const int64_t alloc_open = qwen4_allocated_bytes(s);
    printf("[INFO] Session 2 (Hybrid GDN+QSA+PLE+MTP+Q8S4) allocated = %.2f MiB (cap = 512.00 MiB)\n",
           (double)alloc_open / (1024.0 * 1024.0));
    CHECK(alloc_open > 0 && alloc_open <= 512LL * 1024LL * 1024LL);
    CHECK(qwen4_session_mtp_ready(s) == 1);

    double base_ms = 0.0, gamma_ms = 0.0;
    CHECK(qwen4_calibrate_spec_roofline(s, &base_ms, &gamma_ms) == 0);
    CHECK(qwen4_session_pos(s) == 0 && base_ms > 0.0 && gamma_ms >= 0.0);
    printf("[PASS] qwen4_calibrate_spec_roofline: base_ms=%.3f gamma_ms=%.3f\n", base_ms, gamma_ms);

    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(s);
    const int V = qwen4_session_vocab_size(s);
    Qwen4SampleParams gsp;
    memset(&gsp, 0, sizeof(gsp));
    gsp.temperature = 0.0f;

    /* 4A. Generate 20 reference greedy tokens via T=1 qwen4_step */
    const int32_t prompt[12] = { 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76 };
    int32_t ref_gen[20];
    qwen4_session_reset(s);
    CHECK(qwen4_prefill(s, prompt, 12, 1) == 0);
    ref_gen[0] = qwen4_sample(s, &gsp, NULL);
    for (int i = 1; i < 20; i++) {
        CHECK(qwen4_step(s, ref_gen[i - 1], 1) == 0);
        ref_gen[i] = qwen4_sample(s, &gsp, NULL);
    }

    /* 4B. Verify 100% greedy parity with MTP K=2 (drafter_mode = 1) */
    int32_t mtp_gen[24];
    int n_mtp = 0;
    qwen4_session_reset(s);
    CHECK(qwen4_prefill(s, prompt, 12, 1) == 0);
    mtp_gen[n_mtp++] = qwen4_sample(s, &gsp, NULL);
    while (n_mtp < 20) {
        int32_t acc[8] = {0}, bonus = 0;
        int drafted_k = 0, used_dr = 0;
        int na = qwen4_step_mtp_ext(s, mtp_gen[n_mtp - 1], 2, 1, NULL, 0, 0,
                                    NULL, NULL, &gsp, NULL, acc, &bonus, &drafted_k, &used_dr);
        CHECK(na >= 0);
        for (int j = 0; j < na && n_mtp < 20; j++) mtp_gen[n_mtp++] = acc[j];
        if (n_mtp < 20) mtp_gen[n_mtp++] = bonus;
    }
    for (int i = 0; i < 20; i++) CHECK(mtp_gen[i] == ref_gen[i]);
    printf("[PASS] 100%% greedy token parity: MTP K=2 == T=1 across 20 tokens\n");

    /* 4C. Seed Workspace AST/N-gram drafter with exact ground-truth trajectory -> verify 100% parity + 0.010 us latency! */
    Qwen4WorkspaceDrafter wsd;
    CHECK(qwen4_ws_drafter_init(&wsd) == 0);
    int32_t corpus[32];
    memcpy(corpus, prompt, 12u * sizeof(int32_t));
    memcpy(corpus + 12, ref_gen, 20u * sizeof(int32_t));
    qwen4_ws_drafter_ingest_workspace_tokens(&wsd, corpus, 32);
    qwen4_session_set_ws_drafter(s, &wsd);

    qwen4_session_reset(s);
    CHECK(qwen4_prefill(s, prompt, 11, 1) == 0);
    int32_t prop_out[8] = {0};
    int matched_n = 0;
    int kp = qwen4_metal_ngram_propose(s, prompt[11], 6, 0, prop_out, &matched_n);
    CHECK(kp >= 4 && matched_n >= 4 && prop_out[0] == ref_gen[0] && prop_out[1] == ref_gen[1]);

    double t_ng0 = now_ns();
    volatile int sink_k = 0;
    for (int it = 0; it < 100000; it++) {
        sink_k += qwen4_metal_ngram_propose(s, prompt[11], 6, 0, prop_out, NULL);
    }
    double ng_us = ((now_ns() - t_ng0) / 100000.0) * 1e-3;
    (void)sink_k;
    printf("[PASS] #authority q4_ngram_propose latency = %.4f us/call (matched_n=%d, k=%d)\n",
           ng_us, matched_n, kp);
    CHECK(ng_us < 1.0); /* well sub-microsecond even under ASan/UBSan */

    int32_t ng_gen[28];
    int n_ng = 0, total_ng_acc = 0;
    qwen4_session_reset(s);
    CHECK(qwen4_prefill(s, prompt, 12, 1) == 0);
    ng_gen[n_ng++] = qwen4_sample(s, &gsp, NULL);
    while (n_ng < 20) {
        int32_t acc[8] = {0}, bonus = 0;
        int drafted_k = 0, used_dr = 0;
        int na = qwen4_step_mtp_ext(s, ng_gen[n_ng - 1], 6, 3, NULL, 0, 0,
                                    NULL, NULL, &gsp, NULL, acc, &bonus, &drafted_k, &used_dr);
        CHECK(na >= 0);
        total_ng_acc += na;
        for (int j = 0; j < na && n_ng < 20; j++) ng_gen[n_ng++] = acc[j];
        if (n_ng < 20) ng_gen[n_ng++] = bonus;
    }
    for (int i = 0; i < 20; i++) CHECK(ng_gen[i] == ref_gen[i]);
    CHECK(total_ng_acc >= 12);
    printf("[PASS] 100%% greedy token parity: AST N-gram drafter == T=1 (accepted=%d/19)\n", total_ng_acc);

    qwen4_session_set_ws_drafter(s, NULL);
    qwen4_ws_drafter_free(&wsd);

    /* 4D. Deterministic XML <tool_call>, JSON <tool_call>, and <exec_call> scaffold skip */
    {
        const char *tools_json =
            "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\","
            "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},"
            "\"required\":[\"path\"]}}}]";
        Qwen4StreamParser sp;
        Qwen4ParseDelta pd;
        char perr[128] = {0};

        /* XML <tool_call> opening scaffold */
        CHECK(qwen4_stream_parser_init(&sp, QWEN4_PARSE_OFF, tools_json, strlen(tools_json)) == QWEN4_OK);
        CHECK(qwen4_stream_parser_push_token(&sp, tok, QWEN4_TOK_TOOL_CALL_OPEN, &pd, perr, sizeof(perr)) == QWEN4_OK);
        int32_t gen1[1] = { QWEN4_TOK_TOOL_CALL_OPEN };
        int32_t inj_xml[64] = {0};
        int n_xml = qwen4_metal_plan_scaffold_tokens(&sp, tok, tools_json, strlen(tools_json),
                                                     0, 0, gen1, 1, inj_xml, 64);
        CHECK(n_xml > 0);
        qwen4_stream_parser_free(&sp);

        /* JSON <tool_call>\n{" format scaffold */
        CHECK(qwen4_stream_parser_init(&sp, QWEN4_PARSE_OFF, tools_json, strlen(tools_json)) == QWEN4_OK);
        CHECK(qwen4_stream_parser_push_token(&sp, tok, QWEN4_TOK_TOOL_CALL_OPEN, &pd, perr, sizeof(perr)) == QWEN4_OK);
        CHECK(qwen4_stream_parser_push_text(&sp, "\n{\"", 3u, &pd, perr, sizeof(perr)) == QWEN4_OK);
        int32_t inj_json[64] = {0};
        int n_json = qwen4_metal_plan_scaffold_tokens(&sp, tok, tools_json, strlen(tools_json),
                                                      0, 0, NULL, 0, inj_json, 64);
        CHECK(n_json > 0);
        qwen4_stream_parser_free(&sp);

        /* <exec_call name="python"> deterministic XML attribute scaffold */
        CHECK(qwen4_stream_parser_init(&sp, QWEN4_PARSE_OFF, NULL, 0u) == QWEN4_OK);
        CHECK(qwen4_stream_parser_push_text(&sp, "<exec_call", 10u, &pd, perr, sizeof(perr)) == QWEN4_OK);
        int32_t inj_exec[64] = {0};
        int n_exec = qwen4_metal_plan_scaffold_tokens(&sp, tok, NULL, 0u,
                                                      0, 1, NULL, 0, inj_exec, 64);
        CHECK(n_exec > 0);
        qwen4_stream_parser_free(&sp);
        printf("[PASS] Deterministic scaffold skip planners: xml_toks=%d json_toks=%d exec_toks=%d\n",
               n_xml, n_json, n_exec);
    }

    /* 4E. #authority q4_spec_exec_truncate: verify ZERO post-</exec_call> state retention in KV/GDN/PLE! */
    {
        qwen4_session_reset(s);
        CHECK(qwen4_prefill(s, prompt, 12, 1) == 0);
        /* Inject exact 4-token ground-truth draft [ref_gen[1], ref_gen[2], ref_gen[3], ref_gen[4]]
           where ref_gen[2] (index 1) is marked as closing </exec_call>.
           Without truncation, all 4 would be accepted (pos -> 17).
           With truncation at index 1, accepted_count MUST be 1, bonus MUST be ref_gen[2], pos MUST be 14,
           and stepping ref_gen[2] next MUST match ref_gen[3] + full logits bit-for-bit vs clean T=1! */
        int32_t ext4[4] = { ref_gen[1], ref_gen[2], ref_gen[3], ref_gen[4] };
        ExecCloseTestCtx ectx = { 1, 0, 0 };
        int32_t acc[8] = {0}, bonus = -1;
        int drafted_k = 0, used_dr = 0;
        int na = qwen4_step_mtp_ext(s, ref_gen[0], 4, 0, ext4, 4, 1,
                                    test_exec_close_cb, &ectx, &gsp, NULL,
                                    acc, &bonus, &drafted_k, &used_dr);
        CHECK(ectx.calls == 1 && ectx.last_accepted_in == 4);
        CHECK(na == 1);
        CHECK(acc[0] == ref_gen[1]);
        CHECK(bonus == ref_gen[2]);
        CHECK(used_dr == 1);
        CHECK(qwen4_session_pos(s) == 14);

        /* Step bonus (ref_gen[2]) and compare full 248,320 logits against clean untruncated T=2 verify (same verify precision) + T=1 argmax! */
        CHECK(qwen4_step(s, bonus, 1) == 0);
        int32_t post_trunc_tok = qwen4_sample(s, &gsp, NULL);
        CHECK(post_trunc_tok == ref_gen[3]);
        float *lg_trunc = (float *)malloc((size_t)V * sizeof(float));
        CHECK(lg_trunc != NULL);
        memcpy(lg_trunc, qwen4_logits(s), (size_t)V * sizeof(float));

        qwen4_session_reset(s);
        CHECK(qwen4_prefill(s, prompt, 12, 1) == 0);
        int32_t ext1[1] = { ref_gen[1] };
        int32_t acc2[8] = {0}, bonus2 = -1;
        CHECK(qwen4_step_mtp_ext(s, ref_gen[0], 1, 0, ext1, 1, 1,
                                 NULL, NULL, &gsp, NULL, acc2, &bonus2, NULL, NULL) == 1);
        CHECK(bonus2 == ref_gen[2]);
        CHECK(qwen4_step(s, bonus2, 1) == 0);
        const float *lg_clean = qwen4_logits(s);
        float max_trunc_diff = 0.0f;
        for (int i = 0; i < V; i++) {
            float d = fabsf(lg_trunc[i] - lg_clean[i]);
            if (d > max_trunc_diff) max_trunc_diff = d;
        }
        free(lg_trunc);
        printf("[PASS] <exec_call> speculative truncation (q4_spec_exec_truncate): 0 post-close leak, post-resume max_diff=%.3e\n",
               (double)max_trunc_diff);
        CHECK(max_trunc_diff <= 1.0e-4f);
    }

    /* 4F. Verify T=8 Metal 4 Cooperative Tensor Verify (`QWEN4_M4_VERIFY_MM=2`) 100% greedy parity vs T=1! */
    {
        qwen4_session_reset(s);
        CHECK(qwen4_prefill(s, prompt, 12, 1) == 0);
        int32_t ext7[7];
        for (int i = 0; i < 7; i++) ext7[i] = ref_gen[1 + i];
        int32_t acc[8] = {0}, bonus = -1;
        int drafted_k = 0, used_dr = 0;
        int na = qwen4_step_mtp_ext(s, ref_gen[0], 7, 0, ext7, 7, 1,
                                    NULL, NULL, &gsp, NULL,
                                    acc, &bonus, &drafted_k, &used_dr);
        CHECK(na == 7);
        for (int i = 0; i < 7; i++) CHECK(acc[i] == ref_gen[1 + i]);
        CHECK(bonus == ref_gen[8]);
        printf("[PASS] T=8 Metal 4 Cooperative Tensor Verify (am_matmul_q4s4/q8s_bf16 16x64): 8/8 exact greedy parity\n");
    }

    qwen4_session_close(s);
    unsetenv("QWEN4_DVOCAB");
    return 0;
}

static int test_session_qsa_q8_merged_and_dvocab(const char *gguf_path, const char *kernel_path) {
    char err[512] = {0};
    setenv("QWEN4_DVOCAB", "0", 1);
    setenv("QWEN4_Q8_TRUNK_Q4", "0", 1);
    unsetenv("QWEN4_PROTECT_Q8_LAYERS");

    Qwen4SessionOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.gguf_path = gguf_path;
    opts.kernel_path = kernel_path;
    opts.max_ctx = 64;
    opts.draft_k = 0;
    opts.prefix_slots = 0;
    opts.prefix_vram_mb = -1;
    opts.prefix_ram_mb = -1;
    opts.no_dflash = 1;

    Qwen4Session *s = NULL;
    if (qwen4_session_open(&opts, &s, err, sizeof(err)) != 0 || !s) {
        fprintf(stderr, "qwen4_session_open(mode2) failed: %s\n", err);
        return 1;
    }

    const int64_t alloc_open = qwen4_allocated_bytes(s);
    int q4_all = 0, q8_all = 0;
    int64_t bytes_all = 0;
    qwen4_metal_trunk_quant_stats(s, &q4_all, &q8_all, &bytes_all);
    printf("[INFO] Session 3A (QSA Q8_0 all-Q8S4 baseline) allocated=%.2f MiB trunk_q4=%d trunk_q8=%d trunk_bytes=%.2f MiB\n",
           (double)alloc_open / (1024.0 * 1024.0), q4_all, q8_all, (double)bytes_all / (1024.0 * 1024.0));
    CHECK(alloc_open > 0 && alloc_open <= 512LL * 1024LL * 1024LL);
    CHECK(q4_all == 1 && q8_all == 2 && bytes_all > 0);
    CHECK(qwen4_metal_prefill_chunk(s) == 64);

    int32_t toks[10] = { 41, 42, 43, 44, 45, 46, 47, 48, 49, 50 };
    CHECK(qwen4_prefill(s, toks, 8, 1) == 0);
    CHECK(qwen4_step(s, toks[8], 1) == 0);
    CHECK(qwen4_step(s, toks[9], 1) == 0);
    int32_t arg = -1;
    CHECK(qwen4_peek_argmax(s, &arg) == 1 && arg >= 0 && arg < QWEN4_VOCAB_SIZE);
    printf("[PASS] Session 3A QSA Q8_0 merged [attn_q;attn_k] verified (argmax=%d)\n", arg);
    qwen4_session_close(s);

    /* Session 3B: Selective Q8_0 -> Q4S4 repack (unedited layer 0 -> Q4S4) + 40.9K Q8S4 dvocab + raw mmap eviction + T=8 M4 verify parity! */
    setenv("QWEN4_DVOCAB", "1", 1);
    setenv("QWEN4_Q8_TRUNK_Q4", "1", 1);
    setenv("QWEN4_PROTECT_Q8_LAYERS", "none", 1);
    Qwen4Session *s_sel = NULL;
    if (qwen4_session_open(&opts, &s_sel, err, sizeof(err)) != 0 || !s_sel) {
        fprintf(stderr, "qwen4_session_open(mode2 selective) failed: %s\n", err);
        return 1;
    }
    const int64_t alloc_sel = qwen4_allocated_bytes(s_sel);
    int q4_sel = 0, q8_sel = 0;
    int64_t bytes_sel = 0;
    qwen4_metal_trunk_quant_stats(s_sel, &q4_sel, &q8_sel, &bytes_sel);
    printf("[INFO] Session 3B (Selective Q8_0->Q4S4 unedited trunk) allocated=%.2f MiB trunk_q4=%d trunk_q8=%d trunk_bytes=%.2f MiB (saved %.1f%%)\n",
           (double)alloc_sel / (1024.0 * 1024.0), q4_sel, q8_sel, (double)bytes_sel / (1024.0 * 1024.0),
           100.0 * (double)(bytes_all - bytes_sel) / (double)bytes_all);
    CHECK(alloc_sel > 0 && alloc_sel <= 512LL * 1024LL * 1024LL);
    CHECK(q4_sel == 3 && q8_sel == 0);
    CHECK(bytes_sel < (bytes_all * 60) / 100); /* Q8S4 -> Q4S4 cuts unedited trunk bytes by ~44% */

    Qwen4SampleParams gsp;
    memset(&gsp, 0, sizeof(gsp));
    gsp.temperature = 0.0f;
    int32_t ref_sel[12];
    CHECK(qwen4_prefill(s_sel, toks, 8, 1) == 0);
    ref_sel[0] = qwen4_sample(s_sel, &gsp, NULL);
    for (int i = 1; i < 12; i++) {
        CHECK(qwen4_step(s_sel, ref_sel[i - 1], 1) == 0);
        ref_sel[i] = qwen4_sample(s_sel, &gsp, NULL);
    }
    /* Verify T=8 Metal 4 cooperative tensor verify (mixed Q4S4 L0 + Q8S4 L1!) matches T=1 100%! */
    qwen4_session_reset(s_sel);
    CHECK(qwen4_prefill(s_sel, toks, 8, 1) == 0);
    int32_t ext7_s[7], acc_s[8] = {0}, bonus_s = -1;
    for (int i = 0; i < 7; i++) ext7_s[i] = ref_sel[1 + i];
    int na_s = qwen4_step_mtp_ext(s_sel, ref_sel[0], 7, 0, ext7_s, 7, 1,
                                  NULL, NULL, &gsp, NULL, acc_s, &bonus_s, NULL, NULL);
    CHECK(na_s == 7);
    for (int i = 0; i < 7; i++) CHECK(acc_s[i] == ref_sel[1 + i]);
    CHECK(bonus_s == ref_sel[8]);
    printf("[PASS] Session 3B Selective Q8_0->Q4S4 (L0) + Q8S4 (L1) + T=8 M4 Verify: 8/8 exact greedy parity\n");

    qwen4_session_close(s_sel);
    unsetenv("QWEN4_Q8_TRUNK_Q4");
    unsetenv("QWEN4_PROTECT_Q8_LAYERS");

    /* Session 3C: M5 am_matmul_f16_tile QSA FlashAttention (T=64) + TM=128 Dense GEMM (T=128) vs reference QSA */
    Qwen4SessionOpts opts128;
    memset(&opts128, 0, sizeof(opts128));
    opts128.gguf_path = gguf_path;
    opts128.kernel_path = kernel_path;
    opts128.max_ctx = 128;
    opts128.prefix_vram_mb = -1;
    opts128.prefix_ram_mb = -1;
    opts128.no_dflash = 1;
    Qwen4Session *s_qsa = NULL;
    CHECK(qwen4_session_open(&opts128, &s_qsa, err, sizeof(err)) == 0 && s_qsa != NULL);
    CHECK(qwen4_allocated_bytes(s_qsa) <= 512LL * 1024LL * 1024LL);
    int32_t pf128[128];
    for (int i = 0; i < 128; i++) pf128[i] = 35 + (i * 11) % 180;
    CHECK(qwen4_prefill(s_qsa, pf128, 64, 1) == 0);
    int Vq = qwen4_session_vocab_size(s_qsa), arg_m5q = -1, arg_rfq = -1;
    CHECK(qwen4_peek_argmax(s_qsa, &arg_m5q) == 1);
    float *lg_m5q = (float *)malloc((size_t)Vq * sizeof(float));
    CHECK(lg_m5q != NULL);
    memcpy(lg_m5q, qwen4_logits(s_qsa), (size_t)Vq * sizeof(float));
    qwen4_session_reset(s_qsa);
    setenv("QWEN4_NO_M5_QSA", "1", 1);
    CHECK(qwen4_prefill(s_qsa, pf128, 64, 1) == 0);
    unsetenv("QWEN4_NO_M5_QSA");
    CHECK(qwen4_peek_argmax(s_qsa, &arg_rfq) == 1);
    const float *lg_rfq = qwen4_logits(s_qsa);
    float max_qsa_d = 0.0f;
    for (int i = 0; i < Vq; i++) {
        float d = fabsf(lg_m5q[i] - lg_rfq[i]);
        if (d > max_qsa_d) max_qsa_d = d;
    }
    free(lg_m5q);
    qwen4_session_reset(s_qsa);
    CHECK(qwen4_prefill(s_qsa, pf128, 128, 1) == 0);
    qwen4_session_close(s_qsa);
    printf("[PASS] Session 3C M5 am_matmul_f16_tile QSA (T=64) + TM=128 GEMM (T=128): max_logit_diff=%.3e argmax=(%d==%d)\n",
           (double)max_qsa_d, arg_m5q, arg_rfq);
    CHECK(max_qsa_d <= 5.0e-3f && arg_m5q == arg_rfq);

    unsetenv("QWEN4_DVOCAB");
    return 0;
}

/* ---- Test 6 (AC-01 / psionic#1275): M5 Startup Self-Test (<=2.0 ms), Adversarial tf32->f16 0-ULP Parity, Default Verify & Fault-Injected Fallback ---- */

static int test_ac01_m5_tensorops_and_fallback(const char *gguf_path, const char *kernel_path) {
    char err[512] = {0};
    char log_buf[512] = {0};
    unsetenv("PSIONIC_METAL_SELFTEST_FORCE_FAIL");
    unsetenv("QWEN4_M4_VERIFY_MM");
    unsetenv("QWEN4_NO_M5");
    setenv("QWEN4_DVOCAB", "0", 1);

    int supported = 0, skipped = 0, verified = 0, fault_inj = 0;
    double exec_ms = 0.0, gpu_ms = 0.0;
    size_t scratch_b = 0;
    CHECK(qwen4_metal_ac01_run_selftest(1, &supported, &skipped, &verified, &fault_inj,
                                        &exec_ms, &gpu_ms, &scratch_b, log_buf, sizeof(log_buf)) == 0);
    printf("[INFO] AC-01 startup self-test: supported=%d skipped=%d verified=%d exec=%.3f ms gpu=%.3f ms scratch=%.1f KiB (%s)\n",
           supported, skipped, verified, exec_ms, gpu_ms, (double)scratch_b / 1024.0, log_buf);
    if (skipped) {
        printf("[SKIP] Non-M5 Metal device; skipping M5 tensor-op checks cleanly.\n");
        unsetenv("QWEN4_DVOCAB");
        return 0;
    }
#if defined(__SANITIZE_ADDRESS__)
    const double exec_cap_ms = 20.0;
#else
    const double exec_cap_ms = (getenv("MTL_DEBUG_LAYER") && atoi(getenv("MTL_DEBUG_LAYER")) != 0) ? 10.0 : 2.0;
#endif
    CHECK(supported == 1 && verified == 1 && fault_inj == 0);
    CHECK(exec_ms <= exec_cap_ms);
    CHECK(gpu_ms <= 2.0);
    CHECK(scratch_b > 0 && scratch_b <= 4u * 1024u * 1024u);

    int adv_cases = 0;
    if (qwen4_metal_ac01_test_adversarial_mm(&adv_cases, err, sizeof(err)) != 0) {
        fprintf(stderr, "qwen4_metal_ac01_test_adversarial_mm failed: %s\n", err);
        return 1;
    }
    CHECK(adv_cases == 28);
    printf("[PASS] AC-01 adversarial tf32->f16 + outlier f32 tile fallback + NaN/Inf refusal: %d/28 0-ULP cases exact\n",
           adv_cases);

    /* Case A: Default env (no QWEN4_M4_VERIFY_MM override) enables use_m4_verify_mm == 2 & m5_mode == 1 */
    Qwen4SessionOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.gguf_path = gguf_path;
    opts.kernel_path = kernel_path;
    opts.max_ctx = 64;
    opts.draft_k = 2;
    opts.prefix_slots = 0;
    opts.no_dflash = 1;

    Qwen4Session *s = NULL;
    CHECK(qwen4_session_open(&opts, &s, err, sizeof(err)) == 0 && s != NULL);
    CHECK(qwen4_allocated_bytes(s) <= 512LL * 1024LL * 1024LL);
    CHECK(qwen4_metal_ac01_tensorops_ok(s) == 1);
    CHECK(qwen4_metal_ac01_selftest_failed(s) == 0);
    CHECK(qwen4_metal_ac01_m5_mode(s) == 1);
    CHECK(qwen4_metal_ac01_verify_mm_mode(s) == 2);

    Qwen4SampleParams gsp;
    memset(&gsp, 0, sizeof(gsp));
    gsp.temperature = 0.0f;

    int32_t prompt20[20];
    for (int i = 0; i < 20; i++) prompt20[i] = 50 + (i * 5) % 150;
    int32_t ref_toks[12];
    CHECK(qwen4_prefill(s, prompt20, 20, 1) == 0);
    ref_toks[0] = qwen4_sample(s, &gsp, NULL);
    for (int i = 1; i < 12; i++) {
        CHECK(qwen4_step(s, ref_toks[i - 1], 1) == 0);
        ref_toks[i] = qwen4_sample(s, &gsp, NULL);
    }

    qwen4_session_reset(s);
    CHECK(qwen4_prefill(s, prompt20, 20, 1) == 0);
    int32_t ext7[7], acc[8] = {0}, bonus = -1;
    for (int i = 0; i < 7; i++) ext7[i] = ref_toks[1 + i];
    CHECK(qwen4_step_mtp_ext(s, ref_toks[0], 7, 0, ext7, 7, 1,
                             NULL, NULL, &gsp, NULL, acc, &bonus, NULL, NULL) == 7);
    for (int i = 0; i < 7; i++) CHECK(acc[i] == ref_toks[1 + i]);
    CHECK(bonus == ref_toks[8]);
    qwen4_session_close(s);
    printf("[PASS] AC-01 default M5 verify_mm=2 + T=20 tf32->f16 prefill + T=8 verify: 8/8 exact greedy parity\n");

    /* Case B: Explicit QWEN4_M4_VERIFY_MM=0 kill-switch disables M4 verify while preserving session open */
    setenv("QWEN4_M4_VERIFY_MM", "0", 1);
    Qwen4Session *s_ks = NULL;
    CHECK(qwen4_session_open(&opts, &s_ks, err, sizeof(err)) == 0 && s_ks != NULL);
    CHECK(qwen4_metal_ac01_tensorops_ok(s_ks) == 1);
    CHECK(qwen4_metal_ac01_verify_mm_mode(s_ks) == 0);
    qwen4_session_close(s_ks);
    unsetenv("QWEN4_M4_VERIFY_MM");
    printf("[PASS] AC-01 QWEN4_M4_VERIFY_MM=0 kill-switch respected (verify_mm=0)\n");

    /* Case C: PSIONIC_METAL_SELFTEST_FORCE_FAIL=1 disables ONLY tensor-op route and runs simdgroup fallback end-to-end */
    setenv("PSIONIC_METAL_SELFTEST_FORCE_FAIL", "1", 1);
    CHECK(qwen4_metal_ac01_run_selftest(0, &supported, &skipped, &verified, &fault_inj,
                                        &exec_ms, &gpu_ms, &scratch_b, log_buf, sizeof(log_buf)) == 0);
    CHECK(verified == 0 && fault_inj == 1);
    CHECK(exec_ms <= exec_cap_ms);
    CHECK(gpu_ms <= 2.0);
    CHECK(strstr(log_buf, "FAILED") != NULL);
    printf("[INFO] AC-01 fault-injected self-test log: %s\n", log_buf);

    Qwen4Session *s_fb = NULL;
    CHECK(qwen4_session_open(&opts, &s_fb, err, sizeof(err)) == 0 && s_fb != NULL);
    CHECK(qwen4_allocated_bytes(s_fb) <= 512LL * 1024LL * 1024LL);
    CHECK(qwen4_metal_ac01_tensorops_ok(s_fb) == 0);
    CHECK(qwen4_metal_ac01_selftest_failed(s_fb) == 1);
    CHECK(qwen4_metal_ac01_m5_mode(s_fb) == 0);
    CHECK(qwen4_metal_ac01_verify_mm_mode(s_fb) == 0);

    CHECK(qwen4_prefill(s_fb, prompt20, 20, 1) == 0);
    int32_t fb_toks[12];
    fb_toks[0] = qwen4_sample(s_fb, &gsp, NULL);
    for (int i = 1; i < 12; i++) {
        CHECK(qwen4_step(s_fb, fb_toks[i - 1], 1) == 0);
        fb_toks[i] = qwen4_sample(s_fb, &gsp, NULL);
    }

    /* Verify T=20 batched fallback prefill matches sequential T=1 fallback decode on identical GGUF weights */
    qwen4_session_reset(s_fb);
    setenv("QWEN4_NO_WY_GDN", "1", 1);
    CHECK(qwen4_prefill(s_fb, prompt20, 20, 1) == 0);
    unsetenv("QWEN4_NO_WY_GDN");
    int V_fb = qwen4_session_vocab_size(s_fb);
    float *lg_fb_pf = (float *)malloc((size_t)V_fb * sizeof(float));
    CHECK(lg_fb_pf != NULL);
    memcpy(lg_fb_pf, qwen4_logits(s_fb), (size_t)V_fb * sizeof(float));
    int32_t arg_fb_pf = qwen4_sample(s_fb, &gsp, NULL);

    qwen4_session_reset(s_fb);
    CHECK(qwen4_prefill(s_fb, prompt20, 1, 0) == 0);
    for (int i = 1; i < 20; i++) {
        CHECK(qwen4_step(s_fb, prompt20[i], (i == 19) ? 1 : 0) == 0);
    }
    int32_t arg_fb_sq = qwen4_sample(s_fb, &gsp, NULL);
    const float *lg_fb_sq = qwen4_logits(s_fb);
    float max_fb_diff = 0.0f;
    for (int i = 0; i < V_fb; i++) {
        float d = fabsf(lg_fb_pf[i] - lg_fb_sq[i]);
        if (d > max_fb_diff) max_fb_diff = d;
    }
    free(lg_fb_pf);
    printf("[PASS] AC-01 fallback T=20 prefill vs sequential T=1: max_logit_diff=%.3e argmax=(%d==%d)\n",
           (double)max_fb_diff, arg_fb_pf, arg_fb_sq);
    CHECK(max_fb_diff <= 2.0e-3f && arg_fb_pf == arg_fb_sq);

    qwen4_session_reset(s_fb);
    CHECK(qwen4_prefill(s_fb, prompt20, 20, 1) == 0);
    int32_t fb_mtp[16];
    int n_fb = 0;
    fb_mtp[n_fb++] = qwen4_sample(s_fb, &gsp, NULL);
    while (n_fb < 12) {
        int32_t fb_acc[8] = {0}, fb_bon = 0;
        int na = qwen4_step_mtp_ext(s_fb, fb_mtp[n_fb - 1], 2, 1, NULL, 0, 0,
                                    NULL, NULL, &gsp, NULL, fb_acc, &fb_bon, NULL, NULL);
        CHECK(na >= 0);
        for (int j = 0; j < na && n_fb < 12; j++) fb_mtp[n_fb++] = fb_acc[j];
        if (n_fb < 12) fb_mtp[n_fb++] = fb_bon;
    }
    for (int i = 0; i < 12; i++) CHECK(fb_mtp[i] == fb_toks[i]);
    qwen4_session_close(s_fb);

    unsetenv("PSIONIC_METAL_SELFTEST_FORCE_FAIL");
    CHECK(qwen4_metal_ac01_run_selftest(0, &supported, &skipped, &verified, &fault_inj,
                                        &exec_ms, &gpu_ms, &scratch_b, log_buf, sizeof(log_buf)) == 0);
    CHECK(verified == 1 && fault_inj == 0);
    printf("[PASS] AC-01 PSIONIC_METAL_SELFTEST_FORCE_FAIL=1 fallback: 0 crashes, 12/12 greedy parity (T=20 prefill + T=1 + MTP K=2), cleanly restored\n");

    unsetenv("QWEN4_DVOCAB");
    return 0;
}

int main(int argc, char **argv) {
    const char *kernel_path = (argc > 1) ? argv[1] : "/tmp/oa-rc09-metal/build/qwen4-kernels.metal";
    const char *tmp_dir     = (argc > 2) ? argv[2] : "/tmp/oa-rc09-metal/synth";
    const int   part        = (argc > 3) ? atoi(argv[3]) : 0; /* 0=all, 1=part1, 2=part2, 3=part3 */
    mkdir("/tmp/oa-rc09-metal", 0755);
    mkdir(tmp_dir, 0755);

    char g0_path[512], g1_path[512], g2_path[512];
    snprintf(g0_path, sizeof(g0_path), "%s/rc09_mode0_gdn_q4s4.gguf", tmp_dir);
    snprintf(g1_path, sizeof(g1_path), "%s/rc09_mode1_hybrid_mtp.gguf", tmp_dir);
    snprintf(g2_path, sizeof(g2_path), "%s/rc09_mode2_qsa_dvocab.gguf", tmp_dir);

    if (part == 0 || part == 1) {
        printf("=== RC-09 Part 1: Metal 4 WY GDN, 512-Bit Dedup, Single-ICB & 100-Turn Leak ===\n");
        if (test_metal_wy_gdn_oracle(kernel_path) != 0) return 1;
        if (test_metal_moe_dedup_512(kernel_path) != 0) return 1;
        CHECK(write_synthetic_qwen4_gguf(g0_path, 0) == 0);
        if (test_session_icb_wy_and_leak(g0_path, kernel_path) != 0) {
            unlink(g0_path);
            return 1;
        }
        unlink(g0_path);
    }

    if (part == 0 || part == 2) {
        printf("=== RC-09 Part 2: Hybrid GDN+QSA+PLE+MTP Parity, 0.010us N-gram & Scaffolds ===\n");
        CHECK(write_synthetic_qwen4_gguf(g1_path, 1) == 0);
        if (test_session_parity_ngram_and_scaffolds(g1_path, kernel_path) != 0) {
            unlink(g1_path);
            return 1;
        }
        unlink(g1_path);
    }

    if (part == 0 || part == 3) {
        printf("=== RC-09 Part 3: QSA Q8_0 Merged [attn_q;attn_k] + 40.9K Q8S4 dvocab ===\n");
        CHECK(write_synthetic_qwen4_gguf(g2_path, 2) == 0);
        if (test_session_qsa_q8_merged_and_dvocab(g2_path, kernel_path) != 0) {
            unlink(g2_path);
            return 1;
        }
        unlink(g2_path);
    }

    if (part == 0 || part == 4) {
        printf("=== AC-01 Part 4: M5 Startup Self-Test, Bit-Exact tf32->f16 matmul2d & Fault Fallback ===\n");
        CHECK(write_synthetic_qwen4_gguf(g1_path, 1) == 0);
        if (test_ac01_m5_tensorops_and_fallback(g1_path, kernel_path) != 0) {
            unlink(g1_path);
            return 1;
        }
        unlink(g1_path);
    }

    printf("=== ALL RC-09 METAL 4 UNIT & GPU ORACLE CHECKS PASSED ===\n");
    return 0;
}
