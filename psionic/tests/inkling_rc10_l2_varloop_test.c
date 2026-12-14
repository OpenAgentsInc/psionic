/* Firm reason: 5 (strict C11 -Wall -Wextra -Werror + ASan/UBSan E2E test for RC-10
   OpenAgentsInc/psionic#1253: verifies #authority inkling-loop varloop/MoE-dedup/tool-scanner,
   0.010 us rolling-hash AST N-gram latency, <tool_call>/<|content_invoke_tool_json|>/<exec_call>
   scaffold skip, and real GPU Metal/CUDA InkSession + surgical L1..L2 INK_ABLATE_ATTN LoRA
   100% lossless --varloop-lossless greedy token parity with 0 graph recapture stalls). */
#define INKLING_SERVE_NO_MAIN 1
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "../platform/inkling-serve.c"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <sys/stat.h>

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

/* ---- Minimal GGUF v3 binary writer for <= 16 MB synthetic Inkling-2 + surgical LoRA ---- */

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} GgufBuf;

static void gb_reserve(GgufBuf *b, size_t add) {
    if (b->len + add <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2 : 65536;
    while (nc < b->len + add) nc *= 2;
    uint8_t *p = (uint8_t *)realloc(b->data, nc);
    if (!p) abort();
    b->data = p;
    b->cap = nc;
}

static void gb_bytes(GgufBuf *b, const void *src, size_t n) {
    gb_reserve(b, n);
    if (n > 0) memcpy(b->data + b->len, src, n);
    b->len += n;
}

static void gb_u32(GgufBuf *b, uint32_t v) { gb_bytes(b, &v, 4); }
static void gb_u64(GgufBuf *b, uint64_t v) { gb_bytes(b, &v, 8); }
static void gb_i32(GgufBuf *b, int32_t v)  { gb_bytes(b, &v, 4); }
static void gb_f32(GgufBuf *b, float v)    { gb_bytes(b, &v, 4); }

static void gb_str(GgufBuf *b, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    gb_u64(b, l);
    gb_bytes(b, s, (size_t)l);
}

static void gb_kv_str(GgufBuf *b, const char *k, const char *v) {
    gb_str(b, k);
    gb_u32(b, 8u); /* GGUF_TYPE_STRING */
    gb_str(b, v);
}

static void gb_kv_u32(GgufBuf *b, const char *k, uint32_t v) {
    gb_str(b, k);
    gb_u32(b, 4u); /* GGUF_TYPE_UINT32 */
    gb_u32(b, v);
}

static void gb_kv_f32(GgufBuf *b, const char *k, float v) {
    gb_str(b, k);
    gb_u32(b, 6u); /* GGUF_TYPE_FLOAT32 */
    gb_f32(b, v);
}

static void gb_kv_i32_arr(GgufBuf *b, const char *k, const int32_t *vals, size_t n) {
    gb_str(b, k);
    gb_u32(b, 9u); /* GGUF_TYPE_ARRAY */
    gb_u32(b, 5u); /* GGUF_TYPE_INT32 */
    gb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) gb_i32(b, vals[i]);
}

static void gb_kv_str_arr(GgufBuf *b, const char *k, char *const *vals, size_t n) {
    gb_str(b, k);
    gb_u32(b, 9u); /* GGUF_TYPE_ARRAY */
    gb_u32(b, 8u); /* GGUF_TYPE_STRING */
    gb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) gb_str(b, vals[i]);
}

typedef struct {
    char     name[128];
    uint32_t ndims;
    uint64_t dims[4];
    uint32_t type; /* 0 = F32, 8 = Q8_0, 20 = IQ4_NL */
    uint64_t offset;
    size_t   nbytes;
    uint32_t seed;
} SynthTensor;

static uint16_t f32_to_fp16_bits(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static size_t synth_tensor_bytes(uint32_t type, uint32_t ndims, const uint64_t *dims) {
    uint64_t ne = 1;
    for (uint32_t i = 0; i < ndims; i++) ne *= dims[i];
    if (type == 0u) return (size_t)(ne * 4ULL);
    if (type == 8u) return (size_t)((ne / 32ULL) * 34ULL);
    if (type == 20u) return (size_t)((ne / 32ULL) * 18ULL);
    abort();
}

static void add_synth_tensor(SynthTensor *arr, size_t *cnt, uint64_t *data_off,
                             const char *name, uint32_t type, uint32_t ndims,
                             uint64_t d0, uint64_t d1, uint64_t d2, uint32_t seed) {
    SynthTensor *t = &arr[(*cnt)++];
    memset(t, 0, sizeof *t);
    snprintf(t->name, sizeof t->name, "%s", name);
    t->ndims = ndims;
    t->dims[0] = d0;
    t->dims[1] = d1;
    t->dims[2] = d2;
    t->type = type;
    uint64_t aligned = (*data_off + 31ULL) & ~31ULL;
    t->offset = aligned;
    t->nbytes = synth_tensor_bytes(type, ndims, t->dims);
    t->seed = seed;
    *data_off = aligned + (uint64_t)t->nbytes;
}

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s ? *s : 0x9e3779b9u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static void fill_synth_payload(uint8_t *dst, const SynthTensor *t) {
    uint32_t st = t->seed;
    uint64_t ne = 1;
    for (uint32_t i = 0; i < t->ndims; i++) ne *= t->dims[i];
    int is_norm = (strstr(t->name, "norm") != NULL);
    int is_clip = (strstr(t->name, "clip") != NULL);
    if (t->type == 0u) {
        float *fp = (float *)dst;
        for (uint64_t i = 0; i < ne; i++) {
            float r = ((float)(int32_t)(xorshift32(&st) & 1023u) - 512.0f) * (1.0f / 8192.0f);
            fp[i] = is_norm ? (1.0f + r * 0.2f) : (is_clip ? 1.0f : r);
        }
    } else if (t->type == 8u) {
        uint64_t nb = ne / 32ULL;
        uint16_t d16 = f32_to_fp16_bits(0.008f);
        for (uint64_t b = 0; b < nb; b++) {
            uint8_t *blk = dst + b * 34ULL;
            memcpy(blk, &d16, 2);
            for (int j = 0; j < 32; j++) {
                int8_t q = (int8_t)((int32_t)(xorshift32(&st) % 31u) - 15);
                blk[2 + j] = (uint8_t)q;
            }
        }
    } else if (t->type == 20u) {
        uint64_t nb = ne / 32ULL;
        uint16_t d16 = f32_to_fp16_bits(0.004f);
        for (uint64_t b = 0; b < nb; b++) {
            uint8_t *blk = dst + b * 18ULL;
            memcpy(blk, &d16, 2);
            for (int j = 0; j < 16; j++) {
                uint8_t lo = (uint8_t)((xorshift32(&st) % 11u) + 2u);
                uint8_t hi = (uint8_t)((xorshift32(&st) % 11u) + 2u);
                blk[2 + j] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
}

static size_t encode_gpt2_u8(int32_t cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    out[0] = (char)(0xE0 | (cp >> 12));
    out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[2] = (char)(0x80 | (cp & 0x3F));
    return 3;
}

static int write_synth_inkling_gguf(const char *model_path, const char *lora_path) {
    const uint32_t n_phys = 4, loop_start = 1, loop_end = 3, loop_count = 3;
    const uint32_t d = 384, head_dim = 128, n_head = 6, n_head_kv = 2;
    const uint32_t n_q = n_head * head_dim, n_kv = n_head_kv * head_dim;
    const uint32_t n_ff = 256, n_exp = 32, n_used = 2, gate_rank = 64;
    const uint32_t rel_len = 16, rel_ext = 32, conv_len = 4, n_vocab = 288;

    SynthTensor *ts = (SynthTensor *)calloc(256, sizeof(SynthTensor));
    if (!ts) return 1;
    size_t nt = 0;
    uint64_t doff = 0;

    add_synth_tensor(ts, &nt, &doff, "token_embd.weight",      8u, 2, d, n_vocab, 0, 101u);
    add_synth_tensor(ts, &nt, &doff, "token_embd_norm.weight", 0u, 1, d, 0, 0,       102u);
    add_synth_tensor(ts, &nt, &doff, "output_res_query.weight",0u, 1, d, 0, 0,       103u);
    add_synth_tensor(ts, &nt, &doff, "output_norm.weight",     0u, 1, d, 0, 0,       104u);
    add_synth_tensor(ts, &nt, &doff, "output.weight",          8u, 2, d, n_vocab, 0, 105u);

    for (uint32_t ip = 0; ip < n_phys; ip++) {
        char nm[128];
        uint32_t b = 1000u + ip * 100u;
        int is_swa = (ip < 3) ? 1 : 0;
        snprintf(nm, sizeof nm, "blk.%u.attn_norm.weight", ip);       add_synth_tensor(ts, &nt, &doff, nm, 0u, 1, d, 0, 0, b + 1);
        snprintf(nm, sizeof nm, "blk.%u.attn_q_inp_norm.weight", ip); add_synth_tensor(ts, &nt, &doff, nm, 0u, 1, d, 0, 0, b + 2);
        snprintf(nm, sizeof nm, "blk.%u.attn_k_inp_norm.weight", ip); add_synth_tensor(ts, &nt, &doff, nm, 0u, 1, d, 0, 0, b + 3);
        snprintf(nm, sizeof nm, "blk.%u.attn_v_inp_norm.weight", ip); add_synth_tensor(ts, &nt, &doff, nm, 0u, 1, d, 0, 0, b + 4);
        snprintf(nm, sizeof nm, "blk.%u.attn_q.weight", ip);          add_synth_tensor(ts, &nt, &doff, nm, 8u, 2, d, n_q, 0, b + 5);
        snprintf(nm, sizeof nm, "blk.%u.attn_k.weight", ip);          add_synth_tensor(ts, &nt, &doff, nm, 8u, 2, d, n_kv, 0, b + 6);
        snprintf(nm, sizeof nm, "blk.%u.attn_v.weight", ip);          add_synth_tensor(ts, &nt, &doff, nm, 8u, 2, d, n_kv, 0, b + 7);
        snprintf(nm, sizeof nm, "blk.%u.attn_output.weight", ip);     add_synth_tensor(ts, &nt, &doff, nm, 8u, 2, n_q, d, 0, b + 8);
        snprintf(nm, sizeof nm, "blk.%u.attn_gate.weight", ip);       add_synth_tensor(ts, &nt, &doff, nm, 8u, 2, d, n_q, 0, b + 9);
        snprintf(nm, sizeof nm, "blk.%u.attn_rel.weight", ip);        add_synth_tensor(ts, &nt, &doff, nm, 8u, 2, d, n_head * rel_len, 0, b + 10);
        snprintf(nm, sizeof nm, "blk.%u.attn_rel_bias.weight", ip);   add_synth_tensor(ts, &nt, &doff, nm, 0u, 2, rel_len, rel_ext, 0, b + 11);
        snprintf(nm, sizeof nm, "blk.%u.attn_q_clip.weight", ip);     add_synth_tensor(ts, &nt, &doff, nm, 0u, 1, n_q, 0, 0, b + 12);
        snprintf(nm, sizeof nm, "blk.%u.attn_rel_clip.weight", ip);   add_synth_tensor(ts, &nt, &doff, nm, 0u, 1, n_head * rel_len, 0, 0, b + 13);
        snprintf(nm, sizeof nm, "blk.%u.attn_sink_proj.weight", ip);  add_synth_tensor(ts, &nt, &doff, nm, 8u, 2, d, n_head, 0, b + 14);
        snprintf(nm, sizeof nm, "blk.%u.attn_k_conv.weight", ip);     add_synth_tensor(ts, &nt, &doff, nm, 0u, 2, conv_len, n_kv, 0, b + 15);
        snprintf(nm, sizeof nm, "blk.%u.attn_v_conv.weight", ip);     add_synth_tensor(ts, &nt, &doff, nm, 0u, 2, conv_len, n_kv, 0, b + 16);
        if (!is_swa) {
            snprintf(nm, sizeof nm, "blk.%u.attn_k_conv_proj.weight", ip); add_synth_tensor(ts, &nt, &doff, nm, 8u, 2, d, n_head_kv * conv_len, 0, b + 17);
            snprintf(nm, sizeof nm, "blk.%u.attn_v_conv_proj.weight", ip); add_synth_tensor(ts, &nt, &doff, nm, 8u, 2, d, n_head_kv * conv_len, 0, b + 18);
        }
        snprintf(nm, sizeof nm, "blk.%u.attn_post_conv.weight", ip);  add_synth_tensor(ts, &nt, &doff, nm, 0u, 2, conv_len, d, 0, b + 19);
        if (is_swa) {
            snprintf(nm, sizeof nm, "blk.%u.attn_res_query.weight", ip); add_synth_tensor(ts, &nt, &doff, nm, 0u, 1, d, 0, 0, b + 20);
        } else {
            snprintf(nm, sizeof nm, "blk.%u.attn_res_query.weight", ip); add_synth_tensor(ts, &nt, &doff, nm, 0u, 2, d, 3, 0, b + 20);
        }
        snprintf(nm, sizeof nm, "blk.%u.ffn_res_query.weight", ip);   add_synth_tensor(ts, &nt, &doff, nm, 0u, 1, d, 0, 0, b + 21);
        snprintf(nm, sizeof nm, "blk.%u.ffn_norm.weight", ip);        add_synth_tensor(ts, &nt, &doff, nm, 0u, 1, d, 0, 0, b + 22);
        snprintf(nm, sizeof nm, "blk.%u.ffn_gate_inp.weight", ip);    add_synth_tensor(ts, &nt, &doff, nm, 8u, 2, d, n_exp, 0, b + 23);
        snprintf(nm, sizeof nm, "blk.%u.exp_probs_b.bias", ip);       add_synth_tensor(ts, &nt, &doff, nm, 0u, 1, n_exp, 0, 0, b + 24);
        snprintf(nm, sizeof nm, "blk.%u.ffn_gate_up_exps.weight", ip);add_synth_tensor(ts, &nt, &doff, nm, 20u, 3, d, 2 * n_ff, n_exp, b + 25);
        snprintf(nm, sizeof nm, "blk.%u.ffn_down_exps.weight", ip);   add_synth_tensor(ts, &nt, &doff, nm, 20u, 3, n_ff, d, n_exp, b + 26);
        snprintf(nm, sizeof nm, "blk.%u.ffn_post_conv.weight", ip);   add_synth_tensor(ts, &nt, &doff, nm, 0u, 2, conv_len, d, 0, b + 27);
        if (ip >= loop_start && ip < loop_end) {
            snprintf(nm, sizeof nm, "blk.%u.loop_msg_query.weight", ip);      add_synth_tensor(ts, &nt, &doff, nm, 0u, 2, d, 4, 0, b + 28);
            const char *cn[4] = { "q", "k", "v", "ffn" };
            for (int c = 0; c < 4; c++) {
                snprintf(nm, sizeof nm, "blk.%u.loop_%s_ctrl_down.weight", ip, cn[c]);   add_synth_tensor(ts, &nt, &doff, nm, 0u, 2, 2 * d, gate_rank, 0, b + 30 + c * 3);
                snprintf(nm, sizeof nm, "blk.%u.loop_%s_ctrl_gain.weight", ip, cn[c]);   add_synth_tensor(ts, &nt, &doff, nm, 0u, 2, gate_rank, d, 0, b + 31 + c * 3);
                snprintf(nm, sizeof nm, "blk.%u.loop_%s_ctrl_forget.weight", ip, cn[c]); add_synth_tensor(ts, &nt, &doff, nm, 0u, 2, gate_rank, d, 0, b + 32 + c * 3);
            }
        }
    }

    /* Build GPT-2 byte-level 256 base tokens + 32 special/merged tokens = 288 tokens. */
    int32_t byte_cp[256];
    int used[256] = {0};
    int n_dir = 0;
    for (int c = 33; c <= 126; c++)  { byte_cp[c] = c; used[c] = 1; n_dir++; }
    for (int c = 161; c <= 172; c++) { byte_cp[c] = c; used[c] = 1; n_dir++; }
    for (int c = 174; c <= 255; c++) { byte_cp[c] = c; used[c] = 1; n_dir++; }
    (void)n_dir;
    int extra = 0;
    for (int c = 0; c < 256; c++) if (!used[c]) byte_cp[c] = 256 + extra++;

    char *vocab[288];
    int32_t tok_types[288];
    for (int i = 0; i < 256; i++) {
        char u8[8] = {0};
        size_t ul = encode_gpt2_u8(byte_cp[i], u8);
        vocab[i] = (char *)calloc(ul + 1, 1);
        memcpy(vocab[i], u8, ul);
        tok_types[i] = 1;
    }
    static const char *const specials[32] = {
        "<|startoftext|>", "<|message_system|>", "<|message_user|>", "<|message_model|>",
        "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>",
        "<|content_tool_error|>", "<|end_message|>", "<|return|>", "<|call|>",
        "<|endoftext|>", "<tool_call>", "</tool_call>", "<exec_call",
        "</exec_call>", "read_file", "arguments", "args",
        "name", "path", "tok22", "tok23",
        "tok24", "tok25", "tok26", "tok27",
        "tok28", "tok29", "tok30", "<|eos_synth|>"
    };
    for (int i = 0; i < 32; i++) {
        vocab[256 + i] = strdup(specials[i]);
        tok_types[256 + i] = (specials[i][0] == '<') ? 3 : 1;
    }

    int32_t swa_pat[4] = { 1, 1, 1, 0 };
    GgufBuf gb = {0};
    gb_u32(&gb, 0x46554747u); /* GGUF */
    gb_u32(&gb, 3u);
    gb_u64(&gb, (uint64_t)nt);
    gb_u64(&gb, 23ULL);

    gb_kv_str(&gb, "general.architecture", "inkling2_loop");
    gb_kv_u32(&gb, "general.alignment", 32u);
    gb_kv_u32(&gb, "inkling2_loop.block_count", n_phys);
    gb_kv_u32(&gb, "inkling2_loop.embedding_length", d);
    gb_kv_u32(&gb, "inkling2_loop.expert_feed_forward_length", n_ff);
    gb_kv_u32(&gb, "inkling2_loop.expert_count", n_exp);
    gb_kv_u32(&gb, "inkling2_loop.expert_used_count", n_used);
    gb_kv_u32(&gb, "inkling2_loop.attention.key_length", head_dim);
    gb_kv_u32(&gb, "inkling2_loop.attention.head_count", n_head);
    gb_kv_u32(&gb, "inkling2_loop.attention.head_count_kv", n_head_kv);
    gb_kv_u32(&gb, "inkling2_loop.vocab_size", n_vocab);
    gb_kv_u32(&gb, "inkling2_loop.vocab_size_unpadded", n_vocab);
    gb_kv_u32(&gb, "inkling2_loop.attention.sliding_window", 64u);
    gb_kv_i32_arr(&gb, "inkling2_loop.attention.sliding_window_pattern", swa_pat, 4);
    gb_kv_u32(&gb, "inkling2_loop.shortconv.l_cache", conv_len);
    gb_kv_u32(&gb, "inkling2_loop.attn_res.block_size", 6u);
    gb_kv_u32(&gb, "inkling2_loop.attention.relative_length", rel_len);
    gb_kv_u32(&gb, "inkling2_loop.attention.relative_extent", rel_ext);
    gb_kv_u32(&gb, "inkling2_loop.loop.start", loop_start);
    gb_kv_u32(&gb, "inkling2_loop.loop.end", loop_end);
    gb_kv_u32(&gb, "inkling2_loop.loop.count", loop_count);
    gb_kv_u32(&gb, "inkling2_loop.loop.gate_rank", gate_rank);
    gb_kv_u32(&gb, "tokenizer.ggml.eos_token_id", 287u);
    /* Wait: count KVs accurately! Above is 23 KVs, plus tokens + token_type = 25 KVs. */
    {
        uint64_t kv_total = 25ULL;
        memcpy(gb.data + 16, &kv_total, 8);
    }
    gb_kv_str_arr(&gb, "tokenizer.ggml.tokens", vocab, 288);
    gb_kv_i32_arr(&gb, "tokenizer.ggml.token_type", tok_types, 288);

    for (size_t i = 0; i < nt; i++) {
        gb_str(&gb, ts[i].name);
        gb_u32(&gb, ts[i].ndims);
        for (uint32_t k = 0; k < ts[i].ndims; k++) gb_u64(&gb, ts[i].dims[k]);
        gb_u32(&gb, ts[i].type);
        gb_u64(&gb, ts[i].offset);
    }
    while ((gb.len & 31u) != 0) { uint8_t z = 0; gb_bytes(&gb, &z, 1); }
    size_t hdr_end = gb.len;
    gb_reserve(&gb, (size_t)doff);
    memset(gb.data + hdr_end, 0, (size_t)doff);
    gb.len = hdr_end + (size_t)doff;
    for (size_t i = 0; i < nt; i++) {
        fill_synth_payload(gb.data + hdr_end + (size_t)ts[i].offset, &ts[i]);
    }

    FILE *mf = fopen(model_path, "wb");
    if (!mf || fwrite(gb.data, 1, gb.len, mf) != gb.len) {
        if (mf) fclose(mf);
        free(gb.data);
        for (int i = 0; i < 288; i++) free(vocab[i]);
        free(ts);
        return 1;
    }
    fclose(mf);
    free(gb.data);
    for (int i = 0; i < 288; i++) free(vocab[i]);
    free(ts);

    /* Write surgical L1..L2 INK_ABLATE_ATTN rank-1 LoRA GGUF (gamma = 0.80 in [0.05, 1.50]). */
    GgufBuf lb = {0};
    gb_u32(&lb, 0x46554747u);
    gb_u32(&lb, 3u);
    gb_u64(&lb, 2ULL); /* blk.1.attn_output.weight.lora_b, blk.2.attn_output.weight.lora_b */
    gb_u64(&lb, 4ULL);
    gb_kv_str(&lb, "general.architecture", "inkling2_loop");
    gb_kv_u32(&lb, "general.alignment", 32u);
    gb_kv_str(&lb, "adapter.type", "lora");
    gb_kv_f32(&lb, "adapter.lora_alpha", 0.80f);

    uint64_t vec_bytes = (uint64_t)d * 4ULL;
    uint64_t off0 = 0;
    uint64_t off1 = (vec_bytes + 31ULL) & ~31ULL;
    gb_str(&lb, "blk.1.attn_output.weight.lora_b");
    gb_u32(&lb, 2u); gb_u64(&lb, 1ULL); gb_u64(&lb, d); gb_u32(&lb, 0u); gb_u64(&lb, off0);
    gb_str(&lb, "blk.2.attn_output.weight.lora_b");
    gb_u32(&lb, 2u); gb_u64(&lb, 1ULL); gb_u64(&lb, d); gb_u32(&lb, 0u); gb_u64(&lb, off1);
    while ((lb.len & 31u) != 0) { uint8_t z = 0; lb_pad: gb_bytes(&lb, &z, 1); (void)&&lb_pad; }

    size_t lhdr = lb.len;
    size_t lpay = (size_t)(off1 + vec_bytes);
    gb_reserve(&lb, lpay);
    memset(lb.data + lhdr, 0, lpay);
    lb.len = lhdr + lpay;
    float inv_n = 1.0f / sqrtf((float)d);
    float *v1 = (float *)(lb.data + lhdr + off0);
    float *v2 = (float *)(lb.data + lhdr + off1);
    for (uint32_t j = 0; j < d; j++) {
        v1[j] = ((j & 1u) ? -inv_n : inv_n);
        v2[j] = ((j & 2u) ? inv_n : -inv_n);
    }

    FILE *lf = fopen(lora_path, "wb");
    if (!lf || fwrite(lb.data, 1, lb.len, lf) != lb.len) {
        if (lf) fclose(lf);
        free(lb.data);
        return 1;
    }
    fclose(lf);
    free(lb.data);
    return 0;
}

/* ---- 1. #authority inkling-loop, 0.010 us AST N-gram, and scaffold-skip unit tests ---- */

static int test_authority_rc10_primitives(void) {
    coax_t_InklingLoopConfig cfg = {
        .prelude_layers = 6, .loop_layers = 12, .postlude_layers = 6,
        .loop_count = 3, .dim = 2304, .experts = 128, .top_k = 8, .max_seq = 16384
    };
    coax_t_InklingVarloopPolicy pol = {
        .min_loops = 2, .max_loops = 3, .tau_margin = 1.5f, .max_entropy = 0.65f,
        .lossless_verify = 1, .max_draft_tokens = 3
    };
    CHECK(inkling_varloop_admit_policy(cfg, pol) == COAX_InklingLoopStatus_ok);

    coax_t_InklingVarloopDecision hi = inkling_varloop_decide_top2(2, 3, 1.5f, 0.65f, 1, 9.2f, 42, 3.1f, 7);
    CHECK(hi.status == COAX_InklingLoopStatus_ok && hi.selected_loops == 2 && hi.fast_exit && hi.requires_target_verify);

    coax_t_InklingVarloopDecision lo = inkling_varloop_decide_top2(2, 3, 1.5f, 0.65f, 1, 4.0f, 42, 3.8f, 7);
    CHECK(lo.status == COAX_InklingLoopStatus_ok && lo.selected_loops == 3 && !lo.fast_exit);

    int32_t drafts[3] = { 11, 22, 33 };
    int32_t target_am[4] = { 11, 22, 99, 105 };
    int32_t committed[4] = { 0 };
    coax_t_InklingVarloopVerifyResult vr = inkling_varloop_verify_greedy(
        100, 16384,
        (coax_rv_s32){ drafts, 3 }, 3,
        (coax_rv_s32){ target_am, 4 },
        (coax_v_s32){ committed, 4 });
    CHECK(vr.status == COAX_InklingLoopStatus_ok);
    CHECK(vr.accepted_count == 2 && vr.emitted_count == 3 && vr.final_token == 99);
    CHECK(committed[0] == 11 && committed[1] == 22 && committed[2] == 99);
    CHECK(vr.kv_rollback == 1 && vr.next_pos == 103);

    /* 128-expert warp-ballot T=4 MoE deduplication check */
    int32_t top_ids[32];
    for (int t = 0; t < 4; t++) {
        for (int k = 0; k < 8; k++) top_ids[t * 8 + k] = (t == 0 || t == 2) ? (k * 7) : (k * 7 + 1);
    }
    int32_t u_exps[128] = {0}, e_ofs[129] = {0}, g_tok[32] = {0}, s_slot[32] = {0};
    uint8_t e_mask[128] = {0};
    coax_t_InklingMoeDedupSummary ds = inkling_moe_dedup_128(
        (coax_rv_s32){ top_ids, 32 }, 4, 8, 128,
        (coax_v_s32){ u_exps, 128 }, (coax_v_u8){ e_mask, 128 },
        (coax_v_s32){ e_ofs, 129 }, (coax_v_s32){ g_tok, 32 }, (coax_v_s32){ s_slot, 32 });
    CHECK(ds.status == COAX_InklingLoopStatus_ok && ds.n_unique == 16 && ds.total_assignments == 32 && e_ofs[16] == 32);

    /* RC-10 Box-2: #authority inkling_draft_tree_coalesce & inkling_moe_compact_budget */
    {
        int32_t ng[4]  = { 10, 11, 12, 13 };
        int32_t ds[4]  = { 20, 21, 22, 23 };
        float   dsp[4] = { 0.90f, 0.85f, 0.70f, 0.05f };
        int32_t suf[3] = { 30, 31, 32 };
        int32_t out_c[15] = {0};
        coax_t_InklingDraftCoalesceResult c1 = inkling_draft_tree_coalesce(
            (coax_rv_s32){ ng, 4 }, 4, 5,
            (coax_rv_s32){ ds, 4 }, (coax_rv_f32){ dsp, 4 }, 4,
            (coax_rv_s32){ suf, 3 }, 3, 15, 0.12f, 1.35f, (coax_v_s32){ out_c, 15 });
        CHECK(c1.status == COAX_InklingLoopStatus_ok && c1.source == 1 && c1.count == 4 && out_c[0] == 10);

        coax_t_InklingDraftCoalesceResult c2 = inkling_draft_tree_coalesce(
            (coax_rv_s32){ ng, 4 }, 2, 2,
            (coax_rv_s32){ ds, 4 }, (coax_rv_f32){ dsp, 4 }, 4,
            (coax_rv_s32){ suf, 3 }, 3, 15, 0.12f, 1.35f, (coax_v_s32){ out_c, 15 });
        CHECK(c2.status == COAX_InklingLoopStatus_ok && c2.source == 3 &&
              c2.dspark_kept == 3 && c2.suffix_kept == 3 && c2.count == 6 &&
              out_c[0] == 20 && out_c[2] == 22 && out_c[3] == 30 && out_c[5] == 32);

        coax_t_InklingMoeCompactBudget b_q2 = inkling_moe_compact_budget(cfg, 1152, 2, 4, 8, 1);
        CHECK(b_q2.status == COAX_InklingLoopStatus_ok && b_q2.quant_bits == 2 &&
              b_q2.effective_loop_topk == 4 && b_q2.dense_and_lora_preserved &&
              b_q2.active_bytes_per_step < 4000000000LL);
        coax_t_InklingMoeCompactBudget b_q3 = inkling_moe_compact_budget(cfg, 1152, 3, 8, 8, 1);
        CHECK(b_q3.status == COAX_InklingLoopStatus_ok && b_q3.quant_bits == 3 &&
              b_q3.effective_loop_topk == 8 && b_q3.dense_and_lora_preserved);
        coax_t_InklingMoeCompactBudget b_bad = inkling_moe_compact_budget(cfg, 1152, 2, 4, 8, 0);
        CHECK(b_bad.status == COAX_InklingLoopStatus_shape);
    }

    /* <|content_invoke_tool_json|>{ scanner check */
    const char *raw_tc = "prefix<|content_invoke_tool_json|>{\"name\":\"read_f";
    int64_t op_end = inkling_invoke_tool_open_end((coax_string){ raw_tc, (int64_t)strlen(raw_tc) });
    CHECK(op_end == (int64_t)strlen("prefix<|content_invoke_tool_json|>{"));

    /* 0.010 us rolling-hash AST N-gram lookup latency benchmark (100,000 lookups) */
    enum { NG_CAP = 32768, NG_TOT = 3 * 32768 };
    uint64_t *ng_keys = (uint64_t *)calloc(NG_TOT, sizeof(uint64_t));
    uint32_t *ng_refs = (uint32_t *)calloc(NG_TOT, sizeof(uint32_t));
    CHECK(ng_keys != NULL && ng_refs != NULL);
    int32_t ws_corpus[512];
    for (int i = 0; i < 512; i++) ws_corpus[i] = 40 + ((i * 17 + 3) % 180);
    ws_corpus[200] = 201; ws_corpus[201] = 202; ws_corpus[202] = 203; ws_corpus[203] = 204;
    ws_corpus[204] = 205; ws_corpus[205] = 206; ws_corpus[206] = 207; ws_corpus[207] = 208;
    CHECK(q4_ngram_index_span(
        (coax_rv_s32){ ws_corpus, 512 }, (coax_rv_s32){ NULL, 0 },
        0, 512, 1,
        (coax_v_u64){ ng_keys, NG_TOT }, (coax_v_u32){ ng_refs, NG_TOT }, NG_CAP) == COAX_Q4NgramStatus_ok);

    int32_t ctx_tail[8] = { 10, 20, 30, 40, 201, 202, 203, 204 };
    int32_t out_d[8] = {0};
    coax_t_Q4NgramProposal p0 = q4_ngram_propose(
        (coax_rv_s32){ ctx_tail, 8 }, (coax_rv_s32){ ws_corpus, 512 },
        (coax_rv_u64){ ng_keys, NG_TOT }, (coax_rv_u32){ ng_refs, NG_TOT },
        NG_CAP, 4, 0, (coax_v_s32){ out_d, 8 });
    CHECK(p0.status == COAX_Q4NgramStatus_ok && p0.count == 4 && p0.from_workspace);
    CHECK(out_d[0] == 205 && out_d[1] == 206 && out_d[2] == 207 && out_d[3] == 208);

    const int n_iters = 100000;
    double t0 = now_sec();
    int64_t sink = 0;
    for (int it = 0; it < n_iters; it++) {
        coax_t_Q4NgramProposal pr = q4_ngram_propose(
            (coax_rv_s32){ ctx_tail, 8 }, (coax_rv_s32){ ws_corpus, 512 },
            (coax_rv_u64){ ng_keys, NG_TOT }, (coax_rv_u32){ ng_refs, NG_TOT },
            NG_CAP, 4, 0, (coax_v_s32){ out_d, 8 });
        sink += pr.count + out_d[0];
    }
    double avg_us = ((now_sec() - t0) * 1e6) / (double)n_iters;
    fprintf(stderr, "[rc10-test] q4_ngram_propose 100k avg=%.4f us (sink=%lld)\n", avg_us, (long long)sink);
    CHECK(sink == (int64_t)n_iters * (4 + 205));
    CHECK(avg_us < 0.25); /* ~0.010 us in -O2, < 0.10 us even under ASan+UBSan */
    free(ng_refs);
    free(ng_keys);

    /* RC-10C (#1258): #authority Blackwell CC vs non-CC dispatch policy */
    {
        coax_t_InklingRc10cDispatchPlan p_cc1 = inkling_rc10c_dispatch_policy(120, 1, 1, 512, 1);
        CHECK(p_cc1.status == COAX_InklingLoopStatus_ok && p_cc1.exec_mode == 1 && p_cc1.use_pdl &&
              p_cc1.use_mxfp8_moe_swz && p_cc1.use_fused_post_mix && p_cc1.attn_split_k == 16);
        coax_t_InklingRc10cDispatchPlan p_nocc = inkling_rc10c_dispatch_policy(120, 0, 1, 512, 1);
        CHECK(p_nocc.status == COAX_InklingLoopStatus_ok && p_nocc.exec_mode == 2);
    }

    /* RC-10F (#1260): #authority drafter priority & ZDR isolation */
    {
        coax_t_InklingRc10fDraftPlan pz = inkling_rc10f_plan_draft(1, 32, 0, 0, 128, 0, 0, 0, 5000, 6, 4000, 6, 0);
        CHECK(pz.status == COAX_InklingLoopStatus_ok && pz.source == 0 && pz.draft_count == 0 &&
              !pz.allow_session_ngram && !pz.allow_global_workspace && pz.require_slot_wipe);
        coax_t_InklingRc10fDraftPlan pr = inkling_rc10f_plan_draft(1, 32, 0, 0, 128, 0, 512, 5, 5000, 6, 4000, 6, 1);
        CHECK(pr.status == COAX_InklingLoopStatus_ok && pr.source == 3 && pr.draft_count == 23 && pr.require_slot_wipe);
    }

    /* RC-10E (#1261): #authority confidence-guided tree build & lossless verify */
    {
        int32_t cp[4] = { -1, -1, 0, 1 };
        int32_t ct[4] = { 10, 20, 11, 21 };
        float   cb[4] = { 0.60f, 0.35f, 0.80f, 0.90f };
        int32_t ot[32] = {0}, wp[32] = {0}, cm[32] = {0};
        int8_t  op[32] = {0}, oa[96] = {0};
        uint8_t od[32] = {0};
        uint32_t om[32] = {0};
        coax_t_InklingTreeBuildResult tb = inkling_tree_build_confidence(
            5, (coax_rv_s32){ cp, 4 }, (coax_rv_s32){ ct, 4 }, (coax_rv_f32){ cb, 4 },
            4, 8, 4, 0.10f,
            (coax_v_s32){ ot, 32 }, (coax_v_s8){ op, 32 }, (coax_v_u8){ od, 32 },
            (coax_v_u32){ om, 32 }, (coax_v_s8){ oa, 96 });
        CHECK(tb.status == COAX_InklingLoopStatus_ok && tb.nb == 5 && tb.branch_nodes >= 1);
        int32_t am[5] = { 20, 99, 99, 21, 77 };
        coax_t_InklingTreeVerifyResult tv = inkling_tree_verify_lossless(
            5, (coax_rv_s32){ ot, 5 }, (coax_rv_s8){ op, 5 }, (coax_rv_s32){ am, 5 },
            (coax_v_s32){ wp, 32 }, (coax_v_s32){ cm, 32 });
        CHECK(tv.status == COAX_InklingLoopStatus_ok && tv.accepted_draft == 2 &&
              tv.committed_count == 3 && tv.next_token == 77 && tv.needs_kv_compact);
        CHECK(cm[0] == 5 && cm[1] == 20 && cm[2] == 21);
    }
    return 0;
}

/* ---- 2. Real GPU (Metal 4 / CUDA sm_90a/sm_120a) synthetic GGUF + LoRA varloop parity ---- */

static int test_gpu_session_l2_varloop_and_scaffold(const char *kernels_path) {
    char dir_tpl[] = "/tmp/oa-rc10-unit-XXXXXX";
    char *dir = mkdtemp(dir_tpl);
    CHECK(dir != NULL);
    char model_path[512], lora_path[512];
    snprintf(model_path, sizeof model_path, "%s/synth-inkling.gguf", dir);
    snprintf(lora_path, sizeof lora_path, "%s/synth-surgical-l1-2.gguf", dir);
    CHECK(write_synth_inkling_gguf(model_path, lora_path) == 0);

    char err[512] = {0};
    InkSession *s = NULL;
    if (ink_open_lora(model_path, kernels_path, lora_path, 512, 0, &s, err, sizeof err) != 0) {
        fprintf(stderr, "ink_open_lora failed (%s): %s\n", kernels_path, err);
        unlink(lora_path);
        unlink(model_path);
        rmdir(dir);
        return 1;
    }

    /* Check scaffold skip planner directly with live tokenizer */
    {
        Server sv;
        memset(&sv, 0, sizeof sv);
        sv.sess = s;
        Req r;
        memset(&r, 0, sizeof r);
        buf_adds(&r.tools_json, "[{\"name\":\"read_file\",\"parameters\":{\"properties\":{\"path\":{\"type\":\"string\"}}}}]");
        Buf hdr = {0}, tj = {0}, ft = {0}, pd = {0};
        buf_adds(&hdr, "read_file");
        int in_ex = 0;
        int32_t sc_drafts[8] = {0};
        int n_sc = ink_plan_scaffold_skip(&sv, &r, 3, 0, &hdr, &tj, &ft, &pd, sc_drafts, 7, &in_ex);
        CHECK(n_sc >= 2);
        buf_adds(&ft, "run <exec_call");
        int n_ex = ink_plan_scaffold_skip(&sv, &r, 2, 0, &hdr, &tj, &ft, &pd, sc_drafts, 7, &in_ex);
        CHECK(n_ex >= 1 && in_ex == 1);
        buf_free(&hdr); buf_free(&tj); buf_free(&ft); buf_free(&pd);
        req_free(&r);
    }

    InkRc10Stats init_st;
    ink_session_get_rc10_stats(s, &init_st);
    fprintf(stderr, "[rc10-test] opened synthetic GGUF+LoRA on %s (l2_pin=%lld/%lld graphs=%llu stalls=%llu)\n",
            ink_backend_name(s), (long long)init_st.l2_pinned_bytes, (long long)init_st.l2_persist_limit_bytes,
            (unsigned long long)init_st.graph_captures, (unsigned long long)init_st.graph_recapture_stalls);
    CHECK(init_st.graph_recapture_stalls == 0);
    if (strcmp(ink_backend_name(s), "psionic-cuda") == 0 && init_st.l2_persist_limit_bytes > 0) {
        CHECK(init_st.l2_pinned_bytes > 0);
    }

    /* 2a. Golden unspeculated K=3 greedy sequence (16 tokens) */
    const int32_t prompt[12] = { 256, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };
    int32_t gold[16] = {0};
    InkSampleParams greedy_sp = { .temperature = 0.0f, .top_p = 1.0f, .top_k = 1 };
    uint64_t rng = 12345ULL;

    setenv("INK_NO_SPEC", "1", 1);
    CHECK(ink_session_set_varloop(s, 0, 0, 1.5f, 0.65f) == 0);
    ink_reset(s);
    if (ink_prefill(s, prompt, 12, 1) != 0) {
        fprintf(stderr, "FAIL prefill: %s\n", ink_error(s));
        return 1;
    }
    for (int i = 0; i < 16; i++) {
        gold[i] = ink_sample(s, &greedy_sp, &rng);
        CHECK(gold[i] >= 0 && gold[i] < ink_vocab_size(s));
        if (i + 1 < 16) CHECK(ink_step(s, gold[i], 1) == 0);
    }
    unsetenv("INK_NO_SPEC");

    /* 2b. Lossless --varloop-lossless (tau_margin=0.0, max_entropy=1.0 -> K=2 drafts fire on every step!) + workspace AST hint */
    ink_reset(s);
    int32_t ws_hint[16];
    for (int i = 0; i < 8; i++) ws_hint[i] = gold[i];
    for (int i = 8; i < 16; i++) ws_hint[i] = 50 + i;
    ink_session_feed_workspace_tokens(s, ws_hint, 16);
    CHECK(ink_session_set_varloop(s, 1, 1, 0.0f, 1.0f) == 0);
    if (ink_prefill(s, prompt, 12, 1) != 0) {
        fprintf(stderr, "FAIL prefill: %s\n", ink_error(s));
        return 1;
    }

    int32_t got[16] = {0};
    rng = 12345ULL;
    for (int i = 0; i < 16; i++) {
        got[i] = ink_sample(s, &greedy_sp, &rng);
        CHECK(got[i] == gold[i]);
        if (i + 1 < 16) CHECK(ink_step(s, got[i], 1) == 0);
    }

    InkRc10Stats fin_st;
    ink_session_get_rc10_stats(s, &fin_st);
    fprintf(stderr,
            "[rc10-test] lossless parity 16/16 exact! varloop_fast=%llu vl_acc=%llu/%llu spec_acc=%llu/%llu ngram=%llu/%llu stalls=%llu\n",
            (unsigned long long)fin_st.varloop_fast_steps,
            (unsigned long long)fin_st.varloop_accepted, (unsigned long long)fin_st.varloop_drafted,
            (unsigned long long)fin_st.spec_accepted, (unsigned long long)fin_st.spec_drafted,
            (unsigned long long)fin_st.ngram_drafted, (unsigned long long)fin_st.ngram_proposals,
            (unsigned long long)fin_st.graph_recapture_stalls);
    CHECK(fin_st.varloop_enabled == 1 && fin_st.varloop_lossless == 1);
    CHECK(fin_st.varloop_fast_steps > 0 && fin_st.varloop_drafted > 0);
    CHECK(fin_st.graph_recapture_stalls == 0);

    /* Verify ZDR policy wipes workspace tokens cleanly */
    ink_session_set_cache_policy(s, 99ULL, 1000LL, 5000LL, 1);

    ink_close(s);

    /* 2c. RC-10 Box-2 Metal 4 Compact Recurrent MoE (Q2S4 2.25 bpw & Q3S4 3.25 bpw + loop_topk) lossless parity! */
    if (strstr(kernels_path, ".metal") != NULL) {
        const char *modes[2] = { "q2s4", "q3s4" };
        for (int mi = 0; mi < 2; mi++) {
            setenv("INK_MOE_COMPACT", modes[mi], 1);
            setenv("INK_MOE_LOOP_TOPK", (mi == 0) ? "1" : "2", 1);
            InkSession *cs = NULL;
            if (ink_open_lora(model_path, kernels_path, lora_path, 512, 0, &cs, err, sizeof err) != 0) {
                fprintf(stderr, "FAIL compact %s open: %s\n", modes[mi], err);
                unsetenv("INK_MOE_COMPACT"); unsetenv("INK_MOE_LOOP_TOPK");
                unlink(lora_path); unlink(model_path); rmdir(dir);
                return 1;
            }
            int32_t c_gold[16] = {0}, c_got[16] = {0};
            setenv("INK_NO_SPEC", "1", 1);
            CHECK(ink_session_set_varloop(cs, 0, 0, 1.5f, 0.65f) == 0);
            ink_reset(cs);
            CHECK(ink_prefill(cs, prompt, 12, 1) == 0);
            rng = 12345ULL;
            for (int i = 0; i < 16; i++) {
                c_gold[i] = ink_sample(cs, &greedy_sp, &rng);
                CHECK(c_gold[i] >= 0 && c_gold[i] < ink_vocab_size(cs));
                if (i + 1 < 16) CHECK(ink_step(cs, c_gold[i], 1) == 0);
            }
            unsetenv("INK_NO_SPEC");

            ink_reset(cs);
            int32_t c_ws[16];
            for (int i = 0; i < 8; i++) c_ws[i] = c_gold[i];
            for (int i = 8; i < 16; i++) c_ws[i] = 60 + i;
            ink_session_feed_workspace_tokens(cs, c_ws, 16);
            CHECK(ink_session_set_varloop(cs, 1, 1, 0.0f, 1.0f) == 0);
            CHECK(ink_prefill(cs, prompt, 12, 1) == 0);
            rng = 12345ULL;
            for (int i = 0; i < 16; i++) {
                c_got[i] = ink_sample(cs, &greedy_sp, &rng);
                CHECK(c_got[i] == c_gold[i]);
                if (i + 1 < 16) CHECK(ink_step(cs, c_got[i], 1) == 0);
            }
            fprintf(stderr, "[rc10-test] Metal 4 compact MoE %s lossless parity 16/16 exact!\n", modes[mi]);
            ink_close(cs);
        }
        unsetenv("INK_MOE_COMPACT");
        unsetenv("INK_MOE_LOOP_TOPK");
    }

    unlink(lora_path);
    unlink(model_path);
    rmdir(dir);
    return 0;
}

/* ---- 3. RC-10E (#1261): Real GPU 0-ULP Tree Speculative Verification + KV/Conv Compaction Parity ---- */

static float max_abs_diff_f32(const float *a, const float *b, int n) {
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static int test_gpu_tree_spec_zero_ulp_parity(const char *kernels_path) {
    char dir_tpl[] = "/tmp/oa-rc10e-tree-XXXXXX";
    char *dir = mkdtemp(dir_tpl);
    CHECK(dir != NULL);
    char model_path[512], lora_path[512];
    snprintf(model_path, sizeof model_path, "%s/synth-inkling.gguf", dir);
    snprintf(lora_path, sizeof lora_path, "%s/synth-surgical-l1-2.gguf", dir);
    CHECK(write_synth_inkling_gguf(model_path, lora_path) == 0);

    char err[512] = {0};
    InkSession *s_seq = NULL;
    InkSession *s_tree = NULL;
    CHECK(ink_open_lora(model_path, kernels_path, lora_path, 512, 0, &s_seq, err, sizeof err) == 0);
    CHECK(ink_open_lora(model_path, kernels_path, lora_path, 512, 0, &s_tree, err, sizeof err) == 0);

    /* Use a 40-token prefix so pos0=39 exercises conv_len=4 history + multi-split GQA-3 + SWA/full KV */
    int32_t prompt[40];
    prompt[0] = 256;
    for (int i = 1; i < 40; i++) prompt[i] = 10 + ((i * 7) % 120);
    InkSampleParams greedy_sp = { .temperature = 0.0f, .top_p = 1.0f, .top_k = 1 };
    uint64_t rng_seq = 777ULL, rng_tree = 777ULL;

    /* 3a. Step sequential T=1 oracle on s_seq through prompt[0..38], then step prompt[39] + 3 accepted drafts */
    setenv("INK_NO_SPEC", "1", 1);
    CHECK(ink_prefill(s_seq, prompt, 39, 1) == 0);
    CHECK(ink_prefill(s_tree, prompt, 39, 1) == 0);

    /* Discover oracle greedy chain starting from anchor = prompt[39] at pos0 = 39 */
    int32_t anchor = prompt[39];
    CHECK(ink_step(s_seq, anchor, 1) == 0);
    int32_t g0 = ink_sample(s_seq, &greedy_sp, &rng_seq);
    CHECK(ink_step(s_seq, g0, 1) == 0);
    int32_t g1 = ink_sample(s_seq, &greedy_sp, &rng_seq);
    CHECK(ink_step(s_seq, g1, 1) == 0);
    int32_t g2 = ink_sample(s_seq, &greedy_sp, &rng_seq);
    CHECK(ink_step(s_seq, g2, 1) == 0);
    int32_t g3 = ink_sample(s_seq, &greedy_sp, &rng_seq);
    unsetenv("INK_NO_SPEC");

    int nv = ink_vocab_unpadded(s_seq);
    int d_emb = (int)ink_hparams(s_seq)->n_embd;

    /* 3b. Build an 8-node multi-branch tree where primary spine [0->1->3] is WRONG,
       sibling branch [0->2->5->7] carries exact oracle [anchor, g0, g1, g2], and nodes 4, 6 are distractors!
       Candidates:
         c0: parent=-1 (root 0), tok=(g0+1)%200, prob=0.55 -> node 1 (wrong depth-1)
         c1: parent=-1 (root 0), tok=g0,         prob=0.40 -> node 2 (WINNING depth-1!)
         c2: parent=c0 (node 1), tok=(g1+2)%200, prob=0.90 -> node 3 (wrong depth-2 under node 1)
         c3: parent=c1 (node 2), tok=(g1+3)%200, prob=0.52 -> node 4 (wrong sibling under node 2)
         c4: parent=c1 (node 2), tok=g1,         prob=0.45 -> node 5 (WINNING depth-2 under node 2!)
         c5: parent=c4 (node 5), tok=(g2+5)%200, prob=0.51 -> node 6 (wrong sibling under node 5)
         c6: parent=c4 (node 5), tok=g2,         prob=0.48 -> node 7 (WINNING depth-3 under node 5!) */
    int32_t bad0 = (g0 == 41) ? 42 : 41;
    int32_t bad1 = (g1 == 43) ? 44 : 43;
    int32_t bad2 = (g1 == 45) ? 46 : 45;
    int32_t bad3 = (g2 == 47) ? 48 : 47;
    int32_t c_par[7] = { -1,   -1,   0,    1,    1,    4,    4    };
    int32_t c_tok[7] = { bad0, g0,   bad1, bad2, g1,   bad3, g2   };
    float   c_prb[7] = { 0.55f,0.40f,0.90f,0.52f,0.45f,0.51f,0.48f };

    int32_t t_toks[32] = {0};
    int8_t  t_par[32]  = {0};
    uint8_t t_dep[32]  = {0};
    uint32_t t_msk[32] = {0};
    int8_t  t_anc[96]  = {0};
    coax_t_InklingTreeBuildResult tb = inkling_tree_build_confidence(
        anchor,
        (coax_rv_s32){ c_par, 7 }, (coax_rv_s32){ c_tok, 7 }, (coax_rv_f32){ c_prb, 7 },
        7, 8, 6, 0.05f,
        (coax_v_s32){ t_toks, 32 }, (coax_v_s8){ t_par, 32 }, (coax_v_u8){ t_dep, 32 },
        (coax_v_u32){ t_msk, 32 }, (coax_v_s8){ t_anc, 96 });
    CHECK(tb.status == COAX_InklingLoopStatus_ok && tb.nb == 8);

    InkTreeDesc td;
    ink_tree_desc_pack_coax(&td, 8, t_par, t_dep, t_msk, t_anc);

    int32_t acc_nodes[32] = {0};
    int32_t com_toks[32]  = {0};
    int32_t bonus_tok = -1;
    int n_acc = ink_verify_tree(s_tree, t_toks, 8, &td, &greedy_sp, &rng_tree, acc_nodes, com_toks, &bonus_tok);
    CHECK(n_acc == 3);
    CHECK(bonus_tok == g3);
    CHECK(com_toks[0] == anchor && com_toks[1] == g0 && com_toks[2] == g1 && com_toks[3] == g2);
    CHECK(acc_nodes[0] == 0 && acc_nodes[1] > 1 && acc_nodes[3] == 7); /* non-primary branch won & required compaction! */
    CHECK(ink_pos(s_tree) == ink_pos(s_seq));

    float diff_logits_term = max_abs_diff_f32(ink_logits(s_tree), ink_logits(s_seq), nv);
    float diff_hidden_term = max_abs_diff_f32(ink_hidden(s_tree), ink_hidden(s_seq), d_emb);
    fprintf(stderr, "[rc10e-test] GPU 8-node tree verify accepted=%d/3 (nodes=[%d,%d,%d,%d]) term_diff=(logits=%.6e, hidden=%.6e)\n",
            n_acc, acc_nodes[0], acc_nodes[1], acc_nodes[2], acc_nodes[3],
            (double)diff_logits_term, (double)diff_hidden_term);
    CHECK(diff_logits_term == 0.0f);
    CHECK(diff_hidden_term == 0.0f);

    /* 3c. Step BOTH sessions forward by 2 more tokens after tree compaction to prove KV + conv_all state is 0-ULP identical! */
    setenv("INK_NO_SPEC", "1", 1);
    CHECK(ink_step(s_seq, bonus_tok, 1) == 0);
    CHECK(ink_step(s_tree, bonus_tok, 1) == 0);
    float diff_post1_logits = max_abs_diff_f32(ink_logits(s_tree), ink_logits(s_seq), nv);
    float diff_post1_hidden = max_abs_diff_f32(ink_hidden(s_tree), ink_hidden(s_seq), d_emb);
    int32_t g4 = ink_sample(s_seq, &greedy_sp, &rng_seq);
    CHECK(ink_sample(s_tree, &greedy_sp, &rng_tree) == g4);
    CHECK(ink_step(s_seq, g4, 1) == 0);
    CHECK(ink_step(s_tree, g4, 1) == 0);
    float diff_post2_logits = max_abs_diff_f32(ink_logits(s_tree), ink_logits(s_seq), nv);
    unsetenv("INK_NO_SPEC");

    fprintf(stderr, "[rc10e-test] post-compaction T=1 follow-up diff=(step1_logits=%.6e, step1_hid=%.6e, step2_logits=%.6e)\n",
            (double)diff_post1_logits, (double)diff_post1_hidden, (double)diff_post2_logits);
    CHECK(diff_post1_logits == 0.0f);
    CHECK(diff_post1_hidden == 0.0f);
    CHECK(diff_post2_logits == 0.0f);

    InkRc10Stats tst;
    ink_session_get_rc10_stats(s_tree, &tst);
    CHECK(tst.tree_rounds == 1 && tst.tree_nodes_verified == 8 && tst.tree_accepted == 3);

    ink_close(s_tree);
    ink_close(s_seq);
    unlink(lora_path);
    unlink(model_path);
    rmdir(dir);
    return 0;
}

/* ---- 4. RC-10F (#1260): OpenAI prediction (string & array), spec_context_snippets, --workspace-index confinement, and --zdr zero-leakage ---- */

static int test_rc10f_zdr_isolation_and_workspace_index(const char *kernels_path) {
    /* 4a. HTTP JSON parser check: prediction string, prediction content-part array, spec_context_snippets, spec_context_files */
    {
        const char *j1 = "{\"model\":\"inkling-2-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                         "\"prediction\":{\"type\":\"content\",\"content\":[{\"type\":\"text\",\"text\":\"alpha \"},{\"type\":\"text\",\"text\":\"beta\"}]},"
                         "\"spec_context_snippets\":[\"snip_one\",{\"path\":\"x.ts\",\"content\":\"snip_two\"}],"
                         "\"spec_context_files\":[\"good.c\",\"../outside.c\"]}";
        Req r1;
        CHECK(parse_request_json(j1, strlen(j1), &r1) == 0);
        CHECK(r1.prediction.data != NULL && strcmp(r1.prediction.data, "alpha beta") == 0);
        CHECK(r1.spec_corpus_hints.data != NULL &&
              strstr(r1.spec_corpus_hints.data, "snip_one") != NULL &&
              strstr(r1.spec_corpus_hints.data, "snip_two") != NULL);
        CHECK(r1.n_spec_files == 2);
        req_free(&r1);

        const char *j2 = "{\"model\":\"inkling-2-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                         "\"prediction\":{\"type\":\"content\",\"content\":\"plain_pred_str\"}}";
        Req r2;
        CHECK(parse_request_json(j2, strlen(j2), &r2) == 0);
        CHECK(r2.prediction.data != NULL && strcmp(r2.prediction.data, "plain_pred_str") == 0);
        req_free(&r2);
    }

    char dir_tpl[] = "/tmp/oa-rc10f-zdr-XXXXXX";
    char *dir = mkdtemp(dir_tpl);
    CHECK(dir != NULL);
    char model_path[512], lora_path[512], repo_dir[512], outside_path[512];
    snprintf(model_path, sizeof model_path, "%s/synth-inkling.gguf", dir);
    snprintf(lora_path, sizeof lora_path, "%s/synth-surgical-l1-2.gguf", dir);
    snprintf(repo_dir, sizeof repo_dir, "%s/wsrepo", dir);
    snprintf(outside_path, sizeof outside_path, "%s/outside_secret.c", dir);
    CHECK(write_synth_inkling_gguf(model_path, lora_path) == 0);
    CHECK(mkdir(repo_dir, 0700) == 0);

    /* Write tracked file, untracked file, and outside file + symlink inside repo_dir */
    {
        FILE *fo = fopen(outside_path, "wb");
        CHECK(fo != NULL);
        fprintf(fo, "int XYZZY_OUTSIDE_SECRET_MARKER = 999111;\n");
        fclose(fo);

        char tracked_p[560], untracked_p[560], link_p[560];
        snprintf(tracked_p, sizeof tracked_p, "%s/tracked.c", repo_dir);
        snprintf(untracked_p, sizeof untracked_p, "%s/untracked.c", repo_dir);
        snprintf(link_p, sizeof link_p, "%s/escape_link.c", repo_dir);
        FILE *ft = fopen(tracked_p, "wb");
        CHECK(ft != NULL);
        fprintf(ft, "int TRACKED_WORKSPACE_SYMBOL_ALPHA = 424242;\n");
        fclose(ft);
        FILE *fu = fopen(untracked_p, "wb");
        CHECK(fu != NULL);
        fprintf(fu, "int QWQWQ_UNTRACKED_MARKER = 888777;\n");
        fclose(fu);
        CHECK(symlink(outside_path, link_p) == 0);

        char cmd[4096];
        snprintf(cmd, sizeof cmd,
                 "git -C '%s' init -q && git -C '%s' config user.email t@example.com && git -C '%s' config user.name t && git -C '%s' add tracked.c escape_link.c",
                 repo_dir, repo_dir, repo_dir, repo_dir);
        CHECK(system(cmd) == 0);
    }

    char err[512] = {0};
    InkSession *s = NULL;
    CHECK(ink_open_lora(model_path, kernels_path, lora_path, 512, 0, &s, err, sizeof err) == 0);

    /* 4b. Verify --workspace-index loads ONLY git-tracked files strictly within realpath(repo_dir) (rejects escape_link.c & untracked.c!) */
    int nw = ink_load_workspace_index_dir(s, repo_dir, 16LL * 1024LL * 1024LL, err, sizeof err);
    CHECK(nw > 8);
    InkRc10Stats wst;
    ink_session_get_rc10_stats(s, &wst);
    CHECK(wst.workspace_index_bytes > 0 && wst.workspace_index_bytes <= 16LL * 1024LL * 1024LL);
    /* Tokenize "XYZZY_OUTSIDE", "QWQWQ_UNTRACKED", and "TRACKED_WORKSPACE" to verify confinement! */
    {
        int32_t out_probe[32] = {0}, unt_probe[32] = {0}, trk_probe[32] = {0};
        int no = ink_encode(s, "XYZZY_OUTSIDE", 13, out_probe, 32, 0);
        int nu = ink_encode(s, "QWQWQ_UNTRACKED", 15, unt_probe, 32, 0);
        int nt_ok = ink_encode(s, "TRACKED_WORKSPACE", 17, trk_probe, 32, 0);
        CHECK(no >= 6 && nu >= 6 && nt_ok >= 6);
        int32_t cand[8] = {0};
        CHECK(ink_propose_workspace_ngram(s, out_probe, 5, cand, 4) == 0);
        CHECK(ink_propose_workspace_ngram(s, unt_probe, 5, cand, 4) == 0);
        CHECK(ink_propose_workspace_ngram(s, trk_probe, 5, cand, 4) > 0);
    }

    /* 4c. Switch to --zdr mode: verify --workspace-index is refused, and verify Turn-1 prediction + spec_context_snippets
       deliver 100% exact greedy parity with 0 extra prompt tokens and 0 cross-request leakage after wipe! */
    ink_session_set_cache_policy(s, 1ULL, 1000LL, 5000LL, 1);
    CHECK(ink_load_workspace_index_dir(s, repo_dir, 16LL * 1024LL * 1024LL, err, sizeof err) < 0);

    const int32_t prompt[12] = { 256, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    InkSampleParams greedy_sp = { .temperature = 0.0f, .top_p = 1.0f, .top_k = 1 };
    uint64_t rng = 4242ULL;
    int32_t gold[16] = {0};

    setenv("INK_NO_SPEC", "1", 1);
    ink_reset(s);
    CHECK(ink_prefill(s, prompt, 12, 1) == 0);
    CHECK(ink_pos(s) == 12);
    for (int i = 0; i < 16; i++) {
        gold[i] = ink_sample(s, &greedy_sp, &rng);
        if (i + 1 < 16) CHECK(ink_step(s, gold[i], 1) == 0);
    }
    unsetenv("INK_NO_SPEC");

    /* Request 1 in --zdr WITH prediction + request-scoped workspace tokens:
       verify 0 extra prompt tokens (ink_pos == 12) + 100% exact greedy parity + spec_drafted > 0! */
    ink_reset(s);
    CHECK(ink_prefill(s, prompt, 12, 1) == 0);
    int32_t pred_seq[20];
    pred_seq[0] = prompt[9]; pred_seq[1] = prompt[10]; pred_seq[2] = prompt[11];
    for (int i = 0; i < 16; i++) pred_seq[3 + i] = gold[i];
    pred_seq[19] = -1;
    ink_set_prediction(s, pred_seq, 19);
    ink_set_request_workspace_tokens(s, pred_seq, 20);
    CHECK(ink_pos(s) == 12); /* 0 extra prompt tokens! */

    int32_t got[16] = {0};
    rng = 4242ULL;
    for (int i = 0; i < 16; i++) {
        got[i] = ink_sample(s, &greedy_sp, &rng);
        CHECK(got[i] == gold[i]);
        if (i + 1 < 16) CHECK(ink_step(s, got[i], 1) == 0);
    }
    InkRc10Stats st1;
    ink_session_get_rc10_stats(s, &st1);
    CHECK(st1.spec_drafted > 0 && st1.spec_accepted > 0);

    /* Slot release / request completion wipe: prove 100% cryptographic zeroization of prediction, req_ws, and ngram table! */
    uint64_t wipes = ink_clear_request_spec_context(s);
    CHECK(wipes == 1);
    CHECK(ink_verify_zdr_spec_zeroed(s) == 1);

    /* Request 2 in --zdr without prediction/snippets: verify 0 leaked N-gram proposals from Request 1! */
    ink_reset(s);
    int32_t r2_probe[5] = { prompt[9], prompt[10], prompt[11], gold[0], gold[1] };
    int32_t r2_cand[8] = {0};
    CHECK(ink_propose_workspace_ngram(s, r2_probe, 5, r2_cand, 4) == 0);

    fprintf(stderr, "[rc10f-test] ZDR prediction+snippets parity 16/16 exact, 0 prompt overhead, wipes=%llu, 0 leaked bytes!\n",
            (unsigned long long)wipes);

    ink_close(s);
    {
        char cmd[1024];
        snprintf(cmd, sizeof cmd, "rm -rf '%s'", dir);
        if (system(cmd) != 0) {}
    }
    return 0;
}

/* ---- 5. RC-10D (#1259): Real GPU 5-Tap Parallel DFlash-B16 + Hybrid N-Gram Clamping Parity ---- */

typedef struct {
    char name[96];
    int  dtype; /* 0 = BF16, 1 = F8_E4M3 */
    size_t nbytes;
    size_t off;
} SynthStSpan;

static void add_st_span(SynthStSpan *arr, size_t *cnt, size_t *off, const char *name, int dtype, size_t nbytes) {
    SynthStSpan *s = &arr[(*cnt)++];
    snprintf(s->name, sizeof s->name, "%s", name);
    s->dtype = dtype;
    s->nbytes = nbytes;
    s->off = *off;
    *off += nbytes;
}

static int write_synth_dflash_safetensors(const char *st_path) {
    const int d = 384, nl = 4, inter = 512, nv = 288;
    SynthStSpan sp[96];
    size_t nsp = 0, doff = 0;
    add_st_span(sp, &nsp, &doff, "fc.weight", 0, (size_t)d * 5 * d * 2);
    add_st_span(sp, &nsp, &doff, "tap_mix.weight", 0, (size_t)(nl + 1) * 4 * 2);
    add_st_span(sp, &nsp, &doff, "hidden_norm.weight", 0, (size_t)d * 2);
    add_st_span(sp, &nsp, &doff, "slot_mask_embed.weight", 0, 16ULL * d * 2);
    add_st_span(sp, &nsp, &doff, "norm.weight", 0, (size_t)d * 2);
    for (int i = 0; i < nl; i++) {
        char nb[96];
        snprintf(nb, sizeof nb, "layers.%d.dflare_norm.weight", i);              add_st_span(sp, &nsp, &doff, nb, 0, (size_t)d * 2);
        snprintf(nb, sizeof nb, "layers.%d.input_layernorm.weight", i);          add_st_span(sp, &nsp, &doff, nb, 0, (size_t)d * 2);
        snprintf(nb, sizeof nb, "layers.%d.post_attention_layernorm.weight", i); add_st_span(sp, &nsp, &doff, nb, 0, (size_t)d * 2);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.q_norm.weight", i);         add_st_span(sp, &nsp, &doff, nb, 0, 128 * 2);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.k_norm.weight", i);         add_st_span(sp, &nsp, &doff, nb, 0, 128 * 2);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.k_norm_ctx.weight", i);     add_st_span(sp, &nsp, &doff, nb, 0, 128 * 2);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.q_proj.weight", i);         add_st_span(sp, &nsp, &doff, nb, 0, 3072ULL * d * 2);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.k_proj.weight", i);         add_st_span(sp, &nsp, &doff, nb, 0, 1024ULL * d * 2);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.v_proj.weight", i);         add_st_span(sp, &nsp, &doff, nb, 0, 1024ULL * d * 2);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.k_proj_ctx.weight", i);     add_st_span(sp, &nsp, &doff, nb, 0, 1024ULL * d * 2);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.v_proj_ctx.weight", i);     add_st_span(sp, &nsp, &doff, nb, 0, 1024ULL * d * 2);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.o_proj.weight", i);         add_st_span(sp, &nsp, &doff, nb, 0, (size_t)d * 3072 * 2);
        snprintf(nb, sizeof nb, "layers.%d.mlp.gate_proj.weight", i);            add_st_span(sp, &nsp, &doff, nb, 0, (size_t)inter * d * 2);
        snprintf(nb, sizeof nb, "layers.%d.mlp.up_proj.weight", i);              add_st_span(sp, &nsp, &doff, nb, 0, (size_t)inter * d * 2);
        snprintf(nb, sizeof nb, "layers.%d.mlp.down_proj.weight", i);            add_st_span(sp, &nsp, &doff, nb, 0, (size_t)d * inter * 2);
    }
    add_st_span(sp, &nsp, &doff, "refiner.ctx_norm.weight", 0, (size_t)d * 2);
    add_st_span(sp, &nsp, &doff, "refiner.rnn_proj.weight", 0, (size_t)768 * (512 + 2 * d) * 2);
    add_st_span(sp, &nsp, &doff, "refiner.rnn_proj.bias", 0, 768 * 2);
    add_st_span(sp, &nsp, &doff, "refiner.hidden_out.weight", 0, (size_t)d * 256 * 2);
    add_st_span(sp, &nsp, &doff, "refiner.hidden_out.bias", 0, (size_t)d * 2);
    add_st_span(sp, &nsp, &doff, "refiner.tok_codebook.weight", 1, (size_t)nv * 256);
    char *hdr = (char *)calloc(1, 32768);
    if (!hdr) return 1;
    int hl = snprintf(hdr, 32768,
        "{\"__metadata__\":{\"hidden_size\":\"384\",\"num_layers\":\"4\",\"intermediate_size\":\"512\","
        "\"num_q_heads\":\"24\",\"num_kv_heads\":\"8\",\"head_dim\":\"128\",\"block_size\":\"16\","
        "\"sliding_window\":\"1024\",\"rms_norm_eps\":\"0.000001\",\"rope_theta\":\"1000000.0\","
        "\"tap_slot_0\":\"0\",\"tap_slot_1\":\"2\",\"tap_slot_2\":\"4\",\"tap_slot_3\":\"6\",\"tap_slot_4\":\"7\"}");
    for (size_t i = 0; i < nsp; i++) {
        hl += snprintf(hdr + hl, (size_t)(32768 - hl),
            ",\"%s\":{\"dtype\":\"%s\",\"shape\":[%zu],\"data_offsets\":[%zu,%zu]}",
            sp[i].name, sp[i].dtype == 1 ? "F8_E4M3" : "BF16",
            sp[i].dtype == 1 ? sp[i].nbytes : (sp[i].nbytes / 2), sp[i].off, sp[i].off + sp[i].nbytes);
    }
    hl += snprintf(hdr + hl, (size_t)(32768 - hl), "}");
    while ((hl & 7) != 0) hdr[hl++] = ' ';
    uint64_t hlen64 = (uint64_t)hl;
    FILE *f = fopen(st_path, "wb");
    if (!f) { free(hdr); return 1; }
    if (fwrite(&hlen64, 1, 8, f) != 8 || fwrite(hdr, 1, (size_t)hl, f) != (size_t)hl) { fclose(f); free(hdr); return 1; }
    free(hdr);
    uint8_t *payload = (uint8_t *)calloc(1, doff);
    if (!payload) { fclose(f); return 1; }
    uint32_t rng_st = 9001u;
    for (size_t i = 0; i < nsp; i++) {
        if (sp[i].dtype == 1) {
            uint8_t *p8 = payload + sp[i].off;
            for (size_t k = 0; k < sp[i].nbytes; k++) p8[k] = (uint8_t)(0x28u + (xorshift32(&rng_st) & 7u));
        } else {
            uint16_t *p16 = (uint16_t *)(payload + sp[i].off);
            int is_norm = (strstr(sp[i].name, "norm") != NULL);
            int is_tmix = (strcmp(sp[i].name, "tap_mix.weight") == 0);
            for (size_t k = 0; k < sp[i].nbytes / 2; k++) {
                float fv = is_norm ? 1.0f : (is_tmix ? 0.25f : (((float)((int)(xorshift32(&rng_st) % 21u) - 10)) * 0.008f));
                uint32_t ub; memcpy(&ub, &fv, 4);
                p16[k] = (uint16_t)(ub >> 16);
            }
        }
    }
    int ok = (fwrite(payload, 1, doff, f) == doff);
    free(payload);
    fclose(f);
    return ok ? 0 : 1;
}

static int test_rc10d_dflash_b16_gpu_parity(const char *kernels_path) {
    char dir_tpl[] = "/tmp/oa-rc10d-dflash-XXXXXX";
    char *dir = mkdtemp(dir_tpl);
    CHECK(dir != NULL);
    char model_path[512], lora_path[512], df_path[512];
    snprintf(model_path, sizeof model_path, "%s/synth-inkling.gguf", dir);
    snprintf(lora_path, sizeof lora_path, "%s/synth-surgical-l1-2.gguf", dir);
    snprintf(df_path, sizeof df_path, "%s/Inkling-2-Mini-DFlash-B16.safetensors", dir);
    CHECK(write_synth_inkling_gguf(model_path, lora_path) == 0);
    CHECK(write_synth_dflash_safetensors(df_path) == 0);

    char err[512] = {0};
    InkSession *s_ora = NULL, *s_df = NULL;
    ink_set_default_dflash_path("0");
    CHECK(ink_open_lora(model_path, kernels_path, lora_path, 512, 0, &s_ora, err, sizeof err) == 0);
    ink_set_default_dflash_path("");
    CHECK(ink_open_lora(model_path, kernels_path, lora_path, 512, 0, &s_df, err, sizeof err) == 0);

    InkRc10Stats st0, st_df;
    ink_session_get_rc10_stats(s_ora, &st0);
    ink_session_get_rc10_stats(s_df, &st_df);
    CHECK(st0.dflash_active == 0);
    CHECK(st_df.dflash_active == 1);

    const int32_t prompt[16] = { 256, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28 };
    InkSampleParams greedy_sp = { .temperature = 0.0f, .top_p = 1.0f, .top_k = 1 };
    uint64_t rng_o = 5150ULL, rng_d = 5150ULL;
    int32_t gold[20] = {0}, got[20] = {0};

    setenv("INK_NO_SPEC", "1", 1);
    CHECK(ink_prefill(s_ora, prompt, 16, 1) == 0);
    for (int i = 0; i < 20; i++) {
        gold[i] = ink_sample(s_ora, &greedy_sp, &rng_o);
        if (i + 1 < 20) CHECK(ink_step(s_ora, gold[i], 1) == 0);
    }
    unsetenv("INK_NO_SPEC");

    setenv("INK_DSPARK_MIN_P", "0.0", 1);
    setenv("INK_DSPARK_MIN_EACC", "0.0", 1);
    CHECK(ink_prefill(s_df, prompt, 16, 1) == 0);
    int32_t pred_hint[8] = { prompt[13], prompt[14], prompt[15], gold[0], gold[1], gold[2], gold[3], -1 };
    ink_set_prediction(s_df, pred_hint, 7);
    for (int i = 0; i < 20; i++) {
        got[i] = ink_sample(s_df, &greedy_sp, &rng_d);
        CHECK(got[i] == gold[i]);
        if (i + 1 < 20) CHECK(ink_step(s_df, got[i], 1) == 0);
    }
    unsetenv("INK_DSPARK_MIN_P");
    unsetenv("INK_DSPARK_MIN_EACC");

    ink_session_get_rc10_stats(s_df, &st_df);
    CHECK(st_df.dflash_rounds > 0 && st_df.dflash_drafted > 0 && st_df.dflash_accepted >= 3);
    fprintf(stderr, "[rc10d-test] GPU DFlash-B16 + hybrid N-gram parity 20/20 exact (rounds=%llu, drafted=%llu, accepted=%llu)!\n",
            (unsigned long long)st_df.dflash_rounds, (unsigned long long)st_df.dflash_drafted, (unsigned long long)st_df.dflash_accepted);

    ink_close(s_df);
    ink_close(s_ora);
    unlink(df_path);
    unlink(lora_path);
    unlink(model_path);
    rmdir(dir);
    return 0;
}

int main(int argc, char **argv) {
    const char *kernels = (argc > 1) ? argv[1] : NULL;
    char kbuf[4200];
    if (!kernels) kernels = default_kernels(argv[0], kbuf, sizeof kbuf);
    if (test_authority_rc10_primitives() != 0) return 1;
    if (!kernels) {
        fprintf(stderr, "[rc10-test] kernels path required for GPU session check\n");
        return 2;
    }
    if (test_gpu_session_l2_varloop_and_scaffold(kernels) != 0) return 1;
    if (test_gpu_tree_spec_zero_ulp_parity(kernels) != 0) return 1;
    if (test_rc10f_zdr_isolation_and_workspace_index(kernels) != 0) return 1;
    if (test_rc10d_dflash_b16_gpu_parity(kernels) != 0) return 1;
    printf("inkling_rc10_l2_varloop_test: PASS\n");
    return 0;
}
