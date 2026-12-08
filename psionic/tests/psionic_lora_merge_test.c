/* Firm reason: 5 (pure-C11 unit & integration test for psionic/tools/psionic-lora-merge.c:
   verifies single-rounding fp64 -> BF16/F16/Q8_0 math, NIST SHA-256 vectors, synthetic
   Qwen4 GGUF v3 + PEFT Safetensors attention-only merge & --protect-edited Q8_0/BF16
   promotion, 100% byte-identical MoE/PLE/router/embedding/LM-head preservation,
   merge_manifest.json SHA-256 parity, #authority surgical allowlist refusals, Safetensors
   --onto stored_order preservation, and differential base scanner inode short-circuiting). */
#define PSIONIC_LORA_MERGE_NO_MAIN 1
#include "../tools/psionic-lora-merge.c"

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

/* ---- Minimal GGUF v3 synthetic Qwen4 builder (for fast in-temp tests) ---- */

typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} TByteBuf;

static void tb_init(TByteBuf *b) { b->cap = 65536; b->len = 0; b->buf = (uint8_t *)calloc(b->cap, 1); }
static void tb_free(TByteBuf *b) { free(b->buf); b->buf = NULL; b->len = b->cap = 0; }
static void tb_res(TByteBuf *b, size_t add) {
    if (b->len + add <= b->cap) return;
    size_t nc = b->cap ? b->cap : 4096;
    while (nc < b->len + add) nc *= 2;
    b->buf = (uint8_t *)realloc(b->buf, nc);
    memset(b->buf + b->cap, 0, nc - b->cap);
    b->cap = nc;
}
static void tb_bytes(TByteBuf *b, const void *p, size_t n) {
    tb_res(b, n);
    if (p) memcpy(b->buf + b->len, p, n);
    else memset(b->buf + b->len, 0, n);
    b->len += n;
}
static void tb_u8(TByteBuf *b, uint8_t v) { tb_bytes(b, &v, 1); }
static void tb_u32(TByteBuf *b, uint32_t v) {
    uint8_t a[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    tb_bytes(b, a, 4);
}
static void tb_i32(TByteBuf *b, int32_t v) { uint32_t u = 0; memcpy(&u, &v, 4); tb_u32(b, u); }
static void tb_u64(TByteBuf *b, uint64_t v) { tb_u32(b, (uint32_t)v); tb_u32(b, (uint32_t)(v >> 32)); }
static void tb_f32(TByteBuf *b, float v) { uint32_t u = 0; memcpy(&u, &v, 4); tb_u32(b, u); }
static void tb_str(TByteBuf *b, const char *s) { uint64_t l = (uint64_t)strlen(s); tb_u64(b, l); tb_bytes(b, s, (size_t)l); }
static void tkv_str(TByteBuf *b, const char *k, const char *v) { tb_str(b, k); tb_u32(b, 8u); tb_str(b, v); }
static void tkv_u32(TByteBuf *b, const char *k, uint32_t v) { tb_str(b, k); tb_u32(b, 4u); tb_u32(b, v); }
static void tkv_f32(TByteBuf *b, const char *k, float v) { tb_str(b, k); tb_u32(b, 6u); tb_f32(b, v); }
static void tkv_arr_i32(TByteBuf *b, const char *k, const int32_t *v, size_t n) {
    tb_str(b, k); tb_u32(b, 9u); tb_u32(b, 5u); tb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) tb_i32(b, v[i]);
}
static void tkv_arr_bool(TByteBuf *b, const char *k, const uint8_t *v, size_t n) {
    tb_str(b, k); tb_u32(b, 9u); tb_u32(b, 7u); tb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) tb_u8(b, v[i] ? 1u : 0u);
}
static void tkv_arr_str(TByteBuf *b, const char *k, const char *const *v, size_t n) {
    tb_str(b, k); tb_u32(b, 9u); tb_u32(b, 8u); tb_u64(b, (uint64_t)n);
    for (size_t i = 0; i < n; i++) tb_str(b, v[i]);
}

typedef struct {
    char      name[96];
    uint32_t  ndims;
    uint64_t  dims[4];
    uint32_t  type;
    uint8_t  *data;
    size_t    nbytes;
} TSynTensor;

static void tsyn_add(TSynTensor *arr, size_t *cnt, const char *name,
                     uint32_t nd, uint64_t d0, uint64_t d1, uint64_t d2, uint32_t type,
                     uint32_t seed) {
    TSynTensor *t = &arr[(*cnt)++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndims = nd;
    t->dims[0] = d0; t->dims[1] = d1; t->dims[2] = d2; t->dims[3] = 1;
    t->type = type;
    t->nbytes = (size_t)qwen4_type_tensor_bytes(type, nd, t->dims);
    t->data = (uint8_t *)calloc(t->nbytes ? t->nbytes : 1, 1);

    /* Fill deterministic non-zero weights appropriate to dtype. */
    if (type == QWEN4_GGML_Q4_K && nd == 2 && (d0 % 256u) == 0u) {
        float *row = (float *)malloc((size_t)d0 * sizeof(float));
        uint64_t rb = qwen4_type_row_bytes(type, d0);
        for (uint64_t r = 0; r < d1; r++) {
            for (uint64_t c = 0; c < d0; c++) {
                uint32_t h = (uint32_t)((r * 1315423911u) ^ (c * 2654435761u) ^ seed);
                row[c] = ((float)(int32_t)(h % 2001u) - 1000.0f) * 0.001f;
            }
            qwen4_quantize_row_q4_K(row, t->data + r * rb, (int64_t)d0);
        }
        free(row);
    } else if (type == QWEN4_GGML_F32) {
        size_t nf = t->nbytes / 4u;
        for (size_t i = 0; i < nf; i++) {
            uint32_t h = (uint32_t)(i * 2654435761u ^ seed);
            float v = 0.5f + ((float)(h % 1000u)) * 0.001f;
            memcpy(t->data + i * 4u, &v, 4);
        }
    } else if (type == QWEN4_GGML_BF16) {
        size_t nb = t->nbytes / 2u;
        for (size_t i = 0; i < nb; i++) {
            uint32_t h = (uint32_t)(i * 2246822519u ^ seed);
            uint16_t b = pm_f64_to_bf16(((double)(int)(h % 2001u) - 1000.0) * 0.0005);
            t->data[i * 2u] = (uint8_t)(b & 0xffu);
            t->data[i * 2u + 1] = (uint8_t)(b >> 8);
        }
    } else {
        for (size_t i = 0; i < t->nbytes; i++) t->data[i] = (uint8_t)((i * 37u + seed) & 0xffu);
    }
}

static int write_syn_qwen4_gguf(const char *path) {
    /* 2-layer synthetic Qwen4 GGUF v3:
       - Layer 0: recurrent GDN (fused blk.0.attn_qkv_gate.weight [256, 768] where qkv=512, gate=256; blk.0.ssm_out.weight [256, 256])
       - Layer 1: full attention (blk.1.attn_q [256, 256], k [256, 128], v [256, 128], output [256, 256])
       - Both layers have 3D MoE experts (n_expert=4, n_ff_exp=256), routers (F32), shared experts, and HC mixers. */
    const uint64_t n_embd = 256, n_vocab = 16, hc = 2, hc_lr = 16, hc_dim = n_embd * hc;
    const uint64_t ssm_inner = 256, ssm_groups = 2, ssm_state = 64;
    const uint64_t qkv_rows = ssm_inner + 2 * ssm_groups * ssm_state; /* 512 */

    TByteBuf kv; tb_init(&kv);
    uint64_t nkv = 0;
    tkv_str(&kv, "general.architecture", "qwen4exp"); nkv++;
    tkv_str(&kv, "general.name", "Qwen4-Synthetic-Test"); nkv++;
    tkv_u32(&kv, "general.alignment", 32); nkv++;
    tkv_u32(&kv, "qwen4exp.block_count", 2); nkv++;
    tkv_u32(&kv, "qwen4exp.context_length", 1024); nkv++;
    tkv_u32(&kv, "qwen4exp.embedding_length", (uint32_t)n_embd); nkv++;
    tkv_u32(&kv, "qwen4exp.attention.head_count", 4); nkv++;
    tkv_u32(&kv, "qwen4exp.attention.head_count_kv", 2); nkv++;
    tkv_u32(&kv, "qwen4exp.attention.key_length", 64); nkv++;
    tkv_u32(&kv, "qwen4exp.attention.value_length", 64); nkv++;
    tkv_f32(&kv, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f); nkv++;
    tkv_u32(&kv, "qwen4exp.rope.dimension_count", 32); nkv++;
    tkv_f32(&kv, "qwen4exp.rope.freq_base", 1000000.0f); nkv++;
    int32_t rsec[4] = {6, 5, 5, 0};
    tkv_arr_i32(&kv, "qwen4exp.rope.dimension_sections", rsec, 4); nkv++;
    tkv_u32(&kv, "qwen4exp.expert_count", 4); nkv++;
    tkv_u32(&kv, "qwen4exp.expert_used_count", 2); nkv++;
    tkv_u32(&kv, "qwen4exp.expert_feed_forward_length", 256); nkv++;
    tkv_u32(&kv, "qwen4exp.expert_shared_feed_forward_length", 256); nkv++;
    tkv_u32(&kv, "qwen4exp.ssm.conv_kernel", 4); nkv++;
    tkv_u32(&kv, "qwen4exp.ssm.state_size", (uint32_t)ssm_state); nkv++;
    tkv_u32(&kv, "qwen4exp.ssm.group_count", (uint32_t)ssm_groups); nkv++;
    tkv_u32(&kv, "qwen4exp.ssm.time_step_rank", 4); nkv++;
    tkv_u32(&kv, "qwen4exp.ssm.inner_size", (uint32_t)ssm_inner); nkv++;
    tkv_u32(&kv, "qwen4exp.full_attention_interval", 2); nkv++;
    uint8_t recr[2] = {1, 0};
    tkv_arr_bool(&kv, "qwen4exp.attention.recurrent_layers", recr, 2); nkv++;
    tkv_u32(&kv, "qwen4exp.hyper_connection.count", (uint32_t)hc); nkv++;
    tkv_u32(&kv, "qwen4exp.hyper_connection.low_rank", (uint32_t)hc_lr); nkv++;
    tkv_u32(&kv, "qwen4exp.attention.indexer.head_count", 2); nkv++;
    tkv_u32(&kv, "qwen4exp.attention.indexer.key_length", 32); nkv++;
    tkv_u32(&kv, "qwen4exp.attention.indexer.top_k", 32); nkv++;
    int32_t cr[2] = {0, 4};
    tkv_arr_i32(&kv, "qwen4exp.attention.compress_ratios", cr, 2); nkv++;
    static const char *const toks[16] = {
        "<unk>","<s>","</s>","a","b","c","d","e","f","g","h","i","j","k","l","m"
    };
    tkv_str(&kv, "tokenizer.ggml.model", "gpt2"); nkv++;
    tkv_arr_str(&kv, "tokenizer.ggml.tokens", toks, 16); nkv++;

    TSynTensor ts[64];
    size_t nt = 0;
    uint32_t s = 101;
    tsyn_add(ts, &nt, "token_embd.weight", 2, n_embd, n_vocab, 1, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "output.weight", 2, n_embd, n_vocab, 1, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "output_hc_norm.weight", 1, hc_dim, 1, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "output_hc_down.weight", 2, hc_dim, hc_lr, 1, QWEN4_GGML_BF16, s++);
    tsyn_add(ts, &nt, "output_hc_up.weight", 2, hc_lr, hc_dim, 1, QWEN4_GGML_BF16, s++);

    /* Layer 0 (recurrent GDN) */
    tsyn_add(ts, &nt, "blk.0.hc_attn_norm.weight", 1, hc_dim, 1, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.0.hc_attn_up.weight", 2, hc_lr, hc_dim, 1, QWEN4_GGML_BF16, s++);
    tsyn_add(ts, &nt, "blk.0.hc_attn_down_inject.weight", 2, hc_dim, hc_lr + hc, 1, QWEN4_GGML_BF16, s++);
    tsyn_add(ts, &nt, "blk.0.hc_ffn_norm.weight", 1, hc_dim, 1, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.0.hc_ffn_up.weight", 2, hc_lr, hc_dim, 1, QWEN4_GGML_BF16, s++);
    tsyn_add(ts, &nt, "blk.0.hc_ffn_down_inject.weight", 2, hc_dim, hc_lr + hc, 1, QWEN4_GGML_BF16, s++);
    tsyn_add(ts, &nt, "blk.0.attn_qkv_gate.weight", 2, n_embd, qkv_rows + ssm_inner, 1, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.0.ssm_a", 1, 4, 1, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.0.ssm_beta_alpha.weight", 2, n_embd, 8, 1, QWEN4_GGML_BF16, s++);
    tsyn_add(ts, &nt, "blk.0.ssm_conv1d.weight", 2, 4, qkv_rows, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.0.ssm_dt.bias", 1, 4, 1, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.0.ssm_norm.weight", 1, 64, 1, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.0.ssm_out.weight", 2, ssm_inner, n_embd, 1, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.0.ffn_gate_inp.weight", 2, n_embd, 4, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.0.ffn_gate_exps.weight", 3, n_embd, 256, 4, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.0.ffn_up_exps.weight", 3, n_embd, 256, 4, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.0.ffn_down_exps.weight", 3, 256, n_embd, 4, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.0.ffn_gate_inp_shexp.weight", 1, n_embd, 1, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.0.ffn_gate_shexp.weight", 2, n_embd, 256, 1, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.0.ffn_up_shexp.weight", 2, n_embd, 256, 1, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.0.ffn_down_shexp.weight", 2, 256, n_embd, 1, QWEN4_GGML_Q4_K, s++);

    /* Layer 1 (full attention) */
    tsyn_add(ts, &nt, "blk.1.hc_attn_norm.weight", 1, hc_dim, 1, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.1.hc_attn_up.weight", 2, hc_lr, hc_dim, 1, QWEN4_GGML_BF16, s++);
    tsyn_add(ts, &nt, "blk.1.hc_attn_down_inject.weight", 2, hc_dim, hc_lr + hc, 1, QWEN4_GGML_BF16, s++);
    tsyn_add(ts, &nt, "blk.1.hc_ffn_norm.weight", 1, hc_dim, 1, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.1.hc_ffn_up.weight", 2, hc_lr, hc_dim, 1, QWEN4_GGML_BF16, s++);
    tsyn_add(ts, &nt, "blk.1.hc_ffn_down_inject.weight", 2, hc_dim, hc_lr + hc, 1, QWEN4_GGML_BF16, s++);
    tsyn_add(ts, &nt, "blk.1.attn_q.weight", 2, n_embd, 512, 1, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.1.attn_k.weight", 2, n_embd, 128, 1, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.1.attn_v.weight", 2, n_embd, 128, 1, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.1.attn_output.weight", 2, 256, n_embd, 1, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.1.attn_q_norm.weight", 1, 64, 1, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.1.attn_k_norm.weight", 1, 64, 1, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.1.indexer.q_proj.weight", 2, n_embd, 64, 1, QWEN4_GGML_BF16, s++);
    tsyn_add(ts, &nt, "blk.1.indexer.k_proj.weight", 2, n_embd, 32, 1, QWEN4_GGML_BF16, s++);
    tsyn_add(ts, &nt, "blk.1.indexer.q_norm.weight", 1, 32, 1, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.1.indexer.k_norm.weight", 1, 32, 1, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.1.ffn_gate_inp.weight", 2, n_embd, 4, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.1.ffn_gate_exps.weight", 3, n_embd, 256, 4, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.1.ffn_up_exps.weight", 3, n_embd, 256, 4, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.1.ffn_down_exps.weight", 3, 256, n_embd, 4, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.1.ffn_gate_inp_shexp.weight", 1, n_embd, 1, 1, QWEN4_GGML_F32, s++);
    tsyn_add(ts, &nt, "blk.1.ffn_gate_shexp.weight", 2, n_embd, 256, 1, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.1.ffn_up_shexp.weight", 2, n_embd, 256, 1, QWEN4_GGML_Q4_K, s++);
    tsyn_add(ts, &nt, "blk.1.ffn_down_shexp.weight", 2, 256, n_embd, 1, QWEN4_GGML_Q4_K, s++);

    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    pm_write_u32(fp, PM_GGUF_MAGIC);
    pm_write_u32(fp, 3u);
    pm_write_u64(fp, (uint64_t)nt);
    pm_write_u64(fp, nkv);
    pm_write_all(fp, kv.buf, kv.len);

    uint64_t rel = 0;
    uint64_t offs[64];
    for (size_t i = 0; i < nt; i++) {
        rel = pm_align_up(rel, 32);
        offs[i] = rel;
        pm_write_u64(fp, (uint64_t)strlen(ts[i].name));
        pm_write_all(fp, ts[i].name, strlen(ts[i].name));
        pm_write_u32(fp, ts[i].ndims);
        for (uint32_t d = 0; d < ts[i].ndims; d++) pm_write_u64(fp, ts[i].dims[d]);
        pm_write_u32(fp, ts[i].type);
        pm_write_u64(fp, offs[i]);
        rel += ts[i].nbytes;
    }
    long cur = ftell(fp);
    uint64_t data_off = pm_align_up((uint64_t)cur, 32);
    pm_write_zeros(fp, (size_t)(data_off - (uint64_t)cur));

    uint64_t wrel = 0;
    for (size_t i = 0; i < nt; i++) {
        if (offs[i] > wrel) { pm_write_zeros(fp, (size_t)(offs[i] - wrel)); wrel = offs[i]; }
        pm_write_all(fp, ts[i].data, ts[i].nbytes);
        wrel += ts[i].nbytes;
        free(ts[i].data);
    }
    fclose(fp);
    tb_free(&kv);
    return 0;
}

typedef struct {
    const char *name;
    const char *dtype;
    int         ndims;
    int64_t     shape[4];
    const void *data;
    size_t      nbytes;
} TStEntry;

static int write_safetensors(const char *path, const char *meta_json, const TStEntry *entries, size_t n) {
    char hdr[65536];
    size_t pos = 0;
    uint64_t off = 0;
    hdr[pos++] = '{';
    if (meta_json) {
        pos += (size_t)snprintf(hdr + pos, sizeof(hdr) - pos, "\"__metadata__\":%s", meta_json);
    }
    for (size_t i = 0; i < n; i++) {
        if (pos > 1) hdr[pos++] = ',';
        pos += (size_t)snprintf(hdr + pos, sizeof(hdr) - pos, "\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                                entries[i].name, entries[i].dtype);
        for (int d = 0; d < entries[i].ndims; d++) {
            pos += (size_t)snprintf(hdr + pos, sizeof(hdr) - pos, "%s%lld", d ? "," : "", (long long)entries[i].shape[d]);
        }
        pos += (size_t)snprintf(hdr + pos, sizeof(hdr) - pos, "],\"data_offsets\":[%llu,%llu]}",
                                (unsigned long long)off, (unsigned long long)(off + entries[i].nbytes));
        off += entries[i].nbytes;
    }
    hdr[pos++] = '}';
    while ((pos % 8u) != 0u) hdr[pos++] = ' ';
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    pm_write_u64(fp, (uint64_t)pos);
    pm_write_all(fp, hdr, pos);
    for (size_t i = 0; i < n; i++) pm_write_all(fp, entries[i].data, entries[i].nbytes);
    fclose(fp);
    return 0;
}

static void fill_lora_ab(float *a, float *b, int out_dim, int in_dim, int r, uint32_t seed, float amp) {
    for (int i = 0; i < r * in_dim; i++) {
        uint32_t h = (uint32_t)(i * 2654435761u ^ seed);
        a[i] = (((float)(int)(h % 2001u) - 1000.0f) * 0.001f) * amp;
    }
    for (int i = 0; i < out_dim * r; i++) {
        uint32_t h = (uint32_t)(i * 2246822519u ^ (seed + 77u));
        b[i] = (((float)(int)(h % 2001u) - 1000.0f) * 0.001f) * amp;
    }
}

/* ---- Test 1: Single-rounding fp64 conversions & NIST SHA-256 ---- */

static int test_fp64_rounding_and_sha256(void) {
    char h[65];
    pm_sha256_bytes_hex((const uint8_t *)"", 0, h);
    CHECK(strcmp(h, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0);
    pm_sha256_bytes_hex((const uint8_t *)"abc", 3, h);
    CHECK(strcmp(h, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);

    /* Double-rounding trap for BF16:
       Value = 1.0 + 2^-7 + 2^-8 - 2^-30 sits STRICTLY below midpoint 1.0 + 3*2^-8
       between BF16 0x3f81 (1.0 + 2^-7) and 0x3f82 (1.0 + 2^-6).
       Single rounding MUST yield 0x3f81; double-rounding via float yields 0x3f82! */
    double trap_bf16 = 1.0 + ldexp(1.0, -7) + ldexp(1.0, -8) - ldexp(1.0, -30);
    uint16_t single_bf = pm_f64_to_bf16(trap_bf16);
    CHECK(single_bf == 0x3f81u);
    /* Exact tie to even: 1.0 + 2^-7 + 2^-8 -> rounds to even 0x3f82; 1.0 + 2^-8 -> rounds to even 0x3f80. */
    CHECK(pm_f64_to_bf16(1.0 + ldexp(1.0, -7) + ldexp(1.0, -8)) == 0x3f82u);
    CHECK(pm_f64_to_bf16(1.0 + ldexp(1.0, -8)) == 0x3f80u);
    CHECK(pm_f64_to_bf16(0.0) == 0x0000u);
    CHECK(pm_f64_to_bf16(-0.0) == 0x8000u);

    /* Double-rounding trap for F16:
       1.0 + 2^-10 + 2^-11 - 2^-30 is strictly below midpoint between 0x3c01 and 0x3c02. */
    double trap_f16 = 1.0 + ldexp(1.0, -10) + ldexp(1.0, -11) - ldexp(1.0, -30);
    CHECK(pm_f64_to_f16(trap_f16) == 0x3c01u);
    CHECK(pm_f64_to_f16(1.0 + ldexp(1.0, -10) + ldexp(1.0, -11)) == 0x3c02u);
    CHECK(pm_f64_to_f16(1.0 + ldexp(1.0, -11)) == 0x3c00u);

    /* Q8_0 single-rounding quantize -> dequantize error bound. */
    double row[64];
    for (int i = 0; i < 64; i++) row[i] = sin((double)i * 0.37) * 0.85;
    uint8_t q8[68];
    float dec[64];
    pm_quantize_row_q8_0_f64(row, q8, 64);
    CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q8_0, q8, dec, 64) == 0);
    double max_err = 0.0;
    for (int i = 0; i < 64; i++) {
        double e = fabs((double)dec[i] - row[i]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 0.005);
    return 0;
}

/* ---- Test 2: Synthetic GGUF v3 + PEFT Safetensors LoRA protected merge + refusals ---- */

static int test_gguf_protected_merge(const char *tmp_dir) {
    char base_path[512], lora_dir[512], lora_file[512], cfg_file[512];
    char out_q8[512], out_bf16[512], manifest_q8[512];
    snprintf(base_path, sizeof(base_path), "%s/base.gguf", tmp_dir);
    snprintf(lora_dir, sizeof(lora_dir), "%s/peft_lora", tmp_dir);
    mkdir(lora_dir, 0755);
    snprintf(lora_file, sizeof(lora_file), "%s/adapter_model.safetensors", lora_dir);
    snprintf(cfg_file, sizeof(cfg_file), "%s/adapter_config.json", lora_dir);
    snprintf(out_q8, sizeof(out_q8), "%s/merged_q8.gguf", tmp_dir);
    snprintf(out_bf16, sizeof(out_bf16), "%s/merged_bf16.gguf", tmp_dir);
    snprintf(manifest_q8, sizeof(manifest_q8), "%s/merge_manifest.json", tmp_dir);

    CHECK(write_syn_qwen4_gguf(base_path) == 0);

    /* Write PEFT adapter_config.json with r=4, lora_alpha=8.0 -> peft_scale = 2.0 */
    {
        FILE *fp = fopen(cfg_file, "wb");
        CHECK(fp != NULL);
        fprintf(fp, "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8.0}\n");
        fclose(fp);
    }

    const int r = 4;
    float *a0 = (float *)malloc((size_t)(r * 256) * 4);
    float *b0 = (float *)malloc((size_t)(512 * r) * 4);
    float *a1 = (float *)malloc((size_t)(r * 256) * 4);
    float *b1 = (float *)malloc((size_t)(256 * r) * 4);
    float *aq = (float *)malloc((size_t)(r * 256) * 4);
    float *bq = (float *)malloc((size_t)(512 * r) * 4);
    float *ak = (float *)malloc((size_t)(r * 256) * 4);
    float *bk = (float *)malloc((size_t)(128 * r) * 4);
    float *av = (float *)malloc((size_t)(r * 256) * 4);
    float *bv = (float *)malloc((size_t)(128 * r) * 4);
    float *ao = (float *)malloc((size_t)(r * 256) * 4);
    float *bo = (float *)malloc((size_t)(256 * r) * 4);

    fill_lora_ab(a0, b0, 512, 256, r, 11, 0.08f);
    fill_lora_ab(a1, b1, 256, 256, r, 22, 0.08f);
    fill_lora_ab(aq, bq, 512, 256, r, 33, 0.08f);
    fill_lora_ab(ak, bk, 128, 256, r, 44, 0.08f);
    fill_lora_ab(av, bv, 128, 256, r, 55, 0.08f);
    fill_lora_ab(ao, bo, 256, 256, r, 66, 0.08f);

    TStEntry le[12] = {
        {"base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", "F32", 2, {r, 256, 0, 0}, a0, (size_t)(r * 256) * 4},
        {"base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", "F32", 2, {512, r, 0, 0}, b0, (size_t)(512 * r) * 4},
        {"base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.weight",    "F32", 2, {r, 256, 0, 0}, a1, (size_t)(r * 256) * 4},
        {"base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_B.weight",    "F32", 2, {256, r, 0, 0}, b1, (size_t)(256 * r) * 4},
        {"base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_A.weight",        "F32", 2, {r, 256, 0, 0}, aq, (size_t)(r * 256) * 4},
        {"base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_B.weight",        "F32", 2, {512, r, 0, 0}, bq, (size_t)(512 * r) * 4},
        {"base_model.model.model.language_model.layers.1.self_attn.k_proj.lora_A.weight",        "F32", 2, {r, 256, 0, 0}, ak, (size_t)(r * 256) * 4},
        {"base_model.model.model.language_model.layers.1.self_attn.k_proj.lora_B.weight",        "F32", 2, {128, r, 0, 0}, bk, (size_t)(128 * r) * 4},
        {"base_model.model.model.language_model.layers.1.self_attn.v_proj.lora_A.weight",        "F32", 2, {r, 256, 0, 0}, av, (size_t)(r * 256) * 4},
        {"base_model.model.model.language_model.layers.1.self_attn.v_proj.lora_B.weight",        "F32", 2, {128, r, 0, 0}, bv, (size_t)(128 * r) * 4},
        {"base_model.model.model.language_model.layers.1.self_attn.o_proj.lora_A.weight",        "F32", 2, {r, 256, 0, 0}, ao, (size_t)(r * 256) * 4},
        {"base_model.model.model.language_model.layers.1.self_attn.o_proj.lora_B.weight",        "F32", 2, {256, r, 0, 0}, bo, (size_t)(256 * r) * 4},
    };
    CHECK(write_safetensors(lora_file, NULL, le, 12) == 0);

    /* Merge with --protect-edited -> Q8_0 and mult=1.5 (total scale = 1.5 * 2.0 = 3.0). */
    PmMergeOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.base_path = base_path;
    opts.lora_path = lora_dir;
    opts.output_path = out_q8;
    opts.manifest_path = manifest_q8;
    opts.mult = 1.5;
    opts.max_rel_delta = 0.05;
    opts.edited_dtype = QWEN4_GGML_Q8_0;
    opts.protect_edited = 1;
    opts.threads = 2;
    opts.verbose = 0;

    PmMergeSummary sum;
    char err[512] = {0};
    if (pm_merge_gguf(&opts, &sum, err, sizeof(err)) != 0) {
        fprintf(stderr, "pm_merge_gguf failed: %s\n", err);
        return 1;
    }
    CHECK(sum.n_edited == 6);
    CHECK(sum.n_untouched == sum.n_total - 6);
    CHECK(sum.n_untouched_hashed == sum.n_untouched);
    CHECK(sum.untouched_all_identical == 1);
    CHECK(sum.max_rel_delta_fp64 > 0.001 && sum.max_rel_delta_fp64 < 0.05);

    /* Open BOTH base and merged GGUF with qwen4_gguf_open and verify every invariant! */
    Qwen4GGUF gb, gm;
    Qwen4OpenOpts oo;
    memset(&oo, 0, sizeof(oo));
    oo.repack_lm_head = -1;
    oo.path = base_path; CHECK(qwen4_gguf_open_ex(&oo, &gb, err, sizeof(err)) == QWEN4_ADMIT_OK);
    oo.path = out_q8;    CHECK(qwen4_gguf_open_ex(&oo, &gm, err, sizeof(err)) == QWEN4_ADMIT_OK);

    /* 1. All 6 edited attention tensors promoted Q4_K -> Q8_0! */
    CHECK(gb.layers[0].attn_qkv_gate.type == QWEN4_GGML_Q4_K && gm.layers[0].attn_qkv_gate.type == QWEN4_GGML_Q8_0);
    CHECK(gb.layers[0].ssm_out.type == QWEN4_GGML_Q4_K && gm.layers[0].ssm_out.type == QWEN4_GGML_Q8_0);
    CHECK(gb.layers[1].attn_q.type == QWEN4_GGML_Q4_K && gm.layers[1].attn_q.type == QWEN4_GGML_Q8_0);
    CHECK(gb.layers[1].attn_k.type == QWEN4_GGML_Q4_K && gm.layers[1].attn_k.type == QWEN4_GGML_Q8_0);
    CHECK(gb.layers[1].attn_v.type == QWEN4_GGML_Q4_K && gm.layers[1].attn_v.type == QWEN4_GGML_Q8_0);
    CHECK(gb.layers[1].attn_output.type == QWEN4_GGML_Q4_K && gm.layers[1].attn_output.type == QWEN4_GGML_Q8_0);

    /* 2. Exact fp64 math check on blk.1.attn_q.weight AND fused blk.0.attn_qkv_gate.weight (including zero-delta gate rows)! */
    const double eff_scale = 3.0;
    float w_base[256], w_merg[256];
    double max_q_err = 0.0;
    for (int row = 0; row < 256; row++) {
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q4_K, gb.layers[1].attn_q.data + (uint64_t)row * qwen4_type_row_bytes(QWEN4_GGML_Q4_K, 256), w_base, 256) == 0);
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q8_0, gm.layers[1].attn_q.data + (uint64_t)row * qwen4_type_row_bytes(QWEN4_GGML_Q8_0, 256), w_merg, 256) == 0);
        for (int col = 0; col < 256; col++) {
            double want = (double)w_base[col];
            for (int k = 0; k < r; k++) want += eff_scale * (double)bq[row * r + k] * (double)aq[k * 256 + col];
            double e = fabs((double)w_merg[col] - want);
            if (e > max_q_err) max_q_err = e;
        }
    }
    CHECK(max_q_err < 0.006);

    /* Verify fused gate rows [512..767] in blk.0.attn_qkv_gate.weight received ZERO LoRA delta! */
    double max_gate_err = 0.0;
    for (int row = 512; row < 768; row++) {
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q4_K, gb.layers[0].attn_qkv_gate.data + (uint64_t)row * qwen4_type_row_bytes(QWEN4_GGML_Q4_K, 256), w_base, 256) == 0);
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q8_0, gm.layers[0].attn_qkv_gate.data + (uint64_t)row * qwen4_type_row_bytes(QWEN4_GGML_Q8_0, 256), w_merg, 256) == 0);
        for (int col = 0; col < 256; col++) {
            double e = fabs((double)w_merg[col] - (double)w_base[col]);
            if (e > max_gate_err) max_gate_err = e;
        }
    }
    CHECK(max_gate_err < 0.006);

    /* 3. Every untouched tensor (MoE experts, routers, shared experts, embeddings, LM head, HC mixers) is 100% BYTE-IDENTICAL! */
    const Qwen4Tensor *ub[] = {
        &gb.tok_embd, &gb.output, &gb.output_hc_norm, &gb.output_hc_down, &gb.output_hc_up,
        &gb.layers[0].ffn_gate_inp, &gb.layers[0].ffn_gate_exps, &gb.layers[0].ffn_up_exps, &gb.layers[0].ffn_down_exps,
        &gb.layers[0].ffn_gate_shexp, &gb.layers[0].ffn_up_shexp, &gb.layers[0].ffn_down_shexp,
        &gb.layers[1].ffn_gate_inp, &gb.layers[1].ffn_gate_exps, &gb.layers[1].ffn_up_exps, &gb.layers[1].ffn_down_exps,
        &gb.layers[1].ffn_gate_shexp, &gb.layers[1].ffn_up_shexp, &gb.layers[1].ffn_down_shexp,
        &gb.layers[1].indexer_q_proj, &gb.layers[1].indexer_k_proj
    };
    const Qwen4Tensor *um[] = {
        &gm.tok_embd, &gm.output, &gm.output_hc_norm, &gm.output_hc_down, &gm.output_hc_up,
        &gm.layers[0].ffn_gate_inp, &gm.layers[0].ffn_gate_exps, &gm.layers[0].ffn_up_exps, &gm.layers[0].ffn_down_exps,
        &gm.layers[0].ffn_gate_shexp, &gm.layers[0].ffn_up_shexp, &gm.layers[0].ffn_down_shexp,
        &gm.layers[1].ffn_gate_inp, &gm.layers[1].ffn_gate_exps, &gm.layers[1].ffn_up_exps, &gm.layers[1].ffn_down_exps,
        &gm.layers[1].ffn_gate_shexp, &gm.layers[1].ffn_up_shexp, &gm.layers[1].ffn_down_shexp,
        &gm.layers[1].indexer_q_proj, &gm.layers[1].indexer_k_proj
    };
    for (size_t i = 0; i < sizeof(ub) / sizeof(ub[0]); i++) {
        CHECK(ub[i]->type == um[i]->type);
        CHECK(ub[i]->nbytes == um[i]->nbytes);
        CHECK(memcmp(ub[i]->data, um[i]->data, (size_t)ub[i]->nbytes) == 0);
    }

    /* 4. Verify merge_manifest.json exists and contains untouched_all_byte_identical & exact edited count. */
    {
        FILE *mfp = fopen(manifest_q8, "rb");
        CHECK(mfp != NULL);
        fseek(mfp, 0, SEEK_END);
        long sz = ftell(mfp);
        fseek(mfp, 0, SEEK_SET);
        char *mbuf = (char *)calloc((size_t)sz + 1, 1);
        CHECK(fread(mbuf, 1, (size_t)sz, mfp) == (size_t)sz);
        fclose(mfp);
        CHECK(strstr(mbuf, "\"n_edited\": 6") != NULL);
        CHECK(strstr(mbuf, "\"untouched_all_byte_identical\": true") != NULL);
        CHECK(strstr(mbuf, "\"new_type\": \"Q8_0\"") != NULL);
        free(mbuf);
    }
    qwen4_gguf_close(&gm);

    /* 5. Test BF16 promotion too! */
    opts.output_path = out_bf16;
    opts.manifest_path = NULL;
    opts.edited_dtype = QWEN4_GGML_BF16;
    CHECK(pm_merge_gguf(&opts, &sum, err, sizeof(err)) == 0);
    oo.path = out_bf16;
    CHECK(qwen4_gguf_open_ex(&oo, &gm, err, sizeof(err)) == QWEN4_ADMIT_OK);
    CHECK(gm.layers[1].attn_q.type == QWEN4_GGML_BF16);
    for (int row = 0; row < 16; row++) {
        CHECK(qwen4_dequant_row_f32(QWEN4_GGML_Q4_K, gb.layers[1].attn_q.data + (uint64_t)row * qwen4_type_row_bytes(QWEN4_GGML_Q4_K, 256), w_base, 256) == 0);
        const uint8_t *bf_row = gm.layers[1].attn_q.data + (uint64_t)row * 512u;
        for (int col = 0; col < 256; col++) {
            double want = (double)w_base[col];
            for (int k = 0; k < r; k++) want += eff_scale * (double)bq[row * r + k] * (double)aq[k * 256 + col];
            uint16_t got_bits = pm_rd_u16(bf_row + col * 2);
            CHECK(got_bits == pm_f64_to_bf16(want)); /* BIT-EXACT single-rounding fp64 -> BF16! */
        }
    }
    qwen4_gguf_close(&gm);
    qwen4_gguf_close(&gb);

    /* 6. Negative #authority refusal tests:
          (a) LoRA targeting attention gate `in_proj_z` (non-zero gate rows in blk.0.attn_qkv_gate.weight) -> REFUSED!
          (b) LoRA targeting 3D MoE experts `ffn_gate_exps` -> REFUSED!
          (c) LoRA exceeding `--max-rel-delta` -> REFUSED! */
    char bad_gate_lora[512];
    snprintf(bad_gate_lora, sizeof(bad_gate_lora), "%s/bad_gate.safetensors", tmp_dir);
    TStEntry bad_g[2] = {
        {"base_model.model.model.language_model.layers.0.linear_attn.in_proj_z.lora_A.weight", "F32", 2, {r, 256, 0, 0}, a1, (size_t)(r * 256) * 4},
        {"base_model.model.model.language_model.layers.0.linear_attn.in_proj_z.lora_B.weight", "F32", 2, {256, r, 0, 0}, b1, (size_t)(256 * r) * 4}
    };
    CHECK(write_safetensors(bad_gate_lora, NULL, bad_g, 2) == 0);
    opts.lora_path = bad_gate_lora;
    opts.dry_run = 1;
    CHECK(pm_merge_gguf(&opts, &sum, err, sizeof(err)) != 0);
    CHECK(strstr(err, "gate row") != NULL || strstr(err, "rejected") != NULL);

    char bad_exp_lora[512];
    snprintf(bad_exp_lora, sizeof(bad_exp_lora), "%s/bad_exp.safetensors", tmp_dir);
    float *ea = (float *)calloc((size_t)(4 * r * 256), 4);
    float *eb = (float *)calloc((size_t)(4 * 256 * r), 4);
    ea[0] = 0.1f; eb[0] = 0.1f;
    TStEntry bad_e[2] = {
        {"base_model.model.model.language_model.layers.0.mlp.experts.gate_proj.lora_A.weight", "F32", 3, {4, r, 256, 0}, ea, (size_t)(4 * r * 256) * 4},
        {"base_model.model.model.language_model.layers.0.mlp.experts.gate_proj.lora_B.weight", "F32", 3, {4, 256, r, 0}, eb, (size_t)(4 * 256 * r) * 4}
    };
    CHECK(write_safetensors(bad_exp_lora, NULL, bad_e, 2) == 0);
    opts.lora_path = bad_exp_lora;
    CHECK(pm_merge_gguf(&opts, &sum, err, sizeof(err)) != 0);
    CHECK(strstr(err, "rejected") != NULL);
    free(ea); free(eb);

    /* Delta limit refusal. */
    opts.lora_path = lora_dir;
    opts.max_rel_delta = 0.0001;
    CHECK(pm_merge_gguf(&opts, &sum, err, sizeof(err)) != 0);
    CHECK(strstr(err, "delta guard") != NULL);

    free(a0); free(b0); free(a1); free(b1);
    free(aq); free(bq); free(ak); free(bk);
    free(av); free(bv); free(ao); free(bo);
    return 0;
}

/* ---- Test 3: Safetensors --onto fp64 single-rounding + stored_order + differential scanner ---- */

static int test_safetensors_onto_and_diff(const char *tmp_dir) {
    char st_base[512], st_lora[512], st_out[512], st_link[512], st_man[512];
    snprintf(st_base, sizeof(st_base), "%s/st_base.safetensors", tmp_dir);
    snprintf(st_lora, sizeof(st_lora), "%s/st_lora.safetensors", tmp_dir);
    snprintf(st_out,  sizeof(st_out),  "%s/st_out.safetensors",  tmp_dir);
    snprintf(st_link, sizeof(st_link), "%s/st_link.safetensors", tmp_dir);
    snprintf(st_man,  sizeof(st_man),  "%s/st_manifest.json",    tmp_dir);

    /* Deliberate non-alphabetical stored_order: router -> q_proj (BF16) -> expert (F8_E4M3) */
    float router[4 * 16];
    uint16_t q_bf16[32 * 16];
    uint8_t exp_fp8[16 * 16];
    for (int i = 0; i < 64; i++) router[i] = 0.125f * (float)(i - 32);
    for (int i = 0; i < 512; i++) q_bf16[i] = pm_f64_to_bf16(((double)(i % 37) - 18.0) * 0.02);
    for (int i = 0; i < 256; i++) exp_fp8[i] = (uint8_t)((i * 29u + 7u) & 0xffu);

    TStEntry be[3] = {
        {"model.language_model.layers.1.mlp.gate.weight",            "F32",     2, {4, 16, 0, 0},  router,  sizeof(router)},
        {"model.language_model.layers.1.self_attn.q_proj.weight",    "BF16",    2, {32, 16, 0, 0}, q_bf16,  sizeof(q_bf16)},
        {"model.language_model.layers.1.mlp.experts.0.down_proj.weight", "F8_E4M3", 2, {16, 16, 0, 0}, exp_fp8, sizeof(exp_fp8)}
    };
    CHECK(write_safetensors(st_base, "{\"format\":\"pt\"}", be, 3) == 0);

    float la[2 * 16], lb[32 * 2];
    fill_lora_ab(la, lb, 32, 16, 2, 99, 0.05f);
    TStEntry le[2] = {
        {"base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_A.weight", "F32", 2, {2, 16, 0, 0}, la, sizeof(la)},
        {"base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_B.weight", "F32", 2, {32, 2, 0, 0}, lb, sizeof(lb)}
    };
    CHECK(write_safetensors(st_lora, NULL, le, 2) == 0);

    PmMergeOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.base_path = st_base;
    opts.lora_path = st_lora;
    opts.output_path = st_out;
    opts.manifest_path = st_man;
    opts.mult = 1.25;
    opts.max_rel_delta = 0.05;
    opts.protect_edited = 1;

    PmMergeSummary sum;
    char err[512] = {0};
    CHECK(pm_merge_safetensors(&opts, &sum, err, sizeof(err)) == 0);
    CHECK(sum.n_total == 3 && sum.n_edited == 1 && sum.n_untouched == 2 && sum.untouched_all_identical == 1);

    /* Verify stored_order, bit-exact single-rounding fp64->BF16 on q_proj, and byte-identical router & FP8 expert! */
    PmStFile sf_out;
    CHECK(pm_st_open(st_out, &sf_out, err, sizeof(err)) == 0);
    CHECK(sf_out.n_tensors == 3);
    CHECK(strcmp(sf_out.tensors[0].name, "model.language_model.layers.1.mlp.gate.weight") == 0);
    CHECK(strcmp(sf_out.tensors[1].name, "model.language_model.layers.1.self_attn.q_proj.weight") == 0);
    CHECK(strcmp(sf_out.tensors[2].name, "model.language_model.layers.1.mlp.experts.0.down_proj.weight") == 0);

    CHECK(memcmp(sf_out.map + sf_out.data_base + sf_out.tensors[0].off0, router, sizeof(router)) == 0);
    CHECK(memcmp(sf_out.map + sf_out.data_base + sf_out.tensors[2].off0, exp_fp8, sizeof(exp_fp8)) == 0);

    const uint8_t *q_out = sf_out.map + sf_out.data_base + sf_out.tensors[1].off0;
    for (int r = 0; r < 32; r++) {
        for (int c = 0; c < 16; c++) {
            double want = pm_bf16_to_f64(q_bf16[r * 16 + c]);
            for (int k = 0; k < 2; k++) want += 1.25 * (double)lb[r * 2 + k] * (double)la[k * 16 + c];
            uint16_t got = pm_rd_u16(q_out + (size_t)(r * 16 + c) * 2u);
            CHECK(got == pm_f64_to_bf16(want));
        }
    }
    pm_st_close(&sf_out);

    /* Differential base scanner:
       (1) hardlink -> inode short-circuit (0 changed)
       (2) base vs merged -> 1 changed (only q_proj, router excluded) */
    unlink(st_link);
    CHECK(link(st_base, st_link) == 0);
    int n_ch = -1, sc = -1;
    CHECK(pm_diff_safetensors_files(st_link, st_base, 1, &n_ch, &sc, NULL, err, sizeof(err)) == 0);
    CHECK(sc == 1 && n_ch == 0);
    CHECK(pm_diff_safetensors_files(st_out, st_base, 1, &n_ch, &sc, NULL, err, sizeof(err)) == 0);
    CHECK(sc == 0 && n_ch == 1);

    /* Negative Safetensors surgical refusal: non-float FP8 expert tensor MUST be refused. */
    char st_bad_lora[512];
    snprintf(st_bad_lora, sizeof(st_bad_lora), "%s/st_bad_lora.safetensors", tmp_dir);
    float ea[2 * 16], eb[16 * 2];
    fill_lora_ab(ea, eb, 16, 16, 2, 123, 0.05f);
    TStEntry bad_le[2] = {
        {"base_model.model.model.language_model.layers.1.mlp.experts.0.down_proj.lora_A.weight", "F32", 2, {2, 16, 0, 0}, ea, sizeof(ea)},
        {"base_model.model.model.language_model.layers.1.mlp.experts.0.down_proj.lora_B.weight", "F32", 2, {16, 2, 0, 0}, eb, sizeof(eb)}
    };
    CHECK(write_safetensors(st_bad_lora, NULL, bad_le, 2) == 0);
    opts.lora_path = st_bad_lora;
    opts.dry_run = 1;
    CHECK(pm_merge_safetensors(&opts, &sum, err, sizeof(err)) != 0);
    CHECK(strstr(err, "non-float") != NULL || strstr(err, "rejected") != NULL);
    return 0;
}

int main(void) {
    char tmp_tmpl[] = "/tmp/psionic-lora-merge-test-XXXXXX";
    char *tmp_dir = mkdtemp(tmp_tmpl);
    CHECK(tmp_dir != NULL);

    if (test_fp64_rounding_and_sha256() != 0) return 1;
    if (test_gguf_protected_merge(tmp_dir) != 0) return 1;
    if (test_safetensors_onto_and_diff(tmp_dir) != 0) return 1;

    printf("psionic_lora_merge_test: ALL PASS (fp64 single-rounding, SHA-256, GGUF v3 Q8_0/BF16 protected merge, surgical refusals, Safetensors --onto + diff scanner)\n");
    return 0;
}
