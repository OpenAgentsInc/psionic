// Firm reason: 5 (thin POSIX/Win32 safetensors span parser around #authority inkling_dflash_admit_config; holds no policy logic)
/* Psionic Inkling RC-10D (psionic#1259): 5-Tap Parallel DFlash (B = 8..16, K = 7..15) Checkpoint Loader. */
#ifndef PSIONIC_INKLING_DFLASH_H
#define PSIONIC_INKLING_DFLASH_H

#include "inkling-engine.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INK_DFLASH_MAX_LAYERS 5
#define INK_DFLASH_MAX_BLOCK  16
#define INK_DFLASH_TOPK_CANDS 32

typedef struct {
    int64_t off;
    int64_t bytes;
    int     dtype; /* 0 = BF16, 1 = F8_E4M3 */
} InkDFlashSpan;

typedef struct {
    InkDFlashSpan dflare_norm;
    InkDFlashSpan input_ln;
    InkDFlashSpan post_attn_ln;
    InkDFlashSpan q_norm;
    InkDFlashSpan k_norm;
    InkDFlashSpan k_norm_ctx;
    InkDFlashSpan q_proj;
    InkDFlashSpan k_proj;
    InkDFlashSpan v_proj;
    InkDFlashSpan k_proj_ctx;
    InkDFlashSpan v_proj_ctx;
    InkDFlashSpan o_proj;
    InkDFlashSpan gate_proj;
    InkDFlashSpan up_proj;
    InkDFlashSpan down_proj;
} InkDFlashLayerSpans;

typedef struct {
    int      hidden_size;
    int      num_layers;
    int      intermediate_size;
    int      num_q_heads;
    int      num_kv_heads;
    int      head_dim;
    int      block_size;
    int      sliding_window;
    int      has_refiner;
    int      has_tap_mix;
    int      tok_cb_rows;
    float    rms_norm_eps;
    float    rope_theta;
    int32_t  target_tap_slots[5];

    InkDFlashSpan       fc_weight;
    InkDFlashSpan       tap_mix;
    InkDFlashSpan       hidden_norm;
    InkDFlashSpan       slot_mask_embed;
    InkDFlashSpan       norm_weight;
    InkDFlashLayerSpans layers[INK_DFLASH_MAX_LAYERS];

    InkDFlashSpan       ref_ctx_norm;
    InkDFlashSpan       ref_rnn_w;
    InkDFlashSpan       ref_rnn_b;
    InkDFlashSpan       ref_hid_w;
    InkDFlashSpan       ref_hid_b;
    InkDFlashSpan       ref_tok_proj;
    InkDFlashSpan       ref_tok_cb;
} InkDFlashParsed;

static inline int ink_df_seek(FILE *f, int64_t off) {
#ifdef _WIN32
    return _fseeki64(f, off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

static inline int ink_df_meta_int(const char *hdr, const char *key, int def_val) {
    char pat[96];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(hdr, pat);
    if (!p) return def_val;
    const char *col = strchr(p + strlen(pat), ':');
    if (!col) return def_val;
    col++;
    while (*col == ' ' || *col == '\t' || *col == '"') col++;
    char *end = NULL;
    long v = strtol(col, &end, 10);
    return (end && end != col) ? (int)v : def_val;
}

static inline float ink_df_meta_f32(const char *hdr, const char *key, float def_val) {
    char pat[96];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(hdr, pat);
    if (!p) return def_val;
    const char *col = strchr(p + strlen(pat), ':');
    if (!col) return def_val;
    col++;
    while (*col == ' ' || *col == '\t' || *col == '"') col++;
    char *end = NULL;
    float v = strtof(col, &end);
    return (end && end != col) ? v : def_val;
}
static inline int ink_df_find_span(const char *hdr, int64_t data_start, size_t fsize,
                                   const char *name, int64_t want_bytes, int allow_fp8,
                                   InkDFlashSpan *out) {
    char pat[128];
    snprintf(pat, sizeof pat, "\"%s\"", name);
    const char *p = strstr(hdr, pat);
    if (!p) return 1;
    const char *brc = strchr(p + strlen(pat), '{');
    const char *end_brc = brc ? strchr(brc, '}') : NULL;
    if (!brc || !end_brc) return 1;
    int dtype = 0;
    const char *dt = strstr(brc, "\"dtype\"");
    if (dt && dt < end_brc) {
        if (strstr(dt, "\"F8_E4M3\"") && strstr(dt, "\"F8_E4M3\"") < end_brc) dtype = 1;
        else if (!strstr(dt, "\"BF16\"") || strstr(dt, "\"BF16\"") >= end_brc) return 1;
    }
    if (dtype == 1 && !allow_fp8) return 1;
    const char *doff = strstr(brc, "\"data_offsets\"");
    if (!doff || doff >= end_brc) return 1;
    const char *lb = strchr(doff, '[');
    if (!lb || lb >= end_brc) return 1;
    char *e1 = NULL, *e2 = NULL;
    long long s0 = strtoll(lb + 1, &e1, 10);
    if (!e1 || *e1 != ',') return 1;
    long long s1 = strtoll(e1 + 1, &e2, 10);
    if (!e2 || s0 < 0 || s1 < s0) return 1;
    int64_t nbytes = (int64_t)(s1 - s0);
    int64_t expect = (dtype == 1 && want_bytes > 0) ? (want_bytes / 2) : want_bytes;
    if (want_bytes > 0 && nbytes != expect) return 1;
    if ((uint64_t)(data_start + s1) > (uint64_t)fsize) return 1;
    out->off = data_start + (int64_t)s0;
    out->bytes = nbytes;
    out->dtype = dtype;
    return 0;
}

static inline int ink_dflash_resolve_path(const char *gguf_path, const char *explicit_path,
                                          char *out_path, size_t out_cap) {
    const char *en = getenv("INK_DFLASH");
    if (en && en[0] == '0') return 0;
    const char *cand = (explicit_path && explicit_path[0]) ? explicit_path : getenv("INK_DFLASH_PATH");
    if (cand && cand[0]) {
        FILE *tf = fopen(cand, "rb");
        if (tf) { fclose(tf); snprintf(out_path, out_cap, "%s", cand); return 1; }
        char sub[1088];
        if (strlen(cand) < 1000) {
            int n = snprintf(sub, sizeof sub, "%s/model.safetensors", cand);
            tf = (n > 0 && (size_t)n < out_cap) ? fopen(sub, "rb") : NULL;
            if (tf) { fclose(tf); memcpy(out_path, sub, (size_t)n + 1); return 1; }
        }
        return 0;
    }
    if (!gguf_path || !gguf_path[0]) return 0;
    const char *sl1 = strrchr(gguf_path, '/');
    const char *sl2 = strrchr(gguf_path, '\\');
    const char *sl = (sl1 && sl2) ? (sl1 > sl2 ? sl1 : sl2) : (sl1 ? sl1 : sl2);
    char dir[768] = ".";
    if (sl) {
        size_t dl = (size_t)(sl - gguf_path);
        if (dl == 0 || dl >= sizeof dir) return 0;
        memcpy(dir, gguf_path, dl);
        dir[dl] = '\0';
    }
    static const char *const rels[4] = {
        "Inkling-2-Mini-DFlash-B16.safetensors",
        "dflash.safetensors",
        "dflash/model.safetensors",
        "inkling-dflash/model.safetensors"
    };
    for (int i = 0; i < 4; i++) {
        snprintf(out_path, out_cap, "%s/%s", dir, rels[i]);
        FILE *tf = fopen(out_path, "rb");
        if (tf) { fclose(tf); return 1; }
    }
    return 0;
}
static inline int ink_dflash_parse_safetensors(FILE *f, InkDFlashParsed *out) {
    memset(out, 0, sizeof(*out));
    if (ink_df_seek(f, 0) != 0) return 1;
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    int64_t fs64 = _ftelli64(f);
#else
    fseeko(f, 0, SEEK_END);
    int64_t fs64 = (int64_t)ftello(f);
#endif
    if (fs64 < 64) return 1;
    size_t fsize = (size_t)fs64;
    if (ink_df_seek(f, 0) != 0) return 1;
    uint64_t hdr_len = 0;
    if (fread(&hdr_len, 1, 8, f) != 8 || hdr_len == 0 || hdr_len > (2ULL << 20) || 8 + hdr_len >= fsize) return 1;
    int64_t data_start = (int64_t)(8 + hdr_len);
    char *hdr = (char *)malloc((size_t)hdr_len + 1);
    if (!hdr) return 1;
    if (fread(hdr, 1, (size_t)hdr_len, f) != (size_t)hdr_len) { free(hdr); return 1; }
    hdr[hdr_len] = '\0';

    int d = ink_df_meta_int(hdr, "hidden_size", 2304);
    int nl = ink_df_meta_int(hdr, "num_layers", 4);
    int inter = ink_df_meta_int(hdr, "intermediate_size", 3072);
    out->hidden_size = d;
    out->num_layers = nl;
    out->intermediate_size = inter;
    out->num_q_heads = ink_df_meta_int(hdr, "num_q_heads", 24);
    out->num_kv_heads = ink_df_meta_int(hdr, "num_kv_heads", 8);
    out->head_dim = ink_df_meta_int(hdr, "head_dim", 128);
    out->block_size = ink_df_meta_int(hdr, "block_size", 16);
    out->sliding_window = ink_df_meta_int(hdr, "sliding_window", 1024);
    out->rms_norm_eps = ink_df_meta_f32(hdr, "rms_norm_eps", 1e-6f);
    out->rope_theta = ink_df_meta_f32(hdr, "rope_theta", 1000000.0f);
    out->target_tap_slots[0] = ink_df_meta_int(hdr, "tap_slot_0", 5);
    out->target_tap_slots[1] = ink_df_meta_int(hdr, "tap_slot_1", 17);
    out->target_tap_slots[2] = ink_df_meta_int(hdr, "tap_slot_2", 29);
    out->target_tap_slots[3] = ink_df_meta_int(hdr, "tap_slot_3", 41);
    out->target_tap_slots[4] = ink_df_meta_int(hdr, "tap_slot_4", 47);

    if (nl < 4 || nl > INK_DFLASH_MAX_LAYERS) { free(hdr); return 1; }
    int err = 0;
    err |= ink_df_find_span(hdr, data_start, fsize, "fc.weight", (int64_t)d * 5 * d * 2, 0, &out->fc_weight);
    err |= ink_df_find_span(hdr, data_start, fsize, "hidden_norm.weight", (int64_t)d * 2, 0, &out->hidden_norm);
    err |= ink_df_find_span(hdr, data_start, fsize, "slot_mask_embed.weight", 16LL * d * 2, 0, &out->slot_mask_embed);
    err |= ink_df_find_span(hdr, data_start, fsize, "norm.weight", (int64_t)d * 2, 0, &out->norm_weight);

    for (int i = 0; i < nl; i++) {
        char nb[96];
        InkDFlashLayerSpans *L = &out->layers[i];
        snprintf(nb, sizeof nb, "layers.%d.input_layernorm.weight", i);
        err |= ink_df_find_span(hdr, data_start, fsize, nb, (int64_t)d * 2, 0, &L->input_ln);
        snprintf(nb, sizeof nb, "layers.%d.post_attention_layernorm.weight", i);
        err |= ink_df_find_span(hdr, data_start, fsize, nb, (int64_t)d * 2, 0, &L->post_attn_ln);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.q_norm.weight", i);
        err |= ink_df_find_span(hdr, data_start, fsize, nb, 128 * 2, 0, &L->q_norm);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.k_norm.weight", i);
        err |= ink_df_find_span(hdr, data_start, fsize, nb, 128 * 2, 0, &L->k_norm);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.k_norm_ctx.weight", i);
        err |= ink_df_find_span(hdr, data_start, fsize, nb, 128 * 2, 0, &L->k_norm_ctx);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.q_proj.weight", i);
        err |= ink_df_find_span(hdr, data_start, fsize, nb, 3072LL * d * 2, 0, &L->q_proj);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.k_proj.weight", i);
        err |= ink_df_find_span(hdr, data_start, fsize, nb, 1024LL * d * 2, 0, &L->k_proj);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.v_proj.weight", i);
        err |= ink_df_find_span(hdr, data_start, fsize, nb, 1024LL * d * 2, 0, &L->v_proj);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.k_proj_ctx.weight", i);
        err |= ink_df_find_span(hdr, data_start, fsize, nb, 1024LL * d * 2, 0, &L->k_proj_ctx);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.v_proj_ctx.weight", i);
        err |= ink_df_find_span(hdr, data_start, fsize, nb, 1024LL * d * 2, 0, &L->v_proj_ctx);
        snprintf(nb, sizeof nb, "layers.%d.self_attn.o_proj.weight", i);
        err |= ink_df_find_span(hdr, data_start, fsize, nb, (int64_t)d * 3072 * 2, 0, &L->o_proj);
        snprintf(nb, sizeof nb, "layers.%d.mlp.gate_proj.weight", i);
        err |= ink_df_find_span(hdr, data_start, fsize, nb, (int64_t)inter * d * 2, 0, &L->gate_proj);
        snprintf(nb, sizeof nb, "layers.%d.mlp.up_proj.weight", i);
        err |= ink_df_find_span(hdr, data_start, fsize, nb, (int64_t)inter * d * 2, 0, &L->up_proj);
        snprintf(nb, sizeof nb, "layers.%d.mlp.down_proj.weight", i);
        err |= ink_df_find_span(hdr, data_start, fsize, nb, (int64_t)d * inter * 2, 0, &L->down_proj);
    }

    if (ink_df_find_span(hdr, data_start, fsize, "tap_mix.weight", (int64_t)(nl + 1) * 4 * 2, 0, &out->tap_mix) == 0) {
        int m_ok = 1;
        for (int i = 0; i < nl; i++) {
            char nb[96];
            snprintf(nb, sizeof nb, "layers.%d.dflare_norm.weight", i);
            if (ink_df_find_span(hdr, data_start, fsize, nb, (int64_t)d * 2, 0, &out->layers[i].dflare_norm) != 0) m_ok = 0;
        }
        if (m_ok) out->has_tap_mix = 1;
    }
    if (ink_df_find_span(hdr, data_start, fsize, "refiner.ctx_norm.weight", (int64_t)d * 2, 0, &out->ref_ctx_norm) == 0 &&
        ink_df_find_span(hdr, data_start, fsize, "refiner.rnn_proj.weight", 768LL * (2 * d) * 2 + 768LL * 512 * 2, 0, &out->ref_rnn_w) == 0 &&
        ink_df_find_span(hdr, data_start, fsize, "refiner.rnn_proj.bias", 768 * 2, 0, &out->ref_rnn_b) == 0 &&
        ink_df_find_span(hdr, data_start, fsize, "refiner.hidden_out.weight", (int64_t)d * 256 * 2, 0, &out->ref_hid_w) == 0 &&
        ink_df_find_span(hdr, data_start, fsize, "refiner.hidden_out.bias", (int64_t)d * 2, 0, &out->ref_hid_b) == 0) {
        out->has_refiner = 1;
        (void)ink_df_find_span(hdr, data_start, fsize, "refiner.tok_proj.weight", 256LL * d * 2, 0, &out->ref_tok_proj);
        if (ink_df_find_span(hdr, data_start, fsize, "refiner.tok_codebook.weight", 0, 1, &out->ref_tok_cb) == 0) {
            int bpe = (out->ref_tok_cb.dtype == 1) ? 256 : 512;
            out->tok_cb_rows = (int)(out->ref_tok_cb.bytes / bpe);
        }
    }
    free(hdr);
    return err;
}

#endif /* PSIONIC_INKLING_DFLASH_H */
