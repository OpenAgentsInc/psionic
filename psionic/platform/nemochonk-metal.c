/* Firm reason: 5 (Apple Silicon Metal 4 safetensors runtime for Mistral 5 NemoChonk;
   compute kernels emitted from psionic/lib/nemochonk/metal-kernels.coax, #authority pattern/budget in config.coax) */
#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE

#include "nemochonk-metal.h"

#ifndef NC_METAL_SERVE_ONLY

#include "metal-host.h"
#include "nemochonk-config-gen.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define NC_MAX_SHARDS 32
#define NC_MAX_EXPERTS 512
#define NC_MAX_BLOCKS 128
#define NC_ARGMAX_BLOCKS 128
#define NC_MQA_SPLITS 32

typedef coax_t_NcBlock        NcBlock;
typedef coax_t_NcPattern      NcPattern;
typedef coax_t_NcConfig       NcConfig;
typedef coax_t_NcMemoryBudget NcMemoryBudget;

enum {
    NK_QUANT_BF16_Q8S = 0,
    NK_QUANT_BF16_Q4S,
    NK_F32_TO_BF16_VEC,
    NK_Q8S_PROJ_NB,
    NK_Q4S_PROJ_NB,
    NK_Q4S_8ROW_NB,
    NK_DEQUANT_Q4S_BF16,
    NK_MM_BF16_64X128,
    NK_MM_Q8S_64X64,
    NK_MM_Q8S_128X64,
    NK_EMBED_BF16,
    NK_WIDE_READ_RMSNORM_EX,
    NK_WIDE_WRITE_EX,
    NK_WIDE_READOUT_RAW,
    NK_CLAMPED_RELU2,
    NK_COPY_F32,
    NK_RMSNORM_BF16,
    NK_MTP_FUSE_IN,
    NK_ADD_RMSNORM_BF16,
    NK_ADD2_RMSNORM_BF16,
    NK_GDP_CONV_SILU_STRIDED,
    NK_GDP_RECUR_STRIDED,
    NK_GDP_OUT_NORM_STRIDED,
    NK_GDP_RESTORE_VRING,
    NK_LAYERNORM_STRIDED,
    NK_MQA_KV_STORE_BF16,
    NK_DSA_SCORES_WARP,
    NK_DSA_TOPK,
    NK_MQA_ATTN_SPLIT,
    NK_MQA_ATTN_REDUCE,
    NK_MOE_ROUTE_PLAN_NB,
    NK_MOE_IQ4S_P1_NB,
    NK_MOE_COMBINE_RMSNORM,
    NK_MOE_PREFILL_PLAN,
    NK_MM_MOE_IQ4S_GROUPED,
    NK_ARGMAX_S1,
    NK_ARGMAX_S2,
    NK_QUANT_BF16_IQ4S,
    NK_QUANT_MXFP4_IQ4S,
    NK_IQ4S_PROJ_NB,
    NK_MM_IQ4S_16X64,
    NK_MM_IQ4S_64X64,
    NK_MM_IQ4S_128X64,
    NK_WIDE_WRITE_READ_EX,
    NK_COUNT
};

static const char *const G_NK_NAMES[NK_COUNT] = {
    "nc_quant_bf16_q8s",
    "nc_quant_bf16_q4s",
    "nc_f32_to_bf16_vec",
    "nc_q8s_proj_nb",
    "nc_q4s_proj_nb",
    "nc_q4s_8row_nb",
    "nc_dequant_q4s_bf16",
    "nc_mm_bf16_64x128",
    "nc_mm_q8s_64x64",
    "nc_mm_q8s_128x64",
    "nc_embed_bf16",
    "nc_wide_read_rmsnorm_ex",
    "nc_wide_write_ex",
    "nc_wide_readout_raw",
    "nc_clamped_relu2_inplace",
    "nc_copy_f32",
    "nc_rmsnorm_bf16",
    "nc_mtp_fuse_in",
    "nc_add_rmsnorm_bf16",
    "nc_add2_rmsnorm_bf16",
    "nc_gdp_conv_silu_strided",
    "nc_gdp_recur_strided",
    "nc_gdp_out_norm_strided",
    "nc_gdp_restore_vring",
    "nc_layernorm_strided",
    "nc_mqa_kv_store_bf16",
    "nc_dsa_scores_warp",
    "nc_dsa_topk",
    "nc_mqa_attn_split",
    "nc_mqa_attn_reduce",
    "nc_moe_route_plan_nb",
    "nc_moe_iq4s_p1_nb",
    "nc_moe_combine_rmsnorm",
    "nc_moe_prefill_plan",
    "nc_mm_moe_iq4s_grouped",
    "nc_argmax_s1",
    "nc_argmax_s2",
    "nc_quant_bf16_iq4s",
    "nc_quant_mxfp4_iq4s",
    "nc_iq4s_proj_nb",
    "nc_mm_iq4s_16x64",
    "nc_mm_iq4s_64x64",
    "nc_mm_iq4s_128x64",
    "nc_wide_write_read_ex"
};

/* ---- Lightweight Tensor Table ---- */
typedef struct {
    char   *name;
    int     shard;
    int64_t byte_off;
    int64_t byte_len;
    int64_t dims[4];
    int     ndims;
    int     dtype;      /* 0=BF16, 1=F32, 2=U8, 3=other */
} NcTensor;

typedef struct {
    NcTensor *items;
    int       count;
    int       cap;
    int      *ht_slots;
    int       ht_mask;
} NcTensorMap;

static uint64_t nc_fnv1a(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (; *s; s++) {
        h ^= (uint8_t)*s;
        h *= 1099511628211ULL;
    }
    return h;
}

static void nc_tmap_free(NcTensorMap *m) {
    if (!m) return;
    for (int i = 0; i < m->count; i++) free(m->items[i].name);
    free(m->items);
    free(m->ht_slots);
    memset(m, 0, sizeof(*m));
}

static int nc_tmap_rebuild_ht(NcTensorMap *m, int new_size) {
    int sz = 1024;
    while (sz < new_size * 2) sz <<= 1;
    int *slots = (int *)calloc((size_t)sz, sizeof(int));
    if (!slots) return -1;
    int mask = sz - 1;
    for (int i = 0; i < m->count; i++) {
        uint64_t h = nc_fnv1a(m->items[i].name) & (uint64_t)mask;
        while (slots[h]) h = (h + 1) & (uint64_t)mask;
        slots[h] = i + 1;
    }
    free(m->ht_slots);
    m->ht_slots = slots;
    m->ht_mask = mask;
    return 0;
}

static int nc_tmap_add(NcTensorMap *m, const NcTensor *t) {
    if (m->count >= m->cap) {
        int ncap = m->cap ? m->cap * 2 : 8192;
        NcTensor *ni = (NcTensor *)realloc(m->items, (size_t)ncap * sizeof(NcTensor));
        if (!ni) return -1;
        m->items = ni;
        m->cap = ncap;
    }
    m->items[m->count++] = *t;
    return 0;
}

static const NcTensor *nc_tmap_find(const NcTensorMap *m, const char *name) {
    if (!m->ht_slots) return NULL;
    uint64_t h = nc_fnv1a(name) & (uint64_t)m->ht_mask;
    while (m->ht_slots[h]) {
        int idx = m->ht_slots[h] - 1;
        if (strcmp(m->items[idx].name, name) == 0) return &m->items[idx];
        h = (h + 1) & (uint64_t)m->ht_mask;
    }
    return NULL;
}

/* ---- Minimal Safetensors Header Parser ---- */
static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static const char *parse_json_str(const char *p, const char *end, char *out, size_t cap) {
    p = skip_ws(p, end);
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

static const char *skip_json_val(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return parse_json_str(p, end, NULL, 0);
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p = parse_json_str(p, end, NULL, 0);
                if (!p) return NULL;
                continue;
            }
            if (*p == open) depth++;
            else if (*p == close) depth--;
            p++;
        }
        return (depth == 0) ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') p++;
    return p;
}

static const char *parse_i64(const char *p, const char *end, int64_t *out) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    char *ep = NULL;
    long long v = strtoll(p, &ep, 10);
    if (ep == p || ep > end) return NULL;
    *out = (int64_t)v;
    return ep;
}

static int parse_safetensors_header(const uint8_t *base, size_t file_size, int shard_idx,
                                    NcTensorMap *tmap, char *err, size_t err_cap) {
    if (file_size < 16) {
        if (err) snprintf(err, err_cap, "safetensors shard %d too small", shard_idx);
        return -1;
    }
    uint64_t hlen = 0;
    memcpy(&hlen, base, 8);
    if (hlen == 0 || 8 + hlen > file_size) {
        if (err) snprintf(err, err_cap, "safetensors shard %d invalid header length %llu", shard_idx, (unsigned long long)hlen);
        return -1;
    }
    const char *p = (const char *)(base + 8);
    const char *end = p + hlen;
    int64_t data_base = (int64_t)(8 + hlen);

    p = skip_ws(p, end);
    if (p >= end || *p != '{') return -1;
    p++;
    char key[256], fkey[64], dstr[32];
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) break;
        if (*p == '}') break;
        if (*p == ',') { p++; continue; }
        p = parse_json_str(p, end, key, sizeof(key));
        if (!p) return -1;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') return -1;
        p++;
        p = skip_ws(p, end);
        if (strcmp(key, "__metadata__") == 0) {
            p = skip_json_val(p, end);
            if (!p) return -1;
            continue;
        }
        if (p >= end || *p != '{') return -1;
        p++;
        NcTensor t;
        memset(&t, 0, sizeof(t));
        t.shard = shard_idx;
        t.dtype = 3;
        int64_t off0 = -1, off1 = -1;
        while (p < end) {
            p = skip_ws(p, end);
            if (p >= end) return -1;
            if (*p == '}') { p++; break; }
            if (*p == ',') { p++; continue; }
            p = parse_json_str(p, end, fkey, sizeof(fkey));
            if (!p) return -1;
            p = skip_ws(p, end);
            if (p >= end || *p != ':') return -1;
            p++;
            p = skip_ws(p, end);
            if (strcmp(fkey, "dtype") == 0) {
                p = parse_json_str(p, end, dstr, sizeof(dstr));
                if (!p) return -1;
                if (strcmp(dstr, "BF16") == 0) t.dtype = 0;
                else if (strcmp(dstr, "F32") == 0) t.dtype = 1;
                else if (strcmp(dstr, "U8") == 0) t.dtype = 2;
                else t.dtype = 3;
            } else if (strcmp(fkey, "shape") == 0) {
                if (p >= end || *p != '[') return -1;
                p++;
                while (p < end) {
                    p = skip_ws(p, end);
                    if (*p == ']') { p++; break; }
                    if (*p == ',') { p++; continue; }
                    int64_t dv = 0;
                    p = parse_i64(p, end, &dv);
                    if (!p) return -1;
                    if (t.ndims < 4) t.dims[t.ndims++] = dv;
                }
            } else if (strcmp(fkey, "data_offsets") == 0) {
                if (p >= end || *p != '[') return -1;
                p++;
                p = parse_i64(p, end, &off0); if (!p) return -1;
                p = skip_ws(p, end); if (p < end && *p == ',') p++;
                p = parse_i64(p, end, &off1); if (!p) return -1;
                p = skip_ws(p, end);
                if (p >= end || *p != ']') return -1;
                p++;
            } else {
                p = skip_json_val(p, end);
                if (!p) return -1;
            }
        }
        if (off0 >= 0 && off1 >= off0) {
            t.byte_off = data_base + off0;
            t.byte_len = off1 - off0;
            t.name = strdup(key);
            if (!t.name || nc_tmap_add(tmap, &t) != 0) return -1;
        }
    }
    return 0;
}

static char *read_whole_file(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    if (len_out) *len_out = got;
    return buf;
}

static int json_find_str(const char *json, const char *key, char *out, size_t cap) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == ':' || *p == '\n' || *p == '\r')) p++;
    if (*p != '"') return -1;
    p++;
    size_t n = 0;
    while (*p && *p != '"') {
        char c = *p++;
        if (c == '\\' && *p) c = *p++;
        if (n + 1 < cap) out[n++] = c;
    }
    out[n] = '\0';
    return 0;
}

static int json_find_num(const char *json, const char *key, double *out) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return -1;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == ':' || *p == '\n' || *p == '\r')) p++;
    char *ep = NULL;
    double v = strtod(p, &ep);
    if (ep == p) return -1;
    *out = v;
    return 0;
}

/* ---- Weight Descriptors & Block Runtime ---- */
typedef struct {
    int     shard;
    int64_t byte_off;
    int64_t byte_len;
    int64_t rows;
    int64_t cols;
} NcW;

typedef struct {
    int64_t blk_off;    /* block index in q8_{qs,ds}_buf (is_iq4=0) or iq4_{qs,ds}_buf (is_iq4=1) */
    int     rows;
    int     cols;
    int     is_iq4;
} NcQMat;

typedef struct {
    NcBlock  spec;
    /* Mixer common */
    NcW      attn_read_logit;
    NcW      attn_write_logit;
    NcW      attn_ret_logit;
    NcW      attn_norm;
    NcW      wq, wk, wv, wo;
    NcQMat   q_wo;

    /* GDP-specific (split wide IQ4S {wq,wk,wv,wo_gate} + exact Q8S {w_decay,w_beta} + 4-slot GPU verify ring) */
    NcW      wo_gate, w_decay, w_beta;
    NcW      q_conv1d, k_conv1d, v_conv1d;
    NcW      a_log, dt_bias, o_norm;
    NcQMat   q_gdp_proj;        /* [d_q + d_k + d_v + d_o, D] (IQ4S default) */
    NcQMat   q_gdp_ab;          /* [gdp_H + gdp_H*gdp_P, D] (Q8S exact decay/beta) */
    int64_t  conv_w_u16_off;    /* offset inside e->gdp_conv_w_buf */
    PmBuffer gdp_state;
    PmBuffer gdp_vring;         /* [4 * gdp_state] */
    PmBuffer qkv_conv_state;    /* [(d_q + d_k + d_v) * 3] */
    PmBuffer qkv_conv_vring;    /* [4 * qkv_conv_state] */

    /* Sparse MQA + DSA-specific (fused 5-way Q8S input + BF16 KV/indexer caches) */
    NcW      idx_wk, idx_k_norm_w, idx_k_norm_b;
    NcW      idx_wq_b, idx_q_norm_w, idx_q_norm_b;
    NcW      idx_weights_proj;
    NcQMat   q_mqa_in;          /* [H*HD + HD + HD + dsa_D + dsa_H, D] */
    NcQMat   q_idx_wq_b;        /* [dsa_H*dsa_D, D] */
    PmBuffer k_cache, v_cache, k_idx_cache; /* BF16 u16 caches */

    /* FFN common */
    NcW      ffn_read_logit;
    NcW      ffn_write_logit;
    NcW      ffn_ret_logit;
    NcW      ffn_norm;

    /* Dense FFN */
    NcW      dense_w1, dense_w2;
    NcQMat   q_dense_w1, q_dense_w2;

    /* Shortcut MoE (fused Q8S gate+down + IQ4S shared + u32 halfword expert shard views) */
    NcW      sc_read_logit, sc_pre_norm;
    NcW      gate_w, router_biases;
    NcW      exp_down, exp_norm, exp_up;
    NcW      shared_w1, shared_w2;
    NcQMat   q_gate_down;       /* [ne + e_lat, D] (Q8S) */
    NcQMat   q_shared_w1, q_shared_w2, q_exp_up;
    int      exp_sh0, exp_sh1;
    int64_t  exp_sh0_off, exp_sh0_u16;
    int64_t  exp_sh1_off, exp_sh1_u16;
    PmBuffer exp_desc_buf;
    PmBuffer w1_qs_buf, w1_ds_buf;
    PmBuffer w2_qs_buf, w2_ds_buf;
} NcBlockRuntime;

typedef struct {
    int            present;
    NcW            norm_e;
    NcW            norm_h;
    NcW            norm_out;
    NcW            linear;
    NcQMat         q_linear;    /* [D, 2*D] (Q8S) */
    NcBlockRuntime blk;         /* 1 Sparse MQA + Shortcut MoE layer */
} NcMtpRuntime;

typedef struct {
    void    *base;
    size_t   file_size;
    size_t   map_size;
    int      fd;
    PmBuffer buf;
} NcShard;

struct NcMetalEngine {
    NcConfig       cfg;
    NcPattern      pat;
    float          rms_eps;
    float          dsa_norm_eps;
    float          clamp_scale;
    float          routed_scale;
    float          max_forget;
    int            max_seq;
    int            prefill_chunk;
    int            pos;
    int            mtp_pos;
    int            mtp_depth;
    int            mtp_post_norm;
    int            verbose;
    int64_t        weights_bytes;
    int64_t        state_bytes;

    /* Deferred GPU rollback/MTP catchup state (flushed inside next command buffer -> 0 extra syncs!) */
    int            pending_vring_slot;
    int            pending_mtp_catchup;
    int            pending_h_slot;
    uint32_t       catchup_toks[8];

    PmModule       mod;
    PmKernel       k[NK_COUNT];

    int            n_shards;
    NcShard        shards[NC_MAX_SHARDS];
    NcTensorMap    tmap;

    /* Hybrid IQ4S + Q8S trunk + LM head + fused GDP conv1d weights */
    int64_t        q8_total_blocks;
    PmBuffer       q8_qs_buf;
    PmBuffer       q8_ds_buf;
    int64_t        iq4_total_blocks;
    PmBuffer       iq4_qs_buf;
    PmBuffer       iq4_ds_buf;
    PmBuffer       iq4s_meta_buf;   /* [48] u32 static metadata for nc_iq4s_proj_nb */
    PmBuffer       gdp_conv_w_buf;
    PmBuffer       const_buf;       /* Rehomed tok_embeddings + 1D norms/biases/logits so shards munmap cleanly */

    NcW            tok_emb;
    NcW            final_read_logit;
    NcW            final_norm;
    NcW            lm_head;
    NcQMat         q_lm_head;
    NcQMat         q_draft_lm_head;
    NcBlockRuntime blocks[NC_MAX_BLOCKS];
    NcMtpRuntime   mtp;

    /* Shared scratch buffers sized for C = max(prefill_chunk, 8) tokens */
    PmBuffer       tok_buf;         /* [C] u32 */
    PmBuffer       draft_tok_buf;   /* [16] u32 (slot 0 = in_tok, slots 1..7 = d_1..d_7, slots 8..15 = trunk argmax) */
    PmBuffer       catchup_tok_buf; /* [8] u32 */
    PmBuffer       streams;         /* [C * 3 * D] f32 */
    PmBuffer       streams_pre;     /* [C * 3 * D] f32 */
    PmBuffer       x_mix;           /* [C * D] f32 */
    PmBuffer       u_mix;           /* [C * D] f32 */
    PmBuffer       x_bf16_a;        /* [C * max_cols] u16 */
    PmBuffer       x_bf16_b;        /* [C * D] u16 */
    PmBuffer       x_f16_sf_a;      /* [C * 2] u32 ({xs, xf} per row for AC-01 tf32->f16) */
    PmBuffer       x_f16_sf_b;      /* [C * 2] u32 ({xs, xf} per row for AC-01 tf32->f16) */
    int            m5_tensorops_ok; /* 1 when M5+ pm_m5_tensorops_selftest passed bit-exact */
    int            m5_selftest_failed; /* 1 when M5+ pm_m5_tensorops_selftest failed (disables matmul2d) */
    PmBuffer       w_bf16_tmp;      /* [max_w_u32] u32 (120 MiB Q4S->BF16 prefill Neural Accelerator scratch) */
    PmBuffer       gdp_in;          /* [C * 20480] f32 ({wq, wk, wv, wo_gate}) */
    PmBuffer       gdp_ab;          /* [C * 256] f32 ({w_decay, w_beta}) */
    PmBuffer       qkv_tilde;       /* [C * 16896] f32 */
    PmBuffer       o_gdp;           /* [C * d_o] f32 */
    PmBuffer       u_gdp;           /* [C * d_o] f32 */
    PmBuffer       mqa_in;          /* [C * 4740] f32 */
    PmBuffer       k_idx;           /* [C * dsa_D] f32 */
    PmBuffer       q_in_ln;         /* [C * D] f32 */
    PmBuffer       q_idx;           /* [C * dsa_H * dsa_D] f32 */
    PmBuffer       dsa_scores;      /* [C * max_seq] f32 */
    PmBuffer       dsa_topk_idx;    /* [C * dsa_topk] u32 */
    PmBuffer       mqa_split_ml;    /* [8 * H * NC_MQA_SPLITS * 2] f32 */
    PmBuffer       mqa_split_acc;   /* [8 * H * NC_MQA_SPLITS * HD] f32 */
    PmBuffer       attn_out;        /* [C * H * HD] f32 */
    PmBuffer       x_ffn;           /* [C * D] f32 */
    PmBuffer       x_sc;            /* [C * D] f32 */
    PmBuffer       dense_h;         /* [C * hidden_dim] f32 */
    PmBuffer       u_ffn;           /* [C * D] f32 */
    PmBuffer       u_shared;        /* [C * D] f32 */
    PmBuffer       gate_down;       /* [C * (ne + e_lat)] f32 */
    PmBuffer       topk_idx;        /* [C * top_k] u32 */
    PmBuffer       topk_w;          /* [C * top_k] f32 */
    PmBuffer       u_eids;          /* [NC_MAX_EXPERTS] u32 */
    PmBuffer       u_mask;          /* [NC_MAX_EXPERTS] u32 */
    PmBuffer       u_slot;          /* [NC_MAX_EXPERTS * 8] u32 */
    PmBuffer       u_cnt;           /* [16] u32 (indirect dispatch args) */
    PmBuffer       exp_off;         /* [NC_MAX_EXPERTS] u32 */
    PmBuffer       exp_cnt;         /* [NC_MAX_EXPERTS] u32 */
    PmBuffer       gather_tok;      /* [C * top_k] u32 */
    PmBuffer       scatter_slot;    /* [C * top_k] u32 */
    PmBuffer       tile_pack;       /* [4096] u32 */
    PmBuffer       h_exp;           /* [C * top_k * exp_hidden] f32 */
    PmBuffer       slot_out;        /* [C * top_k * e_lat] f32 */
    PmBuffer       z_norm;          /* [C * e_lat] f32 */
    PmBuffer       h_sh;            /* [C * exp_hidden] f32 */
    PmBuffer       h_raw_buf;       /* [C * D] f32 (un-normalized trunk readout) */
    PmBuffer       h_final;         /* [C * D] f32 (normalized trunk readout) */
    PmBuffer       mtp_h_last;      /* [D] f32 (committed last token hidden state for MTP) */
    PmBuffer       mtp_h_in;        /* [C * D] f32 */
    PmBuffer       mtp_eh;          /* [C * 2 * D] f32 */
    PmBuffer       mtp_x;           /* [C * D] f32 */
    PmBuffer       mtp_normed;      /* [D] f32 */
    PmBuffer       draft_logits;    /* [vocab_size] f32 */
    PmBuffer       logits;          /* [8 * vocab_size] f32 (row 0 = single-tok / verify pos 0) */
    PmBuffer       argmax_val;      /* [8 * NC_ARGMAX_BLOCKS] f32 */
    PmBuffer       argmax_idx;      /* [8 * NC_ARGMAX_BLOCKS] u32 */
    int            logits_row_off;  /* active row in `logits` (0 for forward, `a` after step_spec) */
    int            gpu_argmax_valid;
};

static int bind_w(const NcTensorMap *m, const char *name, NcW *out, char *err, size_t err_cap) {
    const NcTensor *t = nc_tmap_find(m, name);
    if (!t) {
        if (err) snprintf(err, err_cap, "missing required tensor: %s", name);
        return -1;
    }
    out->shard = t->shard;
    out->byte_off = t->byte_off;
    out->byte_len = t->byte_len;
    out->rows = (t->ndims >= 1) ? t->dims[0] : 1;
    out->cols = (t->ndims >= 2) ? t->dims[1] : 1;
    return 0;
}

static int bind_w_fmt(const NcTensorMap *m, NcW *out, char *err, size_t err_cap, const char *fmt, int layer_idx) {
    char name[192];
    snprintf(name, sizeof(name), fmt, layer_idx);
    return bind_w(m, name, out, err, err_cap);
}

static PmArg arg_int(int64_t v) { PmArg a; memset(&a, 0, sizeof(a)); a.kind = PM_ARG_INT; a.i = v; return a; }
static PmArg arg_f32(float v)   { PmArg a; memset(&a, 0, sizeof(a)); a.kind = PM_ARG_F32; a.f = (double)v; return a; }
static PmArg arg_buf(PmBuffer b, int64_t byte_off, int64_t count) {
    PmArg a; memset(&a, 0, sizeof(a)); a.kind = PM_ARG_VIEW; a.buffer = b; a.offset = byte_off; a.count = count; return a;
}
static PmArg arg_w_u16(const NcMetalEngine *e, const NcW *w) {
    PmBuffer b = (w->shard < 0) ? e->const_buf : e->shards[w->shard].buf;
    return arg_buf(b, w->byte_off, w->byte_len / 2);
}
static PmArg arg_w_f32(const NcMetalEngine *e, const NcW *w) {
    PmBuffer b = (w->shard < 0) ? e->const_buf : e->shards[w->shard].buf;
    return arg_buf(b, w->byte_off, w->byte_len / 4);
}

typedef struct {
    PmBuffer buf;
    size_t   cap;
    size_t   off;
    PmBatch  batch;
    double   sec;
} NcQuantStage;

typedef struct {
    int      fd;
    uint8_t *dst;
    size_t   len;
    int64_t  off;
    int      err;
} NcPreadJob;

static void *pread_worker(void *arg) {
    NcPreadJob *j = (NcPreadJob *)arg;
    size_t done = 0;
    while (done < j->len) {
        size_t req = j->len - done;
        if (req > (1u << 26)) req = (1u << 26); /* 64 MiB chunks */
        ssize_t got = pread(j->fd, j->dst + done, req, (off_t)(j->off + (int64_t)done));
        if (got <= 0) {
            if (got < 0 && errno == EINTR) continue;
            j->err = 1;
            break;
        }
        done += (size_t)got;
    }
    return NULL;
}

static int pread_fast(int fd, void *dst, size_t len, int64_t off) {
    if (len == 0) return 0;
    if (len < (8u << 20)) {
        NcPreadJob j = { fd, (uint8_t *)dst, len, off, 0 };
        (void)pread_worker(&j);
        return j.err ? -1 : 0;
    }
    enum { N_WORKERS = 8 };
    pthread_t th[N_WORKERS];
    NcPreadJob jobs[N_WORKERS];
    size_t chunk = ((len / N_WORKERS) + 16383u) & ~16383u;
    int nw = 0;
    size_t pos = 0;
    while (pos < len && nw < N_WORKERS) {
        size_t cur = (nw == N_WORKERS - 1 || pos + chunk > len) ? (len - pos) : chunk;
        jobs[nw].fd  = fd;
        jobs[nw].dst = (uint8_t *)dst + pos;
        jobs[nw].len = cur;
        jobs[nw].off = off + (int64_t)pos;
        jobs[nw].err = 0;
        pos += cur;
        nw++;
    }
    for (int i = 1; i < nw; i++) pthread_create(&th[i], NULL, pread_worker, &jobs[i]);
    (void)pread_worker(&jobs[0]);
    int any_err = jobs[0].err;
    for (int i = 1; i < nw; i++) {
        pthread_join(th[i], NULL);
        any_err |= jobs[i].err;
    }
    return any_err ? -1 : 0;
}

static int flush_quant_stage(NcQuantStage *st) {
    if (!st->batch) return 0;
    double gs = 0.0;
    PmStatus rc = pm_wait(st->batch, &gs);
    st->batch = NULL;
    st->off = 0;
    if (rc != PM_OK) return -1;
    st->sec += gs;
    return 0;
}

static int encode_quant_concat(NcMetalEngine *e, NcQuantStage *st, const NcW *parts, int n_parts,
                               int qmode, int64_t *q8_cur, int64_t *iq4_cur, NcQMat *out) {
    int cols = (int)parts[0].cols;
    int bpr = cols / 32;
    int total_rows = 0;
    int64_t *cursor = (qmode != 0) ? iq4_cur : q8_cur;
    PmBuffer qs_b = (qmode != 0) ? e->iq4_qs_buf : e->q8_qs_buf;
    PmBuffer ds_b = (qmode != 0) ? e->iq4_ds_buf : e->q8_ds_buf;
    int64_t u32_per_blk = (qmode != 0) ? 4 : 8;
    PmKernel kn = e->k[(qmode == 2) ? NK_QUANT_BF16_Q4S : ((qmode == 1) ? NK_QUANT_BF16_IQ4S : NK_QUANT_BF16_Q8S)];

    out->blk_off = *cursor;
    out->cols = cols;
    out->is_iq4 = qmode;
    for (int i = 0; i < n_parts; i++) {
        const NcW *w = &parts[i];
        size_t w_bytes = (size_t)w->byte_len;
        if (w_bytes > st->cap) return -1;
        if (st->batch && st->off + w_bytes > st->cap) {
            if (flush_quant_stage(st) != 0) return -1;
        }
        if (!st->batch) {
            if (pm_begin_concurrent(&st->batch) != PM_OK) return -1;
            st->off = 0;
        }
        const NcShard *sh = &e->shards[w->shard];
        if (pread_fast(sh->fd, (uint8_t *)pm_contents(st->buf) + st->off, w_bytes, w->byte_off) != 0) return -1;

        int64_t n_blk = w->rows * (int64_t)bpr;
        int64_t cur = *cursor;
        PmArg args[6] = {
            arg_int(n_blk), arg_int(0), arg_int(0),
            arg_buf(st->buf, (int64_t)st->off, w->rows * w->cols),
            arg_buf(qs_b, cur * u32_per_blk * (int64_t)sizeof(uint32_t), n_blk * u32_per_blk),
            arg_buf(ds_b, cur * (int64_t)sizeof(uint16_t), n_blk)
        };
        if (pm_launch(st->batch, kn, n_blk, 32, 128, args, 6) != PM_OK) return -1;
        st->off = (st->off + w_bytes + 255u) & ~255u;
        *cursor += n_blk;
        total_rows += (int)w->rows;
    }
    out->rows = total_rows;
    return 0;
}

static int alloc_buf_checked(size_t bytes, PmBuffer *out, char *err, size_t err_cap, const char *label) {
    if (pm_alloc(bytes, out) != PM_OK) {
        if (err) snprintf(err, err_cap, "pm_alloc(%s, %zu bytes) failed: %s", label, bytes, pm_log());
        return -1;
    }
    return 0;
}

static int alloc_unset_checked(size_t bytes, PmBuffer *out, char *err, size_t err_cap, const char *label) {
    if (pm_alloc_unset(bytes, out) != PM_OK) {
        if (err) snprintf(err, err_cap, "pm_alloc_unset(%s, %zu bytes) failed: %s", label, bytes, pm_log());
        return -1;
    }
    return 0;
}

static void rehome_const_w(const NcMetalEngine *e, NcW *w, uint8_t *dst_base, size_t *cur_off) {
    if (!w || w->byte_len <= 0) return;
    size_t off = (*cur_off + 255u) & ~255u;
    if (dst_base && w->shard >= 0) {
        const NcShard *sh = &e->shards[w->shard];
        (void)pread_fast(sh->fd, dst_base + off, (size_t)w->byte_len, w->byte_off);
        w->shard = -1;
        w->byte_off = (int64_t)off;
    }
    *cur_off = off + (size_t)w->byte_len;
}

static size_t rehome_all_consts(NcMetalEngine *e, uint8_t *dst_base) {
    size_t cur = 0;
    rehome_const_w(e, &e->tok_emb,          dst_base, &cur);
    rehome_const_w(e, &e->final_read_logit, dst_base, &cur);
    rehome_const_w(e, &e->final_norm,       dst_base, &cur);
    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        NcBlockRuntime *br = &e->blocks[bi];
        rehome_const_w(e, &br->attn_read_logit,  dst_base, &cur);
        rehome_const_w(e, &br->attn_write_logit, dst_base, &cur);
        rehome_const_w(e, &br->attn_ret_logit,   dst_base, &cur);
        rehome_const_w(e, &br->attn_norm,        dst_base, &cur);
        if (br->spec.mixer_kind == 0) {
            rehome_const_w(e, &br->a_log,   dst_base, &cur);
            rehome_const_w(e, &br->dt_bias, dst_base, &cur);
            rehome_const_w(e, &br->o_norm,  dst_base, &cur);
        } else {
            rehome_const_w(e, &br->idx_k_norm_w, dst_base, &cur);
            rehome_const_w(e, &br->idx_k_norm_b, dst_base, &cur);
            rehome_const_w(e, &br->idx_q_norm_w, dst_base, &cur);
            rehome_const_w(e, &br->idx_q_norm_b, dst_base, &cur);
        }
        if (br->spec.ffn_kind != 0) {
            rehome_const_w(e, &br->ffn_read_logit,  dst_base, &cur);
            rehome_const_w(e, &br->ffn_write_logit, dst_base, &cur);
            rehome_const_w(e, &br->ffn_ret_logit,   dst_base, &cur);
            rehome_const_w(e, &br->ffn_norm,        dst_base, &cur);
            if (br->spec.ffn_kind == 2) {
                rehome_const_w(e, &br->sc_read_logit, dst_base, &cur);
                rehome_const_w(e, &br->sc_pre_norm,   dst_base, &cur);
                rehome_const_w(e, &br->router_biases, dst_base, &cur);
                rehome_const_w(e, &br->exp_norm,      dst_base, &cur);
            }
        }
    }
    if (e->mtp.present) {
        NcMtpRuntime *mt = &e->mtp;
        NcBlockRuntime *mb = &mt->blk;
        rehome_const_w(e, &mt->norm_e,        dst_base, &cur);
        rehome_const_w(e, &mt->norm_h,        dst_base, &cur);
        rehome_const_w(e, &mt->norm_out,      dst_base, &cur);
        rehome_const_w(e, &mb->attn_norm,     dst_base, &cur);
        rehome_const_w(e, &mb->idx_k_norm_w,  dst_base, &cur);
        rehome_const_w(e, &mb->idx_k_norm_b,  dst_base, &cur);
        rehome_const_w(e, &mb->idx_q_norm_w,  dst_base, &cur);
        rehome_const_w(e, &mb->idx_q_norm_b,  dst_base, &cur);
        rehome_const_w(e, &mb->ffn_norm,      dst_base, &cur);
        rehome_const_w(e, &mb->sc_pre_norm,   dst_base, &cur);
        rehome_const_w(e, &mb->router_biases, dst_base, &cur);
        rehome_const_w(e, &mb->exp_norm,      dst_base, &cur);
    }
    return (cur > 0) ? cur : 256u;
}

static int quant_one_moe_iq4s(NcMetalEngine *e, PmBuffer stage_buf, size_t stage_cap,
                              NcBlockRuntime *br, double *sec_out, char *err, size_t err_cap) {
    int ne    = (int)e->cfg.moe_num_experts;
    int e_lat = (int)e->cfg.moe_latent_dim;
    int e_hid = (int)e->cfg.moe_exp_hidden;
    int64_t w1_blks = (int64_t)ne * e_hid * (e_lat / 32);
    int64_t w2_blks = (int64_t)ne * e_lat * (e_hid / 32);
    if (alloc_unset_checked((size_t)w1_blks * 4u * sizeof(uint32_t), &br->w1_qs_buf, err, err_cap, "w1_qs") != 0 ||
        alloc_unset_checked((size_t)w1_blks * sizeof(uint16_t),      &br->w1_ds_buf, err, err_cap, "w1_ds") != 0 ||
        alloc_unset_checked((size_t)w2_blks * 4u * sizeof(uint32_t), &br->w2_qs_buf, err, err_cap, "w2_qs") != 0 ||
        alloc_unset_checked((size_t)w2_blks * sizeof(uint16_t),      &br->w2_ds_buf, err, err_cap, "w2_ds") != 0) {
        return -1;
    }
    uint8_t *st_ptr = (uint8_t *)pm_contents(stage_buf);
    size_t b0 = (size_t)br->exp_sh0_u16 * 2u;
    int two_sh = (br->exp_sh1 != br->exp_sh0 || br->exp_sh1_off != br->exp_sh0_off);
    size_t off1 = two_sh ? ((b0 + 255u) & ~255u) : 0u;
    size_t b1   = two_sh ? ((size_t)br->exp_sh1_u16 * 2u) : 0u;
    if ((two_sh ? (off1 + b1) : b0) > stage_cap) {
        if (err) snprintf(err, err_cap, "moe staging buffer overflow (%zu > %zu)", off1 + b1, stage_cap);
        return -1;
    }
    const NcShard *sh0 = &e->shards[br->exp_sh0];
    if (pread_fast(sh0->fd, st_ptr, b0, br->exp_sh0_off) != 0) {
        if (err) snprintf(err, err_cap, "pread(moe_sh0) failed");
        return -1;
    }
    if (two_sh) {
        const NcShard *sh1 = &e->shards[br->exp_sh1];
        if (pread_fast(sh1->fd, st_ptr + off1, b1, br->exp_sh1_off) != 0) {
            if (err) snprintf(err, err_cap, "pread(moe_sh1) failed");
            return -1;
        }
    }

    PmBatch eqb = NULL;
    if (pm_begin_concurrent(&eqb) != PM_OK) {
        if (err) snprintf(err, err_cap, "pm_begin_concurrent(moe_quant) failed: %s", pm_log());
        return -1;
    }
    PmArg sh0_a = arg_buf(stage_buf, 0, br->exp_sh0_u16);
    PmArg sh1_a = arg_buf(stage_buf, (int64_t)off1, br->exp_sh1_u16);
    PmArg a1[9] = {
        arg_int(ne), arg_int(e_hid), arg_int(e_lat), arg_int(1),
        arg_buf(br->exp_desc_buf, 0, (int64_t)ne * 5),
        sh0_a, sh1_a,
        arg_buf(br->w1_qs_buf, 0, w1_blks * 4),
        arg_buf(br->w1_ds_buf, 0, w1_blks)
    };
    PmArg a2[9] = {
        arg_int(ne), arg_int(e_lat), arg_int(e_hid), arg_int(0),
        arg_buf(br->exp_desc_buf, 0, (int64_t)ne * 5),
        sh0_a, sh1_a,
        arg_buf(br->w2_qs_buf, 0, w2_blks * 4),
        arg_buf(br->w2_ds_buf, 0, w2_blks)
    };
    if (pm_launch(eqb, e->k[NK_QUANT_MXFP4_IQ4S], w1_blks, 32, 128, a1, 9) != PM_OK ||
        pm_launch(eqb, e->k[NK_QUANT_MXFP4_IQ4S], w2_blks, 32, 128, a2, 9) != PM_OK) {
        pm_abort(eqb);
        if (err) snprintf(err, err_cap, "nc_quant_mxfp4_iq4s launch failed: %s", pm_log());
        return -1;
    }
    double b_sec = 0.0;
    if (pm_wait(eqb, &b_sec) != PM_OK) {
        if (err) snprintf(err, err_cap, "GPU MXFP4->IQ4S wait failed: %s", pm_log());
        return -1;
    }
    if (sec_out) *sec_out += b_sec;
    pm_mark_readonly(br->w1_qs_buf);
    pm_mark_readonly(br->w1_ds_buf);
    pm_mark_readonly(br->w2_qs_buf);
    pm_mark_readonly(br->w2_ds_buf);
    if (br->exp_desc_buf) { pm_free(br->exp_desc_buf); br->exp_desc_buf = NULL; }
    return 0;
}

static int launch_f32_to_bf16(NcMetalEngine *e, PmBatch batch, PmBuffer x_f32, int64_t x_off_bytes,
                              PmBuffer out_bf16, int n_tok, int cols) {
    if (e->m5_selftest_failed) return 0;
    PmBuffer sf_buf = (out_bf16 == e->x_bf16_b) ? e->x_f16_sf_b : e->x_f16_sf_a;
    if (e->m5_tensorops_ok && sf_buf && n_tok > 0 && cols >= 32 && (cols & 31) == 0) {
        return (pm_m5_encode_cvt_tf32_f16(batch, n_tok, cols,
                                          x_f32, x_off_bytes,
                                          out_bf16, 0,
                                          sf_buf, 0) == PM_OK) ? 0 : -1;
    }
    int64_t n_elems = (int64_t)n_tok * (int64_t)cols;
    PmArg args[3] = {
        arg_int(n_elems),
        arg_buf(x_f32, x_off_bytes, n_elems),
        arg_buf(out_bf16, 0, n_elems)
    };
    return (pm_launch(batch, e->k[NK_F32_TO_BF16_VEC], (n_elems + 1023) / 1024, 256, 256, args, 3) == PM_OK) ? 0 : -1;
}

/* Dispatch IQ4S / Q8S linear: out = x @ W^T.
   - IQ4S `n_tok <= 2`: native C++ SIMD `nc_iq4s_proj_nb` (`am_moe_down_p1_iq4s_nb`, ~575 GB/s)
   - IQ4S `n_tok >= 3`: Metal 4 Neural Accelerator `nc_mm_iq4s_{16x64,64x64,128x64}` (or AC-01 `tf32->f16`)
   - Q8S  `n_tok <= 8`: `nc_q8s_proj_nb`; `n_tok > 8`: `nc_mm_q8s_{64x64,128x64}` (or AC-01 `tf32->f16`) */
static int launch_qmat(NcMetalEngine *e, PmBatch batch, const NcQMat *m,
                       PmBuffer x_buf, int64_t x_off_bytes, PmBuffer x_bf16_buf, int x_bf16_ready,
                       PmBuffer out_buf, int64_t out_off_bytes, int n_tok) {
    int rows = m->rows, cols = m->cols;
    int64_t n_blk = (int64_t)rows * (cols / 32);
    PmBuffer sf_buf = (x_bf16_buf == e->x_bf16_b) ? e->x_f16_sf_b : e->x_f16_sf_a;

    if (m->is_iq4 == 2) {
        PmArg qs_a = arg_buf(e->iq4_qs_buf, m->blk_off * 4 * (int64_t)sizeof(uint32_t), n_blk * 4);
        PmArg ds_a = arg_buf(e->iq4_ds_buf, m->blk_off * (int64_t)sizeof(uint16_t), n_blk);
        if (n_tok <= 8 || e->m5_selftest_failed) {
            for (int b0 = 0; b0 < n_tok; b0 += 8) {
                int sub = (n_tok - b0 > 8) ? 8 : (n_tok - b0);
                PmArg args[7] = {
                    arg_int(rows), arg_int(cols), arg_int(sub),
                    qs_a, ds_a,
                    arg_buf(x_buf, x_off_bytes + (int64_t)b0 * cols * 4, (int64_t)sub * cols),
                    arg_buf(out_buf, out_off_bytes + (int64_t)b0 * rows * 4, (int64_t)sub * rows)
                };
                PmKernel pk = (sub <= 4) ? e->k[NK_Q4S_PROJ_NB] : e->k[NK_Q4S_8ROW_NB];
                int64_t items = (sub <= 4) ? ((rows + 1) / 2) : ((rows + 7) / 8);
                int lanes = (sub <= 4) ? 32 : 128;
                if (pm_launch(batch, pk, items, lanes, 128, args, 7) != PM_OK) return -1;
            }
            return 0;
        }
        if (!x_bf16_ready) {
            if (launch_f32_to_bf16(e, batch, x_buf, x_off_bytes, x_bf16_buf, n_tok, cols) != 0) return -1;
        }
        PmArg dq_a[4] = {
            arg_int(n_blk), qs_a, ds_a,
            arg_buf(e->w_bf16_tmp, 0, n_blk * 16)
        };
        if (pm_launch(batch, e->k[NK_DEQUANT_Q4S_BF16], (n_blk + 7) / 8, 128, 128, dq_a, 4) != PM_OK) return -1;
        pm_barrier(batch);
        if (e->m5_tensorops_ok && sf_buf && pm_m5_can_mm_tf32_f16(PM_M5_WT_BF16, rows, cols, n_tok)) {
            return (pm_m5_encode_mm_tf32_f16(batch, PM_M5_WT_BF16, rows, cols, n_tok,
                                             e->w_bf16_tmp, 0, n_blk * 16,
                                             NULL, 0, 0,
                                             x_buf, x_off_bytes,
                                             x_bf16_buf, 0,
                                             sf_buf, 0,
                                             out_buf, out_off_bytes) == PM_OK) ? 0 : -1;
        }
        int64_t r_tiles = (rows + 127) / 128;
        int64_t t_tiles = (n_tok + 63) / 64;
        PmArg mm_a[6] = {
            arg_int(rows), arg_int(cols), arg_int(n_tok),
            arg_buf(e->w_bf16_tmp, 0, n_blk * 16),
            arg_buf(x_bf16_buf, 0, (int64_t)n_tok * cols),
            arg_buf(out_buf, out_off_bytes, (int64_t)n_tok * rows)
        };
        return (pm_launch(batch, e->k[NK_MM_BF16_64X128], t_tiles * r_tiles, 128, 128, mm_a, 6) == PM_OK) ? 0 : -1;
    }

    if (m->is_iq4 == 1) {
        PmArg qs_a = arg_buf(e->iq4_qs_buf, m->blk_off * 4 * (int64_t)sizeof(uint32_t), n_blk * 4);
        PmArg ds_a = arg_buf(e->iq4_ds_buf, m->blk_off * (int64_t)sizeof(uint16_t), n_blk);
        if (n_tok <= 2 || e->m5_selftest_failed) {
            for (int b0 = 0; b0 < n_tok; b0 += 2) {
                int sub = (n_tok - b0 > 2) ? 2 : (n_tok - b0);
                PmArg args[11] = {
                    arg_int(rows), arg_int(cols), arg_int(sub),
                    qs_a, ds_a,
                    arg_buf(x_buf, x_off_bytes + (int64_t)b0 * cols * 4, (int64_t)sub * cols),
                    arg_buf(e->iq4s_meta_buf, 0, 1),
                    arg_buf(e->iq4s_meta_buf, (int64_t)(16 + 4 * (sub - 1)) * (int64_t)sizeof(uint32_t), 1),
                    arg_buf(e->iq4s_meta_buf, 8 * (int64_t)sizeof(uint32_t), 8),
                    arg_buf(e->iq4s_meta_buf, 4 * (int64_t)sizeof(uint32_t), 1),
                    arg_buf(out_buf, out_off_bytes + (int64_t)b0 * rows * 4, (int64_t)sub * rows)
                };
                if (pm_launch(batch, e->k[NK_IQ4S_PROJ_NB], (rows + 15) / 16, 128, 128, args, 11) != PM_OK) return -1;
            }
            return 0;
        }
        if (!x_bf16_ready) {
            if (launch_f32_to_bf16(e, batch, x_buf, x_off_bytes, x_bf16_buf, n_tok, cols) != 0) return -1;
            pm_barrier(batch);
        }
        if (e->m5_tensorops_ok && sf_buf && pm_m5_can_mm_tf32_f16(PM_M5_WT_IQ4S, rows, cols, n_tok)) {
            return (pm_m5_encode_mm_tf32_f16(batch, PM_M5_WT_IQ4S, rows, cols, n_tok,
                                             e->iq4_qs_buf, m->blk_off * 16, n_blk * 4,
                                             e->iq4_ds_buf, m->blk_off * 2, n_blk,
                                             x_buf, x_off_bytes,
                                             x_bf16_buf, 0,
                                             sf_buf, 0,
                                             out_buf, out_off_bytes) == PM_OK) ? 0 : -1;
        }
        int tm = (n_tok >= 128) ? 128 : ((n_tok >= 32) ? 64 : 16);
        int64_t r_tiles = (rows + 63) / 64;
        int64_t t_tiles = (n_tok + tm - 1) / tm;
        PmArg args[7] = {
            arg_int(rows), arg_int(cols), arg_int(n_tok),
            qs_a, ds_a,
            arg_buf(x_bf16_buf, 0, (int64_t)n_tok * cols),
            arg_buf(out_buf, out_off_bytes, (int64_t)n_tok * rows)
        };
        PmKernel kn = e->k[(tm == 128) ? NK_MM_IQ4S_128X64 : ((tm == 64) ? NK_MM_IQ4S_64X64 : NK_MM_IQ4S_16X64)];
        return (pm_launch(batch, kn, t_tiles * r_tiles, 128, 128, args, 7) == PM_OK) ? 0 : -1;
    }

    PmArg qs_a = arg_buf(e->q8_qs_buf, m->blk_off * 8 * (int64_t)sizeof(uint32_t), n_blk * 8);
    PmArg ds_a = arg_buf(e->q8_ds_buf, m->blk_off * (int64_t)sizeof(uint16_t), n_blk);
    if (n_tok <= 8 || e->m5_selftest_failed) {
        for (int b0 = 0; b0 < n_tok; b0 += 8) {
            int sub = (n_tok - b0 > 8) ? 8 : (n_tok - b0);
            PmArg args[7] = {
                arg_int(rows), arg_int(cols), arg_int(sub),
                qs_a, ds_a,
                arg_buf(x_buf, x_off_bytes + (int64_t)b0 * cols * 4, (int64_t)sub * cols),
                arg_buf(out_buf, out_off_bytes + (int64_t)b0 * rows * 4, (int64_t)sub * rows)
            };
            int64_t q8_items = (sub <= 4) ? ((rows + 1) / 2) : rows;
            if (pm_launch(batch, e->k[NK_Q8S_PROJ_NB], q8_items, 32, 128, args, 7) != PM_OK) return -1;
        }
        return 0;
    }
    if (!x_bf16_ready) {
        if (launch_f32_to_bf16(e, batch, x_buf, x_off_bytes, x_bf16_buf, n_tok, cols) != 0) return -1;
        pm_barrier(batch);
    }
    if (e->m5_tensorops_ok && sf_buf && pm_m5_can_mm_tf32_f16(PM_M5_WT_Q8S, rows, cols, n_tok)) {
        return (pm_m5_encode_mm_tf32_f16(batch, PM_M5_WT_Q8S, rows, cols, n_tok,
                                         e->q8_qs_buf, m->blk_off * 32, n_blk * 8,
                                         e->q8_ds_buf, m->blk_off * 2, n_blk,
                                         x_buf, x_off_bytes,
                                         x_bf16_buf, 0,
                                         sf_buf, 0,
                                         out_buf, out_off_bytes) == PM_OK) ? 0 : -1;
    }
    int use_128 = (n_tok >= 128);
    int64_t r_tiles = (rows + 63) / 64;
    int64_t t_tiles = use_128 ? ((n_tok + 127) / 128) : ((n_tok + 63) / 64);
    PmArg args[7] = {
        arg_int(rows), arg_int(cols), arg_int(n_tok),
        qs_a, ds_a,
        arg_buf(x_bf16_buf, 0, (int64_t)n_tok * cols),
        arg_buf(out_buf, out_off_bytes, (int64_t)n_tok * rows)
    };
    PmKernel kn = e->k[use_128 ? NK_MM_Q8S_128X64 : NK_MM_Q8S_64X64];
    return (pm_launch(batch, kn, t_tiles * r_tiles, 128, 128, args, 7) == PM_OK) ? 0 : -1;
}

static int launch_argmax(NcMetalEngine *e, PmBatch batch, PmBuffer logits_buf, int64_t logits_off_bytes,
                         int n_rows, int out_off) {
    int V = (int)e->cfg.vocab_size;
    PmArg s1[6] = {
        arg_int(n_rows), arg_int(V), arg_int(NC_ARGMAX_BLOCKS),
        arg_buf(logits_buf, logits_off_bytes, (int64_t)n_rows * V),
        arg_buf(e->argmax_val, 0, (int64_t)n_rows * NC_ARGMAX_BLOCKS),
        arg_buf(e->argmax_idx, 0, (int64_t)n_rows * NC_ARGMAX_BLOCKS)
    };
    if (pm_launch(batch, e->k[NK_ARGMAX_S1], (int64_t)n_rows * NC_ARGMAX_BLOCKS, 256, 256, s1, 6) != PM_OK) return -1;
    pm_barrier(batch);
    PmArg s2[7] = {
        arg_int(n_rows), arg_int(V), arg_int(NC_ARGMAX_BLOCKS), arg_int(out_off),
        arg_buf(e->argmax_val, 0, (int64_t)n_rows * NC_ARGMAX_BLOCKS),
        arg_buf(e->argmax_idx, 0, (int64_t)n_rows * NC_ARGMAX_BLOCKS),
        arg_buf(e->draft_tok_buf, 0, 16)
    };
    return (pm_launch(batch, e->k[NK_ARGMAX_S2], n_rows, 256, 256, s2, 7) == PM_OK) ? 0 : -1;
}

static int bind_experts_rebased(NcMetalEngine *e, const char *prefix, NcBlockRuntime *br, char *err, size_t err_cap) {
    int ne = (int)e->cfg.moe_num_experts;
    if (alloc_buf_checked((size_t)ne * 5u * sizeof(uint32_t), &br->exp_desc_buf, err, err_cap, "exp_desc") != 0) return -1;
    uint32_t *desc = (uint32_t *)pm_contents(br->exp_desc_buf);
    int64_t *raw_off = (int64_t *)calloc((size_t)ne * 5u, sizeof(int64_t));
    if (!raw_off) return -1;
    br->exp_sh0 = -1;
    br->exp_sh1 = -1;
    int64_t min0 = INT64_MAX, max0 = 0, min1 = INT64_MAX, max1 = 0;
    char tname[192];

    for (int eid = 0; eid < ne; eid++) {
        NcW w1, s1, w2, s2;
        snprintf(tname, sizeof(tname), "%s.experts.%d.w1.weight", prefix, eid);
        if (bind_w(&e->tmap, tname, &w1, err, err_cap) != 0) { free(raw_off); return -1; }
        snprintf(tname, sizeof(tname), "%s.experts.%d.w1.weight_scale", prefix, eid);
        if (bind_w(&e->tmap, tname, &s1, err, err_cap) != 0) { free(raw_off); return -1; }
        snprintf(tname, sizeof(tname), "%s.experts.%d.w2.weight", prefix, eid);
        if (bind_w(&e->tmap, tname, &w2, err, err_cap) != 0) { free(raw_off); return -1; }
        snprintf(tname, sizeof(tname), "%s.experts.%d.w2.weight_scale", prefix, eid);
        if (bind_w(&e->tmap, tname, &s2, err, err_cap) != 0) { free(raw_off); return -1; }
        if (w1.shard != s1.shard || w1.shard != w2.shard || w1.shard != s2.shard) {
            if (err) snprintf(err, err_cap, "%s.experts.%d spans multiple shards internally", prefix, eid);
            free(raw_off);
            return -1;
        }
        int bid = 0;
        if (br->exp_sh0 < 0 || br->exp_sh0 == w1.shard) {
            br->exp_sh0 = w1.shard;
            bid = 0;
        } else if (br->exp_sh1 < 0 || br->exp_sh1 == w1.shard) {
            br->exp_sh1 = w1.shard;
            bid = 1;
        } else {
            if (err) snprintf(err, err_cap, "%s experts span >2 shards", prefix);
            free(raw_off);
            return -1;
        }
        const NcW *ws[4] = { &w1, &s1, &w2, &s2 };
        for (int j = 0; j < 4; j++) {
            int64_t lo = ws[j]->byte_off, hi = lo + ws[j]->byte_len;
            if ((lo & 1LL) != 0) {
                if (err) snprintf(err, err_cap, "%s.experts.%d odd byte offset", prefix, eid);
                free(raw_off);
                return -1;
            }
            if (bid == 0) { if (lo < min0) min0 = lo; if (hi > max0) max0 = hi; }
            else          { if (lo < min1) min1 = lo; if (hi > max1) max1 = hi; }
        }
        raw_off[eid * 5 + 0] = bid;
        raw_off[eid * 5 + 1] = w1.byte_off;
        raw_off[eid * 5 + 2] = s1.byte_off;
        raw_off[eid * 5 + 3] = w2.byte_off;
        raw_off[eid * 5 + 4] = s2.byte_off;
    }
    int64_t pmask = ~((int64_t)sysconf(_SC_PAGESIZE) - 1LL);
    br->exp_sh0_off = min0 & pmask;
    br->exp_sh0_u16 = (max0 - br->exp_sh0_off + 1) / 2;
    if (br->exp_sh1 < 0) {
        br->exp_sh1 = br->exp_sh0;
        br->exp_sh1_off = br->exp_sh0_off;
        br->exp_sh1_u16 = br->exp_sh0_u16;
    } else {
        br->exp_sh1_off = min1 & pmask;
        br->exp_sh1_u16 = (max1 - br->exp_sh1_off + 1) / 2;
    }
    for (int eid = 0; eid < ne; eid++) {
        int64_t base = (raw_off[eid * 5] == 0) ? br->exp_sh0_off : br->exp_sh1_off;
        desc[eid * 5 + 0] = (uint32_t)raw_off[eid * 5 + 0];
        desc[eid * 5 + 1] = (uint32_t)((raw_off[eid * 5 + 1] - base) >> 1);
        desc[eid * 5 + 2] = (uint32_t)((raw_off[eid * 5 + 2] - base) >> 1);
        desc[eid * 5 + 3] = (uint32_t)((raw_off[eid * 5 + 3] - base) >> 1);
        desc[eid * 5 + 4] = (uint32_t)((raw_off[eid * 5 + 4] - base) >> 1);
    }
    free(raw_off);
    pm_mark_readonly(br->exp_desc_buf);
    return 0;
}

static int cmp_str_ptr(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int find_kernels_file(const char *override_path, char *out, size_t cap) {
    if (override_path && override_path[0] && access(override_path, R_OK) == 0) {
        snprintf(out, cap, "%s", override_path);
        return 0;
    }
    const char *env_p = getenv("PSIONIC_NEMOCHONK_KERNELS");
    if (env_p && env_p[0] && access(env_p, R_OK) == 0) {
        snprintf(out, cap, "%s", env_p);
        return 0;
    }
    const char *home = getenv("HOME");
    const char *cands[6];
    int nc = 0;
    char hbuf[512];
    if (home && home[0]) {
        snprintf(hbuf, sizeof(hbuf), "%s/.openagents/bin/nemochonk-kernels.metal", home);
        cands[nc++] = hbuf;
    }
    cands[nc++] = "./nemochonk-kernels.metal";
    cands[nc++] = "./psionic/build-nemochonk/nemochonk-kernels.metal";
    cands[nc++] = "./psionic/build/nemochonk-kernels.metal";
    for (int i = 0; i < nc; i++) {
        if (access(cands[i], R_OK) == 0) {
            snprintf(out, cap, "%s", cands[i]);
            return 0;
        }
    }
    return -1;
}

static int64_t count_q8_blocks(const NcW *w) {
    return w->rows * (w->cols / 32);
}

static void add_q_blocks(const NcW *w, int is_iq4, int64_t *q8_blk, int64_t *iq4_blk) {
    int64_t nb = count_q8_blocks(w);
    if (is_iq4) *iq4_blk += nb;
    else        *q8_blk  += nb;
}

NcMetalEngine *nc_metal_open(const NcMetalConfig *cfg, char *err, size_t err_cap) {
    if (!cfg || !cfg->model_dir || !cfg->model_dir[0]) {
        if (err) snprintf(err, err_cap, "model_dir is required");
        return NULL;
    }
    NcMetalEngine *e = (NcMetalEngine *)calloc(1, sizeof(*e));
    if (!e) return NULL;
    for (int i = 0; i < NC_MAX_SHARDS; i++) e->shards[i].fd = -1;
    e->pending_vring_slot = -1;

    e->cfg = nc_nano_config();
    e->rms_eps = 1.0e-5f;
    e->dsa_norm_eps = 1.0e-6f;
    e->clamp_scale = 16.0f;
    e->routed_scale = 3.16f;
    e->max_forget = 0.1f;
    e->max_seq = cfg->max_seq > 0 ? cfg->max_seq : 32768;
    e->prefill_chunk = cfg->prefill_chunk > 0 ? cfg->prefill_chunk : 512;
    if (e->prefill_chunk < 8) e->prefill_chunk = 8;
    if (e->prefill_chunk > 512) e->prefill_chunk = 512;
    e->verbose = cfg->verbose;
    const char *post_env = getenv("NC_MTP_POST_NORM");
    e->mtp_post_norm = (post_env && post_env[0] == '0') ? 0 : 1;

    /* 1. Read params.json */
    char ppath[1024];
    snprintf(ppath, sizeof(ppath), "%s/params.json", cfg->model_dir);
    char *pjson = read_whole_file(ppath, NULL);
    if (!pjson) {
        if (err) snprintf(err, err_cap, "failed to read %s", ppath);
        nc_metal_close(e);
        return NULL;
    }
    char pattern_str[256] = {0};
    if (json_find_str(pjson, "hybrid_layer_pattern", pattern_str, sizeof(pattern_str)) != 0) {
        snprintf(pattern_str, sizeof(pattern_str),
                 "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-");
    }
    double dv = 0;
    if (json_find_num(pjson, "dim", &dv) == 0) e->cfg.dim = (int)dv;
    if (json_find_num(pjson, "hidden_dim", &dv) == 0) e->cfg.hidden_dim = (int)dv;
    if (json_find_num(pjson, "n_heads", &dv) == 0) e->cfg.n_heads = (int)dv;
    if (json_find_num(pjson, "n_kv_heads", &dv) == 0) e->cfg.n_kv_heads = (int)dv;
    if (json_find_num(pjson, "head_dim", &dv) == 0) e->cfg.head_dim = (int)dv;
    if (json_find_num(pjson, "vocab_size", &dv) == 0) e->cfg.vocab_size = (int)dv;
    if (json_find_num(pjson, "norm_eps", &dv) == 0) e->rms_eps = (float)dv;
    if (json_find_num(pjson, "routed_scale", &dv) == 0) e->routed_scale = (float)dv;
    if (json_find_num(pjson, "squared_relu_tanh_clamp_scale", &dv) == 0) e->clamp_scale = (float)dv;
    if (json_find_num(pjson, "max_forget", &dv) == 0) e->max_forget = (float)dv;
    if (json_find_num(pjson, "topk", &dv) == 0) e->cfg.dsa_topk = (int)dv;
    free(pjson);

    coax_string pat_slice = { pattern_str, (int64_t)strlen(pattern_str) };
    e->pat = nc_parse_pattern(pat_slice);
    if (e->pat.status != 0 || !nc_config_valid(e->cfg)) {
        if (err) snprintf(err, err_cap, "invalid NemoChonk config/pattern (status=%d bad_pos=%lld)",
                          (int)e->pat.status, (long long)e->pat.bad_pos);
        nc_metal_close(e);
        return NULL;
    }
    NcMemoryBudget bud = nc_state_budget(e->cfg, e->pat.n_gdp, e->pat.n_mqa, e->max_seq);
    if (bud.status != 0) {
        if (err) snprintf(err, err_cap, "invalid state budget");
        nc_metal_close(e);
        return NULL;
    }
    e->state_bytes = bud.total_state_bytes;

    /* 2. Open Metal device & compile kernels */
    PmDeviceInfo dev;
    if (pm_open(&dev) != PM_OK) {
        if (err) snprintf(err, err_cap, "pm_open failed: %s", pm_log());
        nc_metal_close(e);
        return NULL;
    }
    if (dev.apple_family >= 10 && pm_is_m4()) {
        PmM5SelfTestReport m5_rep;
        if (pm_m5_tensorops_selftest(&m5_rep, 0) == PM_OK && m5_rep.verified) {
            e->m5_tensorops_ok = 1;
            e->m5_selftest_failed = 0;
        } else {
            e->m5_tensorops_ok = 0;
            e->m5_selftest_failed = 1;
            fprintf(stderr, "[nemochonk] M5 tensor-op startup self-test failed (%s); falling back to simdgroup kernels.\n",
                    pm_log());
        }
    }
    char kpath[1024];
    if (find_kernels_file(cfg->kernels_path, kpath, sizeof(kpath)) != 0) {
        if (err) snprintf(err, err_cap, "nemochonk-kernels.metal not found (set --kernels or PSIONIC_NEMOCHONK_KERNELS)");
        nc_metal_close(e);
        return NULL;
    }
    size_t klen = 0;
    char *ksrc = read_whole_file(kpath, &klen);
    if (!ksrc) {
        if (err) snprintf(err, err_cap, "failed to read %s", kpath);
        nc_metal_close(e);
        return NULL;
    }
    double compile_s = 0;
    PmStatus cst = pm_compile_fast(ksrc, klen, "nemochonk-kernels", &e->mod, &compile_s);
    free(ksrc);
    if (cst != PM_OK) {
        if (err) snprintf(err, err_cap, "Metal shader compile failed: %s", pm_log());
        nc_metal_close(e);
        return NULL;
    }
    if (pm_kernels_batch(e->mod, G_NK_NAMES, NK_COUNT, e->k) != PM_OK) {
        if (err) snprintf(err, err_cap, "pm_kernels_batch failed: %s", pm_log());
        nc_metal_close(e);
        return NULL;
    }
    if (e->verbose) {
        fprintf(stderr, "[nemochonk] Metal device: %s (apple_family=%d, m4=%d), compiled %d kernels in %.2fs\n",
                dev.name, dev.apple_family, pm_is_m4(), NK_COUNT, compile_s);
    }

    /* 3. Discover, mmap, parse, and pm_wrap safetensors shards */
    DIR *dp = opendir(cfg->model_dir);
    if (!dp) {
        if (err) snprintf(err, err_cap, "cannot open dir %s", cfg->model_dir);
        nc_metal_close(e);
        return NULL;
    }
    char *shard_names[NC_MAX_SHARDS];
    int ns = 0;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        size_t ln = strlen(de->d_name);
        if (ln > 12 && strcmp(de->d_name + ln - 12, ".safetensors") == 0) {
            if (ns < NC_MAX_SHARDS) shard_names[ns++] = strdup(de->d_name);
        }
    }
    closedir(dp);
    if (ns == 0) {
        if (err) snprintf(err, err_cap, "no .safetensors shards in %s", cfg->model_dir);
        nc_metal_close(e);
        return NULL;
    }
    qsort(shard_names, (size_t)ns, sizeof(char *), cmp_str_ptr);

    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    for (int s = 0; s < ns; s++) {
        char spath[1024];
        snprintf(spath, sizeof(spath), "%s/%s", cfg->model_dir, shard_names[s]);
        free(shard_names[s]);
        int fd = open(spath, O_RDONLY);
        if (fd < 0) {
            if (err) snprintf(err, err_cap, "open(%s) failed: %s", spath, strerror(errno));
            nc_metal_close(e);
            return NULL;
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            close(fd);
            if (err) snprintf(err, err_cap, "fstat(%s) failed", spath);
            nc_metal_close(e);
            return NULL;
        }
        size_t fsz = (size_t)st.st_size;
        size_t msz = (fsz + page - 1) & ~(page - 1);
        void *addr = mmap(NULL, msz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (addr == MAP_FAILED) {
            close(fd);
            if (err) snprintf(err, err_cap, "mmap(%s, %zu) failed: %s", spath, msz, strerror(errno));
            nc_metal_close(e);
            return NULL;
        }
        e->shards[s].fd = fd;
        e->shards[s].base = addr;
        e->shards[s].file_size = fsz;
        e->shards[s].map_size = msz;
        e->n_shards = s + 1;
        e->weights_bytes += (int64_t)fsz;

        if (parse_safetensors_header((const uint8_t *)addr, fsz, s, &e->tmap, err, err_cap) != 0) {
            nc_metal_close(e);
            return NULL;
        }
    }
    if (nc_tmap_rebuild_ht(&e->tmap, e->tmap.count) != 0) {
        if (err) snprintf(err, err_cap, "oom building tensor hash table");
        nc_metal_close(e);
        return NULL;
    }
    if (e->verbose) {
        fprintf(stderr, "[nemochonk] mapped %d shards (%.2f GiB, %d tensors)\n",
                e->n_shards, (double)e->weights_bytes / (double)(1ULL << 30), e->tmap.count);
    }

    /* 4. Bind global tensors */
    if (bind_w(&e->tmap, "tok_embeddings.weight", &e->tok_emb, err, err_cap) != 0 ||
        bind_w(&e->tmap, "wide_residual_readout.read_logit", &e->final_read_logit, err, err_cap) != 0 ||
        bind_w(&e->tmap, "norm.weight", &e->final_norm, err, err_cap) != 0 ||
        bind_w(&e->tmap, "output.weight", &e->lm_head, err, err_cap) != 0) {
        nc_metal_close(e);
        return NULL;
    }

    int d_q = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_qk_head_dim);
    int d_k = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_qk_head_dim);
    int d_v = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_v_head_dim);
    int d_o = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_v_head_dim);
    int d_conv = d_q + d_k + d_v;
    int conv_tail = (int)(e->cfg.gdp_conv_k - 1);

    /* 5. Bind all 40 trunk blocks & allocate per-layer states + BF16 KV caches */
    const char *q8_trunk_env  = getenv("NC_TRUNK_Q8");
    const char *iq4_trunk_env = getenv("NC_TRUNK_IQ4");
    const char *q8_head_env   = getenv("NC_LM_HEAD_Q8");
    const char *iq4_head_env  = getenv("NC_LM_HEAD_IQ4");
    int use_iq4_trunk = (q8_trunk_env && q8_trunk_env[0] == '1') ? 0 : ((iq4_trunk_env && iq4_trunk_env[0] == '1') ? 1 : 2);
    int use_iq4_head  = (q8_head_env  && q8_head_env[0]  == '1') ? 0 : ((iq4_head_env  && iq4_head_env[0]  == '1') ? 1 : 2);
    int64_t total_q8_blk = 0, total_iq4_blk = 0;
    add_q_blocks(&e->lm_head, use_iq4_head, &total_q8_blk, &total_iq4_blk);

    if (e->pat.n_gdp > 0) {
        if (alloc_buf_checked((size_t)e->pat.n_gdp * (size_t)d_conv * 4u * sizeof(uint16_t),
                              &e->gdp_conv_w_buf, err, err_cap, "gdp_conv_w") != 0) {
            nc_metal_close(e);
            return NULL;
        }
    }
    int gdp_ord = 0;

    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        NcBlockRuntime *br = &e->blocks[bi];
        br->spec = e->pat.blocks.e[bi];
        int ml = (int)br->spec.mixer_layer_idx;

        if (bind_w_fmt(&e->tmap, &br->attn_read_logit, err, err_cap, "layers.%d.attention_connection.reader.read_logit", ml) != 0 ||
            bind_w_fmt(&e->tmap, &br->attn_write_logit, err, err_cap, "layers.%d.attention_connection.writer.write_logit", ml) != 0 ||
            bind_w_fmt(&e->tmap, &br->attn_ret_logit, err, err_cap, "layers.%d.attention_connection.writer.discount.retention_logit", ml) != 0 ||
            bind_w_fmt(&e->tmap, &br->attn_norm, err, err_cap, "layers.%d.attention_norm.weight", ml) != 0 ||
            bind_w_fmt(&e->tmap, &br->wq, err, err_cap, "layers.%d.attention.wq.weight", ml) != 0 ||
            bind_w_fmt(&e->tmap, &br->wk, err, err_cap, "layers.%d.attention.wk.weight", ml) != 0 ||
            bind_w_fmt(&e->tmap, &br->wv, err, err_cap, "layers.%d.attention.wv.weight", ml) != 0 ||
            bind_w_fmt(&e->tmap, &br->wo, err, err_cap, "layers.%d.attention.wo.weight", ml) != 0) {
            nc_metal_close(e);
            return NULL;
        }
        add_q_blocks(&br->wo, use_iq4_trunk, &total_q8_blk, &total_iq4_blk);

        if (br->spec.mixer_kind == 0 /* GDP */) {
            if (bind_w_fmt(&e->tmap, &br->wo_gate, err, err_cap, "layers.%d.attention.wo_gate.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->w_decay, err, err_cap, "layers.%d.attention.w_decay.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->w_beta, err, err_cap, "layers.%d.attention.w_beta.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->q_conv1d, err, err_cap, "layers.%d.attention.q_conv1d.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->k_conv1d, err, err_cap, "layers.%d.attention.k_conv1d.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->v_conv1d, err, err_cap, "layers.%d.attention.v_conv1d.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->a_log, err, err_cap, "layers.%d.attention.decay.A_log", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->dt_bias, err, err_cap, "layers.%d.attention.decay.dt_bias", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->o_norm, err, err_cap, "layers.%d.attention.o_norm.weight", ml) != 0) {
                nc_metal_close(e);
                return NULL;
            }
            add_q_blocks(&br->wq,      use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->wk,      use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->wv,      use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->wo_gate, use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->w_decay, 0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->w_beta,  0,             &total_q8_blk, &total_iq4_blk);

            br->conv_w_u16_off = (int64_t)gdp_ord * (int64_t)d_conv * 4;
            uint16_t *cdst = (uint16_t *)pm_contents(e->gdp_conv_w_buf) + br->conv_w_u16_off;
            memcpy(cdst, (const uint8_t *)e->shards[br->q_conv1d.shard].base + br->q_conv1d.byte_off, (size_t)br->q_conv1d.byte_len);
            memcpy(cdst + d_q * 4, (const uint8_t *)e->shards[br->k_conv1d.shard].base + br->k_conv1d.byte_off, (size_t)br->k_conv1d.byte_len);
            memcpy(cdst + (d_q + d_k) * 4, (const uint8_t *)e->shards[br->v_conv1d.shard].base + br->v_conv1d.byte_off, (size_t)br->v_conv1d.byte_len);
            gdp_ord++;

            size_t st_b = (size_t)e->cfg.gdp_n_heads * (size_t)e->cfg.gdp_v_head_dim * (size_t)e->cfg.gdp_qk_head_dim * sizeof(float);
            size_t cv_b = (size_t)d_conv * (size_t)conv_tail * sizeof(float);
            if (alloc_buf_checked(st_b, &br->gdp_state, err, err_cap, "gdp_state") != 0 ||
                alloc_buf_checked(8u * st_b, &br->gdp_vring, err, err_cap, "gdp_vring") != 0 ||
                alloc_buf_checked(cv_b, &br->qkv_conv_state, err, err_cap, "qkv_conv") != 0 ||
                alloc_buf_checked(8u * cv_b, &br->qkv_conv_vring, err, err_cap, "qkv_conv_vring") != 0) {
                nc_metal_close(e);
                return NULL;
            }
        } else /* Sparse MQA */ {
            if (bind_w_fmt(&e->tmap, &br->idx_wk, err, err_cap, "layers.%d.attention.indexer.wk.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->idx_k_norm_w, err, err_cap, "layers.%d.attention.indexer.k_norm.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->idx_k_norm_b, err, err_cap, "layers.%d.attention.indexer.k_norm.bias", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->idx_wq_b, err, err_cap, "layers.%d.attention.indexer.wq_b.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->idx_q_norm_w, err, err_cap, "layers.%d.attention.indexer.q_input_norm.weight", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->idx_q_norm_b, err, err_cap, "layers.%d.attention.indexer.q_input_norm.bias", ml) != 0 ||
                bind_w_fmt(&e->tmap, &br->idx_weights_proj, err, err_cap, "layers.%d.attention.indexer.weights_proj.weight", ml) != 0) {
                nc_metal_close(e);
                return NULL;
            }
            add_q_blocks(&br->wq,               0, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->wk,               0, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->wv,               0, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->idx_wk,           0, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->idx_wq_b,         0, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&br->idx_weights_proj, 0, &total_q8_blk, &total_iq4_blk);

            size_t kv_b = (size_t)e->max_seq * (size_t)e->cfg.n_kv_heads * (size_t)e->cfg.head_dim * sizeof(uint16_t);
            size_t ki_b = (size_t)e->max_seq * (size_t)e->cfg.dsa_head_dim * sizeof(uint16_t);
            if (alloc_buf_checked(kv_b, &br->k_cache, err, err_cap, "k_cache") != 0 ||
                alloc_buf_checked(kv_b, &br->v_cache, err, err_cap, "v_cache") != 0 ||
                alloc_buf_checked(ki_b, &br->k_idx_cache, err, err_cap, "k_idx_cache") != 0) {
                nc_metal_close(e);
                return NULL;
            }
        }

        if (br->spec.ffn_kind != 0) {
            int fl = (int)br->spec.ffn_layer_idx;
            if (bind_w_fmt(&e->tmap, &br->ffn_read_logit, err, err_cap, "layers.%d.ffn_connection.reader.read_logit", fl) != 0 ||
                bind_w_fmt(&e->tmap, &br->ffn_write_logit, err, err_cap, "layers.%d.ffn_connection.writer.write_logit", fl) != 0 ||
                bind_w_fmt(&e->tmap, &br->ffn_ret_logit, err, err_cap, "layers.%d.ffn_connection.writer.discount.retention_logit", fl) != 0 ||
                bind_w_fmt(&e->tmap, &br->ffn_norm, err, err_cap, "layers.%d.ffn_norm.weight", fl) != 0) {
                nc_metal_close(e);
                return NULL;
            }
            if (br->spec.ffn_kind == 1 /* Dense */) {
                if (bind_w_fmt(&e->tmap, &br->dense_w1, err, err_cap, "layers.%d.ffn.ffn.w1.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->dense_w2, err, err_cap, "layers.%d.ffn.ffn.w2.weight", fl) != 0) {
                    nc_metal_close(e);
                    return NULL;
                }
                add_q_blocks(&br->dense_w1, use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
                add_q_blocks(&br->dense_w2, use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            } else /* Shortcut MoE */ {
                char pfx[64];
                snprintf(pfx, sizeof(pfx), "layers.%d", fl);
                if (bind_w_fmt(&e->tmap, &br->sc_read_logit, err, err_cap, "layers.%d.shortcut_moe_reader.read_logit", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->sc_pre_norm, err, err_cap, "layers.%d.shortcut_moe_pre_norm.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->gate_w, err, err_cap, "layers.%d.gate.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->router_biases, err, err_cap, "layers.%d.router_biases", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->exp_down, err, err_cap, "layers.%d.routed_expert_down_proj.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->exp_norm, err, err_cap, "layers.%d.routed_expert_norm.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->exp_up, err, err_cap, "layers.%d.routed_expert_up_proj.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->shared_w1, err, err_cap, "layers.%d.shared_experts.w1.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->shared_w2, err, err_cap, "layers.%d.shared_experts.w2.weight", fl) != 0 ||
                    bind_experts_rebased(e, pfx, br, err, err_cap) != 0) {
                    nc_metal_close(e);
                    return NULL;
                }
                add_q_blocks(&br->gate_w,    0,             &total_q8_blk, &total_iq4_blk);
                add_q_blocks(&br->exp_down,  0,             &total_q8_blk, &total_iq4_blk);
                add_q_blocks(&br->exp_up,    0,             &total_q8_blk, &total_iq4_blk);
                add_q_blocks(&br->shared_w1, use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
                add_q_blocks(&br->shared_w2, use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            }
        }
    }
    if (e->gdp_conv_w_buf) pm_mark_readonly(e->gdp_conv_w_buf);

    /* 5b. Auto-discover and bind built-in `mtp_layers.0` draft head */
    int want_mtp = (cfg->mtp_depth < 0) ? 3 : cfg->mtp_depth;
    if (want_mtp > 7) want_mtp = 7;
    if (want_mtp > 0 && nc_tmap_find(&e->tmap, "mtp_linear.weight") != NULL) {
        NcMtpRuntime *mt = &e->mtp;
        NcBlockRuntime *mb = &mt->blk;
        if (bind_w(&e->tmap, "mtp_norm_e.weight", &mt->norm_e, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_norm_h.weight", &mt->norm_h, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_norm.weight", &mt->norm_out, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_linear.weight", &mt->linear, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention_norm.weight", &mb->attn_norm, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.wq.weight", &mb->wq, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.wk.weight", &mb->wk, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.wv.weight", &mb->wv, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.wo.weight", &mb->wo, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.indexer.wk.weight", &mb->idx_wk, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.indexer.k_norm.weight", &mb->idx_k_norm_w, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.indexer.k_norm.bias", &mb->idx_k_norm_b, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.indexer.wq_b.weight", &mb->idx_wq_b, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.indexer.q_input_norm.weight", &mb->idx_q_norm_w, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.indexer.q_input_norm.bias", &mb->idx_q_norm_b, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.attention.indexer.weights_proj.weight", &mb->idx_weights_proj, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.ffn_norm.weight", &mb->ffn_norm, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.shortcut_moe_pre_norm.weight", &mb->sc_pre_norm, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.gate.weight", &mb->gate_w, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.router_biases", &mb->router_biases, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.routed_expert_down_proj.weight", &mb->exp_down, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.routed_expert_norm.weight", &mb->exp_norm, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.routed_expert_up_proj.weight", &mb->exp_up, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.shared_experts.w1.weight", &mb->shared_w1, err, err_cap) == 0 &&
            bind_w(&e->tmap, "mtp_layers.0.shared_experts.w2.weight", &mb->shared_w2, err, err_cap) == 0 &&
            bind_experts_rebased(e, "mtp_layers.0", mb, err, err_cap) == 0) {

            size_t kv_b = (size_t)e->max_seq * (size_t)e->cfg.n_kv_heads * (size_t)e->cfg.head_dim * sizeof(uint16_t);
            size_t ki_b = (size_t)e->max_seq * (size_t)e->cfg.dsa_head_dim * sizeof(uint16_t);
            if (alloc_buf_checked(kv_b, &mb->k_cache, err, err_cap, "mtp_k_cache") != 0 ||
                alloc_buf_checked(kv_b, &mb->v_cache, err, err_cap, "mtp_v_cache") != 0 ||
                alloc_buf_checked(ki_b, &mb->k_idx_cache, err, err_cap, "mtp_k_idx_cache") != 0) {
                nc_metal_close(e);
                return NULL;
            }
            mt->present = 1;
            e->mtp_depth = want_mtp;
            add_q_blocks(&mt->linear,           use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->wq,               0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->wk,               0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->wv,               0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->idx_wk,           0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->idx_wq_b,         0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->idx_weights_proj, 0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->wo,               use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->gate_w,           0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->exp_down,         0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->exp_up,           0,             &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->shared_w1,        use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            add_q_blocks(&mb->shared_w2,        use_iq4_trunk, &total_q8_blk, &total_iq4_blk);
            if (!use_iq4_head) add_q_blocks(&e->lm_head, 2, &total_q8_blk, &total_iq4_blk);
        }
    }

    /* 5c. Startup GPU BF16 -> Hybrid IQ4S + Q8S quantization (<25 ms, 0 disk bytes) */
    e->q8_total_blocks  = total_q8_blk;
    e->iq4_total_blocks = total_iq4_blk;
    size_t q8_alloc_blk  = total_q8_blk  > 0 ? (size_t)total_q8_blk  : 1u;
    size_t iq4_alloc_blk = total_iq4_blk > 0 ? (size_t)total_iq4_blk : 1u;
    if (alloc_unset_checked(q8_alloc_blk  * 8u * sizeof(uint32_t), &e->q8_qs_buf,     err, err_cap, "q8_qs") != 0 ||
        alloc_unset_checked(q8_alloc_blk  * sizeof(uint16_t),      &e->q8_ds_buf,     err, err_cap, "q8_ds") != 0 ||
        alloc_unset_checked(iq4_alloc_blk * 4u * sizeof(uint32_t), &e->iq4_qs_buf,    err, err_cap, "iq4_qs") != 0 ||
        alloc_unset_checked(iq4_alloc_blk * sizeof(uint16_t),      &e->iq4_ds_buf,    err, err_cap, "iq4_ds") != 0 ||
        alloc_buf_checked(48u * sizeof(uint32_t),                  &e->iq4s_meta_buf, err, err_cap, "iq4s_meta") != 0) {
        nc_metal_close(e);
        return NULL;
    }
    {
        uint32_t *meta = (uint32_t *)pm_contents(e->iq4s_meta_buf);
        memset(meta, 0, 48u * sizeof(uint32_t));
        meta[0] = 0u; /* one_eid */
        meta[4] = 1u; /* one_cnt */
        for (int nb = 1; nb <= 8; nb++) meta[16 + 4 * (nb - 1)] = (1u << nb) - 1u;
        pm_mark_readonly(e->iq4s_meta_buf);
    }

    {
        NcQuantStage st;
        memset(&st, 0, sizeof(st));
        st.cap = 1744830464u; /* 1.625 GiB reusable GPU staging buffer (zero shard pm_wrap!) */
        if (alloc_unset_checked(st.cap, &st.buf, err, err_cap, "quant_stage") != 0) {
            nc_metal_close(e);
            return NULL;
        }
        int64_t q8_cur = 0, iq4_cur = 0;
        int qerr = encode_quant_concat(e, &st, &e->lm_head, 1, use_iq4_head, &q8_cur, &iq4_cur, &e->q_lm_head);
        e->q_draft_lm_head = e->q_lm_head;
        for (int bi = 0; bi < (int)e->pat.n_blocks && qerr == 0; bi++) {
            NcBlockRuntime *br = &e->blocks[bi];
            qerr |= encode_quant_concat(e, &st, &br->wo, 1, use_iq4_trunk, &q8_cur, &iq4_cur, &br->q_wo);
            if (br->spec.mixer_kind == 0) {
                NcW gdp_proj_parts[4] = { br->wq, br->wk, br->wv, br->wo_gate };
                NcW gdp_ab_parts[2]   = { br->w_decay, br->w_beta };
                qerr |= encode_quant_concat(e, &st, gdp_proj_parts, 4, use_iq4_trunk, &q8_cur, &iq4_cur, &br->q_gdp_proj);
                qerr |= encode_quant_concat(e, &st, gdp_ab_parts,   2, 0,             &q8_cur, &iq4_cur, &br->q_gdp_ab);
            } else {
                NcW mqa_parts[5] = { br->wq, br->wk, br->wv, br->idx_wk, br->idx_weights_proj };
                qerr |= encode_quant_concat(e, &st, mqa_parts,   5, 0, &q8_cur, &iq4_cur, &br->q_mqa_in);
                qerr |= encode_quant_concat(e, &st, &br->idx_wq_b, 1, 0, &q8_cur, &iq4_cur, &br->q_idx_wq_b);
            }
            if (br->spec.ffn_kind == 1) {
                qerr |= encode_quant_concat(e, &st, &br->dense_w1, 1, use_iq4_trunk, &q8_cur, &iq4_cur, &br->q_dense_w1);
                qerr |= encode_quant_concat(e, &st, &br->dense_w2, 1, use_iq4_trunk, &q8_cur, &iq4_cur, &br->q_dense_w2);
            } else if (br->spec.ffn_kind == 2) {
                NcW gd_parts[2] = { br->gate_w, br->exp_down };
                qerr |= encode_quant_concat(e, &st, gd_parts,      2, 0,             &q8_cur, &iq4_cur, &br->q_gate_down);
                qerr |= encode_quant_concat(e, &st, &br->shared_w1, 1, use_iq4_trunk, &q8_cur, &iq4_cur, &br->q_shared_w1);
                qerr |= encode_quant_concat(e, &st, &br->shared_w2, 1, use_iq4_trunk, &q8_cur, &iq4_cur, &br->q_shared_w2);
                qerr |= encode_quant_concat(e, &st, &br->exp_up,    1, 0,             &q8_cur, &iq4_cur, &br->q_exp_up);
            }
        }
        if (e->mtp.present && qerr == 0) {
            NcMtpRuntime *mt = &e->mtp;
            NcBlockRuntime *mb = &mt->blk;
            NcW mqa_parts[5] = { mb->wq, mb->wk, mb->wv, mb->idx_wk, mb->idx_weights_proj };
            NcW gd_parts[2]  = { mb->gate_w, mb->exp_down };
            qerr |= encode_quant_concat(e, &st, &mt->linear,   1, use_iq4_trunk, &q8_cur, &iq4_cur, &mt->q_linear);
            qerr |= encode_quant_concat(e, &st, mqa_parts,     5, 0,             &q8_cur, &iq4_cur, &mb->q_mqa_in);
            qerr |= encode_quant_concat(e, &st, &mb->idx_wq_b, 1, 0,             &q8_cur, &iq4_cur, &mb->q_idx_wq_b);
            qerr |= encode_quant_concat(e, &st, &mb->wo,       1, use_iq4_trunk, &q8_cur, &iq4_cur, &mb->q_wo);
            qerr |= encode_quant_concat(e, &st, gd_parts,      2, 0,             &q8_cur, &iq4_cur, &mb->q_gate_down);
            qerr |= encode_quant_concat(e, &st, &mb->shared_w1, 1, use_iq4_trunk, &q8_cur, &iq4_cur, &mb->q_shared_w1);
            qerr |= encode_quant_concat(e, &st, &mb->shared_w2, 1, use_iq4_trunk, &q8_cur, &iq4_cur, &mb->q_shared_w2);
            qerr |= encode_quant_concat(e, &st, &mb->exp_up,    1, 0,             &q8_cur, &iq4_cur, &mb->q_exp_up);
            if (!use_iq4_head) {
                qerr |= encode_quant_concat(e, &st, &e->lm_head, 1, 2, &q8_cur, &iq4_cur, &e->q_draft_lm_head);
            }
        }
        if (qerr != 0 || flush_quant_stage(&st) != 0 || q8_cur != total_q8_blk || iq4_cur != total_iq4_blk) {
            if (st.batch) pm_abort(st.batch);
            pm_free(st.buf);
            if (err) snprintf(err, err_cap, "GPU weight quantization failed: %s", pm_log());
            nc_metal_close(e);
            return NULL;
        }
        double q_sec = st.sec;
        pm_mark_readonly(e->q8_qs_buf);
        pm_mark_readonly(e->q8_ds_buf);
        pm_mark_readonly(e->iq4_qs_buf);
        pm_mark_readonly(e->iq4_ds_buf);

        size_t const_bytes = rehome_all_consts(e, NULL);
        if (alloc_unset_checked(const_bytes, &e->const_buf, err, err_cap, "const_buf") != 0) {
            pm_free(st.buf);
            nc_metal_close(e);
            return NULL;
        }
        (void)rehome_all_consts(e, (uint8_t *)pm_contents(e->const_buf));
        pm_mark_readonly(e->const_buf);

        /* 5d. Streaming MXFP4 -> IQ4S expert transcoding via single 1.625 GiB stage_buf (m4_enabled stays 1!) */
        double exp_q_sec = 0.0;
        int n_moe_q = 0;
        NcBlockRuntime *moe_list[NC_MAX_BLOCKS + 1];
        for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
            if (e->blocks[bi].spec.ffn_kind == 2) moe_list[n_moe_q++] = &e->blocks[bi];
        }
        if (e->mtp.present) moe_list[n_moe_q++] = &e->mtp.blk;

        for (int mi = 0; mi < n_moe_q; mi++) {
            if (quant_one_moe_iq4s(e, st.buf, st.cap, moe_list[mi], &exp_q_sec, err, err_cap) != 0) {
                pm_free(st.buf);
                nc_metal_close(e);
                return NULL;
            }
        }
        pm_free(st.buf);

        for (int s = 0; s < e->n_shards; s++) {
            if (e->shards[s].base && e->shards[s].base != MAP_FAILED) {
                munmap(e->shards[s].base, e->shards[s].map_size);
                e->shards[s].base = NULL;
            }
            if (e->shards[s].fd >= 0) { close(e->shards[s].fd); e->shards[s].fd = -1; }
        }

        if (e->verbose) {
            double q_gib = (double)(total_q8_blk * 34LL + total_iq4_blk * 18LL) / (double)(1ULL << 30);
            int64_t exp_blk = (int64_t)n_moe_q * 2LL * (int64_t)e->cfg.moe_num_experts *
                              (int64_t)e->cfg.moe_exp_hidden * (int64_t)(e->cfg.moe_latent_dim / 32);
            double exp_gib = (double)(exp_blk * 18LL) / (double)(1ULL << 30);
            fprintf(stderr, "[nemochonk] quantized trunk %s (%.2f GiB in %.1f ms) + %d MoE layers IQ4S (%.2f GiB in %.1f ms); m4=%d (mtp=%d, depth=%d)\n",
                    (use_iq4_trunk == 2) ? "Q4S+Q8S" : (use_iq4_trunk ? "IQ4S+Q8S" : "Q8S"), q_gib, q_sec * 1e3,
                    n_moe_q, exp_gib, exp_q_sec * 1e3, pm_is_m4(), e->mtp.present, e->mtp_depth);
        }
    }

    /* 6. Allocate shared scratch buffers sized for C = prefill_chunk tokens */
    size_t C        = (size_t)e->prefill_chunk;
    size_t D        = (size_t)e->cfg.dim;
    size_t S        = (size_t)e->cfg.n_streams;
    size_t H        = (size_t)e->cfg.n_heads;
    size_t HD       = (size_t)e->cfg.head_dim;
    size_t dsa_H    = (size_t)e->cfg.dsa_n_heads;
    size_t dsa_D    = (size_t)e->cfg.dsa_head_dim;
    size_t ne       = (size_t)e->cfg.moe_num_experts;
    size_t tk       = (size_t)e->cfg.moe_top_k;
    size_t e_lat    = (size_t)e->cfg.moe_latent_dim;
    size_t e_hid    = (size_t)e->cfg.moe_exp_hidden;
    size_t f_hid    = (size_t)e->cfg.hidden_dim;
    size_t V        = (size_t)e->cfg.vocab_size;
    size_t gdp_proj_str = (size_t)(d_q + d_k + d_v + d_o);
    size_t gdp_ab_str   = (size_t)(e->cfg.gdp_n_heads + e->cfg.gdp_n_heads * e->cfg.gdp_num_hh);
    size_t mqa_str  = H * HD + 2u * HD + dsa_D + dsa_H;
    size_t max_cols = f_hid;
    if (2u * D > max_cols) max_cols = 2u * D;
    if (H * HD > max_cols) max_cols = H * HD;
    if (e_hid > max_cols)  max_cols = e_hid;

    size_t max_w_u32 = ((gdp_proj_str >= f_hid ? gdp_proj_str : f_hid) * max_cols) / 2u;

    if (alloc_buf_checked(C * sizeof(uint32_t),                   &e->tok_buf,         err, err_cap, "tok_buf") != 0 ||
        alloc_buf_checked(16u * sizeof(uint32_t),                 &e->draft_tok_buf,   err, err_cap, "draft_tok_buf") != 0 ||
        alloc_buf_checked(8u * sizeof(uint32_t),                  &e->catchup_tok_buf, err, err_cap, "catchup_tok_buf") != 0 ||
        alloc_buf_checked(C * S * D * sizeof(float),              &e->streams,         err, err_cap, "streams") != 0 ||
        alloc_buf_checked(C * S * D * sizeof(float),              &e->streams_pre,     err, err_cap, "streams_pre") != 0 ||
        alloc_buf_checked(C * D * sizeof(float),                  &e->x_mix,           err, err_cap, "x_mix") != 0 ||
        alloc_buf_checked(C * D * sizeof(float),                  &e->u_mix,           err, err_cap, "u_mix") != 0 ||
        alloc_buf_checked(C * max_cols * sizeof(uint16_t),        &e->x_bf16_a,        err, err_cap, "x_bf16_a") != 0 ||
        alloc_buf_checked(C * D * sizeof(uint16_t),               &e->x_bf16_b,        err, err_cap, "x_bf16_b") != 0 ||
        alloc_buf_checked(C * 8u,                                 &e->x_f16_sf_a,      err, err_cap, "x_f16_sf_a") != 0 ||
        alloc_buf_checked(C * 8u,                                 &e->x_f16_sf_b,      err, err_cap, "x_f16_sf_b") != 0 ||
        alloc_unset_checked(max_w_u32 * sizeof(uint32_t),         &e->w_bf16_tmp,      err, err_cap, "w_bf16_tmp") != 0 ||
        alloc_buf_checked(C * gdp_proj_str * sizeof(float),       &e->gdp_in,          err, err_cap, "gdp_in") != 0 ||
        alloc_buf_checked(C * gdp_ab_str * sizeof(float),         &e->gdp_ab,          err, err_cap, "gdp_ab") != 0 ||
        alloc_buf_checked(C * (size_t)d_conv * sizeof(float),     &e->qkv_tilde,       err, err_cap, "qkv_tilde") != 0 ||
        alloc_buf_checked(C * (size_t)d_o * sizeof(float),        &e->o_gdp,           err, err_cap, "o_gdp") != 0 ||
        alloc_buf_checked(C * (size_t)d_o * sizeof(float),        &e->u_gdp,           err, err_cap, "u_gdp") != 0 ||
        alloc_buf_checked(C * mqa_str * sizeof(float),            &e->mqa_in,          err, err_cap, "mqa_in") != 0 ||
        alloc_buf_checked(C * dsa_D * sizeof(float),              &e->k_idx,           err, err_cap, "k_idx") != 0 ||
        alloc_buf_checked(C * D * sizeof(float),                  &e->q_in_ln,         err, err_cap, "q_in_ln") != 0 ||
        alloc_buf_checked(C * dsa_H * dsa_D * sizeof(float),      &e->q_idx,           err, err_cap, "q_idx") != 0 ||
        alloc_buf_checked(C * (size_t)e->max_seq * sizeof(float), &e->dsa_scores,      err, err_cap, "dsa_scores") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.dsa_topk * sizeof(uint32_t), &e->dsa_topk_idx, err, err_cap, "dsa_topk_idx") != 0 ||
        alloc_buf_checked(8u * H * NC_MQA_SPLITS * 2u * sizeof(float),    &e->mqa_split_ml,  err, err_cap, "mqa_split_ml") != 0 ||
        alloc_buf_checked(8u * H * NC_MQA_SPLITS * HD * sizeof(float),    &e->mqa_split_acc, err, err_cap, "mqa_split_acc") != 0 ||
        alloc_buf_checked(C * H * HD * sizeof(float),             &e->attn_out,        err, err_cap, "attn_out") != 0 ||
        alloc_buf_checked(C * D * sizeof(float),                  &e->x_ffn,           err, err_cap, "x_ffn") != 0 ||
        alloc_buf_checked(C * D * sizeof(float),                  &e->x_sc,            err, err_cap, "x_sc") != 0 ||
        alloc_buf_checked(C * f_hid * sizeof(float),              &e->dense_h,         err, err_cap, "dense_h") != 0 ||
        alloc_buf_checked(C * D * sizeof(float),                  &e->u_ffn,           err, err_cap, "u_ffn") != 0 ||
        alloc_buf_checked(C * D * sizeof(float),                  &e->u_shared,        err, err_cap, "u_shared") != 0 ||
        alloc_buf_checked(C * (ne + e_lat) * sizeof(float),       &e->gate_down,       err, err_cap, "gate_down") != 0 ||
        alloc_buf_checked(C * tk * sizeof(uint32_t),              &e->topk_idx,        err, err_cap, "topk_idx") != 0 ||
        alloc_buf_checked(C * tk * sizeof(float),                 &e->topk_w,          err, err_cap, "topk_w") != 0 ||
        alloc_buf_checked(NC_MAX_EXPERTS * sizeof(uint32_t),      &e->u_eids,          err, err_cap, "u_eids") != 0 ||
        alloc_buf_checked(NC_MAX_EXPERTS * sizeof(uint32_t),      &e->u_mask,          err, err_cap, "u_mask") != 0 ||
        alloc_buf_checked(NC_MAX_EXPERTS * 8u * sizeof(uint32_t), &e->u_slot,          err, err_cap, "u_slot") != 0 ||
        alloc_buf_checked(16u * sizeof(uint32_t),                 &e->u_cnt,           err, err_cap, "u_cnt") != 0 ||
        alloc_buf_checked(NC_MAX_EXPERTS * sizeof(uint32_t),      &e->exp_off,         err, err_cap, "exp_off") != 0 ||
        alloc_buf_checked(NC_MAX_EXPERTS * sizeof(uint32_t),      &e->exp_cnt,         err, err_cap, "exp_cnt") != 0 ||
        alloc_buf_checked(C * tk * sizeof(uint32_t),              &e->gather_tok,      err, err_cap, "gather_tok") != 0 ||
        alloc_buf_checked(C * tk * sizeof(uint32_t),              &e->scatter_slot,    err, err_cap, "scatter_slot") != 0 ||
        alloc_buf_checked(4096u * sizeof(uint32_t),               &e->tile_pack,       err, err_cap, "tile_pack") != 0 ||
        alloc_buf_checked(C * tk * e_hid * sizeof(float),         &e->h_exp,           err, err_cap, "h_exp") != 0 ||
        alloc_buf_checked(C * tk * e_lat * sizeof(float),         &e->slot_out,        err, err_cap, "slot_out") != 0 ||
        alloc_buf_checked(C * e_lat * sizeof(float),              &e->z_norm,          err, err_cap, "z_norm") != 0 ||
        alloc_buf_checked(C * e_hid * sizeof(float),              &e->h_sh,            err, err_cap, "h_sh") != 0 ||
        alloc_buf_checked(C * D * sizeof(float),                  &e->h_raw_buf,       err, err_cap, "h_raw_buf") != 0 ||
        alloc_buf_checked(C * D * sizeof(float),                  &e->h_final,         err, err_cap, "h_final") != 0 ||
        alloc_buf_checked(D * sizeof(float),                      &e->mtp_h_last,      err, err_cap, "mtp_h_last") != 0 ||
        alloc_buf_checked(C * D * sizeof(float),                  &e->mtp_h_in,        err, err_cap, "mtp_h_in") != 0 ||
        alloc_buf_checked(C * 2u * D * sizeof(float),             &e->mtp_eh,          err, err_cap, "mtp_eh") != 0 ||
        alloc_buf_checked(C * D * sizeof(float),                  &e->mtp_x,           err, err_cap, "mtp_x") != 0 ||
        alloc_buf_checked(D * sizeof(float),                      &e->mtp_normed,      err, err_cap, "mtp_normed") != 0 ||
        alloc_buf_checked(V * sizeof(float),                      &e->draft_logits,    err, err_cap, "draft_logits") != 0 ||
        alloc_buf_checked(8u * V * sizeof(float),                 &e->logits,          err, err_cap, "logits") != 0 ||
        alloc_buf_checked(8u * NC_ARGMAX_BLOCKS * sizeof(float),  &e->argmax_val,      err, err_cap, "argmax_val") != 0 ||
        alloc_buf_checked(8u * NC_ARGMAX_BLOCKS * sizeof(uint32_t), &e->argmax_idx,    err, err_cap, "argmax_idx") != 0) {
        nc_metal_close(e);
        return NULL;
    }

    e->pending_h_slot = -1;
    pm_commit_residency();
    nc_metal_reset(e);
    return e;
}


static void free_block_runtime(NcBlockRuntime *br) {
    if (br->gdp_state)      pm_free(br->gdp_state);
    if (br->gdp_vring)      pm_free(br->gdp_vring);
    if (br->qkv_conv_state) pm_free(br->qkv_conv_state);
    if (br->qkv_conv_vring) pm_free(br->qkv_conv_vring);
    if (br->k_cache)        pm_free(br->k_cache);
    if (br->v_cache)        pm_free(br->v_cache);
    if (br->k_idx_cache)    pm_free(br->k_idx_cache);
    if (br->exp_desc_buf)   pm_free(br->exp_desc_buf);
    if (br->w1_qs_buf)      pm_free(br->w1_qs_buf);
    if (br->w1_ds_buf)      pm_free(br->w1_ds_buf);
    if (br->w2_qs_buf)      pm_free(br->w2_qs_buf);
    if (br->w2_ds_buf)      pm_free(br->w2_ds_buf);
    memset(br, 0, sizeof(*br));
}

void nc_metal_close(NcMetalEngine *e) {
    if (!e) return;
    for (int bi = 0; bi < NC_MAX_BLOCKS; bi++) free_block_runtime(&e->blocks[bi]);
    free_block_runtime(&e->mtp.blk);

    PmBuffer *scratch[] = {
        &e->q8_qs_buf, &e->q8_ds_buf, &e->iq4_qs_buf, &e->iq4_ds_buf, &e->iq4s_meta_buf,
        &e->gdp_conv_w_buf, &e->const_buf,
        &e->tok_buf, &e->draft_tok_buf, &e->catchup_tok_buf, &e->streams, &e->streams_pre,
        &e->x_mix, &e->u_mix, &e->x_bf16_a, &e->x_bf16_b, &e->x_f16_sf_a, &e->x_f16_sf_b,
        &e->w_bf16_tmp, &e->gdp_in, &e->gdp_ab, &e->qkv_tilde,
        &e->o_gdp, &e->u_gdp, &e->mqa_in, &e->k_idx, &e->q_in_ln, &e->q_idx,
        &e->dsa_scores, &e->dsa_topk_idx, &e->mqa_split_ml, &e->mqa_split_acc, &e->attn_out,
        &e->x_ffn, &e->x_sc, &e->dense_h, &e->u_ffn, &e->u_shared, &e->gate_down,
        &e->topk_idx, &e->topk_w, &e->u_eids, &e->u_mask, &e->u_slot, &e->u_cnt,
        &e->exp_off, &e->exp_cnt, &e->gather_tok, &e->scatter_slot, &e->tile_pack,
        &e->h_exp, &e->slot_out, &e->z_norm, &e->h_sh, &e->h_raw_buf, &e->h_final,
        &e->mtp_h_last, &e->mtp_h_in, &e->mtp_eh, &e->mtp_x, &e->mtp_normed,
        &e->draft_logits, &e->logits, &e->argmax_val, &e->argmax_idx
    };
    for (size_t i = 0; i < sizeof(scratch) / sizeof(scratch[0]); i++) {
        if (*scratch[i]) { pm_free(*scratch[i]); *scratch[i] = NULL; }
    }
    for (int i = 0; i < e->n_shards; i++) {
        if (e->shards[i].buf) pm_free(e->shards[i].buf);
        if (e->shards[i].base && e->shards[i].base != MAP_FAILED) munmap(e->shards[i].base, e->shards[i].map_size);
        if (e->shards[i].fd >= 0) close(e->shards[i].fd);
    }
    for (int i = 0; i < NK_COUNT; i++) {
        if (e->k[i]) pm_kernel_free(e->k[i]);
    }
    if (e->mod) pm_unload(e->mod);
    nc_tmap_free(&e->tmap);
    free(e);
}

void nc_metal_info(const NcMetalEngine *e, NcMetalInfo *out) {
    if (!e || !out) return;
    memset(out, 0, sizeof(*out));
    out->dim = (int)e->cfg.dim;
    out->n_blocks = (int)e->pat.n_blocks;
    out->n_gdp = (int)e->pat.n_gdp;
    out->n_mqa = (int)e->pat.n_mqa;
    out->n_dense = (int)e->pat.n_dense;
    out->n_moe = (int)e->pat.n_moe;
    out->vocab_size = (int)e->cfg.vocab_size;
    out->max_seq = e->max_seq;
    out->pos = e->pos;
    out->dsa_topk = (int)e->cfg.dsa_topk;
    out->mtp_ready = (e->mtp.present && e->mtp_depth > 0) ? 1 : 0;
    out->mtp_depth = e->mtp.present ? e->mtp_depth : 0;
    out->weights_bytes = e->weights_bytes;
    out->state_bytes = e->state_bytes;
}

void nc_metal_reset(NcMetalEngine *e) {
    if (!e) return;
    int d_q = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_qk_head_dim);
    int d_k = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_qk_head_dim);
    int d_v = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_v_head_dim);
    size_t st_b = (size_t)e->cfg.gdp_n_heads * (size_t)e->cfg.gdp_v_head_dim * (size_t)e->cfg.gdp_qk_head_dim * sizeof(float);
    size_t cv_b = (size_t)(d_q + d_k + d_v) * (size_t)(e->cfg.gdp_conv_k - 1) * sizeof(float);
    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        NcBlockRuntime *br = &e->blocks[bi];
        if (br->spec.mixer_kind == 0) {
            if (br->gdp_state)      pm_zero_buffer(br->gdp_state, 0, st_b);
            if (br->qkv_conv_state) pm_zero_buffer(br->qkv_conv_state, 0, cv_b);
        }
    }
    if (e->mtp_h_last) pm_zero_buffer(e->mtp_h_last, 0, (size_t)e->cfg.dim * sizeof(float));
    e->pos = 0;
    e->mtp_pos = 0;
    e->pending_vring_slot = -1;
    e->pending_mtp_catchup = 0;
    e->pending_h_slot = -1;
    e->logits_row_off = 0;
    e->gpu_argmax_valid = 0;
}

int nc_metal_pos(const NcMetalEngine *e) {
    return e ? e->pos : 0;
}

static int encode_mqa_sublayer(NcMetalEngine *e, PmBatch batch, NcBlockRuntime *br,
                               int past_len, int n_tok, int launch_sc_read) {
    int D = (int)e->cfg.dim;
    int S = (int)e->cfg.n_streams;
    int H = (int)e->cfg.n_heads;
    int HD = (int)e->cfg.head_dim;
    int dsa_H = (int)e->cfg.dsa_n_heads;
    int dsa_D = (int)e->cfg.dsa_head_dim;
    int topk_dsa = (int)e->cfg.dsa_topk;
    int mqa_str = H * HD + 2 * HD + dsa_D + dsa_H;
    int k_off  = H * HD;
    int v_off  = k_off + HD;
    int ik_off = v_off + HD;
    int iw_off = ik_off + dsa_D;
    int kv_total = past_len + n_tok;
    int need_dsa = (kv_total > topk_dsa);

    /* Wave 1: x_mix -> mqa_in (plus idx_q_input_norm -> q_in_ln if DSA active) */
    if (n_tok > 8) {
        if (launch_f32_to_bf16(e, batch, e->x_mix, 0, e->x_bf16_a, n_tok, D) != 0) return -1;
        if (need_dsa) {
            PmArg qln[8] = {
                arg_int(D), arg_int(D), arg_int(0), arg_f32(e->dsa_norm_eps),
                arg_buf(e->x_mix, 0, (int64_t)n_tok * D),
                arg_w_u16(e, &br->idx_q_norm_w), arg_w_u16(e, &br->idx_q_norm_b),
                arg_buf(e->q_in_ln, 0, (int64_t)n_tok * D)
            };
            if (pm_launch(batch, e->k[NK_LAYERNORM_STRIDED], n_tok, 128, 128, qln, 8) != PM_OK) return -1;
        }
        pm_barrier(batch);
        if (launch_qmat(e, batch, &br->q_mqa_in, e->x_mix, 0, e->x_bf16_a, 1, e->mqa_in, 0, n_tok) != 0) return -1;
        if (need_dsa) {
            if (launch_f32_to_bf16(e, batch, e->q_in_ln, 0, e->x_bf16_b, n_tok, D) != 0) return -1;
        }
        pm_barrier(batch);
    } else {
        if (launch_qmat(e, batch, &br->q_mqa_in, e->x_mix, 0, e->x_bf16_a, 0, e->mqa_in, 0, n_tok) != 0) return -1;
        if (need_dsa) {
            PmArg qln[8] = {
                arg_int(D), arg_int(D), arg_int(0), arg_f32(e->dsa_norm_eps),
                arg_buf(e->x_mix, 0, (int64_t)n_tok * D),
                arg_w_u16(e, &br->idx_q_norm_w), arg_w_u16(e, &br->idx_q_norm_b),
                arg_buf(e->q_in_ln, 0, (int64_t)n_tok * D)
            };
            if (pm_launch(batch, e->k[NK_LAYERNORM_STRIDED], n_tok, 128, 128, qln, 8) != PM_OK) return -1;
        }
        pm_barrier(batch);
    }

    /* Wave 2: Fused K/V + LayerNorm(idx_k) BF16 cache store + concurrent idx_wq_b -> q_idx */
    {
        PmArg kvs[14] = {
            arg_int(past_len), arg_int(HD), arg_int(dsa_D), arg_int(mqa_str),
            arg_int(k_off), arg_int(v_off), arg_int(ik_off), arg_f32(e->dsa_norm_eps),
            arg_buf(e->mqa_in, 0, (int64_t)n_tok * mqa_str),
            arg_w_u16(e, &br->idx_k_norm_w), arg_w_u16(e, &br->idx_k_norm_b),
            arg_buf(br->k_cache, 0, (int64_t)e->max_seq * HD),
            arg_buf(br->v_cache, 0, (int64_t)e->max_seq * HD),
            arg_buf(br->k_idx_cache, 0, (int64_t)e->max_seq * dsa_D)
        };
        if (pm_launch(batch, e->k[NK_MQA_KV_STORE_BF16], n_tok, 256, 256, kvs, 14) != PM_OK) return -1;
        if (need_dsa) {
            if (launch_qmat(e, batch, &br->q_idx_wq_b, e->q_in_ln, 0, e->x_bf16_b, (n_tok > 8), e->q_idx, 0, n_tok) != 0) return -1;
        }
        pm_barrier(batch);
    }

    /* Wave 3: GPU-only DSA Lightning Indexer + exact 4-bit radix top-2048 (ZERO CPU syncs!) */
    if (need_dsa) {
        float wsc = 1.0f / sqrtf((float)(dsa_H * dsa_D));
        int64_t chunks = (kv_total + 63) / 64;
        int64_t dsa_items = (n_tok <= 4) ? chunks : ((int64_t)n_tok * chunks);
        PmArg da[10] = {
            arg_int(n_tok), arg_int(past_len), arg_int(kv_total),
            arg_int(mqa_str), arg_int(iw_off), arg_f32(wsc),
            arg_buf(e->q_idx, 0, (int64_t)n_tok * dsa_H * dsa_D),
            arg_buf(e->mqa_in, 0, (int64_t)n_tok * mqa_str),
            arg_buf(br->k_idx_cache, 0, (int64_t)e->max_seq * (dsa_D / 2)),
            arg_buf(e->dsa_scores, 0, (int64_t)n_tok * kv_total)
        };
        if (pm_launch(batch, e->k[NK_DSA_SCORES_WARP], dsa_items, 128, 128, da, 10) != PM_OK) return -1;
        pm_barrier(batch);

        PmArg ta[5] = {
            arg_int(past_len), arg_int(kv_total), arg_int(topk_dsa),
            arg_buf(e->dsa_scores, 0, (int64_t)n_tok * kv_total),
            arg_buf(e->dsa_topk_idx, 0, (int64_t)n_tok * topk_dsa)
        };
        if (pm_launch(batch, e->k[NK_DSA_TOPK], n_tok, 256, 256, ta, 5) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* Wave 4: Flash-Split NoPE MQA attention (16 heads fused per TG + coalesced uint4 KV loads!) */
    {
        int n_splits = (n_tok <= 8 && kv_total >= 64) ? NC_MQA_SPLITS : 1;
        int sp_h_groups = (H + 15) / 16;
        int rd_h_groups = (H + 7) / 8;
        PmArg aa[14] = {
            arg_int(past_len), arg_int(H), arg_int(HD), arg_int(mqa_str),
            arg_int(topk_dsa), arg_int(need_dsa ? 1 : 0), arg_int(n_splits),
            arg_buf(e->mqa_in, 0, (int64_t)n_tok * mqa_str),
            arg_buf(br->k_cache, 0, (int64_t)e->max_seq * (HD / 2)),
            arg_buf(br->v_cache, 0, (int64_t)e->max_seq * (HD / 2)),
            arg_buf(e->dsa_topk_idx, 0, (int64_t)n_tok * topk_dsa),
            arg_buf(e->mqa_split_ml, 0, 8 * H * NC_MQA_SPLITS * 2),
            arg_buf(e->mqa_split_acc, 0, 8 * H * NC_MQA_SPLITS * HD),
            arg_buf(e->attn_out, 0, (int64_t)n_tok * H * HD)
        };
        if (pm_launch(batch, e->k[NK_MQA_ATTN_SPLIT], (int64_t)n_tok * sp_h_groups * n_splits, 256, 256, aa, 14) != PM_OK) return -1;
        pm_barrier(batch);
        if (n_splits > 1) {
            PmArg ra[6] = {
                arg_int(H), arg_int(HD), arg_int(n_splits),
                arg_buf(e->mqa_split_ml, 0, 8 * H * NC_MQA_SPLITS * 2),
                arg_buf(e->mqa_split_acc, 0, 8 * H * NC_MQA_SPLITS * HD),
                arg_buf(e->attn_out, 0, (int64_t)n_tok * H * HD)
            };
            if (pm_launch(batch, e->k[NK_MQA_ATTN_REDUCE], (int64_t)n_tok * rd_h_groups, 256, 256, ra, 6) != PM_OK) return -1;
            pm_barrier(batch);
        }
    }

    /* Wave 5: wo -> u_mix (plus concurrent streams_pre -> x_sc when Shortcut MoE follows!) */
    if (n_tok > 8) {
        if (launch_f32_to_bf16(e, batch, e->attn_out, 0, e->x_bf16_a, n_tok, H * HD) != 0) return -1;
        pm_barrier(batch);
    }
    if (launch_qmat(e, batch, &br->q_wo, e->attn_out, 0, e->x_bf16_a, (n_tok > 8), e->u_mix, 0, n_tok) != 0) return -1;
    if (launch_sc_read) {
        PmArg sca[9] = {
            arg_int(D), arg_int(S), arg_int(0), arg_f32(e->rms_eps),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_w_u16(e, &br->sc_read_logit),
            arg_w_u16(e, &br->sc_pre_norm),
            arg_buf(e->x_sc,        0, (int64_t)n_tok * D)
        };
        if (pm_launch(batch, e->k[NK_WIDE_READ_RMSNORM_EX], n_tok, 256, 256, sca, 9) != PM_OK) return -1;
    }
    pm_barrier(batch);
    return 0;
}

static int encode_moe_sublayer(NcMetalEngine *e, PmBatch batch, NcBlockRuntime *br, int n_tok) {
    int D = (int)e->cfg.dim;
    int ne = (int)e->cfg.moe_num_experts;
    int tk = (int)e->cfg.moe_top_k;
    int e_lat = (int)e->cfg.moe_latent_dim;
    int e_hid = (int)e->cfg.moe_exp_hidden;
    int gd_str = ne + e_lat;

    /* Wave 1: shared_w1(x_ffn) -> h_sh AND gate_down(x_sc) -> gate_down */
    if (n_tok > 8) {
        if (launch_f32_to_bf16(e, batch, e->x_sc,  0, e->x_bf16_a, n_tok, D) != 0) return -1;
        if (launch_f32_to_bf16(e, batch, e->x_ffn, 0, e->x_bf16_b, n_tok, D) != 0) return -1;
        pm_barrier(batch);
        if (launch_qmat(e, batch, &br->q_shared_w1, e->x_ffn, 0, e->x_bf16_b, 1, e->h_sh,      0, n_tok) != 0) return -1;
        if (launch_qmat(e, batch, &br->q_gate_down, e->x_sc,  0, e->x_bf16_a, 1, e->gate_down, 0, n_tok) != 0) return -1;
        pm_barrier(batch);
    } else {
        if (launch_qmat(e, batch, &br->q_shared_w1, e->x_ffn, 0, e->x_bf16_b, 0, e->h_sh,      0, n_tok) != 0) return -1;
        if (launch_qmat(e, batch, &br->q_gate_down, e->x_sc,  0, e->x_bf16_a, 0, e->gate_down, 0, n_tok) != 0) return -1;
        pm_barrier(batch);
    }

    int64_t w1_blks = (int64_t)ne * e_hid * (e_lat / 32);
    int64_t w2_blks = (int64_t)ne * e_lat * (e_hid / 32);
    int64_t h_sh_elems = (int64_t)n_tok * e_hid;

    if (n_tok <= 8) {
        int up_gpe = (e_hid + 15) / 16;
        int dn_gpe = (e_lat + 15) / 16;
        int64_t w1_slot_elems = (int64_t)n_tok * tk * e_lat;
        int64_t h_exp_elems   = (int64_t)n_tok * tk * e_hid;
        PmArg cr_a[3] = { arg_int(h_sh_elems), arg_f32(e->clamp_scale), arg_buf(e->h_sh, 0, h_sh_elems) };
        PmArg rt_a[16] = {
            arg_int(ne), arg_int(tk), arg_int(n_tok), arg_int(gd_str),
            arg_int(up_gpe), arg_int(dn_gpe), arg_f32(e->routed_scale),
            arg_buf(e->gate_down, 0, (int64_t)n_tok * gd_str),
            arg_w_f32(e, &br->router_biases),
            arg_buf(e->topk_idx, 0, (int64_t)n_tok * tk),
            arg_buf(e->topk_w,   0, (int64_t)n_tok * tk),
            arg_buf(e->u_eids, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot, 0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,  0, 16),
            arg_buf(e->slot_out, 0, w1_slot_elems)
        };
        if (pm_launch(batch, e->k[NK_CLAMPED_RELU2], (h_sh_elems + 255) / 256, 256, 256, cr_a, 3) != PM_OK) return -1;
        if (pm_launch(batch, e->k[NK_MOE_ROUTE_PLAN_NB], 1 + n_tok, 256, 256, rt_a, 16) != PM_OK) return -1;
        pm_barrier(batch);

        /* Concurrently run shared_w2 AND native hardware-vectorized IQ4S W1 (~580 GB/s)! */
        if (launch_qmat(e, batch, &br->q_shared_w2, e->h_sh, 0, e->x_bf16_a, 0, e->u_shared, 0, n_tok) != 0) return -1;
        PmArg w1_a[12] = {
            arg_int(e_hid), arg_int(e_lat), arg_int(n_tok), arg_int(tk),
            arg_buf(br->w1_qs_buf, 0, w1_blks * 4),
            arg_buf(br->w1_ds_buf, 0, w1_blks),
            arg_buf(e->slot_out, 0, w1_slot_elems),
            arg_buf(e->u_eids, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot, 0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,  0, 16),
            arg_buf(e->h_exp,  0, h_exp_elems)
        };
        if (pm_launch_indirect(batch, e->k[NK_MOE_IQ4S_P1_NB], (int64_t)(n_tok * tk) * up_gpe,
                               e->u_cnt, 4, 128, w1_a, 12) != PM_OK) return -1;
        pm_barrier(batch);

        PmArg cr_exp[3] = { arg_int(h_exp_elems), arg_f32(e->clamp_scale), arg_buf(e->h_exp, 0, h_exp_elems) };
        if (pm_launch(batch, e->k[NK_CLAMPED_RELU2], (h_exp_elems + 255) / 256, 256, 256, cr_exp, 3) != PM_OK) return -1;
        pm_barrier(batch);

        PmArg w2_a[12] = {
            arg_int(e_lat), arg_int(e_hid), arg_int(n_tok), arg_int(tk),
            arg_buf(br->w2_qs_buf, 0, w2_blks * 4),
            arg_buf(br->w2_ds_buf, 0, w2_blks),
            arg_buf(e->h_exp,    0, h_exp_elems),
            arg_buf(e->u_eids,   0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask,   0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot,   0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,    0, 16),
            arg_buf(e->slot_out, 0, w1_slot_elems)
        };
        if (pm_launch_indirect(batch, e->k[NK_MOE_IQ4S_P1_NB], (int64_t)(n_tok * tk) * dn_gpe,
                               e->u_cnt, 16, 128, w2_a, 12) != PM_OK) return -1;
        pm_barrier(batch);
    } else {
        /* Grouped transposed FP16 hardware MMA (`am_sg_mma_f16_64x32x32`) IQ4S MoE prefill */
        int total_slots = n_tok * tk;
        int up_r_tiles  = (e_hid + 63) / 64;
        int dn_r_tiles  = (e_lat + 63) / 64;
        int max_tiles   = NC_MAX_EXPERTS + (total_slots / 32) + 1;

        PmArg cr_a[3] = { arg_int(h_sh_elems), arg_f32(e->clamp_scale), arg_buf(e->h_sh, 0, h_sh_elems) };
        PmArg rt_a[16] = {
            arg_int(ne), arg_int(tk), arg_int(n_tok), arg_int(gd_str),
            arg_int(0), arg_int(0), arg_f32(e->routed_scale),
            arg_buf(e->gate_down, 0, (int64_t)n_tok * gd_str),
            arg_w_f32(e, &br->router_biases),
            arg_buf(e->topk_idx, 0, total_slots),
            arg_buf(e->topk_w,   0, total_slots),
            arg_buf(e->u_eids, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot, 0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,  0, 16),
            arg_buf(e->slot_out, 0, 1)
        };
        if (pm_launch(batch, e->k[NK_CLAMPED_RELU2], (h_sh_elems + 255) / 256, 256, 256, cr_a, 3) != PM_OK) return -1;
        if (pm_launch(batch, e->k[NK_MOE_ROUTE_PLAN_NB], (n_tok + 7) / 8, 256, 256, rt_a, 16) != PM_OK) return -1;
        pm_barrier(batch);

        PmArg pl_a[12] = {
            arg_int(ne), arg_int(tk), arg_int(total_slots), arg_int(up_r_tiles), arg_int(dn_r_tiles),
            arg_buf(e->topk_idx,     0, total_slots),
            arg_buf(e->exp_off,      0, NC_MAX_EXPERTS),
            arg_buf(e->exp_cnt,      0, NC_MAX_EXPERTS),
            arg_buf(e->gather_tok,   0, total_slots),
            arg_buf(e->scatter_slot, 0, total_slots),
            arg_buf(e->tile_pack,    0, 4096),
            arg_buf(e->u_cnt,        0, 16)
        };
        if (pm_launch(batch, e->k[NK_MOE_PREFILL_PLAN], 1, 256, 256, pl_a, 12) != PM_OK) return -1;
        if (n_tok > 8) {
            if (launch_f32_to_bf16(e, batch, e->h_sh, 0, e->x_bf16_a, n_tok, e_hid) != 0) return -1;
        }
        pm_barrier(batch);

        if (launch_qmat(e, batch, &br->q_shared_w2, e->h_sh, 0, e->x_bf16_a, (n_tok > 8), e->u_shared, 0, n_tok) != 0) return -1;
        PmArg g1_a[17] = {
            arg_int(e_hid), arg_int(e_lat), arg_int(ne), arg_int(1),
            arg_int(gd_str), arg_int(ne), arg_f32(e->clamp_scale),
            arg_buf(br->w1_qs_buf,   0, w1_blks * 4),
            arg_buf(br->w1_ds_buf,   0, w1_blks),
            arg_buf(e->gate_down,    0, (int64_t)n_tok * gd_str),
            arg_buf(e->exp_off,      0, NC_MAX_EXPERTS),
            arg_buf(e->exp_cnt,      0, NC_MAX_EXPERTS),
            arg_buf(e->gather_tok,   0, total_slots),
            arg_buf(e->scatter_slot, 0, total_slots),
            arg_buf(e->tile_pack,    0, 4096),
            arg_buf(e->u_cnt,        0, 16),
            arg_buf(e->h_exp,        0, (int64_t)total_slots * e_hid)
        };
        if (pm_launch_indirect(batch, e->k[NK_MM_MOE_IQ4S_GROUPED], (int64_t)max_tiles * up_r_tiles,
                               e->u_cnt, 4, 128, g1_a, 17) != PM_OK) return -1;
        pm_barrier(batch);

        PmArg g2_a[17] = {
            arg_int(e_lat), arg_int(e_hid), arg_int(ne), arg_int(0),
            arg_int(e_hid), arg_int(0), arg_f32(e->clamp_scale),
            arg_buf(br->w2_qs_buf,   0, w2_blks * 4),
            arg_buf(br->w2_ds_buf,   0, w2_blks),
            arg_buf(e->h_exp,        0, (int64_t)total_slots * e_hid),
            arg_buf(e->exp_off,      0, NC_MAX_EXPERTS),
            arg_buf(e->exp_cnt,      0, NC_MAX_EXPERTS),
            arg_buf(e->gather_tok,   0, total_slots),
            arg_buf(e->scatter_slot, 0, total_slots),
            arg_buf(e->tile_pack,    0, 4096),
            arg_buf(e->u_cnt,        0, 16),
            arg_buf(e->slot_out,     0, (int64_t)total_slots * e_lat)
        };
        if (pm_launch_indirect(batch, e->k[NK_MM_MOE_IQ4S_GROUPED], (int64_t)max_tiles * dn_r_tiles,
                               e->u_cnt, 16, 128, g2_a, 17) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* Fused weighted slot combine + routed_expert_norm -> z_norm, then exp_up -> u_ffn */
    {
        PmArg cb_a[7] = {
            arg_int(tk), arg_int(e_lat), arg_f32(e->rms_eps),
            arg_buf(e->topk_w,   0, (int64_t)n_tok * tk),
            arg_buf(e->slot_out, 0, (int64_t)n_tok * tk * e_lat),
            arg_w_u16(e, &br->exp_norm),
            arg_buf(e->z_norm,   0, (int64_t)n_tok * e_lat)
        };
        if (pm_launch(batch, e->k[NK_MOE_COMBINE_RMSNORM], n_tok, 256, 256, cb_a, 7) != PM_OK) return -1;
        pm_barrier(batch);
    }
    if (launch_qmat(e, batch, &br->q_exp_up, e->z_norm, 0, e->x_bf16_a, 0, e->u_ffn, 0, n_tok) != 0) return -1;
    pm_barrier(batch);
    return 0;
}

static int encode_mqa_moe_fused_nb(NcMetalEngine *e, PmBatch batch, NcBlockRuntime *br,
                                   int past_len, int n_tok, int is_mtp,
                                   NcBlockRuntime *nbr, int next_save_pre);

static int encode_mtp_forward(NcMetalEngine *e, PmBatch batch,
                              PmBuffer tok_buf, int tok_off_elems,
                              PmBuffer h_buf, int h_off_elems,
                              int n_tok, int want_draft_out_slot) {
    if (!e->mtp.present || n_tok <= 0) return 0;
    if (e->mtp_pos + n_tok > e->max_seq) return -1;
    NcMtpRuntime *mt = &e->mtp;
    NcBlockRuntime *mb = &mt->blk;
    int D = (int)e->cfg.dim;

    /* 1. Fuse [mtp_norm_e(embed(tok)), mtp_norm_h(h_prev)] -> mtp_eh [n_tok, 2*D] */
    {
        PmArg fa[9] = {
            arg_int(n_tok), arg_int(D), arg_f32(e->rms_eps),
            arg_buf(tok_buf, (int64_t)tok_off_elems * (int64_t)sizeof(uint32_t), n_tok),
            arg_w_u16(e, &e->tok_emb),
            arg_buf(h_buf, (int64_t)h_off_elems * D * (int64_t)sizeof(float), (int64_t)n_tok * D),
            arg_w_u16(e, &mt->norm_e),
            arg_w_u16(e, &mt->norm_h),
            arg_buf(e->mtp_eh, 0, (int64_t)n_tok * 2 * D)
        };
        if (pm_launch(batch, e->k[NK_MTP_FUSE_IN], n_tok, 256, 256, fa, 9) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* 2. mtp_linear: mtp_eh [n_tok, 2*D] -> mtp_x [n_tok, D] */
    if (launch_qmat(e, batch, &mt->q_linear, e->mtp_eh, 0, e->x_bf16_a, 0, e->mtp_x, 0, n_tok) != 0) return -1;
    pm_barrier(batch);

    /* 3. Concurrently pre-norm attention_norm(mtp_x) -> x_mix AND shortcut_moe_pre_norm(mtp_x) -> x_sc */
    {
        PmArg an[5] = {
            arg_int(D), arg_f32(e->rms_eps),
            arg_buf(e->mtp_x, 0, (int64_t)n_tok * D),
            arg_w_u16(e, &mb->attn_norm),
            arg_buf(e->x_mix, 0, (int64_t)n_tok * D)
        };
        PmArg sn[5] = {
            arg_int(D), arg_f32(e->rms_eps),
            arg_buf(e->mtp_x, 0, (int64_t)n_tok * D),
            arg_w_u16(e, &mb->sc_pre_norm),
            arg_buf(e->x_sc, 0, (int64_t)n_tok * D)
        };
        if (pm_launch(batch, e->k[NK_RMSNORM_BF16], n_tok, 256, 256, an, 5) != PM_OK) return -1;
        if (pm_launch(batch, e->k[NK_RMSNORM_BF16], n_tok, 256, 256, sn, 5) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* 4-6. Co-scheduled Sparse MQA+DSA + Shortcut MoE when n_tok <= 8 */
    if (n_tok <= 8 && mb->q_wo.is_iq4 != 1) {
        if (encode_mqa_moe_fused_nb(e, batch, mb, e->mtp_pos, n_tok, 1, NULL, 0) != 0) return -1;
    } else {
        if (encode_mqa_sublayer(e, batch, mb, e->mtp_pos, n_tok, 0) != 0) return -1;
        PmArg fn[6] = {
            arg_int(D), arg_f32(e->rms_eps),
            arg_buf(e->mtp_x, 0, (int64_t)n_tok * D),
            arg_buf(e->u_mix, 0, (int64_t)n_tok * D),
            arg_w_u16(e, &mb->ffn_norm),
            arg_buf(e->x_ffn, 0, (int64_t)n_tok * D)
        };
        if (pm_launch(batch, e->k[NK_ADD_RMSNORM_BF16], n_tok, 256, 256, fn, 6) != PM_OK) return -1;
        pm_barrier(batch);
        if (encode_moe_sublayer(e, batch, mb, n_tok) != 0) return -1;
    }

    /* 7. mtp_x += u_ffn + u_shared; optionally mtp_normed = mtp_norm(mtp_x) */
    {
        int do_norm = (want_draft_out_slot >= 0) ? 1 : 0;
        PmArg on[8] = {
            arg_int(D), arg_int(do_norm), arg_f32(e->rms_eps),
            arg_buf(e->mtp_x,      0, (int64_t)n_tok * D),
            arg_buf(e->u_ffn,      0, (int64_t)n_tok * D),
            arg_buf(e->u_shared,   0, (int64_t)n_tok * D),
            arg_w_u16(e, &mt->norm_out),
            arg_buf(e->mtp_normed, 0, D)
        };
        if (pm_launch(batch, e->k[NK_ADD2_RMSNORM_BF16], n_tok, 256, 256, on, 8) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* 8. When drafting (`n_tok == 1`), project IQ4S draft_lm_head + GPU argmax -> draft_tok_buf[want_draft_out_slot] */
    if (want_draft_out_slot >= 0) {
        if (launch_qmat(e, batch, &e->q_draft_lm_head, e->mtp_normed, 0, e->x_bf16_a, 0, e->draft_logits, 0, 1) != 0) return -1;
        pm_barrier(batch);
        if (launch_argmax(e, batch, e->draft_logits, 0, 1, want_draft_out_slot) != 0) return -1;
        pm_barrier(batch);
    }

    e->mtp_pos += n_tok;
    return 0;
}

static int flush_pending_gpu_state(NcMetalEngine *e, PmBatch batch) {
    int D = (int)e->cfg.dim;
    int need_bar = 0;

    if (e->pending_vring_slot >= 0) {
        int slot = e->pending_vring_slot;
        int d_q = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_qk_head_dim);
        int d_k = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_qk_head_dim);
        int d_v = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_v_head_dim);
        int64_t st_el = e->cfg.gdp_n_heads * e->cfg.gdp_v_head_dim * e->cfg.gdp_qk_head_dim;
        int64_t cv_el = (int64_t)(d_q + d_k + d_v) * (e->cfg.gdp_conv_k - 1);
        for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
            NcBlockRuntime *br = &e->blocks[bi];
            if (br->spec.mixer_kind == 0) {
                PmArg sa[4] = { arg_int(st_el), arg_int(slot), arg_buf(br->gdp_vring, 0, 8 * st_el), arg_buf(br->gdp_state, 0, st_el) };
                PmArg ca[4] = { arg_int(cv_el), arg_int(slot), arg_buf(br->qkv_conv_vring, 0, 8 * cv_el), arg_buf(br->qkv_conv_state, 0, cv_el) };
                if (pm_launch(batch, e->k[NK_GDP_RESTORE_VRING], (st_el + 255) / 256, 256, 256, sa, 4) != PM_OK) return -1;
                if (pm_launch(batch, e->k[NK_GDP_RESTORE_VRING], (cv_el + 255) / 256, 256, 256, ca, 4) != PM_OK) return -1;
            }
        }
        e->pending_vring_slot = -1;
        need_bar = 1;
    }

    if (e->pending_h_slot >= 0) {
        PmBuffer h_src = e->mtp_post_norm ? e->h_final : e->h_raw_buf;
        PmArg ha[3] = {
            arg_int(D),
            arg_buf(h_src, (int64_t)e->pending_h_slot * D * (int64_t)sizeof(float), D),
            arg_buf(e->mtp_h_last, 0, D)
        };
        if (pm_launch(batch, e->k[NK_COPY_F32], (D + 255) / 256, 256, 256, ha, 3) != PM_OK) return -1;
        e->pending_h_slot = -1;
        need_bar = 1;
    }

    if (need_bar) pm_barrier(batch);

    if (e->pending_mtp_catchup > 0) {
        int n_cu = e->pending_mtp_catchup;
        e->pending_mtp_catchup = 0;
        memcpy(pm_contents(e->catchup_tok_buf), e->catchup_toks, (size_t)n_cu * sizeof(uint32_t));
        PmBuffer h_src = e->mtp_post_norm ? e->h_final : e->h_raw_buf;
        if (encode_mtp_forward(e, batch, e->catchup_tok_buf, 0, h_src, 0, n_cu, -1) != 0) return -1;
    }
    return 0;
}

struct NcStateSnap {
    int      pos;
    int      mtp_pos;
    int      n_gdp;
    size_t   gdp_bytes;
    size_t   conv_bytes;
    size_t   mtp_h_bytes;
    uint8_t *data;
};

NcStateSnap *nc_metal_snap_save(NcMetalEngine *e) {
    if (!e) return NULL;
    if (e->pending_vring_slot >= 0 || e->pending_h_slot >= 0 || e->pending_mtp_catchup > 0) {
        PmBatch fb = NULL;
        if (pm_begin_concurrent(&fb) != PM_OK) return NULL;
        if (flush_pending_gpu_state(e, fb) != 0) { pm_abort(fb); return NULL; }
        double gs = 0;
        if (pm_wait(fb, &gs) != PM_OK) return NULL;
    }
    NcStateSnap *s = (NcStateSnap *)calloc(1, sizeof(*s));
    if (!s) return NULL;
    int d_q = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_qk_head_dim);
    int d_k = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_qk_head_dim);
    int d_v = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_v_head_dim);
    s->pos = e->pos;
    s->mtp_pos = e->mtp_pos;
    s->n_gdp = (int)e->pat.n_gdp;
    s->gdp_bytes  = (size_t)e->cfg.gdp_n_heads * (size_t)e->cfg.gdp_v_head_dim * (size_t)e->cfg.gdp_qk_head_dim * sizeof(float);
    s->conv_bytes = (size_t)(d_q + d_k + d_v) * (size_t)(e->cfg.gdp_conv_k - 1) * sizeof(float);
    s->mtp_h_bytes = (size_t)e->cfg.dim * sizeof(float);
    size_t total = (size_t)s->n_gdp * (s->gdp_bytes + s->conv_bytes) + s->mtp_h_bytes;
    s->data = (uint8_t *)malloc(total);
    if (!s->data) { free(s); return NULL; }
    uint8_t *p = s->data;
    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        const NcBlockRuntime *br = &e->blocks[bi];
        if (br->spec.mixer_kind == 0) {
            memcpy(p, pm_contents(br->gdp_state), s->gdp_bytes);       p += s->gdp_bytes;
            memcpy(p, pm_contents(br->qkv_conv_state), s->conv_bytes); p += s->conv_bytes;
        }
    }
    memcpy(p, pm_contents(e->mtp_h_last), s->mtp_h_bytes);
    return s;
}

int nc_metal_snap_restore(NcMetalEngine *e, const NcStateSnap *s) {
    if (!e || !s || !s->data || s->n_gdp != (int)e->pat.n_gdp) return -1;
    const uint8_t *p = s->data;
    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        NcBlockRuntime *br = &e->blocks[bi];
        if (br->spec.mixer_kind == 0) {
            memcpy(pm_contents(br->gdp_state), p, s->gdp_bytes);       p += s->gdp_bytes;
            memcpy(pm_contents(br->qkv_conv_state), p, s->conv_bytes); p += s->conv_bytes;
        }
    }
    memcpy(pm_contents(e->mtp_h_last), p, s->mtp_h_bytes);
    e->pos = s->pos;
    e->mtp_pos = s->mtp_pos;
    e->pending_vring_slot = -1;
    e->pending_mtp_catchup = 0;
    e->pending_h_slot = -1;
    e->gpu_argmax_valid = 0;
    return 0;
}

void nc_metal_snap_free(NcStateSnap *s) {
    if (!s) return;
    free(s->data);
    free(s);
}

static int launch_wide_write_or_fuse(NcMetalEngine *e, PmBatch batch, int n_tok,
                                     int has_aux, PmBuffer upd_buf, PmBuffer aux_buf,
                                     const NcW *write_logit, const NcW *ret_logit,
                                     const NcW *next_read_logit, const NcW *next_norm_w,
                                     PmBuffer next_out_buf, int next_save_pre) {
    int D = (int)e->cfg.dim;
    int S = (int)e->cfg.n_streams;
    if (next_out_buf) {
        PmArg fa[15] = {
            arg_int(D), arg_int(S), arg_int(has_aux), arg_int(next_save_pre),
            arg_f32(e->max_forget), arg_f32(e->rms_eps),
            arg_buf(e->streams,     0, (int64_t)n_tok * S * D),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_buf(upd_buf,        0, (int64_t)n_tok * D),
            arg_buf(aux_buf,        0, (int64_t)n_tok * D),
            arg_w_u16(e, write_logit),
            arg_w_u16(e, ret_logit),
            arg_w_u16(e, next_read_logit),
            arg_w_u16(e, next_norm_w),
            arg_buf(next_out_buf,   0, (int64_t)n_tok * D)
        };
        if (pm_launch(batch, e->k[NK_WIDE_WRITE_READ_EX], n_tok, 256, 256, fa, 15) != PM_OK) return -1;
    } else {
        PmArg wa[9] = {
            arg_int(D), arg_int(S), arg_int(has_aux), arg_f32(e->max_forget),
            arg_buf(e->streams, 0, (int64_t)n_tok * S * D),
            arg_buf(upd_buf,    0, (int64_t)n_tok * D),
            arg_buf(aux_buf,    0, (int64_t)n_tok * D),
            arg_w_u16(e, write_logit),
            arg_w_u16(e, ret_logit)
        };
        if (pm_launch(batch, e->k[NK_WIDE_WRITE_EX], n_tok, 256, 256, wa, 9) != PM_OK) return -1;
    }
    pm_barrier(batch);
    return 0;
}

/* Co-scheduled MQA+DSA + Shortcut MoE (`n_tok <= 8`): overlaps DSA top-k, MQA reduce,
   and WideResidual norms concurrently with routed expert W1/W2 across disjoint buffers! */
static int encode_mqa_moe_fused_nb(NcMetalEngine *e, PmBatch batch, NcBlockRuntime *br,
                                   int past_len, int n_tok, int is_mtp,
                                   NcBlockRuntime *nbr, int next_save_pre) {
    int D = (int)e->cfg.dim;
    int S = (int)e->cfg.n_streams;
    int H = (int)e->cfg.n_heads;
    int HD = (int)e->cfg.head_dim;
    int dsa_H = (int)e->cfg.dsa_n_heads;
    int dsa_D = (int)e->cfg.dsa_head_dim;
    int topk_dsa = (int)e->cfg.dsa_topk;
    int mqa_str = H * HD + 2 * HD + dsa_D + dsa_H;
    int k_off  = H * HD;
    int v_off  = k_off + HD;
    int ik_off = v_off + HD;
    int iw_off = ik_off + dsa_D;
    int kv_total = past_len + n_tok;
    int need_dsa = (kv_total > topk_dsa);

    int ne = (int)e->cfg.moe_num_experts;
    int tk = (int)e->cfg.moe_top_k;
    int e_lat = (int)e->cfg.moe_latent_dim;
    int e_hid = (int)e->cfg.moe_exp_hidden;
    int gd_str = ne + e_lat;
    int up_gpe = (e_hid + 15) / 16;
    int dn_gpe = (e_lat + 15) / 16;
    int64_t w1_blks = (int64_t)ne * e_hid * (e_lat / 32);
    int64_t w2_blks = (int64_t)ne * e_lat * (e_hid / 32);
    int64_t w1_slot_elems = (int64_t)n_tok * tk * e_lat;
    int64_t h_exp_elems   = (int64_t)n_tok * tk * e_hid;
    int64_t h_sh_elems    = (int64_t)n_tok * e_hid;

    /* Wave 1: q_mqa_in (+ q_input_norm if DSA) || sc_read (when trunk block) */
    if (launch_qmat(e, batch, &br->q_mqa_in, e->x_mix, 0, e->x_bf16_a, 0, e->mqa_in, 0, n_tok) != 0) return -1;
    if (need_dsa) {
        PmArg qln[8] = {
            arg_int(D), arg_int(D), arg_int(0), arg_f32(e->dsa_norm_eps),
            arg_buf(e->x_mix, 0, (int64_t)n_tok * D),
            arg_w_u16(e, &br->idx_q_norm_w), arg_w_u16(e, &br->idx_q_norm_b),
            arg_buf(e->q_in_ln, 0, (int64_t)n_tok * D)
        };
        if (pm_launch(batch, e->k[NK_LAYERNORM_STRIDED], n_tok, 128, 128, qln, 8) != PM_OK) return -1;
    }
    if (!is_mtp) {
        PmArg sca[9] = {
            arg_int(D), arg_int(S), arg_int(0), arg_f32(e->rms_eps),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_w_u16(e, &br->sc_read_logit),
            arg_w_u16(e, &br->sc_pre_norm),
            arg_buf(e->x_sc,        0, (int64_t)n_tok * D)
        };
        if (pm_launch(batch, e->k[NK_WIDE_READ_RMSNORM_EX], n_tok, 256, 256, sca, 9) != PM_OK) return -1;
    }
    pm_barrier(batch);

    /* Wave 2: mqa_kv_store (+ idx_wq_b if DSA) || q_gate_down(x_sc) */
    {
        PmArg kvs[14] = {
            arg_int(past_len), arg_int(HD), arg_int(dsa_D), arg_int(mqa_str),
            arg_int(k_off), arg_int(v_off), arg_int(ik_off), arg_f32(e->dsa_norm_eps),
            arg_buf(e->mqa_in, 0, (int64_t)n_tok * mqa_str),
            arg_w_u16(e, &br->idx_k_norm_w), arg_w_u16(e, &br->idx_k_norm_b),
            arg_buf(br->k_cache, 0, (int64_t)e->max_seq * HD),
            arg_buf(br->v_cache, 0, (int64_t)e->max_seq * HD),
            arg_buf(br->k_idx_cache, 0, (int64_t)e->max_seq * dsa_D)
        };
        if (pm_launch(batch, e->k[NK_MQA_KV_STORE_BF16], n_tok, 256, 256, kvs, 14) != PM_OK) return -1;
        if (need_dsa) {
            if (launch_qmat(e, batch, &br->q_idx_wq_b, e->q_in_ln, 0, e->x_bf16_b, 0, e->q_idx, 0, n_tok) != 0) return -1;
        }
        if (launch_qmat(e, batch, &br->q_gate_down, e->x_sc, 0, e->x_bf16_a, 0, e->gate_down, 0, n_tok) != 0) return -1;
        pm_barrier(batch);
    }

    /* Wave 3: dsa_scores_warp (if DSA) || moe_route_plan_nb */
    if (need_dsa) {
        float wsc = 1.0f / sqrtf((float)(dsa_H * dsa_D));
        int64_t chunks = (kv_total + 63) / 64;
        int64_t dsa_items = (n_tok <= 4) ? chunks : ((int64_t)n_tok * chunks);
        PmArg da[10] = {
            arg_int(n_tok), arg_int(past_len), arg_int(kv_total),
            arg_int(mqa_str), arg_int(iw_off), arg_f32(wsc),
            arg_buf(e->q_idx, 0, (int64_t)n_tok * dsa_H * dsa_D),
            arg_buf(e->mqa_in, 0, (int64_t)n_tok * mqa_str),
            arg_buf(br->k_idx_cache, 0, (int64_t)e->max_seq * (dsa_D / 2)),
            arg_buf(e->dsa_scores, 0, (int64_t)n_tok * kv_total)
        };
        if (pm_launch(batch, e->k[NK_DSA_SCORES_WARP], dsa_items, 128, 128, da, 10) != PM_OK) return -1;
    }
    {
        PmArg rt_a[16] = {
            arg_int(ne), arg_int(tk), arg_int(n_tok), arg_int(gd_str),
            arg_int(up_gpe), arg_int(dn_gpe), arg_f32(e->routed_scale),
            arg_buf(e->gate_down, 0, (int64_t)n_tok * gd_str),
            arg_w_f32(e, &br->router_biases),
            arg_buf(e->topk_idx, 0, (int64_t)n_tok * tk),
            arg_buf(e->topk_w,   0, (int64_t)n_tok * tk),
            arg_buf(e->u_eids, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot, 0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,  0, 16),
            arg_buf(e->slot_out, 0, w1_slot_elems)
        };
        if (pm_launch(batch, e->k[NK_MOE_ROUTE_PLAN_NB], 1 + n_tok, 256, 256, rt_a, 16) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* Wave 4: dsa_topk (1..4 TGs) || moe_iq4s_p1_nb W1 (~9500 TGs saturating all 40 cores!) */
    if (need_dsa) {
        PmArg ta[5] = {
            arg_int(past_len), arg_int(kv_total), arg_int(topk_dsa),
            arg_buf(e->dsa_scores, 0, (int64_t)n_tok * kv_total),
            arg_buf(e->dsa_topk_idx, 0, (int64_t)n_tok * topk_dsa)
        };
        if (pm_launch(batch, e->k[NK_DSA_TOPK], n_tok, 256, 256, ta, 5) != PM_OK) return -1;
    }
    {
        PmArg w1_a[12] = {
            arg_int(e_hid), arg_int(e_lat), arg_int(n_tok), arg_int(tk),
            arg_buf(br->w1_qs_buf, 0, w1_blks * 4),
            arg_buf(br->w1_ds_buf, 0, w1_blks),
            arg_buf(e->slot_out, 0, w1_slot_elems),
            arg_buf(e->u_eids, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot, 0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,  0, 16),
            arg_buf(e->h_exp,  0, h_exp_elems)
        };
        if (pm_launch_indirect(batch, e->k[NK_MOE_IQ4S_P1_NB], (int64_t)(n_tok * tk) * up_gpe,
                               e->u_cnt, 4, 128, w1_a, 12) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* Wave 5: mqa_attn_split || clamped_relu2(h_exp) */
    int n_splits = (kv_total >= 64) ? ((n_tok == 1) ? NC_MQA_SPLITS : 16) : 1;
    {
        int sp_h_groups = (H + 15) / 16;
        PmArg aa[14] = {
            arg_int(past_len), arg_int(H), arg_int(HD), arg_int(mqa_str),
            arg_int(topk_dsa), arg_int(need_dsa ? 1 : 0), arg_int(n_splits),
            arg_buf(e->mqa_in, 0, (int64_t)n_tok * mqa_str),
            arg_buf(br->k_cache, 0, (int64_t)e->max_seq * (HD / 2)),
            arg_buf(br->v_cache, 0, (int64_t)e->max_seq * (HD / 2)),
            arg_buf(e->dsa_topk_idx, 0, (int64_t)n_tok * topk_dsa),
            arg_buf(e->mqa_split_ml, 0, 8 * H * NC_MQA_SPLITS * 2),
            arg_buf(e->mqa_split_acc, 0, 8 * H * NC_MQA_SPLITS * HD),
            arg_buf(e->attn_out, 0, (int64_t)n_tok * H * HD)
        };
        PmArg cr_exp[3] = { arg_int(h_exp_elems), arg_f32(e->clamp_scale), arg_buf(e->h_exp, 0, h_exp_elems) };
        if (pm_launch(batch, e->k[NK_MQA_ATTN_SPLIT], (int64_t)n_tok * sp_h_groups * n_splits, 256, 256, aa, 14) != PM_OK) return -1;
        if (pm_launch(batch, e->k[NK_CLAMPED_RELU2], (h_exp_elems + 255) / 256, 256, 256, cr_exp, 3) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* Wave 6: mqa_attn_reduce || moe_iq4s_p1_nb W2 */
    if (n_splits > 1) {
        int rd_h_groups = (H + 7) / 8;
        PmArg ra[6] = {
            arg_int(H), arg_int(HD), arg_int(n_splits),
            arg_buf(e->mqa_split_ml, 0, 8 * H * NC_MQA_SPLITS * 2),
            arg_buf(e->mqa_split_acc, 0, 8 * H * NC_MQA_SPLITS * HD),
            arg_buf(e->attn_out, 0, (int64_t)n_tok * H * HD)
        };
        if (pm_launch(batch, e->k[NK_MQA_ATTN_REDUCE], (int64_t)n_tok * rd_h_groups, 256, 256, ra, 6) != PM_OK) return -1;
    }
    {
        PmArg w2_a[12] = {
            arg_int(e_lat), arg_int(e_hid), arg_int(n_tok), arg_int(tk),
            arg_buf(br->w2_qs_buf, 0, w2_blks * 4),
            arg_buf(br->w2_ds_buf, 0, w2_blks),
            arg_buf(e->h_exp,    0, h_exp_elems),
            arg_buf(e->u_eids,   0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask,   0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot,   0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,    0, 16),
            arg_buf(e->slot_out, 0, w1_slot_elems)
        };
        if (pm_launch_indirect(batch, e->k[NK_MOE_IQ4S_P1_NB], (int64_t)(n_tok * tk) * dn_gpe,
                               e->u_cnt, 16, 128, w2_a, 12) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* Wave 7: q_wo(attn_out -> u_mix) || moe_combine_rmsnorm(slot_out -> z_norm) */
    if (launch_qmat(e, batch, &br->q_wo, e->attn_out, 0, e->x_bf16_a, 0, e->u_mix, 0, n_tok) != 0) return -1;
    {
        PmArg cb_a[7] = {
            arg_int(tk), arg_int(e_lat), arg_f32(e->rms_eps),
            arg_buf(e->topk_w,   0, (int64_t)n_tok * tk),
            arg_buf(e->slot_out, 0, w1_slot_elems),
            arg_w_u16(e, &br->exp_norm),
            arg_buf(e->z_norm,   0, (int64_t)n_tok * e_lat)
        };
        if (pm_launch(batch, e->k[NK_MOE_COMBINE_RMSNORM], n_tok, 256, 256, cb_a, 7) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* Wave 8: mixer residual->x_ffn || q_exp_up(z_norm -> u_ffn) */
    if (is_mtp) {
        PmArg fn[6] = {
            arg_int(D), arg_f32(e->rms_eps),
            arg_buf(e->mtp_x, 0, (int64_t)n_tok * D),
            arg_buf(e->u_mix, 0, (int64_t)n_tok * D),
            arg_w_u16(e, &br->ffn_norm),
            arg_buf(e->x_ffn, 0, (int64_t)n_tok * D)
        };
        if (pm_launch(batch, e->k[NK_ADD_RMSNORM_BF16], n_tok, 256, 256, fn, 6) != PM_OK) return -1;
    } else {
        PmArg fa[15] = {
            arg_int(D), arg_int(S), arg_int(0), arg_int(0),
            arg_f32(e->max_forget), arg_f32(e->rms_eps),
            arg_buf(e->streams,     0, (int64_t)n_tok * S * D),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_buf(e->u_mix,       0, (int64_t)n_tok * D),
            arg_buf(e->u_mix,       0, (int64_t)n_tok * D),
            arg_w_u16(e, &br->attn_write_logit),
            arg_w_u16(e, &br->attn_ret_logit),
            arg_w_u16(e, &br->ffn_read_logit),
            arg_w_u16(e, &br->ffn_norm),
            arg_buf(e->x_ffn,       0, (int64_t)n_tok * D)
        };
        if (pm_launch(batch, e->k[NK_WIDE_WRITE_READ_EX], n_tok, 256, 256, fa, 15) != PM_OK) return -1;
    }
    if (launch_qmat(e, batch, &br->q_exp_up, e->z_norm, 0, e->x_bf16_a, 0, e->u_ffn, 0, n_tok) != 0) return -1;
    pm_barrier(batch);

    /* Waves 9-11: shared expert W1 -> ReLU^2 -> W2 */
    if (launch_qmat(e, batch, &br->q_shared_w1, e->x_ffn, 0, e->x_bf16_b, 0, e->h_sh, 0, n_tok) != 0) return -1;
    pm_barrier(batch);
    {
        PmArg cr_a[3] = { arg_int(h_sh_elems), arg_f32(e->clamp_scale), arg_buf(e->h_sh, 0, h_sh_elems) };
        if (pm_launch(batch, e->k[NK_CLAMPED_RELU2], (h_sh_elems + 255) / 256, 256, 256, cr_a, 3) != PM_OK) return -1;
        pm_barrier(batch);
    }
    if (launch_qmat(e, batch, &br->q_shared_w2, e->h_sh, 0, e->x_bf16_a, 0, e->u_shared, 0, n_tok) != 0) return -1;
    pm_barrier(batch);

    if (!is_mtp) {
        if (launch_wide_write_or_fuse(e, batch, n_tok, 1, e->u_ffn, e->u_shared,
                                      &br->ffn_write_logit, &br->ffn_ret_logit,
                                      nbr ? &nbr->attn_read_logit : NULL,
                                      nbr ? &nbr->attn_norm : NULL,
                                      nbr ? e->x_mix : NULL, next_save_pre) != 0) return -1;
    }
    return 0;
}

/* Co-scheduled GDP + Shortcut MoE (`n_tok <= 8`): overlaps Shortcut MoE routing & W1/W2
   concurrently with GDP conv, recurrence, out_norm, and WideResidual updates! */
static int encode_gdp_moe_block_nb(NcMetalEngine *e, PmBatch batch, NcBlockRuntime *br,
                                   NcBlockRuntime *nbr, int n_tok, int save_vring, int next_save_pre) {
    int D = (int)e->cfg.dim;
    int S = (int)e->cfg.n_streams;
    int gdp_H  = (int)e->cfg.gdp_n_heads;
    int gdp_P  = (int)e->cfg.gdp_num_hh;
    int gdp_Dk = (int)e->cfg.gdp_qk_head_dim;
    int gdp_Dv = (int)e->cfg.gdp_v_head_dim;
    int d_q    = gdp_H * gdp_Dk;
    int d_k    = gdp_H * gdp_P * gdp_Dk;
    int d_v    = gdp_H * gdp_P * gdp_Dv;
    int d_o    = gdp_H * gdp_Dv;
    int d_conv = d_q + d_k + d_v;
    int gdp_proj_str = d_conv + d_o;
    int gdp_ab_str   = gdp_H + gdp_H * gdp_P;
    int z_off  = d_conv;
    int64_t st_el = (int64_t)gdp_H * gdp_Dv * gdp_Dk;
    int64_t cv_el = (int64_t)d_conv * (e->cfg.gdp_conv_k - 1);

    int ne = (int)e->cfg.moe_num_experts;
    int tk = (int)e->cfg.moe_top_k;
    int e_lat = (int)e->cfg.moe_latent_dim;
    int e_hid = (int)e->cfg.moe_exp_hidden;
    int gd_str = ne + e_lat;
    int up_gpe = (e_hid + 15) / 16;
    int dn_gpe = (e_lat + 15) / 16;
    int64_t w1_blks = (int64_t)ne * e_hid * (e_lat / 32);
    int64_t w2_blks = (int64_t)ne * e_lat * (e_hid / 32);
    int64_t w1_slot_elems = (int64_t)n_tok * tk * e_lat;
    int64_t h_exp_elems   = (int64_t)n_tok * tk * e_hid;
    int64_t h_sh_elems    = (int64_t)n_tok * e_hid;

    /* Wave 1: q_gdp_proj + q_gdp_ab || sc_read(streams_pre -> x_sc) */
    if (launch_qmat(e, batch, &br->q_gdp_proj, e->x_mix, 0, e->x_bf16_a, 0, e->gdp_in, 0, n_tok) != 0) return -1;
    if (launch_qmat(e, batch, &br->q_gdp_ab,   e->x_mix, 0, e->x_bf16_a, 0, e->gdp_ab, 0, n_tok) != 0) return -1;
    {
        PmArg sca[9] = {
            arg_int(D), arg_int(S), arg_int(0), arg_f32(e->rms_eps),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_w_u16(e, &br->sc_read_logit),
            arg_w_u16(e, &br->sc_pre_norm),
            arg_buf(e->x_sc,        0, (int64_t)n_tok * D)
        };
        if (pm_launch(batch, e->k[NK_WIDE_READ_RMSNORM_EX], n_tok, 256, 256, sca, 9) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* Wave 2: gdp_conv_silu || q_gate_down(x_sc -> gate_down) */
    {
        PmArg ca[9] = {
            arg_int(n_tok), arg_int(d_conv), arg_int(gdp_proj_str), arg_int(save_vring),
            arg_buf(e->gdp_in, 0, (int64_t)n_tok * gdp_proj_str),
            arg_buf(e->gdp_conv_w_buf, br->conv_w_u16_off * (int64_t)sizeof(uint16_t), (int64_t)d_conv * 4),
            arg_buf(br->qkv_conv_state, 0, cv_el),
            arg_buf(br->qkv_conv_vring, 0, 8 * cv_el),
            arg_buf(e->qkv_tilde, 0, (int64_t)n_tok * d_conv)
        };
        if (pm_launch(batch, e->k[NK_GDP_CONV_SILU_STRIDED], (d_conv + 127) / 128, 128, 128, ca, 9) != PM_OK) return -1;
        if (launch_qmat(e, batch, &br->q_gate_down, e->x_sc, 0, e->x_bf16_a, 0, e->gate_down, 0, n_tok) != 0) return -1;
        pm_barrier(batch);
    }

    /* Wave 3: gdp_recur || moe_route_plan_nb */
    {
        PmArg ga[16] = {
            arg_int(n_tok), arg_int(gdp_H), arg_int(gdp_P), arg_int(gdp_Dk), arg_int(gdp_Dv),
            arg_int(gdp_ab_str), arg_int(0), arg_int(gdp_H), arg_int(save_vring),
            arg_buf(e->qkv_tilde, 0, (int64_t)n_tok * d_conv),
            arg_buf(e->gdp_ab,    0, (int64_t)n_tok * gdp_ab_str),
            arg_w_u16(e, &br->a_log),
            arg_w_u16(e, &br->dt_bias),
            arg_buf(br->gdp_state, 0, st_el),
            arg_buf(br->gdp_vring, 0, 8 * st_el),
            arg_buf(e->o_gdp,     0, (int64_t)n_tok * d_o)
        };
        PmArg rt_a[16] = {
            arg_int(ne), arg_int(tk), arg_int(n_tok), arg_int(gd_str),
            arg_int(up_gpe), arg_int(dn_gpe), arg_f32(e->routed_scale),
            arg_buf(e->gate_down, 0, (int64_t)n_tok * gd_str),
            arg_w_f32(e, &br->router_biases),
            arg_buf(e->topk_idx, 0, (int64_t)n_tok * tk),
            arg_buf(e->topk_w,   0, (int64_t)n_tok * tk),
            arg_buf(e->u_eids, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot, 0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,  0, 16),
            arg_buf(e->slot_out, 0, w1_slot_elems)
        };
        if (pm_launch(batch, e->k[NK_GDP_RECUR_STRIDED], (int64_t)gdp_H * (gdp_Dv / 4), 128, 128, ga, 16) != PM_OK) return -1;
        if (pm_launch(batch, e->k[NK_MOE_ROUTE_PLAN_NB], 1 + n_tok, 256, 256, rt_a, 16) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* Wave 4: gdp_out_norm || moe_iq4s_p1_nb W1 */
    {
        PmArg na[9] = {
            arg_int(gdp_H), arg_int(gdp_Dv), arg_int(gdp_proj_str), arg_int(z_off), arg_f32(e->rms_eps),
            arg_buf(e->o_gdp,  0, (int64_t)n_tok * d_o),
            arg_buf(e->gdp_in, 0, (int64_t)n_tok * gdp_proj_str),
            arg_w_u16(e, &br->o_norm),
            arg_buf(e->u_gdp,  0, (int64_t)n_tok * d_o)
        };
        PmArg w1_a[12] = {
            arg_int(e_hid), arg_int(e_lat), arg_int(n_tok), arg_int(tk),
            arg_buf(br->w1_qs_buf, 0, w1_blks * 4),
            arg_buf(br->w1_ds_buf, 0, w1_blks),
            arg_buf(e->slot_out, 0, w1_slot_elems),
            arg_buf(e->u_eids, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask, 0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot, 0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,  0, 16),
            arg_buf(e->h_exp,  0, h_exp_elems)
        };
        if (pm_launch(batch, e->k[NK_GDP_OUT_NORM_STRIDED], (int64_t)n_tok * gdp_H, 64, 64, na, 9) != PM_OK) return -1;
        if (pm_launch_indirect(batch, e->k[NK_MOE_IQ4S_P1_NB], (int64_t)(n_tok * tk) * up_gpe,
                               e->u_cnt, 4, 128, w1_a, 12) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* Wave 5: q_wo(u_gdp -> u_mix) || clamped_relu2(h_exp) */
    if (launch_qmat(e, batch, &br->q_wo, e->u_gdp, 0, e->x_bf16_a, 0, e->u_mix, 0, n_tok) != 0) return -1;
    {
        PmArg cr_exp[3] = { arg_int(h_exp_elems), arg_f32(e->clamp_scale), arg_buf(e->h_exp, 0, h_exp_elems) };
        if (pm_launch(batch, e->k[NK_CLAMPED_RELU2], (h_exp_elems + 255) / 256, 256, 256, cr_exp, 3) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* Wave 6: wide_write_read(streams, u_mix -> x_ffn) || moe_iq4s_p1_nb W2 */
    {
        PmArg fa[15] = {
            arg_int(D), arg_int(S), arg_int(0), arg_int(0),
            arg_f32(e->max_forget), arg_f32(e->rms_eps),
            arg_buf(e->streams,     0, (int64_t)n_tok * S * D),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_buf(e->u_mix,       0, (int64_t)n_tok * D),
            arg_buf(e->u_mix,       0, (int64_t)n_tok * D),
            arg_w_u16(e, &br->attn_write_logit),
            arg_w_u16(e, &br->attn_ret_logit),
            arg_w_u16(e, &br->ffn_read_logit),
            arg_w_u16(e, &br->ffn_norm),
            arg_buf(e->x_ffn,       0, (int64_t)n_tok * D)
        };
        PmArg w2_a[12] = {
            arg_int(e_lat), arg_int(e_hid), arg_int(n_tok), arg_int(tk),
            arg_buf(br->w2_qs_buf, 0, w2_blks * 4),
            arg_buf(br->w2_ds_buf, 0, w2_blks),
            arg_buf(e->h_exp,    0, h_exp_elems),
            arg_buf(e->u_eids,   0, NC_MAX_EXPERTS),
            arg_buf(e->u_mask,   0, NC_MAX_EXPERTS),
            arg_buf(e->u_slot,   0, NC_MAX_EXPERTS * 8),
            arg_buf(e->u_cnt,    0, 16),
            arg_buf(e->slot_out, 0, w1_slot_elems)
        };
        if (pm_launch(batch, e->k[NK_WIDE_WRITE_READ_EX], n_tok, 256, 256, fa, 15) != PM_OK) return -1;
        if (pm_launch_indirect(batch, e->k[NK_MOE_IQ4S_P1_NB], (int64_t)(n_tok * tk) * dn_gpe,
                               e->u_cnt, 16, 128, w2_a, 12) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* Wave 7: q_shared_w1(x_ffn -> h_sh) || moe_combine_rmsnorm(slot_out -> z_norm) */
    if (launch_qmat(e, batch, &br->q_shared_w1, e->x_ffn, 0, e->x_bf16_b, 0, e->h_sh, 0, n_tok) != 0) return -1;
    {
        PmArg cb_a[7] = {
            arg_int(tk), arg_int(e_lat), arg_f32(e->rms_eps),
            arg_buf(e->topk_w,   0, (int64_t)n_tok * tk),
            arg_buf(e->slot_out, 0, w1_slot_elems),
            arg_w_u16(e, &br->exp_norm),
            arg_buf(e->z_norm,   0, (int64_t)n_tok * e_lat)
        };
        if (pm_launch(batch, e->k[NK_MOE_COMBINE_RMSNORM], n_tok, 256, 256, cb_a, 7) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* Wave 8: clamped_relu2(h_sh) || q_exp_up(z_norm -> u_ffn) */
    {
        PmArg cr_a[3] = { arg_int(h_sh_elems), arg_f32(e->clamp_scale), arg_buf(e->h_sh, 0, h_sh_elems) };
        if (pm_launch(batch, e->k[NK_CLAMPED_RELU2], (h_sh_elems + 255) / 256, 256, 256, cr_a, 3) != PM_OK) return -1;
        if (launch_qmat(e, batch, &br->q_exp_up, e->z_norm, 0, e->x_bf16_a, 0, e->u_ffn, 0, n_tok) != 0) return -1;
        pm_barrier(batch);
    }

    /* Wave 9: q_shared_w2(h_sh -> u_shared) */
    if (launch_qmat(e, batch, &br->q_shared_w2, e->h_sh, 0, e->x_bf16_a, 0, e->u_shared, 0, n_tok) != 0) return -1;
    pm_barrier(batch);

    /* Wave 10: Merge u_ffn + u_shared into streams (+ next block attn_norm) */
    return launch_wide_write_or_fuse(e, batch, n_tok, 1, e->u_ffn, e->u_shared,
                                     &br->ffn_write_logit, &br->ffn_ret_logit,
                                     nbr ? &nbr->attn_read_logit : NULL,
                                     nbr ? &nbr->attn_norm : NULL,
                                     nbr ? e->x_mix : NULL, next_save_pre);
}

/* Encode all 40 trunk blocks + optional wide readout (`readout_mode`: 0=none, 1=last_only, 2=all_tokens). */
static int encode_trunk_blocks(NcMetalEngine *e, PmBatch batch, PmBuffer tok_in_buf,
                               int past_len, int n_tok, int save_vring, int readout_mode) {
    int D = (int)e->cfg.dim;
    int S = (int)e->cfg.n_streams;
    int n_blocks = (int)e->pat.n_blocks;
    int gdp_H  = (int)e->cfg.gdp_n_heads;
    int gdp_P  = (int)e->cfg.gdp_num_hh;
    int gdp_Dk = (int)e->cfg.gdp_qk_head_dim;
    int gdp_Dv = (int)e->cfg.gdp_v_head_dim;
    int d_q    = gdp_H * gdp_Dk;
    int d_k    = gdp_H * gdp_P * gdp_Dk;
    int d_v    = gdp_H * gdp_P * gdp_Dv;
    int d_o    = gdp_H * gdp_Dv;
    int d_conv = d_q + d_k + d_v;
    int gdp_proj_str = d_conv + d_o;
    int gdp_ab_str   = gdp_H + gdp_H * gdp_P;
    int z_off  = d_conv;
    int f_hid  = (int)e->cfg.hidden_dim;
    int64_t st_el = (int64_t)gdp_H * gdp_Dv * gdp_Dk;
    int64_t cv_el = (int64_t)d_conv * (e->cfg.gdp_conv_k - 1);

    /* 1. Token embedding -> S wide-residual streams */
    {
        PmArg ea[6] = {
            arg_int(n_tok), arg_int(D), arg_int(S),
            arg_buf(tok_in_buf, 0, n_tok),
            arg_w_u16(e, &e->tok_emb),
            arg_buf(e->streams, 0, (int64_t)n_tok * S * D)
        };
        if (pm_launch(batch, e->k[NK_EMBED_BF16], n_tok, 256, 256, ea, 6) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* 1b. Initial WideResidualReader + attention_norm for Block 0 */
    if (n_blocks > 0) {
        NcBlockRuntime *br0 = &e->blocks[0];
        int save_pre0 = (br0->spec.ffn_kind == 2) ? 1 : 0;
        PmArg ra[9] = {
            arg_int(D), arg_int(S), arg_int(save_pre0), arg_f32(e->rms_eps),
            arg_buf(e->streams,     0, (int64_t)n_tok * S * D),
            arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
            arg_w_u16(e, &br0->attn_read_logit),
            arg_w_u16(e, &br0->attn_norm),
            arg_buf(e->x_mix,       0, (int64_t)n_tok * D)
        };
        if (pm_launch(batch, e->k[NK_WIDE_READ_RMSNORM_EX], n_tok, 256, 256, ra, 9) != PM_OK) return -1;
        pm_barrier(batch);
    }

    /* 2. 40 Hybrid Decoder Blocks (all inter-sublayer & inter-block WideResidual norms fused!) */
    for (int bi = 0; bi < n_blocks; bi++) {
        NcBlockRuntime *br = &e->blocks[bi];
        NcBlockRuntime *nbr = (bi + 1 < n_blocks) ? &e->blocks[bi + 1] : NULL;
        int next_save_pre = (nbr && nbr->spec.ffn_kind == 2) ? 1 : 0;

        if (n_tok <= 8 && br->spec.ffn_kind == 2 && br->q_wo.is_iq4 != 1) {
            if (br->spec.mixer_kind == 0) {
                if (encode_gdp_moe_block_nb(e, batch, br, nbr, n_tok, save_vring, next_save_pre) != 0) return -1;
            } else {
                if (encode_mqa_moe_fused_nb(e, batch, br, past_len, n_tok, 0, nbr, next_save_pre) != 0) return -1;
            }
            continue;
        }

        if (br->spec.mixer_kind == 0 /* GDP */) {
            if (n_tok > 8) {
                if (launch_f32_to_bf16(e, batch, e->x_mix, 0, e->x_bf16_a, n_tok, D) != 0) return -1;
                pm_barrier(batch);
                if (launch_qmat(e, batch, &br->q_gdp_proj, e->x_mix, 0, e->x_bf16_a, 1, e->gdp_in, 0, n_tok) != 0) return -1;
                if (launch_qmat(e, batch, &br->q_gdp_ab,   e->x_mix, 0, e->x_bf16_a, 1, e->gdp_ab, 0, n_tok) != 0) return -1;
                pm_barrier(batch);
            } else {
                if (launch_qmat(e, batch, &br->q_gdp_proj, e->x_mix, 0, e->x_bf16_a, 0, e->gdp_in, 0, n_tok) != 0) return -1;
                if (launch_qmat(e, batch, &br->q_gdp_ab,   e->x_mix, 0, e->x_bf16_a, 0, e->gdp_ab, 0, n_tok) != 0) return -1;
                pm_barrier(batch);
            }

            PmArg ca[9] = {
                arg_int(n_tok), arg_int(d_conv), arg_int(gdp_proj_str), arg_int(save_vring),
                arg_buf(e->gdp_in, 0, (int64_t)n_tok * gdp_proj_str),
                arg_buf(e->gdp_conv_w_buf, br->conv_w_u16_off * (int64_t)sizeof(uint16_t), (int64_t)d_conv * 4),
                arg_buf(br->qkv_conv_state, 0, cv_el),
                arg_buf(br->qkv_conv_vring, 0, 8 * cv_el),
                arg_buf(e->qkv_tilde, 0, (int64_t)n_tok * d_conv)
            };
            if (pm_launch(batch, e->k[NK_GDP_CONV_SILU_STRIDED], (d_conv + 127) / 128, 128, 128, ca, 9) != PM_OK) return -1;
            pm_barrier(batch);

            PmArg ga[16] = {
                arg_int(n_tok), arg_int(gdp_H), arg_int(gdp_P), arg_int(gdp_Dk), arg_int(gdp_Dv),
                arg_int(gdp_ab_str), arg_int(0), arg_int(gdp_H), arg_int(save_vring),
                arg_buf(e->qkv_tilde, 0, (int64_t)n_tok * d_conv),
                arg_buf(e->gdp_ab,    0, (int64_t)n_tok * gdp_ab_str),
                arg_w_u16(e, &br->a_log),
                arg_w_u16(e, &br->dt_bias),
                arg_buf(br->gdp_state, 0, st_el),
                arg_buf(br->gdp_vring, 0, 8 * st_el),
                arg_buf(e->o_gdp,     0, (int64_t)n_tok * d_o)
            };
            if (pm_launch(batch, e->k[NK_GDP_RECUR_STRIDED], (int64_t)gdp_H * (gdp_Dv / 4), 128, 128, ga, 16) != PM_OK) return -1;
            pm_barrier(batch);

            PmArg na[9] = {
                arg_int(gdp_H), arg_int(gdp_Dv), arg_int(gdp_proj_str), arg_int(z_off), arg_f32(e->rms_eps),
                arg_buf(e->o_gdp,  0, (int64_t)n_tok * d_o),
                arg_buf(e->gdp_in, 0, (int64_t)n_tok * gdp_proj_str),
                arg_w_u16(e, &br->o_norm),
                arg_buf(e->u_gdp,  0, (int64_t)n_tok * d_o)
            };
            if (pm_launch(batch, e->k[NK_GDP_OUT_NORM_STRIDED], (int64_t)n_tok * gdp_H, 64, 64, na, 9) != PM_OK) return -1;
            pm_barrier(batch);

            if (n_tok > 8) {
                if (launch_f32_to_bf16(e, batch, e->u_gdp, 0, e->x_bf16_a, n_tok, d_o) != 0) return -1;
                pm_barrier(batch);
            }
            if (launch_qmat(e, batch, &br->q_wo, e->u_gdp, 0, e->x_bf16_a, (n_tok > 8), e->u_mix, 0, n_tok) != 0) return -1;
            if (br->spec.ffn_kind == 2) {
                PmArg sca[9] = {
                    arg_int(D), arg_int(S), arg_int(0), arg_f32(e->rms_eps),
                    arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
                    arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
                    arg_w_u16(e, &br->sc_read_logit),
                    arg_w_u16(e, &br->sc_pre_norm),
                    arg_buf(e->x_sc,        0, (int64_t)n_tok * D)
                };
                if (pm_launch(batch, e->k[NK_WIDE_READ_RMSNORM_EX], n_tok, 256, 256, sca, 9) != PM_OK) return -1;
            }
            pm_barrier(batch);
        } else {
            if (encode_mqa_sublayer(e, batch, br, past_len, n_tok, (br->spec.ffn_kind == 2)) != 0) return -1;
        }

        if (br->spec.ffn_kind == 0 /* Mixer-only block */) {
            if (launch_wide_write_or_fuse(e, batch, n_tok, 0, e->u_mix, e->u_mix,
                                          &br->attn_write_logit, &br->attn_ret_logit,
                                          nbr ? &nbr->attn_read_logit : NULL,
                                          nbr ? &nbr->attn_norm : NULL,
                                          nbr ? e->x_mix : NULL, next_save_pre) != 0) return -1;
            continue;
        }

        /* Fuse Mixer WideResidualWriter + FFN WideResidualReader -> x_ffn */
        if (launch_wide_write_or_fuse(e, batch, n_tok, 0, e->u_mix, e->u_mix,
                                      &br->attn_write_logit, &br->attn_ret_logit,
                                      &br->ffn_read_logit, &br->ffn_norm,
                                      e->x_ffn, 0) != 0) return -1;

        if (br->spec.ffn_kind == 1 /* Dense */) {
            if (launch_qmat(e, batch, &br->q_dense_w1, e->x_ffn, 0, e->x_bf16_a, 0, e->dense_h, 0, n_tok) != 0) return -1;
            pm_barrier(batch);
            {
                int64_t dh_el = (int64_t)n_tok * f_hid;
                PmArg cra[3] = { arg_int(dh_el), arg_f32(e->clamp_scale), arg_buf(e->dense_h, 0, dh_el) };
                if (pm_launch(batch, e->k[NK_CLAMPED_RELU2], (dh_el + 255) / 256, 256, 256, cra, 3) != PM_OK) return -1;
                pm_barrier(batch);
            }
            if (launch_qmat(e, batch, &br->q_dense_w2, e->dense_h, 0, e->x_bf16_a, 0, e->u_ffn, 0, n_tok) != 0) return -1;
            pm_barrier(batch);

            if (launch_wide_write_or_fuse(e, batch, n_tok, 0, e->u_ffn, e->u_ffn,
                                          &br->ffn_write_logit, &br->ffn_ret_logit,
                                          nbr ? &nbr->attn_read_logit : NULL,
                                          nbr ? &nbr->attn_norm : NULL,
                                          nbr ? e->x_mix : NULL, next_save_pre) != 0) return -1;
        } else if (br->spec.ffn_kind == 2 /* Shortcut MoE */) {
            if (encode_moe_sublayer(e, batch, br, n_tok) != 0) return -1;

            if (launch_wide_write_or_fuse(e, batch, n_tok, 1, e->u_ffn, e->u_shared,
                                          &br->ffn_write_logit, &br->ffn_ret_logit,
                                          nbr ? &nbr->attn_read_logit : NULL,
                                          nbr ? &nbr->attn_norm : NULL,
                                          nbr ? e->x_mix : NULL, next_save_pre) != 0) return -1;
        }
    }

    if (readout_mode == 2) {
        PmArg ro[8] = {
            arg_int(D), arg_int(S), arg_f32(e->rms_eps),
            arg_buf(e->streams,   0, (int64_t)n_tok * S * D),
            arg_w_u16(e, &e->final_read_logit),
            arg_w_u16(e, &e->final_norm),
            arg_buf(e->h_raw_buf, 0, (int64_t)n_tok * D),
            arg_buf(e->h_final,   0, (int64_t)n_tok * D)
        };
        if (pm_launch(batch, e->k[NK_WIDE_READOUT_RAW], n_tok, 256, 256, ro, 8) != PM_OK) return -1;
        pm_barrier(batch);
    } else if (readout_mode == 1) {
        int64_t st_off = (int64_t)(n_tok - 1) * S * D * (int64_t)sizeof(float);
        PmArg ro[8] = {
            arg_int(D), arg_int(S), arg_f32(e->rms_eps),
            arg_buf(e->streams, st_off, (int64_t)S * D),
            arg_w_u16(e, &e->final_read_logit),
            arg_w_u16(e, &e->final_norm),
            arg_buf(e->h_raw_buf, 0, D),
            arg_buf(e->h_final,   0, D)
        };
        if (pm_launch(batch, e->k[NK_WIDE_READOUT_RAW], 1, 256, 256, ro, 8) != PM_OK) return -1;
        pm_barrier(batch);
    }
    return 0;
}

/* Forward a single chunk of <= prefill_chunk tokens. */
static int forward_chunk(NcMetalEngine *e, const uint32_t *toks, int n_tok,
                         int want_logits, double *gpu_sec_out, char *err, size_t err_cap) {
    if (e->pos + n_tok > e->max_seq) {
        if (err) snprintf(err, err_cap, "context overflow: pos=%d + n_tok=%d > max_seq=%d", e->pos, n_tok, e->max_seq);
        return -1;
    }

    int D = (int)e->cfg.dim;
    int past_len = e->pos;
    int keep_mtp = e->mtp.present ? 1 : 0;
    int readout_mode = keep_mtp ? 2 : (want_logits ? 1 : 0);

    PmBatch batch = NULL;
    if (pm_begin_concurrent(&batch) != PM_OK) {
        if (err) snprintf(err, err_cap, "pm_begin_concurrent failed: %s", pm_log());
        return -1;
    }

    if (flush_pending_gpu_state(e, batch) != 0) goto fail_batch;
    memcpy(pm_contents(e->tok_buf), toks, (size_t)n_tok * sizeof(uint32_t));

    if (encode_trunk_blocks(e, batch, e->tok_buf, past_len, n_tok, 0, readout_mode) != 0) goto fail_batch;

    /* Keep MTP KV cache & mtp_h_last synchronized (`e->mtp_pos == e->pos + n_tok - 1`) */
    if (keep_mtp) {
        PmBuffer h_src = e->mtp_post_norm ? e->h_final : e->h_raw_buf;
        if (past_len == 0) {
            if (n_tok > 1) {
                if (encode_mtp_forward(e, batch, e->tok_buf, 1, h_src, 0, n_tok - 1, -1) != 0) goto fail_batch;
            }
        } else {
            PmArg c0[3] = { arg_int(D), arg_buf(e->mtp_h_last, 0, D), arg_buf(e->mtp_h_in, 0, D) };
            if (pm_launch(batch, e->k[NK_COPY_F32], (D + 255) / 256, 256, 256, c0, 3) != PM_OK) goto fail_batch;
            if (n_tok > 1) {
                int64_t rest = (int64_t)(n_tok - 1) * D;
                PmArg cr[3] = { arg_int(rest), arg_buf(h_src, 0, rest), arg_buf(e->mtp_h_in, (int64_t)D * (int64_t)sizeof(float), rest) };
                if (pm_launch(batch, e->k[NK_COPY_F32], (rest + 255) / 256, 256, 256, cr, 3) != PM_OK) goto fail_batch;
            }
            pm_barrier(batch);
            if (encode_mtp_forward(e, batch, e->tok_buf, 0, e->mtp_h_in, 0, n_tok, -1) != 0) goto fail_batch;
        }
        PmArg cl[3] = {
            arg_int(D),
            arg_buf(h_src, (int64_t)(n_tok - 1) * D * (int64_t)sizeof(float), D),
            arg_buf(e->mtp_h_last, 0, D)
        };
        if (pm_launch(batch, e->k[NK_COPY_F32], (D + 255) / 256, 256, 256, cl, 3) != PM_OK) goto fail_batch;
        pm_barrier(batch);
    }

    if (want_logits) {
        int64_t hf_off = keep_mtp ? ((int64_t)(n_tok - 1) * D * (int64_t)sizeof(float)) : 0;
        if (launch_qmat(e, batch, &e->q_lm_head, e->h_final, hf_off, e->x_bf16_a, 0, e->logits, 0, 1) != 0) goto fail_batch;
        pm_barrier(batch);
        if (launch_argmax(e, batch, e->logits, 0, 1, 8) != 0) goto fail_batch;
        e->logits_row_off = 0;
        e->gpu_argmax_valid = 1;
    } else {
        e->gpu_argmax_valid = 0;
    }

    {
        double gs = 0;
        if (pm_wait(batch, &gs) != PM_OK) {
            if (err) snprintf(err, err_cap, "pm_wait failed: %s", pm_log());
            return -1;
        }
        if (gpu_sec_out) *gpu_sec_out += gs;
    }
    e->pos += n_tok;
    return 0;

fail_batch:
    if (batch) pm_abort(batch);
    if (err) snprintf(err, err_cap, "Metal launch failed: %s", pm_log());
    return -1;
}

int nc_metal_forward_cb(NcMetalEngine *e, const uint32_t *toks, int n_tok,
                        int want_logits, NcProgressCb cb, void *cb_ctx,
                        double *gpu_sec_out, char *err, size_t err_cap) {
    if (!e || !toks || n_tok <= 0) return -1;
    if (gpu_sec_out) *gpu_sec_out = 0.0;
    int off = 0;
    while (off < n_tok) {
        int ch = n_tok - off;
        if (ch > e->prefill_chunk) ch = e->prefill_chunk;
        int is_last = (off + ch == n_tok);
        if (forward_chunk(e, toks + off, ch, (want_logits && is_last) ? 1 : 0,
                          gpu_sec_out, err, err_cap) != 0) {
            return -1;
        }
        off += ch;
        if (cb && !is_last) {
            if (cb(off, n_tok, cb_ctx) != 0) return -2;
        }
    }
    return 0;
}

int nc_metal_forward(NcMetalEngine *e, const uint32_t *toks, int n_tok,
                     int want_logits, double *gpu_sec_out, char *err, size_t err_cap) {
    return nc_metal_forward_cb(e, toks, n_tok, want_logits, NULL, NULL, gpu_sec_out, err, err_cap);
}

const float *nc_metal_logits(const NcMetalEngine *e) {
    if (!e || !e->logits) return NULL;
    return (const float *)pm_contents(e->logits) + (size_t)e->logits_row_off * (size_t)e->cfg.vocab_size;
}

/* ---- Sampling & Lossless Speculative MTP Verification ---- */
static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = (s && *s) ? *s : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    if (s) *s = x;
    return x * 2685821657736338717ULL;
}

static double rand_u01(uint64_t *s) {
    return (double)(xorshift64(s) >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct { float p; uint32_t id; } NcProb;
static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const NcProb *)a)->p, pb = ((const NcProb *)b)->p;
    if (pb != pa) return (pb > pa) - (pb < pa);
    uint32_t ia = ((const NcProb *)a)->id, ib = ((const NcProb *)b)->id;
    return (ia > ib) - (ia < ib);
}

/* Stochastic sample (or point-mass draft rejection check when `draft_tok >= 0`).
   If `draft_tok >= 0` and accepted, sets `*accepted_draft = 1` and returns `draft_tok`.
   Otherwise sets `*accepted_draft = 0` and samples from the exact residual distribution! */
static uint32_t sample_logits_stochastic(const float *logits, int V, float temperature,
                                         float top_p, float min_p, uint64_t *rng_state,
                                         int draft_tok, int *accepted_draft) {
    if (accepted_draft) *accepted_draft = 0;
    float max_l = -1.0e30f;
    uint32_t best = 0;
    for (int i = 0; i < V; i++) {
        if (logits[i] > max_l) { max_l = logits[i]; best = (uint32_t)i; }
    }
    if (temperature <= 1.0e-5f) {
        if (draft_tok >= 0 && (uint32_t)draft_tok == best && accepted_draft) *accepted_draft = 1;
        return best;
    }

    float inv_t = 1.0f / temperature;
    float eff_min_p = (min_p > 0.0f) ? min_p : 1.0e-7f;
    float min_logit = max_l + logf(eff_min_p) / inv_t;
    int cap = 8192;
    NcProb *cand = (NcProb *)malloc((size_t)cap * sizeof(NcProb));
    if (!cand) return best;
    int nc = 0;
    double sum_all = 0.0;
    for (int i = 0; i < V; i++) {
        float l = logits[i];
        if (l >= min_logit) {
            if (nc >= cap) {
                int ncap = cap * 2;
                NcProb *ni = (NcProb *)realloc(cand, (size_t)ncap * sizeof(NcProb));
                if (!ni) break;
                cand = ni;
                cap = ncap;
            }
            float pr = expf((l - max_l) * inv_t);
            cand[nc].p = pr;
            cand[nc].id = (uint32_t)i;
            nc++;
            sum_all += pr;
        }
    }
    if (nc == 0 || sum_all <= 0.0) { free(cand); return best; }
    qsort(cand, (size_t)nc, sizeof(NcProb), cmp_prob_desc);

    double keep_sum = 0.0;
    int keep = nc;
    double target_mass = (top_p > 0.0f && top_p < 1.0f) ? (double)top_p * sum_all : sum_all;
    for (int i = 0; i < nc; i++) {
        keep_sum += cand[i].p;
        if (keep_sum >= target_mass) { keep = i + 1; break; }
    }

    if (draft_tok >= 0) {
        double m_d = 0.0;
        int d_idx = -1;
        for (int i = 0; i < keep; i++) {
            if (cand[i].id == (uint32_t)draft_tok) { m_d = cand[i].p; d_idx = i; break; }
        }
        double p_d = (keep_sum > 0.0) ? (m_d / keep_sum) : 0.0;
        if (rand_u01(rng_state) < p_d) {
            if (accepted_draft) *accepted_draft = 1;
            free(cand);
            return (uint32_t)draft_tok;
        }
        /* Rejected: sample from exact residual distribution P(x | x != draft_tok) */
        if (d_idx >= 0) {
            keep_sum -= cand[d_idx].p;
            cand[d_idx].p = 0.0f;
        }
        if (keep_sum <= 0.0) {
            free(cand);
            if (accepted_draft) *accepted_draft = 1;
            return (uint32_t)draft_tok;
        }
    }

    double r = rand_u01(rng_state) * keep_sum;
    double acc = 0.0;
    uint32_t chosen = cand[0].id;
    for (int i = 0; i < keep; i++) {
        if (cand[i].p <= 0.0f) continue;
        acc += cand[i].p;
        if (acc >= r) { chosen = cand[i].id; break; }
    }
    free(cand);
    return chosen;
}

uint32_t nc_metal_sample(const NcMetalEngine *e, float temperature, float top_p,
                         float min_p, uint64_t *rng_state) {
    if (!e) return 0;
    if (temperature <= 1.0e-5f && e->gpu_argmax_valid) {
        const uint32_t *dt = (const uint32_t *)pm_contents(e->draft_tok_buf);
        return dt[8 + e->logits_row_off];
    }
    return sample_logits_stochastic(nc_metal_logits(e), (int)e->cfg.vocab_size,
                                    temperature, top_p, min_p, rng_state, -1, NULL);
}

int nc_metal_step_spec(NcMetalEngine *e, uint32_t in_tok, int max_new_toks,
                       float temperature, float top_p, float min_p, uint64_t *rng_state,
                       uint32_t *out_toks, int *accepted_out,
                       double *gpu_sec_out, char *err, size_t err_cap) {
    if (!e || !out_toks || max_new_toks <= 0) return -1;
    if (accepted_out) *accepted_out = 0;

    int depth = (e->mtp.present && e->mtp_depth > 0 && e->pos > 0) ? e->mtp_depth : 0;
    if (max_new_toks - 1 < depth) depth = max_new_toks - 1;
    if (e->pos + 1 + depth > e->max_seq) depth = e->max_seq - 1 - e->pos;
    if (depth < 0) {
        if (err) snprintf(err, err_cap, "context overflow at pos=%d (max_seq=%d)", e->pos, e->max_seq);
        return -1;
    }

    if (depth == 0) {
        double gs = 0;
        if (nc_metal_forward(e, &in_tok, 1, 1, &gs, err, err_cap) != 0) return -1;
        if (gpu_sec_out) *gpu_sec_out = gs;
        out_toks[0] = nc_metal_sample(e, temperature, top_p, min_p, rng_state);
        return 1;
    }

    int B = 1 + depth;
    int D = (int)e->cfg.dim;
    int V = (int)e->cfg.vocab_size;
    int greedy = (temperature <= 1.0e-5f) ? 1 : 0;

    PmBatch batch = NULL;
    if (pm_begin_concurrent(&batch) != PM_OK) {
        if (err) snprintf(err, err_cap, "pm_begin_concurrent(spec) failed: %s", pm_log());
        return -1;
    }

    /* 1. Flush any deferred vring rollback + MTP KV catchup from previous step (0 extra CPU syncs!) */
    if (flush_pending_gpu_state(e, batch) != 0) goto fail_spec;

    uint32_t *dt_ptr = (uint32_t *)pm_contents(e->draft_tok_buf);
    dt_ptr[0] = in_tok;
    int base_mtp_pos = e->mtp_pos; /* == e->pos - 1 */

    /* 2. Autoregressively draft `depth` tokens on GPU using `mtp_layers.0` + Q4S draft LM head */
    for (int d = 0; d < depth; d++) {
        PmBuffer h_in = (d == 0) ? e->mtp_h_last : (e->mtp_post_norm ? e->mtp_normed : e->mtp_x);
        if (encode_mtp_forward(e, batch, e->draft_tok_buf, d, h_in, 0, 1, 1 + d) != 0) goto fail_spec;
    }
    /* Step d=0 wrote exact (in_tok, mtp_h_last) at base_mtp_pos; d>=1 were speculative */
    e->mtp_pos = base_mtp_pos + 1;

    /* 3. Verify all B = 1 + depth tokens `[in_tok, d_1, ..., d_depth]` in 1 trunk pass! */
    if (encode_trunk_blocks(e, batch, e->draft_tok_buf, e->pos, B, 1 /* save_vring */, 2 /* readout all */) != 0) goto fail_spec;

    if (launch_qmat(e, batch, &e->q_lm_head, e->h_final, 0, e->x_bf16_a, 0, e->logits, 0, B) != 0) goto fail_spec;
    if (greedy) {
        pm_barrier(batch);
        if (launch_argmax(e, batch, e->logits, 0, B, 8) != 0) goto fail_spec;
    }

    {
        double gs = 0;
        if (pm_wait(batch, &gs) != PM_OK) {
            if (err) snprintf(err, err_cap, "pm_wait(spec) failed: %s", pm_log());
            return -1;
        }
        if (gpu_sec_out) *gpu_sec_out = gs;
    }

    /* 4. Lossless verification (exact GPU argmax match for temp=0, exact residual rejection for temp>0) */
    int a = 0;
    uint32_t bonus_tok = 0;
    const float *log_base = (const float *)pm_contents(e->logits);

    if (greedy) {
        for (int k = 0; k < depth; k++) {
            uint32_t d_tok = dt_ptr[1 + k];
            uint32_t t_tok = dt_ptr[8 + k];
            if (t_tok == d_tok) {
                out_toks[a++] = d_tok;
            } else {
                bonus_tok = t_tok;
                break;
            }
        }
        if (a == depth) bonus_tok = dt_ptr[8 + depth];
    } else {
        for (int k = 0; k < depth; k++) {
            uint32_t d_tok = dt_ptr[1 + k];
            int acc_k = 0;
            uint32_t s_tok = sample_logits_stochastic(log_base + (size_t)k * (size_t)V, V,
                                                      temperature, top_p, min_p, rng_state,
                                                      (int)d_tok, &acc_k);
            if (acc_k) {
                out_toks[a++] = d_tok;
            } else {
                bonus_tok = s_tok;
                break;
            }
        }
        if (a == depth) {
            bonus_tok = sample_logits_stochastic(log_base + (size_t)depth * (size_t)V, V,
                                                 temperature, top_p, min_p, rng_state, -1, NULL);
        }
    }
    out_toks[a] = bonus_tok;

    /* 5. Schedule deferred GPU rollback + MTP catchup for next step (zero extra command buffers!) */
    e->pending_vring_slot = (a < depth) ? a : -1;
    e->pending_mtp_catchup = a;
    for (int i = 0; i < a; i++) e->catchup_toks[i] = out_toks[i];
    e->pending_h_slot = a;
    e->pos += 1 + a;
    e->logits_row_off = a;
    e->gpu_argmax_valid = greedy;
    (void)D;
    if (accepted_out) *accepted_out = a;
    return 1 + a;

fail_spec:
    if (batch) pm_abort(batch);
    if (err) snprintf(err, err_cap, "Metal spec launch failed: %s", pm_log());
    return -1;
}

void nc_metal_trim_spec(NcMetalEngine *e, int keep_accepted) {
    if (!e || keep_accepted < 0 || keep_accepted >= e->pending_h_slot) return;
    int drop = e->pending_h_slot - keep_accepted;
    e->pos -= drop;
    e->pending_vring_slot = keep_accepted;
    e->pending_mtp_catchup = keep_accepted;
    e->pending_h_slot = keep_accepted;
    e->logits_row_off = keep_accepted;
}

#else /* NC_METAL_SERVE_ONLY: C++17 CLI + OpenAI HTTP SSE Server */

#include "nemochonk-serve.h"

#endif

