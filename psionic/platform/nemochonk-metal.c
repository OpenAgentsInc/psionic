/* Firm reason: 5 (Apple Silicon Metal 4 zero-copy safetensors runtime for Mistral 5 NemoChonk;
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

typedef coax_t_NcBlock        NcBlock;
typedef coax_t_NcPattern      NcPattern;
typedef coax_t_NcConfig       NcConfig;
typedef coax_t_NcMemoryBudget NcMemoryBudget;

enum {
    NK_EMBED_BF16 = 0,
    NK_WIDE_READ_RMSNORM,
    NK_WIDE_WRITE,
    NK_COPY_F32,
    NK_BF16_MATVEC,
    NK_BF16_MATMUL_M4,
    NK_CLAMPED_RELU2,
    NK_ADD_INPLACE,
    NK_GDP_CONV_SILU,
    NK_GDP_RECUR,
    NK_GDP_OUT_NORM,
    NK_LAYERNORM_BATCH,
    NK_KV_STORE,
    NK_DSA_SCORES,
    NK_MQA_ATTN,
    NK_MOE_ROUTE,
    NK_MOE_MXFP4_W1,
    NK_MOE_MXFP4_W2_COMBINE,
    NK_RMSNORM_BF16,
    NK_COUNT
};

static const char *const G_NK_NAMES[NK_COUNT] = {
    "nc_embed_bf16",
    "nc_wide_read_rmsnorm",
    "nc_wide_write",
    "nc_copy_f32",
    "nc_bf16_matvec",
    "nc_bf16_matmul_m4",
    "nc_clamped_relu2_inplace",
    "nc_add_inplace",
    "nc_gdp_conv_silu",
    "nc_gdp_recur",
    "nc_gdp_out_norm",
    "nc_layernorm_batch",
    "nc_kv_store",
    "nc_dsa_scores",
    "nc_mqa_attn",
    "nc_moe_route",
    "nc_moe_mxfp4_w1",
    "nc_moe_mxfp4_w2_combine",
    "nc_rmsnorm_bf16"
};

/* ---- Lightweight Tensor Table (64K+ entries from safetensors headers) ---- */
typedef struct {
    char   *name;
    int     shard;
    int64_t byte_off;   /* absolute byte offset inside shard mmap */
    int64_t byte_len;
    int64_t dims[4];
    int     ndims;
    int     dtype;      /* 0=BF16, 1=F32, 2=U8, 3=other */
} NcTensor;

typedef struct {
    NcTensor *items;
    int       count;
    int       cap;
    int      *ht_slots; /* open-addressed hash table storing index+1 */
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

/* ---- Minimal Safetensors Header Parser (zero dependencies) ---- */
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

/* ---- Minimal params.json Extractor ---- */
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

/* ---- Weight Reference & Block Binding ---- */
typedef struct {
    int     shard;
    int64_t byte_off;
    int64_t byte_len;
    int64_t rows;
    int64_t cols;
} NcW;

typedef struct {
    NcBlock spec;
    /* Mixer common */
    NcW attn_read_logit;
    NcW attn_write_logit;
    NcW attn_ret_logit;
    NcW attn_norm;
    NcW wq, wk, wv, wo;
    /* GDP-specific */
    NcW wo_gate, w_decay, w_beta;
    NcW q_conv1d, k_conv1d, v_conv1d;
    NcW a_log, dt_bias, o_norm;
    PmBuffer gdp_state;
    PmBuffer q_conv_state, k_conv_state, v_conv_state;
    /* Sparse MQA + DSA-specific */
    NcW idx_wk, idx_k_norm_w, idx_k_norm_b;
    NcW idx_wq_b, idx_q_norm_w, idx_q_norm_b;
    NcW idx_weights_proj;
    PmBuffer k_cache, v_cache, k_idx_cache;
    /* FFN common (when ffn_kind != NC_FFN_NONE) */
    NcW ffn_read_logit;
    NcW ffn_write_logit;
    NcW ffn_ret_logit;
    NcW ffn_norm;
    /* Dense FFN */
    NcW dense_w1, dense_w2;
    /* Shortcut MoE */
    NcW sc_read_logit, sc_pre_norm;
    NcW gate_w, router_biases;
    NcW exp_down, exp_norm, exp_up;
    NcW shared_w1, shared_w2;
    int exp_sh0, exp_sh1;
    PmBuffer exp_desc_buf; /* 512 * 5 int64_t */
} NcBlockRuntime;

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
    int            verbose;
    int64_t        weights_bytes;
    int64_t        state_bytes;

    PmModule       mod;
    PmKernel       k[NK_COUNT];

    int            n_shards;
    NcShard        shards[NC_MAX_SHARDS];
    PmBuffer       aligned_trunk_buf; /* 4-byte aligned copy of odd-2B-aligned BF16 trunk matrices for Metal 4 matmul2d */
    NcTensorMap    tmap;

    NcW            tok_emb;
    NcW            final_read_logit;
    NcW            final_norm;
    NcW            lm_head;
    NcBlockRuntime blocks[NC_MAX_BLOCKS];

    /* Shared scratch buffers sized for prefill_chunk tokens */
    PmBuffer       tok_buf;       /* [chunk] u32 */
    PmBuffer       streams;       /* [chunk * 3 * dim] f32 */
    PmBuffer       streams_pre;   /* [chunk * 3 * dim] f32 */
    PmBuffer       x_mix;         /* [chunk * dim] f32 */
    PmBuffer       u_mix;         /* [chunk * dim] f32 */
    PmBuffer       q_buf;         /* [chunk * max(d_q, n_heads*head_dim)] f32 */
    PmBuffer       k_buf;         /* [chunk * d_k] f32 */
    PmBuffer       v_buf;         /* [chunk * d_v] f32 */
    PmBuffer       q_tilde;       /* [chunk * d_q] f32 */
    PmBuffer       k_tilde;       /* [chunk * d_k] f32 */
    PmBuffer       v_tilde;       /* [chunk * d_v] f32 */
    PmBuffer       z_gate;        /* [chunk * d_o] f32 */
    PmBuffer       a_dec;         /* [chunk * gdp_n_heads] f32 */
    PmBuffer       b_beta;        /* [chunk * gdp_n_heads * gdp_num_hh] f32 */
    PmBuffer       o_gdp;         /* [chunk * d_o] f32 */
    PmBuffer       u_gdp;         /* [chunk * d_o] f32 */
    PmBuffer       k_idx_raw;     /* [chunk * dsa_head_dim] f32 */
    PmBuffer       k_idx;         /* [chunk * dsa_head_dim] f32 */
    PmBuffer       q_in_ln;       /* [chunk * dim] f32 */
    PmBuffer       q_idx;         /* [chunk * dsa_n_heads * dsa_head_dim] f32 */
    PmBuffer       w_idx;         /* [chunk * dsa_n_heads] f32 */
    PmBuffer       dsa_scores;    /* [chunk * max_seq] f32 */
    PmBuffer       dsa_topk_idx;  /* [chunk * dsa_topk] u32 */
    PmBuffer       attn_out;      /* [chunk * n_heads * head_dim] f32 */
    PmBuffer       x_ffn;         /* [chunk * dim] f32 */
    PmBuffer       x_sc;          /* [chunk * dim] f32 */
    PmBuffer       dense_h;       /* [chunk * hidden_dim] f32 */
    PmBuffer       u_ffn;         /* [chunk * dim] f32 */
    PmBuffer       u_shared;      /* [chunk * dim] f32 */
    PmBuffer       router_logits; /* [chunk * num_experts] f32 */
    PmBuffer       topk_idx;      /* [chunk * top_k] u32 */
    PmBuffer       topk_w;        /* [chunk * top_k] f32 */
    PmBuffer       z_in;          /* [chunk * latent_dim] f32 */
    PmBuffer       h_exp;         /* [chunk * top_k * exp_hidden] f32 */
    PmBuffer       z_out;         /* [chunk * latent_dim] f32 */
    PmBuffer       z_norm;        /* [chunk * latent_dim] f32 */
    PmBuffer       h_sh;          /* [chunk * exp_hidden] f32 */
    PmBuffer       h_final;       /* [chunk * dim] f32 */
    PmBuffer       logits;        /* [vocab_size] f32 */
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
    PmBuffer b = (w->shard == -2) ? e->aligned_trunk_buf : e->shards[w->shard].buf;
    return arg_buf(b, w->byte_off, w->byte_len / 2);
}
static PmArg arg_w_u32(const NcMetalEngine *e, const NcW *w) {
    PmBuffer b = (w->shard == -2) ? e->aligned_trunk_buf : e->shards[w->shard].buf;
    return arg_buf(b, w->byte_off, w->byte_len / 4);
}
static PmArg arg_w_f32(const NcMetalEngine *e, const NcW *w) {
    PmBuffer b = (w->shard == -2) ? e->aligned_trunk_buf : e->shards[w->shard].buf;
    return arg_buf(b, w->byte_off, w->byte_len / 4);
}

/* Dispatch BF16 linear: out = x @ W^T. Uses Metal 4 matmul2d when n_tok >= 8 and 4-byte aligned,
   otherwise uses SIMD-group nc_bf16_matvec. mode: 0=write, 1=add, 2=clamped_relu2. */
static int launch_linear(NcMetalEngine *e, PmBatch batch, const NcW *w,
                         PmBuffer x_buf, int64_t x_off, PmBuffer out_buf,
                         int rows, int cols, int n_tok, int mode) {
    int use_m4 = (n_tok >= 8) && ((w->byte_off & 3) == 0) && ((cols & 1) == 0) && (mode == 0 || mode == 2);
    if (use_m4) {
        int64_t items = (int64_t)((n_tok + 31) / 32) * (int64_t)((rows + 63) / 64);
        PmArg args[6] = {
            arg_int(rows), arg_int(cols), arg_int(n_tok),
            arg_w_u32(e, w),
            arg_buf(x_buf, x_off, (int64_t)n_tok * cols),
            arg_buf(out_buf, 0, (int64_t)n_tok * rows)
        };
        if (pm_launch(batch, e->k[NK_BF16_MATMUL_M4], items, 128, 128, args, 6) != PM_OK) return -1;
        if (mode == 2) {
            pm_barrier(batch);
            int64_t ne = (int64_t)n_tok * rows;
            PmArg rargs[3] = { arg_int(ne), arg_f32(e->clamp_scale), arg_buf(out_buf, 0, ne) };
            if (pm_launch(batch, e->k[NK_CLAMPED_RELU2], (ne + 255) / 256, 256, 256, rargs, 3) != PM_OK) return -1;
        }
        return 0;
    }
    int64_t items = (int64_t)((n_tok + 3) / 4) * (int64_t)((rows + 7) / 8);
    PmArg args[8] = {
        arg_int(rows), arg_int(cols), arg_int(n_tok), arg_int(mode), arg_f32(e->clamp_scale),
        arg_w_u16(e, w),
        arg_buf(x_buf, x_off, (int64_t)n_tok * cols),
        arg_buf(out_buf, 0, (int64_t)n_tok * rows)
    };
    return (pm_launch(batch, e->k[NK_BF16_MATVEC], items, 128, 128, args, 8) == PM_OK) ? 0 : -1;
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

static int alloc_buf_checked(size_t bytes, PmBuffer *out, char *err, size_t err_cap, const char *label) {
    if (pm_alloc(bytes, out) != PM_OK) {
        if (err) snprintf(err, err_cap, "pm_alloc(%s, %zu bytes) failed: %s", label, bytes, pm_log());
        return -1;
    }
    return 0;
}

NcMetalEngine *nc_metal_open(const NcMetalConfig *cfg, char *err, size_t err_cap) {
    if (!cfg || !cfg->model_dir || !cfg->model_dir[0]) {
        if (err) snprintf(err, err_cap, "model_dir is required");
        return NULL;
    }
    NcMetalEngine *e = (NcMetalEngine *)calloc(1, sizeof(*e));
    if (!e) return NULL;
    for (int i = 0; i < NC_MAX_SHARDS; i++) e->shards[i].fd = -1;

    e->cfg = nc_nano_config();
    e->rms_eps = 1.0e-5f;
    e->dsa_norm_eps = 1.0e-6f;
    e->clamp_scale = 16.0f;
    e->routed_scale = 3.16f;
    e->max_forget = 0.1f;
    e->max_seq = cfg->max_seq > 0 ? cfg->max_seq : 32768;
    e->prefill_chunk = cfg->prefill_chunk > 0 ? cfg->prefill_chunk : 128;
    if (e->prefill_chunk > 256) e->prefill_chunk = 256;
    e->verbose = cfg->verbose;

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

    /* Validate pattern & config via #authority Coax contract */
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
        if (pm_wrap(addr, msz, &e->shards[s].buf) != PM_OK) {
            if (err) snprintf(err, err_cap, "pm_wrap shard %d (%zu bytes) failed: %s", s, msz, pm_log());
            nc_metal_close(e);
            return NULL;
        }
        pm_mark_readonly(e->shards[s].buf);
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

    /* 5. Bind all 40 blocks & allocate per-layer states */
    int d_q = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_qk_head_dim);
    int d_k = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_qk_head_dim);
    int d_v = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_v_head_dim);
    int d_o = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_v_head_dim);
    int conv_tail = (int)(e->cfg.gdp_conv_k - 1);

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
            size_t st_b = (size_t)e->cfg.gdp_n_heads * (size_t)e->cfg.gdp_v_head_dim * (size_t)e->cfg.gdp_qk_head_dim * sizeof(float);
            if (alloc_buf_checked(st_b, &br->gdp_state, err, err_cap, "gdp_state") != 0 ||
                alloc_buf_checked((size_t)d_q * (size_t)conv_tail * sizeof(float), &br->q_conv_state, err, err_cap, "q_conv") != 0 ||
                alloc_buf_checked((size_t)d_k * (size_t)conv_tail * sizeof(float), &br->k_conv_state, err, err_cap, "k_conv") != 0 ||
                alloc_buf_checked((size_t)d_v * (size_t)conv_tail * sizeof(float), &br->v_conv_state, err, err_cap, "v_conv") != 0) {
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
            size_t kv_b = (size_t)e->max_seq * (size_t)e->cfg.n_kv_heads * (size_t)e->cfg.head_dim * sizeof(float);
            size_t ki_b = (size_t)e->max_seq * (size_t)e->cfg.dsa_head_dim * sizeof(float);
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
            } else /* Shortcut MoE */ {
                if (bind_w_fmt(&e->tmap, &br->sc_read_logit, err, err_cap, "layers.%d.shortcut_moe_reader.read_logit", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->sc_pre_norm, err, err_cap, "layers.%d.shortcut_moe_pre_norm.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->gate_w, err, err_cap, "layers.%d.gate.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->router_biases, err, err_cap, "layers.%d.router_biases", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->exp_down, err, err_cap, "layers.%d.routed_expert_down_proj.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->exp_norm, err, err_cap, "layers.%d.routed_expert_norm.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->exp_up, err, err_cap, "layers.%d.routed_expert_up_proj.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->shared_w1, err, err_cap, "layers.%d.shared_experts.w1.weight", fl) != 0 ||
                    bind_w_fmt(&e->tmap, &br->shared_w2, err, err_cap, "layers.%d.shared_experts.w2.weight", fl) != 0) {
                    nc_metal_close(e);
                    return NULL;
                }
                int ne = (int)e->cfg.moe_num_experts;
                if (alloc_buf_checked((size_t)ne * 5u * sizeof(int64_t), &br->exp_desc_buf, err, err_cap, "exp_desc") != 0) {
                    nc_metal_close(e);
                    return NULL;
                }
                int64_t *desc = (int64_t *)pm_contents(br->exp_desc_buf);
                br->exp_sh0 = -1;
                br->exp_sh1 = -1;
                char tname[160];
                for (int eid = 0; eid < ne; eid++) {
                    NcW w1, s1, w2, s2;
                    snprintf(tname, sizeof(tname), "layers.%d.experts.%d.w1.weight", fl, eid);
                    if (bind_w(&e->tmap, tname, &w1, err, err_cap) != 0) { nc_metal_close(e); return NULL; }
                    snprintf(tname, sizeof(tname), "layers.%d.experts.%d.w1.weight_scale", fl, eid);
                    if (bind_w(&e->tmap, tname, &s1, err, err_cap) != 0) { nc_metal_close(e); return NULL; }
                    snprintf(tname, sizeof(tname), "layers.%d.experts.%d.w2.weight", fl, eid);
                    if (bind_w(&e->tmap, tname, &w2, err, err_cap) != 0) { nc_metal_close(e); return NULL; }
                    snprintf(tname, sizeof(tname), "layers.%d.experts.%d.w2.weight_scale", fl, eid);
                    if (bind_w(&e->tmap, tname, &s2, err, err_cap) != 0) { nc_metal_close(e); return NULL; }
                    if (w1.shard != s1.shard || w1.shard != w2.shard || w1.shard != s2.shard) {
                        if (err) snprintf(err, err_cap, "expert %d.%d spans multiple shards internally", fl, eid);
                        nc_metal_close(e);
                        return NULL;
                    }
                    int bid = 0;
                    if (br->exp_sh0 < 0 || br->exp_sh0 == w1.shard) {
                        br->exp_sh0 = w1.shard;
                        bid = 0;
                    } else if (br->exp_sh1 < 0 || br->exp_sh1 == w1.shard) {
                        br->exp_sh1 = w1.shard;
                        bid = 1;
                    } else {
                        if (err) snprintf(err, err_cap, "layer %d experts span >2 shards", fl);
                        nc_metal_close(e);
                        return NULL;
                    }
                    desc[eid * 5 + 0] = bid;
                    desc[eid * 5 + 1] = w1.byte_off;
                    desc[eid * 5 + 2] = s1.byte_off;
                    desc[eid * 5 + 3] = w2.byte_off;
                    desc[eid * 5 + 4] = s2.byte_off;
                }
                if (br->exp_sh1 < 0) br->exp_sh1 = br->exp_sh0;
                pm_mark_readonly(br->exp_desc_buf);
            }
        }
    }

    /* 5b. Promote any 2-byte-only-aligned BF16 trunk linear matrices into a single 4-byte-aligned
       Metal buffer so 100% of prefill projections run on Metal 4 Neural Accelerators (am_matmul_bf16). */
    {
        NcW *mat_list[1024];
        int n_mat = 0;
        for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
            NcBlockRuntime *br = &e->blocks[bi];
            mat_list[n_mat++] = &br->wq;
            mat_list[n_mat++] = &br->wk;
            mat_list[n_mat++] = &br->wv;
            mat_list[n_mat++] = &br->wo;
            if (br->spec.mixer_kind == 0) {
                mat_list[n_mat++] = &br->wo_gate;
                mat_list[n_mat++] = &br->w_decay;
                mat_list[n_mat++] = &br->w_beta;
            } else {
                mat_list[n_mat++] = &br->idx_wk;
                mat_list[n_mat++] = &br->idx_wq_b;
                mat_list[n_mat++] = &br->idx_weights_proj;
            }
            if (br->spec.ffn_kind == 1) {
                mat_list[n_mat++] = &br->dense_w1;
                mat_list[n_mat++] = &br->dense_w2;
            } else if (br->spec.ffn_kind == 2) {
                mat_list[n_mat++] = &br->gate_w;
                mat_list[n_mat++] = &br->exp_down;
                mat_list[n_mat++] = &br->exp_up;
                mat_list[n_mat++] = &br->shared_w1;
                mat_list[n_mat++] = &br->shared_w2;
            }
        }
        size_t total_align = 0;
        int n_promoted = 0;
        for (int i = 0; i < n_mat; i++) {
            if ((mat_list[i]->byte_off & 3) != 0) {
                total_align += (size_t)((mat_list[i]->byte_len + 15) & ~15LL);
                n_promoted++;
            }
        }
        if (total_align > 0 && pm_alloc_unset(total_align, &e->aligned_trunk_buf) == PM_OK) {
            uint8_t *dst = (uint8_t *)pm_contents(e->aligned_trunk_buf);
            size_t cursor = 0;
            for (int i = 0; i < n_mat; i++) {
                NcW *w = mat_list[i];
                if ((w->byte_off & 3) != 0) {
                    const uint8_t *src = (const uint8_t *)e->shards[w->shard].base + w->byte_off;
                    memcpy(dst + cursor, src, (size_t)w->byte_len);
                    w->shard = -2;
                    w->byte_off = (int64_t)cursor;
                    cursor += (size_t)((w->byte_len + 15) & ~15LL);
                }
            }
            pm_mark_readonly(e->aligned_trunk_buf);
            if (e->verbose) {
                fprintf(stderr, "[nemochonk] promoted %d BF16 trunk matrices (%.2f GiB) to 16B-aligned Metal 4 matmul2d buffer\n",
                        n_promoted, (double)total_align / (double)(1ULL << 30));
            }
        }
    }

    /* 6. Allocate scratch buffers for up to prefill_chunk tokens */
    size_t C = (size_t)e->prefill_chunk;
    size_t D = (size_t)e->cfg.dim;
    size_t S = (size_t)e->cfg.n_streams;
    size_t q_max = (size_t)d_q;
    size_t mqa_q = (size_t)e->cfg.n_heads * (size_t)e->cfg.head_dim;
    if (mqa_q > q_max) q_max = mqa_q;

    if (alloc_buf_checked(C * sizeof(uint32_t), &e->tok_buf, err, err_cap, "tok_buf") != 0 ||
        alloc_buf_checked(C * S * D * sizeof(float), &e->streams, err, err_cap, "streams") != 0 ||
        alloc_buf_checked(C * S * D * sizeof(float), &e->streams_pre, err, err_cap, "streams_pre") != 0 ||
        alloc_buf_checked(C * D * sizeof(float), &e->x_mix, err, err_cap, "x_mix") != 0 ||
        alloc_buf_checked(C * D * sizeof(float), &e->u_mix, err, err_cap, "u_mix") != 0 ||
        alloc_buf_checked(C * q_max * sizeof(float), &e->q_buf, err, err_cap, "q_buf") != 0 ||
        alloc_buf_checked(C * (size_t)d_k * sizeof(float), &e->k_buf, err, err_cap, "k_buf") != 0 ||
        alloc_buf_checked(C * (size_t)d_v * sizeof(float), &e->v_buf, err, err_cap, "v_buf") != 0 ||
        alloc_buf_checked(C * (size_t)d_q * sizeof(float), &e->q_tilde, err, err_cap, "q_tilde") != 0 ||
        alloc_buf_checked(C * (size_t)d_k * sizeof(float), &e->k_tilde, err, err_cap, "k_tilde") != 0 ||
        alloc_buf_checked(C * (size_t)d_v * sizeof(float), &e->v_tilde, err, err_cap, "v_tilde") != 0 ||
        alloc_buf_checked(C * (size_t)d_o * sizeof(float), &e->z_gate, err, err_cap, "z_gate") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.gdp_n_heads * sizeof(float), &e->a_dec, err, err_cap, "a_dec") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.gdp_n_heads * (size_t)e->cfg.gdp_num_hh * sizeof(float), &e->b_beta, err, err_cap, "b_beta") != 0 ||
        alloc_buf_checked(C * (size_t)d_o * sizeof(float), &e->o_gdp, err, err_cap, "o_gdp") != 0 ||
        alloc_buf_checked(C * (size_t)d_o * sizeof(float), &e->u_gdp, err, err_cap, "u_gdp") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.dsa_head_dim * sizeof(float), &e->k_idx_raw, err, err_cap, "k_idx_raw") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.dsa_head_dim * sizeof(float), &e->k_idx, err, err_cap, "k_idx") != 0 ||
        alloc_buf_checked(C * D * sizeof(float), &e->q_in_ln, err, err_cap, "q_in_ln") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.dsa_n_heads * (size_t)e->cfg.dsa_head_dim * sizeof(float), &e->q_idx, err, err_cap, "q_idx") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.dsa_n_heads * sizeof(float), &e->w_idx, err, err_cap, "w_idx") != 0 ||
        alloc_buf_checked(C * (size_t)e->max_seq * sizeof(float), &e->dsa_scores, err, err_cap, "dsa_scores") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.dsa_topk * sizeof(uint32_t), &e->dsa_topk_idx, err, err_cap, "dsa_topk_idx") != 0 ||
        alloc_buf_checked(C * mqa_q * sizeof(float), &e->attn_out, err, err_cap, "attn_out") != 0 ||
        alloc_buf_checked(C * D * sizeof(float), &e->x_ffn, err, err_cap, "x_ffn") != 0 ||
        alloc_buf_checked(C * D * sizeof(float), &e->x_sc, err, err_cap, "x_sc") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.hidden_dim * sizeof(float), &e->dense_h, err, err_cap, "dense_h") != 0 ||
        alloc_buf_checked(C * D * sizeof(float), &e->u_ffn, err, err_cap, "u_ffn") != 0 ||
        alloc_buf_checked(C * D * sizeof(float), &e->u_shared, err, err_cap, "u_shared") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.moe_num_experts * sizeof(float), &e->router_logits, err, err_cap, "router_logits") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.moe_top_k * sizeof(uint32_t), &e->topk_idx, err, err_cap, "topk_idx") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.moe_top_k * sizeof(float), &e->topk_w, err, err_cap, "topk_w") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.moe_latent_dim * sizeof(float), &e->z_in, err, err_cap, "z_in") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.moe_top_k * (size_t)e->cfg.moe_exp_hidden * sizeof(float), &e->h_exp, err, err_cap, "h_exp") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.moe_latent_dim * sizeof(float), &e->z_out, err, err_cap, "z_out") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.moe_latent_dim * sizeof(float), &e->z_norm, err, err_cap, "z_norm") != 0 ||
        alloc_buf_checked(C * (size_t)e->cfg.moe_exp_hidden * sizeof(float), &e->h_sh, err, err_cap, "h_sh") != 0 ||
        alloc_buf_checked(C * D * sizeof(float), &e->h_final, err, err_cap, "h_final") != 0 ||
        alloc_buf_checked((size_t)e->cfg.vocab_size * sizeof(float), &e->logits, err, err_cap, "logits") != 0) {
        nc_metal_close(e);
        return NULL;
    }

    pm_commit_residency();
    if (e->verbose) {
        fprintf(stderr, "[nemochonk] ready: %lld blocks (%lld GDP, %lld MQA, %lld dense, %lld MoE), state=%.1f MiB, max_seq=%d\n",
                (long long)e->pat.n_blocks, (long long)e->pat.n_gdp, (long long)e->pat.n_mqa,
                (long long)e->pat.n_dense, (long long)e->pat.n_moe,
                (double)e->state_bytes / (double)(1ULL << 20), e->max_seq);
    }
    return e;
}

void nc_metal_close(NcMetalEngine *e) {
    if (!e) return;
    PmBuffer *sc[] = {
        &e->tok_buf, &e->streams, &e->streams_pre, &e->x_mix, &e->u_mix,
        &e->q_buf, &e->k_buf, &e->v_buf, &e->q_tilde, &e->k_tilde, &e->v_tilde,
        &e->z_gate, &e->a_dec, &e->b_beta, &e->o_gdp, &e->u_gdp,
        &e->k_idx_raw, &e->k_idx, &e->q_in_ln, &e->q_idx, &e->w_idx,
        &e->dsa_scores, &e->dsa_topk_idx, &e->attn_out, &e->x_ffn, &e->x_sc,
        &e->dense_h, &e->u_ffn, &e->u_shared, &e->router_logits,
        &e->topk_idx, &e->topk_w, &e->z_in, &e->h_exp, &e->z_out, &e->z_norm,
        &e->h_sh, &e->h_final, &e->logits
    };
    for (size_t i = 0; i < sizeof(sc) / sizeof(sc[0]); i++) {
        if (*sc[i]) pm_free(*sc[i]);
    }
    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        NcBlockRuntime *br = &e->blocks[bi];
        if (br->gdp_state) pm_free(br->gdp_state);
        if (br->q_conv_state) pm_free(br->q_conv_state);
        if (br->k_conv_state) pm_free(br->k_conv_state);
        if (br->v_conv_state) pm_free(br->v_conv_state);
        if (br->k_cache) pm_free(br->k_cache);
        if (br->v_cache) pm_free(br->v_cache);
        if (br->k_idx_cache) pm_free(br->k_idx_cache);
        if (br->exp_desc_buf) pm_free(br->exp_desc_buf);
    }
    if (e->aligned_trunk_buf) pm_free(e->aligned_trunk_buf);
    for (int s = 0; s < e->n_shards; s++) {
        if (e->shards[s].buf) pm_free(e->shards[s].buf);
        if (e->shards[s].base && e->shards[s].base != MAP_FAILED) munmap(e->shards[s].base, e->shards[s].map_size);
        if (e->shards[s].fd >= 0) close(e->shards[s].fd);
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
    out->weights_bytes = e->weights_bytes;
    out->state_bytes = e->state_bytes;
}

void nc_metal_reset(NcMetalEngine *e) {
    if (!e) return;
    int d_q = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_qk_head_dim);
    int d_k = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_qk_head_dim);
    int d_v = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_v_head_dim);
    int conv_tail = (int)(e->cfg.gdp_conv_k - 1);
    size_t st_b = (size_t)e->cfg.gdp_n_heads * (size_t)e->cfg.gdp_v_head_dim * (size_t)e->cfg.gdp_qk_head_dim * sizeof(float);
    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        NcBlockRuntime *br = &e->blocks[bi];
        if (br->spec.mixer_kind == 0) {
            memset(pm_contents(br->gdp_state), 0, st_b);
            memset(pm_contents(br->q_conv_state), 0, (size_t)d_q * (size_t)conv_tail * sizeof(float));
            memset(pm_contents(br->k_conv_state), 0, (size_t)d_k * (size_t)conv_tail * sizeof(float));
            memset(pm_contents(br->v_conv_state), 0, (size_t)d_v * (size_t)conv_tail * sizeof(float));
        }
    }
    e->pos = 0;
}

int nc_metal_pos(const NcMetalEngine *e) { return e ? e->pos : 0; }
const float *nc_metal_logits(const NcMetalEngine *e) { return e ? (const float *)pm_contents(e->logits) : NULL; }

struct NcStateSnap {
    int    pos;
    size_t gdp_bytes;
    size_t conv_q_bytes;
    size_t conv_k_bytes;
    size_t conv_v_bytes;
    int    n_gdp;
    uint8_t *data; /* packed [n_gdp * (gdp + conv_q + conv_k + conv_v)] */
};

NcStateSnap *nc_metal_snap_save(const NcMetalEngine *e) {
    if (!e || e->pos <= 0) return NULL;
    NcStateSnap *s = (NcStateSnap *)calloc(1, sizeof(*s));
    if (!s) return NULL;
    int d_q = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_qk_head_dim);
    int d_k = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_qk_head_dim);
    int d_v = (int)(e->cfg.gdp_n_heads * e->cfg.gdp_num_hh * e->cfg.gdp_v_head_dim);
    int conv_tail = (int)(e->cfg.gdp_conv_k - 1);
    s->pos = e->pos;
    s->n_gdp = (int)e->pat.n_gdp;
    s->gdp_bytes = (size_t)e->cfg.gdp_n_heads * (size_t)e->cfg.gdp_v_head_dim * (size_t)e->cfg.gdp_qk_head_dim * sizeof(float);
    s->conv_q_bytes = (size_t)d_q * (size_t)conv_tail * sizeof(float);
    s->conv_k_bytes = (size_t)d_k * (size_t)conv_tail * sizeof(float);
    s->conv_v_bytes = (size_t)d_v * (size_t)conv_tail * sizeof(float);
    size_t per_layer = s->gdp_bytes + s->conv_q_bytes + s->conv_k_bytes + s->conv_v_bytes;
    s->data = (uint8_t *)malloc((size_t)s->n_gdp * per_layer);
    if (!s->data) { free(s); return NULL; }
    uint8_t *p = s->data;
    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        const NcBlockRuntime *br = &e->blocks[bi];
        if (br->spec.mixer_kind == 0) {
            memcpy(p, pm_contents(br->gdp_state), s->gdp_bytes); p += s->gdp_bytes;
            memcpy(p, pm_contents(br->q_conv_state), s->conv_q_bytes); p += s->conv_q_bytes;
            memcpy(p, pm_contents(br->k_conv_state), s->conv_k_bytes); p += s->conv_k_bytes;
            memcpy(p, pm_contents(br->v_conv_state), s->conv_v_bytes); p += s->conv_v_bytes;
        }
    }
    return s;
}

int nc_metal_snap_restore(NcMetalEngine *e, const NcStateSnap *s) {
    if (!e || !s || !s->data || s->n_gdp != (int)e->pat.n_gdp) return -1;
    const uint8_t *p = s->data;
    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        NcBlockRuntime *br = &e->blocks[bi];
        if (br->spec.mixer_kind == 0) {
            memcpy(pm_contents(br->gdp_state), p, s->gdp_bytes); p += s->gdp_bytes;
            memcpy(pm_contents(br->q_conv_state), p, s->conv_q_bytes); p += s->conv_q_bytes;
            memcpy(pm_contents(br->k_conv_state), p, s->conv_k_bytes); p += s->conv_k_bytes;
            memcpy(pm_contents(br->v_conv_state), p, s->conv_v_bytes); p += s->conv_v_bytes;
        }
    }
    e->pos = s->pos;
    return 0;
}

void nc_metal_snap_free(NcStateSnap *s) {
    if (!s) return;
    free(s->data);
    free(s);
}

/* Select top-K positions from CPU-visible `scores` (length kv_total) into `out_idx` (length topk). */
typedef struct { float score; uint32_t idx; } NcScoreIdx;
static void select_topk_cpu(const float *scores, int kv_len, int topk, uint32_t *out_idx) {
    /* Min-heap of size topk */
    NcScoreIdx *heap = (NcScoreIdx *)malloc((size_t)topk * sizeof(NcScoreIdx));
    int hsz = 0;
    for (int s = 0; s < kv_len; s++) {
        float sc = scores[s];
        if (hsz < topk) {
            int i = hsz++;
            heap[i].score = sc;
            heap[i].idx = (uint32_t)s;
            while (i > 0) {
                int p = (i - 1) >> 1;
                if (heap[p].score <= heap[i].score) break;
                NcScoreIdx tmp = heap[p]; heap[p] = heap[i]; heap[i] = tmp;
                i = p;
            }
        } else if (sc > heap[0].score) {
            heap[0].score = sc;
            heap[0].idx = (uint32_t)s;
            int i = 0;
            for (;;) {
                int l = 2 * i + 1, r = l + 1, sm = i;
                if (l < topk && heap[l].score < heap[sm].score) sm = l;
                if (r < topk && heap[r].score < heap[sm].score) sm = r;
                if (sm == i) break;
                NcScoreIdx tmp = heap[i]; heap[i] = heap[sm]; heap[sm] = tmp;
                i = sm;
            }
        }
    }
    for (int i = 0; i < hsz; i++) out_idx[i] = heap[i].idx;
    free(heap);
}

/* Forward a single chunk of <= prefill_chunk tokens. */
static int forward_chunk(NcMetalEngine *e, const uint32_t *toks, int n_tok,
                         int want_logits, double *gpu_sec_out, char *err, size_t err_cap) {
    if (e->pos + n_tok > e->max_seq) {
        if (err) snprintf(err, err_cap, "context overflow: pos=%d + n_tok=%d > max_seq=%d", e->pos, n_tok, e->max_seq);
        return -1;
    }
    memcpy(pm_contents(e->tok_buf), toks, (size_t)n_tok * sizeof(uint32_t));

    int D = (int)e->cfg.dim;
    int S = (int)e->cfg.n_streams;
    int H = (int)e->cfg.n_heads;
    int HD = (int)e->cfg.head_dim;
    int gdp_H = (int)e->cfg.gdp_n_heads;
    int gdp_P = (int)e->cfg.gdp_num_hh;
    int gdp_Dk = (int)e->cfg.gdp_qk_head_dim;
    int gdp_Dv = (int)e->cfg.gdp_v_head_dim;
    int d_q = gdp_H * gdp_Dk;
    int d_k = gdp_H * gdp_P * gdp_Dk;
    int d_v = gdp_H * gdp_P * gdp_Dv;
    int d_o = gdp_H * gdp_Dv;
    int dsa_H = (int)e->cfg.dsa_n_heads;
    int dsa_D = (int)e->cfg.dsa_head_dim;
    int topk_dsa = (int)e->cfg.dsa_topk;
    int ne = (int)e->cfg.moe_num_experts;
    int tk = (int)e->cfg.moe_top_k;
    int e_hid = (int)e->cfg.moe_exp_hidden;
    int e_lat = (int)e->cfg.moe_latent_dim;
    int past_len = e->pos;
    int kv_total = past_len + n_tok;
    int need_dsa = (kv_total > topk_dsa);
    double total_gpu = 0.0;

    PmBatch batch = NULL;
    if (pm_begin_concurrent(&batch) != PM_OK) {
        if (err) snprintf(err, err_cap, "pm_begin_concurrent failed: %s", pm_log());
        return -1;
    }

    /* 1. Embedding -> 3 wide-residual streams */
    {
        PmArg args[6] = {
            arg_int(n_tok), arg_int(D), arg_int(S),
            arg_buf(e->tok_buf, 0, n_tok),
            arg_w_u16(e, &e->tok_emb),
            arg_buf(e->streams, 0, (int64_t)n_tok * S * D)
        };
        if (pm_launch(batch, e->k[NK_EMBED_BF16], n_tok, 256, 256, args, 6) != PM_OK) goto fail_batch;
        pm_barrier(batch);
    }

    /* 2. 40 Decoder blocks */
    for (int bi = 0; bi < (int)e->pat.n_blocks; bi++) {
        NcBlockRuntime *br = &e->blocks[bi];

        /* Save streams_pre when Shortcut MoE will read it later */
        if (br->spec.ffn_kind == 2) {
            int64_t n_el = (int64_t)n_tok * S * D;
            PmArg cargs[3] = {
                arg_int(n_el),
                arg_buf(e->streams, 0, n_el),
                arg_buf(e->streams_pre, 0, n_el)
            };
            if (pm_launch(batch, e->k[NK_COPY_F32], (n_el + 255) / 256, 256, 256, cargs, 3) != PM_OK) goto fail_batch;
        }

        /* WideResidualReader + attention_norm -> x_mix */
        {
            PmArg args[7] = {
                arg_int(D), arg_int(S), arg_f32(e->rms_eps),
                arg_buf(e->streams, 0, (int64_t)n_tok * S * D),
                arg_w_u16(e, &br->attn_read_logit),
                arg_w_u16(e, &br->attn_norm),
                arg_buf(e->x_mix, 0, (int64_t)n_tok * D)
            };
            if (pm_launch(batch, e->k[NK_WIDE_READ_RMSNORM], n_tok, 256, 256, args, 7) != PM_OK) goto fail_batch;
            pm_barrier(batch);
        }

        /* Mixer branch */
        if (br->spec.mixer_kind == 0 /* GDP */) {
            /* 6 independent input projections run concurrently! */
            if (launch_linear(e, batch, &br->wq, e->x_mix, 0, e->q_buf, d_q, D, n_tok, 0) != 0) goto fail_batch;
            if (launch_linear(e, batch, &br->wk, e->x_mix, 0, e->k_buf, d_k, D, n_tok, 0) != 0) goto fail_batch;
            if (launch_linear(e, batch, &br->wv, e->x_mix, 0, e->v_buf, d_v, D, n_tok, 0) != 0) goto fail_batch;
            if (launch_linear(e, batch, &br->wo_gate, e->x_mix, 0, e->z_gate, d_o, D, n_tok, 0) != 0) goto fail_batch;
            if (launch_linear(e, batch, &br->w_decay, e->x_mix, 0, e->a_dec, gdp_H, D, n_tok, 0) != 0) goto fail_batch;
            if (launch_linear(e, batch, &br->w_beta, e->x_mix, 0, e->b_beta, gdp_H * gdp_P, D, n_tok, 0) != 0) goto fail_batch;
            pm_barrier(batch);

            /* 3 independent causal depthwise conv1d + SiLU run concurrently! */
            {
                PmArg qa[6] = { arg_int(n_tok), arg_int(d_q), arg_buf(e->q_buf, 0, (int64_t)n_tok * d_q), arg_w_u16(e, &br->q_conv1d), arg_buf(br->q_conv_state, 0, (int64_t)d_q * 3), arg_buf(e->q_tilde, 0, (int64_t)n_tok * d_q) };
                PmArg ka[6] = { arg_int(n_tok), arg_int(d_k), arg_buf(e->k_buf, 0, (int64_t)n_tok * d_k), arg_w_u16(e, &br->k_conv1d), arg_buf(br->k_conv_state, 0, (int64_t)d_k * 3), arg_buf(e->k_tilde, 0, (int64_t)n_tok * d_k) };
                PmArg va[6] = { arg_int(n_tok), arg_int(d_v), arg_buf(e->v_buf, 0, (int64_t)n_tok * d_v), arg_w_u16(e, &br->v_conv1d), arg_buf(br->v_conv_state, 0, (int64_t)d_v * 3), arg_buf(e->v_tilde, 0, (int64_t)n_tok * d_v) };
                if (pm_launch(batch, e->k[NK_GDP_CONV_SILU], (d_q + 127) / 128, 128, 128, qa, 6) != PM_OK) goto fail_batch;
                if (pm_launch(batch, e->k[NK_GDP_CONV_SILU], (d_k + 127) / 128, 128, 128, ka, 6) != PM_OK) goto fail_batch;
                if (pm_launch(batch, e->k[NK_GDP_CONV_SILU], (d_v + 127) / 128, 128, 128, va, 6) != PM_OK) goto fail_batch;
                pm_barrier(batch);
            }

            /* P=3 Householder GDP recurrence */
            {
                PmArg ra[14] = {
                    arg_int(n_tok), arg_int(gdp_H), arg_int(gdp_P), arg_int(gdp_Dk), arg_int(gdp_Dv),
                    arg_buf(e->q_tilde, 0, (int64_t)n_tok * d_q),
                    arg_buf(e->k_tilde, 0, (int64_t)n_tok * d_k),
                    arg_buf(e->v_tilde, 0, (int64_t)n_tok * d_v),
                    arg_buf(e->a_dec, 0, (int64_t)n_tok * gdp_H),
                    arg_buf(e->b_beta, 0, (int64_t)n_tok * gdp_H * gdp_P),
                    arg_w_u16(e, &br->a_log),
                    arg_w_u16(e, &br->dt_bias),
                    arg_buf(br->gdp_state, 0, (int64_t)gdp_H * gdp_Dv * gdp_Dk),
                    arg_buf(e->o_gdp, 0, (int64_t)n_tok * d_o)
                };
                if (pm_launch(batch, e->k[NK_GDP_RECUR], (int64_t)gdp_H * (gdp_Dv / 4), 128, 128, ra, 14) != PM_OK) goto fail_batch;
                pm_barrier(batch);
            }

            /* Mamba2-style gated per-head RMSNorm -> u_gdp */
            {
                PmArg na[7] = {
                    arg_int(gdp_H), arg_int(gdp_Dv), arg_f32(e->rms_eps),
                    arg_buf(e->o_gdp, 0, (int64_t)n_tok * d_o),
                    arg_buf(e->z_gate, 0, (int64_t)n_tok * d_o),
                    arg_w_u16(e, &br->o_norm),
                    arg_buf(e->u_gdp, 0, (int64_t)n_tok * d_o)
                };
                if (pm_launch(batch, e->k[NK_GDP_OUT_NORM], (int64_t)n_tok * gdp_H, 64, 64, na, 7) != PM_OK) goto fail_batch;
                pm_barrier(batch);
            }

            /* wo -> u_mix */
            if (launch_linear(e, batch, &br->wo, e->u_gdp, 0, e->u_mix, D, d_o, n_tok, 0) != 0) goto fail_batch;
            pm_barrier(batch);
        } else /* Sparse MQA + DSA */ {
            if (launch_linear(e, batch, &br->wq, e->x_mix, 0, e->q_buf, H * HD, D, n_tok, 0) != 0) goto fail_batch;
            if (launch_linear(e, batch, &br->wk, e->x_mix, 0, e->k_buf, HD, D, n_tok, 0) != 0) goto fail_batch;
            if (launch_linear(e, batch, &br->wv, e->x_mix, 0, e->v_buf, HD, D, n_tok, 0) != 0) goto fail_batch;
            if (launch_linear(e, batch, &br->idx_wk, e->x_mix, 0, e->k_idx_raw, dsa_D, D, n_tok, 0) != 0) goto fail_batch;
            if (need_dsa) {
                PmArg qln[6] = {
                    arg_int(D), arg_f32(e->dsa_norm_eps),
                    arg_buf(e->x_mix, 0, (int64_t)n_tok * D),
                    arg_w_u16(e, &br->idx_q_norm_w),
                    arg_w_u16(e, &br->idx_q_norm_b),
                    arg_buf(e->q_in_ln, 0, (int64_t)n_tok * D)
                };
                if (pm_launch(batch, e->k[NK_LAYERNORM_BATCH], n_tok, 128, 128, qln, 6) != PM_OK) goto fail_batch;
                if (launch_linear(e, batch, &br->idx_weights_proj, e->x_mix, 0, e->w_idx, dsa_H, D, n_tok, 0) != 0) goto fail_batch;
            }
            pm_barrier(batch);

            /* LayerNorm on k_idx_raw -> k_idx */
            {
                PmArg kln[6] = {
                    arg_int(dsa_D), arg_f32(e->dsa_norm_eps),
                    arg_buf(e->k_idx_raw, 0, (int64_t)n_tok * dsa_D),
                    arg_w_u16(e, &br->idx_k_norm_w),
                    arg_w_u16(e, &br->idx_k_norm_b),
                    arg_buf(e->k_idx, 0, (int64_t)n_tok * dsa_D)
                };
                if (pm_launch(batch, e->k[NK_LAYERNORM_BATCH], n_tok, 128, 128, kln, 6) != PM_OK) goto fail_batch;
                if (need_dsa) {
                    if (launch_linear(e, batch, &br->idx_wq_b, e->q_in_ln, 0, e->q_idx, dsa_H * dsa_D, D, n_tok, 0) != 0) goto fail_batch;
                }
                pm_barrier(batch);
            }

            /* Store K, V, k_idx into caches */
            {
                PmArg kvs[9] = {
                    arg_int(past_len), arg_int(HD), arg_int(dsa_D),
                    arg_buf(e->k_buf, 0, (int64_t)n_tok * HD),
                    arg_buf(e->v_buf, 0, (int64_t)n_tok * HD),
                    arg_buf(e->k_idx, 0, (int64_t)n_tok * dsa_D),
                    arg_buf(br->k_cache, 0, (int64_t)e->max_seq * HD),
                    arg_buf(br->v_cache, 0, (int64_t)e->max_seq * HD),
                    arg_buf(br->k_idx_cache, 0, (int64_t)e->max_seq * dsa_D)
                };
                if (pm_launch(batch, e->k[NK_KV_STORE], n_tok, 256, 256, kvs, 9) != PM_OK) goto fail_batch;
                pm_barrier(batch);
            }

            /* When kv_total > dsa_topk, compute DSA indexer scores on GPU and select top-2048 indices */
            if (need_dsa) {
                float wsc = 1.0f / sqrtf((float)(dsa_H * dsa_D));
                int64_t ditems = (int64_t)n_tok * (int64_t)((kv_total + 127) / 128);
                PmArg da[10] = {
                    arg_int(n_tok), arg_int(past_len), arg_int(kv_total),
                    arg_int(dsa_H), arg_int(dsa_D), arg_f32(wsc),
                    arg_buf(e->q_idx, 0, (int64_t)n_tok * dsa_H * dsa_D),
                    arg_buf(e->w_idx, 0, (int64_t)n_tok * dsa_H),
                    arg_buf(br->k_idx_cache, 0, (int64_t)e->max_seq * dsa_D),
                    arg_buf(e->dsa_scores, 0, (int64_t)n_tok * kv_total)
                };
                if (pm_launch(batch, e->k[NK_DSA_SCORES], ditems, 128, 128, da, 10) != PM_OK) goto fail_batch;
                double gs = 0;
                if (pm_wait(batch, &gs) != PM_OK) {
                    if (err) snprintf(err, err_cap, "pm_wait(dsa) failed: %s", pm_log());
                    return -1;
                }
                total_gpu += gs;
                batch = NULL;
                const float *sc_ptr = (const float *)pm_contents(e->dsa_scores);
                uint32_t *idx_ptr = (uint32_t *)pm_contents(e->dsa_topk_idx);
                for (int t = 0; t < n_tok; t++) {
                    int qlen = past_len + t + 1;
                    if (qlen > topk_dsa) {
                        select_topk_cpu(sc_ptr + (size_t)t * (size_t)kv_total, qlen, topk_dsa,
                                        idx_ptr + (size_t)t * (size_t)topk_dsa);
                    }
                }
                if (pm_begin_concurrent(&batch) != PM_OK) {
                    if (err) snprintf(err, err_cap, "pm_begin_concurrent(post-dsa) failed: %s", pm_log());
                    return -1;
                }
            }

            /* NoPE MQA attention */
            {
                PmArg aa[10] = {
                    arg_int(past_len), arg_int(H), arg_int(HD), arg_int(topk_dsa), arg_int(need_dsa ? 1 : 0),
                    arg_buf(e->q_buf, 0, (int64_t)n_tok * H * HD),
                    arg_buf(br->k_cache, 0, (int64_t)e->max_seq * HD),
                    arg_buf(br->v_cache, 0, (int64_t)e->max_seq * HD),
                    arg_buf(e->dsa_topk_idx, 0, (int64_t)n_tok * topk_dsa),
                    arg_buf(e->attn_out, 0, (int64_t)n_tok * H * HD)
                };
                if (pm_launch(batch, e->k[NK_MQA_ATTN], (int64_t)n_tok * ((H + 3) / 4), 128, 128, aa, 10) != PM_OK) goto fail_batch;
                pm_barrier(batch);
            }

            /* wo -> u_mix */
            if (launch_linear(e, batch, &br->wo, e->attn_out, 0, e->u_mix, D, H * HD, n_tok, 0) != 0) goto fail_batch;
            pm_barrier(batch);
        }

        /* WideResidualWriter: streams_mid = writer(streams_pre, u_mix) */
        {
            PmArg wa[7] = {
                arg_int(D), arg_int(S), arg_f32(e->max_forget),
                arg_buf(e->streams, 0, (int64_t)n_tok * S * D),
                arg_buf(e->u_mix, 0, (int64_t)n_tok * D),
                arg_w_u16(e, &br->attn_write_logit),
                arg_w_u16(e, &br->attn_ret_logit)
            };
            if (pm_launch(batch, e->k[NK_WIDE_WRITE], n_tok, 256, 256, wa, 7) != PM_OK) goto fail_batch;
            pm_barrier(batch);
        }

        /* FFN / Shortcut MoE branch */
        if (br->spec.ffn_kind == 1 /* Dense */) {
            PmArg ra[7] = {
                arg_int(D), arg_int(S), arg_f32(e->rms_eps),
                arg_buf(e->streams, 0, (int64_t)n_tok * S * D),
                arg_w_u16(e, &br->ffn_read_logit),
                arg_w_u16(e, &br->ffn_norm),
                arg_buf(e->x_ffn, 0, (int64_t)n_tok * D)
            };
            if (pm_launch(batch, e->k[NK_WIDE_READ_RMSNORM], n_tok, 256, 256, ra, 7) != PM_OK) goto fail_batch;
            pm_barrier(batch);

            if (launch_linear(e, batch, &br->dense_w1, e->x_ffn, 0, e->dense_h, (int)e->cfg.hidden_dim, D, n_tok, 2) != 0) goto fail_batch;
            pm_barrier(batch);
            if (launch_linear(e, batch, &br->dense_w2, e->dense_h, 0, e->u_ffn, D, (int)e->cfg.hidden_dim, n_tok, 0) != 0) goto fail_batch;
            pm_barrier(batch);

            PmArg wa[7] = {
                arg_int(D), arg_int(S), arg_f32(e->max_forget),
                arg_buf(e->streams, 0, (int64_t)n_tok * S * D),
                arg_buf(e->u_ffn, 0, (int64_t)n_tok * D),
                arg_w_u16(e, &br->ffn_write_logit),
                arg_w_u16(e, &br->ffn_ret_logit)
            };
            if (pm_launch(batch, e->k[NK_WIDE_WRITE], n_tok, 256, 256, wa, 7) != PM_OK) goto fail_batch;
            pm_barrier(batch);
        } else if (br->spec.ffn_kind == 2 /* Shortcut MoE */) {
            /* Concurrently read streams_pre -> x_sc AND streams_mid -> x_ffn */
            {
                PmArg sca[7] = {
                    arg_int(D), arg_int(S), arg_f32(e->rms_eps),
                    arg_buf(e->streams_pre, 0, (int64_t)n_tok * S * D),
                    arg_w_u16(e, &br->sc_read_logit),
                    arg_w_u16(e, &br->sc_pre_norm),
                    arg_buf(e->x_sc, 0, (int64_t)n_tok * D)
                };
                PmArg ffa[7] = {
                    arg_int(D), arg_int(S), arg_f32(e->rms_eps),
                    arg_buf(e->streams, 0, (int64_t)n_tok * S * D),
                    arg_w_u16(e, &br->ffn_read_logit),
                    arg_w_u16(e, &br->ffn_norm),
                    arg_buf(e->x_ffn, 0, (int64_t)n_tok * D)
                };
                if (pm_launch(batch, e->k[NK_WIDE_READ_RMSNORM], n_tok, 256, 256, sca, 7) != PM_OK) goto fail_batch;
                if (pm_launch(batch, e->k[NK_WIDE_READ_RMSNORM], n_tok, 256, 256, ffa, 7) != PM_OK) goto fail_batch;
                pm_barrier(batch);
            }

            /* Concurrently compute router_logits, z_in, and shared_w1(x_ffn) */
            if (launch_linear(e, batch, &br->gate_w, e->x_sc, 0, e->router_logits, ne, D, n_tok, 0) != 0) goto fail_batch;
            if (launch_linear(e, batch, &br->exp_down, e->x_sc, 0, e->z_in, e_lat, D, n_tok, 0) != 0) goto fail_batch;
            if (launch_linear(e, batch, &br->shared_w1, e->x_ffn, 0, e->h_sh, e_hid, D, n_tok, 2) != 0) goto fail_batch;
            pm_barrier(batch);

            /* Route top-K experts AND compute shared_w2 concurrently */
            {
                PmArg rta[7] = {
                    arg_int(ne), arg_int(tk), arg_f32(e->routed_scale),
                    arg_buf(e->router_logits, 0, (int64_t)n_tok * ne),
                    arg_w_f32(e, &br->router_biases),
                    arg_buf(e->topk_idx, 0, (int64_t)n_tok * tk),
                    arg_buf(e->topk_w, 0, (int64_t)n_tok * tk)
                };
                if (pm_launch(batch, e->k[NK_MOE_ROUTE], n_tok, 64, 64, rta, 7) != PM_OK) goto fail_batch;
                if (launch_linear(e, batch, &br->shared_w2, e->h_sh, 0, e->u_shared, D, e_hid, n_tok, 0) != 0) goto fail_batch;
                pm_barrier(batch);
            }

            /* Native MXFP4 routed experts W1 + Clamped ReLU^2 */
            {
                int64_t w1_items = (int64_t)n_tok * tk * ((e_hid + 7) / 8);
                PmArg w1a[10] = {
                    arg_int(tk), arg_int(e_hid), arg_int(e_lat), arg_f32(e->clamp_scale),
                    arg_buf(e->topk_idx, 0, (int64_t)n_tok * tk),
                    arg_buf(br->exp_desc_buf, 0, (int64_t)ne * 5),
                    arg_buf(e->z_in, 0, (int64_t)n_tok * e_lat),
                    arg_buf(e->shards[br->exp_sh0].buf, 0, (int64_t)(e->shards[br->exp_sh0].map_size / 2)),
                    arg_buf(e->shards[br->exp_sh1].buf, 0, (int64_t)(e->shards[br->exp_sh1].map_size / 2)),
                    arg_buf(e->h_exp, 0, (int64_t)n_tok * tk * e_hid)
                };
                if (pm_launch(batch, e->k[NK_MOE_MXFP4_W1], w1_items, 128, 128, w1a, 10) != PM_OK) goto fail_batch;
                pm_barrier(batch);
            }

            /* Native MXFP4 routed experts W2 + weighted combine -> z_out */
            {
                int64_t w2_items = (int64_t)n_tok * ((e_lat + 7) / 8);
                PmArg w2a[10] = {
                    arg_int(tk), arg_int(e_hid), arg_int(e_lat),
                    arg_buf(e->topk_idx, 0, (int64_t)n_tok * tk),
                    arg_buf(e->topk_w, 0, (int64_t)n_tok * tk),
                    arg_buf(br->exp_desc_buf, 0, (int64_t)ne * 5),
                    arg_buf(e->h_exp, 0, (int64_t)n_tok * tk * e_hid),
                    arg_buf(e->shards[br->exp_sh0].buf, 0, (int64_t)(e->shards[br->exp_sh0].map_size / 2)),
                    arg_buf(e->shards[br->exp_sh1].buf, 0, (int64_t)(e->shards[br->exp_sh1].map_size / 2)),
                    arg_buf(e->z_out, 0, (int64_t)n_tok * e_lat)
                };
                if (pm_launch(batch, e->k[NK_MOE_MXFP4_W2_COMBINE], w2_items, 128, 128, w2a, 10) != PM_OK) goto fail_batch;
                pm_barrier(batch);
            }

            /* routed_expert_norm(z_out) -> z_norm */
            {
                PmArg lna[5] = {
                    arg_int(e_lat), arg_f32(e->rms_eps),
                    arg_buf(e->z_out, 0, (int64_t)n_tok * e_lat),
                    arg_w_u16(e, &br->exp_norm),
                    arg_buf(e->z_norm, 0, (int64_t)n_tok * e_lat)
                };
                if (pm_launch(batch, e->k[NK_RMSNORM_BF16], n_tok, 256, 256, lna, 5) != PM_OK) goto fail_batch;
                pm_barrier(batch);
            }

            /* routed_expert_up_proj -> u_ffn, then u_ffn += u_shared */
            if (launch_linear(e, batch, &br->exp_up, e->z_norm, 0, e->u_ffn, D, e_lat, n_tok, 0) != 0) goto fail_batch;
            pm_barrier(batch);
            {
                int64_t ne_u = (int64_t)n_tok * D;
                PmArg adda[3] = { arg_int(ne_u), arg_buf(e->u_ffn, 0, ne_u), arg_buf(e->u_shared, 0, ne_u) };
                if (pm_launch(batch, e->k[NK_ADD_INPLACE], (ne_u + 255) / 256, 256, 256, adda, 3) != PM_OK) goto fail_batch;
                pm_barrier(batch);
            }

            /* WideResidualWriter: streams = writer(streams_mid, u_ffn) */
            {
                PmArg wa[7] = {
                    arg_int(D), arg_int(S), arg_f32(e->max_forget),
                    arg_buf(e->streams, 0, (int64_t)n_tok * S * D),
                    arg_buf(e->u_ffn, 0, (int64_t)n_tok * D),
                    arg_w_u16(e, &br->ffn_write_logit),
                    arg_w_u16(e, &br->ffn_ret_logit)
                };
                if (pm_launch(batch, e->k[NK_WIDE_WRITE], n_tok, 256, 256, wa, 7) != PM_OK) goto fail_batch;
                pm_barrier(batch);
            }
        }
    }

    /* 3. Final readout + LM head for last token when requested */
    if (want_logits) {
        PmArg fa[7] = {
            arg_int(D), arg_int(S), arg_f32(e->rms_eps),
            arg_buf(e->streams, 0, (int64_t)n_tok * S * D),
            arg_w_u16(e, &e->final_read_logit),
            arg_w_u16(e, &e->final_norm),
            arg_buf(e->h_final, 0, (int64_t)n_tok * D)
        };
        if (pm_launch(batch, e->k[NK_WIDE_READ_RMSNORM], n_tok, 256, 256, fa, 7) != PM_OK) goto fail_batch;
        pm_barrier(batch);

        int64_t last_off = (int64_t)(n_tok - 1) * (int64_t)D * (int64_t)sizeof(float);
        if (launch_linear(e, batch, &e->lm_head, e->h_final, last_off, e->logits,
                          (int)e->cfg.vocab_size, D, 1, 0) != 0) goto fail_batch;
    }

    {
        double gs = 0;
        if (pm_wait(batch, &gs) != PM_OK) {
            if (err) snprintf(err, err_cap, "pm_wait failed: %s", pm_log());
            return -1;
        }
        total_gpu += gs;
    }
    e->pos += n_tok;
    if (gpu_sec_out) *gpu_sec_out += total_gpu;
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

/* ---- Sampling (Greedy / Temperature + Min-P + Top-P) ---- */
static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s ? *s : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

typedef struct { float p; uint32_t id; } NcProb;
static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const NcProb *)a)->p, pb = ((const NcProb *)b)->p;
    return (pb > pa) - (pb < pa);
}

uint32_t nc_metal_sample(const NcMetalEngine *e, float temperature, float top_p,
                         float min_p, uint64_t *rng_state) {
    const float *logits = nc_metal_logits(e);
    int V = (int)e->cfg.vocab_size;
    float max_l = -1.0e30f;
    uint32_t best = 0;
    for (int i = 0; i < V; i++) {
        if (logits[i] > max_l) { max_l = logits[i]; best = (uint32_t)i; }
    }
    if (temperature <= 1.0e-5f) return best;

    float inv_t = 1.0f / temperature;
    float min_logit = max_l + (min_p > 0.0f ? logf(min_p) / inv_t : -1.0e9f);
    NcProb *cand = (NcProb *)malloc(2048 * sizeof(NcProb));
    if (!cand) return best;
    int nc = 0;
    double sum_all = 0.0;
    for (int i = 0; i < V; i++) {
        float l = logits[i];
        if (l >= min_logit && nc < 2048) {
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
    double r = ((double)(xorshift64(rng_state) >> 11) * (1.0 / 9007199254740992.0)) * keep_sum;
    double acc = 0.0;
    uint32_t chosen = cand[0].id;
    for (int i = 0; i < keep; i++) {
        acc += cand[i].p;
        if (acc >= r) { chosen = cand[i].id; break; }
    }
    free(cand);
    return chosen;
}

#else /* NC_METAL_SERVE_ONLY: C++17 CLI + OpenAI HTTP SSE Server */

#include "nemochonk-serve.h"

#endif
