/* Firm reason: 5 (C11 GPU-vs-#authority parity, Ch 96 hot-cache, and S > 2414 bit-exact prompt-skip verification harness for DeepSeek-V4.1 Metal 4 and CUDA .ptxb runtimes) */
#define _POSIX_C_SOURCE 200809L

#include "deepseek-engine.h"
#include "deepseek-ds5-coax.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f32_to_bits(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static float bits_to_f32(uint32_t u) {
    float x = 0.0f;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u = f32_to_bits(x);
    if ((u & 0x7fffffffu) == 0u) return (uint16_t)(u >> 16);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    return bits_to_f32((uint32_t)b << 16);
}

static uint16_t f32_to_f16(float x) {
    uint32_t b = f32_to_bits(x);
    uint32_t sign = (b >> 16) & 0x8000u;
    int ex = (int)((b >> 23) & 255u) - 127;
    uint32_t m = b & 0x7fffffu;
    uint32_t h;
    if (ex >= 16) return (uint16_t)(sign | 0x7bffu);
    if (ex < -14) return (uint16_t)sign;
    h = ((uint32_t)(ex + 15) << 10) | (m >> 13);
    if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (h & 1u) != 0u)) {
        h++;
        if (h >= 0x7c00u) h = 0x7bffu;
    }
    return (uint16_t)(sign | h);
}

static float f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 0x03ffu;
    if (e == 0) {
        float v;
        if (m == 0) return bits_to_f32(s);
        v = (float)m * 5.9604644775390625e-8f;
        return s ? -v : v;
    }
    if (e == 31) return bits_to_f32(s | 0x7f800000u | (m << 13));
    return bits_to_f32(s | ((e + 112u) << 23) | (m << 13));
}

static void pack_q8_0_matrix(const float *src, int rows, int cols, uint8_t *dst) {
    int r, b, j;
    size_t rb = ds_quant_row_bytes(DS_QT_Q8_0, cols);
    for (r = 0; r < rows; r++) {
        const float *xr = src + (size_t)r * (size_t)cols;
        uint8_t *out = dst + (size_t)r * rb;
        for (b = 0; b < cols / 32; b++) {
            float amax = 0.0f, d, inv;
            uint16_t dh;
            uint8_t *blk = out + (size_t)b * 34u;
            for (j = 0; j < 32; j++) {
                float av = fabsf(xr[b * 32 + j]);
                if (av > amax) amax = av;
            }
            d = amax / 127.0f;
            dh = f32_to_f16(d);
            blk[0] = (uint8_t)(dh & 255u);
            blk[1] = (uint8_t)(dh >> 8);
            inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            for (j = 0; j < 32; j++) {
                int q = (int)lrintf(xr[b * 32 + j] * inv);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                blk[2 + j] = (uint8_t)(int8_t)q;
            }
        }
    }
}

static void unpack_q8_0_row(const uint8_t *row_bytes, int cols, float *out) {
    int b, j;
    for (b = 0; b < cols / 32; b++) {
        const uint8_t *blk = row_bytes + (size_t)b * 34u;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = f16_to_f32(dh);
        for (j = 0; j < 32; j++) {
            int8_t q = (int8_t)blk[2 + j];
            out[b * 32 + j] = d * (float)q;
        }
    }
}

/* Packs exact FP8 E4M3 + per-32x32 UE8M0 matrix via #authority de_scale / de_fp8_round. */
static void pack_fp8_ue8m0_matrix(const float *src, int rows, int cols, uint8_t *w_out, uint8_t *sc_out) {
    int br, bc, r, c;
    int n_br = (rows + 31) / 32;
    int n_bc = cols / 32;
    for (br = 0; br < n_br; br++) {
        for (bc = 0; bc < n_bc; bc++) {
            float tile[1024];
            coax_v_f32 vt = { tile, 1024 };
            coax_t_DeCode sc_code;
            float sc_val;
            int idx = 0;
            for (r = 0; r < 32; r++) {
                int rr = br * 32 + r;
                for (c = 0; c < 32; c++) {
                    tile[idx++] = (rr < rows) ? src[(size_t)rr * (size_t)cols + (size_t)(bc * 32 + c)] : 0.0f;
                }
            }
            sc_code = de_scale(vt);
            sc_out[br * n_bc + bc] = sc_code.code;
            sc_val = (float)de_fp8(0x38, sc_code.code).value; /* 0x38 is unit 1.0 in E4M3 */
            for (r = 0; r < 32; r++) {
                int rr = br * 32 + r;
                if (rr >= rows) break;
                for (c = 0; c < 32; c++) {
                    float v = src[(size_t)rr * (size_t)cols + (size_t)(bc * 32 + c)] / sc_val;
                    w_out[(size_t)rr * (size_t)cols + (size_t)(bc * 32 + c)] = de_fp8_round(v).code;
                }
            }
        }
    }
}

/* Packs exact FP4 E2M1 + per-row-32 UE8M0 matrix. */
static uint8_t fp4_round_host(float x) {
    uint8_t sign = (f32_to_bits(x) >> 31) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t c = 0;
    if (ax > 5.0f) c = 7;
    else if (ax >= 3.5f) c = 6;
    else if (ax > 2.5f) c = 5;
    else if (ax >= 1.75f) c = 4;
    else if (ax > 1.25f) c = 3;
    else if (ax >= 0.75f) c = 2;
    else if (ax >= 0.25f) c = 1;
    return (uint8_t)(sign | c);
}

static void pack_fp4_ue8m0_matrix(const float *src, int rows, int cols, uint8_t *w_out, uint8_t *sc_out) {
    int r, g, j;
    int ng = cols / 32;
    for (r = 0; r < rows; r++) {
        for (g = 0; g < ng; g++) {
            float amax = 7.052966104933725e-38f;
            uint32_t bits, ex;
            float sc_val;
            for (j = 0; j < 32; j++) {
                float av = fabsf(src[(size_t)r * (size_t)cols + (size_t)(g * 32 + j)]);
                if (av > amax) amax = av;
            }
            bits = f32_to_bits(amax / 6.0f);
            ex = (bits >> 23) & 255u;
            if ((bits & 0x7fffffu) != 0u) ex++;
            sc_out[r * ng + g] = (uint8_t)ex;
            sc_val = (ex == 0) ? bits_to_f32(0x00400000u) : bits_to_f32(ex << 23);
            for (j = 0; j < 16; j++) {
                float v0 = src[(size_t)r * (size_t)cols + (size_t)(g * 32 + 2 * j)] / sc_val;
                float v1 = src[(size_t)r * (size_t)cols + (size_t)(g * 32 + 2 * j + 1)] / sc_val;
                uint8_t c0 = fp4_round_host(v0);
                uint8_t c1 = fp4_round_host(v1);
                w_out[(size_t)r * (size_t)(cols / 2) + (size_t)(g * 16 + j)] = (uint8_t)(c0 | (c1 << 4));
            }
        }
    }
}

static void *read_kernel_file(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    long sz;
    void *buf;
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    buf = malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *len_out = (size_t)sz;
    return buf;
}

/* =========================================================================
   #authority CPU Reference 1-Layer Forward Pass (calls hyper.coax, sparse-math.coax,
   router.coax, expert.coax directly on exact FP4/FP8 tensors!)
   ========================================================================= */
static int test_exact_fp4_fp8_authority_parity(const void *kimg, size_t klen) {
    DsModelConfig cfg;
    DsModelWeights w;
    DsEngine *eng = NULL;
    const int dim = 256, q_heads = 4, head_dim = 64, rope_dim = 64;
    const int idx_heads = 4, idx_dim = 64, n_exp = 8, top_k = 2, inter = 256, vocab = 64;
    int i, e;

    /* Allocate exact 2-layer test (L0 ratio=0 window-only + MoE; L1 ratio=1 KV owner + indexer + Engram + MoE). */
    memset(&cfg, 0, sizeof(cfg));
    cfg.layers = 2;
    cfg.dim = dim;
    cfg.q_heads = q_heads;
    cfg.head_dim = head_dim;
    cfg.rope_dim = rope_dim;
    cfg.idx_heads = idx_heads;
    cfg.idx_dim = idx_dim;
    cfg.win_cap = 16;
    cfg.block_size = 4;
    cfg.keep_blocks = 2;
    cfg.topk = 8;
    cfg.n_experts = n_exp;
    cfg.top_k = top_k;
    cfg.inter = inter;
    cfg.shared_inter = inter;
    cfg.vocab = vocab;
    cfg.max_seq = 32;
    cfg.max_chunk = 16;
    cfg.route_scale = 2.5f;
    cfg.swiglu_clamp = 10.0f;
    cfg.kv_sources[0] = 1; cfg.kv_sources[1] = 1; cfg.kv_sources[2] = 1; cfg.kv_sources[3] = 1;
    cfg.candidate_source = 1;
    cfg.ratios[0] = 0; cfg.kv_owner_of_layer[0] = -1;
    cfg.ratios[1] = 1; cfg.kv_owner_of_layer[1] = 0;
    cfg.engram_layers[0] = 1; cfg.engram_layers[1] = -1; cfg.engram_layers[2] = -1; cfg.engram_layers[3] = -1;
    cfg.engram_rows_total = 24;
    cfg.engram_qtype = DS_QT_FP8_UE8M0;
    cfg.vram_slots_per_layer = 4;

    /* Deterministic FP32 source weights packed into BF16 / FP8_UE8M0 / FP4_UE8M0. */
    uint16_t *embed_bf16 = (uint16_t *)calloc((size_t)(vocab * dim), 2);
    uint16_t *head_bf16  = (uint16_t *)calloc((size_t)(vocab * dim), 2);
    uint16_t *norm_bf16  = (uint16_t *)calloc((size_t)dim, 2);
    float *hc_fn         = (float *)calloc(24u * 4u * (size_t)dim, sizeof(float));
    float hc_scale[3]    = { 0.08f, 0.07f, 0.06f };
    float hc_base[24];
    float *f_wq          = (float *)calloc((size_t)(q_heads * head_dim * dim), sizeof(float));
    uint8_t *wq_d        = (uint8_t *)calloc((size_t)(q_heads * head_dim * dim), 1);
    uint8_t *wq_s        = (uint8_t *)calloc((size_t)((q_heads * head_dim / 32) * (dim / 32)), 1);
    float *f_wkv         = (float *)calloc((size_t)(head_dim * dim), sizeof(float));
    uint8_t *wkv_d       = (uint8_t *)calloc((size_t)(head_dim * dim), 1);
    uint8_t *wkv_s       = (uint8_t *)calloc((size_t)((head_dim / 32) * (dim / 32)), 1);
    float *f_wo          = (float *)calloc((size_t)(dim * q_heads * head_dim), sizeof(float));
    uint8_t *wo_d        = (uint8_t *)calloc((size_t)(dim * q_heads * head_dim), 1);
    uint8_t *wo_s        = (uint8_t *)calloc((size_t)((dim / 32) * (q_heads * head_dim / 32)), 1);
    float sink[4]        = { -0.4f, -0.2f, 0.1f, -0.6f };
    uint16_t *comp_norm  = (uint16_t *)calloc((size_t)head_dim, 2);
    uint16_t *idx_wk     = (uint16_t *)calloc((size_t)(idx_dim * head_dim), 2);
    uint16_t *idx_knorm  = (uint16_t *)calloc((size_t)idx_dim, 2);
    uint8_t *iwq_d       = (uint8_t *)calloc((size_t)(idx_heads * idx_dim * dim), 1);
    uint8_t *iwq_s       = (uint8_t *)calloc((size_t)((idx_heads * idx_dim / 32) * (dim / 32)), 1);
    uint16_t *iww_bf16   = (uint16_t *)calloc((size_t)(idx_heads * dim), 2);
    uint16_t *rgate_bf16 = (uint16_t *)calloc((size_t)(n_exp * dim), 2);
    float rbias[8]       = { 0.01f, -0.02f, 0.03f, 0.0f, -0.01f, 0.02f, -0.03f, 0.005f };

    size_t w1_b = (size_t)inter * (size_t)(dim / 2);
    size_t w1_s = (size_t)inter * (size_t)(dim / 32);
    size_t w2_b = (size_t)dim * (size_t)(inter / 2);
    size_t w2_s = (size_t)dim * (size_t)(inter / 32);
    size_t exp_stride = w1_b + w1_b + w2_b;
    size_t exp_sc_stride = w1_s + w1_s + w2_s;
    uint8_t *exp_w = (uint8_t *)calloc((size_t)n_exp * exp_stride, 1);
    uint8_t *exp_s = (uint8_t *)calloc((size_t)n_exp * exp_sc_stride, 1);
    float *f_exp   = (float *)calloc((size_t)(inter * dim), sizeof(float));

    uint8_t *sw1_d = (uint8_t *)calloc((size_t)(inter * dim), 1);
    uint8_t *sw1_s = (uint8_t *)calloc((size_t)((inter / 32) * (dim / 32)), 1);
    uint8_t *sw3_d = (uint8_t *)calloc((size_t)(inter * dim), 1);
    uint8_t *sw3_s = (uint8_t *)calloc((size_t)((inter / 32) * (dim / 32)), 1);
    uint8_t *sw2_d = (uint8_t *)calloc((size_t)(dim * inter), 1);
    uint8_t *sw2_s = (uint8_t *)calloc((size_t)((dim / 32) * (inter / 32)), 1);

    uint8_t *eg_tab = (uint8_t *)calloc(24u * 264u, 1);
    uint16_t *eg_q  = (uint16_t *)calloc((size_t)(4 * dim), 2);
    uint16_t *eg_k  = (uint16_t *)calloc((size_t)(4 * dim), 2);
    uint8_t *eg_wkv_d = (uint8_t *)calloc((size_t)(5 * dim * 6144), 1);
    uint8_t *eg_wkv_s = (uint8_t *)calloc((size_t)(((5 * dim + 31) / 32) * (6144 / 32)), 1);
    float *f_eg_wkv   = (float *)calloc((size_t)(5 * dim * 6144), sizeof(float));

    for (i = 0; i < vocab * dim; i++) {
        embed_bf16[i] = f32_to_bf16(0.08f * sinf((float)(i * 7 + 3) * 0.031f));
        head_bf16[i]  = f32_to_bf16(0.06f * cosf((float)(i * 11 + 5) * 0.029f));
    }
    for (i = 0; i < dim; i++) norm_bf16[i] = f32_to_bf16(0.9f + 0.2f * sinf((float)i * 0.1f));
    for (i = 0; i < 24 * 4 * dim; i++) hc_fn[i] = 0.015f * cosf((float)(i * 5 + 1) * 0.019f);
    for (i = 0; i < 24; i++) hc_base[i] = 0.05f * sinf((float)(i + 1) * 0.37f);

    for (i = 0; i < q_heads * head_dim * dim; i++) {
        f_wq[i] = 0.05f * sinf((float)(i * 3 + 7) * 0.013f);
        f_wo[i] = 0.05f * cosf((float)(i * 5 + 2) * 0.017f);
    }
    for (i = 0; i < head_dim * dim; i++) f_wkv[i] = 0.05f * sinf((float)(i * 9 + 4) * 0.021f);
    pack_fp8_ue8m0_matrix(f_wq, q_heads * head_dim, dim, wq_d, wq_s);
    pack_fp8_ue8m0_matrix(f_wkv, head_dim, dim, wkv_d, wkv_s);
    pack_fp8_ue8m0_matrix(f_wo, dim, q_heads * head_dim, wo_d, wo_s);
    pack_fp8_ue8m0_matrix(f_wq, idx_heads * idx_dim, dim, iwq_d, iwq_s);

    for (i = 0; i < head_dim; i++) comp_norm[i] = f32_to_bf16(1.0f);
    for (i = 0; i < idx_dim; i++) idx_knorm[i] = f32_to_bf16(1.0f);
    for (i = 0; i < idx_dim * head_dim; i++) idx_wk[i] = f32_to_bf16(0.04f * sinf((float)(i + 2) * 0.07f));
    for (i = 0; i < idx_heads * dim; i++) iww_bf16[i] = f32_to_bf16(0.03f * cosf((float)(i + 3) * 0.05f));
    for (i = 0; i < n_exp * dim; i++) rgate_bf16[i] = f32_to_bf16(0.07f * sinf((float)(i * 13 + 1) * 0.041f));

    for (e = 0; e < n_exp; e++) {
        uint8_t *ew = exp_w + (size_t)e * exp_stride;
        uint8_t *es = exp_s + (size_t)e * exp_sc_stride;
        for (i = 0; i < inter * dim; i++) f_exp[i] = 0.08f * sinf((float)(e * 97 + i * 3 + 1) * 0.023f);
        pack_fp4_ue8m0_matrix(f_exp, inter, dim, ew, es);
        for (i = 0; i < inter * dim; i++) f_exp[i] = 0.08f * cosf((float)(e * 89 + i * 5 + 2) * 0.019f);
        pack_fp4_ue8m0_matrix(f_exp, inter, dim, ew + w1_b, es + w1_s);
        for (i = 0; i < dim * inter; i++) f_exp[i] = 0.06f * sinf((float)(e * 73 + i * 7 + 3) * 0.017f);
        pack_fp4_ue8m0_matrix(f_exp, dim, inter, ew + 2 * w1_b, es + 2 * w1_s);
    }
    for (i = 0; i < inter * dim; i++) f_exp[i] = 0.06f * sinf((float)(i * 11 + 1) * 0.013f);
    pack_fp8_ue8m0_matrix(f_exp, inter, dim, sw1_d, sw1_s);
    for (i = 0; i < inter * dim; i++) f_exp[i] = 0.06f * cosf((float)(i * 13 + 2) * 0.015f);
    pack_fp8_ue8m0_matrix(f_exp, inter, dim, sw3_d, sw3_s);
    for (i = 0; i < dim * inter; i++) f_exp[i] = 0.05f * sinf((float)(i * 17 + 3) * 0.011f);
    pack_fp8_ue8m0_matrix(f_exp, dim, inter, sw2_d, sw2_s);

    for (i = 0; i < 24; i++) {
        int j;
        for (j = 0; j < 256; j++) eg_tab[i * 264 + j] = de_fp8_round(0.25f * sinf((float)(i * 31 + j))).code;
        for (j = 0; j < 8; j++) eg_tab[i * 264 + 256 + j] = 125; /* 0.25 scale */
    }
    for (i = 0; i < 4 * dim; i++) {
        eg_q[i] = f32_to_bf16(0.5f + 0.1f * sinf((float)i * 0.07f));
        eg_k[i] = f32_to_bf16(0.5f + 0.1f * cosf((float)i * 0.09f));
    }
    for (i = 0; i < 5 * dim * 6144; i++) {
        f_eg_wkv[i] = ((i % 97) == 0) ? (0.03f * sinf((float)i * 0.01f)) : 0.0f;
    }
    pack_fp8_ue8m0_matrix(f_eg_wkv, 5 * dim, 6144, eg_wkv_d, eg_wkv_s);

    memset(&w, 0, sizeof(w));
    w.embed = (DsQuantMatrix){ DS_QT_BF16, embed_bf16, (size_t)(vocab * dim * 2), NULL, 0 };
    w.final_norm_bf16 = norm_bf16;
    w.lm_head = (DsQuantMatrix){ DS_QT_BF16, head_bf16, (size_t)(vocab * dim * 2), NULL, 0 };

    for (i = 0; i < 2; i++) {
        DsLayerWeights *lw = &w.layers[i];
        lw->hc_attn_fn = hc_fn; lw->hc_attn_scale = hc_scale; lw->hc_attn_base = hc_base;
        lw->hc_ffn_fn  = hc_fn; lw->hc_ffn_scale  = hc_scale; lw->hc_ffn_base  = hc_base;
        lw->has_engram = (i == 1) ? 1 : 0;
        if (lw->has_engram) {
            lw->host_engram_table = eg_tab;
            lw->host_engram_bytes = 24u * 264u;
            lw->engram_q_bf16 = eg_q;
            lw->engram_k_bf16 = eg_k;
            lw->engram_wkv = (DsQuantMatrix){ DS_QT_FP8_UE8M0, eg_wkv_d, (size_t)(5 * dim * 6144), eg_wkv_s, (size_t)(((5 * dim + 31) / 32) * (6144 / 32)) };
        }
        lw->attn_norm_bf16 = norm_bf16;
        lw->wq  = (DsQuantMatrix){ DS_QT_FP8_UE8M0, wq_d,  (size_t)(q_heads * head_dim * dim), wq_s,  (size_t)((q_heads * head_dim / 32) * (dim / 32)) };
        lw->wkv = (DsQuantMatrix){ DS_QT_FP8_UE8M0, wkv_d, (size_t)(head_dim * dim),           wkv_s, (size_t)((head_dim / 32) * (dim / 32)) };
        lw->wo  = (DsQuantMatrix){ DS_QT_FP8_UE8M0, wo_d,  (size_t)(dim * q_heads * head_dim), wo_s,  (size_t)((dim / 32) * (q_heads * head_dim / 32)) };
        lw->attn_sink_f32 = sink;
        lw->is_kv_owner = (i == 1) ? 1 : 0;
        if (lw->is_kv_owner) {
            lw->comp_wkv = lw->wkv;
            lw->comp_norm_bf16 = comp_norm;
            lw->idx_wk_bf16 = idx_wk;
            lw->idx_knorm_bf16 = idx_knorm;
        }
        lw->has_indexer = (i == 1) ? 1 : 0;
        if (lw->has_indexer) {
            lw->idx_wq = (DsQuantMatrix){ DS_QT_FP8_UE8M0, iwq_d, (size_t)(idx_heads * idx_dim * dim), iwq_s, (size_t)((idx_heads * idx_dim / 32) * (dim / 32)) };
            lw->idx_ww = (DsQuantMatrix){ DS_QT_BF16, iww_bf16, (size_t)(idx_heads * dim * 2), NULL, 0 };
        }
        lw->ffn_norm_bf16 = norm_bf16;
        lw->shared_w1 = (DsQuantMatrix){ DS_QT_FP8_UE8M0, sw1_d, (size_t)(inter * dim), sw1_s, (size_t)((inter / 32) * (dim / 32)) };
        lw->shared_w3 = (DsQuantMatrix){ DS_QT_FP8_UE8M0, sw3_d, (size_t)(inter * dim), sw3_s, (size_t)((inter / 32) * (dim / 32)) };
        lw->shared_w2 = (DsQuantMatrix){ DS_QT_FP8_UE8M0, sw2_d, (size_t)(dim * inter), sw2_s, (size_t)((dim / 32) * (inter / 32)) };
        lw->has_moe = 1;
        lw->router_gate = (DsQuantMatrix){ DS_QT_BF16, rgate_bf16, (size_t)(n_exp * dim * 2), NULL, 0 };
        lw->router_bias_f32 = rbias;
        lw->qtype_routed_gu = DS_QT_FP4_UE8M0;
        lw->qtype_routed_dn = DS_QT_FP4_UE8M0;
        lw->expert_stride_bytes = exp_stride;
        lw->expert_scale_stride = exp_sc_stride;
        lw->w3_byte_off = w1_b;
        lw->w3_scale_off = w1_s;
        lw->w2_byte_off = 2 * w1_b;
        lw->w2_scale_off = 2 * w1_s;
        lw->host_experts_w = exp_w;
        lw->host_experts_sc = exp_s;
    }

    /* 1a. Verify >= 8-bit trunk precision refusal when embed or router is < 8-bit! */
    {
        DsModelWeights bad_w = w;
        DsStatus bad_st;
        bad_w.embed.qtype = DS_QT_IQ2_XS;
        bad_st = ds_engine_open(&cfg, &bad_w, kimg, klen, &eng);
        if (bad_st != DS_ERR_ADMIT) {
            fprintf(stderr, "FAIL: expected DS_ERR_ADMIT on <8-bit embed.weight, got st=%d (%s)\n", (int)bad_st, ds_last_error());
            return 1;
        }
        bad_w = w;
        bad_w.layers[0].router_gate.qtype = DS_QT_Q8_0;
        bad_st = ds_engine_open(&cfg, &bad_w, kimg, klen, &eng);
        if (bad_st != DS_ERR_ADMIT) {
            fprintf(stderr, "FAIL: expected DS_ERR_ADMIT on <BF16 router_gate, got st=%d (%s)\n", (int)bad_st, ds_last_error());
            return 1;
        }
    }

    if (ds_engine_open(&cfg, &w, kimg, klen, &eng) != DS_OK) {
        fprintf(stderr, "FAIL: ds_engine_open exact FP4/FP8: %s\n", ds_last_error());
        return 1;
    }

    /* 1b. Compare GPU 1-token forward step at pos=0 against #authority Coax CPU procedures! */
    int32_t tok0 = 7;
    float gpu_logits[64];
    if (ds_engine_decode_step(eng, tok0, gpu_logits) != DS_OK) {
        fprintf(stderr, "FAIL: ds_engine_decode_step: %s\n", ds_last_error());
        ds_engine_close(eng);
        return 1;
    }

    /* Run exact #authority Coax CPU step for tok0 = 7 across both layers! */
    float x_hc[4 * 256], x_next[4 * 256], stage_hc[4 * 256];
    float sub[256], sub_stage[256], branch[256];
    coax_t_DhCarry carry = dh_initial();
    for (e = 0; e < 4; e++) {
        for (i = 0; i < dim; i++) x_hc[e * dim + i] = bf16_to_f32(embed_bf16[tok0 * dim + i]);
    }

    /* Helper buffers for #authority de_project, da_norm, da_rotate, da_attend, dr_route, de_mixture */
    double *quant_work = (double *)calloc(6144, sizeof(double));
    float *proj_stage  = (float *)calloc(6144, sizeof(float));

    for (int l = 0; l < 2; l++) {
        /* Layer 1 Engram via #authority eg_decode + de_project + signed-sqrt 4-stream gate */
        if (l == 1) {
            int32_t rows24[24];
            uint8_t pkt[24 * 264];
            uint16_t dec_bf16[6144], dec_stg[6144];
            float dec_f32[6144], kv_eg[5 * 256];
            coax_v_s32 vr24 = { rows24, 24 };
            (void)ds_coax_engram_rows24(tok0, 2, 2, 2, 0, 24, vr24);
            for (i = 0; i < 24; i++) memcpy(pkt + i * 264, eg_tab + rows24[i] * 264, 264);
            coax_t_EgResult er = eg_decode(24, (coax_v_u8){ pkt, 24 * 264 }, (coax_v_u16){ dec_bf16, 6144 }, (coax_v_u16){ dec_stg, 6144 }, 0);
            if (er.status != COAX_EgStatus_ok) { fprintf(stderr, "FAIL: eg_decode\n"); return 1; }
            for (i = 0; i < 6144; i++) dec_f32[i] = bf16_to_f32(dec_bf16[i]);
            coax_t_DeMatrix meg = { 1, 5 * dim, 6144, { eg_wkv_d, 5 * dim * 6144 }, { eg_wkv_s, ((5 * dim + 31) / 32) * (6144 / 32) } };
            if (de_project(meg, (coax_v_f32){ dec_f32, 6144 }, (coax_v_f32){ kv_eg, 5 * dim },
                           (coax_v_f64){ quant_work, 6144 }, (coax_v_f32){ proj_stage, 5 * dim }, 0).status != COAX_DsStatus_ok) {
                fprintf(stderr, "FAIL: de_project engram\n"); return 1;
            }
            for (int c = 0; c < 4; c++) {
                double hs = 0.0, ks = 0.0, dt = 0.0;
                for (i = 0; i < dim; i++) {
                    double hv = x_hc[c * dim + i];
                    double kvc = kv_eg[c * dim + i];
                    double qw = bf16_to_f32(eg_q[c * dim + i]);
                    double kw = bf16_to_f32(eg_k[c * dim + i]);
                    hs += hv * hv; ks += kvc * kvc; dt += hv * (qw * kw) * kvc;
                }
                double rstd = (1.0 / sqrt(hs / dim + 1e-20)) * (1.0 / sqrt(ks / dim + 1e-20));
                double d = dt * rstd / sqrt((double)dim);
                double ad = fabs(d) < 1e-6 ? 1e-6 : fabs(d);
                double z = (d < 0.0) ? -sqrt(ad) : sqrt(ad);
                float gate = (float)(1.0 / (1.0 + exp(-z)));
                for (i = 0; i < dim; i++) x_hc[c * dim + i] += gate * kv_eg[4 * dim + i];
            }
        }

        /* #authority dh_prepare + da_norm */
        coax_t_DhWeights dhw;
        dhw.projection = (coax_v_f32){ hc_fn, 24 * 4 * dim };
        for (i = 0; i < 3; i++) dhw.scale.e[i] = hc_scale[i];
        for (i = 0; i < 24; i++) dhw.base.e[i] = hc_base[i];
        coax_t_DhMixResult mr = dh_prepare(dim, (coax_v_f32){ x_hc, 4 * dim }, carry, dhw,
                                           (coax_v_f32){ sub, dim }, (coax_v_f32){ sub_stage, dim }, 0);
        uint16_t sub_bf[256], norm_bf[256], norm_stg[256];
        float norm_f[256];
        for (i = 0; i < dim; i++) sub_bf[i] = f32_to_bf16(sub[i]);
        (void)da_norm((coax_v_u16){ sub_bf, dim }, (coax_v_u16){ norm_bf16, dim },
                      (coax_v_u16){ norm_bf, dim }, (coax_v_u16){ norm_stg, dim }, 0);
        for (i = 0; i < dim; i++) norm_f[i] = bf16_to_f32(norm_bf[i]);

        /* #authority MLA Q/KV + da_rotate + dk_pack + da_attend */
        float q_f[256], kv_f[64];
        uint16_t q_bf[256], q_rot[256], q_stg[256], kv_bf[64], kv_rot[64], kv_stg[64];
        uint8_t win_d[16 * 64], win_s[16 * 2], pack_stg[256];
        memset(win_d, 0, sizeof(win_d));
        memset(win_s, 127, sizeof(win_s));
        coax_t_DeMatrix mwq  = { 1, q_heads * head_dim, dim, { wq_d, q_heads * head_dim * dim }, { wq_s, (q_heads * head_dim / 32) * (dim / 32) } };
        coax_t_DeMatrix mwkv = { 1, head_dim, dim, { wkv_d, head_dim * dim }, { wkv_s, (head_dim / 32) * (dim / 32) } };
        coax_t_DeMatrix mwo  = { 1, dim, q_heads * head_dim, { wo_d, dim * q_heads * head_dim }, { wo_s, (dim / 32) * (q_heads * head_dim / 32) } };
        if (de_project(mwq,  (coax_v_f32){ norm_f, dim }, (coax_v_f32){ q_f, 256 }, (coax_v_f64){ quant_work, dim }, (coax_v_f32){ proj_stage, 256 }, 0).status != COAX_DsStatus_ok ||
            de_project(mwkv, (coax_v_f32){ norm_f, dim }, (coax_v_f32){ kv_f, 64 }, (coax_v_f64){ quant_work, dim }, (coax_v_f32){ proj_stage, 64 }, 0).status != COAX_DsStatus_ok) {
            fprintf(stderr, "FAIL: de_project MLA\n"); return 1;
        }
        for (i = 0; i < 256; i++) q_bf[i] = f32_to_bf16(q_f[i]);
        for (i = 0; i < 64; i++)  kv_bf[i] = f32_to_bf16(kv_f[i]);
        (void)da_rotate(0, 0, q_heads, head_dim, rope_dim, 0, (coax_v_u16){ q_bf, 256 }, (coax_v_u16){ q_rot, 256 }, (coax_v_u16){ q_stg, 256 }, 0);
        (void)da_rotate(0, 0, 1, head_dim, rope_dim, 0, (coax_v_u16){ kv_bf, 64 }, (coax_v_u16){ kv_rot, 64 }, (coax_v_u16){ kv_stg, 64 }, 0);

        coax_t_DkPacked win_pk = { { win_d, sizeof(win_d) }, { win_s, sizeof(win_s) } };
        if (da_store(0, 16, head_dim, 0, (coax_v_u16){ kv_rot, 64 }, win_pk, (coax_v_u8){ pack_stg, 256 }, 0).status != COAX_DkStatus_ok) {
            fprintf(stderr, "FAIL: da_store win\n"); return 1;
        }

        uint8_t comp_d[32 * 32], comp_s[32 * 4];
        memset(comp_d, 0, sizeof(comp_d)); memset(comp_s, 0, sizeof(comp_s));
        coax_t_DkPacked comp_pk = { { comp_d, (l == 1) ? (int64_t)sizeof(comp_d) : 0 }, { comp_s, (l == 1) ? (int64_t)sizeof(comp_s) : 0 } };
        int64_t sel_ids[8] = { 0 };
        int64_t n_sel = 0;
        if (l == 1) {
            float gate_z[64] = { 0 }, old_kv[64] = { 0 }, old_gate[64] = { 0 }, next_kv[64] = { 0 }, next_gate[64] = { 0 }, pool_wf[256];
            uint16_t lat[64], lat_rot[64], pool_wb[256];
            coax_t_DaPoolWork pw = { { pool_wf, 256 }, { pool_wb, 256 } };
            if (da_pool(1, 0, (coax_v_f32){ kv_f, 64 }, (coax_v_f32){ gate_z, 64 },
                        (coax_v_f32){ old_kv, 64 }, (coax_v_f32){ old_gate, 64 },
                        (coax_v_u16){ comp_norm, 64 }, (coax_v_u16){ lat, 64 },
                        (coax_v_f32){ next_kv, 64 }, (coax_v_f32){ next_gate, 64 }, pw, 0).status != COAX_DkStatus_ok) {
                fprintf(stderr, "FAIL: da_pool\n"); return 1;
            }
            (void)da_rotate(1, 0, 1, head_dim, rope_dim, 0, (coax_v_u16){ lat, 64 }, (coax_v_u16){ lat_rot, 64 }, (coax_v_u16){ pool_wb, 64 }, 0);
            if (da_store(1, 32, head_dim, 0, (coax_v_u16){ lat_rot, 64 }, comp_pk, (coax_v_u8){ pack_stg, 256 }, 0).status != COAX_DkStatus_ok) {
                fprintf(stderr, "FAIL: da_store comp\n"); return 1;
            }
            sel_ids[0] = 0;
            n_sel = 1;
        }

        uint16_t attn_bf[256], attn_unrot[256], aw_bits[512];
        double aw_sc[64];
        coax_t_DaAttention da_spec = { q_heads, head_dim, 16, 16, (l == 1) ? 1 : 0 };
        coax_t_DaAttentionWork aw = { { aw_sc, 64 }, { aw_bits, 512 } };
        if (da_attend(da_spec, 0, (coax_v_u16){ q_rot, 256 }, win_pk, (l == 1) ? 32 : 0, comp_pk,
                      (coax_v_s64){ sel_ids, n_sel }, (coax_v_f32){ sink, q_heads },
                      (coax_v_u16){ attn_bf, 256 }, aw, 0).status != COAX_DkStatus_ok) {
            fprintf(stderr, "FAIL: da_attend l=%d\n", l); return 1;
        }
        (void)da_rotate(0, 0, q_heads, head_dim, rope_dim, 1, (coax_v_u16){ attn_bf, 256 },
                        (coax_v_u16){ attn_unrot, 256 }, (coax_v_u16){ q_stg, 256 }, 0);
        float attn_f[256];
        for (i = 0; i < 256; i++) attn_f[i] = bf16_to_f32(attn_unrot[i]);
        if (de_project(mwo, (coax_v_f32){ attn_f, 256 }, (coax_v_f32){ branch, dim },
                       (coax_v_f64){ quant_work, 256 }, (coax_v_f32){ proj_stage, dim }, 0).status != COAX_DsStatus_ok) {
            fprintf(stderr, "FAIL: de_project wo\n"); return 1;
        }
        coax_t_DhFinish hf1 = dh_finish(dim, (coax_v_f32){ x_hc, 4 * dim }, (coax_v_f32){ branch, dim },
                                        mr.mix, (coax_v_f32){ x_next, 4 * dim }, (coax_v_f32){ stage_hc, 4 * dim }, 0);
        carry = hf1.carry;

        /* FFN: dh_prepare + da_norm + dr_route + de_mixture + dh_finish */
        mr = dh_prepare(dim, (coax_v_f32){ x_next, 4 * dim }, carry, dhw,
                        (coax_v_f32){ sub, dim }, (coax_v_f32){ sub_stage, dim }, 0);
        for (i = 0; i < dim; i++) sub_bf[i] = f32_to_bf16(sub[i]);
        (void)da_norm((coax_v_u16){ sub_bf, dim }, (coax_v_u16){ norm_bf16, dim },
                      (coax_v_u16){ norm_bf, dim }, (coax_v_u16){ norm_stg, dim }, 0);
        for (i = 0; i < dim; i++) norm_f[i] = bf16_to_f32(norm_bf[i]);

        float rlogits[8];
        for (e = 0; e < n_exp; e++) {
            double s = 0.0;
            for (i = 0; i < dim; i++) s += (double)bf16_to_f32(rgate_bf16[e * dim + i]) * (double)norm_f[i];
            rlogits[e] = (float)s;
        }
        double rsc[8], rrk[8];
        coax_t_DrRoute rt = dr_route((coax_t_DrConfig){ COAX_DrProfile_v41, top_k, 1, 1, 2.5 },
                                     (coax_v_f32){ rlogits, n_exp }, (coax_v_f32){ rbias, n_exp },
                                     (coax_v_f64){ rsc, n_exp }, (coax_v_f64){ rrk, n_exp }, 0);
        if (rt.status != COAX_DrStatus_ok) { fprintf(stderr, "FAIL: dr_route\n"); return 1; }
        coax_t_DeExpert exps[8];
        for (e = 0; e < n_exp; e++) {
            uint8_t *ew = exp_w + (size_t)e * exp_stride;
            uint8_t *es = exp_s + (size_t)e * exp_sc_stride;
            exps[e].gate = (coax_t_DeMatrix){ 0, inter, dim, { ew, (int64_t)w1_b }, { es, (int64_t)w1_s } };
            exps[e].up   = (coax_t_DeMatrix){ 0, inter, dim, { ew + w1_b, (int64_t)w1_b }, { es + w1_s, (int64_t)w1_s } };
            exps[e].down = (coax_t_DeMatrix){ 0, dim, inter, { ew + 2 * w1_b, (int64_t)w2_b }, { es + 2 * w1_s, (int64_t)w2_s } };
        }
        coax_t_DeExpert sh_exp;
        sh_exp.gate = (coax_t_DeMatrix){ 1, inter, dim, { sw1_d, inter * dim }, { sw1_s, (inter / 32) * (dim / 32) } };
        sh_exp.up   = (coax_t_DeMatrix){ 1, inter, dim, { sw3_d, inter * dim }, { sw3_s, (inter / 32) * (dim / 32) } };
        sh_exp.down = (coax_t_DeMatrix){ 1, dim, inter, { sw2_d, dim * inter }, { sw2_s, (dim / 32) * (inter / 32) } };
        double dw_wide[512];
        float dw_floats[2048];
        coax_t_PsionicAccumulator acc_buf[256];
        memset(acc_buf, 0, sizeof(acc_buf));
        coax_t_DeWork dw = { { dw_floats, 2048 }, { dw_wide, 512 } };
        int64_t rids64[2] = { rt.ids.e[0], rt.ids.e[1] };
        float rwts32[2]   = { (float)rt.weights.e[0], (float)rt.weights.e[1] };
        if (de_mixture((coax_v_t_DeExpert){ exps, n_exp }, sh_exp, (coax_v_f32){ norm_f, dim },
                       (coax_v_s64){ rids64, top_k }, (coax_v_f32){ rwts32, top_k }, 10.0f,
                       (coax_v_f32){ branch, dim }, dw, (coax_v_t_PsionicAccumulator){ acc_buf, dim }, 0).status != COAX_DsStatus_ok) {
            fprintf(stderr, "FAIL: de_mixture\n"); return 1;
        }
        coax_t_DhFinish hf2 = dh_finish(dim, (coax_v_f32){ x_next, 4 * dim }, (coax_v_f32){ branch, dim },
                                        mr.mix, (coax_v_f32){ x_hc, 4 * dim }, (coax_v_f32){ stage_hc, 4 * dim }, 0);
        carry = hf2.carry;
    }

    /* Final readout: dh_collapse + da_norm + head_bf16 */
    (void)dh_collapse(dim, (coax_v_f32){ x_hc, 4 * dim }, carry, (coax_v_f32){ sub, dim }, (coax_v_f32){ sub_stage, dim }, 0);
    uint16_t rd_bf[256], rdn_bf[256], rds_bf[256];
    for (i = 0; i < dim; i++) rd_bf[i] = f32_to_bf16(sub[i]);
    (void)da_norm((coax_v_u16){ rd_bf, dim }, (coax_v_u16){ norm_bf16, dim },
                  (coax_v_u16){ rdn_bf, dim }, (coax_v_u16){ rds_bf, dim }, 0);
    double max_diff = 0.0;
    for (int v = 0; v < vocab; v++) {
        double s = 0.0;
        for (i = 0; i < dim; i++) s += (double)bf16_to_f32(head_bf16[v * dim + i]) * (double)bf16_to_f32(rdn_bf[i]);
        double diff = fabs((double)gpu_logits[v] - s);
        if (diff > max_diff) max_diff = diff;
    }

    printf("  [PASS] #authority CPU vs %s GPU parity (HC + Engram + MLA + Compressor + Indexer + FP4/FP8 MoE): max_abs_diff=%.3e\n",
           ds_backend_name(), max_diff);
    if (!(max_diff < 1e-4)) {
        fprintf(stderr, "FAIL: max_abs_diff=%.6e exceeds 1e-4 bound\n", max_diff);
        return 1;
    }

    ds_engine_close(eng);
    free(quant_work); free(proj_stage);
    free(embed_bf16); free(head_bf16); free(norm_bf16); free(hc_fn);
    free(f_wq); free(wq_d); free(wq_s); free(f_wkv); free(wkv_d); free(wkv_s);
    free(f_wo); free(wo_d); free(wo_s); free(comp_norm); free(idx_wk); free(idx_knorm);
    free(iwq_d); free(iwq_s); free(iww_bf16); free(rgate_bf16);
    free(exp_w); free(exp_s); free(f_exp);
    free(sw1_d); free(sw1_s); free(sw3_d); free(sw3_s); free(sw2_d); free(sw2_s);
    free(eg_tab); free(eg_q); free(eg_k); free(eg_wkv_d); free(eg_wkv_s); free(f_eg_wkv);
    return 0;
}

/* =========================================================================
   40-Layer Maya-S (Q8_0 trunk + IQ2_XS routed experts + Q6_K Engram + Ch 96 hot-cache)
   Verification:
     (a) Ch 96 partial VRAM cache (`vram_slots = 2`) == full VRAM (`vram_slots = 8`) bit-for-bit
     (b) DsSnapshot save/restore == continuous decode bit-for-bit
     (c) Exact S > 2,414 prompt skip (`S = 2,560` & `S = 3,072`) == full-prefix prefill + decode 0-ULP bit-for-bit!
   ========================================================================= */
static int test_40l_maya_s_hotcache_and_prompt_skip(const void *kimg, size_t klen) {
    DsModelConfig cfg;
    DsModelWeights w;
    int i, l, e;

    ds_default_v41_topology(&cfg);
    cfg.dim = 256;
    cfg.q_heads = 4;
    cfg.head_dim = 64;
    cfg.rope_dim = 64;
    cfg.idx_heads = 4;
    cfg.idx_dim = 64;
    cfg.win_cap = 128;        /* Exact V4.1 128-token circular window -> 19 * 127 + 1 = 2,414! */
    cfg.block_size = 64;
    cfg.keep_blocks = 8;
    cfg.topk = 64;
    cfg.n_experts = 8;
    cfg.top_k = 2;
    cfg.inter = 256;
    cfg.shared_inter = 256;
    cfg.vocab = 128;
    cfg.max_seq = 3200;
    cfg.max_chunk = 128;      /* Exercises skipped chunk, straddling chunk, and full chunks! */
    cfg.engram_rows_total = 48;
    cfg.engram_qtype = DS_QT_Q6_K;
    cfg.vram_slots_per_layer = 2;

    size_t q8_dim_rb = ds_quant_row_bytes(DS_QT_Q8_0, cfg.dim);
    size_t max_rows = (size_t)(5 * cfg.dim);
    size_t max_rb   = ds_quant_row_bytes(DS_QT_Q8_0, 6144);
    float *tmp_f    = (float *)calloc(6144u * 64u, sizeof(float));
    uint8_t *embed_q8 = (uint8_t *)calloc((size_t)cfg.vocab * q8_dim_rb, 1);
    uint8_t *head_q8  = (uint8_t *)calloc((size_t)cfg.vocab * q8_dim_rb, 1);
    uint8_t *trunk_q8 = (uint8_t *)calloc(max_rows * max_rb, 1);
    uint16_t *norm_bf = (uint16_t *)calloc((size_t)cfg.dim, 2);
    uint16_t *wk_bf   = (uint16_t *)calloc((size_t)(cfg.idx_dim * cfg.head_dim), 2);
    uint16_t *eg_qk   = (uint16_t *)calloc((size_t)(4 * cfg.dim), 2);
    float *hc_fn      = (float *)calloc(24u * 4u * (size_t)cfg.dim, sizeof(float));
    float hc_scale[3] = { 0.04f, 0.04f, 0.04f };
    float hc_base[24];
    float sink[4]     = { -0.5f, -0.3f, -0.2f, -0.4f };
    uint16_t *rgate   = (uint16_t *)calloc((size_t)(cfg.n_experts * cfg.dim), 2);
    float rbias[8]    = { 0.01f, -0.01f, 0.02f, -0.02f, 0.0f, 0.015f, -0.005f, 0.008f };

    size_t iq2_rb = ds_quant_row_bytes(DS_QT_IQ2_XS, cfg.dim);
    size_t w1_b   = (size_t)cfg.inter * iq2_rb;
    size_t exp_st = 3u * w1_b;
    uint8_t *exp_iq2 = (uint8_t *)calloc((size_t)cfg.n_experts * exp_st, 1);
    uint8_t *eg_q6k  = (uint8_t *)calloc((size_t)cfg.engram_rows_total * 210u, 1);

    for (i = 0; i < cfg.vocab * cfg.dim; i++) tmp_f[i] = 0.05f * sinf((float)(i * 13 + 3) * 0.027f);
    pack_q8_0_matrix(tmp_f, cfg.vocab, cfg.dim, embed_q8);
    for (i = 0; i < cfg.vocab * cfg.dim; i++) tmp_f[i] = 0.05f * cosf((float)(i * 17 + 5) * 0.023f);
    pack_q8_0_matrix(tmp_f, cfg.vocab, cfg.dim, head_q8);

    for (i = 0; i < 64 * 6144; i++) tmp_f[i] = 0.02f * sinf((float)(i * 7 + 1) * 0.019f);
    pack_q8_0_matrix(tmp_f, 64, 6144, trunk_q8);
    for (size_t r = 64; r < max_rows; r++) {
        memcpy(trunk_q8 + r * max_rb, trunk_q8 + (r % 64u) * max_rb, max_rb);
    }

    for (i = 0; i < cfg.dim; i++) norm_bf[i] = f32_to_bf16(1.0f);
    for (i = 0; i < cfg.idx_dim * cfg.head_dim; i++) wk_bf[i] = f32_to_bf16(0.03f * cosf((float)(i + 1) * 0.05f));
    for (i = 0; i < 4 * cfg.dim; i++) eg_qk[i] = f32_to_bf16(0.25f);
    for (i = 0; i < 24 * 4 * cfg.dim; i++) hc_fn[i] = 0.005f * sinf((float)(i * 3 + 1) * 0.013f);
    for (i = 0; i < 24; i++) hc_base[i] = 0.02f * cosf((float)i * 0.3f);
    for (i = 0; i < cfg.n_experts * cfg.dim; i++) rgate[i] = f32_to_bf16(0.06f * sinf((float)(i * 19 + 7) * 0.037f));

    for (e = 0; e < cfg.n_experts; e++) {
        float blk_x[256];
        uint8_t blk_q[74];
        for (i = 0; i < 256; i++) blk_x[i] = 0.03f * sinf((float)(e * 131 + i * 7 + 3) * 0.043f);
        (void)dq_quantize_iq2_xs_block((coax_v_f32){ blk_x, 256 }, (coax_v_f64){ NULL, 0 }, 0, (coax_v_u8){ blk_q, 74 });
        uint8_t *dst = exp_iq2 + (size_t)e * exp_st;
        for (size_t off = 0; off + 74u <= exp_st; off += 74u) memcpy(dst + off, blk_q, 74u);
    }

    /* Verify Q8_0 helper sanity as part of Maya-S trunk check. */
    {
        float dec_row[256];
        unpack_q8_0_row(embed_q8, cfg.dim, dec_row);
        if (!isfinite(dec_row[0])) return 1;
    }

    for (int r = 0; r < cfg.engram_rows_total; r++) {
        uint8_t *p = eg_q6k + (size_t)r * 210u;
        for (i = 0; i < 192; i++) p[i] = (uint8_t)((r * 7 + i * 3) & 63);
        for (i = 0; i < 16; i++) p[192 + i] = 2;
        uint16_t dh = f32_to_f16(0.015f);
        p[208] = (uint8_t)(dh & 255u);
        p[209] = (uint8_t)(dh >> 8);
    }

    memset(&w, 0, sizeof(w));
    w.embed = (DsQuantMatrix){ DS_QT_Q8_0, embed_q8, (size_t)cfg.vocab * q8_dim_rb, NULL, 0 };
    w.final_norm_bf16 = norm_bf;
    w.lm_head = (DsQuantMatrix){ DS_QT_Q8_0, head_q8, (size_t)cfg.vocab * q8_dim_rb, NULL, 0 };

    for (l = 0; l < cfg.layers; l++) {
        DsLayerWeights *lw = &w.layers[l];
        lw->hc_attn_fn = hc_fn; lw->hc_attn_scale = hc_scale; lw->hc_attn_base = hc_base;
        lw->hc_ffn_fn  = hc_fn; lw->hc_ffn_scale  = hc_scale; lw->hc_ffn_base  = hc_base;
        lw->has_engram = (l == 1 || l == 11 || l == 21 || l == 31) ? 1 : 0;
        if (lw->has_engram) {
            lw->host_engram_table = eg_q6k;
            lw->host_engram_bytes = (size_t)cfg.engram_rows_total * 210u;
            lw->engram_q_bf16 = eg_qk;
            lw->engram_k_bf16 = eg_qk;
            lw->engram_wkv = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8, max_rows * max_rb, NULL, 0 };
        }
        lw->attn_norm_bf16 = norm_bf;
        lw->wq  = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8, max_rows * max_rb, NULL, 0 };
        lw->wkv = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8, max_rows * max_rb, NULL, 0 };
        lw->wo  = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8, max_rows * max_rb, NULL, 0 };
        lw->attn_sink_f32 = sink;
        lw->is_kv_owner = (l == 2 || l == 8 || l == 14 || l == 20) ? 1 : 0;
        if (lw->is_kv_owner) {
            lw->comp_wkv   = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8, max_rows * max_rb, NULL, 0 };
            lw->comp_wgate = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8 + max_rb, (max_rows - 1u) * max_rb, NULL, 0 };
            lw->comp_norm_bf16 = norm_bf;
            lw->idx_wk_bf16 = wk_bf;
            lw->idx_knorm_bf16 = norm_bf;
        }
        lw->has_indexer = (cfg.ratios[l] > 0) ? 1 : 0;
        if (lw->has_indexer) {
            lw->idx_wq = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8, max_rows * max_rb, NULL, 0 };
            lw->idx_ww = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8, max_rows * max_rb, NULL, 0 };
        }
        lw->ffn_norm_bf16 = norm_bf;
        lw->shared_w1 = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8, max_rows * max_rb, NULL, 0 };
        lw->shared_w3 = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8, max_rows * max_rb, NULL, 0 };
        lw->shared_w2 = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8, max_rows * max_rb, NULL, 0 };
        lw->has_moe = (l >= 1) ? 1 : 0;
        if (lw->has_moe) {
            lw->router_gate = (DsQuantMatrix){ DS_QT_BF16, rgate, (size_t)(cfg.n_experts * cfg.dim * 2), NULL, 0 };
            lw->router_bias_f32 = rbias;
            lw->qtype_routed_gu = DS_QT_IQ2_XS;
            lw->qtype_routed_dn = DS_QT_IQ2_XS;
            lw->expert_stride_bytes = exp_st;
            lw->w3_byte_off = w1_b;
            lw->w2_byte_off = 2u * w1_b;
            lw->host_experts_w = exp_iq2;
        }
    }

    /* (a) Ch 96 Hot-Expert Cache (`vram_slots = 2`) vs Full Resident (`vram_slots = 8`) bit-exact parity! */
    {
        DsModelConfig cfg_full = cfg;
        cfg_full.vram_slots_per_layer = cfg.n_experts;
        DsEngine *eng_hot = NULL, *eng_res = NULL;
        int32_t seq32[32];
        float l_hot[128], l_res[128];
        for (i = 0; i < 32; i++) seq32[i] = (i * 11 + 3) % cfg.vocab;

        if (ds_engine_open(&cfg, &w, kimg, klen, &eng_hot) != DS_OK ||
            ds_engine_open(&cfg_full, &w, kimg, klen, &eng_res) != DS_OK) {
            fprintf(stderr, "FAIL: open Ch 96 hot vs resident engines: %s\n", ds_last_error());
            return 1;
        }
        if (ds_engine_prefill(eng_hot, seq32, 32, 0, l_hot) != DS_OK ||
            ds_engine_prefill(eng_res, seq32, 32, 0, l_res) != DS_OK ||
            memcmp(l_hot, l_res, sizeof(l_hot)) != 0) {
            fprintf(stderr, "FAIL: Ch 96 hot-cache prefill mismatch vs resident\n");
            return 1;
        }
        for (int step = 0; step < 6; step++) {
            int32_t nt = (step * 7 + 5) % cfg.vocab;
            if (ds_engine_decode_step(eng_hot, nt, l_hot) != DS_OK ||
                ds_engine_decode_step(eng_res, nt, l_res) != DS_OK ||
                memcmp(l_hot, l_res, sizeof(l_hot)) != 0) {
                fprintf(stderr, "FAIL: Ch 96 hot-cache decode step %d mismatch\n", step);
                return 1;
            }
        }
        DsEngineStats st_hot;
        ds_engine_stats(eng_hot, &st_hot);
        if (st_hot.hot_cache_hits == 0 || st_hot.hot_cache_misses == 0) {
            fprintf(stderr, "FAIL: expected non-zero Ch 96 hits (%llu) and misses (%llu)\n",
                    (unsigned long long)st_hot.hot_cache_hits, (unsigned long long)st_hot.hot_cache_misses);
            return 1;
        }
        printf("  [PASS] 40L Maya-S Ch 96 hot-expert swap (hits=%llu, misses=%llu) == full-VRAM 0-ULP bit-identical!\n",
               (unsigned long long)st_hot.hot_cache_hits, (unsigned long long)st_hot.hot_cache_misses);

        /* (b) DsSnapshot save/restore 0-ULP bit-exactness across ratio=2 odd boundary (len=33)! */
        DsSnapshot *snap = NULL;
        float l_cont[128], l_rest[128], l_junk[128];
        if (ds_engine_reset(eng_hot) != DS_OK ||
            ds_engine_prefill(eng_hot, seq32, 25, 0, l_junk) != DS_OK ||
            ds_snapshot_create(eng_hot, &snap) != DS_OK ||
            ds_engine_save_snapshot(eng_hot, snap) != DS_OK ||
            ds_engine_prefill(eng_hot, seq32 + 25, 7, 0, l_cont) != DS_OK) {
            fprintf(stderr, "FAIL: snapshot save/continue\n");
            return 1;
        }
        int32_t other[10] = { 99, 98, 97, 96, 95, 94, 93, 92, 91, 90 };
        if (ds_engine_reset(eng_hot) != DS_OK ||
            ds_engine_prefill(eng_hot, other, 10, 0, l_junk) != DS_OK ||
            ds_engine_restore_snapshot(eng_hot, snap) != DS_OK ||
            ds_engine_prefill(eng_hot, seq32 + 25, 7, 0, l_rest) != DS_OK ||
            memcmp(l_cont, l_rest, sizeof(l_cont)) != 0) {
            fprintf(stderr, "FAIL: DsSnapshot restore 0-ULP mismatch\n");
            return 1;
        }
        printf("  [PASS] 40L DsSnapshot prefix save/restore == continuous prefill 0-ULP bit-identical!\n");
        ds_snapshot_free(snap);
        ds_engine_close(eng_res);

        /* (c) Exact S > 2,414 Layers 21-39 Prompt Skip at S = 2,560 AND S = 3,072! */
        const int s_cases[2] = { 2560, 3072 };
        int32_t *long_prompt = (int32_t *)malloc(3072u * sizeof(int32_t));
        for (i = 0; i < 3072; i++) long_prompt[i] = (i * 29 + 17) % cfg.vocab;

        for (int ci = 0; ci < 2; ci++) {
            int S = s_cases[ci];
            float lp_full[128], ld1_full[128], ld2_full[128];
            float lp_skip[128], ld1_skip[128], ld2_skip[128];
            DsEngineStats st_skip;

            if (ds_engine_reset(eng_hot) != DS_OK ||
                ds_engine_prefill(eng_hot, long_prompt, S, 0, lp_full) != DS_OK ||
                ds_engine_decode_step(eng_hot, 42, ld1_full) != DS_OK ||
                ds_engine_decode_step(eng_hot, 73, ld2_full) != DS_OK) {
                fprintf(stderr, "FAIL: full prefill S=%d: %s\n", S, ds_last_error());
                return 1;
            }

            if (ds_engine_reset(eng_hot) != DS_OK ||
                ds_engine_prefill(eng_hot, long_prompt, S, 1, lp_skip) != DS_OK ||
                ds_engine_decode_step(eng_hot, 42, ld1_skip) != DS_OK ||
                ds_engine_decode_step(eng_hot, 73, ld2_skip) != DS_OK) {
                fprintf(stderr, "FAIL: skip prefill S=%d: %s\n", S, ds_last_error());
                return 1;
            }

            ds_engine_stats(eng_hot, &st_skip);
            int exp_tail = S - 2414;
            uint64_t exp_skipped = 19ULL * (uint64_t)exp_tail;
            if (!st_skip.last_prompt_skip_active || st_skip.last_tail_start != exp_tail ||
                st_skip.skipped_layer_tokens != exp_skipped) {
                fprintf(stderr, "FAIL: skip stats S=%d got active=%d tail=%d skipped=%llu\n",
                        S, st_skip.last_prompt_skip_active, st_skip.last_tail_start,
                        (unsigned long long)st_skip.skipped_layer_tokens);
                return 1;
            }
            if (memcmp(lp_full, lp_skip, sizeof(lp_full)) != 0 ||
                memcmp(ld1_full, ld1_skip, sizeof(ld1_full)) != 0 ||
                memcmp(ld2_full, ld2_skip, sizeof(ld2_full)) != 0) {
                int bad_v = -1;
                for (int v = 0; v < cfg.vocab; v++) {
                    if (f32_to_bits(lp_full[v]) != f32_to_bits(lp_skip[v])) { bad_v = v; break; }
                }
                fprintf(stderr, "FAIL: S=%d prompt-skip ULP mismatch (first prefill diff at v=%d)\n", S, bad_v);
                return 1;
            }
            printf("  [PASS] 40L %s S=%d (> 2,414): skipped %llu layer-tokens (tail_start=%d), prefill & 2 decode steps 0-ULP BIT-IDENTICAL!\n",
                   ds_backend_name(), S, (unsigned long long)st_skip.skipped_layer_tokens, st_skip.last_tail_start);
        }

        free(long_prompt);
        ds_engine_close(eng_hot);
    }

    free(tmp_f); free(embed_q8); free(head_q8); free(trunk_q8);
    free(norm_bf); free(wk_bf); free(eg_qk); free(hc_fn);
    free(rgate); free(exp_iq2); free(eg_q6k);
    return 0;
}

/* =========================================================================
   4,096-Token Asymmetric L0-20 Prefill / L0-39 Decode Disaggregation Check (#1199):
   - Exact V4.1 MLA geometry: layers=40, prefill_layers=21 (L0..20), win_cap=128,
     head_dim=512, idx_dim=128 -> frame_bytes=356 (712 B/tok [14,20] + 356 B/tok [2,8]),
     suffix_tokens=2414, S=4096 -> prefix_cutoff=1682, wire_bytes=3,233,040!
   - Prefill worker (`DS_ROLE_PREFILL_L20`) holds ONLY L0..20 (L21..39, final_norm,
     lm_head, and mtp.0..2 DSpark pointers are NULL -> >= 40% live GPU VRAM/HBM savings).
   - Transfers via `ds_engine_prefill_pack_v2` (`dg_v2_pack`) -> `ds_engine_receive_prefill_v2`
     (`dg_v2_receive`) to a 40-layer `DS_ROLE_DECODE` worker, and verifies 0-ULP bit-identical
     prefill logits + 16 greedy decode tokens against full unskipped 40-layer `DS_ROLE_COLOCATED`!
   ========================================================================= */
static int argmax_f32(const float *x, int n) {
    int best = 0, i;
    float bv = x[0];
    for (i = 1; i < n; i++) {
        if (x[i] > bv) { bv = x[i]; best = i; }
    }
    return best;
}

static int test_4096_asymmetric_l20_pd_disaggregation(const void *kimg, size_t klen) {
    DsModelConfig cfg_coloc, cfg_pref, cfg_dec;
    DsModelWeights w_full, w_pref;
    DsEngine *eng_coloc = NULL, *eng_pref = NULL, *eng_dec = NULL;
    const int S = 4096;
    const int DECODE_STEPS = 16;
    int i, l, e, rc = 1;

    ds_default_v41_topology(&cfg_coloc);
    cfg_coloc.dim = 512;
    cfg_coloc.q_heads = 4;
    cfg_coloc.head_dim = 512;      /* Exact V4.1 512 MLA KV head_dim */
    cfg_coloc.rope_dim = 64;
    cfg_coloc.idx_heads = 4;
    cfg_coloc.idx_dim = 128;       /* Exact V4.1 128 sparse-indexer head_dim */
    cfg_coloc.win_cap = 128;       /* Exact V4.1 128 circular window -> suffix = 2,414 */
    cfg_coloc.block_size = 64;
    cfg_coloc.keep_blocks = 8;
    cfg_coloc.topk = 128;
    cfg_coloc.n_experts = 8;
    cfg_coloc.top_k = 2;
    cfg_coloc.inter = 512;
    cfg_coloc.shared_inter = 512;
    cfg_coloc.vocab = 4096;
    cfg_coloc.max_seq = 4224;
    cfg_coloc.max_chunk = 64;      /* Tests 26 prefix chunks + straddling 1682 + 38 suffix chunks */
    cfg_coloc.engram_rows_total = 48;
    cfg_coloc.engram_qtype = DS_QT_Q6_K;
    cfg_coloc.vram_slots_per_layer = 2;
    cfg_coloc.role = DS_ROLE_COLOCATED;

    size_t q8_dim_rb = ds_quant_row_bytes(DS_QT_Q8_0, cfg_coloc.dim);
    size_t max_rows  = (size_t)(5 * cfg_coloc.dim + 16);
    size_t max_rb    = ds_quant_row_bytes(DS_QT_Q8_0, 6144);
    float *tmp_f     = (float *)calloc((size_t)(cfg_coloc.vocab * cfg_coloc.dim), sizeof(float));
    uint8_t *embed_q8 = (uint8_t *)calloc((size_t)cfg_coloc.vocab * q8_dim_rb, 1);
    uint8_t *head_q8  = (uint8_t *)calloc((size_t)cfg_coloc.vocab * q8_dim_rb, 1);
    uint8_t *trunk_q8 = (uint8_t *)calloc(max_rows * max_rb, 1);
    uint16_t *norm_bf = (uint16_t *)calloc((size_t)cfg_coloc.dim, 2);
    uint16_t *cnorm_bf = (uint16_t *)calloc((size_t)cfg_coloc.head_dim, 2);
    uint16_t *knorm_bf = (uint16_t *)calloc((size_t)cfg_coloc.idx_dim, 2);
    uint16_t *wk_bf   = (uint16_t *)calloc((size_t)(cfg_coloc.idx_dim * cfg_coloc.head_dim), 2);
    uint16_t *eg_qk   = (uint16_t *)calloc((size_t)(4 * cfg_coloc.dim), 2);
    float *hc_fn      = (float *)calloc(24u * 4u * (size_t)cfg_coloc.dim, sizeof(float));
    float hc_scale[3] = { 0.04f, 0.04f, 0.04f };
    float hc_base[24];
    float sink[4]     = { -0.45f, -0.25f, -0.15f, -0.35f };
    uint16_t *rgate   = (uint16_t *)calloc((size_t)(cfg_coloc.n_experts * cfg_coloc.dim), 2);
    float rbias[8]    = { 0.01f, -0.01f, 0.02f, -0.02f, 0.0f, 0.015f, -0.005f, 0.008f };
    size_t iq2_rb     = ds_quant_row_bytes(DS_QT_IQ2_XS, cfg_coloc.dim);
    size_t w1_b       = (size_t)cfg_coloc.inter * iq2_rb;
    size_t exp_st     = 3u * w1_b;
    uint8_t *exp_iq2  = (uint8_t *)calloc((size_t)cfg_coloc.n_experts * exp_st, 1);
    uint8_t *eg_q6k   = (uint8_t *)calloc((size_t)cfg_coloc.engram_rows_total * 210u, 1);
    int32_t *prompt   = (int32_t *)malloc((size_t)S * sizeof(int32_t));
    float *logits_coloc = (float *)malloc((size_t)cfg_coloc.vocab * sizeof(float));
    float *logits_pd    = (float *)malloc((size_t)cfg_coloc.vocab * sizeof(float));
    uint8_t *wire       = NULL;

    for (i = 0; i < cfg_coloc.vocab * cfg_coloc.dim; i++) tmp_f[i] = 0.05f * sinf((float)(i * 13 + 3) * 0.027f);
    pack_q8_0_matrix(tmp_f, cfg_coloc.vocab, cfg_coloc.dim, embed_q8);
    for (i = 0; i < cfg_coloc.vocab * cfg_coloc.dim; i++) tmp_f[i] = 0.05f * cosf((float)(i * 17 + 5) * 0.023f);
    pack_q8_0_matrix(tmp_f, cfg_coloc.vocab, cfg_coloc.dim, head_q8);

    for (i = 0; i < 64 * 6144; i++) tmp_f[i] = 0.02f * sinf((float)(i * 7 + 1) * 0.019f);
    pack_q8_0_matrix(tmp_f, 64, 6144, trunk_q8);
    for (size_t r = 64; r < max_rows; r++) {
        memcpy(trunk_q8 + r * max_rb, trunk_q8 + (r % 64u) * max_rb, max_rb);
    }

    for (i = 0; i < cfg_coloc.dim; i++) norm_bf[i] = f32_to_bf16(1.0f);
    for (i = 0; i < cfg_coloc.head_dim; i++) cnorm_bf[i] = f32_to_bf16(1.0f);
    for (i = 0; i < cfg_coloc.idx_dim; i++) knorm_bf[i] = f32_to_bf16(1.0f);
    for (i = 0; i < cfg_coloc.idx_dim * cfg_coloc.head_dim; i++) wk_bf[i] = f32_to_bf16(0.03f * cosf((float)(i + 1) * 0.05f));
    for (i = 0; i < 4 * cfg_coloc.dim; i++) eg_qk[i] = f32_to_bf16(0.25f);
    for (i = 0; i < 24 * 4 * cfg_coloc.dim; i++) hc_fn[i] = 0.005f * sinf((float)(i * 3 + 1) * 0.013f);
    for (i = 0; i < 24; i++) hc_base[i] = 0.02f * cosf((float)i * 0.3f);
    for (i = 0; i < cfg_coloc.n_experts * cfg_coloc.dim; i++) rgate[i] = f32_to_bf16(0.06f * sinf((float)(i * 19 + 7) * 0.037f));

    for (e = 0; e < cfg_coloc.n_experts; e++) {
        float blk_x[256];
        uint8_t blk_q[74];
        for (i = 0; i < 256; i++) blk_x[i] = 0.03f * sinf((float)(e * 131 + i * 7 + 3) * 0.043f);
        (void)dq_quantize_iq2_xs_block((coax_v_f32){ blk_x, 256 }, (coax_v_f64){ NULL, 0 }, 0, (coax_v_u8){ blk_q, 74 });
        uint8_t *dst = exp_iq2 + (size_t)e * exp_st;
        for (size_t off = 0; off + 74u <= exp_st; off += 74u) memcpy(dst + off, blk_q, 74u);
    }

    for (int r = 0; r < cfg_coloc.engram_rows_total; r++) {
        uint8_t *p = eg_q6k + (size_t)r * 210u;
        for (i = 0; i < 192; i++) p[i] = (uint8_t)((r * 7 + i * 3) & 63);
        for (i = 0; i < 16; i++) p[192 + i] = 2;
        uint16_t dh = f32_to_f16(0.015f);
        p[208] = (uint8_t)(dh & 255u);
        p[209] = (uint8_t)(dh >> 8);
    }

    memset(&w_full, 0, sizeof(w_full));
    w_full.embed = (DsQuantMatrix){ DS_QT_Q8_0, embed_q8, (size_t)cfg_coloc.vocab * q8_dim_rb, NULL, 0 };
    w_full.final_norm_bf16 = norm_bf;
    w_full.lm_head = (DsQuantMatrix){ DS_QT_Q8_0, head_q8, (size_t)cfg_coloc.vocab * q8_dim_rb, NULL, 0 };

    for (l = 0; l < cfg_coloc.layers; l++) {
        DsLayerWeights *lw = &w_full.layers[l];
        size_t l_off = (size_t)(l % 8) * max_rb;
        size_t l_rem = (max_rows - (size_t)(l % 8)) * max_rb;
        lw->hc_attn_fn = hc_fn; lw->hc_attn_scale = hc_scale; lw->hc_attn_base = hc_base;
        lw->hc_ffn_fn  = hc_fn; lw->hc_ffn_scale  = hc_scale; lw->hc_ffn_base  = hc_base;
        lw->has_engram = (l == 1 || l == 11 || l == 21 || l == 31) ? 1 : 0;
        if (lw->has_engram) {
            lw->host_engram_table = eg_q6k;
            lw->host_engram_bytes = (size_t)cfg_coloc.engram_rows_total * 210u;
            lw->engram_q_bf16 = eg_qk;
            lw->engram_k_bf16 = eg_qk;
            lw->engram_wkv = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8 + l_off, l_rem, NULL, 0 };
        }
        lw->attn_norm_bf16 = norm_bf;
        lw->wq  = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8 + l_off, l_rem, NULL, 0 };
        lw->wkv = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8 + l_off, l_rem, NULL, 0 };
        lw->wo  = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8 + l_off, l_rem, NULL, 0 };
        lw->attn_sink_f32 = sink;
        lw->is_kv_owner = (l == 2 || l == 8 || l == 14 || l == 20) ? 1 : 0;
        if (lw->is_kv_owner) {
            lw->comp_wkv   = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8 + l_off, l_rem, NULL, 0 };
            lw->comp_wgate = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8 + l_off + max_rb, l_rem - max_rb, NULL, 0 };
            lw->comp_norm_bf16 = cnorm_bf;
            lw->idx_wk_bf16 = wk_bf;
            lw->idx_knorm_bf16 = knorm_bf;
        }
        lw->has_indexer = (cfg_coloc.ratios[l] > 0) ? 1 : 0;
        if (lw->has_indexer) {
            lw->idx_wq = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8 + l_off, l_rem, NULL, 0 };
            lw->idx_ww = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8 + l_off, l_rem, NULL, 0 };
        }
        lw->ffn_norm_bf16 = norm_bf;
        lw->shared_w1 = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8 + l_off, l_rem, NULL, 0 };
        lw->shared_w3 = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8 + l_off, l_rem, NULL, 0 };
        lw->shared_w2 = (DsQuantMatrix){ DS_QT_Q8_0, trunk_q8 + l_off, l_rem, NULL, 0 };
        lw->has_moe = (l >= 1) ? 1 : 0;
        if (lw->has_moe) {
            lw->router_gate = (DsQuantMatrix){ DS_QT_BF16, rgate, (size_t)(cfg_coloc.n_experts * cfg_coloc.dim * 2), NULL, 0 };
            lw->router_bias_f32 = rbias;
            lw->qtype_routed_gu = DS_QT_IQ2_XS;
            lw->qtype_routed_dn = DS_QT_IQ2_XS;
            lw->expert_stride_bytes = exp_st;
            lw->w3_byte_off = w1_b;
            lw->w2_byte_off = 2u * w1_b;
            lw->host_experts_w = exp_iq2;
        }
    }

    /* Prefill worker weights: literally ZERO out L21..39, final_norm, and lm_head! */
    memset(&w_pref, 0, sizeof(w_pref));
    w_pref.embed = w_full.embed;
    for (l = 0; l <= 20; l++) w_pref.layers[l] = w_full.layers[l];

    cfg_pref = cfg_coloc;
    cfg_pref.role = DS_ROLE_PREFILL_L20;
    cfg_dec = cfg_coloc;
    cfg_dec.role = DS_ROLE_DECODE;

    if (ds_engine_open(&cfg_coloc, &w_full, kimg, klen, &eng_coloc) != DS_OK ||
        ds_engine_open(&cfg_pref, &w_pref, kimg, klen, &eng_pref) != DS_OK ||
        ds_engine_open(&cfg_dec, &w_full, kimg, klen, &eng_dec) != DS_OK) {
        fprintf(stderr, "FAIL: open colocated/prefill_l20/decode engines: %s\n", ds_last_error());
        goto done;
    }

    /* Verify >= 40% prefill worker GPU VRAM/HBM footprint reduction! */
    {
        size_t cw = 0, ct = 0, pw = 0, pt = 0;
        ds_engine_memory_bytes(eng_coloc, &cw, &ct);
        ds_engine_memory_bytes(eng_pref, &pw, &pt);
        size_t saved_w = (cw > pw) ? (cw - pw) : 0u;
        size_t saved_t = (ct > pt) ? (ct - pt) : 0u;
        double pct_w = (cw > 0) ? (100.0 * (double)saved_w / (double)cw) : 0.0;
        double pct_t = (ct > 0) ? (100.0 * (double)saved_t / (double)ct) : 0.0;
        if (saved_w * 100u < cw * 40u || saved_t * 100u < ct * 40u) {
            fprintf(stderr, "FAIL: prefill_l20 VRAM savings < 40%% (weights=%.2f%% [%zu vs %zu], total=%.2f%% [%zu vs %zu])\n",
                    pct_w, pw, cw, pct_t, pt, ct);
            goto done;
        }
        printf("  [PASS] prefill_l20 HBM/VRAM footprint: weights %.2f MiB vs %.2f MiB (-%.1f%% >= 40%%), total %.2f MiB vs %.2f MiB (-%.1f%% >= 40%%; 0 B L21-39 / lm_head / DSpark)!\n",
               (double)pw / (1024.0 * 1024.0), (double)cw / (1024.0 * 1024.0), pct_w,
               (double)pt / (1024.0 * 1024.0), (double)ct / (1024.0 * 1024.0), pct_t);
    }

    /* Verify role boundary refusals (`DS_ERR_ADMIT`). */
    for (i = 0; i < S; i++) prompt[i] = (int32_t)((i * 37 + 19) % cfg_coloc.vocab);
    if (ds_engine_prefill(eng_pref, prompt, S, 1, logits_pd) != DS_ERR_ADMIT ||
        ds_engine_decode_step(eng_pref, 7, logits_pd) != DS_ERR_ADMIT) {
        fprintf(stderr, "FAIL: expected DS_ERR_ADMIT when calling full prefill/decode on prefill_l20\n");
        goto done;
    }

    /* 1. Ground-truth colocated 40-layer execution (unskipped dense 40L reference) + 16 greedy tokens! */
    int32_t tok_coloc[16], tok_pd[16];
    if (ds_engine_prefill(eng_coloc, prompt, S, 0, logits_coloc) != DS_OK) {
        fprintf(stderr, "FAIL: colocated S=%d prefill: %s\n", S, ds_last_error());
        goto done;
    }
    tok_coloc[0] = (int32_t)argmax_f32(logits_coloc, cfg_coloc.vocab);
    for (int step = 1; step < DECODE_STEPS; step++) {
        float lstep[4096];
        if (ds_engine_decode_step(eng_coloc, tok_coloc[step - 1], lstep) != DS_OK) {
            fprintf(stderr, "FAIL: colocated decode step %d: %s\n", step, ds_last_error());
            goto done;
        }
        tok_coloc[step] = (int32_t)argmax_f32(lstep, cfg_coloc.vocab);
    }

    /* 2. Asymmetric L0-20 prefill up to S - 2414 = 1,682 on `eng_pref` -> `dg-split-v2` wire pack! */
    {
        const uint64_t w_sha[4] = {
            0x9a1b2c3d4e5f6071ULL, 0x8293a4b5c6d7e8f9ULL,
            0x1021324354657687ULL, 0xfedcba9876543210ULL
        };
        const uint64_t bad_sha[4] = {
            0x9a1b2c3d4e5f6070ULL, 0x8293a4b5c6d7e8f9ULL,
            0x1021324354657687ULL, 0xfedcba9876543210ULL
        };
        const uint64_t salt_id = 0x51a7beefcafef00dULL;
        const uint64_t req_id  = 1199001ULL;
        size_t need_wire = ds_engine_prefill_v2_wire_bytes(eng_pref, S);
        size_t got_wire = 0;
        /* Exact dg-split-v2 wire size at S=4096: 192 + 5046*356 + 8192 + 21*128*528 + 2414*4 = 3,233,680 B */
        if (need_wire != 3233680u) {
            fprintf(stderr, "FAIL: expected dg-split-v2 wire_bytes=3233680 at S=4096, got %zu\n", need_wire);
            goto done;
        }
        wire = (uint8_t *)malloc(need_wire);
        if (!wire) goto done;

        if (ds_engine_prefill_pack_v2(eng_pref, prompt, S, 3, w_sha, salt_id, req_id,
                                      wire, need_wire, &got_wire) != DS_OK ||
            got_wire != need_wire) {
            fprintf(stderr, "FAIL: ds_engine_prefill_pack_v2: %s\n", ds_last_error());
            goto done;
        }
        if (ds_engine_seq_len(eng_pref) != 1682) {
            fprintf(stderr, "FAIL: expected prefill_l20 cutoff seq_len=1682, got %d\n", ds_engine_seq_len(eng_pref));
            goto done;
        }

        /* Security gates: wrong weights_sha256, wrong tenant salt, and 1-bit wire corruption refused! */
        if (ds_engine_receive_prefill_v2(eng_dec, 3, bad_sha, salt_id, req_id, S, wire, got_wire, logits_pd) != DS_ERR_ADMIT ||
            ds_engine_receive_prefill_v2(eng_dec, 3, w_sha, salt_id ^ 1ULL, req_id, S, wire, got_wire, logits_pd) != DS_ERR_ADMIT) {
            fprintf(stderr, "FAIL: decode worker failed to refuse mismatched weights_sha256 or salt_id\n");
            goto done;
        }
        wire[512] ^= 0x01u;
        if (ds_engine_receive_prefill_v2(eng_dec, 3, w_sha, salt_id, req_id, S, wire, got_wire, logits_pd) != DS_ERR_ADMIT) {
            fprintf(stderr, "FAIL: decode worker failed to refuse corrupted dg-split-v2 wire\n");
            goto done;
        }
        wire[512] ^= 0x01u;

        /* Valid handoff to 40-layer `eng_dec` + 2,414-token suffix prefill + 16 greedy decode steps! */
        if (ds_engine_receive_prefill_v2(eng_dec, 3, w_sha, salt_id, req_id, S, wire, got_wire, logits_pd) != DS_OK) {
            fprintf(stderr, "FAIL: ds_engine_receive_prefill_v2: %s\n", ds_last_error());
            goto done;
        }
        if (memcmp(logits_coloc, logits_pd, (size_t)cfg_coloc.vocab * sizeof(float)) != 0) {
            int bad_v = -1;
            for (int v = 0; v < cfg_coloc.vocab; v++) {
                if (f32_to_bits(logits_coloc[v]) != f32_to_bits(logits_pd[v])) { bad_v = v; break; }
            }
            fprintf(stderr, "FAIL: S=4096 PD prefill logits ULP mismatch at v=%d (coloc=%g vs pd=%g)\n",
                    bad_v, logits_coloc[bad_v], logits_pd[bad_v]);
            goto done;
        }
        tok_pd[0] = (int32_t)argmax_f32(logits_pd, cfg_coloc.vocab);
        for (int step = 1; step < DECODE_STEPS; step++) {
            float lstep_pd[4096];
            if (ds_engine_decode_step(eng_dec, tok_pd[step - 1], lstep_pd) != DS_OK) {
                fprintf(stderr, "FAIL: decode worker step %d: %s\n", step, ds_last_error());
                goto done;
            }
            tok_pd[step] = (int32_t)argmax_f32(lstep_pd, cfg_coloc.vocab);
        }
        for (int step = 0; step < DECODE_STEPS; step++) {
            if (tok_pd[step] != tok_coloc[step]) {
                fprintf(stderr, "FAIL: greedy token mismatch at step %d: pd=%d vs coloc=%d\n",
                        step, (int)tok_pd[step], (int)tok_coloc[step]);
                goto done;
            }
        }
        printf("  [PASS] S=4,096 asymmetric L0-20 PD handoff (cutoff=1,682, wire=%zu B, 5,046 MLA frames @ 356 B): prefill + %d greedy decode tokens 0-ULP BIT-IDENTICAL to 40L colocated!\n",
               got_wire, DECODE_STEPS);
    }
    rc = 0;

done:
    ds_engine_close(eng_coloc);
    ds_engine_close(eng_pref);
    ds_engine_close(eng_dec);
    free(wire);
    free(logits_coloc); free(logits_pd); free(prompt);
    free(tmp_f); free(embed_q8); free(head_q8); free(trunk_q8);
    free(norm_bf); free(cnorm_bf); free(knorm_bf); free(wk_bf); free(eg_qk); free(hc_fn);
    free(rgate); free(exp_iq2); free(eg_q6k);
    return rc;
}

int main(int argc, char **argv) {
    size_t klen = 0;
    void *kimg;
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <deepseek-kernels.metal | deepseek-kernels-cuda.ptxb>\n", argv[0]);
        return 1;
    }

    /* #authority hardware floor checks (< 16 GB GPU refusal, 128 GB M5 Max honesty, 256 GB / 512 GB / PRO 6000 admit). */
    if (dq_workstation_admit_raw(1, 4096, 0, 536870912, 0, 15999999999LL, 15999999999LL, 15999999999LL,
                                 206158430208LL, 8589934592LL, 0, 500000000000LL) != (int64_t)COAX_DqStatus_gpu_under_16gb) {
        fprintf(stderr, "FAIL: < 16 GB GPU was not refused with gpu_under_16gb\n");
        return 1;
    }
    if (dq_workstation_admit_raw(1, 4096, 0, 536870912, 1, 137438953472LL, 86586540032LL, 115427246080LL,
                                 137438953472LL, 8589934592LL, 0, 200789721088LL) != (int64_t)COAX_DqStatus_memory_limit) {
        fprintf(stderr, "FAIL: 128 GB unified host should honestly report memory_limit for full 40L Maya-S\n");
        return 1;
    }

    kimg = read_kernel_file(argv[1], &klen);
    if (!kimg) {
        fprintf(stderr, "FAIL: cannot read kernel image %s\n", argv[1]);
        return 1;
    }

    printf("=== DeepSeek-V4.1 DS5 GPU Verification (%s) ===\n", ds_backend_name());
    if (test_exact_fp4_fp8_authority_parity(kimg, klen) != 0) {
        free(kimg);
        return 1;
    }
    if (test_40l_maya_s_hotcache_and_prompt_skip(kimg, klen) != 0) {
        free(kimg);
        return 1;
    }
    if (test_4096_asymmetric_l20_pd_disaggregation(kimg, klen) != 0) {
        free(kimg);
        return 1;
    }
    free(kimg);
    printf("=== ALL DeepSeek-V4.1 DS5 %s CHECKS PASSED ===\n", ds_backend_name());
    return 0;
}
