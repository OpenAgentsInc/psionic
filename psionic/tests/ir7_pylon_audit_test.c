/* Firm reason: 5 (strict C11 -Wall -Wextra -Werror ASan/UBSan GPU harness driving #authority pylon-audit.coax, pq-hash-metal, pq-hash-cuda, DsEngine, and Qwen4Session for Issue #1199 Gate 3) */
#define _POSIX_C_SOURCE 200809L

#ifndef IR7_DUMP_ONLY
#include "ir7-pylon-audit-coax.h"
#include "pq-hash-cuda.h"
#ifdef __APPLE__
#include "pq-hash-metal.h"
#endif
#endif

#ifdef IR7_WITH_DEEPSEEK
#include "deepseek-engine.h"
#include "deepseek-ds5-coax.h"
#endif

#ifdef IR7_WITH_QWEN4
#include "qwen4-engine.h"
#endif

#ifdef IR7_WITH_LLAMA
#include "qwen4-gguf.h"
#include "qwen4-tokenizer.h"
#include <llama.h>
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define IR7_WBIN_MAGIC      "PYW12801"
#define IR7_WBIN_MAGIC_INIT {'P', 'Y', 'W', '1', '2', '8', '0', '1'}
#define IR7_TRIALS     100
#define IR7_REC_BYTES  768

typedef struct {
    char     magic[8];
    uint32_t trials;
    uint32_t prompt_tokens;
    uint32_t comp_tokens;
    uint32_t vocab_size;
    uint32_t base_pos;
    uint32_t reserved;
} Ir7WitnessHeader;

static double wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static char *slurp_file(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = (char *)malloc((size_t)n + 1u);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    buf[n] = '\0';
    fclose(f);
    *len_out = (size_t)n;
    return buf;
}

static uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) == 0u) return (uint16_t)(u >> 16);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

/* Exact log-softmax + top-128 extraction into canonical 768 B/tok record. */
static void extract_top128_rec768(const float *logits, int vocab, uint8_t out768[768]) {
    int top_ids[128];
    float top_vals[128];
    float max_l = logits[0];
    for (int v = 1; v < vocab; v++) {
        if (logits[v] > max_l) max_l = logits[v];
    }
    double sum_exp = 0.0;
    for (int v = 0; v < vocab; v++) {
        sum_exp += exp((double)logits[v] - (double)max_l);
    }
    float lse = (float)((double)max_l + log(sum_exp));

    int filled = 0;
    for (int v = 0; v < vocab; v++) {
        float lv = logits[v];
        if (filled < 128) {
            int pos = filled++;
            while (pos > 0 && (lv > top_vals[pos - 1] || (lv == top_vals[pos - 1] && v < top_ids[pos - 1]))) {
                top_vals[pos] = top_vals[pos - 1];
                top_ids[pos] = top_ids[pos - 1];
                pos--;
            }
            top_vals[pos] = lv;
            top_ids[pos] = v;
        } else if (lv > top_vals[127]) {
            int pos = 127;
            while (pos > 0 && (lv > top_vals[pos - 1] || (lv == top_vals[pos - 1] && v < top_ids[pos - 1]))) {
                top_vals[pos] = top_vals[pos - 1];
                top_ids[pos] = top_ids[pos - 1];
                pos--;
            }
            top_vals[pos] = lv;
            top_ids[pos] = v;
        }
    }

    for (int k = 0; k < 128; k++) {
        uint32_t id_u = (uint32_t)top_ids[k];
        out768[4 * k + 0] = (uint8_t)(id_u & 0xffu);
        out768[4 * k + 1] = (uint8_t)((id_u >> 8) & 0xffu);
        out768[4 * k + 2] = (uint8_t)((id_u >> 16) & 0xffu);
        out768[4 * k + 3] = (uint8_t)((id_u >> 24) & 0xffu);

        float lp = top_vals[k] - lse;
        if (lp > 0.0f) lp = 0.0f;
        if (lp < -86.5f) lp = -86.5f;
        uint16_t bf = f32_to_bf16_rne(lp);
        out768[512 + 2 * k + 0] = (uint8_t)(bf & 0xffu);
        out768[512 + 2 * k + 1] = (uint8_t)((bf >> 8) & 0xffu);
    }
}

static void make_job_ctx32(int trial_idx, uint8_t out32[32]) {
    for (int i = 0; i < 32; i++) {
        out32[i] = (uint8_t)(((uint32_t)trial_idx * 131u + (uint32_t)i * 17u + 0x5au) & 0xffu);
    }
}

#ifndef IR7_DUMP_ONLY
typedef struct {
    int            use_metal;
    int            use_cuda;
#ifdef __APPLE__
    PqHashMetalCtx metal;
#endif
    PqHashCudaCtx  cuda;
    char           dev_name[192];
} Ir7GpuHasher;

static int ir7_hasher_open(Ir7GpuHasher *h, const char *pq_metal_path, const char *pq_cu_path) {
    memset(h, 0, sizeof(*h));
#ifdef __APPLE__
    if (pq_metal_path && pq_metal_path[0]) {
        size_t mlen = 0;
        char *msrc = slurp_file(pq_metal_path, &mlen);
        if (msrc) {
            PmDeviceInfo minfo;
            if (pq_hash_metal_open(&h->metal, msrc, mlen, &minfo) == PM_OK) {
                h->use_metal = 1;
                snprintf(h->dev_name, sizeof(h->dev_name), "Metal (%.96s)", minfo.name);
            }
            free(msrc);
        }
    }
#else
    (void)pq_metal_path;
#endif
    if (!h->use_metal && pq_cu_path && pq_cu_path[0]) {
        size_t clen = 0;
        char *csrc = slurp_file(pq_cu_path, &clen);
        if (csrc) {
            PcDeviceInfo cinfo;
            if (pq_hash_cuda_open(&h->cuda, csrc, clen, &cinfo) == PC_OK) {
                h->use_cuda = 1;
                snprintf(h->dev_name, sizeof(h->dev_name), "CUDA (%.96s sm_%d%d)", cinfo.name, cinfo.major, cinfo.minor);
            }
            free(csrc);
        }
    }
    return (h->use_metal || h->use_cuda) ? 0 : -1;
}

static void ir7_hasher_close(Ir7GpuHasher *h) {
#ifdef __APPLE__
    if (h->use_metal) pq_hash_metal_close(&h->metal);
#endif
    if (h->use_cuda) pq_hash_cuda_close(&h->cuda);
    memset(h, 0, sizeof(*h));
}

static int ir7_hasher_commit(Ir7GpuHasher *h, int count, uint32_t base_pos,
                             const uint8_t job_ctx32[32], const uint8_t *recs768,
                             uint8_t root_out32[32], double *gpu_s_out) {
#ifdef __APPLE__
    if (h->use_metal) {
        return pq_hash_metal_commit_top128(&h->metal, count, base_pos, job_ctx32, recs768, root_out32, NULL, gpu_s_out) == PM_OK ? 0 : -1;
    }
#endif
    if (h->use_cuda) {
        return pq_hash_cuda_commit_top128(&h->cuda, count, base_pos, job_ctx32, recs768, root_out32, NULL, gpu_s_out) == PC_OK ? 0 : -1;
    }
    return -1;
}
#endif /* !IR7_DUMP_ONLY */

static int write_witness_bundle(const char *path, const Ir7WitnessHeader *hdr,
                                const uint8_t *ctxs, const uint8_t *roots, const uint8_t *recs) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t n_trials = hdr->trials;
    size_t rec_total = n_trials * (size_t)hdr->comp_tokens * IR7_REC_BYTES;
    int ok = (fwrite(hdr, sizeof(*hdr), 1, f) == 1 &&
              fwrite(ctxs, 32, n_trials, f) == n_trials &&
              fwrite(roots, 32, n_trials, f) == n_trials &&
              fwrite(recs, 1, rec_total, f) == rec_total);
    if (fclose(f) != 0) ok = 0;
    return ok ? 0 : -1;
}

#ifndef IR7_DUMP_ONLY
static int load_witness_bundle(const char *path, Ir7WitnessHeader *hdr,
                               uint8_t **ctxs_out, uint8_t **roots_out, uint8_t **recs_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fread(hdr, sizeof(*hdr), 1, f) != 1 || memcmp(hdr->magic, IR7_WBIN_MAGIC, 8) != 0) {
        fclose(f);
        return -1;
    }
    size_t nt = hdr->trials;
    size_t rec_total = nt * (size_t)hdr->comp_tokens * IR7_REC_BYTES;
    uint8_t *ctxs = (uint8_t *)malloc(nt * 32u);
    uint8_t *roots = (uint8_t *)malloc(nt * 32u);
    uint8_t *recs = (uint8_t *)malloc(rec_total);
    if (!ctxs || !roots || !recs ||
        fread(ctxs, 32, nt, f) != nt ||
        fread(roots, 32, nt, f) != nt ||
        fread(recs, 1, rec_total, f) != rec_total) {
        free(ctxs); free(roots); free(recs);
        fclose(f);
        return -1;
    }
    fclose(f);
    *ctxs_out = ctxs;
    *roots_out = roots;
    *recs_out = recs;
    return 0;
}
#endif /* !IR7_DUMP_ONLY */

#ifdef IR7_WITH_DEEPSEEK
static void ds5_pack_fp8_matrix(const float *src, int rows, int cols, uint8_t *w_out, uint8_t *sc_out) {
    int n_br = (rows + 31) / 32;
    int n_bc = cols / 32;
    for (int br = 0; br < n_br; br++) {
        for (int bc = 0; bc < n_bc; bc++) {
            float tile[1024];
            int idx = 0;
            for (int r = 0; r < 32; r++) {
                int rr = br * 32 + r;
                for (int c = 0; c < 32; c++) {
                    tile[idx++] = (rr < rows) ? src[rr * cols + bc * 32 + c] : 0.0f;
                }
            }
            coax_t_DeCode sc_code = de_scale((coax_v_f32){ tile, 1024 });
            float sc_val = (float)de_fp8(0x38, sc_code.code).value;
            sc_out[br * n_bc + bc] = sc_code.code;
            for (int r = 0; r < 32 && (br * 32 + r) < rows; r++) {
                int rr = br * 32 + r;
                for (int c = 0; c < 32; c++) {
                    float v = (sc_val > 0.0f) ? (src[rr * cols + bc * 32 + c] / sc_val) : 0.0f;
                    w_out[rr * cols + bc * 32 + c] = de_fp8_round(v).code;
                }
            }
        }
    }
}

static void ds5_pack_q8_0_matrix(const float *src, int rows, int cols, uint8_t *dst) {
    size_t rb = ds_quant_row_bytes(DS_QT_Q8_0, cols);
    for (int r = 0; r < rows; r++) {
        const float *xr = src + (size_t)r * (size_t)cols;
        uint8_t *out = dst + (size_t)r * rb;
        for (int b = 0; b < cols / 32; b++) {
            float amax = 0.0f;
            uint8_t *blk = out + (size_t)b * 34u;
            for (int j = 0; j < 32; j++) {
                float av = fabsf(xr[b * 32 + j]);
                if (av > amax) amax = av;
            }
            float d = amax / 127.0f;
            uint16_t dh = dq_f32_to_f16_bits(d);
            float dr = (float)dq_f16_to_f64(dh);
            float inv = (dr > 0.0f) ? (1.0f / dr) : 0.0f;
            blk[0] = (uint8_t)(dh & 255u);
            blk[1] = (uint8_t)(dh >> 8);
            for (int j = 0; j < 32; j++) {
                int q = (int)lrintf(xr[b * 32 + j] * inv);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                blk[2 + j] = (uint8_t)(int8_t)q;
            }
        }
    }
}

static int run_dump_ds5(const char *slice_path, const char *maya_path,
                        const char *ds_kern_path,
                        const char *out_fp4_wbin, const char *out_maya_wbin) {
    size_t klen = 0;
    char *kimg = slurp_file(ds_kern_path, &klen);
    if (!kimg) { fprintf(stderr, "cannot read DS5 kernels: %s\n", ds_kern_path); return 1; }

    FILE *sf = fopen(slice_path, "rb");
    if (!sf) { fprintf(stderr, "cannot open DS5SLICE %s\n", slice_path); return 1; }
    char magic[8];
    uint32_t shdr[5];
    if (fread(magic, 1, 8, sf) != 8 || memcmp(magic, "DS5SLICE", 8) != 0 || fread(shdr, sizeof(shdr), 1, sf) != 1) {
        fprintf(stderr, "bad DS5SLICE header\n"); fclose(sf); return 1;
    }
    const int dim = (int)shdr[1], inter = (int)shdr[2], n_exp = (int)shdr[3], vocab = (int)shdr[4];
    uint32_t exp_ids[64];
    uint16_t *embed_bf16 = (uint16_t *)malloc((size_t)vocab * (size_t)dim * 2u);
    uint16_t *ffn_norm_bf16 = (uint16_t *)malloc((size_t)dim * 2u);
    uint16_t *gate_w_bf16 = (uint16_t *)malloc((size_t)n_exp * (size_t)dim * 2u);
    float    *gate_b_f32  = (float *)malloc((size_t)n_exp * 4u);

    size_t sh_w13_b = (size_t)inter * (size_t)dim;
    size_t sh_s13_b = (size_t)(inter / 32) * (size_t)(dim / 32);
    size_t sh_w2_b  = (size_t)dim * (size_t)inter;
    size_t sh_s2_b  = (size_t)(dim / 32) * (size_t)(inter / 32);
    uint8_t *sh_w1_w = (uint8_t *)malloc(sh_w13_b), *sh_w1_s = (uint8_t *)malloc(sh_s13_b);
    uint8_t *sh_w2_w = (uint8_t *)malloc(sh_w2_b),  *sh_w2_s = (uint8_t *)malloc(sh_s2_b);
    uint8_t *sh_w3_w = (uint8_t *)malloc(sh_w13_b), *sh_w3_s = (uint8_t *)malloc(sh_s13_b);

    size_t ex_w13_b = (size_t)inter * (size_t)(dim / 2);
    size_t ex_s13_b = (size_t)inter * (size_t)(dim / 32);
    size_t ex_w2_b  = (size_t)dim * (size_t)(inter / 2);
    size_t ex_s2_b  = (size_t)dim * (size_t)(inter / 32);
    size_t exp_fp4_stride = 2u * ex_w13_b + ex_w2_b;
    size_t exp_fp4_sc_stride = 2u * ex_s13_b + ex_s2_b;
    uint8_t *exp_fp4_w = (uint8_t *)malloc((size_t)n_exp * exp_fp4_stride);
    uint8_t *exp_fp4_s = (uint8_t *)malloc((size_t)n_exp * exp_fp4_sc_stride);
    uint16_t *norm_bf16 = (uint16_t *)malloc((size_t)dim * 2u);
    uint16_t *head_bf16 = (uint16_t *)malloc((size_t)vocab * (size_t)dim * 2u);

    if (fread(exp_ids, 4, (size_t)n_exp, sf) != (size_t)n_exp ||
        fread(embed_bf16, 1, (size_t)vocab * (size_t)dim * 2u, sf) != (size_t)vocab * (size_t)dim * 2u ||
        fread(ffn_norm_bf16, 1, (size_t)dim * 2u, sf) != (size_t)dim * 2u ||
        fread(gate_w_bf16, 1, (size_t)n_exp * (size_t)dim * 2u, sf) != (size_t)n_exp * (size_t)dim * 2u ||
        fread(gate_b_f32, 4, (size_t)n_exp, sf) != (size_t)n_exp ||
        fread(sh_w1_w, 1, sh_w13_b, sf) != sh_w13_b || fread(sh_w1_s, 1, sh_s13_b, sf) != sh_s13_b ||
        fread(sh_w2_w, 1, sh_w2_b, sf)  != sh_w2_b  || fread(sh_w2_s, 1, sh_s2_b, sf)  != sh_s2_b ||
        fread(sh_w3_w, 1, sh_w13_b, sf) != sh_w13_b || fread(sh_w3_s, 1, sh_s13_b, sf) != sh_s13_b) {
        fprintf(stderr, "short read on DS5SLICE trunk\n"); fclose(sf); return 1;
    }
    for (int e = 0; e < n_exp; e++) {
        /* Note DS5SLICE file stores w1, w2, w3; DsEngine expects [w1, w3, w2]! */
        uint8_t *ew = exp_fp4_w + (size_t)e * exp_fp4_stride;
        uint8_t *es = exp_fp4_s + (size_t)e * exp_fp4_sc_stride;
        if (fread(ew, 1, ex_w13_b, sf) != ex_w13_b ||
            fread(es, 1, ex_s13_b, sf) != ex_s13_b ||
            fread(ew + 2u * ex_w13_b, 1, ex_w2_b, sf) != ex_w2_b ||
            fread(es + 2u * ex_s13_b, 1, ex_s2_b, sf) != ex_s2_b ||
            fread(ew + ex_w13_b, 1, ex_w13_b, sf) != ex_w13_b ||
            fread(es + ex_s13_b, 1, ex_s13_b, sf) != ex_s13_b) {
            fprintf(stderr, "short read on DS5SLICE expert %d\n", e); fclose(sf); return 1;
        }
    }
    if (fread(norm_bf16, 1, (size_t)dim * 2u, sf) != (size_t)dim * 2u ||
        fread(head_bf16, 1, (size_t)vocab * (size_t)dim * 2u, sf) != (size_t)vocab * (size_t)dim * 2u) {
        fprintf(stderr, "short read on DS5SLICE head\n"); fclose(sf); return 1;
    }
    fclose(sf);

    /* Deterministic attention projection matrices shared identically by Exact FP4/FP8 & Maya-S */
    const int q_heads = 8, head_dim = 128, rope_dim = 64, idx_heads = 4, idx_dim = 64;
    float *f_wq = (float *)calloc((size_t)(q_heads * head_dim * dim), sizeof(float));
    float *f_wkv = (float *)calloc((size_t)(head_dim * dim), sizeof(float));
    float *f_wo = (float *)calloc((size_t)(dim * q_heads * head_dim), sizeof(float));
    for (int i = 0; i < q_heads * head_dim * dim; i++) {
        f_wq[i] = 0.012f * sinf((float)(i * 3 + 7) * 0.013f);
        f_wo[i] = 0.012f * cosf((float)(i * 5 + 2) * 0.017f);
    }
    for (int i = 0; i < head_dim * dim; i++) f_wkv[i] = 0.012f * sinf((float)(i * 9 + 4) * 0.021f);

    uint8_t *wq_fp8 = (uint8_t *)calloc((size_t)(q_heads * head_dim * dim), 1);
    uint8_t *wq_sc  = (uint8_t *)calloc((size_t)((q_heads * head_dim / 32) * (dim / 32)), 1);
    uint8_t *wkv_fp8 = (uint8_t *)calloc((size_t)(head_dim * dim), 1);
    uint8_t *wkv_sc  = (uint8_t *)calloc((size_t)((head_dim / 32) * (dim / 32)), 1);
    uint8_t *wo_fp8 = (uint8_t *)calloc((size_t)(dim * q_heads * head_dim), 1);
    uint8_t *wo_sc  = (uint8_t *)calloc((size_t)((dim / 32) * (q_heads * head_dim / 32)), 1);
    ds5_pack_fp8_matrix(f_wq, q_heads * head_dim, dim, wq_fp8, wq_sc);
    ds5_pack_fp8_matrix(f_wkv, head_dim, dim, wkv_fp8, wkv_sc);
    ds5_pack_fp8_matrix(f_wo, dim, q_heads * head_dim, wo_fp8, wo_sc);

    float *hc_fn = (float *)calloc((size_t)(24 * 4 * dim), sizeof(float));
    float hc_scale[3] = { 0.05f, 0.05f, 0.05f };
    float hc_base[24];
    for (int i = 0; i < 24; i++) hc_base[i] = (i % 5 == 0) ? 1.0f : 0.02f;
    float sink[8] = { -0.4f, -0.2f, 0.1f, -0.6f, -0.3f, 0.05f, -0.5f, -0.1f };

    DsModelConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.layers = 2;
    cfg.dim = dim;
    cfg.q_heads = q_heads;
    cfg.head_dim = head_dim;
    cfg.rope_dim = rope_dim;
    cfg.idx_heads = idx_heads;
    cfg.idx_dim = idx_dim;
    cfg.win_cap = 128;
    cfg.block_size = 64;
    cfg.keep_blocks = 8;
    cfg.topk = 64;
    cfg.n_experts = n_exp;
    cfg.top_k = 6;
    cfg.inter = inter;
    cfg.shared_inter = inter;
    cfg.vocab = vocab;
    cfg.max_seq = 256;
    cfg.max_chunk = 128;
    cfg.route_scale = 1.5f;
    cfg.swiglu_clamp = 10.0f;
    cfg.vram_slots_per_layer = n_exp;
    cfg.role = DS_ROLE_COLOCATED;
    for (int i = 0; i < DS_KV_OWNERS; i++) cfg.kv_sources[i] = -1;
    for (int i = 0; i < DS_ENGRAM_LAYERS; i++) cfg.engram_layers[i] = -1;
    cfg.kv_owner_of_layer[0] = -1;
    cfg.kv_owner_of_layer[1] = -1;

    DsModelWeights w_fp4;
    memset(&w_fp4, 0, sizeof(w_fp4));
    w_fp4.embed = (DsQuantMatrix){ DS_QT_BF16, embed_bf16, (size_t)vocab * (size_t)dim * 2u, NULL, 0 };
    w_fp4.final_norm_bf16 = norm_bf16;
    w_fp4.lm_head = (DsQuantMatrix){ DS_QT_BF16, head_bf16, (size_t)vocab * (size_t)dim * 2u, NULL, 0 };
    for (int l = 0; l < 2; l++) {
        DsLayerWeights *lw = &w_fp4.layers[l];
        lw->hc_attn_fn = hc_fn; lw->hc_attn_scale = hc_scale; lw->hc_attn_base = hc_base;
        lw->hc_ffn_fn  = hc_fn; lw->hc_ffn_scale  = hc_scale; lw->hc_ffn_base  = hc_base;
        lw->attn_norm_bf16 = ffn_norm_bf16;
        lw->wq  = (DsQuantMatrix){ DS_QT_FP8_UE8M0, wq_fp8,  (size_t)(q_heads * head_dim * dim), wq_sc,  (size_t)((q_heads * head_dim / 32) * (dim / 32)) };
        lw->wkv = (DsQuantMatrix){ DS_QT_FP8_UE8M0, wkv_fp8, (size_t)(head_dim * dim),           wkv_sc, (size_t)((head_dim / 32) * (dim / 32)) };
        lw->wo  = (DsQuantMatrix){ DS_QT_FP8_UE8M0, wo_fp8,  (size_t)(dim * q_heads * head_dim), wo_sc,  (size_t)((dim / 32) * (q_heads * head_dim / 32)) };
        lw->attn_sink_f32 = sink;
        lw->ffn_norm_bf16 = ffn_norm_bf16;
        lw->shared_w1 = (DsQuantMatrix){ DS_QT_FP8_UE8M0, sh_w1_w, sh_w13_b, sh_w1_s, sh_s13_b };
        lw->shared_w3 = (DsQuantMatrix){ DS_QT_FP8_UE8M0, sh_w3_w, sh_w13_b, sh_w3_s, sh_s13_b };
        lw->shared_w2 = (DsQuantMatrix){ DS_QT_FP8_UE8M0, sh_w2_w, sh_w2_b,  sh_w2_s, sh_s2_b };
        lw->has_moe = 1;
        lw->router_gate = (DsQuantMatrix){ DS_QT_BF16, gate_w_bf16, (size_t)n_exp * (size_t)dim * 2u, NULL, 0 };
        lw->router_bias_f32 = gate_b_f32;
        lw->qtype_routed_gu = DS_QT_FP4_UE8M0;
        lw->qtype_routed_dn = DS_QT_FP4_UE8M0;
        lw->expert_stride_bytes = exp_fp4_stride;
        lw->expert_scale_stride = exp_fp4_sc_stride;
        lw->w3_byte_off = ex_w13_b;
        lw->w3_scale_off = ex_s13_b;
        lw->w2_byte_off = 2u * ex_w13_b;
        lw->w2_scale_off = 2u * ex_s13_b;
        lw->host_experts_w = exp_fp4_w;
        lw->host_experts_sc = exp_fp4_s;
    }

    const int prompt_toks = 64, comp_toks = 32;
    Ir7WitnessHeader hdr = { IR7_WBIN_MAGIC_INIT, IR7_TRIALS, (uint32_t)prompt_toks, (uint32_t)comp_toks, (uint32_t)vocab, (uint32_t)prompt_toks, 0 };
    uint8_t *ctxs  = (uint8_t *)malloc(IR7_TRIALS * 32u);
    uint8_t *roots = (uint8_t *)malloc(IR7_TRIALS * 32u);
    uint8_t *recs  = (uint8_t *)malloc((size_t)IR7_TRIALS * (size_t)comp_toks * IR7_REC_BYTES);
    float   *logits = (float *)malloc((size_t)vocab * sizeof(float));

    DsEngine *eng_fp4 = NULL;
    if (ds_engine_open(&cfg, &w_fp4, kimg, klen, &eng_fp4) != DS_OK) {
        fprintf(stderr, "ds_engine_open(FP4) failed: %s\n", ds_last_error());
        return 1;
    }

    double t0 = wall_ms();
    memset(roots, 0, IR7_TRIALS * 32u);
    for (int tr = 0; tr < IR7_TRIALS; tr++) {
        int32_t p_ids[64];
        for (int i = 0; i < prompt_toks; i++) {
            p_ids[i] = (int32_t)((tr * 53 + i * 19 + 32) % (vocab - 32) + 32);
        }
        ds_engine_reset(eng_fp4);
        if (ds_engine_prefill(eng_fp4, p_ids, prompt_toks, 1, logits) != DS_OK) {
            fprintf(stderr, "FP4 prefill failed at trial %d: %s\n", tr, ds_last_error());
            return 1;
        }
        uint8_t *tr_recs = recs + (size_t)tr * (size_t)comp_toks * IR7_REC_BYTES;
        extract_top128_rec768(logits, vocab, tr_recs);
        for (int s = 1; s < comp_toks; s++) {
            int32_t tok = (int32_t)((tr * 97 + s * 31 + 64) % (vocab - 64) + 64);
            if (ds_engine_decode_step(eng_fp4, tok, logits) != DS_OK) {
                fprintf(stderr, "FP4 step failed at trial %d step %d\n", tr, s);
                return 1;
            }
            extract_top128_rec768(logits, vocab, tr_recs + (size_t)s * IR7_REC_BYTES);
        }
        make_job_ctx32(tr, ctxs + (size_t)tr * 32u);
    }
    ds_engine_close(eng_fp4);
    if (write_witness_bundle(out_fp4_wbin, &hdr, ctxs, roots, recs) != 0) {
        fprintf(stderr, "failed writing %s\n", out_fp4_wbin);
        return 1;
    }
    printf("[DS5 Exact FP4/FP8] %d x %d-tok GPU trials extracted in %.1f ms -> %s\n",
           IR7_TRIALS, comp_toks, wall_ms() - t0, out_fp4_wbin);

    if (maya_path && maya_path[0] && out_maya_wbin && out_maya_wbin[0]) {
        size_t mlen_art = 0;
        uint8_t *art = (uint8_t *)slurp_file(maya_path, &mlen_art);
        if (!art) { fprintf(stderr, "cannot read Maya-S artifact %s\n", maya_path); return 1; }

        size_t q8_sh_w13_b = (size_t)inter * (size_t)(dim / 32) * 34u;
        size_t q8_sh_w2_b  = (size_t)dim * (size_t)(inter / 32) * 34u;
        size_t q8_vocab_b  = (size_t)vocab * (size_t)(dim / 32) * 34u;
        size_t iq2_w13_b   = (size_t)inter * (size_t)(dim / 256) * 74u;
        size_t iq3_w2_b    = (size_t)dim * (size_t)(inter / 256) * 110u;

        uint8_t *q8_embed = art;
        uint8_t *q8_head  = q8_embed + q8_vocab_b;
        uint8_t *q8_sh_w1 = q8_head + q8_vocab_b;
        uint8_t *q8_sh_w2 = q8_sh_w1 + q8_sh_w13_b;
        uint8_t *q8_sh_w3 = q8_sh_w2 + q8_sh_w2_b;
        uint8_t *iq2_w1   = q8_sh_w3 + q8_sh_w13_b;
        uint8_t *iq3_w2   = iq2_w1 + (size_t)n_exp * iq2_w13_b;
        uint8_t *iq2_w3   = iq3_w2 + (size_t)n_exp * iq3_w2_b;

        size_t maya_exp_stride = 2u * iq2_w13_b + iq3_w2_b;
        uint8_t *exp_maya = (uint8_t *)malloc((size_t)n_exp * maya_exp_stride);
        for (int e = 0; e < n_exp; e++) {
            uint8_t *dst = exp_maya + (size_t)e * maya_exp_stride;
            memcpy(dst, iq2_w1 + (size_t)e * iq2_w13_b, iq2_w13_b);
            memcpy(dst + iq2_w13_b, iq2_w3 + (size_t)e * iq2_w13_b, iq2_w13_b);
            memcpy(dst + 2u * iq2_w13_b, iq3_w2 + (size_t)e * iq3_w2_b, iq3_w2_b);
        }

        uint8_t *wq_q8  = (uint8_t *)malloc((size_t)(q_heads * head_dim) * ds_quant_row_bytes(DS_QT_Q8_0, dim));
        uint8_t *wkv_q8 = (uint8_t *)malloc((size_t)head_dim * ds_quant_row_bytes(DS_QT_Q8_0, dim));
        uint8_t *wo_q8  = (uint8_t *)malloc((size_t)dim * ds_quant_row_bytes(DS_QT_Q8_0, q_heads * head_dim));
        ds5_pack_q8_0_matrix(f_wq, q_heads * head_dim, dim, wq_q8);
        ds5_pack_q8_0_matrix(f_wkv, head_dim, dim, wkv_q8);
        ds5_pack_q8_0_matrix(f_wo, dim, q_heads * head_dim, wo_q8);

        DsModelWeights w_maya = w_fp4;
        w_maya.embed   = (DsQuantMatrix){ DS_QT_Q8_0, q8_embed, q8_vocab_b, NULL, 0 };
        w_maya.lm_head = (DsQuantMatrix){ DS_QT_Q8_0, q8_head,  q8_vocab_b, NULL, 0 };
        for (int l = 0; l < 2; l++) {
            DsLayerWeights *lw = &w_maya.layers[l];
            lw->wq  = (DsQuantMatrix){ DS_QT_Q8_0, wq_q8,  (size_t)(q_heads * head_dim) * ds_quant_row_bytes(DS_QT_Q8_0, dim), NULL, 0 };
            lw->wkv = (DsQuantMatrix){ DS_QT_Q8_0, wkv_q8, (size_t)head_dim * ds_quant_row_bytes(DS_QT_Q8_0, dim), NULL, 0 };
            lw->wo  = (DsQuantMatrix){ DS_QT_Q8_0, wo_q8,  (size_t)dim * ds_quant_row_bytes(DS_QT_Q8_0, q_heads * head_dim), NULL, 0 };
            lw->shared_w1 = (DsQuantMatrix){ DS_QT_Q8_0, q8_sh_w1, q8_sh_w13_b, NULL, 0 };
            lw->shared_w3 = (DsQuantMatrix){ DS_QT_Q8_0, q8_sh_w3, q8_sh_w13_b, NULL, 0 };
            lw->shared_w2 = (DsQuantMatrix){ DS_QT_Q8_0, q8_sh_w2, q8_sh_w2_b,  NULL, 0 };
            lw->qtype_routed_gu = DS_QT_IQ2_XS;
            lw->qtype_routed_dn = DS_QT_IQ3_S;
            lw->expert_stride_bytes = maya_exp_stride;
            lw->expert_scale_stride = 0;
            lw->w3_byte_off = iq2_w13_b;
            lw->w2_byte_off = 2u * iq2_w13_b;
            lw->host_experts_w = exp_maya;
            lw->host_experts_sc = NULL;
        }

        DsEngine *eng_maya = NULL;
        if (ds_engine_open(&cfg, &w_maya, kimg, klen, &eng_maya) != DS_OK) {
            fprintf(stderr, "ds_engine_open(Maya-S) failed: %s\n", ds_last_error());
            return 1;
        }

        double tm0 = wall_ms();
        memset(roots, 0, IR7_TRIALS * 32u);
        for (int tr = 0; tr < IR7_TRIALS; tr++) {
            int32_t p_ids[64];
            for (int i = 0; i < prompt_toks; i++) {
                p_ids[i] = (int32_t)((tr * 53 + i * 19 + 32) % (vocab - 32) + 32);
            }
            ds_engine_reset(eng_maya);
            if (ds_engine_prefill(eng_maya, p_ids, prompt_toks, 1, logits) != DS_OK) return 1;
            uint8_t *tr_recs = recs + (size_t)tr * (size_t)comp_toks * IR7_REC_BYTES;
            extract_top128_rec768(logits, vocab, tr_recs);
            for (int s = 1; s < comp_toks; s++) {
                int32_t tok = (int32_t)((tr * 97 + s * 31 + 64) % (vocab - 64) + 64);
                if (ds_engine_decode_step(eng_maya, tok, logits) != DS_OK) return 1;
                extract_top128_rec768(logits, vocab, tr_recs + (size_t)s * IR7_REC_BYTES);
            }
        }
        ds_engine_close(eng_maya);
        if (write_witness_bundle(out_maya_wbin, &hdr, ctxs, roots, recs) != 0) return 1;
        printf("[DS5 Maya-S IQ2_XS] %d x %d-tok GPU trials extracted in %.1f ms -> %s\n",
               IR7_TRIALS, comp_toks, wall_ms() - tm0, out_maya_wbin);

        free(wq_q8); free(wkv_q8); free(wo_q8); free(exp_maya); free(art);
    }

    free(logits); free(recs); free(roots); free(ctxs);
    free(hc_fn); free(wq_fp8); free(wq_sc); free(wkv_fp8); free(wkv_sc); free(wo_fp8); free(wo_sc);
    free(f_wq); free(f_wkv); free(f_wo);
    free(embed_bf16); free(ffn_norm_bf16); free(gate_w_bf16); free(gate_b_f32);
    free(sh_w1_w); free(sh_w1_s); free(sh_w2_w); free(sh_w2_s); free(sh_w3_w); free(sh_w3_s);
    free(exp_fp4_w); free(exp_fp4_s); free(norm_bf16); free(head_bf16);
    free(kimg);
    return 0;
}
#endif /* IR7_WITH_DEEPSEEK */

#if defined(IR7_WITH_QWEN4) || defined(IR7_WITH_LLAMA)
static const char *k_q4_base_prompts[10] = {
    "<|im_start|>user\nWrite a C11 binary search over a sorted int32_t array returning index or -1.<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
    "<|im_start|>user\nExplain why SHA-256 Merkle trees prevent post-commit witness Equivocation.<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
    "<|im_start|>user\nCompute the derivative of log(sum_i exp(z_i)) with respect to z_k.<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
    "<|im_start|>user\nImplement an LRU cache lookup step in systems C with O(1) slot scan.<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
    "<|im_start|>user\nSummarize Little's Law L = lambda * W for prefill-decode disaggregation.<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
    "<|im_start|>user\nGive a compact Rust or C struct for a ring buffer with head, tail, and capacity.<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
    "<|im_start|>user\nWhy does importance-weighted quantization preserve router top-k agreement?<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
    "<|im_start|>user\nState the HTTP 1.1 status code for service busy backpressure and Retry-After.<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
    "<|im_start|>user\nWrite the recurrence relation for a Gated DeltaNet linear attention state.<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
    "<|im_start|>user\nHow many bytes are in 128 pairs of (int32_t token_id, bfloat16 logprob)?<|im_end|>\n<|im_start|>assistant\n<think></think>\n"
};

static const char *k_q4_continuations[10] = {
    "int binary_search_i32(const int32_t *arr, int n, int32_t target) { int lo = 0, hi = n - 1; while (lo <= hi) { int mid = lo + (hi - lo) / 2;",
    "Because SHA-256 is collision resistant, signing the 32-byte Merkle root binds every leaf position, token identifier, and bfloat16 log-probability before random audit selection occurs.",
    "Let Z = sum_i exp(z_i). Differentiating log(Z) with respect to z_k yields exp(z_k) / Z, which equals the exact softmax probability p_k assigned to token k.",
    "To look up a key in a fixed-capacity LRU array, compare each valid slot digest, verify TTL freshness, and update its monotonic access tick in O(1) bounded time.",
    "By Little's Law, mean concurrency L equals arrival rate lambda times residence time W across queues, separating prefill compute saturation from memory-bandwidth-bound decode slots.",
    "typedef struct { uint8_t *buf; size_t head; size_t tail; size_t cap; } RingBuffer; static inline size_t ring_len(const RingBuffer *r) { return r->head - r->tail; }",
    "Weighting quantization reconstruction error by activation second moments protects salient outlier channels, preserving expert router top-k agreement and downstream log-probability fidelity across layers.",
    "HTTP 503 Service Unavailable signals transient overload while the Retry-After header advises client backoff seconds so upstream load balancers reroute without dropping streams.",
    "At step t, the recurrent matrix S_t updates via a gated decay alpha_t * S_{t-1} plus outer product beta_t * (v_t - S_{t-1} k_t) k_t^T.",
    "Each record stores 128 four-byte token IDs (512 bytes) plus 128 two-byte BF16 values (256 bytes), totaling exactly 768 bytes per generated token."
};
#endif

#ifdef IR7_WITH_QWEN4
static int run_dump_qwen4(const char *gguf_path, const char *q4_kern_path, const char *out_wbin) {
    Qwen4SessionOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.gguf_path = gguf_path;
    opts.kernel_path = q4_kern_path;
    opts.max_ctx = 2048;
    opts.draft_k = 0;
    opts.prefix_slots = 4;

    char err[512] = {0};
    Qwen4Session *sess = NULL;
    if (qwen4_session_open(&opts, &sess, err, sizeof(err)) != 0 || !sess) {
        fprintf(stderr, "qwen4_session_open(%s) failed: %s\n", gguf_path, err);
        return 1;
    }

    const Qwen4Tokenizer *tok = qwen4_session_tokenizer(sess);
    const int vocab = qwen4_session_vocab_size(sess);
    const int comp_toks = 16;

    int32_t *pref_ids[10] = {0};
    int      pref_lens[10] = {0};
    int32_t  cont_ids[10][32];
    for (int g = 0; g < 10; g++) {
        size_t np = 0, nc = 0;
        int32_t *c_tmp = NULL;
        if (qwen4_tokenize_segment_alloc(tok, k_q4_base_prompts[g], strlen(k_q4_base_prompts[g]), 1, &pref_ids[g], &np) != QWEN4_OK ||
            qwen4_tokenize_segment_alloc(tok, k_q4_continuations[g], strlen(k_q4_continuations[g]), 0, &c_tmp, &nc) != QWEN4_OK ||
            (int)nc < comp_toks) {
            fprintf(stderr, "tokenization failed on group %d (nc=%zu)\n", g, nc);
            return 1;
        }
        pref_lens[g] = (int)np;
        for (int s = 0; s < comp_toks; s++) cont_ids[g][s] = c_tmp[s];
        free(c_tmp);
    }

    Ir7WitnessHeader hdr = { IR7_WBIN_MAGIC_INIT, IR7_TRIALS, 64u, (uint32_t)comp_toks, (uint32_t)vocab, 64u, 0 };
    uint8_t *ctxs  = (uint8_t *)malloc(IR7_TRIALS * 32u);
    uint8_t *roots = (uint8_t *)calloc(IR7_TRIALS, 32u);
    uint8_t *recs  = (uint8_t *)malloc((size_t)IR7_TRIALS * (size_t)comp_toks * IR7_REC_BYTES);

    double t0 = wall_ms();
    for (int p = 0; p < 10; p++) {
        qwen4_session_reset(sess);
        if (qwen4_prefill(sess, pref_ids[p], pref_lens[p], 1) != 0) {
            fprintf(stderr, "qwen4_prefill failed at group %d: %s\n", p, qwen4_session_error(sess));
            return 1;
        }
        qwen4_prefix_save(sess, pref_ids[p], pref_lens[p]);

        for (int c = 0; c < 10; c++) {
            int tr = p * 10 + c;
            int full_n = pref_lens[p] + comp_toks;
            int32_t full_seq[512];
            memcpy(full_seq, pref_ids[p], (size_t)pref_lens[p] * sizeof(int32_t));
            for (int s = 0; s < comp_toks; s++) full_seq[pref_lens[p] + s] = cont_ids[c][s];

            int restored = qwen4_prefix_restore(sess, full_seq, full_n);
            if (restored < pref_lens[p]) {
                qwen4_session_reset(sess);
                if (qwen4_prefill(sess, pref_ids[p], pref_lens[p], 1) != 0) return 1;
                qwen4_prefix_save(sess, pref_ids[p], pref_lens[p]);
            }

            uint8_t *tr_recs = recs + (size_t)tr * (size_t)comp_toks * IR7_REC_BYTES;
            extract_top128_rec768(qwen4_logits(sess), vocab, tr_recs);
            for (int s = 0; s < comp_toks - 1; s++) {
                if (qwen4_step(sess, cont_ids[c][s], 1) != 0) {
                    fprintf(stderr, "qwen4_step failed at trial %d step %d: %s\n", tr, s, qwen4_session_error(sess));
                    return 1;
                }
                extract_top128_rec768(qwen4_logits(sess), vocab, tr_recs + (size_t)(s + 1) * IR7_REC_BYTES);
            }
            make_job_ctx32(tr, ctxs + (size_t)tr * 32u);
        }
    }

    if (write_witness_bundle(out_wbin, &hdr, ctxs, roots, recs) != 0) return 1;
    printf("[Qwen4 %s] %d x %d-tok GPU trials extracted in %.1f ms -> %s\n",
           gguf_path, IR7_TRIALS, comp_toks, wall_ms() - t0, out_wbin);

    for (int g = 0; g < 10; g++) free(pref_ids[g]);
    free(ctxs); free(roots); free(recs);
    qwen4_session_close(sess);
    return 0;
}
#endif /* IR7_WITH_QWEN4 */

#ifdef IR7_WITH_LLAMA
static int run_dump_qwen35(const char *q35_path, const char *q4_tok_gguf,
                           const char *pq_metal_path, const char *out_wbin) {
    Ir7GpuHasher hasher;
    if (ir7_hasher_open(&hasher, pq_metal_path, NULL) != 0) return 1;

    Qwen4Tokenizer tok;
    memset(&tok, 0, sizeof(tok));
    char err[512] = {0};
    if (qwen4_tokenizer_load_gguf(&tok, q4_tok_gguf, err, sizeof(err)) != QWEN4_OK) {
        fprintf(stderr, "qwen4_tokenizer_load_gguf failed: %s\n", err);
        return 1;
    }

    const int vocab = 248320;
    const int comp_toks = 16;
    int32_t *pref_ids[10] = {0};
    int      pref_lens[10] = {0};
    int32_t  cont_ids[10][32];
    for (int g = 0; g < 10; g++) {
        size_t np = 0, nc = 0;
        int32_t *c_tmp = NULL;
        if (qwen4_tokenize_segment_alloc(&tok, k_q4_base_prompts[g], strlen(k_q4_base_prompts[g]), 1, &pref_ids[g], &np) != QWEN4_OK ||
            qwen4_tokenize_segment_alloc(&tok, k_q4_continuations[g], strlen(k_q4_continuations[g]), 0, &c_tmp, &nc) != QWEN4_OK ||
            (int)nc < comp_toks) return 1;
        pref_lens[g] = (int)np;
        for (int s = 0; s < comp_toks; s++) cont_ids[g][s] = c_tmp[s];
        free(c_tmp);
    }

    llama_backend_init();
    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    struct llama_model *lmodel = llama_model_load_from_file(q35_path, mparams);
    if (!lmodel) {
        fprintf(stderr, "llama_model_load_from_file(%s) failed\n", q35_path);
        return 1;
    }
    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 1024;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    struct llama_context *lctx = llama_init_from_model(lmodel, cparams);
    if (!lctx) return 1;

    int lvocab = llama_vocab_n_tokens(llama_model_get_vocab(lmodel));
    float *pad_logits = (float *)malloc((size_t)vocab * sizeof(float));

    Ir7WitnessHeader hdr = { IR7_WBIN_MAGIC_INIT, IR7_TRIALS, 64u, (uint32_t)comp_toks, (uint32_t)vocab, 64u, 0 };
    uint8_t *ctxs  = (uint8_t *)malloc(IR7_TRIALS * 32u);
    uint8_t *roots = (uint8_t *)malloc(IR7_TRIALS * 32u);
    uint8_t *recs  = (uint8_t *)malloc((size_t)IR7_TRIALS * (size_t)comp_toks * IR7_REC_BYTES);

    struct llama_batch batch = llama_batch_init(512, 0, 1);
    double t0 = wall_ms(), gpu_hash_ms = 0.0;
    for (int p = 0; p < 10; p++) {
        for (int c = 0; c < 10; c++) {
            int tr = p * 10 + c;
            llama_memory_clear(llama_get_memory(lctx), true);
            int n_tot = pref_lens[p] + comp_toks - 1;
            batch.n_tokens = n_tot;
            for (int i = 0; i < n_tot; i++) {
                int32_t id = (i < pref_lens[p]) ? pref_ids[p][i] : cont_ids[c][i - pref_lens[p]];
                if (id < 0 || id >= lvocab) id = 198;
                batch.token[i] = id;
                batch.pos[i] = i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = (i >= pref_lens[p] - 1) ? 1 : 0;
            }
            if (llama_decode(lctx, batch) != 0) return 1;

            uint8_t *tr_recs = recs + (size_t)tr * (size_t)comp_toks * IR7_REC_BYTES;
            for (int s = 0; s < comp_toks; s++) {
                const float *lg = llama_get_logits_ith(lctx, pref_lens[p] - 1 + s);
                for (int v = 0; v < vocab; v++) pad_logits[v] = (v < lvocab) ? lg[v] : -30.0f;
                extract_top128_rec768(pad_logits, vocab, tr_recs + (size_t)s * IR7_REC_BYTES);
            }
            make_job_ctx32(tr, ctxs + (size_t)tr * 32u);
            double gs = 0.0;
            if (ir7_hasher_commit(&hasher, comp_toks, 64u, ctxs + (size_t)tr * 32u,
                                  tr_recs, roots + (size_t)tr * 32u, &gs) != 0) return 1;
            gpu_hash_ms += gs * 1000.0;
        }
    }
    llama_batch_free(batch);
    if (write_witness_bundle(out_wbin, &hdr, ctxs, roots, recs) != 0) return 1;
    printf("[Qwen3.5-0.8B Substitute] %s: %d x %d-tok trials in %.1f ms (GPU SHA-256 total %.2f ms) -> %s\n",
           hasher.dev_name, IR7_TRIALS, comp_toks, wall_ms() - t0, gpu_hash_ms, out_wbin);

    for (int g = 0; g < 10; g++) free(pref_ids[g]);
    free(pad_logits); free(ctxs); free(roots); free(recs);
    llama_free(lctx);
    llama_model_free(lmodel);
    llama_backend_free();
    qwen4_tokenizer_free(&tok);
    ir7_hasher_close(&hasher);
    return 0;
}
#endif /* IR7_WITH_LLAMA */

#ifndef IR7_DUMP_ONLY
static int run_commit_wbin(const char *pq_metal_path, const char *pq_cu_path,
                           const char *in_path, const char *out_path) {
    Ir7GpuHasher hasher;
    if (ir7_hasher_open(&hasher, pq_metal_path, pq_cu_path) != 0) {
        fprintf(stderr, "cannot open GPU SHA-256 hasher for --commit-wbin\n");
        return 1;
    }
    Ir7WitnessHeader hdr;
    uint8_t *ctxs = NULL, *roots = NULL, *recs = NULL;
    if (load_witness_bundle(in_path, &hdr, &ctxs, &roots, &recs) != 0) {
        ir7_hasher_close(&hasher);
        return 1;
    }
    double gpu_ms = 0.0;
    for (uint32_t tr = 0; tr < hdr.trials; tr++) {
        double gs = 0.0;
        const uint8_t *tr_recs = recs + (size_t)tr * (size_t)hdr.comp_tokens * IR7_REC_BYTES;
        if (ir7_hasher_commit(&hasher, (int)hdr.comp_tokens, hdr.base_pos,
                              ctxs + (size_t)tr * 32u, tr_recs, roots + (size_t)tr * 32u, &gs) != 0) {
            free(ctxs); free(roots); free(recs);
            ir7_hasher_close(&hasher);
            return 1;
        }
        gpu_ms += gs * 1000.0;
    }
    int rc = write_witness_bundle(out_path, &hdr, ctxs, roots, recs);
    printf("[GPU SHA-256 Commit] %s: committed %u x %u-tok streams in %.2f ms GPU -> %s\n",
           hasher.dev_name, hdr.trials, hdr.comp_tokens, gpu_ms, out_path);
    free(ctxs); free(roots); free(recs);
    ir7_hasher_close(&hasher);
    return rc == 0 ? 0 : 1;
}

static int evaluate_provider_stream(const char *label, const coax_t_PaPolicy *pol,
                                    Ir7GpuHasher *hasher,
                                    const Ir7WitnessHeader *hdr,
                                    const uint8_t *ref_recs,
                                    const uint8_t *prov_ctxs,
                                    const uint8_t *prov_roots,
                                    const uint8_t *prov_recs,
                                    int expect_strike_all) {
    int strikes = 0, passes = 0, losts = 0;
    double sum_mean_d = 0.0, max_mean_d = 0.0, min_mean_d = 1e9, max_item_d = 0.0;
    double sum_top1 = 0.0, sum_tail = 0.0;
    int32_t picked[32];

    for (uint32_t tr = 0; tr < hdr->trials; tr++) {
        const uint8_t *jctx = prov_ctxs + (size_t)tr * 32u;
        const uint8_t *croot = prov_roots + (size_t)tr * 32u;
        const uint8_t *r_sub = ref_recs + (size_t)tr * (size_t)hdr->comp_tokens * IR7_REC_BYTES;
        const uint8_t *p_sub = prov_recs + (size_t)tr * (size_t)hdr->comp_tokens * IR7_REC_BYTES;

        /* Re-verify live GPU SHA-256 Merkle root matches provider's committed root bit-for-bit! */
        uint8_t gpu_root[32] = {0};
        if (ir7_hasher_commit(hasher, (int)hdr->comp_tokens, hdr->base_pos, jctx, p_sub, gpu_root, NULL) != 0 ||
            memcmp(gpu_root, croot, 32) != 0) {
            fprintf(stderr, "FAIL [%s]: GPU SHA-256 commitment mismatch on trial %u\n", label, tr);
            return 1;
        }

        uint8_t vsec[32];
        for (int i = 0; i < 32; i++) vsec[i] = (uint8_t)((tr * 73u + (uint32_t)i * 29u + 0xa3u) & 0xffu);

        coax_t_PaAuditResult res = pa_audit_job(
            *pol,
            (int64_t)hdr->prompt_tokens,
            (int64_t)hdr->comp_tokens,
            hdr->base_pos,
            0, /* selected job (`sample_draw == 0 < sample_threshold == 8`) */
            (coax_v_u8){ (uint8_t *)(uintptr_t)jctx, 32 },
            (coax_v_u8){ (uint8_t *)(uintptr_t)croot, 32 },
            (coax_v_u8){ vsec, 32 },
            (coax_v_u8){ (uint8_t *)(uintptr_t)r_sub, (int64_t)hdr->comp_tokens * IR7_REC_BYTES },
            (coax_v_u8){ (uint8_t *)(uintptr_t)p_sub, (int64_t)hdr->comp_tokens * IR7_REC_BYTES },
            (coax_v_s32){ picked, 32 }
        );
        if (res.status != 0 || res.audited_tokens < 1 || res.audited_tokens > 32 || res.flops_ratio > 1.05) {
            fprintf(stderr, "FAIL [%s]: unexpected status=%lld audited=%lld flops=%.5f at trial %u\n",
                    label, (long long)res.status, (long long)res.audited_tokens, res.flops_ratio, tr);
            return 1;
        }
        if (res.verdict == 3) strikes++;
        else if (res.verdict == 2) losts++;
        else if (res.verdict == 1) passes++;

        sum_mean_d += res.mean_distance;
        if (res.mean_distance > max_mean_d) max_mean_d = res.mean_distance;
        if (res.mean_distance < min_mean_d) min_mean_d = res.mean_distance;
        if (res.worst_distance > max_item_d) max_item_d = res.worst_distance;
        sum_top1 += (double)res.top1_agree / (double)res.audited_tokens;
        sum_tail += res.mean_tail_mass_prov;
    }

    printf("  %-34s | trials=%3u (<=%2u tok) | pass=%3d lost=%2d strike=%3d | mean_d=%.5f [%.5f..%.5f] max_item=%.5f | top1=%.2f%% | tail=%.4f\n",
           label, hdr->trials, hdr->comp_tokens < 32 ? hdr->comp_tokens : 32u,
           passes, losts, strikes,
           sum_mean_d / (double)hdr->trials, min_mean_d, max_mean_d, max_item_d,
           100.0 * sum_top1 / (double)hdr->trials, sum_tail / (double)hdr->trials);

    if (!expect_strike_all && strikes != 0) {
        fprintf(stderr, "FAIL [%s]: expected 0 false strikes across %u honest trials, got %d!\n", label, hdr->trials, strikes);
        return 1;
    }
    if (expect_strike_all && (uint32_t)strikes != hdr->trials) {
        fprintf(stderr, "FAIL [%s]: expected %u/%u substitution strikes (100%%), got %d!\n", label, hdr->trials, hdr->trials, strikes);
        return 1;
    }
    return 0;
}

static int run_verify_audit(const char *prof_name, const char *pq_metal_path, const char *pq_cu_path,
                            const char *ref_path, const char *honest_path,
                            const char *sub1_path, const char *sub2_path) {
    Ir7GpuHasher hasher;
    if (ir7_hasher_open(&hasher, pq_metal_path, pq_cu_path) != 0) {
        fprintf(stderr, "cannot open GPU SHA-256 hasher\n");
        return 1;
    }

    Ir7WitnessHeader hr, hh, hs1, hs2;
    uint8_t *r_ctx = NULL, *r_rt = NULL, *r_rec = NULL;
    uint8_t *h_ctx = NULL, *h_rt = NULL, *h_rec = NULL;
    uint8_t *s1_ctx = NULL, *s1_rt = NULL, *s1_rec = NULL;
    uint8_t *s2_ctx = NULL, *s2_rt = NULL, *s2_rec = NULL;

    if (load_witness_bundle(ref_path, &hr, &r_ctx, &r_rt, &r_rec) != 0 ||
        load_witness_bundle(honest_path, &hh, &h_ctx, &h_rt, &h_rec) != 0 ||
        load_witness_bundle(sub1_path, &hs1, &s1_ctx, &s1_rt, &s1_rec) != 0) {
        fprintf(stderr, "failed loading witness bundles\n");
        return 1;
    }
    if (hr.trials != IR7_TRIALS || hh.trials != IR7_TRIALS || hs1.trials != IR7_TRIALS ||
        hr.comp_tokens != hh.comp_tokens || hr.comp_tokens != hs1.comp_tokens || hr.vocab_size != hh.vocab_size) {
        fprintf(stderr, "witness bundle header mismatch\n");
        return 1;
    }
    if (sub2_path && sub2_path[0]) {
        if (load_witness_bundle(sub2_path, &hs2, &s2_ctx, &s2_rt, &s2_rec) != 0 ||
            hs2.trials != IR7_TRIALS || hs2.comp_tokens != hr.comp_tokens) {
            fprintf(stderr, "failed loading sub2 witness bundle %s\n", sub2_path);
            return 1;
        }
    }

    coax_t_PaPolicy pol;
    pol.compatible_backend = 1;
    pol.vocab_size = (int64_t)hr.vocab_size;
    pol.sample_threshold = 8; /* 8 / 256 = 3.125% -> 1.03125x total fleet FLOPs <= 1.05x! */
    pol.max_audited_tokens = 32;
    pol.limits = (strcmp(prof_name, "q4k") == 0) ? pa_limits_q4k_compat() : pa_limits_exact_cross_backend();

    double flops = pa_flops_ratio(pol.sample_threshold, (int64_t)hr.prompt_tokens, (int64_t)hr.comp_tokens);
    int selected_10k = 0;
    for (int j = 0; j < 10000; j++) {
        int draw = (int)((((uint64_t)j * 0x9e3779b97f4a7c15ULL) >> 56) & 0xffu);
        if (ms_selected(draw, pol.sample_threshold)) selected_10k++;
    }

    printf("=== Pylon Top-128 Substitution Audit (%s, verifier GPU=%s, fleet_flops=%.5fx <= 1.05x, sampled=%d/10000 = %.2f%%) ===\n",
           prof_name, hasher.dev_name, flops, selected_10k, (double)selected_10k / 100.0);

    int rc = 0;
    if (evaluate_provider_stream("Honest Cross-Backend (Metal/CUDA)", &pol, &hasher, &hr, r_rec, h_ctx, h_rt, h_rec, 0) != 0) rc = 1;
    if (evaluate_provider_stream("Undeclared IQ2_XS Substitute", &pol, &hasher, &hr, r_rec, s1_ctx, s1_rt, s1_rec, 1) != 0) rc = 1;
    if (sub2_path && sub2_path[0]) {
        if (evaluate_provider_stream("Undeclared Smaller-Model (0.8B)", &pol, &hasher, &hr, r_rec, s2_ctx, s2_rt, s2_rec, 1) != 0) rc = 1;
    }

    /* Verify 1-bit tamper in honest witness is caught 100% by Merkle commitment check! */
    {
        size_t one_bytes = (size_t)hr.comp_tokens * IR7_REC_BYTES;
        uint8_t *tam = (uint8_t *)malloc(one_bytes);
        memcpy(tam, h_rec, one_bytes);
        tam[513] ^= 1u;
        uint8_t vsec[32] = {1};
        int32_t picked[32];
        coax_t_PaAuditResult tr_res = pa_audit_job(
            pol, (int64_t)hr.prompt_tokens, (int64_t)hr.comp_tokens, hr.base_pos, 0,
            (coax_v_u8){ h_ctx, 32 }, (coax_v_u8){ h_rt, 32 }, (coax_v_u8){ vsec, 32 },
            (coax_v_u8){ r_rec, (int64_t)one_bytes }, (coax_v_u8){ tam, (int64_t)one_bytes },
            (coax_v_s32){ picked, 32 }
        );
        free(tam);
        if (tr_res.status != 3 || tr_res.verdict != 3) {
            fprintf(stderr, "FAIL: 1-bit tampered witness was not struck by SHA-256 Merkle check!\n");
            rc = 1;
        }
    }

    free(r_ctx); free(r_rt); free(r_rec);
    free(h_ctx); free(h_rt); free(h_rec);
    free(s1_ctx); free(s1_rt); free(s1_rec);
    free(s2_ctx); free(s2_rt); free(s2_rec);
    ir7_hasher_close(&hasher);
    return rc;
}

/* Fast standalone GPU + #authority 100-trial check when run without external model files. */
static int run_standalone_gpu_selftest(const char *pq_metal_path, const char *pq_cu_path) {
    Ir7GpuHasher hasher;
    if (ir7_hasher_open(&hasher, pq_metal_path, pq_cu_path) != 0) {
        printf("SKIP: no Metal or CUDA GPU available for ir7_pylon_audit_test\n");
        return 0;
    }

    const int vocab = 2048, prompt_toks = 128, comp_toks = 32;
    size_t stream_b = (size_t)IR7_TRIALS * (size_t)comp_toks * IR7_REC_BYTES;
    uint8_t *ctxs = (uint8_t *)malloc(IR7_TRIALS * 32u);
    uint8_t *h_roots = (uint8_t *)malloc(IR7_TRIALS * 32u);
    uint8_t *s_roots = (uint8_t *)malloc(IR7_TRIALS * 32u);
    uint8_t *r_recs = (uint8_t *)malloc(stream_b);
    uint8_t *h_recs = (uint8_t *)malloc(stream_b);
    uint8_t *s_recs = (uint8_t *)malloc(stream_b);
    float logits_r[2048], logits_h[2048], logits_s[2048];

    for (int tr = 0; tr < IR7_TRIALS; tr++) {
        uint8_t *rr = r_recs + (size_t)tr * (size_t)comp_toks * IR7_REC_BYTES;
        uint8_t *hr = h_recs + (size_t)tr * (size_t)comp_toks * IR7_REC_BYTES;
        uint8_t *sr = s_recs + (size_t)tr * (size_t)comp_toks * IR7_REC_BYTES;
        for (int s = 0; s < comp_toks; s++) {
            int fav = (tr * 37 + s * 13) % vocab;
            for (int v = 0; v < vocab; v++) {
                float base = 2.2f * sinf((float)(tr * 19 + s * 7 + v * 3) * 0.037f) + ((v == fav) ? 3.0f : 0.0f);
                logits_r[v] = base;
                logits_h[v] = base + 0.0015f * cosf((float)(v * 5 + s) * 0.11f);
                logits_s[v] = 0.70f * roundf(base * 2.0f) * 0.5f + 0.65f * sinf((float)(v * 17 + tr) * 0.09f);
            }
            extract_top128_rec768(logits_r, vocab, rr + (size_t)s * IR7_REC_BYTES);
            extract_top128_rec768(logits_h, vocab, hr + (size_t)s * IR7_REC_BYTES);
            extract_top128_rec768(logits_s, vocab, sr + (size_t)s * IR7_REC_BYTES);
        }
        make_job_ctx32(tr, ctxs + (size_t)tr * 32u);
        if (ir7_hasher_commit(&hasher, comp_toks, (uint32_t)prompt_toks, ctxs + (size_t)tr * 32u, hr, h_roots + (size_t)tr * 32u, NULL) != 0 ||
            ir7_hasher_commit(&hasher, comp_toks, (uint32_t)prompt_toks, ctxs + (size_t)tr * 32u, sr, s_roots + (size_t)tr * 32u, NULL) != 0) {
            return 1;
        }
    }

    Ir7WitnessHeader hdr = { IR7_WBIN_MAGIC_INIT, IR7_TRIALS, (uint32_t)prompt_toks, (uint32_t)comp_toks, (uint32_t)vocab, (uint32_t)prompt_toks, 0 };
    coax_t_PaPolicy pol = { 1, vocab, 8, 32, pa_limits_exact_cross_backend() };
    printf("=== Standalone GPU + #authority Pylon Top-128 Selftest (%s) ===\n", hasher.dev_name);
    int rc = 0;
    if (evaluate_provider_stream("Honest Cross-Backend Selftest", &pol, &hasher, &hdr, r_recs, ctxs, h_roots, h_recs, 0) != 0) rc = 1;
    if (evaluate_provider_stream("Quantized Substitute Selftest", &pol, &hasher, &hdr, r_recs, ctxs, s_roots, s_recs, 1) != 0) rc = 1;

    free(ctxs); free(h_roots); free(s_roots); free(r_recs); free(h_recs); free(s_recs);
    ir7_hasher_close(&hasher);
    if (rc == 0) printf("IR7_PYLON_AUDIT_SELFTEST_PASS\n");
    return rc;
}
#endif /* !IR7_DUMP_ONLY */

int main(int argc, char **argv) {
#ifdef IR7_WITH_DEEPSEEK
    if (argc >= 6 && strcmp(argv[1], "--dump-ds5") == 0) {
        return run_dump_ds5(argv[2], argv[3], argv[4], argv[5], (argc >= 7) ? argv[6] : "");
    }
#endif
#ifdef IR7_WITH_QWEN4
    if (argc >= 5 && strcmp(argv[1], "--dump-qwen4") == 0) {
        return run_dump_qwen4(argv[2], argv[3], argv[4]);
    }
#endif
#ifdef IR7_WITH_LLAMA
    if (argc >= 6 && strcmp(argv[1], "--dump-qwen35") == 0) {
        return run_dump_qwen35(argv[2], argv[3], argv[4], argv[5]);
    }
#endif
#ifndef IR7_DUMP_ONLY
    if (argc >= 6 && strcmp(argv[1], "--commit-wbin") == 0) {
        return run_commit_wbin(argv[2], argv[3], argv[4], argv[5]);
    }
    if (argc >= 8 && strcmp(argv[1], "--verify-audit") == 0) {
        return run_verify_audit(argv[2], argv[3], argv[4], argv[5], argv[6], argv[7], (argc >= 9) ? argv[8] : "");
    }
    if (argc == 3) {
        return run_standalone_gpu_selftest(argv[1], argv[2]);
    }
#endif
    (void)slurp_file;
    (void)wall_ms;
    fprintf(stderr, "Usage:\n"
                    "  %s <pq-kernels.metal> <pq-kernels.cu>\n"
                    "  %s --commit-wbin <pq.metal> <pq.cu> <in.wbin> <out.wbin>\n"
                    "  %s --verify-audit <exact|q4k> <pq.metal> <pq.cu> <ref.wbin> <honest.wbin> <sub1.wbin> [sub2.wbin]\n",
            argv[0], argv[0], argv[0]);
    return 2;
}
