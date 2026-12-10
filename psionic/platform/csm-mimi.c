/* Firm reason: 5 (C11 native Apple Metal runtime for Kyutai Mimi 24 kHz 32-RVQ streaming codec). */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#endif
#define _POSIX_C_SOURCE 200809L

#include "csm-internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MIMI_D           512
#define MIMI_INTER       2048
#define MIMI_TF_L        8
#define MIMI_TF_H        8
#define MIMI_TF_HD       64
#define MIMI_WIN         250
#define MIMI_CB_DIM      256
#define MIMI_CB_SIZE     2048
#define MIMI_NUM_ACO     31
#define MIMI_MAX_CHUNK_F 64     /* max 12.5 Hz frames per streaming decode step */
#define MIMI_MAX_KV      4096   /* max 25 Hz transformer tokens (= 163 seconds) */

typedef struct {
    size_t off;
    int64_t elems;
} MimiSlice;

typedef struct {
    MimiSlice ln1_w, ln1_b;
    MimiSlice q_w, k_w, v_w, o_w;
    MimiSlice attn_scale;
    MimiSlice ln2_w, ln2_b;
    MimiSlice fc1_w, fc2_w;
    MimiSlice mlp_scale;
} MimiTfLayer;

typedef struct {
    MimiSlice w, b;
    int has_bias;
    int in_ch, out_ch, k, stride;
} MimiConvW;

typedef struct {
    MimiConvW c1; /* k=3, ch -> ch/2 */
    MimiConvW c3; /* k=1, ch/2 -> ch */
} MimiResW;

/* Streaming state for one causal Conv1d (stores last k-1 frames) */
typedef struct {
    PmBuffer buf;
    int ch, ctx_len;
} MimiConvCtx;

/* Streaming state for one causal ConvTranspose1d (stores last 1 frame) */
typedef struct {
    PmBuffer buf;
    int ch;
} MimiDeconvPrev;

struct CsmMimi {
    const CsmKernels *k;
    PmBuffer w_buf;
    size_t weight_bytes;

    /* Codebooks on CPU for fast RVQ lookup + Accelerate AMX encoding */
    float *sem_embed;         /* [2048, 256] */
    float *sem_norm2;         /* [2048] */
    float *sem_in_proj;       /* [256, 512] */
    float *sem_out_proj;      /* [512, 256] */

    float *aco_embed[MIMI_NUM_ACO];  /* each [2048, 256] */
    float *aco_norm2[MIMI_NUM_ACO];  /* each [2048] */
    float *aco_in_proj;       /* [256, 512] */
    float *aco_out_proj;      /* [512, 256] */

    /* Decoder weights on Metal */
    MimiConvW upsample;
    MimiTfLayer dec_tf[MIMI_TF_L];
    MimiConvW dec_l0;
    MimiConvW dec_up[4];      /* layers 2, 5, 8, 11 (strides 8, 6, 5, 4) */
    MimiResW  dec_res[4];     /* layers 3, 6, 9, 12 */
    MimiConvW dec_l14;

    /* Encoder weights on Metal */
    MimiConvW enc_l0;
    MimiResW  enc_res[4];     /* layers 1, 4, 7, 10 */
    MimiConvW enc_dn[4];      /* layers 3, 6, 9, 12 (strides 4, 5, 6, 8) */
    MimiConvW enc_l14;
    MimiTfLayer enc_tf[MIMI_TF_L];
    MimiConvW downsample;

    /* Persistent streaming decoder state on Metal */
    int dec_tf_pos;
    PmBuffer dec_k_cache[MIMI_TF_L];
    PmBuffer dec_v_cache[MIMI_TF_L];
    MimiDeconvPrev prev_upsample;
    MimiDeconvPrev prev_dec_up[4];
    MimiConvCtx ctx_dec_l0;
    MimiConvCtx ctx_dec_res[4];
    MimiConvCtx ctx_dec_l14;

    /* Reusable streaming decoder scratch buffers (sized for MIMI_MAX_CHUNK_F = 64) */
    PmBuffer d_lat;     /* [512, 64] */
    PmBuffer d_up;      /* [512, 128] */
    PmBuffer d_tfa;     /* [128, 512] */
    PmBuffer d_tfb;     /* [128, 512] */
    PmBuffer d_q, d_k, d_v, d_attn; /* [128, 512] */
    PmBuffer d_ff;      /* [128, 2048] */
    PmBuffer d_s0;      /* up to [64, 64 * 1920] = 7.86M floats (~31 MB) */
    PmBuffer d_s1;      /* ping-pong SeaNet buffer (~31 MB) */
    PmBuffer d_s2;      /* residual branch buffer (~31 MB) */
    PmBuffer d_zero;    /* [2048] zeros */
};

static int upload_st_f32(const CsmStFile *sf, const char *name, uint8_t *base, size_t *cur, MimiSlice *out, char *err, size_t errcap) {
    const CsmStTensor *t = csm_st_find(sf, name);
    if (!t) { csm_set_err(err, errcap, "mimi missing tensor: %s", name); return -1; }
    size_t elems = 1;
    for (int i = 0; i < t->ndim; i++) elems *= (size_t)t->shape[i];
    size_t al = (*cur + 255u) & ~(size_t)255u;
    if (csm_st_read_f32(sf, t, (float *)(base + al), elems) != 0) {
        csm_set_err(err, errcap, "mimi failed reading tensor: %s", name);
        return -1;
    }
    out->off = al;
    out->elems = (int64_t)elems;
    *cur = al + elems * sizeof(float);
    return 0;
}

static int load_conv(const CsmStFile *sf, const char *prefix, int has_bias, int in_ch, int out_ch, int k, int stride,
                     uint8_t *base, size_t *cur, MimiConvW *cw, char *err, size_t errcap) {
    char nm[192];
    cw->has_bias = has_bias;
    cw->in_ch = in_ch;
    cw->out_ch = out_ch;
    cw->k = k;
    cw->stride = stride;
    snprintf(nm, sizeof(nm), "%s.conv.weight", prefix);
    if (upload_st_f32(sf, nm, base, cur, &cw->w, err, errcap) != 0) return -1;
    if (has_bias) {
        snprintf(nm, sizeof(nm), "%s.conv.bias", prefix);
        if (upload_st_f32(sf, nm, base, cur, &cw->b, err, errcap) != 0) return -1;
    }
    return 0;
}

static int load_res(const CsmStFile *sf, const char *prefix, int ch, uint8_t *base, size_t *cur, MimiResW *rw, char *err, size_t errcap) {
    char p1[192], p3[192];
    snprintf(p1, sizeof(p1), "%s.block.1", prefix);
    snprintf(p3, sizeof(p3), "%s.block.3", prefix);
    if (load_conv(sf, p1, 1, ch, ch / 2, 3, 1, base, cur, &rw->c1, err, errcap) != 0) return -1;
    if (load_conv(sf, p3, 1, ch / 2, ch, 1, 1, base, cur, &rw->c3, err, errcap) != 0) return -1;
    return 0;
}

static int load_tf(const CsmStFile *sf, const char *prefix, uint8_t *base, size_t *cur, MimiTfLayer layers[MIMI_TF_L], char *err, size_t errcap) {
    char nm[192];
    for (int l = 0; l < MIMI_TF_L; l++) {
        MimiTfLayer *tl = &layers[l];
        snprintf(nm, sizeof(nm), "%s.layers.%d.input_layernorm.weight", prefix, l);
        if (upload_st_f32(sf, nm, base, cur, &tl->ln1_w, err, errcap) != 0) return -1;
        snprintf(nm, sizeof(nm), "%s.layers.%d.input_layernorm.bias", prefix, l);
        if (upload_st_f32(sf, nm, base, cur, &tl->ln1_b, err, errcap) != 0) return -1;
        snprintf(nm, sizeof(nm), "%s.layers.%d.self_attn.q_proj.weight", prefix, l);
        if (upload_st_f32(sf, nm, base, cur, &tl->q_w, err, errcap) != 0) return -1;
        snprintf(nm, sizeof(nm), "%s.layers.%d.self_attn.k_proj.weight", prefix, l);
        if (upload_st_f32(sf, nm, base, cur, &tl->k_w, err, errcap) != 0) return -1;
        snprintf(nm, sizeof(nm), "%s.layers.%d.self_attn.v_proj.weight", prefix, l);
        if (upload_st_f32(sf, nm, base, cur, &tl->v_w, err, errcap) != 0) return -1;
        snprintf(nm, sizeof(nm), "%s.layers.%d.self_attn.o_proj.weight", prefix, l);
        if (upload_st_f32(sf, nm, base, cur, &tl->o_w, err, errcap) != 0) return -1;
        snprintf(nm, sizeof(nm), "%s.layers.%d.self_attn_layer_scale.scale", prefix, l);
        if (upload_st_f32(sf, nm, base, cur, &tl->attn_scale, err, errcap) != 0) return -1;
        snprintf(nm, sizeof(nm), "%s.layers.%d.post_attention_layernorm.weight", prefix, l);
        if (upload_st_f32(sf, nm, base, cur, &tl->ln2_w, err, errcap) != 0) return -1;
        snprintf(nm, sizeof(nm), "%s.layers.%d.post_attention_layernorm.bias", prefix, l);
        if (upload_st_f32(sf, nm, base, cur, &tl->ln2_b, err, errcap) != 0) return -1;
        snprintf(nm, sizeof(nm), "%s.layers.%d.mlp.fc1.weight", prefix, l);
        if (upload_st_f32(sf, nm, base, cur, &tl->fc1_w, err, errcap) != 0) return -1;
        snprintf(nm, sizeof(nm), "%s.layers.%d.mlp.fc2.weight", prefix, l);
        if (upload_st_f32(sf, nm, base, cur, &tl->fc2_w, err, errcap) != 0) return -1;
        snprintf(nm, sizeof(nm), "%s.layers.%d.mlp_layer_scale.scale", prefix, l);
        if (upload_st_f32(sf, nm, base, cur, &tl->mlp_scale, err, errcap) != 0) return -1;
    }
    return 0;
}

static int load_codebook(const CsmStFile *sf, const char *prefix, float **out_emb, float **out_n2, char *err, size_t errcap) {
    char nm_sum[192], nm_use[192];
    snprintf(nm_sum, sizeof(nm_sum), "%s.codebook.embed_sum", prefix);
    snprintf(nm_use, sizeof(nm_use), "%s.codebook.cluster_usage", prefix);
    const CsmStTensor *ts = csm_st_find(sf, nm_sum);
    const CsmStTensor *tu = csm_st_find(sf, nm_use);
    if (!ts || !tu) { csm_set_err(err, errcap, "mimi missing codebook %s", prefix); return -1; }
    float *emb = (float *)malloc(MIMI_CB_SIZE * MIMI_CB_DIM * sizeof(float));
    float *use = (float *)malloc(MIMI_CB_SIZE * sizeof(float));
    float *n2 = (float *)malloc(MIMI_CB_SIZE * sizeof(float));
    if (!emb || !use || !n2) { free(emb); free(use); free(n2); return -1; }
    csm_st_read_f32(sf, ts, emb, MIMI_CB_SIZE * MIMI_CB_DIM);
    csm_st_read_f32(sf, tu, use, MIMI_CB_SIZE);
    for (int i = 0; i < MIMI_CB_SIZE; i++) {
        float denom = use[i] > 1e-5f ? use[i] : 1e-5f;
        float inv = 1.0f / denom;
        float s2 = 0.0f;
        float *row = emb + i * MIMI_CB_DIM;
        for (int d = 0; d < MIMI_CB_DIM; d++) {
            row[d] *= inv;
            s2 += row[d] * row[d];
        }
        n2[i] = s2;
    }
    free(use);
    *out_emb = emb;
    *out_n2 = n2;
    return 0;
}

static int alloc_conv_ctx(MimiConvCtx *ctx, int ch, int ctx_len) {
    ctx->ch = ch;
    ctx->ctx_len = ctx_len;
    size_t sz = (size_t)ch * (size_t)(ctx_len > 0 ? ctx_len : 1) * sizeof(float);
    return pm_alloc(sz, &ctx->buf) == PM_OK ? 0 : -1;
}

static int alloc_deconv_prev(MimiDeconvPrev *p, int ch) {
    p->ch = ch;
    return pm_alloc((size_t)ch * sizeof(float), &p->buf) == PM_OK ? 0 : -1;
}

CsmMimi *csm_mimi_load(
    const char *mimi_dir,
    const CsmKernels *k,
    size_t *out_weight_bytes,
    char *err,
    size_t errcap
) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/model.safetensors", mimi_dir);
    CsmStFile sf;
    if (csm_st_open(&sf, path, err, errcap) != 0) return NULL;

    CsmMimi *m = (CsmMimi *)calloc(1, sizeof(CsmMimi));
    if (!m) { csm_st_close(&sf); return NULL; }
    m->k = k;

    /* Load RVQ codebooks and input/output projections to CPU */
    if (load_codebook(&sf, "quantizer.semantic_residual_vector_quantizer.layers.0", &m->sem_embed, &m->sem_norm2, err, errcap) != 0) goto fail;
    m->sem_in_proj  = (float *)malloc(MIMI_CB_DIM * MIMI_D * sizeof(float));
    m->sem_out_proj = (float *)malloc(MIMI_D * MIMI_CB_DIM * sizeof(float));
    m->aco_in_proj  = (float *)malloc(MIMI_CB_DIM * MIMI_D * sizeof(float));
    m->aco_out_proj = (float *)malloc(MIMI_D * MIMI_CB_DIM * sizeof(float));
    if (!m->sem_in_proj || !m->sem_out_proj || !m->aco_in_proj || !m->aco_out_proj) goto fail;
    if (csm_st_read_f32(&sf, csm_st_find(&sf, "quantizer.semantic_residual_vector_quantizer.input_proj.weight"), m->sem_in_proj, MIMI_CB_DIM * MIMI_D) != 0 ||
        csm_st_read_f32(&sf, csm_st_find(&sf, "quantizer.semantic_residual_vector_quantizer.output_proj.weight"), m->sem_out_proj, MIMI_D * MIMI_CB_DIM) != 0 ||
        csm_st_read_f32(&sf, csm_st_find(&sf, "quantizer.acoustic_residual_vector_quantizer.input_proj.weight"), m->aco_in_proj, MIMI_CB_DIM * MIMI_D) != 0 ||
        csm_st_read_f32(&sf, csm_st_find(&sf, "quantizer.acoustic_residual_vector_quantizer.output_proj.weight"), m->aco_out_proj, MIMI_D * MIMI_CB_DIM) != 0) {
        csm_set_err(err, errcap, "mimi missing quantizer projections");
        goto fail;
    }
    for (int i = 0; i < MIMI_NUM_ACO; i++) {
        char pfx[192];
        snprintf(pfx, sizeof(pfx), "quantizer.acoustic_residual_vector_quantizer.layers.%d", i);
        if (load_codebook(&sf, pfx, &m->aco_embed[i], &m->aco_norm2[i], err, errcap) != 0) goto fail;
    }

    /* Allocate Metal weight buffer (~330 MB covers all encoder+decoder convs & transformers) */
    size_t w_cap = 350u * 1024u * 1024u;
    if (pm_alloc(w_cap, &m->w_buf) != PM_OK) {
        csm_set_err(err, errcap, "Metal alloc failed for Mimi weights");
        goto fail;
    }
    uint8_t *base = (uint8_t *)pm_contents(m->w_buf);
    size_t cur = 0;

    /* Decoder weights */
    if (load_conv(&sf, "upsample", 0, 512, 512, 4, 2, base, &cur, &m->upsample, err, errcap) != 0) goto fail;
    if (load_tf(&sf, "decoder_transformer", base, &cur, m->dec_tf, err, errcap) != 0) goto fail;
    if (load_conv(&sf, "decoder.layers.0", 1, 512, 1024, 7, 1, base, &cur, &m->dec_l0, err, errcap) != 0) goto fail;
    if (load_conv(&sf, "decoder.layers.2", 1, 1024, 512, 16, 8, base, &cur, &m->dec_up[0], err, errcap) != 0) goto fail;
    if (load_res(&sf,  "decoder.layers.3", 512, base, &cur, &m->dec_res[0], err, errcap) != 0) goto fail;
    if (load_conv(&sf, "decoder.layers.5", 1, 512, 256, 12, 6, base, &cur, &m->dec_up[1], err, errcap) != 0) goto fail;
    if (load_res(&sf,  "decoder.layers.6", 256, base, &cur, &m->dec_res[1], err, errcap) != 0) goto fail;
    if (load_conv(&sf, "decoder.layers.8", 1, 256, 128, 10, 5, base, &cur, &m->dec_up[2], err, errcap) != 0) goto fail;
    if (load_res(&sf,  "decoder.layers.9", 128, base, &cur, &m->dec_res[2], err, errcap) != 0) goto fail;
    if (load_conv(&sf, "decoder.layers.11", 1, 128, 64, 8, 4, base, &cur, &m->dec_up[3], err, errcap) != 0) goto fail;
    if (load_res(&sf,  "decoder.layers.12", 64, base, &cur, &m->dec_res[3], err, errcap) != 0) goto fail;
    if (load_conv(&sf, "decoder.layers.14", 1, 64, 1, 3, 1, base, &cur, &m->dec_l14, err, errcap) != 0) goto fail;

    /* Encoder weights */
    if (load_conv(&sf, "encoder.layers.0", 1, 1, 64, 7, 1, base, &cur, &m->enc_l0, err, errcap) != 0) goto fail;
    if (load_res(&sf,  "encoder.layers.1", 64, base, &cur, &m->enc_res[0], err, errcap) != 0) goto fail;
    if (load_conv(&sf, "encoder.layers.3", 1, 64, 128, 8, 4, base, &cur, &m->enc_dn[0], err, errcap) != 0) goto fail;
    if (load_res(&sf,  "encoder.layers.4", 128, base, &cur, &m->enc_res[1], err, errcap) != 0) goto fail;
    if (load_conv(&sf, "encoder.layers.6", 1, 128, 256, 10, 5, base, &cur, &m->enc_dn[1], err, errcap) != 0) goto fail;
    if (load_res(&sf,  "encoder.layers.7", 256, base, &cur, &m->enc_res[2], err, errcap) != 0) goto fail;
    if (load_conv(&sf, "encoder.layers.9", 1, 256, 512, 12, 6, base, &cur, &m->enc_dn[2], err, errcap) != 0) goto fail;
    if (load_res(&sf,  "encoder.layers.10", 512, base, &cur, &m->enc_res[3], err, errcap) != 0) goto fail;
    if (load_conv(&sf, "encoder.layers.12", 1, 512, 1024, 16, 8, base, &cur, &m->enc_dn[3], err, errcap) != 0) goto fail;
    if (load_conv(&sf, "encoder.layers.14", 1, 1024, 512, 3, 1, base, &cur, &m->enc_l14, err, errcap) != 0) goto fail;
    if (load_tf(&sf, "encoder_transformer", base, &cur, m->enc_tf, err, errcap) != 0) goto fail;
    if (load_conv(&sf, "downsample", 0, 512, 512, 4, 2, base, &cur, &m->downsample, err, errcap) != 0) goto fail;

    pm_mark_readonly(m->w_buf);
    m->weight_bytes = cur + (size_t)(1 + MIMI_NUM_ACO) * MIMI_CB_SIZE * MIMI_CB_DIM * sizeof(float);
    csm_st_close(&sf);

    /* Allocate streaming decoder KV caches + conv state + scratch */
    for (int l = 0; l < MIMI_TF_L; l++) {
        if (pm_alloc(MIMI_MAX_KV * MIMI_D * sizeof(float), &m->dec_k_cache[l]) != PM_OK ||
            pm_alloc(MIMI_MAX_KV * MIMI_D * sizeof(float), &m->dec_v_cache[l]) != PM_OK) goto fail_no_st;
    }
    if (alloc_deconv_prev(&m->prev_upsample, 512) != 0 ||
        alloc_deconv_prev(&m->prev_dec_up[0], 1024) != 0 ||
        alloc_deconv_prev(&m->prev_dec_up[1], 512) != 0 ||
        alloc_deconv_prev(&m->prev_dec_up[2], 256) != 0 ||
        alloc_deconv_prev(&m->prev_dec_up[3], 128) != 0 ||
        alloc_conv_ctx(&m->ctx_dec_l0, 512, 6) != 0 ||
        alloc_conv_ctx(&m->ctx_dec_res[0], 512, 2) != 0 ||
        alloc_conv_ctx(&m->ctx_dec_res[1], 256, 2) != 0 ||
        alloc_conv_ctx(&m->ctx_dec_res[2], 128, 2) != 0 ||
        alloc_conv_ctx(&m->ctx_dec_res[3], 64, 2) != 0 ||
        alloc_conv_ctx(&m->ctx_dec_l14, 64, 2) != 0) goto fail_no_st;

    size_t tf_tok = MIMI_MAX_CHUNK_F * 2;
    size_t seanet_max = (size_t)64 * (size_t)MIMI_MAX_CHUNK_F * 1920u; /* max [64, 1920*F] */
    if (pm_alloc(MIMI_D * MIMI_MAX_CHUNK_F * sizeof(float), &m->d_lat) != PM_OK ||
        pm_alloc(MIMI_D * tf_tok * sizeof(float), &m->d_up) != PM_OK ||
        pm_alloc(tf_tok * MIMI_D * sizeof(float), &m->d_tfa) != PM_OK ||
        pm_alloc(tf_tok * MIMI_D * sizeof(float), &m->d_tfb) != PM_OK ||
        pm_alloc(tf_tok * MIMI_D * sizeof(float), &m->d_q) != PM_OK ||
        pm_alloc(tf_tok * MIMI_D * sizeof(float), &m->d_k) != PM_OK ||
        pm_alloc(tf_tok * MIMI_D * sizeof(float), &m->d_v) != PM_OK ||
        pm_alloc(tf_tok * MIMI_D * sizeof(float), &m->d_attn) != PM_OK ||
        pm_alloc(tf_tok * MIMI_INTER * sizeof(float), &m->d_ff) != PM_OK ||
        pm_alloc(seanet_max * sizeof(float), &m->d_s0) != PM_OK ||
        pm_alloc(seanet_max * sizeof(float), &m->d_s1) != PM_OK ||
        pm_alloc(seanet_max * sizeof(float), &m->d_s2) != PM_OK ||
        pm_alloc(MIMI_INTER * sizeof(float), &m->d_zero) != PM_OK) {
        csm_set_err(err, errcap, "Metal scratch alloc failed for Mimi");
        goto fail_no_st;
    }

    csm_mimi_stream_reset(m);
    if (out_weight_bytes) *out_weight_bytes = m->weight_bytes;
    return m;

fail:
    csm_st_close(&sf);
fail_no_st:
    csm_mimi_free(m);
    return NULL;
}

void csm_mimi_free(CsmMimi *m) {
    if (!m) return;
    free(m->sem_embed); free(m->sem_norm2);
    free(m->sem_in_proj); free(m->sem_out_proj);
    free(m->aco_in_proj); free(m->aco_out_proj);
    for (int i = 0; i < MIMI_NUM_ACO; i++) { free(m->aco_embed[i]); free(m->aco_norm2[i]); }
    if (m->w_buf) pm_free(m->w_buf);
    for (int l = 0; l < MIMI_TF_L; l++) {
        if (m->dec_k_cache[l]) pm_free(m->dec_k_cache[l]);
        if (m->dec_v_cache[l]) pm_free(m->dec_v_cache[l]);
    }
    if (m->prev_upsample.buf) pm_free(m->prev_upsample.buf);
    for (int i = 0; i < 4; i++) {
        if (m->prev_dec_up[i].buf) pm_free(m->prev_dec_up[i].buf);
        if (m->ctx_dec_res[i].buf) pm_free(m->ctx_dec_res[i].buf);
    }
    if (m->ctx_dec_l0.buf) pm_free(m->ctx_dec_l0.buf);
    if (m->ctx_dec_l14.buf) pm_free(m->ctx_dec_l14.buf);
    if (m->d_lat) pm_free(m->d_lat);
    if (m->d_up) pm_free(m->d_up);
    if (m->d_tfa) pm_free(m->d_tfa);
    if (m->d_tfb) pm_free(m->d_tfb);
    if (m->d_q) pm_free(m->d_q);
    if (m->d_k) pm_free(m->d_k);
    if (m->d_v) pm_free(m->d_v);
    if (m->d_attn) pm_free(m->d_attn);
    if (m->d_ff) pm_free(m->d_ff);
    if (m->d_s0) pm_free(m->d_s0);
    if (m->d_s1) pm_free(m->d_s1);
    if (m->d_s2) pm_free(m->d_s2);
    if (m->d_zero) pm_free(m->d_zero);
    free(m);
}

void csm_mimi_stream_reset(CsmMimi *m) {
    if (!m) return;
    m->dec_tf_pos = 0;
    memset(pm_contents(m->prev_upsample.buf), 0, (size_t)m->prev_upsample.ch * sizeof(float));
    for (int i = 0; i < 4; i++) {
        memset(pm_contents(m->prev_dec_up[i].buf), 0, (size_t)m->prev_dec_up[i].ch * sizeof(float));
        memset(pm_contents(m->ctx_dec_res[i].buf), 0, (size_t)m->ctx_dec_res[i].ch * (size_t)m->ctx_dec_res[i].ctx_len * sizeof(float));
    }
    memset(pm_contents(m->ctx_dec_l0.buf), 0, (size_t)m->ctx_dec_l0.ch * (size_t)m->ctx_dec_l0.ctx_len * sizeof(float));
    memset(pm_contents(m->ctx_dec_l14.buf), 0, (size_t)m->ctx_dec_l14.ch * (size_t)m->ctx_dec_l14.ctx_len * sizeof(float));
}

/* Helper to encode one 8-layer Mimi transformer (encoder or decoder) on Metal */
static void encode_mimi_tf(
    PmBatch batch,
    const CsmKernels *k,
    PmBuffer w_buf,
    PmBuffer b_zero,
    const MimiTfLayer layers[MIMI_TF_L],
    int n_tok,
    int pos_offset,
    PmBuffer b_x,
    PmBuffer b_norm,
    PmBuffer b_q,
    PmBuffer b_k,
    PmBuffer b_v,
    PmBuffer b_attn,
    PmBuffer b_ff,
    PmBuffer k_caches[MIMI_TF_L],
    PmBuffer v_caches[MIMI_TF_L]
) {
    int t_tiles = (n_tok + 63) / 64;
    int d_tiles = (MIMI_D + 31) / 32;
    int f_tiles = (MIMI_INTER + 31) / 32;
    int64_t kv_cap = (int64_t)MIMI_MAX_KV * MIMI_D;

    for (int l = 0; l < MIMI_TF_L; l++) {
        const MimiTfLayer *tl = &layers[l];
        /* LN1 */
        {
            PmArg a[] = {
                csm_arg_int(n_tok), csm_arg_int(MIMI_D), csm_arg_f32(1e-5f),
                csm_arg_view(b_x, 0, (int64_t)n_tok * MIMI_D),
                csm_arg_view(w_buf, (int64_t)tl->ln1_w.off, tl->ln1_w.elems),
                csm_arg_view(w_buf, (int64_t)tl->ln1_b.off, tl->ln1_b.elems),
                csm_arg_view(b_norm, 0, (int64_t)n_tok * MIMI_D)
            };
            pm_launch(batch, k->k_mimi_ln, n_tok, 128, 128, a, 7);
        }
        /* Q, K, V */
        {
            PmArg aq[] = {
                csm_arg_int(MIMI_D), csm_arg_int(MIMI_D), csm_arg_int(n_tok), csm_arg_int(0), csm_arg_int(0),
                csm_arg_view(w_buf, (int64_t)tl->q_w.off, tl->q_w.elems),
                csm_arg_view(b_zero, 0, MIMI_D),
                csm_arg_view(b_norm, 0, (int64_t)n_tok * MIMI_D),
                csm_arg_view(b_q, 0, (int64_t)n_tok * MIMI_D)
            };
            pm_launch(batch, k->k_mimi_gemm_f32, t_tiles * d_tiles, 128, 128, aq, 9);

            PmArg ak[] = {
                csm_arg_int(MIMI_D), csm_arg_int(MIMI_D), csm_arg_int(n_tok), csm_arg_int(0), csm_arg_int(0),
                csm_arg_view(w_buf, (int64_t)tl->k_w.off, tl->k_w.elems),
                csm_arg_view(b_zero, 0, MIMI_D),
                csm_arg_view(b_norm, 0, (int64_t)n_tok * MIMI_D),
                csm_arg_view(b_k, 0, (int64_t)n_tok * MIMI_D)
            };
            pm_launch(batch, k->k_mimi_gemm_f32, t_tiles * d_tiles, 128, 128, ak, 9);

            PmArg av[] = {
                csm_arg_int(MIMI_D), csm_arg_int(MIMI_D), csm_arg_int(n_tok), csm_arg_int(0), csm_arg_int(0),
                csm_arg_view(w_buf, (int64_t)tl->v_w.off, tl->v_w.elems),
                csm_arg_view(b_zero, 0, MIMI_D),
                csm_arg_view(b_norm, 0, (int64_t)n_tok * MIMI_D),
                csm_arg_view(b_v, 0, (int64_t)n_tok * MIMI_D)
            };
            pm_launch(batch, k->k_mimi_gemm_f32, t_tiles * d_tiles, 128, 128, av, 9);
        }
        /* Split-half RoPE on Q & K */
        {
            PmArg rq[] = {
                csm_arg_int(MIMI_TF_H), csm_arg_int(MIMI_TF_HD), csm_arg_int(pos_offset), csm_arg_f32(10000.0f),
                csm_arg_view(b_q, 0, (int64_t)n_tok * MIMI_D)
            };
            pm_launch(batch, k->k_mimi_rope_half, n_tok * MIMI_TF_H, 1, 128, rq, 5);
            PmArg rk[] = {
                csm_arg_int(MIMI_TF_H), csm_arg_int(MIMI_TF_HD), csm_arg_int(pos_offset), csm_arg_f32(10000.0f),
                csm_arg_view(b_k, 0, (int64_t)n_tok * MIMI_D)
            };
            pm_launch(batch, k->k_mimi_rope_half, n_tok * MIMI_TF_H, 1, 128, rk, 5);
        }
        /* Store K, V into cache */
        {
            PmArg sk[] = {
                csm_arg_int(pos_offset), csm_arg_int(MIMI_D),
                csm_arg_view(b_k, 0, (int64_t)n_tok * MIMI_D),
                csm_arg_view(b_v, 0, (int64_t)n_tok * MIMI_D),
                csm_arg_view(k_caches[l], 0, kv_cap),
                csm_arg_view(v_caches[l], 0, kv_cap)
            };
            pm_launch(batch, k->k_kv_store, n_tok * MIMI_D, 1, 128, sk, 6);
        }
        /* Causal sliding-window attention (window=250) */
        {
            PmArg aa[] = {
                csm_arg_int(n_tok), csm_arg_int(pos_offset), csm_arg_int(MIMI_WIN),
                csm_arg_int(MIMI_TF_H), csm_arg_int(MIMI_TF_HD),
                csm_arg_view(b_q, 0, (int64_t)n_tok * MIMI_D),
                csm_arg_view(k_caches[l], 0, kv_cap),
                csm_arg_view(v_caches[l], 0, kv_cap),
                csm_arg_view(b_attn, 0, (int64_t)n_tok * MIMI_D)
            };
            pm_launch(batch, k->k_mimi_attn_window, MIMI_TF_H * n_tok, 1, 128, aa, 9);
        }
        /* O proj -> b_norm, then LayerScale residual add into b_x */
        {
            PmArg ao[] = {
                csm_arg_int(MIMI_D), csm_arg_int(MIMI_D), csm_arg_int(n_tok), csm_arg_int(0), csm_arg_int(0),
                csm_arg_view(w_buf, (int64_t)tl->o_w.off, tl->o_w.elems),
                csm_arg_view(b_zero, 0, MIMI_D),
                csm_arg_view(b_attn, 0, (int64_t)n_tok * MIMI_D),
                csm_arg_view(b_norm, 0, (int64_t)n_tok * MIMI_D)
            };
            pm_launch(batch, k->k_mimi_gemm_f32, t_tiles * d_tiles, 128, 128, ao, 9);

            PmArg als[] = {
                csm_arg_int(MIMI_D),
                csm_arg_view(w_buf, (int64_t)tl->attn_scale.off, tl->attn_scale.elems),
                csm_arg_view(b_norm, 0, (int64_t)n_tok * MIMI_D),
                csm_arg_view(b_x, 0, (int64_t)n_tok * MIMI_D)
            };
            pm_launch(batch, k->k_mimi_layerscale_add, n_tok * MIMI_D, 1, 128, als, 4);
        }
        /* LN2 */
        {
            PmArg a[] = {
                csm_arg_int(n_tok), csm_arg_int(MIMI_D), csm_arg_f32(1e-5f),
                csm_arg_view(b_x, 0, (int64_t)n_tok * MIMI_D),
                csm_arg_view(w_buf, (int64_t)tl->ln2_w.off, tl->ln2_w.elems),
                csm_arg_view(w_buf, (int64_t)tl->ln2_b.off, tl->ln2_b.elems),
                csm_arg_view(b_norm, 0, (int64_t)n_tok * MIMI_D)
            };
            pm_launch(batch, k->k_mimi_ln, n_tok, 128, 128, a, 7);
        }
        /* FC1 -> GELU -> FC2 -> LayerScale add into b_x */
        {
            PmArg af1[] = {
                csm_arg_int(MIMI_INTER), csm_arg_int(MIMI_D), csm_arg_int(n_tok), csm_arg_int(0), csm_arg_int(0),
                csm_arg_view(w_buf, (int64_t)tl->fc1_w.off, tl->fc1_w.elems),
                csm_arg_view(b_zero, 0, MIMI_INTER),
                csm_arg_view(b_norm, 0, (int64_t)n_tok * MIMI_D),
                csm_arg_view(b_ff, 0, (int64_t)n_tok * MIMI_INTER)
            };
            pm_launch(batch, k->k_mimi_gemm_f32, t_tiles * f_tiles, 128, 128, af1, 9);

            PmArg ag[] = {
                csm_arg_view(b_ff, 0, (int64_t)n_tok * MIMI_INTER),
                csm_arg_view(b_ff, 0, (int64_t)n_tok * MIMI_INTER)
            };
            pm_launch(batch, k->k_mimi_gelu, n_tok * MIMI_INTER, 1, 128, ag, 2);

            PmArg af2[] = {
                csm_arg_int(MIMI_D), csm_arg_int(MIMI_INTER), csm_arg_int(n_tok), csm_arg_int(0), csm_arg_int(0),
                csm_arg_view(w_buf, (int64_t)tl->fc2_w.off, tl->fc2_w.elems),
                csm_arg_view(b_zero, 0, MIMI_D),
                csm_arg_view(b_ff, 0, (int64_t)n_tok * MIMI_INTER),
                csm_arg_view(b_norm, 0, (int64_t)n_tok * MIMI_D)
            };
            pm_launch(batch, k->k_mimi_gemm_f32, t_tiles * d_tiles, 128, 128, af2, 9);

            PmArg mls[] = {
                csm_arg_int(MIMI_D),
                csm_arg_view(w_buf, (int64_t)tl->mlp_scale.off, tl->mlp_scale.elems),
                csm_arg_view(b_norm, 0, (int64_t)n_tok * MIMI_D),
                csm_arg_view(b_x, 0, (int64_t)n_tok * MIMI_D)
            };
            pm_launch(batch, k->k_mimi_layerscale_add, n_tok * MIMI_D, 1, 128, mls, 4);
        }
    }
}

static void update_conv_ctx(MimiConvCtx *ctx, const float *x, int len) {
    if (ctx->ctx_len <= 0) return;
    float *c = (float *)pm_contents(ctx->buf);
    int L = ctx->ctx_len;
    for (int ch = 0; ch < ctx->ch; ch++) {
        float *dst = c + ch * L;
        const float *src = x + ch * len;
        if (len >= L) {
            memcpy(dst, src + (len - L), (size_t)L * sizeof(float));
        } else {
            memmove(dst, dst + len, (size_t)(L - len) * sizeof(float));
            memcpy(dst + (L - len), src, (size_t)len * sizeof(float));
        }
    }
}

static void update_deconv_prev(MimiDeconvPrev *p, const float *x, int len) {
    float *dst = (float *)pm_contents(p->buf);
    for (int ch = 0; ch < p->ch; ch++) {
        dst[ch] = x[ch * len + (len - 1)];
    }
}

/* Single streaming decode chunk (1..MIMI_MAX_CHUNK_F frames) -> `n_frames * 1920` samples */
static int mimi_decode_chunk(CsmMimi *m, const int32_t *codes, int n_frames, float *out_pcm, char *err, size_t errcap) {
    if (m->dec_tf_pos + n_frames * 2 > MIMI_MAX_KV) {
        csm_set_err(err, errcap, "Mimi streaming KV cache capacity exceeded");
        return -1;
    }
    /* 1. RVQ codebook lookup + semantic/acoustic output_proj -> d_lat [512, n_frames] */
    float *lat = (float *)pm_contents(m->d_lat);
    float sem_v[MIMI_CB_DIM];
    float aco_v[MIMI_CB_DIM];
    for (int t = 0; t < n_frames; t++) {
        int c0 = codes[t * 32 + 0];
        if (c0 < 0) c0 = 0;
        if (c0 >= MIMI_CB_SIZE) c0 = MIMI_CB_SIZE - 1;
        memcpy(sem_v, m->sem_embed + c0 * MIMI_CB_DIM, MIMI_CB_DIM * sizeof(float));
        memset(aco_v, 0, sizeof(aco_v));
        for (int q = 0; q < MIMI_NUM_ACO; q++) {
            int cq = codes[t * 32 + 1 + q];
            if (cq < 0) cq = 0;
            if (cq >= MIMI_CB_SIZE) cq = MIMI_CB_SIZE - 1;
            const float *e = m->aco_embed[q] + cq * MIMI_CB_DIM;
            for (int d = 0; d < MIMI_CB_DIM; d++) aco_v[d] += e[d];
        }
        for (int o = 0; o < MIMI_D; o++) {
            const float *ws = m->sem_out_proj + o * MIMI_CB_DIM;
            const float *wa = m->aco_out_proj + o * MIMI_CB_DIM;
            float s = 0.0f;
            for (int d = 0; d < MIMI_CB_DIM; d++) s += ws[d] * sem_v[d] + wa[d] * aco_v[d];
            lat[o * n_frames + t] = s;
        }
    }

    int tf_len = n_frames * 2;

    /* 2. Upsample (depthwise ConvTranspose1d s=2) + 8-layer Decoder Transformer + SeaNet layers.0 */
    PmBatch batch = NULL;
    if (pm_begin(&batch) != PM_OK) { csm_set_err(err, errcap, "mimi pm_begin failed"); return -1; }

    /* upsample: d_lat [512, F] -> d_up [512, 2F] */
    {
        PmArg a[] = {
            csm_arg_int(512), csm_arg_int(512), csm_arg_int(n_frames), csm_arg_int(2), csm_arg_int(512), csm_arg_int(0),
            csm_arg_view(m->prev_upsample.buf, 0, 512),
            csm_arg_view(m->d_lat, 0, (int64_t)512 * n_frames),
            csm_arg_view(m->w_buf, (int64_t)m->upsample.w.off, m->upsample.w.elems),
            csm_arg_view(m->d_zero, 0, 512),
            csm_arg_view(m->d_up, 0, (int64_t)512 * tf_len)
        };
        pm_launch(batch, m->k->k_mimi_conv_transpose1d_causal, 512 * tf_len, 1, 128, a, 11);
    }
    /* transpose d_up [512, 2F] -> d_tfa [2F, 512] */
    {
        PmArg a[] = {
            csm_arg_int(512), csm_arg_int(tf_len),
            csm_arg_view(m->d_up, 0, (int64_t)512 * tf_len),
            csm_arg_view(m->d_tfa, 0, (int64_t)tf_len * 512)
        };
        pm_launch(batch, m->k->k_mimi_transpose_2d, 512 * tf_len, 1, 128, a, 4);
    }
    encode_mimi_tf(batch, m->k, m->w_buf, m->d_zero, m->dec_tf, tf_len, m->dec_tf_pos,
                   m->d_tfa, m->d_tfb, m->d_q, m->d_k, m->d_v, m->d_attn, m->d_ff,
                   m->dec_k_cache, m->dec_v_cache);
    /* transpose d_tfa [2F, 512] -> d_up [512, 2F] */
    {
        PmArg a[] = {
            csm_arg_int(tf_len), csm_arg_int(512),
            csm_arg_view(m->d_tfa, 0, (int64_t)tf_len * 512),
            csm_arg_view(m->d_up, 0, (int64_t)512 * tf_len)
        };
        pm_launch(batch, m->k->k_mimi_transpose_2d, tf_len * 512, 1, 128, a, 4);
    }
    /* decoder.layers.0: d_up [512, 2F] -> d_s0 [1024, 2F], then ELU into d_s1 [1024, 2F] */
    {
        PmArg a[] = {
            csm_arg_int(512), csm_arg_int(1024), csm_arg_int(tf_len), csm_arg_int(tf_len), csm_arg_int(6),
            csm_arg_int(7), csm_arg_int(1), csm_arg_int(1), csm_arg_int(0),
            csm_arg_view(m->ctx_dec_l0.buf, 0, 512 * 6),
            csm_arg_view(m->d_up, 0, (int64_t)512 * tf_len),
            csm_arg_view(m->w_buf, (int64_t)m->dec_l0.w.off, m->dec_l0.w.elems),
            csm_arg_view(m->w_buf, (int64_t)m->dec_l0.b.off, m->dec_l0.b.elems),
            csm_arg_view(m->d_s0, 0, (int64_t)1024 * tf_len)
        };
        pm_launch(batch, m->k->k_mimi_conv1d_causal, 1024 * tf_len, 1, 128, a, 14);
        PmArg ae[] = {
            csm_arg_view(m->d_s0, 0, (int64_t)1024 * tf_len),
            csm_arg_view(m->d_s1, 0, (int64_t)1024 * tf_len)
        };
        pm_launch(batch, m->k->k_mimi_elu, 1024 * tf_len, 1, 128, ae, 2);
    }
    if (pm_wait(batch, NULL) != PM_OK) { csm_set_err(err, errcap, "mimi tf stage failed: %s", pm_log()); return -1; }

    /* Save streaming state for upsample and dec_l0 */
    update_deconv_prev(&m->prev_upsample, (const float *)pm_contents(m->d_lat), n_frames);
    update_conv_ctx(&m->ctx_dec_l0, (const float *)pm_contents(m->d_up), tf_len);
    m->dec_tf_pos += tf_len;

    /* 3. Four SeaNet upsampling stages (ratios 8, 6, 5, 4):
          Input to stage s is ELU-activated in d_s1 [in_ch, cur_len]. */
    int cur_len = tf_len;
    for (int s = 0; s < 4; s++) {
        const MimiConvW *up = &m->dec_up[s];
        const MimiResW *rs = &m->dec_res[s];
        int in_ch = up->in_ch;
        int out_ch = up->out_ch;
        int out_len = cur_len * up->stride;
        int mid_ch = out_ch / 2;

        if (pm_begin(&batch) != PM_OK) return -1;
        /* ConvTranspose1d: d_s1 [in_ch, cur_len] -> d_s0 [out_ch, out_len] */
        {
            PmArg a[] = {
                csm_arg_int(in_ch), csm_arg_int(out_ch), csm_arg_int(cur_len), csm_arg_int(up->stride),
                csm_arg_int(1), csm_arg_int(1),
                csm_arg_view(m->prev_dec_up[s].buf, 0, in_ch),
                csm_arg_view(m->d_s1, 0, (int64_t)in_ch * cur_len),
                csm_arg_view(m->w_buf, (int64_t)up->w.off, up->w.elems),
                csm_arg_view(m->w_buf, (int64_t)up->b.off, up->b.elems),
                csm_arg_view(m->d_s0, 0, (int64_t)out_ch * out_len)
            };
            pm_launch(batch, m->k->k_mimi_conv_transpose1d_causal, (int64_t)out_ch * out_len, 1, 128, a, 11);
        }
        /* ResNet block: d_s2 = ELU(d_s0) -> conv c1 (k=3) into d_s1 -> ELU -> conv c3 (k=1, add=1) into d_s0! */
        {
            PmArg ae1[] = {
                csm_arg_view(m->d_s0, 0, (int64_t)out_ch * out_len),
                csm_arg_view(m->d_s2, 0, (int64_t)out_ch * out_len)
            };
            pm_launch(batch, m->k->k_mimi_elu, (int64_t)out_ch * out_len, 1, 128, ae1, 2);
        }
        if (pm_wait(batch, NULL) != PM_OK) return -1;
        /* Update deconv prev (from d_s1 BEFORE d_s1 gets overwritten!) */
        update_deconv_prev(&m->prev_dec_up[s], (const float *)pm_contents(m->d_s1), cur_len);

        if (pm_begin(&batch) != PM_OK) return -1;
        {
            PmArg ac1[] = {
                csm_arg_int(out_ch), csm_arg_int(mid_ch), csm_arg_int(out_len), csm_arg_int(out_len), csm_arg_int(2),
                csm_arg_int(3), csm_arg_int(1), csm_arg_int(1), csm_arg_int(0),
                csm_arg_view(m->ctx_dec_res[s].buf, 0, (int64_t)out_ch * 2),
                csm_arg_view(m->d_s2, 0, (int64_t)out_ch * out_len),
                csm_arg_view(m->w_buf, (int64_t)rs->c1.w.off, rs->c1.w.elems),
                csm_arg_view(m->w_buf, (int64_t)rs->c1.b.off, rs->c1.b.elems),
                csm_arg_view(m->d_s1, 0, (int64_t)mid_ch * out_len)
            };
            pm_launch(batch, m->k->k_mimi_conv1d_causal, (int64_t)mid_ch * out_len, 1, 128, ac1, 14);

            PmArg ae2[] = {
                csm_arg_view(m->d_s1, 0, (int64_t)mid_ch * out_len),
                csm_arg_view(m->d_s1, 0, (int64_t)mid_ch * out_len)
            };
            pm_launch(batch, m->k->k_mimi_elu, (int64_t)mid_ch * out_len, 1, 128, ae2, 2);

            PmArg ac3[] = {
                csm_arg_int(mid_ch), csm_arg_int(out_ch), csm_arg_int(out_len), csm_arg_int(out_len), csm_arg_int(0),
                csm_arg_int(1), csm_arg_int(1), csm_arg_int(1), csm_arg_int(1), /* add=1 directly onto residual d_s0! */
                csm_arg_view(m->d_zero, 0, mid_ch),
                csm_arg_view(m->d_s1, 0, (int64_t)mid_ch * out_len),
                csm_arg_view(m->w_buf, (int64_t)rs->c3.w.off, rs->c3.w.elems),
                csm_arg_view(m->w_buf, (int64_t)rs->c3.b.off, rs->c3.b.elems),
                csm_arg_view(m->d_s0, 0, (int64_t)out_ch * out_len)
            };
            pm_launch(batch, m->k->k_mimi_conv1d_causal, (int64_t)out_ch * out_len, 1, 128, ac3, 14);

            /* Next stage ELU: d_s1 = ELU(d_s0) */
            PmArg ae3[] = {
                csm_arg_view(m->d_s0, 0, (int64_t)out_ch * out_len),
                csm_arg_view(m->d_s1, 0, (int64_t)out_ch * out_len)
            };
            pm_launch(batch, m->k->k_mimi_elu, (int64_t)out_ch * out_len, 1, 128, ae3, 2);
        }
        if (pm_wait(batch, NULL) != PM_OK) { csm_set_err(err, errcap, "mimi seanet stage %d failed: %s", s, pm_log()); return -1; }
        /* Update ResNet conv1 context from d_s2 (which holds ELU(pre-resnet d_s0)) */
        update_conv_ctx(&m->ctx_dec_res[s], (const float *)pm_contents(m->d_s2), out_len);
        cur_len = out_len;
    }

    /* 4. Final decoder.layers.14 Conv1d (64 -> 1, k=3, ctx=2): d_s1 [64, cur_len] -> d_s0 [1, cur_len] */
    if (pm_begin(&batch) != PM_OK) return -1;
    {
        PmArg a[] = {
            csm_arg_int(64), csm_arg_int(1), csm_arg_int(cur_len), csm_arg_int(cur_len), csm_arg_int(2),
            csm_arg_int(3), csm_arg_int(1), csm_arg_int(1), csm_arg_int(0),
            csm_arg_view(m->ctx_dec_l14.buf, 0, 64 * 2),
            csm_arg_view(m->d_s1, 0, (int64_t)64 * cur_len),
            csm_arg_view(m->w_buf, (int64_t)m->dec_l14.w.off, m->dec_l14.w.elems),
            csm_arg_view(m->w_buf, (int64_t)m->dec_l14.b.off, m->dec_l14.b.elems),
            csm_arg_view(m->d_s0, 0, cur_len)
        };
        pm_launch(batch, m->k->k_mimi_conv1d_causal, cur_len, 1, 128, a, 14);
    }
    if (pm_wait(batch, NULL) != PM_OK) return -1;
    update_conv_ctx(&m->ctx_dec_l14, (const float *)pm_contents(m->d_s1), cur_len);

    memcpy(out_pcm, pm_contents(m->d_s0), (size_t)cur_len * sizeof(float));
    return 0;
}

int csm_mimi_stream_decode_step(
    CsmMimi *m,
    const int32_t *codes,
    int n_frames,
    float *out_pcm,
    char *err,
    size_t errcap
) {
    if (!m || !codes || !out_pcm || n_frames <= 0) return -1;
    int done = 0;
    while (done < n_frames) {
        int chunk = n_frames - done;
        if (chunk > MIMI_MAX_CHUNK_F) chunk = MIMI_MAX_CHUNK_F;
        if (mimi_decode_chunk(m, codes + done * 32, chunk, out_pcm + (size_t)done * 1920u, err, errcap) != 0) {
            return -1;
        }
        done += chunk;
    }
    return 0;
}

/* Batch Mimi Encoder: 24 kHz mono f32 -> [n_frames * 32] codes (for voice prompt conditioning!) */
int csm_mimi_encode(
    CsmMimi *m,
    const float *pcm_24k,
    size_t sample_count,
    int32_t **out_codes,
    int *out_frames,
    char *err,
    size_t errcap
) {
    if (!m || !pcm_24k || sample_count == 0 || !out_codes || !out_frames) return -1;
    int n_frames = (int)((sample_count + 1919u) / 1920u);
    if (n_frames <= 0) return -1;
    if (n_frames * 2 > MIMI_MAX_KV) n_frames = MIMI_MAX_KV / 2;
    size_t padded_len = (size_t)n_frames * 1920u;

    /* Allocate temporary Metal buffers sized for this prompt audio */
    PmBuffer b0 = NULL, b1 = NULL, b2 = NULL, b_zero = NULL;
    PmBuffer b_tfa = NULL, b_tfb = NULL, b_q = NULL, b_k = NULL, b_v = NULL, b_attn = NULL, b_ff = NULL;
    PmBuffer k_c[MIMI_TF_L] = {0}, v_c[MIMI_TF_L] = {0};
    int tf_len = n_frames * 2;
    size_t max_seanet = (size_t)64 * padded_len;
    if (pm_alloc(max_seanet * sizeof(float), &b0) != PM_OK ||
        pm_alloc(max_seanet * sizeof(float), &b1) != PM_OK ||
        pm_alloc(max_seanet * sizeof(float), &b2) != PM_OK ||
        pm_alloc(2048 * 16 * sizeof(float), &b_zero) != PM_OK ||
        pm_alloc((size_t)tf_len * MIMI_D * sizeof(float), &b_tfa) != PM_OK ||
        pm_alloc((size_t)tf_len * MIMI_D * sizeof(float), &b_tfb) != PM_OK ||
        pm_alloc((size_t)tf_len * MIMI_D * sizeof(float), &b_q) != PM_OK ||
        pm_alloc((size_t)tf_len * MIMI_D * sizeof(float), &b_k) != PM_OK ||
        pm_alloc((size_t)tf_len * MIMI_D * sizeof(float), &b_v) != PM_OK ||
        pm_alloc((size_t)tf_len * MIMI_D * sizeof(float), &b_attn) != PM_OK ||
        pm_alloc((size_t)tf_len * MIMI_INTER * sizeof(float), &b_ff) != PM_OK) {
        csm_set_err(err, errcap, "Metal alloc failed for Mimi encoder");
        goto cleanup;
    }
    for (int l = 0; l < MIMI_TF_L; l++) {
        if (pm_alloc((size_t)MIMI_MAX_KV * MIMI_D * sizeof(float), &k_c[l]) != PM_OK ||
            pm_alloc((size_t)MIMI_MAX_KV * MIMI_D * sizeof(float), &v_c[l]) != PM_OK) goto cleanup;
    }

    /* Copy audio into b0 [1, padded_len] */
    float *in_ptr = (float *)pm_contents(b0);
    size_t cp = sample_count < padded_len ? sample_count : padded_len;
    memcpy(in_ptr, pcm_24k, cp * sizeof(float));
    if (cp < padded_len) memset(in_ptr + cp, 0, (padded_len - cp) * sizeof(float));

    PmBatch batch = NULL;
    if (pm_begin(&batch) != PM_OK) goto cleanup;

    /* encoder.layers.0: [1, L] -> b1 [64, L] (k=7, s=1, ctx=6 zeros) */
    {
        PmArg a[] = {
            csm_arg_int(1), csm_arg_int(64), csm_arg_int((int64_t)padded_len), csm_arg_int((int64_t)padded_len), csm_arg_int(6),
            csm_arg_int(7), csm_arg_int(1), csm_arg_int(1), csm_arg_int(0),
            csm_arg_view(b_zero, 0, 64 * 8),
            csm_arg_view(b0, 0, (int64_t)padded_len),
            csm_arg_view(m->w_buf, (int64_t)m->enc_l0.w.off, m->enc_l0.w.elems),
            csm_arg_view(m->w_buf, (int64_t)m->enc_l0.b.off, m->enc_l0.b.elems),
            csm_arg_view(b1, 0, (int64_t)64 * (int64_t)padded_len)
        };
        pm_launch(batch, m->k->k_mimi_conv1d_causal, (int64_t)64 * (int64_t)padded_len, 1, 128, a, 14);
    }

    int cur_len = (int)padded_len;
    for (int s = 0; s < 4; s++) {
        const MimiResW *rs = &m->enc_res[s];
        const MimiConvW *dn = &m->enc_dn[s];
        int ch = dn->in_ch;
        int mid = ch / 2;
        int out_ch = dn->out_ch;
        int out_len = cur_len / dn->stride;
        int ctx = dn->k - dn->stride;

        /* ResNet on b1: b2 = ELU(b1) -> c1 into b0 -> ELU -> c3 (add=1) into b1 */
        {
            PmArg ae1[] = { csm_arg_view(b1, 0, (int64_t)ch * cur_len), csm_arg_view(b2, 0, (int64_t)ch * cur_len) };
            pm_launch(batch, m->k->k_mimi_elu, (int64_t)ch * cur_len, 1, 128, ae1, 2);

            PmArg ac1[] = {
                csm_arg_int(ch), csm_arg_int(mid), csm_arg_int(cur_len), csm_arg_int(cur_len), csm_arg_int(2),
                csm_arg_int(3), csm_arg_int(1), csm_arg_int(1), csm_arg_int(0),
                csm_arg_view(b_zero, 0, (int64_t)ch * 2),
                csm_arg_view(b2, 0, (int64_t)ch * cur_len),
                csm_arg_view(m->w_buf, (int64_t)rs->c1.w.off, rs->c1.w.elems),
                csm_arg_view(m->w_buf, (int64_t)rs->c1.b.off, rs->c1.b.elems),
                csm_arg_view(b0, 0, (int64_t)mid * cur_len)
            };
            pm_launch(batch, m->k->k_mimi_conv1d_causal, (int64_t)mid * cur_len, 1, 128, ac1, 14);

            PmArg ae2[] = { csm_arg_view(b0, 0, (int64_t)mid * cur_len), csm_arg_view(b0, 0, (int64_t)mid * cur_len) };
            pm_launch(batch, m->k->k_mimi_elu, (int64_t)mid * cur_len, 1, 128, ae2, 2);

            PmArg ac3[] = {
                csm_arg_int(mid), csm_arg_int(ch), csm_arg_int(cur_len), csm_arg_int(cur_len), csm_arg_int(0),
                csm_arg_int(1), csm_arg_int(1), csm_arg_int(1), csm_arg_int(1),
                csm_arg_view(b_zero, 0, mid),
                csm_arg_view(b0, 0, (int64_t)mid * cur_len),
                csm_arg_view(m->w_buf, (int64_t)rs->c3.w.off, rs->c3.w.elems),
                csm_arg_view(m->w_buf, (int64_t)rs->c3.b.off, rs->c3.b.elems),
                csm_arg_view(b1, 0, (int64_t)ch * cur_len)
            };
            pm_launch(batch, m->k->k_mimi_conv1d_causal, (int64_t)ch * cur_len, 1, 128, ac3, 14);

            /* ELU -> downsample Conv1d -> b0 [out_ch, out_len], then swap b0/b1 */
            PmArg ae3[] = { csm_arg_view(b1, 0, (int64_t)ch * cur_len), csm_arg_view(b2, 0, (int64_t)ch * cur_len) };
            pm_launch(batch, m->k->k_mimi_elu, (int64_t)ch * cur_len, 1, 128, ae3, 2);

            PmArg adn[] = {
                csm_arg_int(ch), csm_arg_int(out_ch), csm_arg_int(cur_len), csm_arg_int(out_len), csm_arg_int(ctx),
                csm_arg_int(dn->k), csm_arg_int(dn->stride), csm_arg_int(1), csm_arg_int(0),
                csm_arg_view(b_zero, 0, (int64_t)ch * ctx),
                csm_arg_view(b2, 0, (int64_t)ch * cur_len),
                csm_arg_view(m->w_buf, (int64_t)dn->w.off, dn->w.elems),
                csm_arg_view(m->w_buf, (int64_t)dn->b.off, dn->b.elems),
                csm_arg_view(b0, 0, (int64_t)out_ch * out_len)
            };
            pm_launch(batch, m->k->k_mimi_conv1d_causal, (int64_t)out_ch * out_len, 1, 128, adn, 14);
        }
        PmBuffer tmp = b1; b1 = b0; b0 = tmp;
        cur_len = out_len;
    }

    /* ELU -> encoder.layers.14 (1024 -> 512, k=3, s=1) into b0 [512, tf_len] */
    {
        PmArg ae[] = { csm_arg_view(b1, 0, (int64_t)1024 * cur_len), csm_arg_view(b2, 0, (int64_t)1024 * cur_len) };
        pm_launch(batch, m->k->k_mimi_elu, (int64_t)1024 * cur_len, 1, 128, ae, 2);
        PmArg a14[] = {
            csm_arg_int(1024), csm_arg_int(512), csm_arg_int(cur_len), csm_arg_int(cur_len), csm_arg_int(2),
            csm_arg_int(3), csm_arg_int(1), csm_arg_int(1), csm_arg_int(0),
            csm_arg_view(b_zero, 0, 1024 * 2),
            csm_arg_view(b2, 0, (int64_t)1024 * cur_len),
            csm_arg_view(m->w_buf, (int64_t)m->enc_l14.w.off, m->enc_l14.w.elems),
            csm_arg_view(m->w_buf, (int64_t)m->enc_l14.b.off, m->enc_l14.b.elems),
            csm_arg_view(b0, 0, (int64_t)512 * cur_len)
        };
        pm_launch(batch, m->k->k_mimi_conv1d_causal, (int64_t)512 * cur_len, 1, 128, a14, 14);
    }

    /* Transpose [512, tf_len] -> b_tfa [tf_len, 512], run encoder_transformer, transpose back -> b1 [512, tf_len] */
    {
        PmArg tr1[] = {
            csm_arg_int(512), csm_arg_int(tf_len),
            csm_arg_view(b0, 0, (int64_t)512 * tf_len),
            csm_arg_view(b_tfa, 0, (int64_t)tf_len * 512)
        };
        pm_launch(batch, m->k->k_mimi_transpose_2d, 512 * tf_len, 1, 128, tr1, 4);
    }
    encode_mimi_tf(batch, m->k, m->w_buf, b_zero, m->enc_tf, tf_len, 0,
                   b_tfa, b_tfb, b_q, b_k, b_v, b_attn, b_ff, k_c, v_c);
    {
        PmArg tr2[] = {
            csm_arg_int(tf_len), csm_arg_int(512),
            csm_arg_view(b_tfa, 0, (int64_t)tf_len * 512),
            csm_arg_view(b1, 0, (int64_t)512 * tf_len)
        };
        pm_launch(batch, m->k->k_mimi_transpose_2d, tf_len * 512, 1, 128, tr2, 4);
    }

    /* downsample (512->512, k=4, s=2, ctx=2, no bias): b1 [512, 2F] -> b0 [512, F] */
    {
        PmArg ad[] = {
            csm_arg_int(512), csm_arg_int(512), csm_arg_int(tf_len), csm_arg_int(n_frames), csm_arg_int(2),
            csm_arg_int(4), csm_arg_int(2), csm_arg_int(0), csm_arg_int(0),
            csm_arg_view(b_zero, 0, 512 * 2),
            csm_arg_view(b1, 0, (int64_t)512 * tf_len),
            csm_arg_view(m->w_buf, (int64_t)m->downsample.w.off, m->downsample.w.elems),
            csm_arg_view(b_zero, 0, 512),
            csm_arg_view(b0, 0, (int64_t)512 * n_frames)
        };
        pm_launch(batch, m->k->k_mimi_conv1d_causal, (int64_t)512 * n_frames, 1, 128, ad, 14);
    }

    if (pm_wait(batch, NULL) != PM_OK) {
        csm_set_err(err, errcap, "mimi encoder Metal batch failed: %s", pm_log());
        goto cleanup;
    }

    /* RVQ quantization via Accelerate AMX sgemm: lat [512, F] -> transpose to [F, 512] */
    const float *lat_ct = (const float *)pm_contents(b0);
    float *lat_tc = (float *)malloc((size_t)n_frames * MIMI_D * sizeof(float));
    float *proj = (float *)malloc((size_t)n_frames * MIMI_CB_DIM * sizeof(float));
    float *dots = (float *)malloc((size_t)n_frames * MIMI_CB_SIZE * sizeof(float));
    int32_t *codes = (int32_t *)malloc((size_t)n_frames * 32u * sizeof(int32_t));
    if (!lat_tc || !proj || !dots || !codes) {
        free(lat_tc); free(proj); free(dots); free(codes);
        goto cleanup;
    }
    for (int t = 0; t < n_frames; t++)
        for (int c = 0; c < MIMI_D; c++)
            lat_tc[t * MIMI_D + c] = lat_ct[c * n_frames + t];

    /* Semantic RVQ (codebook 0): proj = lat_tc @ sem_in_proj^T -> [F, 256] */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                n_frames, MIMI_CB_DIM, MIMI_D, 1.0f, lat_tc, MIMI_D, m->sem_in_proj, MIMI_D, 0.0f, proj, MIMI_CB_DIM);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                n_frames, MIMI_CB_SIZE, MIMI_CB_DIM, -2.0f, proj, MIMI_CB_DIM, m->sem_embed, MIMI_CB_DIM, 0.0f, dots, MIMI_CB_SIZE);
    for (int t = 0; t < n_frames; t++) {
        const float *row = dots + t * MIMI_CB_SIZE;
        int best_i = 0;
        float best_d = row[0] + m->sem_norm2[0];
        for (int i = 1; i < MIMI_CB_SIZE; i++) {
            float d = row[i] + m->sem_norm2[i];
            if (d < best_d) { best_d = d; best_i = i; }
        }
        codes[t * 32 + 0] = best_i;
    }

    /* Acoustic RVQ (codebooks 1..31): proj = lat_tc @ aco_in_proj^T -> residual quantize */
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                n_frames, MIMI_CB_DIM, MIMI_D, 1.0f, lat_tc, MIMI_D, m->aco_in_proj, MIMI_D, 0.0f, proj, MIMI_CB_DIM);
    for (int q = 0; q < MIMI_NUM_ACO; q++) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    n_frames, MIMI_CB_SIZE, MIMI_CB_DIM, -2.0f, proj, MIMI_CB_DIM, m->aco_embed[q], MIMI_CB_DIM, 0.0f, dots, MIMI_CB_SIZE);
        for (int t = 0; t < n_frames; t++) {
            const float *row = dots + t * MIMI_CB_SIZE;
            int best_i = 0;
            float best_d = row[0] + m->aco_norm2[q][0];
            for (int i = 1; i < MIMI_CB_SIZE; i++) {
                float d = row[i] + m->aco_norm2[q][i];
                if (d < best_d) { best_d = d; best_i = i; }
            }
            codes[t * 32 + 1 + q] = best_i;
            const float *e = m->aco_embed[q] + best_i * MIMI_CB_DIM;
            float *res = proj + t * MIMI_CB_DIM;
            for (int d = 0; d < MIMI_CB_DIM; d++) res[d] -= e[d];
        }
    }

    free(lat_tc); free(proj); free(dots);
    *out_codes = codes;
    *out_frames = n_frames;

    pm_free(b0); pm_free(b1); pm_free(b2); pm_free(b_zero);
    pm_free(b_tfa); pm_free(b_tfb); pm_free(b_q); pm_free(b_k); pm_free(b_v); pm_free(b_attn); pm_free(b_ff);
    for (int l = 0; l < MIMI_TF_L; l++) { pm_free(k_c[l]); pm_free(v_c[l]); }
    return 0;

cleanup:
    if (b0) pm_free(b0); if (b1) pm_free(b1); if (b2) pm_free(b2); if (b_zero) pm_free(b_zero);
    if (b_tfa) pm_free(b_tfa); if (b_tfb) pm_free(b_tfb); if (b_q) pm_free(b_q);
    if (b_k) pm_free(b_k); if (b_v) pm_free(b_v); if (b_attn) pm_free(b_attn); if (b_ff) pm_free(b_ff);
    for (int l = 0; l < MIMI_TF_L; l++) { if (k_c[l]) pm_free(k_c[l]); if (v_c[l]) pm_free(v_c[l]); }
    return -1;
}
