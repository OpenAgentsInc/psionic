/* Firm reason: 5 (23-layer inkling2_vision ViT encoder with bilinear 2D posemb interpolation, 2x2 spatial merger, 4096->2304 MLP projector, and direct InkSafetensors weight loading). */
#include "inkling-vision.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void ink_vision_default_config(InkVisionConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof *cfg);
    cfg->present               = 1;
    cfg->hidden_size           = 1024;
    cfg->num_hidden_layers     = 23;
    cfg->num_attention_heads   = 16;
    cfg->mlp_ratio             = 4.0f;
    cfg->intermediate_size     = 4096;
    cfg->native_patch_size     = 20;
    cfg->adapter_merge_size    = 2;
    cfg->projection_hidden_dim = 4096;
    cfg->text_hidden_size      = 2304;
    cfg->posemb_grid_size      = 32;
    cfg->layer_norm_eps        = 1e-5f;
}

static float *alloc_f32_zero(size_t n) {
    return (float *)calloc(n > 0 ? n : 1u, sizeof(float));
}

static float *alloc_f32_ones(size_t n) {
    float *p = (float *)malloc((n > 0 ? n : 1u) * sizeof(float));
    if (!p) return NULL;
    for (size_t i = 0; i < n; i++) p[i] = 1.0f;
    return p;
}

int ink_vision_init_empty(const InkVisionConfig *cfg_in, InkVisionEncoder *enc,
                          char *err, size_t err_cap) {
    if (!enc) return 1;
    memset(enc, 0, sizeof *enc);
    if (cfg_in) enc->cfg = *cfg_in;
    else ink_vision_default_config(&enc->cfg);

    InkVisionConfig *c = &enc->cfg;
    if (c->intermediate_size <= 0 && c->hidden_size > 0 && c->mlp_ratio > 0.0f) {
        c->intermediate_size = (int32_t)llround((double)c->hidden_size * (double)c->mlp_ratio);
    }
    if (c->hidden_size <= 0 || c->num_hidden_layers <= 0 || c->num_attention_heads <= 0 ||
        (c->hidden_size % c->num_attention_heads) != 0 || c->intermediate_size <= 0 ||
        c->native_patch_size <= 0 || c->adapter_merge_size <= 0 ||
        c->projection_hidden_dim <= 0 || c->text_hidden_size <= 0 || c->posemb_grid_size <= 0) {
        if (err && err_cap) snprintf(err, err_cap, "invalid InkVisionConfig parameters");
        return 1;
    }
    if (c->layer_norm_eps <= 0.0f) c->layer_norm_eps = 1e-5f;

    size_t d = (size_t)c->hidden_size;
    size_t ff = (size_t)c->intermediate_size;
    size_t pdim = (size_t)c->native_patch_size * (size_t)c->native_patch_size * 3u;
    size_t pgrid = (size_t)c->posemb_grid_size * (size_t)c->posemb_grid_size;
    size_t mdim = (size_t)c->adapter_merge_size * (size_t)c->adapter_merge_size * d;
    size_t proj_h = (size_t)c->projection_hidden_dim;
    size_t text_d = (size_t)c->text_hidden_size;

    enc->img_mean[0] = enc->img_mean[1] = enc->img_mean[2] = 0.5f;
    enc->img_std[0]  = enc->img_std[1]  = enc->img_std[2]  = 0.5f;

    enc->patch_w    = alloc_f32_zero(d * pdim);
    enc->patch_b    = alloc_f32_zero(d);
    enc->pos_embd   = alloc_f32_zero(pgrid * d);
    enc->post_ln_w  = alloc_f32_ones(d);
    enc->post_ln_b  = alloc_f32_zero(d);
    enc->proj_fc1_w = alloc_f32_zero(proj_h * mdim);
    enc->proj_fc1_b = alloc_f32_zero(proj_h);
    enc->proj_fc2_w = alloc_f32_zero(text_d * proj_h);
    enc->proj_fc2_b = alloc_f32_zero(text_d);
    enc->layers     = (InkVisionLayer *)calloc((size_t)c->num_hidden_layers, sizeof(InkVisionLayer));

    if (!enc->patch_w || !enc->patch_b || !enc->pos_embd || !enc->post_ln_w || !enc->post_ln_b ||
        !enc->proj_fc1_w || !enc->proj_fc1_b || !enc->proj_fc2_w || !enc->proj_fc2_b || !enc->layers) {
        ink_vision_free(enc);
        if (err && err_cap) snprintf(err, err_cap, "oom allocating InkVisionEncoder");
        return 1;
    }

    for (int l = 0; l < c->num_hidden_layers; l++) {
        InkVisionLayer *L = &enc->layers[l];
        L->ln1_w = alloc_f32_ones(d);
        L->ln1_b = alloc_f32_zero(d);
        L->qkv_w = alloc_f32_zero(3u * d * d);
        L->qkv_b = alloc_f32_zero(3u * d);
        L->out_w = alloc_f32_zero(d * d);
        L->out_b = alloc_f32_zero(d);
        L->ln2_w = alloc_f32_ones(d);
        L->ln2_b = alloc_f32_zero(d);
        L->fc1_w = alloc_f32_zero(ff * d);
        L->fc1_b = alloc_f32_zero(ff);
        L->fc2_w = alloc_f32_zero(d * ff);
        L->fc2_b = alloc_f32_zero(d);
        if (!L->ln1_w || !L->ln1_b || !L->qkv_w || !L->qkv_b || !L->out_w || !L->out_b ||
            !L->ln2_w || !L->ln2_b || !L->fc1_w || !L->fc1_b || !L->fc2_w || !L->fc2_b) {
            ink_vision_free(enc);
            if (err && err_cap) snprintf(err, err_cap, "oom allocating ViT layer %d", l);
            return 1;
        }
    }
    enc->initialized = 1;
    return 0;
}

static const InkStTensor *find_any_tensor(const InkSafetensors *st, const char *const *names, int count) {
    for (int i = 0; i < count; i++) {
        const InkStTensor *t = ink_st_find(st, names[i]);
        if (t) return t;
    }
    return NULL;
}

static int try_load_f32(const InkSafetensors *st, const char *const *names, int count,
                        float *dst, size_t elems) {
    const InkStTensor *t = find_any_tensor(st, names, count);
    if (!t) return 0;
    return (ink_st_read_f32(t, dst, elems) == 0) ? 1 : -1;
}

int ink_vision_init_from_safetensors(const InkSafetensors *st, InkVisionEncoder *enc,
                                     char *err, size_t err_cap) {
    if (!st || !enc) {
        if (err && err_cap) snprintf(err, err_cap, "invalid arguments to ink_vision_init_from_safetensors");
        return 1;
    }
    InkVisionConfig cfg = st->vision;
    if (!cfg.present) ink_vision_default_config(&cfg);
    if (st->hp.n_embd > 0) cfg.text_hidden_size = (int32_t)st->hp.n_embd;

    if (ink_vision_init_empty(&cfg, enc, err, err_cap) != 0) return 1;

    size_t d = (size_t)cfg.hidden_size;
    size_t ff = (size_t)cfg.intermediate_size;
    size_t pdim = (size_t)cfg.native_patch_size * (size_t)cfg.native_patch_size * 3u;
    size_t pgrid = (size_t)cfg.posemb_grid_size * (size_t)cfg.posemb_grid_size;
    size_t mdim = (size_t)cfg.adapter_merge_size * (size_t)cfg.adapter_merge_size * d;
    size_t proj_h = (size_t)cfg.projection_hidden_dim;
    size_t text_d = (size_t)cfg.text_hidden_size;

    static const char *const patch_w_names[] = {
        "vision_model.embeddings.patch_embedding.weight",
        "model.vision_tower.embeddings.patch_embedding.weight",
        "visual.patch_embed.proj.weight",
        "vision.patch_embed.weight"
    };
    static const char *const patch_b_names[] = {
        "vision_model.embeddings.patch_embedding.bias",
        "model.vision_tower.embeddings.patch_embedding.bias",
        "visual.patch_embed.proj.bias",
        "vision.patch_embed.bias"
    };
    static const char *const posemb_names[] = {
        "vision_model.embeddings.position_embedding.weight",
        "model.vision_tower.embeddings.position_embedding.weight",
        "visual.pos_embed.weight",
        "vision.pos_embd"
    };
    static const char *const post_ln_w_names[] = {
        "vision_model.post_layernorm.weight",
        "model.vision_tower.post_layernorm.weight",
        "visual.post_ln.weight",
        "vision.post_ln.weight"
    };
    static const char *const post_ln_b_names[] = {
        "vision_model.post_layernorm.bias",
        "model.vision_tower.post_layernorm.bias",
        "visual.post_ln.bias",
        "vision.post_ln.bias"
    };
    static const char *const proj1_w_names[] = {
        "multi_modal_projector.linear_1.weight",
        "model.multi_modal_projector.linear_1.weight",
        "visual.merger.mlp.0.weight",
        "vision.proj_fc1.weight"
    };
    static const char *const proj1_b_names[] = {
        "multi_modal_projector.linear_1.bias",
        "model.multi_modal_projector.linear_1.bias",
        "visual.merger.mlp.0.bias",
        "vision.proj_fc1.bias"
    };
    static const char *const proj2_w_names[] = {
        "multi_modal_projector.linear_2.weight",
        "model.multi_modal_projector.linear_2.weight",
        "visual.merger.mlp.2.weight",
        "vision.proj_fc2.weight"
    };
    static const char *const proj2_b_names[] = {
        "multi_modal_projector.linear_2.bias",
        "model.multi_modal_projector.linear_2.bias",
        "visual.merger.mlp.2.bias",
        "vision.proj_fc2.bias"
    };

    if (try_load_f32(st, patch_w_names, 4, enc->patch_w, d * pdim) < 0 ||
        try_load_f32(st, patch_b_names, 4, enc->patch_b, d) < 0 ||
        try_load_f32(st, posemb_names, 4, enc->pos_embd, pgrid * d) < 0 ||
        try_load_f32(st, post_ln_w_names, 4, enc->post_ln_w, d) < 0 ||
        try_load_f32(st, post_ln_b_names, 4, enc->post_ln_b, d) < 0 ||
        try_load_f32(st, proj1_w_names, 4, enc->proj_fc1_w, proj_h * mdim) < 0 ||
        try_load_f32(st, proj1_b_names, 4, enc->proj_fc1_b, proj_h) < 0 ||
        try_load_f32(st, proj2_w_names, 4, enc->proj_fc2_w, text_d * proj_h) < 0 ||
        try_load_f32(st, proj2_b_names, 4, enc->proj_fc2_b, text_d) < 0) {
        ink_vision_free(enc);
        if (err && err_cap) snprintf(err, err_cap, "failed loading top-level vision tensors from safetensors");
        return 1;
    }

    for (int l = 0; l < cfg.num_hidden_layers; l++) {
        InkVisionLayer *L = &enc->layers[l];
        char n0[192], n1[192], n2[192];
        const char *cands[3] = { n0, n1, n2 };

        snprintf(n0, sizeof n0, "vision_model.encoder.layers.%d.layer_norm1.weight", l);
        snprintf(n1, sizeof n1, "visual.blocks.%d.norm1.weight", l);
        snprintf(n2, sizeof n2, "vision.layers.%d.ln1.weight", l);
        if (try_load_f32(st, cands, 3, L->ln1_w, d) < 0) goto fail_layer;

        snprintf(n0, sizeof n0, "vision_model.encoder.layers.%d.layer_norm1.bias", l);
        snprintf(n1, sizeof n1, "visual.blocks.%d.norm1.bias", l);
        snprintf(n2, sizeof n2, "vision.layers.%d.ln1.bias", l);
        if (try_load_f32(st, cands, 3, L->ln1_b, d) < 0) goto fail_layer;

        snprintf(n0, sizeof n0, "vision_model.encoder.layers.%d.self_attn.qkv.weight", l);
        snprintf(n1, sizeof n1, "visual.blocks.%d.attn.qkv.weight", l);
        snprintf(n2, sizeof n2, "vision.layers.%d.qkv.weight", l);
        int qkv_r = try_load_f32(st, cands, 3, L->qkv_w, 3u * d * d);
        if (qkv_r < 0) goto fail_layer;
        if (qkv_r == 0) {
            /* Try split q_proj, k_proj, v_proj */
            static const char *const qkv_parts[3] = { "q_proj", "k_proj", "v_proj" };
            for (int p = 0; p < 3; p++) {
                snprintf(n0, sizeof n0, "vision_model.encoder.layers.%d.self_attn.%s.weight", l, qkv_parts[p]);
                snprintf(n1, sizeof n1, "visual.blocks.%d.attn.%s.weight", l, qkv_parts[p]);
                snprintf(n2, sizeof n2, "vision.layers.%d.%s.weight", l, qkv_parts[p]);
                if (try_load_f32(st, cands, 3, L->qkv_w + (size_t)p * d * d, d * d) < 0) goto fail_layer;
                snprintf(n0, sizeof n0, "vision_model.encoder.layers.%d.self_attn.%s.bias", l, qkv_parts[p]);
                snprintf(n1, sizeof n1, "visual.blocks.%d.attn.%s.bias", l, qkv_parts[p]);
                snprintf(n2, sizeof n2, "vision.layers.%d.%s.bias", l, qkv_parts[p]);
                if (try_load_f32(st, cands, 3, L->qkv_b + (size_t)p * d, d) < 0) goto fail_layer;
            }
        } else {
            snprintf(n0, sizeof n0, "vision_model.encoder.layers.%d.self_attn.qkv.bias", l);
            snprintf(n1, sizeof n1, "visual.blocks.%d.attn.qkv.bias", l);
            snprintf(n2, sizeof n2, "vision.layers.%d.qkv.bias", l);
            if (try_load_f32(st, cands, 3, L->qkv_b, 3u * d) < 0) goto fail_layer;
        }

        snprintf(n0, sizeof n0, "vision_model.encoder.layers.%d.self_attn.out_proj.weight", l);
        snprintf(n1, sizeof n1, "visual.blocks.%d.attn.proj.weight", l);
        snprintf(n2, sizeof n2, "vision.layers.%d.out.weight", l);
        if (try_load_f32(st, cands, 3, L->out_w, d * d) < 0) goto fail_layer;

        snprintf(n0, sizeof n0, "vision_model.encoder.layers.%d.self_attn.out_proj.bias", l);
        snprintf(n1, sizeof n1, "visual.blocks.%d.attn.proj.bias", l);
        snprintf(n2, sizeof n2, "vision.layers.%d.out.bias", l);
        if (try_load_f32(st, cands, 3, L->out_b, d) < 0) goto fail_layer;

        snprintf(n0, sizeof n0, "vision_model.encoder.layers.%d.layer_norm2.weight", l);
        snprintf(n1, sizeof n1, "visual.blocks.%d.norm2.weight", l);
        snprintf(n2, sizeof n2, "vision.layers.%d.ln2.weight", l);
        if (try_load_f32(st, cands, 3, L->ln2_w, d) < 0) goto fail_layer;

        snprintf(n0, sizeof n0, "vision_model.encoder.layers.%d.layer_norm2.bias", l);
        snprintf(n1, sizeof n1, "visual.blocks.%d.norm2.bias", l);
        snprintf(n2, sizeof n2, "vision.layers.%d.ln2.bias", l);
        if (try_load_f32(st, cands, 3, L->ln2_b, d) < 0) goto fail_layer;

        snprintf(n0, sizeof n0, "vision_model.encoder.layers.%d.mlp.fc1.weight", l);
        snprintf(n1, sizeof n1, "visual.blocks.%d.mlp.fc1.weight", l);
        snprintf(n2, sizeof n2, "vision.layers.%d.fc1.weight", l);
        if (try_load_f32(st, cands, 3, L->fc1_w, ff * d) < 0) goto fail_layer;

        snprintf(n0, sizeof n0, "vision_model.encoder.layers.%d.mlp.fc1.bias", l);
        snprintf(n1, sizeof n1, "visual.blocks.%d.mlp.fc1.bias", l);
        snprintf(n2, sizeof n2, "vision.layers.%d.fc1.bias", l);
        if (try_load_f32(st, cands, 3, L->fc1_b, ff) < 0) goto fail_layer;

        snprintf(n0, sizeof n0, "vision_model.encoder.layers.%d.mlp.fc2.weight", l);
        snprintf(n1, sizeof n1, "visual.blocks.%d.mlp.fc2.weight", l);
        snprintf(n2, sizeof n2, "vision.layers.%d.fc2.weight", l);
        if (try_load_f32(st, cands, 3, L->fc2_w, d * ff) < 0) goto fail_layer;

        snprintf(n0, sizeof n0, "vision_model.encoder.layers.%d.mlp.fc2.bias", l);
        snprintf(n1, sizeof n1, "visual.blocks.%d.mlp.fc2.bias", l);
        snprintf(n2, sizeof n2, "vision.layers.%d.fc2.bias", l);
        if (try_load_f32(st, cands, 3, L->fc2_b, d) < 0) goto fail_layer;
        continue;

    fail_layer:
        ink_vision_free(enc);
        if (err && err_cap) snprintf(err, err_cap, "failed loading vision layer %d weights", l);
        return 1;
    }

    return 0;
}

void ink_vision_free(InkVisionEncoder *enc) {
    if (!enc) return;
    if (enc->layers) {
        for (int l = 0; l < enc->cfg.num_hidden_layers; l++) {
            free(enc->layers[l].ln1_w);
            free(enc->layers[l].ln1_b);
            free(enc->layers[l].qkv_w);
            free(enc->layers[l].qkv_b);
            free(enc->layers[l].out_w);
            free(enc->layers[l].out_b);
            free(enc->layers[l].ln2_w);
            free(enc->layers[l].ln2_b);
            free(enc->layers[l].fc1_w);
            free(enc->layers[l].fc1_b);
            free(enc->layers[l].fc2_w);
            free(enc->layers[l].fc2_b);
        }
        free(enc->layers);
    }
    free(enc->patch_w);
    free(enc->patch_b);
    free(enc->pos_embd);
    free(enc->post_ln_w);
    free(enc->post_ln_b);
    free(enc->proj_fc1_w);
    free(enc->proj_fc1_b);
    free(enc->proj_fc2_w);
    free(enc->proj_fc2_b);
    memset(enc, 0, sizeof *enc);
}

/* ---- Bilinear 2D Positional Embedding Interpolation ---- */

int ink_vision_interpolate_posemb(const float *pos_embd, int grid_size, int dim,
                                  int dst_h, int dst_w, float *out_pos) {
    if (!pos_embd || !out_pos || grid_size <= 0 || dim <= 0 || dst_h <= 0 || dst_w <= 0) return 1;
    if (dst_h == grid_size && dst_w == grid_size) {
        memcpy(out_pos, pos_embd, (size_t)grid_size * (size_t)grid_size * (size_t)dim * sizeof(float));
        return 0;
    }
    float sy_scale = (float)grid_size / (float)dst_h;
    float sx_scale = (float)grid_size / (float)dst_w;

    for (int y = 0; y < dst_h; y++) {
        float fy = ((float)y + 0.5f) * sy_scale - 0.5f;
        if (fy < 0.0f) fy = 0.0f;
        if (fy > (float)(grid_size - 1)) fy = (float)(grid_size - 1);
        int y0 = (int)floorf(fy);
        int y1 = (y0 + 1 < grid_size) ? (y0 + 1) : (grid_size - 1);
        float wy = fy - (float)y0;
        float wy0 = 1.0f - wy;

        for (int x = 0; x < dst_w; x++) {
            float fx = ((float)x + 0.5f) * sx_scale - 0.5f;
            if (fx < 0.0f) fx = 0.0f;
            if (fx > (float)(grid_size - 1)) fx = (float)(grid_size - 1);
            int x0 = (int)floorf(fx);
            int x1 = (x0 + 1 < grid_size) ? (x0 + 1) : (grid_size - 1);
            float wx = fx - (float)x0;
            float wx0 = 1.0f - wx;

            const float *p00 = pos_embd + ((size_t)y0 * (size_t)grid_size + (size_t)x0) * (size_t)dim;
            const float *p01 = pos_embd + ((size_t)y0 * (size_t)grid_size + (size_t)x1) * (size_t)dim;
            const float *p10 = pos_embd + ((size_t)y1 * (size_t)grid_size + (size_t)x0) * (size_t)dim;
            const float *p11 = pos_embd + ((size_t)y1 * (size_t)grid_size + (size_t)x1) * (size_t)dim;
            float *dst = out_pos + ((size_t)y * (size_t)dst_w + (size_t)x) * (size_t)dim;

            for (int i = 0; i < dim; i++) {
                float top = wx0 * p00[i] + wx * p01[i];
                float bot = wx0 * p10[i] + wx * p11[i];
                dst[i] = wy0 * top + wy * bot;
            }
        }
    }
    return 0;
}

/* ---- CPU Reference ViT Math Primitives ---- */

static void vit_layernorm(const float *x, const float *w, const float *b,
                          int n_tok, int dim, float eps, float *out) {
    for (int t = 0; t < n_tok; t++) {
        const float *xt = x + (size_t)t * (size_t)dim;
        float *ot = out + (size_t)t * (size_t)dim;
        double mean = 0.0;
        for (int i = 0; i < dim; i++) mean += (double)xt[i];
        mean /= (double)dim;
        double var = 0.0;
        for (int i = 0; i < dim; i++) {
            double dv = (double)xt[i] - mean;
            var += dv * dv;
        }
        var /= (double)dim;
        double inv = 1.0 / sqrt(var + (double)eps);
        for (int i = 0; i < dim; i++) {
            double norm = ((double)xt[i] - mean) * inv;
            ot[i] = (float)(norm * (double)w[i] + (double)b[i]);
        }
    }
}

static void vit_linear(const float *x, const float *w, const float *b,
                       int n_tok, int in_dim, int out_dim, float *y) {
    for (int t = 0; t < n_tok; t++) {
        const float *xt = x + (size_t)t * (size_t)in_dim;
        float *yt = y + (size_t)t * (size_t)out_dim;
        for (int o = 0; o < out_dim; o++) {
            const float *wo = w + (size_t)o * (size_t)in_dim;
            double acc = b ? (double)b[o] : 0.0;
            for (int i = 0; i < in_dim; i++) acc += (double)xt[i] * (double)wo[i];
            yt[o] = (float)acc;
        }
    }
}

static inline float vit_gelu(float x) {
    /* Exact Gaussian GELU: 0.5 * x * (1 + erf(x / sqrt(2))) */
    return (float)(0.5 * (double)x * (1.0 + erf((double)x * 0.7071067811865475244)));
}

/* ---- End-to-End Inkling Vision Forward ---- */

int ink_vision_encode_rgb(const InkVisionEncoder *enc,
                          const uint8_t *rgb, int width, int height,
                          float **out_embd, int *out_n_tokens,
                          char *err, size_t err_cap) {
    if (out_embd) *out_embd = NULL;
    if (out_n_tokens) *out_n_tokens = 0;
    if (!enc || !enc->initialized || !rgb || !out_embd || !out_n_tokens) {
        if (err && err_cap) snprintf(err, err_cap, "invalid arguments to ink_vision_encode_rgb");
        return 1;
    }
    if (ps_image_validate_inkling_dims(width, height, err, err_cap) != 0) {
        return 1;
    }

    const InkVisionConfig *c = &enc->cfg;
    int dst_w = 0, dst_h = 0;
    if (ps_image_smart_dims(width, height, c->native_patch_size, c->adapter_merge_size,
                            PS_IMG_INKLING_MIN_DIM, PS_IMG_INKLING_MAX_DIM, &dst_w, &dst_h) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "failed computing Inkling vision grid dims");
        return 1;
    }

    int gh = dst_h / c->native_patch_size;
    int gw = dst_w / c->native_patch_size;
    int n_patch = gh * gw;
    int merge = c->adapter_merge_size;
    int mh = gh / merge;
    int mw = gw / merge;
    int n_merged = mh * mw;
    int d = c->hidden_size;
    int ff = c->intermediate_size;
    int n_head = c->num_attention_heads;
    int hd = d / n_head;
    int pdim = c->native_patch_size * c->native_patch_size * 3;
    int mdim = merge * merge * d;
    int proj_h = c->projection_hidden_dim;
    int text_d = c->text_hidden_size;

    float *img_f32    = (float *)malloc((size_t)dst_h * (size_t)dst_w * 3u * sizeof(float));
    float *patches    = (float *)malloc((size_t)n_patch * (size_t)pdim * sizeof(float));
    float *x          = (float *)malloc((size_t)n_patch * (size_t)d * sizeof(float));
    float *pos        = (float *)malloc((size_t)n_patch * (size_t)d * sizeof(float));
    float *norm       = (float *)malloc((size_t)n_patch * (size_t)d * sizeof(float));
    float *qkv        = (float *)malloc((size_t)n_patch * 3u * (size_t)d * sizeof(float));
    float *attn_out   = (float *)malloc((size_t)n_patch * (size_t)d * sizeof(float));
    float *proj_out   = (float *)malloc((size_t)n_patch * (size_t)d * sizeof(float));
    float *mlp_hid    = (float *)malloc((size_t)n_patch * (size_t)ff * sizeof(float));
    float *scores     = (float *)malloc((size_t)n_patch * sizeof(float));
    float *merged     = (float *)malloc((size_t)n_merged * (size_t)mdim * sizeof(float));
    float *proj_mid   = (float *)malloc((size_t)n_merged * (size_t)proj_h * sizeof(float));
    float *result     = (float *)malloc((size_t)n_merged * (size_t)text_d * sizeof(float));

    if (!img_f32 || !patches || !x || !pos || !norm || !qkv || !attn_out || !proj_out ||
        !mlp_hid || !scores || !merged || !proj_mid || !result) {
        free(img_f32); free(patches); free(x); free(pos); free(norm); free(qkv);
        free(attn_out); free(proj_out); free(mlp_hid); free(scores);
        free(merged); free(proj_mid); free(result);
        if (err && err_cap) snprintf(err, err_cap, "oom in ink_vision_encode_rgb");
        return 1;
    }

    int rc = 1;
    if (ps_image_resize_bilinear_rgb_f32(rgb, width, height, dst_w, dst_h,
                                         enc->img_mean, enc->img_std, img_f32) != 0 ||
        ps_image_extract_patches_f32(img_f32, dst_h, dst_w, c->native_patch_size,
                                     patches, &gh, &gw) != 0 ||
        ink_vision_interpolate_posemb(enc->pos_embd, c->posemb_grid_size, d, gh, gw, pos) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "vision preprocessing failed");
        goto cleanup;
    }

    /* 1. Patch embedding + 2D interpolated positional embedding */
    vit_linear(patches, enc->patch_w, enc->patch_b, n_patch, pdim, d, x);
    for (size_t i = 0; i < (size_t)n_patch * (size_t)d; i++) x[i] += pos[i];

    /* 2. ViT transformer blocks (23 layers in full Inkling 2 Mini) */
    float attn_scale = 1.0f / sqrtf((float)hd);
    for (int l = 0; l < c->num_hidden_layers; l++) {
        const InkVisionLayer *L = &enc->layers[l];

        /* Pre-LN + Multi-Head Self-Attention */
        vit_layernorm(x, L->ln1_w, L->ln1_b, n_patch, d, c->layer_norm_eps, norm);
        vit_linear(norm, L->qkv_w, L->qkv_b, n_patch, d, 3 * d, qkv);

        for (int h = 0; h < n_head; h++) {
            int hoff = h * hd;
            for (int qi = 0; qi < n_patch; qi++) {
                const float *qv = qkv + (size_t)qi * (size_t)(3 * d) + (size_t)hoff;
                float mx = -1e30f;
                for (int ki = 0; ki < n_patch; ki++) {
                    const float *kv = qkv + (size_t)ki * (size_t)(3 * d) + (size_t)(d + hoff);
                    double dot = 0.0;
                    for (int j = 0; j < hd; j++) dot += (double)qv[j] * (double)kv[j];
                    float sc = (float)dot * attn_scale;
                    scores[ki] = sc;
                    if (sc > mx) mx = sc;
                }
                double sum = 0.0;
                for (int ki = 0; ki < n_patch; ki++) {
                    scores[ki] = expf(scores[ki] - mx);
                    sum += (double)scores[ki];
                }
                float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
                for (int ki = 0; ki < n_patch; ki++) scores[ki] *= inv_sum;

                float *ao = attn_out + (size_t)qi * (size_t)d + (size_t)hoff;
                for (int j = 0; j < hd; j++) ao[j] = 0.0f;
                for (int ki = 0; ki < n_patch; ki++) {
                    float w = scores[ki];
                    const float *vv = qkv + (size_t)ki * (size_t)(3 * d) + (size_t)(2 * d + hoff);
                    for (int j = 0; j < hd; j++) ao[j] += w * vv[j];
                }
            }
        }
        vit_linear(attn_out, L->out_w, L->out_b, n_patch, d, d, proj_out);
        for (size_t i = 0; i < (size_t)n_patch * (size_t)d; i++) x[i] += proj_out[i];

        /* Pre-LN + GELU MLP */
        vit_layernorm(x, L->ln2_w, L->ln2_b, n_patch, d, c->layer_norm_eps, norm);
        vit_linear(norm, L->fc1_w, L->fc1_b, n_patch, d, ff, mlp_hid);
        for (size_t i = 0; i < (size_t)n_patch * (size_t)ff; i++) mlp_hid[i] = vit_gelu(mlp_hid[i]);
        vit_linear(mlp_hid, L->fc2_w, L->fc2_b, n_patch, ff, d, proj_out);
        for (size_t i = 0; i < (size_t)n_patch * (size_t)d; i++) x[i] += proj_out[i];
    }

    /* 3. Post LayerNorm */
    vit_layernorm(x, enc->post_ln_w, enc->post_ln_b, n_patch, d, c->layer_norm_eps, norm);

    /* 4. 2x2 Spatial Token Merger: [mh, mw, merge, merge, d] -> [mh * mw, merge*merge*d] */
    for (int my = 0; my < mh; my++) {
        for (int mx = 0; mx < mw; mx++) {
            float *dst = merged + ((size_t)my * (size_t)mw + (size_t)mx) * (size_t)mdim;
            size_t off = 0;
            for (int sy = 0; sy < merge; sy++) {
                for (int sx = 0; sx < merge; sx++) {
                    int gy = my * merge + sy;
                    int gx = mx * merge + sx;
                    const float *src = norm + ((size_t)gy * (size_t)gw + (size_t)gx) * (size_t)d;
                    memcpy(dst + off, src, (size_t)d * sizeof(float));
                    off += (size_t)d;
                }
            }
        }
    }

    /* 5. 2-Layer GELU MLP Projector: [merge^2 * d] -> [projection_hidden_dim (4096)] -> [text_hidden_size (2304)] */
    vit_linear(merged, enc->proj_fc1_w, enc->proj_fc1_b, n_merged, mdim, proj_h, proj_mid);
    for (size_t i = 0; i < (size_t)n_merged * (size_t)proj_h; i++) proj_mid[i] = vit_gelu(proj_mid[i]);
    vit_linear(proj_mid, enc->proj_fc2_w, enc->proj_fc2_b, n_merged, proj_h, text_d, result);

    *out_embd     = result;
    *out_n_tokens = n_merged;
    result        = NULL;
    rc            = 0;

cleanup:
    free(img_f32); free(patches); free(x); free(pos); free(norm); free(qkv);
    free(attn_out); free(proj_out); free(mlp_hid); free(scores);
    free(merged); free(proj_mid); free(result);
    return rc;
}

/* ---- FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256 for Content-Addressed Tile Cache (IE-15) ---- */

static void secure_zero_mem(void *ptr, size_t len) {
    if (!ptr || len == 0) return;
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (size_t i = 0; i < len; i++) p[i] = 0;
}

static double ink_vision_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    uint32_t state[8];
    uint64_t bitcount;
    uint8_t  buf[64];
    size_t   buf_len;
} InkSha256Ctx;

static const uint32_t kInkSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void ink_sha256_transform(InkSha256Ctx *ctx, const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + kInkSha256K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void ink_sha256_init(InkSha256Ctx *ctx) {
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bitcount = 0;
    ctx->buf_len = 0;
}

static void ink_sha256_update(InkSha256Ctx *ctx, const uint8_t *data, size_t len) {
    ctx->bitcount += (uint64_t)len * 8u;
    size_t i = 0;
    if (ctx->buf_len > 0) {
        while (i < len && ctx->buf_len < 64) ctx->buf[ctx->buf_len++] = data[i++];
        if (ctx->buf_len == 64) {
            ink_sha256_transform(ctx, ctx->buf);
            ctx->buf_len = 0;
        }
    }
    while (i + 64 <= len) {
        ink_sha256_transform(ctx, data + i);
        i += 64;
    }
    while (i < len) ctx->buf[ctx->buf_len++] = data[i++];
}

static void ink_sha256_final(InkSha256Ctx *ctx, uint8_t out[32]) {
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56) {
        while (ctx->buf_len < 64) ctx->buf[ctx->buf_len++] = 0;
        ink_sha256_transform(ctx, ctx->buf);
        ctx->buf_len = 0;
    }
    while (ctx->buf_len < 56) ctx->buf[ctx->buf_len++] = 0;
    for (int i = 7; i >= 0; i--) {
        ctx->buf[56 + (7 - i)] = (uint8_t)((ctx->bitcount >> (i * 8)) & 0xffu);
    }
    ink_sha256_transform(ctx, ctx->buf);
    for (int i = 0; i < 8; i++) {
        out[i * 4]     = (uint8_t)((ctx->state[i] >> 24) & 0xffu);
        out[i * 4 + 1] = (uint8_t)((ctx->state[i] >> 16) & 0xffu);
        out[i * 4 + 2] = (uint8_t)((ctx->state[i] >> 8) & 0xffu);
        out[i * 4 + 3] = (uint8_t)(ctx->state[i] & 0xffu);
    }
    secure_zero_mem(ctx, sizeof *ctx);
}

static void ink_hmac_sha256(const uint8_t *key, size_t key_len,
                            const uint8_t *msg, size_t msg_len,
                            uint8_t out[32]) {
    uint8_t kblock[64];
    memset(kblock, 0, sizeof kblock);
    if (key_len > 64) {
        InkSha256Ctx kc;
        ink_sha256_init(&kc);
        ink_sha256_update(&kc, key, key_len);
        ink_sha256_final(&kc, kblock);
    } else if (key_len > 0) {
        memcpy(kblock, key, key_len);
    }
    uint8_t ipad[64], opad[64];
    for (int i = 0; i < 64; i++) {
        ipad[i] = kblock[i] ^ 0x36u;
        opad[i] = kblock[i] ^ 0x5cu;
    }
    uint8_t inner[32];
    InkSha256Ctx ic;
    ink_sha256_init(&ic);
    ink_sha256_update(&ic, ipad, 64);
    if (msg_len > 0) ink_sha256_update(&ic, msg, msg_len);
    ink_sha256_final(&ic, inner);

    InkSha256Ctx oc;
    ink_sha256_init(&oc);
    ink_sha256_update(&oc, opad, 64);
    ink_sha256_update(&oc, inner, 32);
    ink_sha256_final(&oc, out);

    secure_zero_mem(kblock, sizeof kblock);
    secure_zero_mem(ipad, sizeof ipad);
    secure_zero_mem(opad, sizeof opad);
    secure_zero_mem(inner, sizeof inner);
}

static void store_be64(uint8_t *dst, uint64_t v) {
    for (int i = 0; i < 8; i++) dst[i] = (uint8_t)((v >> ((7 - i) * 8)) & 0xffu);
}

static int keys_equal_ct(const uint8_t a[32], const uint8_t b[32]) {
    uint8_t diff = 0;
    for (int i = 0; i < 32; i++) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0;
}

int ink_vision_compute_patch_hmac(const uint8_t *tenant_salt, size_t salt_len,
                                  const uint8_t patch_sha256[32],
                                  uint8_t out_key[32]) {
    if (!tenant_salt || salt_len < 8 || salt_len > 64 || !patch_sha256 || !out_key) return 1;
    ink_hmac_sha256(tenant_salt, salt_len, patch_sha256, 32, out_key);
    return 0;
}

int ink_vision_compute_tile_key(const uint8_t *tenant_salt, size_t salt_len,
                                const void *patch_bytes, size_t patch_len,
                                int tile_y, int tile_x, int grid_h, int grid_w,
                                uint8_t out_key[32]) {
    if (!tenant_salt || salt_len < 8 || salt_len > 64 || !patch_bytes || patch_len == 0 || !out_key) return 1;
    if (grid_h < 1 || grid_h > 4096 || grid_w < 1 || grid_w > 4096) return 1;
    if (tile_y < 0 || tile_y >= grid_h || tile_x < 0 || tile_x >= grid_w) return 1;

    uint8_t patch_sha[32];
    InkSha256Ctx sc;
    ink_sha256_init(&sc);
    ink_sha256_update(&sc, (const uint8_t *)patch_bytes, patch_len);
    ink_sha256_final(&sc, patch_sha);

    uint8_t msg[80];
    memcpy(msg, "PSIONIC_VTILE001", 16);
    store_be64(msg + 16, (uint64_t)grid_h);
    store_be64(msg + 24, (uint64_t)grid_w);
    store_be64(msg + 32, (uint64_t)tile_y);
    store_be64(msg + 40, (uint64_t)tile_x);
    memcpy(msg + 48, patch_sha, 32);

    ink_hmac_sha256(tenant_salt, salt_len, msg, sizeof msg, out_key);
    secure_zero_mem(patch_sha, sizeof patch_sha);
    secure_zero_mem(msg, sizeof msg);
    return 0;
}

static int64_t tile_cache_effective_ttl(const InkVisionTileCache *cache) {
    if (!cache) return 0;
    if (cache->ttl_ms > 0) return cache->ttl_ms;
    return cache->zdr_mode ? INK_VISION_TILE_DEFAULT_TTL : 0;
}

static int tile_entry_expired(const InkVisionTileEntry *e, int64_t now_ms, int64_t eff_ttl) {
    if (eff_ttl <= 0) return 0;
    if (now_ms < e->created_ms) return 1;
    return (now_ms - e->created_ms) >= eff_ttl;
}

static void tile_entry_evict(InkVisionTileCache *cache, InkVisionTileEntry *e) {
    if (!e || !e->valid) return;
    if (cache->used_bytes >= e->byte_size) cache->used_bytes -= e->byte_size;
    else cache->used_bytes = 0;
    if (e->embd) {
        if (cache->zdr_mode) {
            secure_zero_mem(e->embd, e->byte_size);
            cache->total_zdr_zeroes++;
        }
        free(e->embd);
        e->embd = NULL;
    }
    secure_zero_mem(e->key, sizeof e->key);
    e->valid = 0;
    e->proj_dim = 0;
    e->byte_size = 0;
    e->created_ms = 0;
    e->lru_tick = 0;
    cache->total_evictions++;
}

int ink_vision_tile_cache_init(InkVisionTileCache *cache, int max_slots,
                               size_t max_bytes, int zdr_mode, int64_t ttl_ms) {
    if (!cache || ttl_ms < 0) return 1;
    memset(cache, 0, sizeof *cache);
    int cap = (max_slots > 0) ? max_slots : 2048;
    cache->entries = (InkVisionTileEntry *)calloc((size_t)cap, sizeof(InkVisionTileEntry));
    if (!cache->entries) return 1;
    cache->capacity = cap;
    cache->max_bytes = max_bytes;
    cache->zdr_mode = zdr_mode ? 1 : 0;
    cache->ttl_ms = ttl_ms;
    return 0;
}

int ink_vision_tile_cache_sweep_expired(InkVisionTileCache *cache, int64_t now_ms) {
    if (!cache || !cache->entries || now_ms < 0) return -1;
    int64_t eff_ttl = tile_cache_effective_ttl(cache);
    int evicted = 0;
    for (int i = 0; i < cache->capacity; i++) {
        if (cache->entries[i].valid && tile_entry_expired(&cache->entries[i], now_ms, eff_ttl)) {
            tile_entry_evict(cache, &cache->entries[i]);
            evicted++;
        }
    }
    return evicted;
}

void ink_vision_tile_cache_zero_and_free(InkVisionTileCache *cache) {
    if (!cache) return;
    if (cache->entries) {
        for (int i = 0; i < cache->capacity; i++) {
            InkVisionTileEntry *e = &cache->entries[i];
            if (e->embd) {
                secure_zero_mem(e->embd, e->byte_size);
                free(e->embd);
                e->embd = NULL;
                cache->total_zdr_zeroes++;
            }
            secure_zero_mem(e->key, sizeof e->key);
            e->valid = 0;
        }
        free(cache->entries);
    }
    memset(cache, 0, sizeof *cache);
}

static const float *tile_cache_lookup(InkVisionTileCache *cache, const uint8_t key[32],
                                      int want_proj_dim, int64_t now_ms) {
    if (!cache || !cache->entries || cache->max_bytes == 0) return NULL;
    int64_t eff_ttl = tile_cache_effective_ttl(cache);
    for (int i = 0; i < cache->capacity; i++) {
        InkVisionTileEntry *e = &cache->entries[i];
        if (!e->valid) continue;
        if (tile_entry_expired(e, now_ms, eff_ttl)) {
            tile_entry_evict(cache, e);
            continue;
        }
        if (e->proj_dim == want_proj_dim && keys_equal_ct(e->key, key)) {
            e->lru_tick = ++cache->lru_clock;
            cache->total_hits++;
            return e->embd;
        }
    }
    cache->total_misses++;
    return NULL;
}

static int tile_cache_insert(InkVisionTileCache *cache, const uint8_t key[32],
                             const float *embd, int proj_dim, int64_t now_ms) {
    if (!cache || !cache->entries || !embd || proj_dim <= 0) return 1;
    size_t nbytes = (size_t)proj_dim * sizeof(float);
    if (cache->max_bytes == 0 || nbytes > cache->max_bytes) return 1;
    int64_t eff_ttl = tile_cache_effective_ttl(cache);

    for (int i = 0; i < cache->capacity; i++) {
        InkVisionTileEntry *e = &cache->entries[i];
        if (e->valid && (tile_entry_expired(e, now_ms, eff_ttl) || keys_equal_ct(e->key, key))) {
            tile_entry_evict(cache, e);
        }
    }

    for (;;) {
        int free_slot = -1;
        for (int i = 0; i < cache->capacity; i++) {
            if (!cache->entries[i].valid) { free_slot = i; break; }
        }
        if (free_slot >= 0 && cache->used_bytes + nbytes <= cache->max_bytes) {
            float *copy = (float *)malloc(nbytes);
            if (!copy) return 1;
            memcpy(copy, embd, nbytes);
            InkVisionTileEntry *e = &cache->entries[free_slot];
            e->valid = 1;
            memcpy(e->key, key, 32);
            e->proj_dim = proj_dim;
            e->byte_size = nbytes;
            e->created_ms = now_ms;
            e->lru_tick = ++cache->lru_clock;
            e->embd = copy;
            cache->used_bytes += nbytes;
            return 0;
        }
        int victim = -1;
        for (int i = 0; i < cache->capacity; i++) {
            if (cache->entries[i].valid) {
                if (victim < 0 || cache->entries[i].lru_tick < cache->entries[victim].lru_tick) {
                    victim = i;
                }
            }
        }
        if (victim < 0) return 1;
        tile_entry_evict(cache, &cache->entries[victim]);
    }
}

/* Encode one 2x2 merged tile (merge*merge native 20x20 patches) through the ViT stack + 2x2 merger + 2-layer MLP projector. */
static void vit_encode_single_tile(const InkVisionEncoder *enc,
                                   const float *tile_patches, /* [n_tp, pdim] */
                                   const float *tile_pos,     /* [n_tp, d] */
                                   float *x, float *norm, float *qkv, float *attn_out,
                                   float *proj_out, float *mlp_hid, float *scores,
                                   float *merged_buf, float *proj_mid,
                                   float *out_tile_embd /* [text_d] */) {
    const InkVisionConfig *c = &enc->cfg;
    int merge = c->adapter_merge_size;
    int n_tp = merge * merge;
    int d = c->hidden_size;
    int ff = c->intermediate_size;
    int n_head = c->num_attention_heads;
    int hd = d / n_head;
    int pdim = c->native_patch_size * c->native_patch_size * 3;
    int mdim = n_tp * d;
    int proj_h = c->projection_hidden_dim;
    int text_d = c->text_hidden_size;

    vit_linear(tile_patches, enc->patch_w, enc->patch_b, n_tp, pdim, d, x);
    for (size_t i = 0; i < (size_t)n_tp * (size_t)d; i++) x[i] += tile_pos[i];

    float attn_scale = 1.0f / sqrtf((float)hd);
    for (int l = 0; l < c->num_hidden_layers; l++) {
        const InkVisionLayer *L = &enc->layers[l];
        vit_layernorm(x, L->ln1_w, L->ln1_b, n_tp, d, c->layer_norm_eps, norm);
        vit_linear(norm, L->qkv_w, L->qkv_b, n_tp, d, 3 * d, qkv);

        for (int h = 0; h < n_head; h++) {
            int hoff = h * hd;
            for (int qi = 0; qi < n_tp; qi++) {
                const float *qv = qkv + (size_t)qi * (size_t)(3 * d) + (size_t)hoff;
                float mx = -1e30f;
                for (int ki = 0; ki < n_tp; ki++) {
                    const float *kv = qkv + (size_t)ki * (size_t)(3 * d) + (size_t)(d + hoff);
                    double dot = 0.0;
                    for (int j = 0; j < hd; j++) dot += (double)qv[j] * (double)kv[j];
                    float sc = (float)dot * attn_scale;
                    scores[ki] = sc;
                    if (sc > mx) mx = sc;
                }
                double sum = 0.0;
                for (int ki = 0; ki < n_tp; ki++) {
                    scores[ki] = expf(scores[ki] - mx);
                    sum += (double)scores[ki];
                }
                float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
                for (int ki = 0; ki < n_tp; ki++) scores[ki] *= inv_sum;

                float *ao = attn_out + (size_t)qi * (size_t)d + (size_t)hoff;
                for (int j = 0; j < hd; j++) ao[j] = 0.0f;
                for (int ki = 0; ki < n_tp; ki++) {
                    float w = scores[ki];
                    const float *vv = qkv + (size_t)ki * (size_t)(3 * d) + (size_t)(2 * d + hoff);
                    for (int j = 0; j < hd; j++) ao[j] += w * vv[j];
                }
            }
        }
        vit_linear(attn_out, L->out_w, L->out_b, n_tp, d, d, proj_out);
        for (size_t i = 0; i < (size_t)n_tp * (size_t)d; i++) x[i] += proj_out[i];

        vit_layernorm(x, L->ln2_w, L->ln2_b, n_tp, d, c->layer_norm_eps, norm);
        vit_linear(norm, L->fc1_w, L->fc1_b, n_tp, d, ff, mlp_hid);
        for (size_t i = 0; i < (size_t)n_tp * (size_t)ff; i++) mlp_hid[i] = vit_gelu(mlp_hid[i]);
        vit_linear(mlp_hid, L->fc2_w, L->fc2_b, n_tp, ff, d, proj_out);
        for (size_t i = 0; i < (size_t)n_tp * (size_t)d; i++) x[i] += proj_out[i];
    }

    vit_layernorm(x, enc->post_ln_w, enc->post_ln_b, n_tp, d, c->layer_norm_eps, norm);
    memcpy(merged_buf, norm, (size_t)mdim * sizeof(float));
    vit_linear(merged_buf, enc->proj_fc1_w, enc->proj_fc1_b, 1, mdim, proj_h, proj_mid);
    for (int i = 0; i < proj_h; i++) proj_mid[i] = vit_gelu(proj_mid[i]);
    vit_linear(proj_mid, enc->proj_fc2_w, enc->proj_fc2_b, 1, proj_h, text_d, out_tile_embd);
}

int ink_vision_encode_rgb_cached(const InkVisionEncoder *enc,
                                 InkVisionTileCache *cache,
                                 const uint8_t *tenant_salt, size_t salt_len,
                                 int64_t now_ms, int cache_prompt,
                                 const uint8_t *rgb, int width, int height,
                                 float **out_embd, int *out_n_tokens,
                                 InkVisionCacheStats *out_stats,
                                 char *err, size_t err_cap) {
    if (out_embd) *out_embd = NULL;
    if (out_n_tokens) *out_n_tokens = 0;
    if (out_stats) memset(out_stats, 0, sizeof *out_stats);
    if (!enc || !enc->initialized || !rgb || !out_embd || !out_n_tokens) {
        if (err && err_cap) snprintf(err, err_cap, "invalid arguments to ink_vision_encode_rgb_cached");
        return 1;
    }
    if (cache && cache_prompt && (!tenant_salt || salt_len < 8 || salt_len > 64)) {
        if (err && err_cap) snprintf(err, err_cap, "tenant_salt must be 8..64 bytes when tile caching is enabled");
        return 1;
    }
    if (ps_image_validate_inkling_dims(width, height, err, err_cap) != 0) {
        return 1;
    }

    double t0 = ink_vision_now_ms();
    const InkVisionConfig *c = &enc->cfg;
    int dst_w = 0, dst_h = 0;
    if (ps_image_smart_dims(width, height, c->native_patch_size, c->adapter_merge_size,
                            PS_IMG_INKLING_MIN_DIM, PS_IMG_INKLING_MAX_DIM, &dst_w, &dst_h) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "failed computing Inkling vision grid dims");
        return 1;
    }

    int gh = dst_h / c->native_patch_size;
    int gw = dst_w / c->native_patch_size;
    int n_patch = gh * gw;
    int merge = c->adapter_merge_size;
    int mh = gh / merge;
    int mw = gw / merge;
    int n_merged = mh * mw;
    int n_tp = merge * merge;
    int d = c->hidden_size;
    int ff = c->intermediate_size;
    int pdim = c->native_patch_size * c->native_patch_size * 3;
    int mdim = n_tp * d;
    int proj_h = c->projection_hidden_dim;
    int text_d = c->text_hidden_size;

    float *img_f32     = (float *)malloc((size_t)dst_h * (size_t)dst_w * 3u * sizeof(float));
    float *patches     = (float *)malloc((size_t)n_patch * (size_t)pdim * sizeof(float));
    float *pos         = (float *)malloc((size_t)n_patch * (size_t)d * sizeof(float));
    float *tile_patch  = (float *)malloc((size_t)n_tp * (size_t)pdim * sizeof(float));
    float *tile_pos    = (float *)malloc((size_t)n_tp * (size_t)d * sizeof(float));
    float *x           = (float *)malloc((size_t)n_tp * (size_t)d * sizeof(float));
    float *norm        = (float *)malloc((size_t)n_tp * (size_t)d * sizeof(float));
    float *qkv         = (float *)malloc((size_t)n_tp * 3u * (size_t)d * sizeof(float));
    float *attn_out    = (float *)malloc((size_t)n_tp * (size_t)d * sizeof(float));
    float *proj_out    = (float *)malloc((size_t)n_tp * (size_t)d * sizeof(float));
    float *mlp_hid     = (float *)malloc((size_t)n_tp * (size_t)ff * sizeof(float));
    float *scores      = (float *)malloc((size_t)n_tp * sizeof(float));
    float *merged_buf  = (float *)malloc((size_t)mdim * sizeof(float));
    float *proj_mid    = (float *)malloc((size_t)proj_h * sizeof(float));
    float *result      = (float *)malloc((size_t)n_merged * (size_t)text_d * sizeof(float));

    if (!img_f32 || !patches || !pos || !tile_patch || !tile_pos || !x || !norm || !qkv ||
        !attn_out || !proj_out || !mlp_hid || !scores || !merged_buf || !proj_mid || !result) {
        free(img_f32); free(patches); free(pos); free(tile_patch); free(tile_pos);
        free(x); free(norm); free(qkv); free(attn_out); free(proj_out);
        free(mlp_hid); free(scores); free(merged_buf); free(proj_mid); free(result);
        if (err && err_cap) snprintf(err, err_cap, "oom in ink_vision_encode_rgb_cached");
        return 1;
    }

    int rc = 1;
    if (ps_image_resize_bilinear_rgb_f32(rgb, width, height, dst_w, dst_h,
                                         enc->img_mean, enc->img_std, img_f32) != 0 ||
        ps_image_extract_patches_f32(img_f32, dst_h, dst_w, c->native_patch_size,
                                     patches, &gh, &gw) != 0 ||
        ink_vision_interpolate_posemb(enc->pos_embd, c->posemb_grid_size, d, gh, gw, pos) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "vision preprocessing failed");
        goto cleanup;
    }

    int use_cache = (cache != NULL && cache_prompt != 0);
    int hit_tiles = 0;
    int dirty_tiles = 0;

    for (int my = 0; my < mh; my++) {
        for (int mx = 0; mx < mw; mx++) {
            int tile_idx = my * mw + mx;
            float *dst_embd = result + (size_t)tile_idx * (size_t)text_d;

            /* Gather 2x2 block of native 20x20 patches */
            int tp = 0;
            for (int sy = 0; sy < merge; sy++) {
                for (int sx = 0; sx < merge; sx++) {
                    int gy = my * merge + sy;
                    int gx = mx * merge + sx;
                    int p_idx = gy * gw + gx;
                    memcpy(tile_patch + (size_t)tp * (size_t)pdim,
                           patches + (size_t)p_idx * (size_t)pdim,
                           (size_t)pdim * sizeof(float));
                    memcpy(tile_pos + (size_t)tp * (size_t)d,
                           pos + (size_t)p_idx * (size_t)d,
                           (size_t)d * sizeof(float));
                    tp++;
                }
            }

            uint8_t tile_key[32];
            if (use_cache) {
                if (ink_vision_compute_tile_key(tenant_salt, salt_len,
                                                tile_patch, (size_t)n_tp * (size_t)pdim * sizeof(float),
                                                my, mx, mh, mw, tile_key) == 0) {
                    const float *cached = tile_cache_lookup(cache, tile_key, text_d, now_ms);
                    if (cached) {
                        memcpy(dst_embd, cached, (size_t)text_d * sizeof(float));
                        hit_tiles++;
                        continue;
                    }
                }
            }

            /* Dirty tile: run ViT layers + 2x2 merger + 2-layer GELU MLP projector only on this 2x2 block */
            dirty_tiles++;
            vit_encode_single_tile(enc, tile_patch, tile_pos,
                                   x, norm, qkv, attn_out, proj_out, mlp_hid, scores,
                                   merged_buf, proj_mid, dst_embd);

            if (use_cache) {
                (void)tile_cache_insert(cache, tile_key, dst_embd, text_d, now_ms);
                secure_zero_mem(tile_key, sizeof tile_key);
            }
        }
    }

    if (out_stats) {
        out_stats->n_tiles = n_merged;
        out_stats->hit_tiles = hit_tiles;
        out_stats->dirty_tiles = dirty_tiles;
        out_stats->reuse_bps = (n_merged > 0) ? ((hit_tiles * 10000) / n_merged) : 0;
        out_stats->elapsed_ms = ink_vision_now_ms() - t0;
    }

    *out_embd     = result;
    *out_n_tokens = n_merged;
    result        = NULL;
    rc            = 0;

cleanup:
    free(img_f32); free(patches); free(pos); free(tile_patch); free(tile_pos);
    free(x); free(norm); free(qkv); free(attn_out); free(proj_out);
    free(mlp_hid); free(scores); free(merged_buf); free(proj_mid); free(result);
    return rc;
}

int ink_vision_build_prefill_override(int total_tokens, int image_token_offset,
                                      const float *vis_embd, int n_vis_tokens, int text_hidden_size,
                                      uint8_t *out_has_embd_mask, float *out_embd_overrides) {
    if (total_tokens <= 0 || image_token_offset < 0 || n_vis_tokens <= 0 || text_hidden_size <= 0) return 1;
    if (!vis_embd || !out_has_embd_mask || !out_embd_overrides) return 1;
    if (image_token_offset + n_vis_tokens > total_tokens) return 1;

    memset(out_has_embd_mask, 0, (size_t)total_tokens);
    memset(out_embd_overrides, 0, (size_t)total_tokens * (size_t)text_hidden_size * sizeof(float));
    for (int i = 0; i < n_vis_tokens; i++) {
        out_has_embd_mask[image_token_offset + i] = 1u;
        memcpy(out_embd_overrides + (size_t)(image_token_offset + i) * (size_t)text_hidden_size,
               vis_embd + (size_t)i * (size_t)text_hidden_size,
               (size_t)text_hidden_size * sizeof(float));
    }
    return 0;
}
