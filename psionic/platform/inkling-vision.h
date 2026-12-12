/* Firm reason: 5 (23-layer inkling2_vision ViT encoder with bilinear 2D posemb interpolation, 2x2 spatial merger, 4096->2304 MLP projector, and direct InkSafetensors weight loading). */
#ifndef PSIONIC_INKLING_VISION_H
#define PSIONIC_INKLING_VISION_H

#include "inkling-safetensors.h"
#include "psionic-image-io.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float *ln1_w;  /* [d] */
    float *ln1_b;  /* [d] */
    float *qkv_w;  /* [3*d, d] */
    float *qkv_b;  /* [3*d] */
    float *out_w;  /* [d, d] */
    float *out_b;  /* [d] */
    float *ln2_w;  /* [d] */
    float *ln2_b;  /* [d] */
    float *fc1_w;  /* [ff, d] */
    float *fc1_b;  /* [ff] */
    float *fc2_w;  /* [d, ff] */
    float *fc2_b;  /* [d] */
} InkVisionLayer;

typedef struct {
    InkVisionConfig  cfg;
    float           *patch_w;    /* [d, patch * patch * 3] */
    float           *patch_b;    /* [d] */
    float           *pos_embd;   /* [posemb_grid_size * posemb_grid_size, d] */
    InkVisionLayer  *layers;     /* [num_hidden_layers] */
    float           *post_ln_w;  /* [d] */
    float           *post_ln_b;  /* [d] */
    float           *proj_fc1_w; /* [projection_hidden_dim, merge*merge*d] */
    float           *proj_fc1_b; /* [projection_hidden_dim] */
    float           *proj_fc2_w; /* [text_hidden_size, projection_hidden_dim] */
    float           *proj_fc2_b; /* [text_hidden_size] */
    float            img_mean[3];
    float            img_std[3];
    int              initialized;
} InkVisionEncoder;

/* Populate default 23-layer inkling2_vision ViT configuration (d=1024, heads=16, mlp_ratio=4.0,
   patch=20, merge=2, proj=4096->2304, posemb_grid=32, eps=1e-5). */
void ink_vision_default_config(InkVisionConfig *cfg);

/* Allocate an initialized encoder for cfg (LayerNorm weights=1, biases=0, projections=0). */
int  ink_vision_init_empty(const InkVisionConfig *cfg, InkVisionEncoder *enc,
                           char *err, size_t err_cap);

/* Load inkling2_vision ViT + projector weights directly from an open InkSafetensors archive. */
int  ink_vision_init_from_safetensors(const InkSafetensors *st, InkVisionEncoder *enc,
                                      char *err, size_t err_cap);

void ink_vision_free(InkVisionEncoder *enc);

/* Bilinear 2D interpolation of positional embeddings [grid_size, grid_size, dim] -> [dst_h, dst_w, dim]. */
int  ink_vision_interpolate_posemb(const float *pos_embd, int grid_size, int dim,
                                   int dst_h, int dst_w, float *out_pos);

/* End-to-end CPU/reference forward pass:
   Validates [40..4096] px bounds, snaps dims to (patch * merge), resizes & normalizes RGB,
   extracts patches, runs ViT layers + 2x2 spatial merger + 2-layer GELU MLP projector, and
   returns freshly allocated *out_embd of shape [*out_n_tokens, cfg.text_hidden_size].
   Caller owns *out_embd and must free() it. */
int  ink_vision_encode_rgb(const InkVisionEncoder *enc,
                           const uint8_t *rgb, int width, int height,
                           float **out_embd, int *out_n_tokens,
                           char *err, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_INKLING_VISION_H */
