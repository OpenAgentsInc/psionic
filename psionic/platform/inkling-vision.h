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
    float *ln1_w;     /* [d] */
    float *ln1_b;     /* [d] */
    float *qkv_w;     /* [3*d, d] */
    float *qkv_b;     /* [3*d] */
    float *out_w;     /* [d, d] */
    float *out_b;     /* [d] */
    float *ls1_gamma; /* [d] LayerScale 1 (1.0 when absent) */
    float *ln2_w;     /* [d] */
    float *ln2_b;     /* [d] */
    float *fc1_w;     /* [ff, d] */
    float *fc1_b;     /* [ff] */
    float *fc2_w;     /* [d, ff] */
    float *fc2_b;     /* [d] */
    float *ls2_gamma; /* [d] LayerScale 2 (1.0 when absent) */
} InkVisionLayer;

typedef struct {
    InkVisionConfig  cfg;
    float           *cls_embd;     /* [d] optional CLS token */
    float           *cls_pos_embd; /* [d] optional CLS position embedding */
    float           *patch_w;      /* [d, patch * patch * 3] */
    float           *patch_b;      /* [d] */
    float           *pos_embd;     /* [posemb_grid_size * posemb_grid_size, d] */
    float           *pre_ln_w;     /* [d] ln_pre weight */
    float           *pre_ln_b;     /* [d] ln_pre bias */
    InkVisionLayer  *layers;       /* [num_hidden_layers] */
    float           *post_ln_w;    /* [d] */
    float           *post_ln_b;    /* [d] */
    float           *proj_fc1_w;   /* [projection_hidden_dim, merge*merge*d] */
    float           *proj_fc1_b;   /* [projection_hidden_dim] */
    float           *proj_fc2_w;   /* [text_hidden_size, projection_hidden_dim] */
    float           *proj_fc2_b;   /* [text_hidden_size] */
    float            img_mean[3];
    float            img_std[3];
    int              has_cls_token;
    int              has_pre_ln;
    int              has_post_ln;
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

/* Load inkling2_vision ViT + projector weights from a GGUF mmproj archive
   (e.g. mmproj-Inkling-2-Mini-BF16.gguf or mmproj-Inkling-2-Mini-Q8_0.gguf; supports F32/F16/BF16/Q8_0). */
int  ink_vision_init_from_mmproj_gguf(const char *gguf_path, int text_hidden_size,
                                      InkVisionEncoder *enc, char *err, size_t err_cap);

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

/* ---- Content-Addressed Tile-Hash VLM Screenshot Prefix Cache (IE-15) ---- */

#define INK_VISION_TILE_KEY_BYTES   32
#define INK_VISION_TILE_DEFAULT_TTL 300000

typedef struct {
    int      valid;
    uint8_t  key[INK_VISION_TILE_KEY_BYTES];
    int      proj_dim;
    size_t   byte_size;
    int64_t  created_ms;
    uint64_t lru_tick;
    float   *embd; /* [proj_dim] projected 2x2-merged tile embedding */
} InkVisionTileEntry;

typedef struct {
    InkVisionTileEntry *entries;
    int                 capacity;
    size_t              max_bytes;
    size_t              used_bytes;
    int                 zdr_mode;
    int64_t             ttl_ms;
    uint64_t            lru_clock;
    uint64_t            total_hits;
    uint64_t            total_misses;
    uint64_t            total_evictions;
    uint64_t            total_zdr_zeroes;
} InkVisionTileCache;

typedef struct {
    int    n_tiles;
    int    hit_tiles;
    int    dirty_tiles;
    int    reuse_bps;      /* 0..10000 (8500 = 85.00% cached visual tokens) */
    double elapsed_ms;
} InkVisionCacheStats;

/* Initialize a bounded LRU tile cache (max_slots <= 0 defaults to 2048; zdr_mode enforces TTL + explicit memory zeroing). */
int  ink_vision_tile_cache_init(InkVisionTileCache *cache, int max_slots,
                                size_t max_bytes, int zdr_mode, int64_t ttl_ms);

/* Sweep expired tiles (zeroing keys and float buffers before freeing under --zdr). Returns evicted count. */
int  ink_vision_tile_cache_sweep_expired(InkVisionTileCache *cache, int64_t now_ms);

/* Securely zero every cached key and float embedding buffer and release all allocations. */
void ink_vision_tile_cache_zero_and_free(InkVisionTileCache *cache);

/* Compute HMAC-SHA256(tenant_salt, patch_sha256) matching psionic/lib/vision-cache.coax. */
int  ink_vision_compute_patch_hmac(const uint8_t *tenant_salt, size_t salt_len,
                                   const uint8_t patch_sha256[32],
                                   uint8_t out_key[32]);

/* Compute position-bound tile key:
   HMAC-SHA256(tenant_salt, "PSIONIC_VTILE001" || be64(grid_h) || be64(grid_w) || be64(tile_y) || be64(tile_x) || SHA256(patch_bytes)). */
int  ink_vision_compute_tile_key(const uint8_t *tenant_salt, size_t salt_len,
                                 const void *patch_bytes, size_t patch_len,
                                 int tile_y, int tile_x, int grid_h, int grid_w,
                                 uint8_t out_key[32]);

/* Tile-cached 2x2-merged ViT forward pass for consecutive agent screenshots:
   Hashes each 2x2 block of 20x20 patches by HMAC-SHA256(tenant_salt, tile_header || patch_sha256),
   reuses cached projected embeddings for clean tiles, and recomputes only dirty tiles.
   Output *out_embd has shape [*out_n_tokens, enc->cfg.text_hidden_size], ready for ink_prefill_embd_override.
   When cache == NULL or cache_prompt == 0, computes every tile fresh (bit-exact reference oracle). */
int  ink_vision_encode_rgb_cached(const InkVisionEncoder *enc,
                                  InkVisionTileCache *cache,
                                  const uint8_t *tenant_salt, size_t salt_len,
                                  int64_t now_ms, int cache_prompt,
                                  const uint8_t *rgb, int width, int height,
                                  float **out_embd, int *out_n_tokens,
                                  InkVisionCacheStats *out_stats,
                                  char *err, size_t err_cap);

/* Build [total_tokens, text_hidden_size] embedding override buffer and mask ready for ink_prefill_embd_override,
   placing vis_embd[0..n_vis_tokens) starting at image_token_offset. */
int  ink_vision_build_prefill_override(int total_tokens, int image_token_offset,
                                       const float *vis_embd, int n_vis_tokens, int text_hidden_size,
                                       uint8_t *out_has_embd_mask, float *out_embd_overrides);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_INKLING_VISION_H */
