/* Firm reason: 5 (modular multimodal request extractor, tile-cached Inkling2 ViT prompt token expander, and vision health state for psionic-inkling-serve). */
#ifndef PSIONIC_INKLING_VISION_SERVE_H
#define PSIONIC_INKLING_VISION_SERVE_H

#include "inkling-vision.h"
#include "psionic-image-io.h"
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef CRITICAL_SECTION InkVisMutex;
#else
#include <pthread.h>
typedef pthread_mutex_t InkVisMutex;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define INK_SERVE_MAX_IMAGES 8

typedef struct {
    int                 loaded;
    int                 zdr_mode;
    char                source_path[512];
    InkVisionEncoder    enc;
    InkVisionTileCache  tile_cache;
    InkVisMutex         mu;
    int                 mu_init;
} InkServeVision;

typedef struct {
    int                  n_images;
    float               *embds[INK_SERVE_MAX_IMAGES];
    int                  n_tokens[INK_SERVE_MAX_IMAGES];
    InkVisionCacheStats  stats[INK_SERVE_MAX_IMAGES];
    int                  total_vis_tokens;
    int                  total_hit_tiles;
    int                  total_dirty_tiles;
} InkServeVisionPlan;

/* Initialize vision encoder & tile cache from explicit --mmproj / --vision path, or auto-discover
   mmproj*.gguf / vision.safetensors beside model_path when explicit_path is NULL/empty.
   Returns 0 on success (including when explicit_path is NULL and no vision file is beside model_path:
   v->loaded remains 0). Returns non-zero if explicit_path was provided and failed to load. */
int  ink_serve_vision_init(InkServeVision *v,
                           const char *explicit_path,
                           const char *model_path,
                           int text_hidden_size,
                           int zdr_mode,
                           int64_t ttl_ms,
                           char *err, size_t err_cap);

void ink_serve_vision_free(InkServeVision *v);

/* Sweep expired tile cache entries (zeroing memory under --zdr). */
int  ink_serve_vision_sweep_expired(InkServeVision *v, int64_t now_ms);

/* Extract all data:image/<mime>;base64,... parts from a /v1/chat/completions or /v1/responses JSON body
   and encode them through InkVisionEncoder + InkVisionTileCache (salted by tenant_salt).
   Returns:
     0  on success (plan->n_images == 0 for pure text, > 0 for vision turns)
    -2  when image parts are present on a text-only server (!v->loaded)
    -3  when unsupported audio/video content parts are present
    -1  on malformed image URI, out-of-bounds dimensions, or decode failure (sets err) */
int  ink_serve_vision_prepare_json(InkServeVision *v,
                                   const char *json_body, size_t json_len,
                                   const uint8_t *tenant_salt, size_t salt_len,
                                   int64_t now_ms, int cache_prompt,
                                   InkServeVisionPlan *out_plan,
                                   char *err, size_t err_cap);

void ink_serve_vision_plan_free(InkServeVisionPlan *plan);

/* Expand each tok_image_placeholder occurrence k in [toks, n_prompt) into plan->n_tokens[k]
   copies of tok_image_placeholder and emit matching [out_n * text_hidden_size] embd_overrides
   and [out_n] has_embd_mask ready for ink_prefill_embd_override().
   Caller owns *out_toks, *out_embd_overrides, and *out_has_embd_mask (free with free()). */
int  ink_serve_vision_expand_tokens(const InkServeVisionPlan *plan,
                                    int text_hidden_size,
                                    int32_t tok_image_placeholder,
                                    int max_ctx,
                                    const int32_t *in_toks, int in_n_prompt,
                                    int32_t **out_toks, int *out_n_prompt,
                                    float **out_embd_overrides,
                                    uint8_t **out_has_embd_mask,
                                    char *err, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_INKLING_VISION_SERVE_H */
