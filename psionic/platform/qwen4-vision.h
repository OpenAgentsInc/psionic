/* Standalone Qwen4 multimodal vision encoder runtime (`mmproj` `qwen3vl_merger`),
   PNG/JPEG/PPM/BMP/data-URL decoder, Pillow-exact 22-bit fixed-point bicubic
   resizer, smart_resize, 3D interleaved M-RoPE position planner, and Layer-1
   PLE stand-in token helpers for Psionic Qwen4. */
#ifndef PSIONIC_QWEN4_VISION_H
#define PSIONIC_QWEN4_VISION_H

#include "qwen4-gguf.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical Qwen4 multimodal control & placeholder token IDs. */
#define QWEN4_VISION_START_TOKEN    248053
#define QWEN4_VISION_END_TOKEN      248054
#define QWEN4_IMAGE_PAD_TOKEN       248056
#define QWEN4_VIDEO_PAD_TOKEN       248057

/* Default Qwen4VLProcessor pixel budgets (`preprocessor_config.json` & `video_preprocessor_config.json`). */
#define QWEN4_VIS_IMAGE_MIN_PIXELS  65536LL
#define QWEN4_VIS_IMAGE_MAX_PIXELS  16777216LL
#define QWEN4_VIS_VIDEO_MIN_PIXELS  4096LL
#define QWEN4_VIS_VIDEO_MAX_PIXELS  25165824LL

/* Strict input & decode safety limits. */
#define QWEN4_VIS_MAX_INPUT_BYTES   (64ULL * 1024ULL * 1024ULL)
#define QWEN4_VIS_MAX_DECODE_DIM    16384
#define QWEN4_VIS_MAX_RAW_PIXELS    (64ULL * 1024ULL * 1024ULL)
#define QWEN4_VIS_MAX_ASPECT_RATIO  200LL

/* Codes 0..8 match Q4VisionStatus in psionic/lib/qwen4/vision.coax. */
typedef enum {
    QWEN4_VISION_OK               = 0,
    QWEN4_VISION_BAD_DIMS         = 1,
    QWEN4_VISION_BAD_FACTOR       = 2,
    QWEN4_VISION_BAD_PIXEL_BUDGET = 3,
    QWEN4_VISION_BAD_ASPECT       = 4,
    QWEN4_VISION_BAD_TOKEN_STREAM = 5,
    QWEN4_VISION_GRID_MISMATCH    = 6,
    QWEN4_VISION_BAD_PLE          = 7,
    QWEN4_VISION_BAD_MMPROJ       = 8,
    QWEN4_VISION_BAD_IMAGE        = 9,
    QWEN4_VISION_BAD_BASE64       = 10,
    QWEN4_VISION_LIMIT_EXCEEDED   = 11,
    QWEN4_VISION_IO               = 12
} Qwen4VisionCode;

typedef struct {
    int64_t resized_height;
    int64_t resized_width;
    int64_t padded_frames;
    int64_t grid_t;
    int64_t grid_h;
    int64_t grid_w;
    int64_t merged_h;
    int64_t merged_w;
    int64_t n_patches;
    int64_t n_vis_tokens;
} Qwen4VisionGrid;

typedef struct {
    int64_t merged_t;
    int64_t merged_h;
    int64_t merged_w;
    int     is_video;
} Qwen4VisionSpan;

typedef struct {
    int64_t n_tokens;
    int64_t n_visual_spans;
    int64_t n_visual_tokens;
    int64_t next_pos;
    int64_t position_delta;
} Qwen4MropePlan;

typedef struct {
    uint8_t *rgb;    /* Owned RGB888 buffer of length (size_t)width * height * 3 */
    int      width;
    int      height;
} Qwen4ImageRGB;

typedef struct {
    float *ln1_w;       /* [d] */
    float *ln1_b;       /* [d] */
    float *qkv_w;       /* [3*d, d] */
    float *qkv_b;       /* [3*d] */
    float *out_w;       /* [d, d] */
    float *out_b;       /* [d] */
    float *ln2_w;       /* [d] */
    float *ln2_b;       /* [d] */
    float *ffn_up_w;    /* [ff, d] */
    float *ffn_up_b;    /* [ff] */
    float *ffn_down_w;  /* [d, ff] */
    float *ffn_down_b;  /* [d] */
} Qwen4VisionLayerF32;

typedef struct {
    Qwen4VisionHParams  hp;
    int64_t             head_dim;
    int64_t             temporal_patch_size;
    int64_t             pos_grid_side;
    float               rope_freq_base;

    /* Single contiguous page-aligned F32 weight arena for all ViT + merger parameters */
    float              *weight_arena;
    size_t              weight_arena_floats;
    size_t              weight_arena_bytes;
    void               *backend_ctx;   /* Optional Apple Metal+MPS GPU context (NULL on CPU fallback) */

    float              *patch_w0;      /* [d, 3 * ps * ps] */
    float              *patch_w1;      /* [d, 3 * ps * ps] */
    float              *patch_w_sum;   /* [d, 3 * ps * ps] = patch_w0 + patch_w1 for single-frame images */
    float              *patch_b;       /* [d] */
    float              *pos_embd;      /* [pos_grid_side * pos_grid_side, d] */
    Qwen4VisionLayerF32 layers[QWEN4_MAX_VIS_LAYERS];
    float              *post_ln_w;     /* [d] */
    float              *post_ln_b;     /* [d] */
    float              *mm_0_w;        /* [4*d, 4*d] */
    float              *mm_0_b;        /* [4*d] */
    float              *mm_2_w;        /* [proj_dim, 4*d] */
    float              *mm_2_b;        /* [proj_dim] */
    uint8_t             mmproj_sha256[32];
} Qwen4VisionEncoder;

typedef struct Qwen4VisionWorker Qwen4VisionWorker;

const char *qwen4_vision_code_name(Qwen4VisionCode code);

/* ---- Smart resize, 3D Interleaved M-RoPE planner, & Layer-1 PLE helpers ---- */

int qwen4_vision_smart_resize(int64_t height,
                              int64_t width,
                              int64_t n_frames,
                              int64_t patch_size,
                              int64_t temporal_patch_size,
                              int64_t spatial_merge_size,
                              int64_t min_pixels,
                              int64_t max_pixels,
                              Qwen4VisionGrid *out);

int qwen4_vision_imrope_axis(int64_t sector, const int64_t sections[4]);

int qwen4_vision_mrope_positions(const int32_t *tokens,
                                 size_t n_tokens,
                                 const Qwen4VisionSpan *spans,
                                 size_t n_spans,
                                 int64_t start_pos,
                                 int32_t *pos_t,
                                 int32_t *pos_h,
                                 int32_t *pos_w,
                                 Qwen4MropePlan *out_plan);

int     qwen4_vision_is_visual_pad(int32_t token_id);
int32_t qwen4_vision_ple_standin_token(const Qwen4GGUFHParams *hp,
                                       int32_t token_id,
                                       int is_visual_embd);
int     qwen4_vision_prepare_ple_stream(const Qwen4GGUFHParams *hp,
                                        const int32_t *tokens,
                                        size_t n_tokens,
                                        uint8_t *is_embd_out,
                                        int32_t *ple_tokens_out);

/* ---- Image & data:image/...;base64 decoder, Pillow bicubic resizer, & normalizer ---- */

void qwen4_image_free(Qwen4ImageRGB *img);

int qwen4_vision_decode_base64_data_url(const char *data_url,
                                        uint8_t **out_bytes,
                                        size_t *out_len,
                                        char *mime_out,
                                        size_t mime_cap,
                                        char *err,
                                        size_t err_bytes);

int qwen4_vision_decode_image_bytes_ex(const uint8_t *bytes,
                                       size_t len,
                                       int force_pure_c,
                                       int max_dim,
                                       Qwen4ImageRGB *out,
                                       char *err,
                                       size_t err_bytes);

int qwen4_vision_decode_image_bytes(const uint8_t *bytes,
                                    size_t len,
                                    Qwen4ImageRGB *out,
                                    char *err,
                                    size_t err_bytes);

int qwen4_vision_load_image(const char *path_or_data_url,
                            Qwen4ImageRGB *out,
                            char *err,
                            size_t err_bytes);

int qwen4_vision_resize_bicubic_rgb(const uint8_t *src_rgb,
                                    int src_w,
                                    int src_h,
                                    int dst_w,
                                    int dst_h,
                                    uint8_t *dst_rgb);

void qwen4_vision_normalize_planar_f32(const uint8_t *rgb,
                                       int width,
                                       int height,
                                       const float mean[3],
                                       const float std_dev[3],
                                       float *dst_chw);

/* ---- Qwen4 `qwen3vl_merger` 27-layer ViT + 2x2 spatial merger encoder ---- */

int  qwen4_vision_init(const Qwen4MMProj *mm,
                       Qwen4VisionEncoder *enc,
                       char *err,
                       size_t err_bytes);
int  qwen4_vision_init_from_file(const char *mmproj_path,
                                 Qwen4VisionEncoder *enc,
                                 char *err,
                                 size_t err_bytes);
void qwen4_vision_free(Qwen4VisionEncoder *enc);
void qwen4_vision_evict_scratch(Qwen4VisionEncoder *enc, double idle_ms);

/* Encodes pre-resized, pre-normalized planar [n_frames, 3, height, width] F32 frames.
   `height` and `width` must be exact multiples of `patch_size * spatial_merge_size` (32).
   If `n_frames == 1`, the frame is duplicated across `temporal_patch_size = 2`; otherwise
   odd `n_frames` repeats the final frame. Writes `[n_vis_tokens, projection_dim]` (`[2048, n_vis_tokens]`
   in GGML layout, `projection_dim` contiguous per token) into `out_embd`. */
int qwen4_vision_encode_planar_f32(const Qwen4VisionEncoder *enc,
                                   const float *frames_chw,
                                   int n_frames,
                                   int width,
                                   int height,
                                   float *out_embd,
                                   int64_t *out_n_vis_tokens,
                                   char *err,
                                   size_t err_bytes);

/* Smart-resizes, bicubic-resamples, normalizes, and encodes an RGB888 still image.
   Caller frees `*out_embd` with `free()`. Pass `min_pixels <= 0` / `max_pixels <= 0` for Qwen4 defaults. */
int qwen4_vision_encode_rgb(const Qwen4VisionEncoder *enc,
                            const uint8_t *rgb,
                            int width,
                            int height,
                            int64_t min_pixels,
                            int64_t max_pixels,
                            float **out_embd,
                            Qwen4VisionGrid *out_grid,
                            char *err,
                            size_t err_bytes);

/* Smart-resizes, bicubic-resamples, normalizes, and encodes `n_frames` RGB888 video frames.
   Caller frees `*out_embd` with `free()`. Pass `min_pixels <= 0` / `max_pixels <= 0` for Qwen4 video defaults. */
int qwen4_vision_encode_video_rgb(const Qwen4VisionEncoder *enc,
                                  const uint8_t *const *frames_rgb,
                                  int n_frames,
                                  int width,
                                  int height,
                                  int64_t min_pixels,
                                  int64_t max_pixels,
                                  float **out_embd,
                                  Qwen4VisionGrid *out_grid,
                                  char *err,
                                  size_t err_bytes);

/* Loads an image from a local file path or `data:image/<mime>;base64,...` URL and encodes it. */
int qwen4_vision_encode_image(const Qwen4VisionEncoder *enc,
                              const char *path_or_data_url,
                              int64_t min_pixels,
                              int64_t max_pixels,
                              float **out_embd,
                              Qwen4VisionGrid *out_grid,
                              char *err,
                              size_t err_bytes);

/* Total hardware/CPU `qwen4_vision_encode_planar_f32` invocations across process lifetime. */
uint64_t qwen4_vision_encode_count(void);

/* Dedicated EPD (`Encoder -> Prefill -> Decode`) worker thread queue executing `mmproj`
   patch encoding completely outside the LLM decode/prefill mutex (`sv->mu`, #1199). */
Qwen4VisionWorker *qwen4_vision_worker_create(const Qwen4VisionEncoder *enc);
void               qwen4_vision_worker_destroy(Qwen4VisionWorker *wk);
int                qwen4_vision_worker_encode_rgb(Qwen4VisionWorker *wk,
                                                  const uint8_t *rgb,
                                                  int width,
                                                  int height,
                                                  int64_t min_pixels,
                                                  int64_t max_pixels,
                                                  float **out_embd,
                                                  Qwen4VisionGrid *out_grid,
                                                  char *err,
                                                  size_t err_bytes);

/* OO-19: Server-side VLM Spatial Tile Patch Embedding Cache (40x40 screen region reuse). */
#define QWEN4_VLM_MAX_TILES 4096

typedef struct {
    int            n_tiles;
    int            tile_px;
    const uint8_t *tile_keys32;    /* [n_tiles * 32] 32-byte keys decoded from tile_keys_hex */
    const uint8_t *dirty_mask;     /* [n_tiles]: 1 = dirty (must re-encode), 0 = clean (reuse cache) */
    int            has_dirty_list; /* 1 if dirty_tile_indices was explicitly provided */
    uint64_t       salt_id;
    int            zdr_mode;
} Qwen4VlmTileCacheSpec;

typedef struct Qwen4VlmTileCache Qwen4VlmTileCache;

Qwen4VlmTileCache *qwen4_vlm_tile_cache_create(size_t max_bytes);
void               qwen4_vlm_tile_cache_destroy(Qwen4VlmTileCache *tc, int zdr_zeroize);
void               qwen4_vlm_tile_cache_stats(const Qwen4VlmTileCache *tc,
                                              uint64_t *out_hits,
                                              uint64_t *out_misses,
                                              size_t *out_used_bytes);
int                qwen4_vision_encode_rgb_tiled(const Qwen4VisionEncoder *enc,
                                                 Qwen4VisionWorker *opt_worker,
                                                 Qwen4VlmTileCache *tc,
                                                 const Qwen4VlmTileCacheSpec *spec,
                                                 const uint8_t *rgb,
                                                 int width,
                                                 int height,
                                                 float **out_embd,
                                                 Qwen4VisionGrid *out_grid,
                                                 int *out_tile_hits,
                                                 int *out_tile_misses,
                                                 char *err,
                                                 size_t err_bytes);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_QWEN4_VISION_H */
