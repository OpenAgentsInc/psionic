/* Firm reason: 5 (pure C11 shared base64/data-URI decoder, PNG/JPEG/BMP/PPM/WebP magic+dimension sniffer, Inkling 40..4096px validator, bilinear RGB float32 resizer/normalizer, and patch extractor for Qwen4 and Inkling). */
#ifndef PSIONIC_IMAGE_IO_H
#define PSIONIC_IMAGE_IO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PS_IMG_INKLING_MIN_DIM    40
#define PS_IMG_INKLING_MAX_DIM    4096
#define PS_IMG_MAX_PAYLOAD_BYTES  (32ULL * 1024ULL * 1024ULL)

typedef enum {
    PS_IMG_FMT_UNKNOWN = 0,
    PS_IMG_FMT_PNG     = 1,
    PS_IMG_FMT_JPEG    = 2,
    PS_IMG_FMT_BMP     = 3,
    PS_IMG_FMT_PPM     = 4,
    PS_IMG_FMT_WEBP    = 5
} PsImageFormat;

typedef struct {
    PsImageFormat format;
    int           width;
    int           height;
    int           channels;
} PsImageInfo;

typedef struct {
    uint8_t *rgb;    /* Owned [height * width * 3] RGB888 buffer */
    int      width;
    int      height;
} PsImageRGB;

/* Pure C11 standard Base64 decoder (ignores ASCII whitespace, rejects invalid chars/padding).
   Caller owns *out_buf and must free() it. Returns 0 on success. */
int ps_base64_decode(const char *src, size_t src_len, uint8_t **out_buf, size_t *out_len);

/* Parse and decode a "data:image/<subtype>;base64,<payload>" URI.
   Enforces PS_IMG_MAX_PAYLOAD_BYTES. Caller owns *out_bytes and must free() it. */
int ps_image_decode_data_uri(const char *uri, size_t uri_len,
                             char *out_mime, size_t mime_cap,
                             uint8_t **out_bytes, size_t *out_len,
                             char *err, size_t err_cap);

/* Pure C11 magic & dimension sniffer for PNG, JPEG (SOF0..SOF15), BMP, PPM (P6), WebP. */
int ps_image_sniff_header(const uint8_t *bytes, size_t len, PsImageInfo *out);

/* Enforce Inkling 2 Mini vision input bounds: [40..4096] px on both width and height. */
int ps_image_validate_inkling_dims(int width, int height, char *err, size_t err_cap);

/* Snap (src_w, src_h) to multiples of (patch_size * merge_size) within [min_dim, max_dim]. */
int ps_image_smart_dims(int src_w, int src_h, int patch_size, int merge_size,
                        int min_dim, int max_dim, int *out_w, int *out_h);

/* Bilinear resize uint8 RGB [src_h, src_w, 3] -> normalized float32 [dst_h, dst_w, 3].
   val = (pixel / 255.0f - mean[c]) / std[c].
   If mean == NULL, defaults to {0.5, 0.5, 0.5}; if std == NULL, defaults to {0.5, 0.5, 0.5}. */
int ps_image_resize_bilinear_rgb_f32(const uint8_t *src_rgb, int src_w, int src_h,
                                     int dst_w, int dst_h,
                                     const float mean[3], const float std[3],
                                     float *dst_f32);

/* Extract non-overlapping [patch_size x patch_size] patches from float32 [h, w, 3] into
   out_patches[(h/patch_size)*(w/patch_size), patch_size*patch_size*3] in [py, px, c] order. */
int ps_image_extract_patches_f32(const float *img_hwc, int h, int w, int patch_size,
                                 float *out_patches, int *out_grid_h, int *out_grid_w);

/* Decode PNG (8/16-bit Grayscale/RGB/Indexed/GrayAlpha/RGBA via pure-C11 RFC 1950/1951 inflate),
   Baseline JPEG (SOF0), uncompressed 24/32-bit BMP, or Netpbm P6/P5/P3 bytes into RGB888.
   Enforces max_dim (defaults to PS_IMG_INKLING_MAX_DIM when max_dim <= 0).
   Caller owns out_img->rgb and must free() via ps_image_rgb_free(). Returns 0 on success. */
int ps_image_decode_bytes_rgb(const uint8_t *bytes, size_t len, int max_dim,
                              PsImageRGB *out_img, char *err, size_t err_cap);

/* Decode a "data:image/<subtype>;base64,<payload>" URI directly into RGB888.
   Caller owns out_img->rgb and must free() via ps_image_rgb_free(). Returns 0 on success. */
int ps_image_decode_data_uri_rgb(const char *uri, size_t uri_len, int max_dim,
                                 PsImageRGB *out_img, char *err, size_t err_cap);

void ps_image_rgb_free(PsImageRGB *img);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_IMAGE_IO_H */
