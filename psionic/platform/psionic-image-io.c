/* Firm reason: 5 (pure C11 shared base64/data-URI decoder, PNG/JPEG/BMP/PPM/WebP magic+dimension sniffer, Inkling 40..4096px validator, bilinear RGB float32 resizer/normalizer, and patch extractor for Qwen4 and Inkling). */
#include "psionic-image-io.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint16_t img_rd_be16(const uint8_t *p) {
    return ((uint16_t)p[0] << 8) | (uint16_t)p[1];
}

static inline uint32_t img_rd_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

static inline uint32_t img_rd_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return (int)(c - 'A');
    if (c >= 'a' && c <= 'z') return (int)(c - 'a') + 26;
    if (c >= '0' && c <= '9') return (int)(c - '0') + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

int ps_base64_decode(const char *src, size_t src_len, uint8_t **out_buf, size_t *out_len) {
    if (out_buf) *out_buf = NULL;
    if (out_len) *out_len = 0;
    if (!src || !out_buf || !out_len) return 1;

    size_t max_out = (src_len / 4u + 1u) * 3u;
    if (max_out > PS_IMG_MAX_PAYLOAD_BYTES + 64u) return 1;
    uint8_t *buf = (uint8_t *)malloc(max_out > 0 ? max_out : 1u);
    if (!buf) return 1;

    uint32_t accum = 0;
    int bits = 0;
    int pad_seen = 0;
    size_t out_n = 0;
    size_t non_ws = 0;

    for (size_t i = 0; i < src_len; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        non_ws++;
        if (c == '=') {
            pad_seen++;
            if (pad_seen > 2) { free(buf); return 1; }
            continue;
        }
        if (pad_seen > 0) { free(buf); return 1; } /* non-padding after '=' */
        int v = b64_val(c);
        if (v < 0) { free(buf); return 1; }
        accum = (accum << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out_n >= max_out) { free(buf); return 1; }
            buf[out_n++] = (uint8_t)((accum >> bits) & 0xffu);
        }
    }
    if ((non_ws % 4u) == 1u) {
        free(buf);
        return 1;
    }
    *out_buf = buf;
    *out_len = out_n;
    return 0;
}

int ps_image_decode_data_uri(const char *uri, size_t uri_len,
                             char *out_mime, size_t mime_cap,
                             uint8_t **out_bytes, size_t *out_len,
                             char *err, size_t err_cap) {
    if (out_bytes) *out_bytes = NULL;
    if (out_len) *out_len = 0;
    if (out_mime && mime_cap > 0) out_mime[0] = '\0';
    if (!uri || uri_len < 18 || !out_bytes || !out_len) {
        if (err && err_cap) snprintf(err, err_cap, "empty or malformed image data URI");
        return 1;
    }
    if (strncmp(uri, "data:", 5) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "image URI must start with data:");
        return 1;
    }
    const char *comma = (const char *)memchr(uri + 5, ',', uri_len - 5);
    if (!comma) {
        if (err && err_cap) snprintf(err, err_cap, "image data URI missing comma separator");
        return 1;
    }
    size_t meta_len = (size_t)(comma - (uri + 5));
    const char *semi = (const char *)memchr(uri + 5, ';', meta_len);
    if (!semi) {
        if (err && err_cap) snprintf(err, err_cap, "image data URI missing ;base64");
        return 1;
    }
    size_t mime_len = (size_t)(semi - (uri + 5));
    if (mime_len < 6 || strncmp(uri + 5, "image/", 6) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "image data URI MIME must start with image/");
        return 1;
    }
    size_t tail_len = (size_t)(comma - (semi + 1));
    if (tail_len != 6 || strncmp(semi + 1, "base64", 6) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "image data URI encoding must be base64");
        return 1;
    }
    if (out_mime && mime_cap > 0) {
        size_t cp = mime_len < mime_cap - 1 ? mime_len : mime_cap - 1;
        memcpy(out_mime, uri + 5, cp);
        out_mime[cp] = '\0';
    }
    const char *payload = comma + 1;
    size_t payload_len = uri_len - (size_t)(payload - uri);
    if (payload_len == 0) {
        if (err && err_cap) snprintf(err, err_cap, "empty base64 image payload");
        return 1;
    }
    if ((payload_len / 4u) * 3u > PS_IMG_MAX_PAYLOAD_BYTES) {
        if (err && err_cap) snprintf(err, err_cap, "image payload exceeds %llu byte limit",
                                     (unsigned long long)PS_IMG_MAX_PAYLOAD_BYTES);
        return 1;
    }
    if (ps_base64_decode(payload, payload_len, out_bytes, out_len) != 0 || *out_len == 0) {
        free(*out_bytes);
        *out_bytes = NULL;
        *out_len = 0;
        if (err && err_cap) snprintf(err, err_cap, "invalid base64 image payload");
        return 1;
    }
    if (*out_len > PS_IMG_MAX_PAYLOAD_BYTES) {
        free(*out_bytes);
        *out_bytes = NULL;
        *out_len = 0;
        if (err && err_cap) snprintf(err, err_cap, "decoded image exceeds payload limit");
        return 1;
    }
    return 0;
}

int ps_image_sniff_header(const uint8_t *bytes, size_t len, PsImageInfo *out) {
    if (!bytes || !out || len < 8) return 1;
    memset(out, 0, sizeof *out);

    /* 1. PNG: 8-byte sig + IHDR chunk (length 13, type "IHDR", 4B width, 4B height, 1B depth, 1B color) */
    static const uint8_t png_sig[8] = { 0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n' };
    if (len >= 26 && memcmp(bytes, png_sig, 8) == 0 && memcmp(bytes + 12, "IHDR", 4) == 0) {
        uint32_t ihdr_len = img_rd_be32(bytes + 8);
        uint32_t w = img_rd_be32(bytes + 16);
        uint32_t h = img_rd_be32(bytes + 20);
        uint8_t color = bytes[25];
        if (ihdr_len != 13 || w == 0 || h == 0 || w > 65536u || h > 65536u) return 1;
        out->format   = PS_IMG_FMT_PNG;
        out->width    = (int)w;
        out->height   = (int)h;
        out->channels = (color == 6) ? 4 : (color == 2) ? 3 : (color == 4) ? 2 : 1;
        return 0;
    }

    /* 2. JPEG: SOI (FF D8) + walk markers until SOF0..SOF3 / SOF5..SOF7 / SOF9..SOF11 / SOF13..SOF15 */
    if (len >= 4 && bytes[0] == 0xffu && bytes[1] == 0xd8u) {
        size_t pos = 2;
        while (pos + 4 <= len) {
            while (pos < len && bytes[pos] != 0xffu) pos++;
            while (pos < len && bytes[pos] == 0xffu) pos++;
            if (pos >= len) break;
            uint8_t marker = bytes[pos++];
            if (marker == 0xd9u || marker == 0xdau) break; /* EOI or SOS */
            if (marker == 0x01u || (marker >= 0xd0u && marker <= 0xd7u)) continue; /* standalone */
            if (pos + 2 > len) break;
            uint16_t seg_len = img_rd_be16(bytes + pos);
            if (seg_len < 2 || pos + seg_len > len) break;
            int is_sof = ((marker >= 0xc0u && marker <= 0xc3u) ||
                          (marker >= 0xc5u && marker <= 0xc7u) ||
                          (marker >= 0xc9u && marker <= 0xcbu) ||
                          (marker >= 0xcdu && marker <= 0xcfu));
            if (is_sof && seg_len >= 8) {
                uint16_t h = img_rd_be16(bytes + pos + 3);
                uint16_t w = img_rd_be16(bytes + pos + 5);
                uint8_t comp = bytes[pos + 7];
                if (w == 0 || h == 0) return 1;
                out->format   = PS_IMG_FMT_JPEG;
                out->width    = (int)w;
                out->height   = (int)h;
                out->channels = (comp > 0) ? (int)comp : 3;
                return 0;
            }
            pos += seg_len;
        }
        return 1;
    }

    /* 3. BMP: "BM" + DIB header width/height at offsets 18, 22 */
    if (len >= 26 && bytes[0] == 'B' && bytes[1] == 'M') {
        int32_t w = (int32_t)img_rd_le32(bytes + 18);
        int32_t h = (int32_t)img_rd_le32(bytes + 22);
        if (h < 0) h = -h;
        if (w <= 0 || h <= 0 || w > 65536 || h > 65536) return 1;
        out->format   = PS_IMG_FMT_BMP;
        out->width    = w;
        out->height   = h;
        out->channels = 3;
        return 0;
    }

    /* 4. WebP: "RIFF" <len> "WEBP" ("VP8X" | "VP8 " | "VP8L") */
    if (len >= 30 && memcmp(bytes, "RIFF", 4) == 0 && memcmp(bytes + 8, "WEBP", 4) == 0) {
        if (memcmp(bytes + 12, "VP8X", 4) == 0) {
            uint32_t w = 1u + ((uint32_t)bytes[24] | ((uint32_t)bytes[25] << 8) | ((uint32_t)bytes[26] << 16));
            uint32_t h = 1u + ((uint32_t)bytes[27] | ((uint32_t)bytes[28] << 8) | ((uint32_t)bytes[29] << 16));
            out->format = PS_IMG_FMT_WEBP; out->width = (int)w; out->height = (int)h; out->channels = 3;
            return 0;
        }
        if (memcmp(bytes + 12, "VP8 ", 4) == 0 && bytes[23] == 0x9du && bytes[24] == 0x01u && bytes[25] == 0x2au) {
            uint32_t w = ((uint32_t)bytes[26] | ((uint32_t)bytes[27] << 8)) & 0x3fffu;
            uint32_t h = ((uint32_t)bytes[28] | ((uint32_t)bytes[29] << 8)) & 0x3fffu;
            if (w == 0 || h == 0) return 1;
            out->format = PS_IMG_FMT_WEBP; out->width = (int)w; out->height = (int)h; out->channels = 3;
            return 0;
        }
        if (memcmp(bytes + 12, "VP8L", 4) == 0 && bytes[20] == 0x2fu) {
            uint32_t bits = img_rd_le32(bytes + 21);
            uint32_t w = (bits & 0x3fffu) + 1u;
            uint32_t h = ((bits >> 14) & 0x3fffu) + 1u;
            out->format = PS_IMG_FMT_WEBP; out->width = (int)w; out->height = (int)h; out->channels = 4;
            return 0;
        }
    }

    /* 5. PPM P6: "P6\n<w> <h>\n<maxval>\n" */
    if (len >= 11 && bytes[0] == 'P' && bytes[1] == '6' && isspace(bytes[2])) {
        size_t pos = 2;
        int vals[3] = {0, 0, 0};
        for (int vi = 0; vi < 3; vi++) {
            while (pos < len) {
                if (bytes[pos] == '#') {
                    while (pos < len && bytes[pos] != '\n') pos++;
                } else if (isspace(bytes[pos])) {
                    pos++;
                } else {
                    break;
                }
            }
            if (pos >= len || !isdigit(bytes[pos])) return 1;
            int v = 0;
            while (pos < len && isdigit(bytes[pos])) {
                v = v * 10 + (int)(bytes[pos] - '0');
                if (v > 65536) return 1;
                pos++;
            }
            vals[vi] = v;
        }
        if (vals[0] > 0 && vals[1] > 0 && vals[2] == 255) {
            out->format   = PS_IMG_FMT_PPM;
            out->width    = vals[0];
            out->height   = vals[1];
            out->channels = 3;
            return 0;
        }
    }

    return 1;
}

int ps_image_validate_inkling_dims(int width, int height, char *err, size_t err_cap) {
    if (width < PS_IMG_INKLING_MIN_DIM || height < PS_IMG_INKLING_MIN_DIM ||
        width > PS_IMG_INKLING_MAX_DIM || height > PS_IMG_INKLING_MAX_DIM) {
        if (err && err_cap) {
            snprintf(err, err_cap, "image dimensions %dx%d out of Inkling bounds [%d..%d]",
                     width, height, PS_IMG_INKLING_MIN_DIM, PS_IMG_INKLING_MAX_DIM);
        }
        return 1;
    }
    return 0;
}

int ps_image_smart_dims(int src_w, int src_h, int patch_size, int merge_size,
                        int min_dim, int max_dim, int *out_w, int *out_h) {
    if (src_w <= 0 || src_h <= 0 || patch_size <= 0 || merge_size <= 0 || !out_w || !out_h) return 1;
    int factor = patch_size * merge_size;
    if (min_dim < factor) min_dim = factor;
    if (max_dim < min_dim) return 1;
    int max_aligned = (max_dim / factor) * factor;
    int min_aligned = ((min_dim + factor - 1) / factor) * factor;
    if (min_aligned > max_aligned) return 1;

    int w = ((src_w + factor / 2) / factor) * factor;
    int h = ((src_h + factor / 2) / factor) * factor;
    if (w < min_aligned) w = min_aligned;
    if (h < min_aligned) h = min_aligned;
    if (w > max_aligned) w = max_aligned;
    if (h > max_aligned) h = max_aligned;
    *out_w = w;
    *out_h = h;
    return 0;
}

int ps_image_resize_bilinear_rgb_f32(const uint8_t *src_rgb, int src_w, int src_h,
                                     int dst_w, int dst_h,
                                     const float mean[3], const float std[3],
                                     float *dst_f32) {
    if (!src_rgb || !dst_f32 || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return 1;
    static const float def_mean[3] = { 0.5f, 0.5f, 0.5f };
    static const float def_std[3]  = { 0.5f, 0.5f, 0.5f };
    const float *m = mean ? mean : def_mean;
    const float *s = std  ? std  : def_std;
    if (s[0] == 0.0f || s[1] == 0.0f || s[2] == 0.0f) return 1;

    float inv_s[3] = { 1.0f / s[0], 1.0f / s[1], 1.0f / s[2] };
    float scale_y = (float)src_h / (float)dst_h;
    float scale_x = (float)src_w / (float)dst_w;

    for (int dy = 0; dy < dst_h; dy++) {
        float sy = ((float)dy + 0.5f) * scale_y - 0.5f;
        if (sy < 0.0f) sy = 0.0f;
        if (sy > (float)(src_h - 1)) sy = (float)(src_h - 1);
        int y0 = (int)floorf(sy);
        int y1 = (y0 + 1 < src_h) ? (y0 + 1) : (src_h - 1);
        float wy = sy - (float)y0;
        float wy0 = 1.0f - wy;

        for (int dx = 0; dx < dst_w; dx++) {
            float sx = ((float)dx + 0.5f) * scale_x - 0.5f;
            if (sx < 0.0f) sx = 0.0f;
            if (sx > (float)(src_w - 1)) sx = (float)(src_w - 1);
            int x0 = (int)floorf(sx);
            int x1 = (x0 + 1 < src_w) ? (x0 + 1) : (src_w - 1);
            float wx = sx - (float)x0;
            float wx0 = 1.0f - wx;

            const uint8_t *p00 = src_rgb + ((size_t)y0 * (size_t)src_w + (size_t)x0) * 3u;
            const uint8_t *p01 = src_rgb + ((size_t)y0 * (size_t)src_w + (size_t)x1) * 3u;
            const uint8_t *p10 = src_rgb + ((size_t)y1 * (size_t)src_w + (size_t)x0) * 3u;
            const uint8_t *p11 = src_rgb + ((size_t)y1 * (size_t)src_w + (size_t)x1) * 3u;
            float *out = dst_f32 + ((size_t)dy * (size_t)dst_w + (size_t)dx) * 3u;

            for (int c = 0; c < 3; c++) {
                float top = wx0 * (float)p00[c] + wx * (float)p01[c];
                float bot = wx0 * (float)p10[c] + wx * (float)p11[c];
                float pix = (wy0 * top + wy * bot) * (1.0f / 255.0f);
                out[c] = (pix - m[c]) * inv_s[c];
            }
        }
    }
    return 0;
}

int ps_image_extract_patches_f32(const float *img_hwc, int h, int w, int patch_size,
                                 float *out_patches, int *out_grid_h, int *out_grid_w) {
    if (!img_hwc || !out_patches || patch_size <= 0 ||
        h < patch_size || w < patch_size || (h % patch_size) != 0 || (w % patch_size) != 0) {
        return 1;
    }
    int gh = h / patch_size;
    int gw = w / patch_size;
    size_t patch_dim = (size_t)patch_size * (size_t)patch_size * 3u;

    for (int gy = 0; gy < gh; gy++) {
        for (int gx = 0; gx < gw; gx++) {
            float *dst = out_patches + ((size_t)gy * (size_t)gw + (size_t)gx) * patch_dim;
            size_t k = 0;
            for (int py = 0; py < patch_size; py++) {
                int iy = gy * patch_size + py;
                const float *row = img_hwc + ((size_t)iy * (size_t)w + (size_t)(gx * patch_size)) * 3u;
                memcpy(dst + k, row, (size_t)patch_size * 3u * sizeof(float));
                k += (size_t)patch_size * 3u;
            }
        }
    }
    if (out_grid_h) *out_grid_h = gh;
    if (out_grid_w) *out_grid_w = gw;
    return 0;
}
