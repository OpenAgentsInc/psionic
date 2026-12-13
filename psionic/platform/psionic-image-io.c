/* Firm reason: 5 (pure C11 shared base64/data-URI decoder, PNG/JPEG/BMP/PPM/WebP magic+dimension sniffer, Inkling 40..4096px validator, bilinear RGB float32 resizer/normalizer, and patch extractor for Qwen4 and Inkling). */
#include "psionic-image-io.h"

#include <ctype.h>
#include <limits.h>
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
            for (int c = 0; c < 3; c++) {
                for (int py = 0; py < patch_size; py++) {
                    int iy = gy * patch_size + py;
                    const float *row = img_hwc + ((size_t)iy * (size_t)w + (size_t)(gx * patch_size)) * 3u;
                    for (int px = 0; px < patch_size; px++) {
                        dst[k++] = row[(size_t)px * 3u + (size_t)c];
                    }
                }
            }
        }
    }
    if (out_grid_h) *out_grid_h = gh;
    if (out_grid_w) *out_grid_w = gw;
    return 0;
}

/* ---- Shared Pure-C11 PNG / Baseline JPEG / BMP / PNM RGB888 Decoder ---- */

static inline uint16_t img_rd_le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

void ps_image_rgb_free(PsImageRGB *img) {
    if (!img) return;
    free(img->rgb);
    img->rgb = NULL;
    img->width = 0;
    img->height = 0;
}

static int ps_img_check_dims(int w, int h, int max_dim, char *err, size_t err_cap) {
    int cap = (max_dim > 0) ? max_dim : PS_IMG_INKLING_MAX_DIM;
    if (w <= 0 || h <= 0 || w > cap || h > cap) {
        if (err && err_cap) {
            snprintf(err, err_cap, "image dimensions %dx%d exceed bounds [1..%d]", w, h, cap);
        }
        return 1;
    }
    uint64_t total = (uint64_t)w * (uint64_t)h * 3ULL;
    if (total > (uint64_t)cap * (uint64_t)cap * 4ULL || total > (512ULL * 1024ULL * 1024ULL)) {
        if (err && err_cap) snprintf(err, err_cap, "image RGB buffer %dx%d too large", w, h);
        return 1;
    }
    return 0;
}

static int ps_pnm_next_int(const uint8_t *buf, size_t len, size_t *pos, int *out_val) {
    size_t i = *pos;
    while (i < len) {
        if (buf[i] == '#') {
            while (i < len && buf[i] != '\n') i++;
        } else if (isspace((unsigned char)buf[i])) {
            i++;
        } else {
            break;
        }
    }
    if (i >= len || !isdigit((unsigned char)buf[i])) return -1;
    uint64_t v = 0;
    while (i < len && isdigit((unsigned char)buf[i])) {
        v = v * 10u + (uint64_t)(buf[i] - '0');
        if (v > 100000000ULL) return -1;
        i++;
    }
    *pos = i;
    *out_val = (int)v;
    return 0;
}

static int ps_decode_pnm(const uint8_t *bytes, size_t len, int max_dim,
                         PsImageRGB *out, char *err, size_t err_cap) {
    if (len < 7 || bytes[0] != 'P' || (bytes[1] != '6' && bytes[1] != '5' && bytes[1] != '3') ||
        (!isspace((unsigned char)bytes[2]) && bytes[2] != '#')) {
        return 1;
    }
    char kind = (char)bytes[1];
    size_t pos = 2;
    int w = 0, h = 0, maxval = 0;
    if (ps_pnm_next_int(bytes, len, &pos, &w) != 0 ||
        ps_pnm_next_int(bytes, len, &pos, &h) != 0 ||
        ps_pnm_next_int(bytes, len, &pos, &maxval) != 0 ||
        maxval < 1 || maxval > 65535) {
        if (err && err_cap) snprintf(err, err_cap, "malformed PNM header");
        return 1;
    }
    if (ps_img_check_dims(w, h, max_dim, err, err_cap) != 0) return 1;
    if (pos >= len || !isspace((unsigned char)bytes[pos])) {
        if (err && err_cap) snprintf(err, err_cap, "missing PNM header delimiter");
        return 1;
    }
    pos++;

    size_t npix = (size_t)w * (size_t)h;
    uint8_t *rgb = (uint8_t *)malloc(npix * 3u);
    if (!rgb) return 1;

    if (kind == '6' || kind == '5') {
        size_t ch = (kind == '6') ? 3u : 1u;
        size_t bps = (maxval > 255) ? 2u : 1u;
        size_t need = npix * ch * bps;
        if (len - pos < need) {
            free(rgb);
            if (err && err_cap) snprintf(err, err_cap, "truncated PNM binary raster");
            return 1;
        }
        const uint8_t *src = bytes + pos;
        if (kind == '6' && maxval == 255) {
            memcpy(rgb, src, npix * 3u);
        } else {
            for (size_t i = 0; i < npix; i++) {
                for (size_t c = 0; c < 3u; c++) {
                    size_t sc = (ch == 3u) ? c : 0u;
                    uint32_t raw = (bps == 2u)
                        ? img_rd_be16(src + (i * ch + sc) * 2u)
                        : src[i * ch + sc];
                    if (raw > (uint32_t)maxval) raw = (uint32_t)maxval;
                    rgb[i * 3u + c] = (uint8_t)((raw * 255u + (uint32_t)(maxval / 2)) / (uint32_t)maxval);
                }
            }
        }
    } else {
        for (size_t i = 0; i < npix * 3u; i++) {
            int v = 0;
            if (ps_pnm_next_int(bytes, len, &pos, &v) != 0 || v < 0 || v > maxval) {
                free(rgb);
                if (err && err_cap) snprintf(err, err_cap, "truncated/invalid ASCII P3 sample");
                return 1;
            }
            rgb[i] = (uint8_t)(((uint32_t)v * 255u + (uint32_t)(maxval / 2)) / (uint32_t)maxval);
        }
    }
    out->rgb = rgb;
    out->width = w;
    out->height = h;
    return 0;
}

static int ps_decode_bmp(const uint8_t *bytes, size_t len, int max_dim,
                         PsImageRGB *out, char *err, size_t err_cap) {
    if (len < 54 || bytes[0] != 'B' || bytes[1] != 'M') return 1;
    uint32_t px_off = img_rd_le32(bytes + 10);
    uint32_t dib_sz = img_rd_le32(bytes + 14);
    if (dib_sz < 40 || px_off >= len) {
        if (err && err_cap) snprintf(err, err_cap, "unsupported BMP header");
        return 1;
    }
    int32_t w = (int32_t)img_rd_le32(bytes + 18);
    int32_t h_signed = (int32_t)img_rd_le32(bytes + 22);
    uint16_t planes = img_rd_le16(bytes + 26);
    uint16_t bpp = img_rd_le16(bytes + 28);
    uint32_t comp = img_rd_le32(bytes + 30);
    if (planes != 1 || (bpp != 24 && bpp != 32) || (comp != 0 && !(comp == 3 && bpp == 32))) {
        if (err && err_cap) snprintf(err, err_cap, "unsupported BMP bpp=%u compression=%u", (unsigned)bpp, (unsigned)comp);
        return 1;
    }
    if (h_signed == INT32_MIN) return 1;
    int top_down = (h_signed < 0);
    int h = top_down ? -h_signed : h_signed;
    if (ps_img_check_dims(w, h, max_dim, err, err_cap) != 0) return 1;

    size_t bytes_pp = (size_t)(bpp / 8u);
    size_t row_stride = (((size_t)w * bytes_pp) + 3u) & ~(size_t)3u;
    if ((uint64_t)px_off + (uint64_t)row_stride * (uint64_t)h > (uint64_t)len) {
        if (err && err_cap) snprintf(err, err_cap, "truncated BMP pixel data");
        return 1;
    }

    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
    if (!rgb) return 1;

    for (int y = 0; y < h; y++) {
        int sy = top_down ? y : (h - 1 - y);
        const uint8_t *srow = bytes + px_off + (size_t)sy * row_stride;
        uint8_t *drow = rgb + (size_t)y * (size_t)w * 3u;
        for (int x = 0; x < w; x++) {
            drow[x * 3 + 0] = srow[(size_t)x * bytes_pp + 2];
            drow[x * 3 + 1] = srow[(size_t)x * bytes_pp + 1];
            drow[x * 3 + 2] = srow[(size_t)x * bytes_pp + 0];
        }
    }
    out->rgb = rgb;
    out->width = w;
    out->height = h;
    return 0;
}

typedef struct {
    const uint8_t *src;
    size_t         len;
    size_t         pos;
    uint32_t       bitbuf;
    int            bitcnt;
} PsBitStream;

typedef struct {
    uint16_t counts[16];
    uint16_t symbols[288];
} PsHuff;

static int ps_bs_fill(PsBitStream *bs, int need) {
    while (bs->bitcnt < need) {
        if (bs->pos >= bs->len) return -1;
        bs->bitbuf |= (uint32_t)bs->src[bs->pos++] << bs->bitcnt;
        bs->bitcnt += 8;
    }
    return 0;
}

static int ps_bs_read(PsBitStream *bs, int n, uint32_t *out) {
    if (n == 0) { *out = 0; return 0; }
    if (ps_bs_fill(bs, n) != 0) return -1;
    *out = bs->bitbuf & ((1u << n) - 1u);
    bs->bitbuf >>= n;
    bs->bitcnt -= n;
    return 0;
}

static int ps_huff_build(PsHuff *h, const uint8_t *lengths, int n_syms) {
    memset(h, 0, sizeof *h);
    for (int i = 0; i < n_syms; i++) {
        if (lengths[i] > 15) return -1;
        if (lengths[i] > 0) h->counts[lengths[i]]++;
    }
    uint16_t offs[16];
    uint32_t code = 0;
    offs[0] = 0;
    for (int bits = 1; bits <= 15; bits++) {
        code = (code + h->counts[bits - 1]) << 1;
        if (code + h->counts[bits] > (1u << bits)) return -1;
        offs[bits] = (uint16_t)((bits == 1) ? 0u : (offs[bits - 1] + h->counts[bits - 1]));
    }
    for (int i = 0; i < n_syms; i++) {
        uint8_t l = lengths[i];
        if (l > 0) h->symbols[offs[l]++] = (uint16_t)i;
    }
    return 0;
}

static int ps_huff_decode(PsBitStream *bs, const PsHuff *h) {
    uint32_t code = 0, first = 0, idx = 0;
    for (int bits = 1; bits <= 15; bits++) {
        uint32_t bit = 0;
        if (ps_bs_read(bs, 1, &bit) != 0) return -1;
        code |= bit;
        uint32_t cnt = h->counts[bits];
        if (code < first + cnt) return (int)h->symbols[idx + (code - first)];
        idx += cnt;
        first = (first + cnt) << 1;
        code <<= 1;
    }
    return -1;
}

static uint32_t ps_adler32(const uint8_t *data, size_t len) {
    uint32_t s1 = 1u, s2 = 0u;
    size_t i = 0;
    while (i < len) {
        size_t chunk = (len - i > 5552u) ? 5552u : (len - i);
        for (size_t j = 0; j < chunk; j++) {
            s1 += data[i + j];
            s2 += s1;
        }
        s1 %= 65521u;
        s2 %= 65521u;
        i += chunk;
    }
    return (s2 << 16) | s1;
}

static int ps_zlib_inflate(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap, size_t *out_len) {
    if (src_len < 6) return -1;
    uint8_t cmf = src[0], flg = src[1];
    if ((cmf & 0x0fu) != 8u || ((cmf >> 4) > 7u) || ((((uint32_t)cmf << 8) | flg) % 31u) != 0u || (flg & 0x20u)) {
        return -1;
    }
    PsBitStream bs = { src + 2, src_len - 6, 0, 0, 0 };
    size_t out = 0;

    static const uint16_t len_base[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static const uint8_t len_extra[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static const uint16_t dist_base[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,
        1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static const uint8_t dist_extra[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };
    static const uint8_t cl_order[19] = {
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
    };

    uint32_t bfinal = 0;
    while (!bfinal) {
        uint32_t btype = 0;
        if (ps_bs_read(&bs, 1, &bfinal) != 0 || ps_bs_read(&bs, 2, &btype) != 0) return -1;
        if (btype == 0u) {
            bs.bitbuf = 0;
            bs.bitcnt = 0;
            if (bs.pos + 4u > bs.len) return -1;
            uint16_t blen = img_rd_le16(bs.src + bs.pos);
            uint16_t nlen = img_rd_le16(bs.src + bs.pos + 2u);
            bs.pos += 4u;
            if ((uint16_t)~blen != nlen || bs.pos + blen > bs.len || out + blen > dst_cap) return -1;
            if (blen > 0) memcpy(dst + out, bs.src + bs.pos, blen);
            bs.pos += blen;
            out += blen;
        } else if (btype == 1u || btype == 2u) {
            PsHuff lit_h, dist_h;
            uint8_t lengths[320];
            memset(lengths, 0, sizeof lengths);
            int hlit = 288, hdist = 32;
            if (btype == 1u) {
                for (int i = 0; i <= 143; i++) lengths[i] = 8;
                for (int i = 144; i <= 255; i++) lengths[i] = 9;
                for (int i = 256; i <= 279; i++) lengths[i] = 7;
                for (int i = 280; i <= 287; i++) lengths[i] = 8;
                for (int i = 0; i < 32; i++) lengths[288 + i] = 5;
            } else {
                uint32_t u_hlit = 0, u_hdist = 0, u_hclen = 0;
                if (ps_bs_read(&bs, 5, &u_hlit) != 0 ||
                    ps_bs_read(&bs, 5, &u_hdist) != 0 ||
                    ps_bs_read(&bs, 4, &u_hclen) != 0) return -1;
                hlit = (int)u_hlit + 257;
                hdist = (int)u_hdist + 1;
                int hclen = (int)u_hclen + 4;
                if (hlit > 286 || hdist > 30) return -1;
                uint8_t cl_lens[19];
                memset(cl_lens, 0, sizeof cl_lens);
                for (int i = 0; i < hclen; i++) {
                    uint32_t v = 0;
                    if (ps_bs_read(&bs, 3, &v) != 0) return -1;
                    cl_lens[cl_order[i]] = (uint8_t)v;
                }
                PsHuff cl_h;
                if (ps_huff_build(&cl_h, cl_lens, 19) != 0) return -1;
                int idx = 0, total_codes = hlit + hdist;
                while (idx < total_codes) {
                    int sym = ps_huff_decode(&bs, &cl_h);
                    if (sym < 0) return -1;
                    if (sym < 16) {
                        lengths[idx++] = (uint8_t)sym;
                    } else if (sym == 16) {
                        uint32_t rep = 0;
                        if (idx == 0 || ps_bs_read(&bs, 2, &rep) != 0) return -1;
                        int cnt = (int)rep + 3;
                        if (idx + cnt > total_codes) return -1;
                        uint8_t prev = lengths[idx - 1];
                        for (int k = 0; k < cnt; k++) lengths[idx++] = prev;
                    } else if (sym == 17 || sym == 18) {
                        uint32_t rep = 0;
                        int bits = (sym == 17) ? 3 : 7;
                        int base = (sym == 17) ? 3 : 11;
                        if (ps_bs_read(&bs, bits, &rep) != 0) return -1;
                        int cnt = (int)rep + base;
                        if (idx + cnt > total_codes) return -1;
                        for (int k = 0; k < cnt; k++) lengths[idx++] = 0;
                    } else {
                        return -1;
                    }
                }
            }
            if (ps_huff_build(&lit_h, lengths, hlit) != 0 ||
                ps_huff_build(&dist_h, lengths + hlit, hdist) != 0) return -1;

            for (;;) {
                int sym = ps_huff_decode(&bs, &lit_h);
                if (sym < 0) return -1;
                if (sym < 256) {
                    if (out >= dst_cap) return -1;
                    dst[out++] = (uint8_t)sym;
                } else if (sym == 256) {
                    break;
                } else {
                    int li = sym - 257;
                    if (li < 0 || li >= 29) return -1;
                    uint32_t lex = 0;
                    if (ps_bs_read(&bs, len_extra[li], &lex) != 0) return -1;
                    size_t copy_len = (size_t)len_base[li] + (size_t)lex;

                    int dsym = ps_huff_decode(&bs, &dist_h);
                    if (dsym < 0 || dsym >= 30) return -1;
                    uint32_t dex = 0;
                    if (ps_bs_read(&bs, dist_extra[dsym], &dex) != 0) return -1;
                    size_t dist = (size_t)dist_base[dsym] + (size_t)dex;
                    if (dist == 0 || dist > out || out + copy_len > dst_cap) return -1;
                    for (size_t k = 0; k < copy_len; k++) {
                        dst[out] = dst[out - dist];
                        out++;
                    }
                }
            }
        } else {
            return -1;
        }
    }

    uint32_t expected_adler = img_rd_be32(src + src_len - 4u);
    if (ps_adler32(dst, out) != expected_adler) return -1;
    *out_len = out;
    return 0;
}

static uint8_t ps_paeth(int a, int b, int c) {
    int p = a + b - c;
    int pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
    if (pa <= pb && pa <= pc) return (uint8_t)a;
    if (pb <= pc) return (uint8_t)b;
    return (uint8_t)c;
}

static int ps_decode_png(const uint8_t *bytes, size_t len, int max_dim,
                         PsImageRGB *out, char *err, size_t err_cap) {
    static const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    if (len < 33 || memcmp(bytes, sig, 8) != 0) return 1;

    int w = 0, h = 0, bit_depth = 0, color_type = 0, interlace = 0;
    int got_ihdr = 0, got_iend = 0;
    uint8_t plte[256][3];
    int n_plte = 0;
    memset(plte, 0, sizeof plte);

    uint8_t *zbuf = NULL;
    size_t zlen = 0, zcap = 0;
    size_t pos = 8;

    while (pos + 12u <= len) {
        uint32_t clen = img_rd_be32(bytes + pos);
        const uint8_t *ctype = bytes + pos + 4u;
        pos += 8u;
        if (clen > len - pos || len - pos - clen < 4u) {
            free(zbuf);
            if (err && err_cap) snprintf(err, err_cap, "truncated PNG chunk");
            return 1;
        }
        const uint8_t *cdata = bytes + pos;
        if (memcmp(ctype, "IHDR", 4) == 0) {
            if (got_ihdr || clen != 13u) { free(zbuf); return 1; }
            uint32_t uw = img_rd_be32(cdata);
            uint32_t uh = img_rd_be32(cdata + 4u);
            bit_depth = cdata[8];
            color_type = cdata[9];
            uint8_t comp = cdata[10], filt = cdata[11];
            interlace = cdata[12];
            if (uw > (uint32_t)INT_MAX || uh > (uint32_t)INT_MAX || comp != 0 || filt != 0 || interlace != 0) {
                free(zbuf);
                if (err && err_cap) snprintf(err, err_cap, "unsupported PNG IHDR compression/filter/interlace");
                return 1;
            }
            w = (int)uw;
            h = (int)uh;
            if (ps_img_check_dims(w, h, max_dim, err, err_cap) != 0) { free(zbuf); return 1; }
            if (!((bit_depth == 8 || bit_depth == 16) &&
                  (color_type == 0 || color_type == 2 || color_type == 4 || color_type == 6)) &&
                !(bit_depth == 8 && color_type == 3)) {
                free(zbuf);
                if (err && err_cap) snprintf(err, err_cap, "unsupported PNG bit_depth=%d color_type=%d", bit_depth, color_type);
                return 1;
            }
            got_ihdr = 1;
        } else if (memcmp(ctype, "PLTE", 4) == 0) {
            if (clen % 3u != 0u || clen / 3u > 256u) { free(zbuf); return 1; }
            n_plte = (int)(clen / 3u);
            for (int i = 0; i < n_plte; i++) {
                plte[i][0] = cdata[i * 3 + 0];
                plte[i][1] = cdata[i * 3 + 1];
                plte[i][2] = cdata[i * 3 + 2];
            }
        } else if (memcmp(ctype, "IDAT", 4) == 0) {
            if (!got_ihdr || zlen + clen > PS_IMG_MAX_PAYLOAD_BYTES) { free(zbuf); return 1; }
            if (zlen + clen > zcap) {
                size_t ncap = zcap ? zcap * 2u : 4096u;
                while (ncap < zlen + clen) ncap *= 2u;
                uint8_t *nb = (uint8_t *)realloc(zbuf, ncap);
                if (!nb) { free(zbuf); return 1; }
                zbuf = nb;
                zcap = ncap;
            }
            if (clen > 0) memcpy(zbuf + zlen, cdata, clen);
            zlen += clen;
        } else if (memcmp(ctype, "IEND", 4) == 0) {
            got_iend = 1;
            break;
        }
        pos += (size_t)clen + 4u;
    }

    if (!got_ihdr || !got_iend || zlen == 0 || (color_type == 3 && n_plte == 0)) {
        free(zbuf);
        if (err && err_cap) snprintf(err, err_cap, "incomplete PNG stream");
        return 1;
    }

    size_t channels = (color_type == 0) ? 1u :
                      (color_type == 2) ? 3u :
                      (color_type == 3) ? 1u :
                      (color_type == 4) ? 2u : 4u;
    size_t bpp = channels * (size_t)(bit_depth / 8);
    size_t row_bytes = (size_t)w * bpp;
    size_t raw_cap = (row_bytes + 1u) * (size_t)h;
    uint8_t *raw = (uint8_t *)malloc(raw_cap);
    if (!raw) { free(zbuf); return 1; }

    size_t raw_len = 0;
    int inf_rc = ps_zlib_inflate(zbuf, zlen, raw, raw_cap, &raw_len);
    free(zbuf);
    if (inf_rc != 0 || raw_len != raw_cap) {
        free(raw);
        if (err && err_cap) snprintf(err, err_cap, "PNG zlib inflate failed");
        return 1;
    }

    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
    uint8_t *prev_line = (uint8_t *)calloc(row_bytes, 1);
    uint8_t *cur_line = (uint8_t *)malloc(row_bytes);
    if (!rgb || !prev_line || !cur_line) {
        free(raw); free(rgb); free(prev_line); free(cur_line);
        return 1;
    }

    for (int y = 0; y < h; y++) {
        const uint8_t *s = raw + (size_t)y * (row_bytes + 1u);
        uint8_t filt = s[0];
        const uint8_t *line = s + 1u;
        for (size_t i = 0; i < row_bytes; i++) {
            int a = (i >= bpp) ? cur_line[i - bpp] : 0;
            int b = prev_line[i];
            int c = (i >= bpp) ? prev_line[i - bpp] : 0;
            uint8_t v = line[i];
            switch (filt) {
                case 0: cur_line[i] = v; break;
                case 1: cur_line[i] = (uint8_t)(v + a); break;
                case 2: cur_line[i] = (uint8_t)(v + b); break;
                case 3: cur_line[i] = (uint8_t)(v + ((a + b) >> 1)); break;
                case 4: cur_line[i] = (uint8_t)(v + ps_paeth(a, b, c)); break;
                default:
                    free(raw); free(rgb); free(prev_line); free(cur_line);
                    if (err && err_cap) snprintf(err, err_cap, "invalid PNG scanline filter %u", (unsigned)filt);
                    return 1;
            }
        }
        uint8_t *drow = rgb + (size_t)y * (size_t)w * 3u;
        size_t step = (bit_depth == 16) ? 2u : 1u;
        for (int x = 0; x < w; x++) {
            const uint8_t *px = cur_line + (size_t)x * bpp;
            if (color_type == 2 || color_type == 6) {
                drow[x * 3 + 0] = px[0 * step];
                drow[x * 3 + 1] = px[1 * step];
                drow[x * 3 + 2] = px[2 * step];
            } else if (color_type == 0 || color_type == 4) {
                drow[x * 3 + 0] = drow[x * 3 + 1] = drow[x * 3 + 2] = px[0];
            } else {
                uint8_t idx = px[0];
                if ((int)idx >= n_plte) {
                    free(raw); free(rgb); free(prev_line); free(cur_line);
                    if (err && err_cap) snprintf(err, err_cap, "PNG palette index %u out of range", (unsigned)idx);
                    return 1;
                }
                drow[x * 3 + 0] = plte[idx][0];
                drow[x * 3 + 1] = plte[idx][1];
                drow[x * 3 + 2] = plte[idx][2];
            }
        }
        memcpy(prev_line, cur_line, row_bytes);
    }

    free(raw);
    free(prev_line);
    free(cur_line);
    out->rgb = rgb;
    out->width = w;
    out->height = h;
    return 0;
}

typedef struct {
    int32_t maxcode[17];
    int32_t valoffset[17];
    uint8_t vals[256];
    int     present;
} PsJpegHuff;

typedef struct {
    uint8_t id;
    uint8_t h_samp;
    uint8_t v_samp;
    uint8_t qt_id;
    uint8_t dc_id;
    uint8_t ac_id;
    int     dc_pred;
} PsJpegComp;

typedef struct {
    const uint8_t *src;
    size_t         len;
    size_t         pos;
    uint32_t       bitbuf;
    int            bitcnt;
    int            hit_marker;
} PsJpegBits;

static const uint8_t ps_jpeg_zigzag[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

static int ps_jbits_next_bit(PsJpegBits *jb) {
    if (jb->bitcnt == 0) {
        if (jb->hit_marker || jb->pos >= jb->len) return -1;
        uint8_t b = jb->src[jb->pos++];
        if (b == 0xffu) {
            while (jb->pos < jb->len && jb->src[jb->pos] == 0xffu) jb->pos++;
            if (jb->pos >= jb->len) return -1;
            uint8_t b2 = jb->src[jb->pos++];
            if (b2 != 0x00u) {
                jb->pos -= 2u;
                jb->hit_marker = 1;
                return -1;
            }
        }
        jb->bitbuf = b;
        jb->bitcnt = 8;
    }
    int bit = (int)((jb->bitbuf >> (jb->bitcnt - 1)) & 1u);
    jb->bitcnt--;
    return bit;
}

static int ps_jbits_recv(PsJpegBits *jb, int nbits, int *out_val) {
    uint32_t v = 0;
    for (int i = 0; i < nbits; i++) {
        int b = ps_jbits_next_bit(jb);
        if (b < 0) return -1;
        v = (v << 1) | (uint32_t)b;
    }
    if (nbits > 0 && v < (1u << (nbits - 1))) {
        *out_val = (int)v - (int)((1u << nbits) - 1u);
    } else {
        *out_val = (int)v;
    }
    return 0;
}

static int ps_jhuff_decode(PsJpegBits *jb, const PsJpegHuff *h) {
    int32_t code = 0;
    for (int bits = 1; bits <= 16; bits++) {
        int b = ps_jbits_next_bit(jb);
        if (b < 0) return -1;
        code = (code << 1) | b;
        if (code <= h->maxcode[bits]) {
            int idx = code + h->valoffset[bits];
            if (idx < 0 || idx >= 256) return -1;
            return h->vals[idx];
        }
    }
    return -1;
}

static uint8_t ps_clamp_u8(int v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

static void ps_jpeg_idct8x8(const float coeff[64], const float idct_cos[8][8], uint8_t out[64]) {
    float tmp[64];
    for (int y = 0; y < 8; y++) {
        for (int x = 0; x < 8; x++) {
            float sum = 0.0f;
            for (int u = 0; u < 8; u++) sum += coeff[y * 8 + u] * idct_cos[u][x];
            tmp[y * 8 + x] = sum;
        }
    }
    for (int y = 0; y < 8; y++) {
        for (int x = 0; x < 8; x++) {
            float sum = 0.0f;
            for (int v = 0; v < 8; v++) sum += tmp[v * 8 + x] * idct_cos[v][y];
            out[y * 8 + x] = ps_clamp_u8((int)lrintf(0.25f * sum + 128.0f));
        }
    }
}

static int ps_decode_jpeg_baseline(const uint8_t *bytes, size_t len, int max_dim,
                                   PsImageRGB *out, char *err, size_t err_cap) {
    if (len < 4 || bytes[0] != 0xffu || bytes[1] != 0xd8u) return 1;
    uint16_t qt[4][64];
    int qt_present[4] = {0, 0, 0, 0};
    PsJpegHuff dc_huff[4], ac_huff[4];
    memset(qt, 0, sizeof qt);
    memset(dc_huff, 0, sizeof dc_huff);
    memset(ac_huff, 0, sizeof ac_huff);

    PsJpegComp comps[3];
    memset(comps, 0, sizeof comps);
    int n_comp = 0, w = 0, h = 0, got_sof = 0;
    uint16_t restart_interval = 0;
    size_t pos = 2;

    float idct_cos[8][8];
    for (int u = 0; u < 8; u++) {
        float cu = (u == 0) ? (1.0f / sqrtf(2.0f)) : 1.0f;
        for (int x = 0; x < 8; x++) {
            idct_cos[u][x] = cu * cosf((float)((2 * x + 1) * u) * (float)(3.14159265358979323846 / 16.0));
        }
    }

    while (pos + 2u <= len) {
        if (bytes[pos] != 0xffu) { pos++; continue; }
        while (pos < len && bytes[pos] == 0xffu) pos++;
        if (pos >= len) break;
        uint8_t marker = bytes[pos++];
        if (marker == 0xd8u || marker == 0x00u) continue;
        if (marker == 0xd9u) break;
        if (pos + 2u > len) break;
        uint16_t seg_len = img_rd_be16(bytes + pos);
        if (seg_len < 2u || pos + seg_len > len) {
            if (err && err_cap) snprintf(err, err_cap, "truncated JPEG segment 0xff%02x", (unsigned)marker);
            return 1;
        }
        const uint8_t *seg = bytes + pos + 2u;
        size_t body_len = (size_t)seg_len - 2u;

        if (marker == 0xdbu) {
            size_t o = 0;
            while (o < body_len) {
                uint8_t pq_tq = seg[o++];
                int pq = (pq_tq >> 4) & 0x0f;
                int tq = pq_tq & 0x0f;
                if (tq >= 4 || pq > 1) return 1;
                size_t qbytes = pq ? 128u : 64u;
                if (body_len - o < qbytes) return 1;
                for (int k = 0; k < 64; k++) {
                    qt[tq][ps_jpeg_zigzag[k]] = pq ? img_rd_be16(seg + o + (size_t)k * 2u) : seg[o + (size_t)k];
                }
                qt_present[tq] = 1;
                o += qbytes;
            }
        } else if (marker == 0xc4u) {
            size_t o = 0;
            while (o < body_len) {
                if (body_len - o < 17u) return 1;
                uint8_t tc_th = seg[o++];
                int tc = (tc_th >> 4) & 0x0f;
                int th = tc_th & 0x0f;
                if (tc > 1 || th >= 4) return 1;
                PsJpegHuff *dst_h = (tc == 0) ? &dc_huff[th] : &ac_huff[th];
                int counts[17];
                int total = 0;
                for (int b = 1; b <= 16; b++) {
                    counts[b] = seg[o++];
                    total += counts[b];
                }
                if (total > 256 || body_len - o < (size_t)total) return 1;
                memcpy(dst_h->vals, seg + o, (size_t)total);
                o += (size_t)total;
                int32_t code = 0;
                int k = 0;
                for (int b = 1; b <= 16; b++) {
                    if (counts[b] == 0) {
                        dst_h->maxcode[b] = -1;
                        dst_h->valoffset[b] = 0;
                    } else {
                        dst_h->valoffset[b] = k - code;
                        code += counts[b];
                        dst_h->maxcode[b] = code - 1;
                        k += counts[b];
                    }
                    code <<= 1;
                }
                dst_h->present = 1;
            }
        } else if (marker == 0xddu) {
            if (body_len != 2u) return 1;
            restart_interval = img_rd_be16(seg);
        } else if (marker == 0xc0u) {
            if (body_len < 6u || seg[0] != 8u) return 1;
            h = (int)img_rd_be16(seg + 1u);
            w = (int)img_rd_be16(seg + 3u);
            n_comp = seg[5];
            if (ps_img_check_dims(w, h, max_dim, err, err_cap) != 0) return 1;
            if ((n_comp != 1 && n_comp != 3) || body_len != 6u + (size_t)n_comp * 3u) return 1;
            for (int c = 0; c < n_comp; c++) {
                comps[c].id     = seg[6 + c * 3 + 0];
                uint8_t hv      = seg[6 + c * 3 + 1];
                comps[c].h_samp = (hv >> 4) & 0x0f;
                comps[c].v_samp = hv & 0x0f;
                comps[c].qt_id  = seg[6 + c * 3 + 2];
                if (comps[c].h_samp < 1 || comps[c].h_samp > 2 ||
                    comps[c].v_samp < 1 || comps[c].v_samp > 2 || comps[c].qt_id >= 4) return 1;
            }
            got_sof = 1;
        } else if (marker == 0xdau) {
            if (!got_sof || body_len < 1u + (size_t)n_comp * 2u + 3u || seg[0] != (uint8_t)n_comp) return 1;
            for (int s = 0; s < n_comp; s++) {
                uint8_t cid = seg[1 + s * 2 + 0];
                uint8_t td_ta = seg[1 + s * 2 + 1];
                int found = -1;
                for (int c = 0; c < n_comp; c++) {
                    if (comps[c].id == cid) { found = c; break; }
                }
                if (found < 0) return 1;
                comps[found].dc_id = (td_ta >> 4) & 0x0f;
                comps[found].ac_id = td_ta & 0x0f;
                if (comps[found].dc_id >= 4 || comps[found].ac_id >= 4 ||
                    !dc_huff[comps[found].dc_id].present ||
                    !ac_huff[comps[found].ac_id].present ||
                    !qt_present[comps[found].qt_id]) return 1;
            }
            pos += seg_len;

            int max_h = 1, max_v = 1;
            for (int c = 0; c < n_comp; c++) {
                if (comps[c].h_samp > max_h) max_h = comps[c].h_samp;
                if (comps[c].v_samp > max_v) max_v = comps[c].v_samp;
            }
            int mcu_w = max_h * 8, mcu_h = max_v * 8;
            int mcus_x = (w + mcu_w - 1) / mcu_w;
            int mcus_y = (h + mcu_h - 1) / mcu_h;

            uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
            if (!rgb) return 1;

            PsJpegBits jb = { bytes, len, pos, 0, 0, 0 };
            int mcu_counter = 0;
            uint8_t blk_px[3][4][64];

            for (int my = 0; my < mcus_y; my++) {
                for (int mx = 0; mx < mcus_x; mx++) {
                    if (restart_interval > 0 && mcu_counter > 0 && (mcu_counter % restart_interval) == 0) {
                        jb.bitbuf = 0; jb.bitcnt = 0; jb.hit_marker = 0;
                        while (jb.pos < jb.len && jb.src[jb.pos] != 0xffu) jb.pos++;
                        while (jb.pos < jb.len && jb.src[jb.pos] == 0xffu) jb.pos++;
                        if (jb.pos < jb.len && jb.src[jb.pos] >= 0xd0u && jb.src[jb.pos] <= 0xd7u) jb.pos++;
                        for (int c = 0; c < n_comp; c++) comps[c].dc_pred = 0;
                    }
                    for (int c = 0; c < n_comp; c++) {
                        int nblk = comps[c].h_samp * comps[c].v_samp;
                        for (int bi = 0; bi < nblk; bi++) {
                            float coeff[64];
                            memset(coeff, 0, sizeof coeff);
                            int dc_cat = ps_jhuff_decode(&jb, &dc_huff[comps[c].dc_id]);
                            if (dc_cat < 0 || dc_cat > 11) { free(rgb); return 1; }
                            int dc_diff = 0;
                            if (ps_jbits_recv(&jb, dc_cat, &dc_diff) != 0) { free(rgb); return 1; }
                            comps[c].dc_pred += dc_diff;
                            coeff[0] = (float)(comps[c].dc_pred * (int)qt[comps[c].qt_id][0]);
                            int k = 1;
                            while (k < 64) {
                                int rs = ps_jhuff_decode(&jb, &ac_huff[comps[c].ac_id]);
                                if (rs < 0) { free(rgb); return 1; }
                                if (rs == 0x00) break;
                                int r = (rs >> 4) & 0x0f;
                                int s = rs & 0x0f;
                                if (s == 0) {
                                    if (r != 15) { free(rgb); return 1; }
                                    k += 16;
                                } else {
                                    k += r;
                                    if (k >= 64) { free(rgb); return 1; }
                                    int ac_val = 0;
                                    if (ps_jbits_recv(&jb, s, &ac_val) != 0) { free(rgb); return 1; }
                                    int zz = ps_jpeg_zigzag[k];
                                    coeff[zz] = (float)(ac_val * (int)qt[comps[c].qt_id][zz]);
                                    k++;
                                }
                            }
                            ps_jpeg_idct8x8(coeff, idct_cos, blk_px[c][bi]);
                        }
                    }
                    for (int py = 0; py < mcu_h; py++) {
                        int iy = my * mcu_h + py;
                        if (iy >= h) break;
                        uint8_t *drow = rgb + (size_t)iy * (size_t)w * 3u;
                        for (int px = 0; px < mcu_w; px++) {
                            int ix = mx * mcu_w + px;
                            if (ix >= w) break;
                            if (n_comp == 1) {
                                int cy = (py * comps[0].v_samp) / max_v;
                                int cx = (px * comps[0].h_samp) / max_h;
                                int bi = (cy / 8) * comps[0].h_samp + (cx / 8);
                                uint8_t Y = blk_px[0][bi][(cy % 8) * 8 + (cx % 8)];
                                drow[ix * 3 + 0] = drow[ix * 3 + 1] = drow[ix * 3 + 2] = Y;
                            } else {
                                uint8_t ycbcr[3];
                                for (int c = 0; c < 3; c++) {
                                    int cy = (py * comps[c].v_samp) / max_v;
                                    int cx = (px * comps[c].h_samp) / max_h;
                                    int bi = (cy / 8) * comps[c].h_samp + (cx / 8);
                                    ycbcr[c] = blk_px[c][bi][(cy % 8) * 8 + (cx % 8)];
                                }
                                float Y  = (float)ycbcr[0];
                                float Cb = (float)ycbcr[1] - 128.0f;
                                float Cr = (float)ycbcr[2] - 128.0f;
                                drow[ix * 3 + 0] = ps_clamp_u8((int)lrintf(Y + 1.402f * Cr));
                                drow[ix * 3 + 1] = ps_clamp_u8((int)lrintf(Y - 0.344136f * Cb - 0.714136f * Cr));
                                drow[ix * 3 + 2] = ps_clamp_u8((int)lrintf(Y + 1.772f * Cb));
                            }
                        }
                    }
                    mcu_counter++;
                }
            }
            out->rgb = rgb;
            out->width = w;
            out->height = h;
            return 0;
        }
        pos += seg_len;
    }
    if (err && err_cap) snprintf(err, err_cap, "unsupported or incomplete JPEG stream");
    return 1;
}

int ps_image_decode_bytes_rgb(const uint8_t *bytes, size_t len, int max_dim,
                              PsImageRGB *out_img, char *err, size_t err_cap) {
    if (err && err_cap) err[0] = '\0';
    if (!out_img) return 1;
    memset(out_img, 0, sizeof *out_img);
    if (!bytes || len < 4) {
        if (err && err_cap) snprintf(err, err_cap, "empty or truncated image buffer");
        return 1;
    }
    if (len > PS_IMG_MAX_PAYLOAD_BYTES) {
        if (err && err_cap) snprintf(err, err_cap, "image buffer %zu B exceeds limit", len);
        return 1;
    }
    if (bytes[0] == 'P' && (bytes[1] == '6' || bytes[1] == '5' || bytes[1] == '3')) {
        return ps_decode_pnm(bytes, len, max_dim, out_img, err, err_cap);
    }
    if (len >= 8 && bytes[0] == 137u && bytes[1] == 80u && bytes[2] == 78u && bytes[3] == 71u) {
        return ps_decode_png(bytes, len, max_dim, out_img, err, err_cap);
    }
    if (bytes[0] == 0xffu && bytes[1] == 0xd8u) {
        return ps_decode_jpeg_baseline(bytes, len, max_dim, out_img, err, err_cap);
    }
    if (bytes[0] == 'B' && bytes[1] == 'M') {
        return ps_decode_bmp(bytes, len, max_dim, out_img, err, err_cap);
    }
    if (err && err_cap) snprintf(err, err_cap, "unrecognized or unsupported image format");
    return 1;
}

int ps_image_decode_data_uri_rgb(const char *uri, size_t uri_len, int max_dim,
                                 PsImageRGB *out_img, char *err, size_t err_cap) {
    uint8_t *raw = NULL;
    size_t raw_len = 0;
    char mime[64] = "";
    if (ps_image_decode_data_uri(uri, uri_len, mime, sizeof mime, &raw, &raw_len, err, err_cap) != 0) {
        return 1;
    }
    int rc = ps_image_decode_bytes_rgb(raw, raw_len, max_dim, out_img, err, err_cap);
    free(raw);
    return rc;
}
