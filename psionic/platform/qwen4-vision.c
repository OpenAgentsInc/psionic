/* Standalone Qwen4 multimodal vision encoder runtime (`mmproj` `qwen3vl_merger`),
   PNG/JPEG/PPM/BMP/data-URL decoder, Pillow-exact 22-bit fixed-point bicubic
   resizer, smart_resize, 3D interleaved M-RoPE position planner, and Layer-1
   PLE stand-in token helpers for Psionic Qwen4. */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#else
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "qwen4-vision.h"

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __APPLE__
#include <vecLib/vecLib.h>
#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#else
#ifndef _WIN32
#include <pthread.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif
#endif

#if defined(QWEN4_HAS_COAX_BUNDLE)
#include "qwen4-coax-bundle.h"
#endif

static volatile uint64_t g_q4v_encode_count = 0;

uint64_t qwen4_vision_encode_count(void) {
#if defined(_MSC_VER)
    return g_q4v_encode_count;
#else
    return __atomic_load_n(&g_q4v_encode_count, __ATOMIC_RELAXED);
#endif
}

#define Q4V_INT32_MAX      2147483647LL
#define Q4V_MAX_MEM_BYTES  1125899906842624LL
#define Q4V_MAX_IMAGE_DIM  65536LL
#define Q4V_MAX_MERGED_DIM 2048LL
#define Q4V_MAX_FRAMES     4096LL
#define Q4V_PI             3.14159265358979323846
#define Q4V_SQRT_2_OVER_PI 0.79788456080286535587989211986876f
#define Q4V_GELU_COEF_A    0.044715f

static void q4v_set_err(char *err, size_t err_bytes, const char *fmt, ...) {
    if (!err || err_bytes == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_bytes, fmt, ap);
    va_end(ap);
}

const char *qwen4_vision_code_name(Qwen4VisionCode code) {
    switch (code) {
        case QWEN4_VISION_OK:               return "ok";
        case QWEN4_VISION_BAD_DIMS:         return "bad_dims";
        case QWEN4_VISION_BAD_FACTOR:       return "bad_factor";
        case QWEN4_VISION_BAD_PIXEL_BUDGET: return "bad_pixel_budget";
        case QWEN4_VISION_BAD_ASPECT:       return "bad_aspect";
        case QWEN4_VISION_BAD_TOKEN_STREAM: return "bad_token_stream";
        case QWEN4_VISION_GRID_MISMATCH:    return "grid_mismatch";
        case QWEN4_VISION_BAD_PLE:          return "bad_ple";
        case QWEN4_VISION_BAD_MMPROJ:       return "bad_mmproj";
        case QWEN4_VISION_BAD_IMAGE:        return "bad_image";
        case QWEN4_VISION_BAD_BASE64:       return "bad_base64";
        case QWEN4_VISION_LIMIT_EXCEEDED:   return "limit_exceeded";
        case QWEN4_VISION_IO:               return "io";
        default:                            return "unknown";
    }
}

#define Q4V_ALIGN64(n) (((size_t)(n) + 63u) & ~(size_t)63u)

static void *q4v_aligned_calloc_f32(size_t n_floats, size_t *out_bytes) {
    if (n_floats == 0 || n_floats > (SIZE_MAX / sizeof(float)) - 16384u) return NULL;
    size_t bytes = n_floats * sizeof(float);
    size_t aligned_bytes = (bytes + 16383u) & ~(size_t)16383u;
    void *ptr = NULL;
#if defined(_POSIX_C_SOURCE) || defined(__APPLE__)
    if (posix_memalign(&ptr, 16384, aligned_bytes) != 0) return NULL;
    memset(ptr, 0, aligned_bytes);
    if (out_bytes) *out_bytes = aligned_bytes;
    return ptr;
#else
    ptr = calloc(aligned_bytes, 1);
    if (ptr && out_bytes) *out_bytes = aligned_bytes;
    return ptr;
#endif
}

/* ==========================================================================
   1. Authority Vision Math Mirrors (Smart Resize, 3D M-RoPE, Layer-1 PLE)
   ========================================================================== */

static int64_t q4v_round_half_even_div(int64_t n, int64_t d) {
    int64_t q = n / d;
    int64_t twice_rem = 2 * (n % d);
    if (twice_rem > d || (twice_rem == d && (q % 2) == 1)) return q + 1;
    return q;
}

static int64_t q4v_ceil_f64(double x) {
    return -(int64_t)floor(-x);
}

int qwen4_vision_smart_resize(int64_t height,
                              int64_t width,
                              int64_t n_frames,
                              int64_t patch_size,
                              int64_t temporal_patch_size,
                              int64_t spatial_merge_size,
                              int64_t min_pixels,
                              int64_t max_pixels,
                              Qwen4VisionGrid *out) {
    if (out) memset(out, 0, sizeof *out);
    if (height < 1 || height > Q4V_MAX_IMAGE_DIM ||
        width < 1 || width > Q4V_MAX_IMAGE_DIM ||
        n_frames < 1 || n_frames > Q4V_MAX_FRAMES) {
        return QWEN4_VISION_BAD_DIMS;
    }
    if (patch_size < 1 || patch_size > 256 ||
        temporal_patch_size < 1 || temporal_patch_size > 16 ||
        spatial_merge_size < 1 || spatial_merge_size > 16) {
        return QWEN4_VISION_BAD_FACTOR;
    }
    int64_t factor = patch_size * spatial_merge_size;
    int64_t factor_area = factor * factor;
    if (min_pixels < factor_area || max_pixels < min_pixels || max_pixels > Q4V_MAX_MEM_BYTES) {
        return QWEN4_VISION_BAD_PIXEL_BUDGET;
    }

    int64_t h_eff = height;
    int64_t w_eff = width;
    int64_t lo_in = h_eff < w_eff ? h_eff : w_eff;
    if (n_frames > 1 && temporal_patch_size > 1 && lo_in < factor) {
        h_eff = (h_eff * factor) / lo_in;
        w_eff = (w_eff * factor) / lo_in;
    }

    int64_t hi_side = h_eff > w_eff ? h_eff : w_eff;
    int64_t lo_side = h_eff < w_eff ? h_eff : w_eff;
    if (hi_side > QWEN4_VIS_MAX_ASPECT_RATIO * lo_side) {
        return QWEN4_VISION_BAD_ASPECT;
    }

    int64_t padded_frames = ((n_frames + temporal_patch_size - 1) / temporal_patch_size) * temporal_patch_size;
    int64_t grid_t = padded_frames / temporal_patch_size;
    int64_t t_budget = (n_frames > 1) ? padded_frames : 1;

    int64_t h_bar = q4v_round_half_even_div(h_eff, factor) * factor;
    int64_t w_bar = q4v_round_half_even_div(w_eff, factor) * factor;
    int64_t cur_pixels = t_budget * h_bar * w_bar;
    double raw_pixels = (double)(t_budget * h_eff * w_eff);

    if (cur_pixels > max_pixels) {
        double beta = sqrt(raw_pixels / (double)max_pixels);
        h_bar = (int64_t)floor((double)h_eff / beta / (double)factor) * factor;
        w_bar = (int64_t)floor((double)w_eff / beta / (double)factor) * factor;
    } else if (cur_pixels < min_pixels) {
        double beta = sqrt((double)min_pixels / raw_pixels);
        h_bar = q4v_ceil_f64((double)h_eff * beta / (double)factor) * factor;
        w_bar = q4v_ceil_f64((double)w_eff * beta / (double)factor) * factor;
    }

    if (h_bar < factor) h_bar = factor;
    if (w_bar < factor) w_bar = factor;

    int64_t grid_h = h_bar / patch_size;
    int64_t grid_w = w_bar / patch_size;
    int64_t merged_h = grid_h / spatial_merge_size;
    int64_t merged_w = grid_w / spatial_merge_size;

    if (out) {
        out->resized_height = h_bar;
        out->resized_width  = w_bar;
        out->padded_frames  = padded_frames;
        out->grid_t         = grid_t;
        out->grid_h         = grid_h;
        out->grid_w         = grid_w;
        out->merged_h       = merged_h;
        out->merged_w       = merged_w;
        out->n_patches      = grid_t * grid_h * grid_w;
        out->n_vis_tokens   = grid_t * merged_h * merged_w;
    }
    return QWEN4_VISION_OK;
}

int qwen4_vision_imrope_axis(int64_t sector, const int64_t sections[4]) {
    if (!sections) return -1;
    if (sections[0] < 0 || sections[1] < 0 || sections[2] < 0 || sections[3] < 0) return -1;
    int64_t total = sections[0] + sections[1] + sections[2] + sections[3];
    if (sector < 0 || sector >= total) return -1;
    int64_t triplet = sector / 3;
    int64_t lane = sector % 3;
    if (lane == 0 && triplet < sections[0]) return 0;
    if (lane == 1 && triplet < sections[1]) return 1;
    if (lane == 2 && triplet < sections[2]) return 2;
    return 3;
}

int qwen4_vision_is_visual_pad(int32_t token_id) {
    return token_id == QWEN4_IMAGE_PAD_TOKEN || token_id == QWEN4_VIDEO_PAD_TOKEN;
}

int qwen4_vision_mrope_positions(const int32_t *tokens,
                                 size_t n_tokens,
                                 const Qwen4VisionSpan *spans,
                                 size_t n_spans,
                                 int64_t start_pos,
                                 int32_t *pos_t,
                                 int32_t *pos_h,
                                 int32_t *pos_w,
                                 Qwen4MropePlan *out_plan) {
    if (out_plan) memset(out_plan, 0, sizeof *out_plan);
    if (start_pos < 0 || start_pos > Q4V_INT32_MAX || (int64_t)n_tokens > Q4V_INT32_MAX) {
        return QWEN4_VISION_BAD_DIMS;
    }
    if (n_tokens > 0 && (!tokens || !pos_t || !pos_h || !pos_w)) {
        return QWEN4_VISION_BAD_DIMS;
    }
    if (n_spans > 0 && !spans) {
        return QWEN4_VISION_BAD_DIMS;
    }

    /* Pass 1: validate complete token stream & span geometry before touching outputs. */
    size_t i = 0, g = 0;
    int64_t p = start_pos;
    int64_t vis_toks = 0;
    while (i < n_tokens) {
        int32_t tok = tokens[i];
        if (tok < 0 || tok == QWEN4_VISION_END_TOKEN ||
            tok == QWEN4_IMAGE_PAD_TOKEN || tok == QWEN4_VIDEO_PAD_TOKEN) {
            return QWEN4_VISION_BAD_TOKEN_STREAM;
        }
        if (tok == QWEN4_VISION_START_TOKEN) {
            if (g >= n_spans) return QWEN4_VISION_GRID_MISMATCH;
            const Qwen4VisionSpan *sp = &spans[g];
            if (sp->merged_t < 1 || sp->merged_h < 1 || sp->merged_w < 1 ||
                sp->merged_t > Q4V_MAX_FRAMES ||
                sp->merged_h > Q4V_MAX_MERGED_DIM ||
                sp->merged_w > Q4V_MAX_MERGED_DIM) {
                return QWEN4_VISION_BAD_DIMS;
            }
            uint64_t cnt_u = (uint64_t)sp->merged_t * (uint64_t)sp->merged_h * (uint64_t)sp->merged_w;
            if (cnt_u > (uint64_t)n_tokens || i + 1u + (size_t)cnt_u >= n_tokens) {
                return QWEN4_VISION_BAD_TOKEN_STREAM;
            }
            size_t cnt = (size_t)cnt_u;
            int32_t want_pad = sp->is_video ? QWEN4_VIDEO_PAD_TOKEN : QWEN4_IMAGE_PAD_TOKEN;
            for (size_t k = 0; k < cnt; k++) {
                if (tokens[i + 1u + k] != want_pad) return QWEN4_VISION_BAD_TOKEN_STREAM;
            }
            if (tokens[i + 1u + cnt] != QWEN4_VISION_END_TOKEN) {
                return QWEN4_VISION_BAD_TOKEN_STREAM;
            }
            int64_t step_max = sp->merged_t;
            if (sp->merged_h > step_max) step_max = sp->merged_h;
            if (sp->merged_w > step_max) step_max = sp->merged_w;
            p += step_max + 2;
            vis_toks += (int64_t)cnt;
            g += 1u;
            i += cnt + 2u;
        } else {
            p += 1;
            i += 1u;
        }
        if (p > Q4V_INT32_MAX) return QWEN4_VISION_BAD_DIMS;
    }
    if (g != n_spans) return QWEN4_VISION_GRID_MISMATCH;

    /* Pass 2: emit validated (T, H, W) positions atomically. */
    i = 0;
    g = 0;
    p = start_pos;
    while (i < n_tokens) {
        int32_t tok = tokens[i];
        if (tok == QWEN4_VISION_START_TOKEN) {
            pos_t[i] = (int32_t)p;
            pos_h[i] = (int32_t)p;
            pos_w[i] = (int32_t)p;
            p += 1;
            const Qwen4VisionSpan *sp = &spans[g];
            size_t idx = i + 1u;
            for (int64_t t = 0; t < sp->merged_t; t++) {
                for (int64_t h = 0; h < sp->merged_h; h++) {
                    for (int64_t w = 0; w < sp->merged_w; w++) {
                        pos_t[idx] = (int32_t)(p + t);
                        pos_h[idx] = (int32_t)(p + h);
                        pos_w[idx] = (int32_t)(p + w);
                        idx += 1u;
                    }
                }
            }
            int64_t step_max = sp->merged_t;
            if (sp->merged_h > step_max) step_max = sp->merged_h;
            if (sp->merged_w > step_max) step_max = sp->merged_w;
            p += step_max;
            pos_t[idx] = (int32_t)p;
            pos_h[idx] = (int32_t)p;
            pos_w[idx] = (int32_t)p;
            p += 1;
            g += 1u;
            i = idx + 1u;
        } else {
            pos_t[i] = (int32_t)p;
            pos_h[i] = (int32_t)p;
            pos_w[i] = (int32_t)p;
            p += 1;
            i += 1u;
        }
    }

    if (out_plan) {
        out_plan->n_tokens        = (int64_t)n_tokens;
        out_plan->n_visual_spans  = (int64_t)g;
        out_plan->n_visual_tokens = vis_toks;
        out_plan->next_pos        = p;
        out_plan->position_delta  = p - (start_pos + (int64_t)n_tokens);
    }
    return QWEN4_VISION_OK;
}

int32_t qwen4_vision_ple_standin_token(const Qwen4GGUFHParams *hp,
                                       int32_t token_id,
                                       int is_visual_embd) {
    if (!hp || hp->n_ple != 1 || hp->n_vocab < 1) return -1;
    int64_t standin = (hp->ple_image_token_id != 0) ? hp->ple_image_token_id : hp->ple_eos_token_id;
    if (standin < 0 || standin >= hp->n_vocab) return -1;
    if (is_visual_embd || qwen4_vision_is_visual_pad(token_id)) return (int32_t)standin;
    if (token_id < 0 || (int64_t)token_id >= hp->n_vocab) return -1;
    return token_id;
}

int qwen4_vision_prepare_ple_stream(const Qwen4GGUFHParams *hp,
                                    const int32_t *tokens,
                                    size_t n_tokens,
                                    uint8_t *is_embd_out,
                                    int32_t *ple_tokens_out) {
    if (!hp || hp->n_ple != 1 || hp->n_vocab < 1) return QWEN4_VISION_BAD_PLE;
    int64_t standin = (hp->ple_image_token_id != 0) ? hp->ple_image_token_id : hp->ple_eos_token_id;
    if (standin < 0 || standin >= hp->n_vocab) return QWEN4_VISION_BAD_PLE;
    if (n_tokens == 0) return QWEN4_VISION_OK;
    if (!tokens || !is_embd_out || !ple_tokens_out) return QWEN4_VISION_BAD_DIMS;

    for (size_t i = 0; i < n_tokens; i++) {
        int32_t tok = tokens[i];
        if (!qwen4_vision_is_visual_pad(tok) && (tok < 0 || (int64_t)tok >= hp->n_vocab)) {
            return QWEN4_VISION_BAD_TOKEN_STREAM;
        }
    }
    for (size_t i = 0; i < n_tokens; i++) {
        int32_t tok = tokens[i];
        if (qwen4_vision_is_visual_pad(tok)) {
            is_embd_out[i]    = 1u;
            ple_tokens_out[i] = (int32_t)standin;
        } else {
            is_embd_out[i]    = 0u;
            ple_tokens_out[i] = tok;
        }
    }
    return QWEN4_VISION_OK;
}

/* ==========================================================================
   2. Base64 `data:image/...;base64,...` Decoder & Image Loaders
   ========================================================================== */

void qwen4_image_free(Qwen4ImageRGB *img) {
    if (!img) return;
    free(img->rgb);
    img->rgb = NULL;
    img->width = 0;
    img->height = 0;
}

static int q4v_b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return (int)(c - 'A');
    if (c >= 'a' && c <= 'z') return (int)(c - 'a') + 26;
    if (c >= '0' && c <= '9') return (int)(c - '0') + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

int qwen4_vision_decode_base64_data_url(const char *data_url,
                                        uint8_t **out_bytes,
                                        size_t *out_len,
                                        char *mime_out,
                                        size_t mime_cap,
                                        char *err,
                                        size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (out_bytes) *out_bytes = NULL;
    if (out_len) *out_len = 0;
    if (mime_out && mime_cap > 0) mime_out[0] = '\0';
    if (!data_url || !out_bytes || !out_len) {
        q4v_set_err(err, err_bytes, "invalid arguments to qwen4_vision_decode_base64_data_url");
        return QWEN4_VISION_BAD_BASE64;
    }

    if (strncmp(data_url, "data:", 5) != 0 && strncmp(data_url, "DATA:", 5) != 0) {
        q4v_set_err(err, err_bytes, "missing data: prefix");
        return QWEN4_VISION_BAD_BASE64;
    }
    const char *meta = data_url + 5;
    const char *comma = strchr(meta, ',');
    if (!comma) {
        q4v_set_err(err, err_bytes, "missing comma separator in data URL");
        return QWEN4_VISION_BAD_BASE64;
    }
    size_t meta_len = (size_t)(comma - meta);
    if (meta_len < 12 || meta_len > 256) {
        q4v_set_err(err, err_bytes, "invalid metadata header in data URL");
        return QWEN4_VISION_BAD_BASE64;
    }

    const char *semi = memchr(meta, ';', meta_len);
    if (!semi) {
        q4v_set_err(err, err_bytes, "missing ;base64 parameter in data URL");
        return QWEN4_VISION_BAD_BASE64;
    }
    size_t mime_len = (size_t)(semi - meta);
    if (mime_len < 7 || strncasecmp(meta, "image/", 6) != 0) {
        q4v_set_err(err, err_bytes, "data URL MIME must start with image/");
        return QWEN4_VISION_BAD_BASE64;
    }
    /* Verify `;base64` token appears before comma. */
    int has_b64_tag = 0;
    const char *cur = semi;
    while (cur < comma) {
        cur++; /* skip ';' */
        const char *next_semi = memchr(cur, ';', (size_t)(comma - cur));
        size_t tok_len = next_semi ? (size_t)(next_semi - cur) : (size_t)(comma - cur);
        if (tok_len == 6 && strncasecmp(cur, "base64", 6) == 0) has_b64_tag = 1;
        cur += tok_len;
    }
    if (!has_b64_tag) {
        q4v_set_err(err, err_bytes, "data URL missing base64 encoding tag");
        return QWEN4_VISION_BAD_BASE64;
    }
    if (mime_out && mime_cap > 0) {
        size_t cp = mime_len < (mime_cap - 1u) ? mime_len : (mime_cap - 1u);
        memcpy(mime_out, meta, cp);
        mime_out[cp] = '\0';
    }

    const char *b64 = comma + 1;
    size_t b64_raw_len = strlen(b64);
    /* Upper bound check before allocating: 4 base64 chars -> 3 bytes. */
    if ((b64_raw_len / 4u) * 3u > QWEN4_VIS_MAX_INPUT_BYTES + 1024u) {
        q4v_set_err(err, err_bytes, "data URL exceeds %llu B limit",
                    (unsigned long long)QWEN4_VIS_MAX_INPUT_BYTES);
        return QWEN4_VISION_LIMIT_EXCEEDED;
    }

    size_t cap = (b64_raw_len / 4u + 1u) * 3u;
    if (cap == 0) cap = 4;
    uint8_t *dst = (uint8_t *)malloc(cap);
    if (!dst) return QWEN4_VISION_IO;

    size_t out_n = 0;
    int quad[4] = {0, 0, 0, 0};
    int qn = 0;
    int seen_pad = 0;
    int pad_cnt = 0;

    for (size_t i = 0; i < b64_raw_len; i++) {
        unsigned char c = (unsigned char)b64[i];
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        if (c == '=') {
            seen_pad = 1;
            pad_cnt++;
            if (qn < 2 || pad_cnt > 2) {
                free(dst);
                q4v_set_err(err, err_bytes, "malformed base64 padding");
                return QWEN4_VISION_BAD_BASE64;
            }
            quad[qn++] = 0;
            if (qn == 4) {
                uint32_t v = ((uint32_t)quad[0] << 18) | ((uint32_t)quad[1] << 12) |
                             ((uint32_t)quad[2] << 6) | (uint32_t)quad[3];
                dst[out_n++] = (uint8_t)((v >> 16) & 0xffu);
                if (pad_cnt < 2) dst[out_n++] = (uint8_t)((v >> 8) & 0xffu);
                qn = 0;
            }
            continue;
        }
        if (seen_pad) {
            free(dst);
            q4v_set_err(err, err_bytes, "unexpected characters after base64 '=' padding");
            return QWEN4_VISION_BAD_BASE64;
        }
        int val = q4v_b64_val(c);
        if (val < 0) {
            free(dst);
            q4v_set_err(err, err_bytes, "invalid base64 character 0x%02x", (unsigned)c);
            return QWEN4_VISION_BAD_BASE64;
        }
        quad[qn++] = val;
        if (qn == 4) {
            uint32_t v = ((uint32_t)quad[0] << 18) | ((uint32_t)quad[1] << 12) |
                         ((uint32_t)quad[2] << 6) | (uint32_t)quad[3];
            dst[out_n++] = (uint8_t)((v >> 16) & 0xffu);
            dst[out_n++] = (uint8_t)((v >> 8) & 0xffu);
            dst[out_n++] = (uint8_t)(v & 0xffu);
            qn = 0;
        }
    }

    if (qn == 1 || (seen_pad && qn != 0)) {
        free(dst);
        q4v_set_err(err, err_bytes, "truncated base64 stream");
        return QWEN4_VISION_BAD_BASE64;
    }
    if (qn == 2) {
        uint32_t v = ((uint32_t)quad[0] << 18) | ((uint32_t)quad[1] << 12);
        dst[out_n++] = (uint8_t)((v >> 16) & 0xffu);
    } else if (qn == 3) {
        uint32_t v = ((uint32_t)quad[0] << 18) | ((uint32_t)quad[1] << 12) | ((uint32_t)quad[2] << 6);
        dst[out_n++] = (uint8_t)((v >> 16) & 0xffu);
        dst[out_n++] = (uint8_t)((v >> 8) & 0xffu);
    }

    if (out_n == 0) {
        free(dst);
        q4v_set_err(err, err_bytes, "empty base64 image payload");
        return QWEN4_VISION_BAD_BASE64;
    }
    if (out_n > QWEN4_VIS_MAX_INPUT_BYTES) {
        free(dst);
        q4v_set_err(err, err_bytes, "decoded base64 payload exceeds %llu B limit",
                    (unsigned long long)QWEN4_VIS_MAX_INPUT_BYTES);
        return QWEN4_VISION_LIMIT_EXCEEDED;
    }

    *out_bytes = dst;
    *out_len = out_n;
    return QWEN4_VISION_OK;
}

static uint16_t q4v_be16(const uint8_t *p) { return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]); }
static uint32_t q4v_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}
static uint16_t q4v_le16(const uint8_t *p) { return (uint16_t)(((uint16_t)p[1] << 8) | (uint16_t)p[0]); }
static uint32_t q4v_le32(const uint8_t *p) {
    return ((uint32_t)p[3] << 24) | ((uint32_t)p[2] << 16) | ((uint32_t)p[1] << 8) | (uint32_t)p[0];
}

static int q4v_check_decode_dims(int w, int h, int max_dim, char *err, size_t err_bytes) {
    int cap_dim = (max_dim > 0 && max_dim <= (int)Q4V_MAX_IMAGE_DIM) ? max_dim : QWEN4_VIS_MAX_DECODE_DIM;
    if (w < 1 || h < 1) {
        q4v_set_err(err, err_bytes, "invalid image dimensions %dx%d", w, h);
        return QWEN4_VISION_BAD_IMAGE;
    }
    if (w > cap_dim || h > cap_dim || (uint64_t)w * (uint64_t)h > QWEN4_VIS_MAX_RAW_PIXELS) {
        q4v_set_err(err, err_bytes, "image dimensions %dx%d exceed safety cap (%d)", w, h, cap_dim);
        return QWEN4_VISION_LIMIT_EXCEEDED;
    }
    return QWEN4_VISION_OK;
}

/* ---- Pure-C PPM/PGM (`P6`, `P5`, `P3`) Decoder ---- */

static int q4v_pnm_next_int(const uint8_t *buf, size_t len, size_t *pos, int *out_val) {
    size_t i = *pos;
    while (i < len) {
        if (buf[i] == '#') {
            while (i < len && buf[i] != '\n' && buf[i] != '\r') i++;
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

static int q4v_decode_pnm(const uint8_t *bytes, size_t len, int max_dim,
                          Qwen4ImageRGB *out, char *err, size_t err_bytes) {
    if (len < 7 || bytes[0] != 'P' || (bytes[1] != '6' && bytes[1] != '5' && bytes[1] != '3') ||
        (!isspace((unsigned char)bytes[2]) && bytes[2] != '#')) {
        return QWEN4_VISION_BAD_IMAGE;
    }
    char kind = (char)bytes[1];
    size_t pos = 2;
    int w = 0, h = 0, maxval = 0;
    if (q4v_pnm_next_int(bytes, len, &pos, &w) != 0 ||
        q4v_pnm_next_int(bytes, len, &pos, &h) != 0 ||
        q4v_pnm_next_int(bytes, len, &pos, &maxval) != 0 ||
        maxval < 1 || maxval > 65535) {
        q4v_set_err(err, err_bytes, "malformed PNM header");
        return QWEN4_VISION_BAD_IMAGE;
    }
    int drc = q4v_check_decode_dims(w, h, max_dim, err, err_bytes);
    if (drc != QWEN4_VISION_OK) return drc;

    if (pos >= len || !isspace((unsigned char)bytes[pos])) {
        q4v_set_err(err, err_bytes, "missing PNM header delimiter");
        return QWEN4_VISION_BAD_IMAGE;
    }
    pos++; /* single whitespace byte separates maxval from binary raster */

    size_t npix = (size_t)w * (size_t)h;
    uint8_t *rgb = (uint8_t *)malloc(npix * 3u);
    if (!rgb) return QWEN4_VISION_IO;

    if (kind == '6' || kind == '5') {
        size_t ch = (kind == '6') ? 3u : 1u;
        size_t bps = (maxval > 255) ? 2u : 1u;
        size_t need = npix * ch * bps;
        if (len - pos < need) {
            free(rgb);
            q4v_set_err(err, err_bytes, "truncated PNM binary raster");
            return QWEN4_VISION_BAD_IMAGE;
        }
        const uint8_t *src = bytes + pos;
        if (kind == '6' && maxval == 255) {
            memcpy(rgb, src, npix * 3u);
        } else {
            for (size_t i = 0; i < npix; i++) {
                for (size_t c = 0; c < 3u; c++) {
                    size_t sc = (ch == 3u) ? c : 0u;
                    uint32_t raw = (bps == 2u)
                        ? q4v_be16(src + (i * ch + sc) * 2u)
                        : src[i * ch + sc];
                    if (raw > (uint32_t)maxval) raw = (uint32_t)maxval;
                    rgb[i * 3u + c] = (uint8_t)((raw * 255u + (uint32_t)(maxval / 2)) / (uint32_t)maxval);
                }
            }
        }
    } else {
        for (size_t i = 0; i < npix * 3u; i++) {
            int v = 0;
            if (q4v_pnm_next_int(bytes, len, &pos, &v) != 0 || v < 0 || v > maxval) {
                free(rgb);
                q4v_set_err(err, err_bytes, "truncated/invalid ASCII P3 sample");
                return QWEN4_VISION_BAD_IMAGE;
            }
            rgb[i] = (uint8_t)(((uint32_t)v * 255u + (uint32_t)(maxval / 2)) / (uint32_t)maxval);
        }
    }

    out->rgb = rgb;
    out->width = w;
    out->height = h;
    return QWEN4_VISION_OK;
}

/* ---- Pure-C Uncompressed 24/32-bit BMP Decoder ---- */

static int q4v_decode_bmp(const uint8_t *bytes, size_t len, int max_dim,
                          Qwen4ImageRGB *out, char *err, size_t err_bytes) {
    if (len < 54 || bytes[0] != 'B' || bytes[1] != 'M') return QWEN4_VISION_BAD_IMAGE;
    uint32_t px_off = q4v_le32(bytes + 10);
    uint32_t dib_sz = q4v_le32(bytes + 14);
    if (dib_sz < 40 || px_off >= len) {
        q4v_set_err(err, err_bytes, "unsupported BMP header");
        return QWEN4_VISION_BAD_IMAGE;
    }
    int32_t w = (int32_t)q4v_le32(bytes + 18);
    int32_t h_signed = (int32_t)q4v_le32(bytes + 22);
    uint16_t planes = q4v_le16(bytes + 26);
    uint16_t bpp = q4v_le16(bytes + 28);
    uint32_t comp = q4v_le32(bytes + 30);
    if (planes != 1 || (bpp != 24 && bpp != 32) || (comp != 0 && !(comp == 3 && bpp == 32))) {
        q4v_set_err(err, err_bytes, "unsupported BMP bpp=%u compression=%u", (unsigned)bpp, (unsigned)comp);
        return QWEN4_VISION_BAD_IMAGE;
    }
    if (h_signed == INT32_MIN) return QWEN4_VISION_BAD_IMAGE;
    int top_down = (h_signed < 0);
    int h = top_down ? -h_signed : h_signed;
    int drc = q4v_check_decode_dims(w, h, max_dim, err, err_bytes);
    if (drc != QWEN4_VISION_OK) return drc;

    size_t bytes_pp = (size_t)(bpp / 8u);
    size_t row_stride = (((size_t)w * bytes_pp) + 3u) & ~(size_t)3u;
    if ((uint64_t)px_off + (uint64_t)row_stride * (uint64_t)h > (uint64_t)len) {
        q4v_set_err(err, err_bytes, "truncated BMP pixel data");
        return QWEN4_VISION_BAD_IMAGE;
    }

    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
    if (!rgb) return QWEN4_VISION_IO;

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
    return QWEN4_VISION_OK;
}

/* ---- Pure-C RFC 1950/1951 Zlib + DEFLATE + PNG Decoder ---- */

typedef struct {
    const uint8_t *src;
    size_t         len;
    size_t         pos;
    uint32_t       bitbuf;
    int            bitcnt;
} Q4vBitStream;

typedef struct {
    uint16_t counts[16];
    uint16_t symbols[288];
} Q4vHuff;

static int q4v_bs_fill(Q4vBitStream *bs, int need) {
    while (bs->bitcnt < need) {
        if (bs->pos >= bs->len) return -1;
        bs->bitbuf |= (uint32_t)bs->src[bs->pos++] << bs->bitcnt;
        bs->bitcnt += 8;
    }
    return 0;
}

static int q4v_bs_read(Q4vBitStream *bs, int n, uint32_t *out) {
    if (n == 0) { *out = 0; return 0; }
    if (q4v_bs_fill(bs, n) != 0) return -1;
    *out = bs->bitbuf & ((1u << n) - 1u);
    bs->bitbuf >>= n;
    bs->bitcnt -= n;
    return 0;
}

static int q4v_huff_build(Q4vHuff *h, const uint8_t *lengths, int n_syms) {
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
        offs[bits] = (uint16_t)( (bits == 1) ? 0u : (offs[bits - 1] + h->counts[bits - 1]) );
    }
    for (int i = 0; i < n_syms; i++) {
        uint8_t l = lengths[i];
        if (l > 0) h->symbols[offs[l]++] = (uint16_t)i;
    }
    return 0;
}

static int q4v_huff_decode(Q4vBitStream *bs, const Q4vHuff *h) {
    uint32_t code = 0, first = 0, idx = 0;
    for (int bits = 1; bits <= 15; bits++) {
        uint32_t bit = 0;
        if (q4v_bs_read(bs, 1, &bit) != 0) return -1;
        code |= bit;
        uint32_t cnt = h->counts[bits];
        if (code < first + cnt) return (int)h->symbols[idx + (code - first)];
        idx += cnt;
        first = (first + cnt) << 1;
        code <<= 1;
    }
    return -1;
}

static uint32_t q4v_adler32(const uint8_t *data, size_t len) {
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

static int q4v_zlib_inflate(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap, size_t *out_len) {
    if (src_len < 6) return -1;
    uint8_t cmf = src[0], flg = src[1];
    if ((cmf & 0x0fu) != 8u || ((cmf >> 4) > 7u) || ((((uint32_t)cmf << 8) | flg) % 31u) != 0u || (flg & 0x20u)) {
        return -1;
    }
    Q4vBitStream bs = { src + 2, src_len - 6, 0, 0, 0 };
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
        if (q4v_bs_read(&bs, 1, &bfinal) != 0 || q4v_bs_read(&bs, 2, &btype) != 0) return -1;
        if (btype == 0u) {
            bs.bitbuf = 0;
            bs.bitcnt = 0;
            if (bs.pos + 4u > bs.len) return -1;
            uint16_t blen = q4v_le16(bs.src + bs.pos);
            uint16_t nlen = q4v_le16(bs.src + bs.pos + 2u);
            bs.pos += 4u;
            if ((uint16_t)~blen != nlen || bs.pos + blen > bs.len || out + blen > dst_cap) return -1;
            if (blen > 0) memcpy(dst + out, bs.src + bs.pos, blen);
            bs.pos += blen;
            out += blen;
        } else if (btype == 1u || btype == 2u) {
            Q4vHuff lit_h, dist_h;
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
                if (q4v_bs_read(&bs, 5, &u_hlit) != 0 ||
                    q4v_bs_read(&bs, 5, &u_hdist) != 0 ||
                    q4v_bs_read(&bs, 4, &u_hclen) != 0) return -1;
                hlit = (int)u_hlit + 257;
                hdist = (int)u_hdist + 1;
                int hclen = (int)u_hclen + 4;
                if (hlit > 286 || hdist > 30) return -1;
                uint8_t cl_lens[19];
                memset(cl_lens, 0, sizeof cl_lens);
                for (int i = 0; i < hclen; i++) {
                    uint32_t v = 0;
                    if (q4v_bs_read(&bs, 3, &v) != 0) return -1;
                    cl_lens[cl_order[i]] = (uint8_t)v;
                }
                Q4vHuff cl_h;
                if (q4v_huff_build(&cl_h, cl_lens, 19) != 0) return -1;
                int idx = 0, total_codes = hlit + hdist;
                while (idx < total_codes) {
                    int sym = q4v_huff_decode(&bs, &cl_h);
                    if (sym < 0) return -1;
                    if (sym < 16) {
                        lengths[idx++] = (uint8_t)sym;
                    } else if (sym == 16) {
                        uint32_t rep = 0;
                        if (idx == 0 || q4v_bs_read(&bs, 2, &rep) != 0) return -1;
                        int cnt = (int)rep + 3;
                        if (idx + cnt > total_codes) return -1;
                        uint8_t prev = lengths[idx - 1];
                        for (int k = 0; k < cnt; k++) lengths[idx++] = prev;
                    } else if (sym == 17 || sym == 18) {
                        uint32_t rep = 0;
                        int bits = (sym == 17) ? 3 : 7;
                        int base = (sym == 17) ? 3 : 11;
                        if (q4v_bs_read(&bs, bits, &rep) != 0) return -1;
                        int cnt = (int)rep + base;
                        if (idx + cnt > total_codes) return -1;
                        for (int k = 0; k < cnt; k++) lengths[idx++] = 0;
                    } else {
                        return -1;
                    }
                }
            }
            if (q4v_huff_build(&lit_h, lengths, hlit) != 0 ||
                q4v_huff_build(&dist_h, lengths + hlit, hdist) != 0) return -1;

            for (;;) {
                int sym = q4v_huff_decode(&bs, &lit_h);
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
                    if (q4v_bs_read(&bs, len_extra[li], &lex) != 0) return -1;
                    size_t copy_len = (size_t)len_base[li] + (size_t)lex;

                    int dsym = q4v_huff_decode(&bs, &dist_h);
                    if (dsym < 0 || dsym >= 30) return -1;
                    uint32_t dex = 0;
                    if (q4v_bs_read(&bs, dist_extra[dsym], &dex) != 0) return -1;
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

    uint32_t expected_adler = q4v_be32(src + src_len - 4u);
    if (q4v_adler32(dst, out) != expected_adler) return -1;
    *out_len = out;
    return 0;
}

static uint8_t q4v_paeth(int a, int b, int c) {
    int p = a + b - c;
    int pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
    if (pa <= pb && pa <= pc) return (uint8_t)a;
    if (pb <= pc) return (uint8_t)b;
    return (uint8_t)c;
}

static int q4v_decode_png(const uint8_t *bytes, size_t len, int max_dim,
                          Qwen4ImageRGB *out, char *err, size_t err_bytes) {
    static const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    if (len < 33 || memcmp(bytes, sig, 8) != 0) return QWEN4_VISION_BAD_IMAGE;

    int w = 0, h = 0, bit_depth = 0, color_type = 0, interlace = 0;
    int got_ihdr = 0, got_iend = 0;
    uint8_t plte[256][3];
    int n_plte = 0;
    memset(plte, 0, sizeof plte);

    uint8_t *zbuf = NULL;
    size_t zlen = 0, zcap = 0;
    size_t pos = 8;

    while (pos + 12u <= len) {
        uint32_t clen = q4v_be32(bytes + pos);
        const uint8_t *ctype = bytes + pos + 4u;
        pos += 8u;
        if (clen > len - pos || len - pos - clen < 4u) {
            free(zbuf);
            q4v_set_err(err, err_bytes, "truncated PNG chunk");
            return QWEN4_VISION_BAD_IMAGE;
        }
        const uint8_t *cdata = bytes + pos;
        if (memcmp(ctype, "IHDR", 4) == 0) {
            if (got_ihdr || clen != 13u) { free(zbuf); return QWEN4_VISION_BAD_IMAGE; }
            uint32_t uw = q4v_be32(cdata);
            uint32_t uh = q4v_be32(cdata + 4u);
            bit_depth = cdata[8];
            color_type = cdata[9];
            uint8_t comp = cdata[10], filt = cdata[11];
            interlace = cdata[12];
            if (uw > (uint32_t)INT_MAX || uh > (uint32_t)INT_MAX || comp != 0 || filt != 0 || interlace != 0) {
                free(zbuf);
                q4v_set_err(err, err_bytes, "unsupported PNG IHDR compression/filter/interlace");
                return QWEN4_VISION_BAD_IMAGE;
            }
            w = (int)uw;
            h = (int)uh;
            int drc = q4v_check_decode_dims(w, h, max_dim, err, err_bytes);
            if (drc != QWEN4_VISION_OK) { free(zbuf); return drc; }
            if (!((bit_depth == 8 || bit_depth == 16) &&
                  (color_type == 0 || color_type == 2 || color_type == 4 || color_type == 6)) &&
                !(bit_depth == 8 && color_type == 3)) {
                free(zbuf);
                q4v_set_err(err, err_bytes, "unsupported PNG bit_depth=%d color_type=%d", bit_depth, color_type);
                return QWEN4_VISION_BAD_IMAGE;
            }
            got_ihdr = 1;
        } else if (memcmp(ctype, "PLTE", 4) == 0) {
            if (clen % 3u != 0u || clen / 3u > 256u) { free(zbuf); return QWEN4_VISION_BAD_IMAGE; }
            n_plte = (int)(clen / 3u);
            for (int i = 0; i < n_plte; i++) {
                plte[i][0] = cdata[i * 3 + 0];
                plte[i][1] = cdata[i * 3 + 1];
                plte[i][2] = cdata[i * 3 + 2];
            }
        } else if (memcmp(ctype, "IDAT", 4) == 0) {
            if (!got_ihdr) { free(zbuf); return QWEN4_VISION_BAD_IMAGE; }
            if (zlen + clen > QWEN4_VIS_MAX_INPUT_BYTES) {
                free(zbuf);
                return QWEN4_VISION_LIMIT_EXCEEDED;
            }
            if (zlen + clen > zcap) {
                size_t ncap = zcap ? zcap * 2u : 4096u;
                while (ncap < zlen + clen) ncap *= 2u;
                uint8_t *nb = (uint8_t *)realloc(zbuf, ncap);
                if (!nb) { free(zbuf); return QWEN4_VISION_IO; }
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
        q4v_set_err(err, err_bytes, "incomplete PNG stream");
        return QWEN4_VISION_BAD_IMAGE;
    }

    size_t channels = (color_type == 0) ? 1u :
                      (color_type == 2) ? 3u :
                      (color_type == 3) ? 1u :
                      (color_type == 4) ? 2u : 4u;
    size_t bpp = channels * (size_t)(bit_depth / 8);
    size_t row_bytes = (size_t)w * bpp;
    size_t raw_cap = ((row_bytes + 1u) * (size_t)h);
    uint8_t *raw = (uint8_t *)malloc(raw_cap);
    if (!raw) { free(zbuf); return QWEN4_VISION_IO; }

    size_t raw_len = 0;
    int inf_rc = q4v_zlib_inflate(zbuf, zlen, raw, raw_cap, &raw_len);
    free(zbuf);
    if (inf_rc != 0 || raw_len != raw_cap) {
        free(raw);
        q4v_set_err(err, err_bytes, "PNG zlib inflate failed");
        return QWEN4_VISION_BAD_IMAGE;
    }

    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
    uint8_t *prev_line = (uint8_t *)calloc(row_bytes, 1);
    uint8_t *cur_line = (uint8_t *)malloc(row_bytes);
    if (!rgb || !prev_line || !cur_line) {
        free(raw); free(rgb); free(prev_line); free(cur_line);
        return QWEN4_VISION_IO;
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
                case 4: cur_line[i] = (uint8_t)(v + q4v_paeth(a, b, c)); break;
                default:
                    free(raw); free(rgb); free(prev_line); free(cur_line);
                    q4v_set_err(err, err_bytes, "invalid PNG scanline filter %u", (unsigned)filt);
                    return QWEN4_VISION_BAD_IMAGE;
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
                    q4v_set_err(err, err_bytes, "PNG palette index %u out of range %d", (unsigned)idx, n_plte);
                    return QWEN4_VISION_BAD_IMAGE;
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
    return QWEN4_VISION_OK;
}

/* ---- Pure-C Baseline JPEG (`SOF0`) Decoder ---- */

typedef struct {
    int32_t  maxcode[17];
    int32_t  valoffset[17];
    uint8_t  vals[256];
    int      present;
} Q4vJpegHuff;

typedef struct {
    uint8_t id;
    uint8_t h_samp;
    uint8_t v_samp;
    uint8_t qt_id;
    uint8_t dc_id;
    uint8_t ac_id;
    int     dc_pred;
} Q4vJpegComp;

typedef struct {
    const uint8_t *src;
    size_t         len;
    size_t         pos;
    uint32_t       bitbuf;
    int            bitcnt;
    int            hit_marker;
} Q4vJpegBits;

static const uint8_t q4v_jpeg_zigzag[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

static int q4v_jbits_next_bit(Q4vJpegBits *jb) {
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

static int q4v_jbits_recv(Q4vJpegBits *jb, int nbits, int *out_val) {
    uint32_t v = 0;
    for (int i = 0; i < nbits; i++) {
        int b = q4v_jbits_next_bit(jb);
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

static int q4v_jhuff_decode(Q4vJpegBits *jb, const Q4vJpegHuff *h) {
    int32_t code = 0;
    for (int bits = 1; bits <= 16; bits++) {
        int b = q4v_jbits_next_bit(jb);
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

static uint8_t q4v_clamp_u8(int v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

static void q4v_jpeg_idct8x8(const float coeff[64], const float idct_cos[8][8], uint8_t out[64]) {
    float tmp[64];
    for (int y = 0; y < 8; y++) {
        for (int x = 0; x < 8; x++) {
            float sum = 0.0f;
            for (int u = 0; u < 8; u++) {
                sum += coeff[y * 8 + u] * idct_cos[u][x];
            }
            tmp[y * 8 + x] = sum;
        }
    }
    for (int y = 0; y < 8; y++) {
        for (int x = 0; x < 8; x++) {
            float sum = 0.0f;
            for (int v = 0; v < 8; v++) {
                sum += tmp[v * 8 + x] * idct_cos[v][y];
            }
            int iv = (int)lrintf(0.25f * sum + 128.0f);
            out[y * 8 + x] = q4v_clamp_u8(iv);
        }
    }
}

static int q4v_decode_jpeg_baseline(const uint8_t *bytes, size_t len, int max_dim,
                                    Qwen4ImageRGB *out, char *err, size_t err_bytes) {
    if (len < 4 || bytes[0] != 0xffu || bytes[1] != 0xd8u) return QWEN4_VISION_BAD_IMAGE;

    uint16_t qt[4][64];
    int qt_present[4] = {0, 0, 0, 0};
    Q4vJpegHuff dc_huff[4], ac_huff[4];
    memset(qt, 0, sizeof qt);
    memset(dc_huff, 0, sizeof dc_huff);
    memset(ac_huff, 0, sizeof ac_huff);

    Q4vJpegComp comps[3];
    memset(comps, 0, sizeof comps);
    int n_comp = 0, w = 0, h = 0, got_sof = 0;
    uint16_t restart_interval = 0;
    size_t pos = 2;

    float idct_cos[8][8];
    for (int u = 0; u < 8; u++) {
        float cu = (u == 0) ? (1.0f / sqrtf(2.0f)) : 1.0f;
        for (int x = 0; x < 8; x++) {
            idct_cos[u][x] = cu * cosf((float)((2 * x + 1) * u) * (float)(Q4V_PI / 16.0));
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
        uint16_t seg_len = q4v_be16(bytes + pos);
        if (seg_len < 2u || pos + seg_len > len) {
            q4v_set_err(err, err_bytes, "truncated JPEG segment 0xff%02x", (unsigned)marker);
            return QWEN4_VISION_BAD_IMAGE;
        }
        const uint8_t *seg = bytes + pos + 2u;
        size_t body_len = (size_t)seg_len - 2u;

        if (marker == 0xdbu) { /* DQT */
            size_t o = 0;
            while (o < body_len) {
                uint8_t pq_tq = seg[o++];
                int pq = (pq_tq >> 4) & 0x0f;
                int tq = pq_tq & 0x0f;
                if (tq >= 4 || pq > 1) return QWEN4_VISION_BAD_IMAGE;
                size_t qbytes = pq ? 128u : 64u;
                if (body_len - o < qbytes) return QWEN4_VISION_BAD_IMAGE;
                for (int k = 0; k < 64; k++) {
                    qt[tq][q4v_jpeg_zigzag[k]] = pq ? q4v_be16(seg + o + (size_t)k * 2u) : seg[o + (size_t)k];
                }
                qt_present[tq] = 1;
                o += qbytes;
            }
        } else if (marker == 0xc4u) { /* DHT */
            size_t o = 0;
            while (o < body_len) {
                if (body_len - o < 17u) return QWEN4_VISION_BAD_IMAGE;
                uint8_t tc_th = seg[o++];
                int tc = (tc_th >> 4) & 0x0f;
                int th = tc_th & 0x0f;
                if (tc > 1 || th >= 4) return QWEN4_VISION_BAD_IMAGE;
                Q4vJpegHuff *dst_h = (tc == 0) ? &dc_huff[th] : &ac_huff[th];
                int counts[17];
                int total = 0;
                for (int b = 1; b <= 16; b++) {
                    counts[b] = seg[o++];
                    total += counts[b];
                }
                if (total > 256 || body_len - o < (size_t)total) return QWEN4_VISION_BAD_IMAGE;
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
        } else if (marker == 0xddu) { /* DRI */
            if (body_len != 2u) return QWEN4_VISION_BAD_IMAGE;
            restart_interval = q4v_be16(seg);
        } else if (marker == 0xc0u) { /* Baseline SOF0 */
            if (body_len < 6u || seg[0] != 8u) {
                q4v_set_err(err, err_bytes, "unsupported JPEG precision");
                return QWEN4_VISION_BAD_IMAGE;
            }
            h = (int)q4v_be16(seg + 1u);
            w = (int)q4v_be16(seg + 3u);
            n_comp = seg[5];
            int drc = q4v_check_decode_dims(w, h, max_dim, err, err_bytes);
            if (drc != QWEN4_VISION_OK) return drc;
            if ((n_comp != 1 && n_comp != 3) || body_len != 6u + (size_t)n_comp * 3u) {
                q4v_set_err(err, err_bytes, "unsupported JPEG component count %d", n_comp);
                return QWEN4_VISION_BAD_IMAGE;
            }
            for (int c = 0; c < n_comp; c++) {
                comps[c].id     = seg[6 + c * 3 + 0];
                uint8_t hv      = seg[6 + c * 3 + 1];
                comps[c].h_samp = (hv >> 4) & 0x0f;
                comps[c].v_samp = hv & 0x0f;
                comps[c].qt_id  = seg[6 + c * 3 + 2];
                if (comps[c].h_samp < 1 || comps[c].h_samp > 2 ||
                    comps[c].v_samp < 1 || comps[c].v_samp > 2 || comps[c].qt_id >= 4) {
                    q4v_set_err(err, err_bytes, "unsupported JPEG subsampling");
                    return QWEN4_VISION_BAD_IMAGE;
                }
            }
            got_sof = 1;
        } else if (marker >= 0xc1u && marker <= 0xcfu && marker != 0xc4u && marker != 0xc8u) {
            q4v_set_err(err, err_bytes, "non-baseline JPEG SOF marker 0xff%02x requires platform decoder", (unsigned)marker);
            return QWEN4_VISION_BAD_IMAGE;
        } else if (marker == 0xdau) { /* SOS */
            if (!got_sof || body_len < 1u + (size_t)n_comp * 2u + 3u || seg[0] != (uint8_t)n_comp) {
                q4v_set_err(err, err_bytes, "unsupported JPEG scan header");
                return QWEN4_VISION_BAD_IMAGE;
            }
            for (int s = 0; s < n_comp; s++) {
                uint8_t cid = seg[1 + s * 2 + 0];
                uint8_t td_ta = seg[1 + s * 2 + 1];
                int found = -1;
                for (int c = 0; c < n_comp; c++) {
                    if (comps[c].id == cid) { found = c; break; }
                }
                if (found < 0) return QWEN4_VISION_BAD_IMAGE;
                comps[found].dc_id = (td_ta >> 4) & 0x0f;
                comps[found].ac_id = td_ta & 0x0f;
                if (comps[found].dc_id >= 4 || comps[found].ac_id >= 4 ||
                    !dc_huff[comps[found].dc_id].present ||
                    !ac_huff[comps[found].ac_id].present ||
                    !qt_present[comps[found].qt_id]) {
                    return QWEN4_VISION_BAD_IMAGE;
                }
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
            if (!rgb) return QWEN4_VISION_IO;

            Q4vJpegBits jb = { bytes, len, pos, 0, 0, 0 };
            int mcu_counter = 0;
            uint8_t blk_px[3][4][64];

            for (int my = 0; my < mcus_y; my++) {
                for (int mx = 0; mx < mcus_x; mx++) {
                    if (restart_interval > 0 && mcu_counter > 0 && (mcu_counter % restart_interval) == 0) {
                        jb.bitbuf = 0;
                        jb.bitcnt = 0;
                        jb.hit_marker = 0;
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
                            int dc_cat = q4v_jhuff_decode(&jb, &dc_huff[comps[c].dc_id]);
                            if (dc_cat < 0 || dc_cat > 11) { free(rgb); return QWEN4_VISION_BAD_IMAGE; }
                            int dc_diff = 0;
                            if (q4v_jbits_recv(&jb, dc_cat, &dc_diff) != 0) { free(rgb); return QWEN4_VISION_BAD_IMAGE; }
                            comps[c].dc_pred += dc_diff;
                            coeff[0] = (float)(comps[c].dc_pred * (int)qt[comps[c].qt_id][0]);

                            int k = 1;
                            while (k < 64) {
                                int rs = q4v_jhuff_decode(&jb, &ac_huff[comps[c].ac_id]);
                                if (rs < 0) { free(rgb); return QWEN4_VISION_BAD_IMAGE; }
                                if (rs == 0x00) break;
                                int r = (rs >> 4) & 0x0f;
                                int s = rs & 0x0f;
                                if (s == 0) {
                                    if (r != 15) { free(rgb); return QWEN4_VISION_BAD_IMAGE; }
                                    k += 16;
                                } else {
                                    k += r;
                                    if (k >= 64) { free(rgb); return QWEN4_VISION_BAD_IMAGE; }
                                    int ac_val = 0;
                                    if (q4v_jbits_recv(&jb, s, &ac_val) != 0) { free(rgb); return QWEN4_VISION_BAD_IMAGE; }
                                    int zz = q4v_jpeg_zigzag[k];
                                    coeff[zz] = (float)(ac_val * (int)qt[comps[c].qt_id][zz]);
                                    k++;
                                }
                            }
                            q4v_jpeg_idct8x8(coeff, idct_cos, blk_px[c][bi]);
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
                                drow[ix * 3 + 0] = q4v_clamp_u8((int)lrintf(Y + 1.402f * Cr));
                                drow[ix * 3 + 1] = q4v_clamp_u8((int)lrintf(Y - 0.344136f * Cb - 0.714136f * Cr));
                                drow[ix * 3 + 2] = q4v_clamp_u8((int)lrintf(Y + 1.772f * Cb));
                            }
                        }
                    }
                    mcu_counter++;
                }
            }

            out->rgb = rgb;
            out->width = w;
            out->height = h;
            return QWEN4_VISION_OK;
        }
        pos += seg_len;
    }

    q4v_set_err(err, err_bytes, "JPEG missing SOS scan");
    return QWEN4_VISION_BAD_IMAGE;
}

#ifdef __APPLE__
static int q4v_decode_apple_imageio(const uint8_t *bytes, size_t len, int max_dim,
                                    Qwen4ImageRGB *out, char *err, size_t err_bytes) {
    CFDataRef data = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, bytes, (CFIndex)len, kCFAllocatorNull);
    if (!data) return QWEN4_VISION_IO;
    CGImageSourceRef src = CGImageSourceCreateWithData(data, NULL);
    CFRelease(data);
    if (!src) {
        q4v_set_err(err, err_bytes, "ImageIO could not create image source");
        return QWEN4_VISION_BAD_IMAGE;
    }
    if (CGImageSourceGetCount(src) < 1) {
        CFRelease(src);
        q4v_set_err(err, err_bytes, "ImageIO found zero frames");
        return QWEN4_VISION_BAD_IMAGE;
    }

    /* Check pixel dimensions via properties before rasterizing huge images. */
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, NULL);
    if (props) {
        int pw = 0, ph = 0;
        CFNumberRef nw = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyPixelWidth);
        CFNumberRef nh = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyPixelHeight);
        if (nw) CFNumberGetValue(nw, kCFNumberIntType, &pw);
        if (nh) CFNumberGetValue(nh, kCFNumberIntType, &ph);
        CFRelease(props);
        if (pw > 0 && ph > 0) {
            int drc = q4v_check_decode_dims(pw, ph, max_dim, err, err_bytes);
            if (drc != QWEN4_VISION_OK) {
                CFRelease(src);
                return drc;
            }
        }
    }

    CGImageRef cgimg = CGImageSourceCreateImageAtIndex(src, 0, NULL);
    CFRelease(src);
    if (!cgimg) {
        q4v_set_err(err, err_bytes, "ImageIO failed to decode image");
        return QWEN4_VISION_BAD_IMAGE;
    }

    int w = (int)CGImageGetWidth(cgimg);
    int h = (int)CGImageGetHeight(cgimg);
    int drc = q4v_check_decode_dims(w, h, max_dim, err, err_bytes);
    if (drc != QWEN4_VISION_OK) {
        CGImageRelease(cgimg);
        return drc;
    }

    size_t rgba_stride = (size_t)w * 4u;
    uint8_t *rgba = (uint8_t *)calloc((size_t)h, rgba_stride);
    if (!rgba) {
        CGImageRelease(cgimg);
        return QWEN4_VISION_IO;
    }

    CGColorSpaceRef img_cs = CGImageGetColorSpace(cgimg);
    CGColorSpaceRef cs = (img_cs && CGColorSpaceGetModel(img_cs) == kCGColorSpaceModelRGB)
        ? CGColorSpaceRetain(img_cs)
        : CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        rgba, (size_t)w, (size_t)h, 8, rgba_stride, cs,
        (CGBitmapInfo)kCGImageAlphaNoneSkipLast | (CGBitmapInfo)kCGBitmapByteOrder32Big);
    CGColorSpaceRelease(cs);
    if (!ctx) {
        free(rgba);
        CGImageRelease(cgimg);
        return QWEN4_VISION_IO;
    }

    CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), cgimg);
    CGContextRelease(ctx);
    CGImageRelease(cgimg);

    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
    if (!rgb) {
        free(rgba);
        return QWEN4_VISION_IO;
    }
    size_t npix = (size_t)w * (size_t)h;
    for (size_t i = 0; i < npix; i++) {
        rgb[i * 3u + 0] = rgba[i * 4u + 0];
        rgb[i * 3u + 1] = rgba[i * 4u + 1];
        rgb[i * 3u + 2] = rgba[i * 4u + 2];
    }
    free(rgba);

    out->rgb = rgb;
    out->width = w;
    out->height = h;
    return QWEN4_VISION_OK;
}
#endif

int qwen4_vision_decode_image_bytes_ex(const uint8_t *bytes,
                                       size_t len,
                                       int force_pure_c,
                                       int max_dim,
                                       Qwen4ImageRGB *out,
                                       char *err,
                                       size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (!out) return QWEN4_VISION_BAD_IMAGE;
    memset(out, 0, sizeof *out);
    if (!bytes || len < 4) {
        q4v_set_err(err, err_bytes, "empty or truncated image buffer");
        return QWEN4_VISION_BAD_IMAGE;
    }
    if (len > QWEN4_VIS_MAX_INPUT_BYTES) {
        q4v_set_err(err, err_bytes, "image buffer %zu B exceeds %llu B limit",
                    len, (unsigned long long)QWEN4_VIS_MAX_INPUT_BYTES);
        return QWEN4_VISION_LIMIT_EXCEEDED;
    }

    /* Netpbm P6/P5/P3 and uncompressed BMP are always handled deterministically by pure-C first. */
    if (bytes[0] == 'P' && (bytes[1] == '6' || bytes[1] == '5' || bytes[1] == '3')) {
        return q4v_decode_pnm(bytes, len, max_dim, out, err, err_bytes);
    }
    if (bytes[0] == 'B' && bytes[1] == 'M' && force_pure_c) {
        return q4v_decode_bmp(bytes, len, max_dim, out, err, err_bytes);
    }

#ifdef __APPLE__
    if (!force_pure_c) {
        int irc = q4v_decode_apple_imageio(bytes, len, max_dim, out, err, err_bytes);
        if (irc == QWEN4_VISION_OK || irc == QWEN4_VISION_LIMIT_EXCEEDED) return irc;
    }
#endif

    if (len >= 8 && bytes[0] == 137u && bytes[1] == 80u && bytes[2] == 78u && bytes[3] == 71u) {
        return q4v_decode_png(bytes, len, max_dim, out, err, err_bytes);
    }
    if (bytes[0] == 0xffu && bytes[1] == 0xd8u) {
        return q4v_decode_jpeg_baseline(bytes, len, max_dim, out, err, err_bytes);
    }
    if (bytes[0] == 'B' && bytes[1] == 'M') {
        return q4v_decode_bmp(bytes, len, max_dim, out, err, err_bytes);
    }

    q4v_set_err(err, err_bytes, "unrecognized or corrupt image format");
    return QWEN4_VISION_BAD_IMAGE;
}

int qwen4_vision_decode_image_bytes(const uint8_t *bytes,
                                    size_t len,
                                    Qwen4ImageRGB *out,
                                    char *err,
                                    size_t err_bytes) {
    return qwen4_vision_decode_image_bytes_ex(bytes, len, 0, QWEN4_VIS_MAX_DECODE_DIM, out, err, err_bytes);
}

int qwen4_vision_load_image(const char *path_or_data_url,
                            Qwen4ImageRGB *out,
                            char *err,
                            size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (!out) return QWEN4_VISION_BAD_IMAGE;
    memset(out, 0, sizeof *out);
    if (!path_or_data_url || path_or_data_url[0] == '\0') {
        q4v_set_err(err, err_bytes, "empty image path or data URL");
        return QWEN4_VISION_IO;
    }

    if (strncmp(path_or_data_url, "data:", 5) == 0 || strncmp(path_or_data_url, "DATA:", 5) == 0) {
        uint8_t *raw = NULL;
        size_t raw_len = 0;
        int rc = qwen4_vision_decode_base64_data_url(path_or_data_url, &raw, &raw_len, NULL, 0, err, err_bytes);
        if (rc != QWEN4_VISION_OK) return rc;
        rc = qwen4_vision_decode_image_bytes(raw, raw_len, out, err, err_bytes);
        free(raw);
        return rc;
    }

    FILE *fp = fopen(path_or_data_url, "rb");
    if (!fp) {
        q4v_set_err(err, err_bytes, "failed to open image file %s", path_or_data_url);
        return QWEN4_VISION_IO;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return QWEN4_VISION_IO;
    }
    long fsz = ftell(fp);
    if (fsz < 0 || (uint64_t)fsz > QWEN4_VIS_MAX_INPUT_BYTES) {
        fclose(fp);
        if (fsz > 0) {
            q4v_set_err(err, err_bytes, "image file %s (%ld B) exceeds %llu B limit",
                        path_or_data_url, fsz, (unsigned long long)QWEN4_VIS_MAX_INPUT_BYTES);
            return QWEN4_VISION_LIMIT_EXCEEDED;
        }
        return QWEN4_VISION_IO;
    }
    if (fseek(fp, 0, SEEK_SET) != 0 || fsz == 0) {
        fclose(fp);
        q4v_set_err(err, err_bytes, "empty image file %s", path_or_data_url);
        return QWEN4_VISION_BAD_IMAGE;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (!buf) {
        fclose(fp);
        return QWEN4_VISION_IO;
    }
    size_t nread = fread(buf, 1, (size_t)fsz, fp);
    fclose(fp);
    if (nread != (size_t)fsz) {
        free(buf);
        return QWEN4_VISION_IO;
    }
    int rc = qwen4_vision_decode_image_bytes(buf, nread, out, err, err_bytes);
    free(buf);
    return rc;
}

/* ==========================================================================
   3. Pillow / llama.cpp 22-bit Fixed-Point Separable Bicubic Resizer & Norm
   ========================================================================== */

static double q4v_bicubic_filter(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

static uint8_t q4v_clip_fxp22(int32_t acc) {
    if (acc <= 0) return 0;
    int32_t v = acc >> 22;
    return (v > 255) ? 255u : (uint8_t)v;
}

static int q4v_precompute_bicubic_1d(int in_sz, int out_sz, int **out_bounds, int32_t **out_weights, int *out_ksize) {
    double scale = (double)in_sz / (double)out_sz;
    double filterscale = (scale < 1.0) ? 1.0 : scale;
    double support = 2.0 * filterscale;
    int ksize = (int)ceil(support) * 2 + 1;

    double *pre = (double *)calloc((size_t)out_sz * (size_t)ksize, sizeof(double));
    int *bounds = (int *)malloc((size_t)out_sz * 2u * sizeof(int));
    int32_t *weights = (int32_t *)malloc((size_t)out_sz * (size_t)ksize * sizeof(int32_t));
    if (!pre || !bounds || !weights) {
        free(pre); free(bounds); free(weights);
        return -1;
    }

    double ss = 1.0 / filterscale;
    for (int xx = 0; xx < out_sz; xx++) {
        double center = ((double)xx + 0.5) * scale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_sz) xmax = in_sz;
        xmax -= xmin;

        double ww = 0.0;
        for (int x = 0; x < xmax; x++) {
            double w = q4v_bicubic_filter(((double)(x + xmin) - center + 0.5) * ss);
            pre[(size_t)xx * (size_t)ksize + (size_t)x] = w;
            ww += w;
        }
        if (ww != 0.0) {
            for (int x = 0; x < xmax; x++) {
                pre[(size_t)xx * (size_t)ksize + (size_t)x] /= ww;
            }
        }
        bounds[xx * 2 + 0] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }

    const double fxp_scale = 4194304.0; /* 2^22 */
    size_t total = (size_t)out_sz * (size_t)ksize;
    for (size_t i = 0; i < total; i++) {
        double rounded = pre[i] * fxp_scale + (pre[i] < 0.0 ? -0.5 : 0.5);
        weights[i] = (int32_t)rounded;
    }
    free(pre);
    *out_bounds = bounds;
    *out_weights = weights;
    *out_ksize = ksize;
    return 0;
}

static void q4v_resample_horiz(const uint8_t *src, int in_w, int in_h, int out_w,
                               int ksize, const int *bounds, const int32_t *weights, uint8_t *dst) {
    const int32_t bias = 1 << 21;
    for (int yy = 0; yy < in_h; yy++) {
        const uint8_t *srow = src + (size_t)yy * (size_t)in_w * 3u;
        uint8_t *drow = dst + (size_t)yy * (size_t)out_w * 3u;
        for (int xx = 0; xx < out_w; xx++) {
            int xmin = bounds[xx * 2 + 0];
            int xcnt = bounds[xx * 2 + 1];
            const int32_t *k = weights + (size_t)xx * (size_t)ksize;
            const uint8_t *p = srow + (size_t)xmin * 3u;
            int32_t s0 = bias, s1 = bias, s2 = bias;
            for (int x = 0; x < xcnt; x++) {
                int32_t kw = k[x];
                s0 += (int32_t)p[0] * kw;
                s1 += (int32_t)p[1] * kw;
                s2 += (int32_t)p[2] * kw;
                p += 3;
            }
            drow[xx * 3 + 0] = q4v_clip_fxp22(s0);
            drow[xx * 3 + 1] = q4v_clip_fxp22(s1);
            drow[xx * 3 + 2] = q4v_clip_fxp22(s2);
        }
    }
}

static int q4v_resample_vert(const uint8_t *src, int width, int out_h,
                             int ksize, const int *bounds, const int32_t *weights, uint8_t *dst) {
    size_t row_elems = (size_t)width * 3u;
    int32_t *acc = (int32_t *)malloc(row_elems * sizeof(int32_t));
    if (!acc) return -1;
    const int32_t bias = 1 << 21;
    for (int yy = 0; yy < out_h; yy++) {
        int ymin = bounds[yy * 2 + 0];
        int ycnt = bounds[yy * 2 + 1];
        const int32_t *k = weights + (size_t)yy * (size_t)ksize;
        for (size_t i = 0; i < row_elems; i++) acc[i] = bias;
        for (int y = 0; y < ycnt; y++) {
            const uint8_t *srow = src + (size_t)(ymin + y) * row_elems;
            int32_t kw = k[y];
            for (size_t i = 0; i < row_elems; i++) {
                acc[i] += (int32_t)srow[i] * kw;
            }
        }
        uint8_t *drow = dst + (size_t)yy * row_elems;
        for (size_t i = 0; i < row_elems; i++) {
            drow[i] = q4v_clip_fxp22(acc[i]);
        }
    }
    free(acc);
    return 0;
}

int qwen4_vision_resize_bicubic_rgb(const uint8_t *src_rgb,
                                    int src_w,
                                    int src_h,
                                    int dst_w,
                                    int dst_h,
                                    uint8_t *dst_rgb) {
    if (!src_rgb || !dst_rgb ||
        src_w < 1 || src_w > (int)Q4V_MAX_IMAGE_DIM ||
        src_h < 1 || src_h > (int)Q4V_MAX_IMAGE_DIM ||
        dst_w < 1 || dst_w > (int)Q4V_MAX_IMAGE_DIM ||
        dst_h < 1 || dst_h > (int)Q4V_MAX_IMAGE_DIM) {
        return QWEN4_VISION_BAD_DIMS;
    }

    if (src_w == dst_w && src_h == dst_h) {
        memcpy(dst_rgb, src_rgb, (size_t)src_w * (size_t)src_h * 3u);
        return QWEN4_VISION_OK;
    }

    int *bh = NULL, *bv = NULL;
    int32_t *wh = NULL, *wv = NULL;
    int kh = 0, kv = 0;

    if (dst_w != src_w && q4v_precompute_bicubic_1d(src_w, dst_w, &bh, &wh, &kh) != 0) {
        return QWEN4_VISION_IO;
    }
    if (dst_h != src_h && q4v_precompute_bicubic_1d(src_h, dst_h, &bv, &wv, &kv) != 0) {
        free(bh); free(wh);
        return QWEN4_VISION_IO;
    }

    int rc = QWEN4_VISION_OK;
    if (dst_w != src_w && dst_h != src_h) {
        uint8_t *tmp = (uint8_t *)malloc((size_t)dst_w * (size_t)src_h * 3u);
        if (!tmp) {
            rc = QWEN4_VISION_IO;
        } else {
            q4v_resample_horiz(src_rgb, src_w, src_h, dst_w, kh, bh, wh, tmp);
            if (q4v_resample_vert(tmp, dst_w, dst_h, kv, bv, wv, dst_rgb) != 0) rc = QWEN4_VISION_IO;
            free(tmp);
        }
    } else if (dst_w != src_w) {
        q4v_resample_horiz(src_rgb, src_w, src_h, dst_w, kh, bh, wh, dst_rgb);
    } else {
        if (q4v_resample_vert(src_rgb, src_w, dst_h, kv, bv, wv, dst_rgb) != 0) rc = QWEN4_VISION_IO;
    }

    free(bh); free(wh);
    free(bv); free(wv);
    return rc;
}

void qwen4_vision_normalize_planar_f32(const uint8_t *rgb,
                                       int width,
                                       int height,
                                       const float mean[3],
                                       const float std_dev[3],
                                       float *dst_chw) {
    float m0 = mean ? mean[0] : 0.5f, m1 = mean ? mean[1] : 0.5f, m2 = mean ? mean[2] : 0.5f;
    float s0 = (std_dev && std_dev[0] > 0.0f) ? std_dev[0] : 0.5f;
    float s1 = (std_dev && std_dev[1] > 0.0f) ? std_dev[1] : 0.5f;
    float s2 = (std_dev && std_dev[2] > 0.0f) ? std_dev[2] : 0.5f;
    float inv0 = 1.0f / (255.0f * s0), off0 = -m0 / s0;
    float inv1 = 1.0f / (255.0f * s1), off1 = -m1 / s1;
    float inv2 = 1.0f / (255.0f * s2), off2 = -m2 / s2;

    size_t plane = (size_t)width * (size_t)height;
    float *r_dst = dst_chw;
    float *g_dst = dst_chw + plane;
    float *b_dst = dst_chw + 2u * plane;
    for (size_t i = 0; i < plane; i++) {
        r_dst[i] = (float)rgb[i * 3u + 0] * inv0 + off0;
        g_dst[i] = (float)rgb[i * 3u + 1] * inv1 + off1;
        b_dst[i] = (float)rgb[i * 3u + 2] * inv2 + off2;
    }
}

/* ==========================================================================
   4. Qwen4 `qwen3vl_merger` 27-Layer ViT + Spatial 2x2 Merger Runtime
   ========================================================================== */

static int q4v_dequant_tensor(const Qwen4Tensor *t, int64_t expected_elems, float *dst) {
    if (!t || !t->present || !t->data) return -1;
    uint64_t ne0 = t->dims[0];
    uint64_t n_rows = t->dims[1] * t->dims[2] * t->dims[3];
    if ((int64_t)(ne0 * n_rows) != expected_elems) return -1;
    uint64_t row_bytes = qwen4_type_row_bytes(t->type, ne0);
    if (row_bytes == 0) return -1;
    for (uint64_t r = 0; r < n_rows; r++) {
        if (qwen4_dequant_row_f32(t->type, t->data + r * row_bytes, dst + r * ne0, (int64_t)ne0) != 0) {
            return -1;
        }
    }
    return 0;
}

#ifdef __APPLE__
/* ==========================================================================
   Zero-Copy Apple Silicon Metal + MPSMatrixMultiplication Accelerator
   (Dynamically bound via dlopen so callers require zero extra link flags!)
   ========================================================================== */

#define Q4V_MPS_FLOAT32 0x10000020u

typedef struct {
    unsigned long width;
    unsigned long height;
    unsigned long depth;
} Q4vMTLSize;

typedef struct {
    id              dev;
    id              queue;
    id              lib;
    id              pso_ln;
    id              pso_bias;
    id              pso_qkv_rope;
    id              pso_softmax;
    id              pso_concat;
    id              pso_gelu;
    id              weight_buf;
    Class           cls_nsstring;
    Class           cls_mps_desc;
    Class           cls_mps_mat;
    Class           cls_mps_mm;
    void           * (*pool_push)(void);
    void             (*pool_pop)(void *);

    /* Reusable page-aligned workspace & MTLBuffer (mutex-guarded for concurrent safety + 120s idle eviction) */
    pthread_mutex_t ws_mu;
    int             ws_in_use;
    int             active_encodes;
    double          last_use_ms;
    float          *weight_arena;
    size_t          weight_arena_bytes;
    float          *ws_ptr;
    size_t          ws_bytes;
    id              ws_buf;
} Q4vMetalCtx;

static double q4v_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static const char *const Q4V_MSL_SRC =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct LnArgs { uint rows; uint cols; float eps; };\n"
    "kernel void q4v_k_layernorm(\n"
    "    device const float *X [[buffer(0)]],\n"
    "    device const float *W [[buffer(1)]],\n"
    "    device const float *B [[buffer(2)]],\n"
    "    device float *Y       [[buffer(3)]],\n"
    "    constant LnArgs &a    [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid  [[thread_index_in_threadgroup]]) {\n"
    "    if (tgid >= a.rows) return;\n"
    "    threadgroup float sh[256];\n"
    "    device const float *x = X + (size_t)tgid * a.cols;\n"
    "    device float *y = Y + (size_t)tgid * a.cols;\n"
    "    float s = 0.0f;\n"
    "    for (uint c = tid; c < a.cols; c += 256u) s += x[c];\n"
    "    sh[tid] = s;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
    "        if (tid < st) sh[tid] += sh[tid + st];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    float mean = sh[0] / (float)a.cols;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float sq = 0.0f;\n"
    "    for (uint c = tid; c < a.cols; c += 256u) {\n"
    "        float df = x[c] - mean;\n"
    "        sq += df * df;\n"
    "    }\n"
    "    sh[tid] = sq;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
    "        if (tid < st) sh[tid] += sh[tid + st];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    float inv_std = rsqrt(sh[0] / (float)a.cols + a.eps);\n"
    "    for (uint c = tid; c < a.cols; c += 256u) {\n"
    "        y[c] = (x[c] - mean) * inv_std * W[c] + B[c];\n"
    "    }\n"
    "}\n"
    "struct BiasArgs { uint total; uint cols; };\n"
    "kernel void q4v_k_add_bias(\n"
    "    device float *Y          [[buffer(0)]],\n"
    "    device const float *bias [[buffer(1)]],\n"
    "    constant BiasArgs &a     [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < a.total) Y[gid] += bias[gid % a.cols];\n"
    "}\n"
    "struct RopeArgs { uint n_pos; uint n_head; uint head_dim; };\n"
    "kernel void q4v_k_pack_qkv_rope(\n"
    "    device const float *qkv      [[buffer(0)]],\n"
    "    device const float *rope_cos [[buffer(1)]],\n"
    "    device const float *rope_sin [[buffer(2)]],\n"
    "    device float *Q_pack         [[buffer(3)]],\n"
    "    device float *K_pack         [[buffer(4)]],\n"
    "    device float *V_pack         [[buffer(5)]],\n"
    "    constant RopeArgs &a         [[buffer(6)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    uint half_d = a.head_dim >> 1u;\n"
    "    uint total = a.n_pos * a.n_head * half_d;\n"
    "    if (gid >= total) return;\n"
    "    uint i = gid % half_d;\n"
    "    uint t = gid / half_d;\n"
    "    uint h = t % a.n_head;\n"
    "    uint p = t / a.n_head;\n"
    "    uint d = a.n_head * a.head_dim;\n"
    "    device const float *row = qkv + (size_t)p * (3u * d);\n"
    "    device const float *qh = row + h * a.head_dim;\n"
    "    device const float *kh = row + d + h * a.head_dim;\n"
    "    device const float *vh = row + 2u * d + h * a.head_dim;\n"
    "    float c = rope_cos[(size_t)p * half_d + i];\n"
    "    float s = rope_sin[(size_t)p * half_d + i];\n"
    "    size_t ob = ((size_t)h * a.n_pos + p) * a.head_dim;\n"
    "    float q0 = qh[i], q1 = qh[i + half_d];\n"
    "    float k0 = kh[i], k1 = kh[i + half_d];\n"
    "    Q_pack[ob + i]          = q0 * c - q1 * s;\n"
    "    Q_pack[ob + i + half_d] = q0 * s + q1 * c;\n"
    "    K_pack[ob + i]          = k0 * c - k1 * s;\n"
    "    K_pack[ob + i + half_d] = k0 * s + k1 * c;\n"
    "    V_pack[ob + i]          = vh[i];\n"
    "    V_pack[ob + i + half_d] = vh[i + half_d];\n"
    "}\n"
    "struct SoftmaxArgs { uint n_rows; uint n_cols; };\n"
    "kernel void q4v_k_softmax_rows(\n"
    "    device float *S          [[buffer(0)]],\n"
    "    constant SoftmaxArgs &a  [[buffer(1)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint tid  [[thread_index_in_threadgroup]]) {\n"
    "    if (tgid >= a.n_rows) return;\n"
    "    threadgroup float sh[256];\n"
    "    device float *row = S + (size_t)tgid * a.n_cols;\n"
    "    float hi = -INFINITY;\n"
    "    for (uint c = tid; c < a.n_cols; c += 256u) hi = max(hi, row[c]);\n"
    "    sh[tid] = hi;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
    "        if (tid < st) sh[tid] = max(sh[tid], sh[tid + st]);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    float row_max = sh[0];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float sum = 0.0f;\n"
    "    for (uint c = tid; c < a.n_cols; c += 256u) {\n"
    "        float e = exp(row[c] - row_max);\n"
    "        row[c] = e;\n"
    "        sum += e;\n"
    "    }\n"
    "    sh[tid] = sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
    "        if (tid < st) sh[tid] += sh[tid + st];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    float inv = 1.0f / sh[0];\n"
    "    for (uint c = tid; c < a.n_cols; c += 256u) row[c] *= inv;\n"
    "}\n"
    "kernel void q4v_k_concat_heads(\n"
    "    device const float *head_ctx [[buffer(0)]],\n"
    "    device float *attn_concat    [[buffer(1)]],\n"
    "    constant RopeArgs &a         [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    uint d = a.n_head * a.head_dim;\n"
    "    uint total = a.n_pos * d;\n"
    "    if (gid >= total) return;\n"
    "    uint c = gid % d;\n"
    "    uint p = gid / d;\n"
    "    uint h = c / a.head_dim;\n"
    "    uint i = c % a.head_dim;\n"
    "    attn_concat[gid] = head_ctx[((size_t)h * a.n_pos + p) * a.head_dim + i];\n"
    "}\n"
    "kernel void q4v_k_gelu_tanh(\n"
    "    device float *X  [[buffer(0)]],\n"
    "    constant uint &n [[buffer(1)]],\n"
    "    uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < n) {\n"
    "        float v = X[gid];\n"
    "        float arg = clamp(0.7978845608028654f * v * (1.0f + 0.044715f * v * v), -15.0f, 15.0f);\n"
    "        X[gid] = 0.5f * v * (1.0f + tanh(arg));\n"
    "    }\n"
    "}\n";

static void q4v_objc_release(id obj) {
    if (!obj) return;
    void (*rel)(id, SEL) = (void (*)(id, SEL))objc_msgSend;
    rel(obj, sel_registerName("release"));
}

static void q4v_metal_free(Q4vMetalCtx *mc) {
    if (!mc) return;
    q4v_objc_release(mc->ws_buf);
    free(mc->ws_ptr);
    q4v_objc_release(mc->weight_buf);
    q4v_objc_release(mc->pso_ln);
    q4v_objc_release(mc->pso_bias);
    q4v_objc_release(mc->pso_qkv_rope);
    q4v_objc_release(mc->pso_softmax);
    q4v_objc_release(mc->pso_concat);
    q4v_objc_release(mc->pso_gelu);
    q4v_objc_release(mc->lib);
    q4v_objc_release(mc->queue);
    q4v_objc_release(mc->dev);
    pthread_mutex_destroy(&mc->ws_mu);
    free(mc);
}

static id q4v_metal_make_pso(Q4vMetalCtx *mc, const char *fn_name) {
    id (*mkStr)(id, SEL, const char *) = (id (*)(id, SEL, const char *))objc_msgSend;
    id (*newFn)(id, SEL, id) = (id (*)(id, SEL, id))objc_msgSend;
    id (*newPso)(id, SEL, id, id *) = (id (*)(id, SEL, id, id *))objc_msgSend;

    id ns = mkStr((id)mc->cls_nsstring, sel_registerName("stringWithUTF8String:"), fn_name);
    if (!ns) return NULL;
    id fn = newFn(mc->lib, sel_registerName("newFunctionWithName:"), ns);
    if (!fn) return NULL;
    id err_obj = NULL;
    id pso = newPso(mc->dev, sel_registerName("newComputePipelineStateWithFunction:error:"), fn, &err_obj);
    q4v_objc_release(fn);
    return pso;
}

static Q4vMetalCtx *q4v_metal_init(float *weight_arena, size_t weight_arena_bytes) {
    const char *force_cpu = getenv("QWEN4_VISION_FORCE_CPU");
    if (force_cpu && force_cpu[0] == '1') return NULL;

    void *h_mtl = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY | RTLD_GLOBAL);
    void *h_mps = dlopen("/System/Library/Frameworks/MetalPerformanceShaders.framework/MetalPerformanceShaders", RTLD_LAZY | RTLD_GLOBAL);
    void *h_fnd = dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", RTLD_LAZY | RTLD_GLOBAL);
    void *h_obj = dlopen("/usr/lib/libobjc.A.dylib", RTLD_LAZY | RTLD_GLOBAL);
    if (!h_mtl || !h_mps || !h_fnd || !h_obj) return NULL;

    id (*create_dev)(void) = (id (*)(void))dlsym(h_mtl, "MTLCreateSystemDefaultDevice");
    void *(*pool_push)(void) = (void *(*)(void))dlsym(h_obj, "objc_autoreleasePoolPush");
    void (*pool_pop)(void *) = (void (*)(void *))dlsym(h_obj, "objc_autoreleasePoolPop");
    if (!create_dev || !pool_push || !pool_pop) return NULL;

    Q4vMetalCtx *mc = (Q4vMetalCtx *)calloc(1, sizeof(Q4vMetalCtx));
    if (!mc) return NULL;
    pthread_mutex_init(&mc->ws_mu, NULL);
    mc->pool_push = pool_push;
    mc->pool_pop  = pool_pop;

    void *pool = mc->pool_push();
    mc->dev = create_dev();
    if (!mc->dev) {
        mc->pool_pop(pool);
        q4v_metal_free(mc);
        return NULL;
    }

    mc->cls_nsstring = objc_getClass("NSString");
    mc->cls_mps_desc = objc_getClass("MPSMatrixDescriptor");
    mc->cls_mps_mat  = objc_getClass("MPSMatrix");
    mc->cls_mps_mm   = objc_getClass("MPSMatrixMultiplication");
    if (!mc->cls_nsstring || !mc->cls_mps_desc || !mc->cls_mps_mat || !mc->cls_mps_mm) {
        mc->pool_pop(pool);
        q4v_metal_free(mc);
        return NULL;
    }

    id (*msg0)(id, SEL) = (id (*)(id, SEL))objc_msgSend;
    mc->queue = msg0(mc->dev, sel_registerName("newCommandQueue"));
    if (!mc->queue) {
        mc->pool_pop(pool);
        q4v_metal_free(mc);
        return NULL;
    }

    id (*mkStr)(id, SEL, const char *) = (id (*)(id, SEL, const char *))objc_msgSend;
    id (*newLib)(id, SEL, id, id, id *) = (id (*)(id, SEL, id, id, id *))objc_msgSend;
    id ns_src = mkStr((id)mc->cls_nsstring, sel_registerName("stringWithUTF8String:"), Q4V_MSL_SRC);
    id err_obj = NULL;
    mc->lib = newLib(mc->dev, sel_registerName("newLibraryWithSource:options:error:"), ns_src, NULL, &err_obj);
    if (!mc->lib) {
        mc->pool_pop(pool);
        q4v_metal_free(mc);
        return NULL;
    }

    mc->pso_ln       = q4v_metal_make_pso(mc, "q4v_k_layernorm");
    mc->pso_bias     = q4v_metal_make_pso(mc, "q4v_k_add_bias");
    mc->pso_qkv_rope = q4v_metal_make_pso(mc, "q4v_k_pack_qkv_rope");
    mc->pso_softmax  = q4v_metal_make_pso(mc, "q4v_k_softmax_rows");
    mc->pso_concat   = q4v_metal_make_pso(mc, "q4v_k_concat_heads");
    mc->pso_gelu     = q4v_metal_make_pso(mc, "q4v_k_gelu_tanh");
    mc->weight_arena = weight_arena;
    mc->weight_arena_bytes = weight_arena_bytes;

    mc->pool_pop(pool);

    if (!mc->pso_ln || !mc->pso_bias || !mc->pso_qkv_rope ||
        !mc->pso_softmax || !mc->pso_concat || !mc->pso_gelu) {
        q4v_metal_free(mc);
        return NULL;
    }
    return mc;
}
#endif

void qwen4_vision_evict_scratch(Qwen4VisionEncoder *enc, double idle_ms) {
    if (!enc) return;
#ifdef __APPLE__
    Q4vMetalCtx *mc = (Q4vMetalCtx *)enc->backend_ctx;
    if (!mc) return;
    pthread_mutex_lock(&mc->ws_mu);
    if (!mc->ws_in_use && mc->active_encodes == 0 && (mc->ws_buf || mc->ws_ptr || mc->weight_buf)) {
        double now = q4v_now_ms();
        if (idle_ms <= 0.0 || (now - mc->last_use_ms) >= idle_ms) {
            q4v_objc_release(mc->ws_buf);
            free(mc->ws_ptr);
            q4v_objc_release(mc->weight_buf);
            mc->ws_buf = NULL;
            mc->ws_ptr = NULL;
            mc->ws_bytes = 0;
            mc->weight_buf = NULL;
        }
    }
    pthread_mutex_unlock(&mc->ws_mu);
#else
    (void)idle_ms;
#endif
}

void qwen4_vision_free(Qwen4VisionEncoder *enc) {
    if (!enc) return;
#ifdef __APPLE__
    if (enc->backend_ctx) {
        q4v_metal_free((Q4vMetalCtx *)enc->backend_ctx);
        enc->backend_ctx = NULL;
    }
#endif
    free(enc->weight_arena);
    memset(enc, 0, sizeof *enc);
}

int qwen4_vision_init(const Qwen4MMProj *mm,
                      Qwen4VisionEncoder *enc,
                      char *err,
                      size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (!enc) return QWEN4_VISION_BAD_MMPROJ;
    memset(enc, 0, sizeof *enc);
    if (!mm || mm->header_only) {
        q4v_set_err(err, err_bytes, "mmproj must be opened with full tensor payload (header_only=0)");
        return QWEN4_VISION_BAD_MMPROJ;
    }

    const Qwen4VisionHParams *hp = &mm->hp;
    if (!hp->has_vision_encoder || !hp->use_gelu ||
        strcmp(hp->projector_type, "qwen3vl_merger") != 0 ||
        hp->block_count < 1 || hp->block_count > QWEN4_MAX_VIS_LAYERS ||
        hp->embedding_length < 4 || hp->head_count < 1 ||
        (hp->embedding_length % hp->head_count) != 0 ||
        ((hp->embedding_length / hp->head_count) % 4) != 0 ||
        hp->feed_forward_length < 1 || hp->projection_dim < 1 ||
        hp->patch_size < 1 || hp->patch_size > 256 ||
        hp->spatial_merge_size != 2 || hp->image_size < 1) {
        q4v_set_err(err, err_bytes, "unsupported or malformed qwen3vl_merger mmproj hyperparameters");
        return QWEN4_VISION_BAD_MMPROJ;
    }

    const int64_t d   = hp->embedding_length;
    const int64_t ff  = hp->feed_forward_length;
    const int64_t ps  = hp->patch_size;
    const int64_t nl  = hp->block_count;
    const int64_t pd  = hp->projection_dim;
    const int64_t patch_in = 3 * ps * ps;

    /* Validate root tensor shapes. */
    if (!mm->patch_embd_weight.present || !mm->patch_embd_weight.data ||
        mm->patch_embd_weight.dims[0] != (uint64_t)ps ||
        mm->patch_embd_weight.dims[1] != (uint64_t)ps ||
        mm->patch_embd_weight.dims[2] != 3u ||
        mm->patch_embd_weight.dims[3] != (uint64_t)d) {
        q4v_set_err(err, err_bytes, "malformed v.patch_embd.weight dims");
        return QWEN4_VISION_BAD_MMPROJ;
    }
    int has_patch_w1 = mm->patch_embd_weight_1.present;
    if (has_patch_w1 &&
        (!mm->patch_embd_weight_1.data ||
         mm->patch_embd_weight_1.dims[0] != (uint64_t)ps ||
         mm->patch_embd_weight_1.dims[1] != (uint64_t)ps ||
         mm->patch_embd_weight_1.dims[2] != 3u ||
         mm->patch_embd_weight_1.dims[3] != (uint64_t)d)) {
        q4v_set_err(err, err_bytes, "malformed v.patch_embd.weight.1 dims");
        return QWEN4_VISION_BAD_MMPROJ;
    }

    if (!mm->position_embd_weight.present || !mm->position_embd_weight.data ||
        mm->position_embd_weight.dims[0] != (uint64_t)d) {
        q4v_set_err(err, err_bytes, "malformed v.position_embd.weight");
        return QWEN4_VISION_BAD_MMPROJ;
    }
    int64_t n_pos_embd = (int64_t)mm->position_embd_weight.dims[1];
    int64_t pos_side = (int64_t)floor(sqrt((double)n_pos_embd) + 0.5);
    if (pos_side < 2 || pos_side > 256 || pos_side * pos_side != n_pos_embd) {
        q4v_set_err(err, err_bytes, "v.position_embd.weight count %lld is not a valid 2D square grid",
                    (long long)n_pos_embd);
        return QWEN4_VISION_BAD_MMPROJ;
    }

    int64_t d_merge = 4 * d;
    if (!mm->mm_0_weight.present || !mm->mm_0_weight.data ||
        mm->mm_0_weight.dims[0] != (uint64_t)d_merge ||
        mm->mm_0_weight.dims[1] != (uint64_t)d_merge ||
        !mm->mm_2_weight.present || !mm->mm_2_weight.data ||
        mm->mm_2_weight.dims[0] != (uint64_t)d_merge ||
        mm->mm_2_weight.dims[1] != (uint64_t)pd) {
        q4v_set_err(err, err_bytes, "malformed qwen3vl_merger mm.0 / mm.2 shapes");
        return QWEN4_VISION_BAD_MMPROJ;
    }

    /* Compute single 256-byte-aligned arena size in floats. */
    size_t s_patch_w  = Q4V_ALIGN64((size_t)(d * patch_in));
    size_t s_d        = Q4V_ALIGN64((size_t)d);
    size_t s_pos_embd = Q4V_ALIGN64((size_t)(n_pos_embd * d));
    size_t s_mm0_w    = Q4V_ALIGN64((size_t)(d_merge * d_merge));
    size_t s_mm0_b    = Q4V_ALIGN64((size_t)d_merge);
    size_t s_mm2_w    = Q4V_ALIGN64((size_t)(pd * d_merge));
    size_t s_mm2_b    = Q4V_ALIGN64((size_t)pd);

    size_t s_qkv_w    = Q4V_ALIGN64((size_t)(3 * d * d));
    size_t s_qkv_b    = Q4V_ALIGN64((size_t)(3 * d));
    size_t s_out_w    = Q4V_ALIGN64((size_t)(d * d));
    size_t s_ff_up_w  = Q4V_ALIGN64((size_t)(ff * d));
    size_t s_ff_up_b  = Q4V_ALIGN64((size_t)ff);
    size_t s_ff_dn_w  = Q4V_ALIGN64((size_t)(d * ff));

    size_t per_layer = 6u * s_d + s_qkv_w + s_qkv_b + s_out_w + s_ff_up_w + s_ff_up_b + s_ff_dn_w;
    size_t root_floats = 3u * s_patch_w + 3u * s_d + s_pos_embd + s_mm0_w + s_mm0_b + s_mm2_w + s_mm2_b;
    size_t total_floats = root_floats + (size_t)nl * per_layer;
    size_t arena_bytes = 0;

    float *arena = (float *)q4v_aligned_calloc_f32(total_floats, &arena_bytes);
    if (!arena) return QWEN4_VISION_IO;

    enc->hp = *hp;
    if (enc->hp.ln_eps <= 0.0f) enc->hp.ln_eps = 1e-6f;
    if (enc->hp.image_std[0] <= 0.0f) {
        enc->hp.image_mean[0] = enc->hp.image_mean[1] = enc->hp.image_mean[2] = 0.5f;
        enc->hp.image_std[0]  = enc->hp.image_std[1]  = enc->hp.image_std[2]  = 0.5f;
    }
    enc->head_dim = d / hp->head_count;
    enc->temporal_patch_size = has_patch_w1 ? 2 : 1;
    enc->pos_grid_side = pos_side;
    enc->rope_freq_base = 10000.0f;
    enc->weight_arena = arena;
    enc->weight_arena_floats = total_floats;
    enc->weight_arena_bytes = arena_bytes;

    float *cur = arena;
    enc->patch_w0    = cur; cur += s_patch_w;
    enc->patch_w1    = cur; cur += s_patch_w;
    enc->patch_w_sum = cur; cur += s_patch_w;
    enc->patch_b     = cur; cur += s_d;
    enc->pos_embd    = cur; cur += s_pos_embd;
    enc->post_ln_w   = cur; cur += s_d;
    enc->post_ln_b   = cur; cur += s_d;
    enc->mm_0_w      = cur; cur += s_mm0_w;
    enc->mm_0_b      = cur; cur += s_mm0_b;
    enc->mm_2_w      = cur; cur += s_mm2_w;
    enc->mm_2_b      = cur; cur += s_mm2_b;

    if (q4v_dequant_tensor(&mm->patch_embd_weight, d * patch_in, enc->patch_w0) != 0 ||
        (has_patch_w1 && q4v_dequant_tensor(&mm->patch_embd_weight_1, d * patch_in, enc->patch_w1) != 0) ||
        (mm->patch_embd_bias.present && q4v_dequant_tensor(&mm->patch_embd_bias, d, enc->patch_b) != 0) ||
        q4v_dequant_tensor(&mm->position_embd_weight, n_pos_embd * d, enc->pos_embd) != 0 ||
        q4v_dequant_tensor(&mm->post_ln_weight, d, enc->post_ln_w) != 0 ||
        (mm->post_ln_bias.present && q4v_dequant_tensor(&mm->post_ln_bias, d, enc->post_ln_b) != 0) ||
        q4v_dequant_tensor(&mm->mm_0_weight, d_merge * d_merge, enc->mm_0_w) != 0 ||
        (mm->mm_0_bias.present && q4v_dequant_tensor(&mm->mm_0_bias, d_merge, enc->mm_0_b) != 0) ||
        q4v_dequant_tensor(&mm->mm_2_weight, pd * d_merge, enc->mm_2_w) != 0 ||
        (mm->mm_2_bias.present && q4v_dequant_tensor(&mm->mm_2_bias, pd, enc->mm_2_b) != 0)) {
        qwen4_vision_free(enc);
        q4v_set_err(err, err_bytes, "failed to dequantize root mmproj tensors");
        return QWEN4_VISION_BAD_MMPROJ;
    }

    for (int64_t i = 0; i < d * patch_in; i++) {
        enc->patch_w_sum[i] = enc->patch_w0[i] + enc->patch_w1[i];
    }

    for (int64_t il = 0; il < nl; il++) {
        const Qwen4VisionLayerTensors *src = &mm->layers[il];
        Qwen4VisionLayerF32 *dst = &enc->layers[il];
        dst->ln1_w      = cur; cur += s_d;
        dst->ln1_b      = cur; cur += s_d;
        dst->qkv_w      = cur; cur += s_qkv_w;
        dst->qkv_b      = cur; cur += s_qkv_b;
        dst->out_w      = cur; cur += s_out_w;
        dst->out_b      = cur; cur += s_d;
        dst->ln2_w      = cur; cur += s_d;
        dst->ln2_b      = cur; cur += s_d;
        dst->ffn_up_w   = cur; cur += s_ff_up_w;
        dst->ffn_up_b   = cur; cur += s_ff_up_b;
        dst->ffn_down_w = cur; cur += s_ff_dn_w;
        dst->ffn_down_b = cur; cur += s_d;

        int qkv_rc = 0;
        if (src->attn_qkv_weight.present) {
            qkv_rc = q4v_dequant_tensor(&src->attn_qkv_weight, 3 * d * d, dst->qkv_w);
            if (qkv_rc == 0 && src->attn_qkv_bias.present) {
                qkv_rc = q4v_dequant_tensor(&src->attn_qkv_bias, 3 * d, dst->qkv_b);
            }
        } else {
            qkv_rc = (q4v_dequant_tensor(&src->attn_q_weight, d * d, dst->qkv_w) != 0 ||
                      q4v_dequant_tensor(&src->attn_k_weight, d * d, dst->qkv_w + (size_t)(d * d)) != 0 ||
                      q4v_dequant_tensor(&src->attn_v_weight, d * d, dst->qkv_w + (size_t)(2 * d * d)) != 0) ? -1 : 0;
            if (qkv_rc == 0 && src->attn_q_bias.present) qkv_rc = q4v_dequant_tensor(&src->attn_q_bias, d, dst->qkv_b);
            if (qkv_rc == 0 && src->attn_k_bias.present) qkv_rc = q4v_dequant_tensor(&src->attn_k_bias, d, dst->qkv_b + (size_t)d);
            if (qkv_rc == 0 && src->attn_v_bias.present) qkv_rc = q4v_dequant_tensor(&src->attn_v_bias, d, dst->qkv_b + (size_t)(2 * d));
        }

        if (qkv_rc != 0 ||
            q4v_dequant_tensor(&src->ln1_weight, d, dst->ln1_w) != 0 ||
            (src->ln1_bias.present && q4v_dequant_tensor(&src->ln1_bias, d, dst->ln1_b) != 0) ||
            q4v_dequant_tensor(&src->attn_out_weight, d * d, dst->out_w) != 0 ||
            (src->attn_out_bias.present && q4v_dequant_tensor(&src->attn_out_bias, d, dst->out_b) != 0) ||
            q4v_dequant_tensor(&src->ln2_weight, d, dst->ln2_w) != 0 ||
            (src->ln2_bias.present && q4v_dequant_tensor(&src->ln2_bias, d, dst->ln2_b) != 0) ||
            q4v_dequant_tensor(&src->ffn_up_weight, ff * d, dst->ffn_up_w) != 0 ||
            (src->ffn_up_bias.present && q4v_dequant_tensor(&src->ffn_up_bias, ff, dst->ffn_up_b) != 0) ||
            q4v_dequant_tensor(&src->ffn_down_weight, d * ff, dst->ffn_down_w) != 0 ||
            (src->ffn_down_bias.present && q4v_dequant_tensor(&src->ffn_down_bias, d, dst->ffn_down_b) != 0)) {
            qwen4_vision_free(enc);
            q4v_set_err(err, err_bytes, "failed to dequantize v.blk.%lld tensors", (long long)il);
            return QWEN4_VISION_BAD_MMPROJ;
        }
    }

#ifdef __APPLE__
    enc->backend_ctx = q4v_metal_init(enc->weight_arena, enc->weight_arena_bytes);
#endif
    {
#if defined(QWEN4_HAS_COAX_BUNDLE)
        size_t head_b = enc->weight_arena_bytes < (4u * 1024u * 1024u) ? enc->weight_arena_bytes : (4u * 1024u * 1024u);
        size_t tail_b = enc->weight_arena_bytes < (1024u * 1024u) ? enc->weight_arena_bytes : (1024u * 1024u);
        const char *tail_p = ((const char *)enc->weight_arena) + (enc->weight_arena_bytes - tail_b);
        coax_t_S_Digest d0 = S_hash((coax_string){ (const char *)&enc->hp, (int64_t)sizeof(enc->hp) });
        coax_t_S_Digest d1 = S_hash((coax_string){ (const char *)enc->weight_arena, (int64_t)head_b });
        coax_t_S_Digest d2 = S_hash((coax_string){ tail_p, (int64_t)tail_b });
        uint32_t comb[24];
        for (int k = 0; k < 8; k++) {
            comb[k]      = d0.words.e[k];
            comb[8 + k]  = d1.words.e[k];
            comb[16 + k] = d2.words.e[k];
        }
        coax_t_S_Digest df = S_hash((coax_string){ (const char *)comb, (int64_t)sizeof(comb) });
        for (int k = 0; k < 8; k++) {
            uint32_t w = df.words.e[k];
            enc->mmproj_sha256[4 * k + 0] = (uint8_t)(w >> 24);
            enc->mmproj_sha256[4 * k + 1] = (uint8_t)(w >> 16);
            enc->mmproj_sha256[4 * k + 2] = (uint8_t)(w >> 8);
            enc->mmproj_sha256[4 * k + 3] = (uint8_t)w;
        }
#else
        uint64_t h0 = 0x6a09e667f3bcc908ULL ^ (uint64_t)enc->weight_arena_bytes;
        const uint8_t *ab = (const uint8_t *)enc->weight_arena;
        size_t lim = enc->weight_arena_bytes < 65536u ? enc->weight_arena_bytes : 65536u;
        for (size_t bi = 0; bi < lim; bi++) h0 = (h0 * 1099511628211ULL) ^ (uint64_t)ab[bi];
        for (int k = 0; k < 4; k++) {
            uint64_t wk = h0 + (uint64_t)k * 0x9e3779b97f4a7c15ULL;
            memcpy(enc->mmproj_sha256 + k * 8, &wk, 8);
        }
#endif
    }
    return QWEN4_VISION_OK;
}

int qwen4_vision_init_from_file(const char *mmproj_path,
                                Qwen4VisionEncoder *enc,
                                char *err,
                                size_t err_bytes) {
    Qwen4MMProj mm;
    int rc = qwen4_mmproj_open(mmproj_path, 0, &mm, err, err_bytes);
    if (rc != QWEN4_ADMIT_OK) return QWEN4_VISION_BAD_MMPROJ;
    int vrc = qwen4_vision_init(&mm, enc, err, err_bytes);
    qwen4_mmproj_close(&mm);
    return vrc;
}

/* ---- Linear Algebra, LayerNorm, GELU, & Multi-Head Attention Kernels ---- */

/* Computes C[M, N] = alpha * (A[M, K] @ B_t[N, K]^T) + beta * C[M, N]. */
static void q4v_sgemm_nt(int M, int N, int K, float alpha,
                         const float *A, int lda,
                         const float *B_t, int ldb,
                         float beta, float *C, int ldc) {
#ifdef __APPLE__
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K, alpha, A, lda, B_t, ldb, beta, C, ldc);
#else
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if ((int64_t)M * N * K > 262144)
#endif
    for (int m = 0; m < M; m++) {
        const float *arow = A + (size_t)m * (size_t)lda;
        float *crow = C + (size_t)m * (size_t)ldc;
        for (int n = 0; n < N; n++) {
            const float *brow = B_t + (size_t)n * (size_t)ldb;
            float sum = 0.0f;
            for (int k = 0; k < K; k++) sum += arow[k] * brow[k];
            crow[n] = (beta == 0.0f) ? (alpha * sum) : (alpha * sum + beta * crow[n]);
        }
    }
#endif
}

/* Computes C[M, N] = alpha * (A[M, K] @ B[K, N]) + beta * C[M, N]. */
static void q4v_sgemm_nn(int M, int N, int K, float alpha,
                         const float *A, int lda,
                         const float *B, int ldb,
                         float beta, float *C, int ldc) {
#ifdef __APPLE__
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
#else
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if ((int64_t)M * N * K > 262144)
#endif
    for (int m = 0; m < M; m++) {
        const float *arow = A + (size_t)m * (size_t)lda;
        float *crow = C + (size_t)m * (size_t)ldc;
        if (beta == 0.0f) {
            memset(crow, 0, (size_t)N * sizeof(float));
        } else if (beta != 1.0f) {
            for (int n = 0; n < N; n++) crow[n] *= beta;
        }
        for (int k = 0; k < K; k++) {
            float ak = alpha * arow[k];
            const float *brow = B + (size_t)k * (size_t)ldb;
            for (int n = 0; n < N; n++) crow[n] += ak * brow[n];
        }
    }
#endif
}

static void q4v_add_bias_rows(float *Y, int rows, int cols, const float *bias) {
    for (int r = 0; r < rows; r++) {
        float *y = Y + (size_t)r * (size_t)cols;
        for (int c = 0; c < cols; c++) y[c] += bias[c];
    }
}

static void q4v_layernorm_rows(const float *X, int rows, int cols, float eps,
                               const float *w, const float *b, float *Y) {
    float inv_cols = 1.0f / (float)cols;
    for (int r = 0; r < rows; r++) {
        const float *x = X + (size_t)r * (size_t)cols;
        float *y = Y + (size_t)r * (size_t)cols;
        double sum = 0.0;
        for (int c = 0; c < cols; c++) sum += (double)x[c];
        float mean = (float)(sum * (double)inv_cols);
        double sq = 0.0;
        for (int c = 0; c < cols; c++) {
            float diff = x[c] - mean;
            sq += (double)diff * (double)diff;
        }
        float inv_std = 1.0f / sqrtf((float)(sq * (double)inv_cols) + eps);
        for (int c = 0; c < cols; c++) {
            y[c] = (x[c] - mean) * inv_std * w[c] + b[c];
        }
    }
}

static void q4v_gelu_tanh_inplace(float *x, size_t n) {
#ifdef __APPLE__
    /* Vectorize across GCD workers + Accelerate vvtanhf in 32 Ki-float L1 tiles. */
    const size_t tile = 32768u;
    size_t n_tiles = (n + tile - 1u) / tile;
    if (n_tiles >= 4u) {
        dispatch_apply(n_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ti) {
            size_t lo = ti * tile;
            size_t cnt = (lo + tile <= n) ? tile : (n - lo);
            float arg[32768];
            float *p = x + lo;
            for (size_t i = 0; i < cnt; i++) {
                float v = p[i];
                arg[i] = Q4V_SQRT_2_OVER_PI * v * (1.0f + Q4V_GELU_COEF_A * v * v);
            }
            int icnt = (int)cnt;
            vvtanhf(arg, arg, &icnt);
            for (size_t i = 0; i < cnt; i++) {
                p[i] = 0.5f * p[i] * (1.0f + arg[i]);
            }
        });
        return;
    }
    size_t pos = 0;
    float arg[4096];
    while (pos < n) {
        size_t cnt = (n - pos > 4096u) ? 4096u : (n - pos);
        float *p = x + pos;
        for (size_t i = 0; i < cnt; i++) {
            float v = p[i];
            arg[i] = Q4V_SQRT_2_OVER_PI * v * (1.0f + Q4V_GELU_COEF_A * v * v);
        }
        int icnt = (int)cnt;
        vvtanhf(arg, arg, &icnt);
        for (size_t i = 0; i < cnt; i++) {
            p[i] = 0.5f * p[i] * (1.0f + arg[i]);
        }
        pos += cnt;
    }
#else
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n > 16384)
#endif
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(Q4V_SQRT_2_OVER_PI * v * (1.0f + Q4V_GELU_COEF_A * v * v)));
    }
#endif
}

static void q4v_softmax_rows_inplace(float *scores, int n_rows, int n_cols) {
    for (int r = 0; r < n_rows; r++) {
        float *row = scores + (size_t)r * (size_t)n_cols;
        float hi = row[0];
        for (int c = 1; c < n_cols; c++) {
            if (row[c] > hi) hi = row[c];
        }
        for (int c = 0; c < n_cols; c++) row[c] -= hi;
#ifdef __APPLE__
        int nc = n_cols;
        vvexpf(row, row, &nc);
#else
        for (int c = 0; c < n_cols; c++) row[c] = expf(row[c]);
#endif
        double sum = 0.0;
        for (int c = 0; c < n_cols; c++) sum += (double)row[c];
        float inv = 1.0f / (float)sum;
        for (int c = 0; c < n_cols; c++) row[c] *= inv;
    }
}

static void q4v_unfold_patches_merged_order(const float *frame_chw,
                                            int width,
                                            int height,
                                            int patch_size,
                                            float *dst_cols) {
    int grid_w = width / patch_size;
    int grid_h = height / patch_size;
    int pw = grid_w / 2;
    int ph = grid_h / 2;
    int patch_area = patch_size * patch_size;
    int patch_in = 3 * patch_area;
    size_t plane = (size_t)width * (size_t)height;

    size_t ptr = 0;
    for (int ty = 0; ty < ph; ty++) {
        for (int tx = 0; tx < pw; tx++) {
            for (int dy = 0; dy < 2; dy++) {
                for (int dx = 0; dx < 2; dx++) {
                    int py = ty * 2 + dy;
                    int px = tx * 2 + dx;
                    float *col = dst_cols + ptr * (size_t)patch_in;
                    for (int ic = 0; ic < 3; ic++) {
                        const float *cplane = frame_chw + (size_t)ic * plane;
                        float *cdst = col + (size_t)ic * (size_t)patch_area;
                        for (int ky = 0; ky < patch_size; ky++) {
                            const float *srow = cplane + (size_t)(py * patch_size + ky) * (size_t)width +
                                                (size_t)(px * patch_size);
                            memcpy(cdst + (size_t)ky * (size_t)patch_size, srow,
                                   (size_t)patch_size * sizeof(float));
                        }
                    }
                    ptr++;
                }
            }
        }
    }
}

static void q4v_add_patch_bias_and_pos_embd(const Qwen4VisionEncoder *enc,
                                            int grid_w,
                                            int grid_h,
                                            float *hidden) {
    int d = (int)enc->hp.embedding_length;
    int side = (int)enc->pos_grid_side;
    int pw = grid_w / 2;
    int ph = grid_h / 2;

    /* Align-corners bilinear coordinates matching ggml_compute_forward_interpolate. */
    float sf_x = (grid_w > 1 && side > 1) ? ((float)(grid_w - 1) / (float)(side - 1))
                                          : ((float)grid_w / (float)side);
    float sf_y = (grid_h > 1 && side > 1) ? ((float)(grid_h - 1) / (float)(side - 1))
                                          : ((float)grid_h / (float)side);

    size_t ptr = 0;
    for (int ty = 0; ty < ph; ty++) {
        for (int tx = 0; tx < pw; tx++) {
            for (int dy = 0; dy < 2; dy++) {
                for (int dx = 0; dx < 2; dx++) {
                    int py = ty * 2 + dy;
                    int px = tx * 2 + dx;
                    float *hrow = hidden + ptr * (size_t)d;
                    if (grid_w == side && grid_h == side) {
                        const float *prow = enc->pos_embd + (size_t)(py * side + px) * (size_t)d;
                        for (int c = 0; c < d; c++) hrow[c] += enc->patch_b[c] + prow[c];
                    } else {
                        float fy = (float)py / sf_y;
                        int y0 = (int)floorf(fy);
                        int y1 = y0 + 1;
                        if (y0 < 0) y0 = 0;
                        if (y0 >= side) y0 = side - 1;
                        if (y1 < 0) y1 = 0;
                        if (y1 >= side) y1 = side - 1;
                        float wy = fy - (float)y0;
                        if (wy < 0.0f) wy = 0.0f;
                        if (wy > 1.0f) wy = 1.0f;

                        float fx = (float)px / sf_x;
                        int x0 = (int)floorf(fx);
                        int x1 = x0 + 1;
                        if (x0 < 0) x0 = 0;
                        if (x0 >= side) x0 = side - 1;
                        if (x1 < 0) x1 = 0;
                        if (x1 >= side) x1 = side - 1;
                        float wx = fx - (float)x0;
                        if (wx < 0.0f) wx = 0.0f;
                        if (wx > 1.0f) wx = 1.0f;

                        float w00 = (1.0f - wx) * (1.0f - wy);
                        float w10 = wx * (1.0f - wy);
                        float w01 = (1.0f - wx) * wy;
                        float w11 = wx * wy;
                        const float *p00 = enc->pos_embd + (size_t)(y0 * side + x0) * (size_t)d;
                        const float *p10 = enc->pos_embd + (size_t)(y0 * side + x1) * (size_t)d;
                        const float *p01 = enc->pos_embd + (size_t)(y1 * side + x0) * (size_t)d;
                        const float *p11 = enc->pos_embd + (size_t)(y1 * side + x1) * (size_t)d;
                        for (int c = 0; c < d; c++) {
                            hrow[c] += enc->patch_b[c] +
                                       w00 * p00[c] + w10 * p10[c] + w01 * p01[c] + w11 * p11[c];
                        }
                    }
                    ptr++;
                }
            }
        }
    }
}

static void q4v_precompute_vision_rope(int grid_w,
                                       int grid_h,
                                       int head_dim,
                                       float freq_base,
                                       float *rope_cos,
                                       float *rope_sin) {
    int half = head_dim / 2;   /* 36 */
    int quart = head_dim / 4;  /* 18 */
    float theta_scale = powf(freq_base, -2.0f / (float)half);

    int pw = grid_w / 2;
    int ph = grid_h / 2;
    size_t ptr = 0;
    for (int ty = 0; ty < ph; ty++) {
        for (int tx = 0; tx < pw; tx++) {
            for (int dy = 0; dy < 2; dy++) {
                for (int dx = 0; dx < 2; dx++) {
                    int py = ty * 2 + dy;
                    int px = tx * 2 + dx;
                    float *rc = rope_cos + ptr * (size_t)half;
                    float *rs = rope_sin + ptr * (size_t)half;
                    float th_y = (float)py;
                    for (int i = 0; i < quart; i++) {
                        rc[i] = cosf(th_y);
                        rs[i] = sinf(th_y);
                        th_y *= theta_scale;
                    }
                    float th_x = (float)px;
                    for (int i = 0; i < quart; i++) {
                        rc[quart + i] = cosf(th_x);
                        rs[quart + i] = sinf(th_x);
                        th_x *= theta_scale;
                    }
                    ptr++;
                }
            }
        }
    }
}

static void q4v_pack_qkv_and_apply_rope(const float *qkv,
                                        int n_pos,
                                        int n_head,
                                        int head_dim,
                                        const float *rope_cos,
                                        const float *rope_sin,
                                        float *Q_pack,
                                        float *K_pack,
                                        float *V_pack) {
    int d = n_head * head_dim;
    int half = head_dim / 2;
    for (int p = 0; p < n_pos; p++) {
        const float *row = qkv + (size_t)p * (size_t)(3 * d);
        const float *qs = row;
        const float *ks = row + d;
        const float *vs = row + 2 * d;
        const float *rc = rope_cos + (size_t)p * (size_t)half;
        const float *rs = rope_sin + (size_t)p * (size_t)half;

        for (int h = 0; h < n_head; h++) {
            const float *qh = qs + h * head_dim;
            const float *kh = ks + h * head_dim;
            const float *vh = vs + h * head_dim;
            float *qd = Q_pack + ((size_t)h * (size_t)n_pos + (size_t)p) * (size_t)head_dim;
            float *kd = K_pack + ((size_t)h * (size_t)n_pos + (size_t)p) * (size_t)head_dim;
            float *vd = V_pack + ((size_t)h * (size_t)n_pos + (size_t)p) * (size_t)head_dim;

            for (int i = 0; i < half; i++) {
                float c = rc[i], s = rs[i];
                float q0 = qh[i], q1 = qh[i + half];
                float k0 = kh[i], k1 = kh[i + half];
                qd[i]        = q0 * c - q1 * s;
                qd[i + half] = q0 * s + q1 * c;
                kd[i]        = k0 * c - k1 * s;
                kd[i + half] = k0 * s + k1 * c;
            }
            memcpy(vd, vh, (size_t)head_dim * sizeof(float));
        }
    }
}

#ifdef __APPLE__
typedef struct {
    uint32_t rows;
    uint32_t cols;
    float    eps;
} Q4vMslLnArgs;

typedef struct {
    uint32_t total;
    uint32_t cols;
} Q4vMslBiasArgs;

typedef struct {
    uint32_t n_pos;
    uint32_t n_head;
    uint32_t head_dim;
} Q4vMslRopeArgs;

typedef struct {
    uint32_t n_rows;
    uint32_t n_cols;
} Q4vMslSoftmaxArgs;

static inline unsigned long q4v_byte_off(const float *base, const float *ptr) {
    return (unsigned long)((const uint8_t *)ptr - (const uint8_t *)base);
}

static int q4v_metal_encode_pair(const Qwen4VisionEncoder *enc,
                                 Q4vMetalCtx *mc,
                                 const float *frame0_chw,
                                 const float *frame1_chw,
                                 int width,
                                 int height,
                                 float *out_embd) {
    const int d        = (int)enc->hp.embedding_length;
    const int ff       = (int)enc->hp.feed_forward_length;
    const int n_head   = (int)enc->hp.head_count;
    const int head_dim = (int)enc->head_dim;
    const int ps       = (int)enc->hp.patch_size;
    const int nl       = (int)enc->hp.block_count;
    const int pd       = (int)enc->hp.projection_dim;
    const int grid_w   = width / ps;
    const int grid_h   = height / ps;
    const int n_pos    = grid_w * grid_h;
    const int n_merged = n_pos / 4;
    const int patch_in = 3 * ps * ps;
    const int d_merge  = 4 * d;
    const float eps    = enc->hp.ln_eps;
    const float scale  = 1.0f / sqrtf((float)head_dim);

    size_t max_act = (size_t)n_pos * (size_t)(ff > 3 * d ? ff : 3 * d);
    if ((size_t)n_merged * (size_t)d_merge > max_act) max_act = (size_t)n_merged * (size_t)d_merge;

    size_t s_patch_cols = Q4V_ALIGN64((size_t)n_pos * (size_t)patch_in);
    size_t s_pos_d      = Q4V_ALIGN64((size_t)n_pos * (size_t)d);
    size_t s_act        = Q4V_ALIGN64(max_act);
    size_t s_scores     = Q4V_ALIGN64((size_t)n_head * (size_t)n_pos * (size_t)n_pos);
    size_t s_ctx        = Q4V_ALIGN64((size_t)n_head * (size_t)n_pos * (size_t)head_dim);
    size_t s_rope       = Q4V_ALIGN64((size_t)n_pos * (size_t)(head_dim / 2));
    size_t s_out        = Q4V_ALIGN64((size_t)n_merged * (size_t)pd);

    size_t ws_floats = s_patch_cols + 6u * s_pos_d + s_act + s_scores + s_ctx + 2u * s_rope + s_out;
    size_t needed_bytes = ((ws_floats * sizeof(float)) + 16383u) & ~(size_t)16383u;

    id (*newBufNoCopy)(id, SEL, void *, unsigned long, unsigned long, id) =
        (id (*)(id, SEL, void *, unsigned long, unsigned long, id))objc_msgSend;
    SEL s_nb = sel_registerName("newBufferWithBytesNoCopy:length:options:deallocator:");

    float *ws = NULL;
    id ws_buf = NULL;
    int owns_ws = 0;

    pthread_mutex_lock(&mc->ws_mu);
    if (!mc->weight_buf) {
        void *pw = mc->pool_push();
        mc->weight_buf = newBufNoCopy(mc->dev, s_nb, mc->weight_arena, mc->weight_arena_bytes, 0ul, NULL);
        mc->pool_pop(pw);
        if (!mc->weight_buf) {
            pthread_mutex_unlock(&mc->ws_mu);
            return -1;
        }
    }
    mc->active_encodes++;
    if (!mc->ws_in_use) {
        mc->ws_in_use = 1;
        pthread_mutex_unlock(&mc->ws_mu);
        if (mc->ws_bytes < needed_bytes || !mc->ws_ptr || !mc->ws_buf) {
            q4v_objc_release(mc->ws_buf);
            free(mc->ws_ptr);
            mc->ws_buf = NULL;
            mc->ws_bytes = 0;
            mc->ws_ptr = (float *)q4v_aligned_calloc_f32(ws_floats, &mc->ws_bytes);
            if (mc->ws_ptr) {
                void *p0 = mc->pool_push();
                mc->ws_buf = newBufNoCopy(mc->dev, s_nb, mc->ws_ptr, mc->ws_bytes, 0ul, NULL);
                mc->pool_pop(p0);
            }
            if (!mc->ws_ptr || !mc->ws_buf) {
                q4v_objc_release(mc->ws_buf);
                free(mc->ws_ptr);
                mc->ws_buf = NULL;
                mc->ws_ptr = NULL;
                mc->ws_bytes = 0;
                pthread_mutex_lock(&mc->ws_mu);
                mc->ws_in_use = 0;
                mc->active_encodes--;
                pthread_mutex_unlock(&mc->ws_mu);
                return -1;
            }
        }
        ws = mc->ws_ptr;
        ws_buf = mc->ws_buf;
    } else {
        pthread_mutex_unlock(&mc->ws_mu);
        owns_ws = 1;
        size_t local_bytes = 0;
        ws = (float *)q4v_aligned_calloc_f32(ws_floats, &local_bytes);
        if (!ws) {
            pthread_mutex_lock(&mc->ws_mu);
            mc->active_encodes--;
            pthread_mutex_unlock(&mc->ws_mu);
            return -1;
        }
        void *p0 = mc->pool_push();
        ws_buf = newBufNoCopy(mc->dev, s_nb, ws, local_bytes, 0ul, NULL);
        mc->pool_pop(p0);
        if (!ws_buf) {
            free(ws);
            pthread_mutex_lock(&mc->ws_mu);
            mc->active_encodes--;
            pthread_mutex_unlock(&mc->ws_mu);
            return -1;
        }
    }

    float *cur = ws;
    float *patch_cols  = cur; cur += s_patch_cols;
    float *hidden      = cur; cur += s_pos_d;
    float *normed      = cur; cur += s_pos_d;
    float *act_buf     = cur; cur += s_act;
    float *Q_pack      = cur; cur += s_pos_d;
    float *K_pack      = cur; cur += s_pos_d;
    float *V_pack      = cur; cur += s_pos_d;
    float *head_scores = cur; cur += s_scores;
    float *head_ctx    = cur; cur += s_ctx;
    float *attn_concat = cur; cur += s_pos_d;
    float *rope_cos    = cur; cur += s_rope;
    float *rope_sin    = cur; cur += s_rope;
    float *ws_out      = cur;

    /* 1. Conv3D(kt=2) patch projection in 2x2 spatial-merge order + bilinear pos_embed + 2D RoPE table. */
    q4v_unfold_patches_merged_order(frame0_chw, width, height, ps, patch_cols);
    if (frame0_chw == frame1_chw || enc->temporal_patch_size == 1) {
        const float *pw = (enc->temporal_patch_size > 1) ? enc->patch_w_sum : enc->patch_w0;
        q4v_sgemm_nt(n_pos, d, patch_in, 1.0f, patch_cols, patch_in, pw, patch_in, 0.0f, hidden, d);
    } else {
        q4v_sgemm_nt(n_pos, d, patch_in, 1.0f, patch_cols, patch_in, enc->patch_w0, patch_in, 0.0f, hidden, d);
        q4v_unfold_patches_merged_order(frame1_chw, width, height, ps, patch_cols);
        q4v_sgemm_nt(n_pos, d, patch_in, 1.0f, patch_cols, patch_in, enc->patch_w1, patch_in, 1.0f, hidden, d);
    }
    q4v_add_patch_bias_and_pos_embd(enc, grid_w, grid_h, hidden);
    q4v_precompute_vision_rope(grid_w, grid_h, head_dim, enc->rope_freq_base, rope_cos, rope_sin);

    /* 2. Encode all 27 ViT blocks + post_ln + 2x2 qwen3vl_merger into a single Metal command buffer. */
    void *pool = mc->pool_push();

    id (*msg0)(id, SEL) = (id (*)(id, SEL))objc_msgSend;
    void (*vmsg0)(id, SEL) = (void (*)(id, SEL))objc_msgSend;
    unsigned long (*umsg0)(id, SEL) = (unsigned long (*)(id, SEL))objc_msgSend;
    id (*mkDesc)(id, SEL, unsigned long, unsigned long, unsigned long, uint32_t) =
        (id (*)(id, SEL, unsigned long, unsigned long, unsigned long, uint32_t))objc_msgSend;
    id (*mkBatchDesc)(id, SEL, unsigned long, unsigned long, unsigned long, unsigned long, unsigned long, uint32_t) =
        (id (*)(id, SEL, unsigned long, unsigned long, unsigned long, unsigned long, unsigned long, uint32_t))objc_msgSend;
    id (*initMat)(id, SEL, id, unsigned long, id) =
        (id (*)(id, SEL, id, unsigned long, id))objc_msgSend;
    id (*initMM)(id, SEL, id, signed char, signed char, unsigned long, unsigned long, unsigned long, double, double) =
        (id (*)(id, SEL, id, signed char, signed char, unsigned long, unsigned long, unsigned long, double, double))objc_msgSend;
    void (*setUL)(id, SEL, unsigned long) = (void (*)(id, SEL, unsigned long))objc_msgSend;
    void (*encMM)(id, SEL, id, id, id, id) = (void (*)(id, SEL, id, id, id, id))objc_msgSend;
    void (*setPso)(id, SEL, id) = (void (*)(id, SEL, id))objc_msgSend;
    void (*setBuf)(id, SEL, id, unsigned long, unsigned long) =
        (void (*)(id, SEL, id, unsigned long, unsigned long))objc_msgSend;
    void (*setBytes)(id, SEL, const void *, unsigned long, unsigned long) =
        (void (*)(id, SEL, const void *, unsigned long, unsigned long))objc_msgSend;
    void (*dispatchTG)(id, SEL, Q4vMTLSize, Q4vMTLSize) =
        (void (*)(id, SEL, Q4vMTLSize, Q4vMTLSize))objc_msgSend;

    SEL s_alloc       = sel_registerName("alloc");
    SEL s_autorelease = sel_registerName("autorelease");
    SEL s_desc        = sel_registerName("matrixDescriptorWithRows:columns:rowBytes:dataType:");
    SEL s_bdesc       = sel_registerName("matrixDescriptorWithRows:columns:matrices:rowBytes:matrixBytes:dataType:");
    SEL s_initMat     = sel_registerName("initWithBuffer:offset:descriptor:");
    SEL s_initMM      = sel_registerName("initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:");
    SEL s_batchSize   = sel_registerName("setBatchSize:");
    SEL s_encMM       = sel_registerName("encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:");
    SEL s_cmdBuf      = sel_registerName("commandBuffer");
    SEL s_compEnc     = sel_registerName("computeCommandEncoder");
    SEL s_setPso      = sel_registerName("setComputePipelineState:");
    SEL s_setBuf      = sel_registerName("setBuffer:offset:atIndex:");
    SEL s_setBytes    = sel_registerName("setBytes:length:atIndex:");
    SEL s_dispatch    = sel_registerName("dispatchThreadgroups:threadsPerThreadgroup:");
    SEL s_endEnc      = sel_registerName("endEncoding");
    SEL s_commit      = sel_registerName("commit");
    SEL s_wait        = sel_registerName("waitUntilCompleted");
    SEL s_status      = sel_registerName("status");

    /* Reusable matrix descriptors */
    id desc_pos_d     = mkDesc((id)mc->cls_mps_desc, s_desc, (unsigned long)n_pos, (unsigned long)d, (unsigned long)d * 4ul, Q4V_MPS_FLOAT32);
    id desc_pos_3d    = mkDesc((id)mc->cls_mps_desc, s_desc, (unsigned long)n_pos, (unsigned long)(3 * d), (unsigned long)(3 * d) * 4ul, Q4V_MPS_FLOAT32);
    id desc_pos_ff    = mkDesc((id)mc->cls_mps_desc, s_desc, (unsigned long)n_pos, (unsigned long)ff, (unsigned long)ff * 4ul, Q4V_MPS_FLOAT32);
    id desc_w_qkv     = mkDesc((id)mc->cls_mps_desc, s_desc, (unsigned long)(3 * d), (unsigned long)d, (unsigned long)d * 4ul, Q4V_MPS_FLOAT32);
    id desc_w_out     = mkDesc((id)mc->cls_mps_desc, s_desc, (unsigned long)d, (unsigned long)d, (unsigned long)d * 4ul, Q4V_MPS_FLOAT32);
    id desc_w_ff_up   = mkDesc((id)mc->cls_mps_desc, s_desc, (unsigned long)ff, (unsigned long)d, (unsigned long)d * 4ul, Q4V_MPS_FLOAT32);
    id desc_w_ff_dn   = mkDesc((id)mc->cls_mps_desc, s_desc, (unsigned long)d, (unsigned long)ff, (unsigned long)ff * 4ul, Q4V_MPS_FLOAT32);
    id desc_b_head    = mkBatchDesc((id)mc->cls_mps_desc, s_bdesc,
                                    (unsigned long)n_pos, (unsigned long)head_dim, (unsigned long)n_head,
                                    (unsigned long)head_dim * 4ul, (unsigned long)n_pos * (unsigned long)head_dim * 4ul, Q4V_MPS_FLOAT32);
    id desc_b_scores  = mkBatchDesc((id)mc->cls_mps_desc, s_bdesc,
                                    (unsigned long)n_pos, (unsigned long)n_pos, (unsigned long)n_head,
                                    (unsigned long)n_pos * 4ul, (unsigned long)n_pos * (unsigned long)n_pos * 4ul, Q4V_MPS_FLOAT32);
    id desc_merge_in  = mkDesc((id)mc->cls_mps_desc, s_desc, (unsigned long)n_merged, (unsigned long)d_merge, (unsigned long)d_merge * 4ul, Q4V_MPS_FLOAT32);
    id desc_w_mm0     = mkDesc((id)mc->cls_mps_desc, s_desc, (unsigned long)d_merge, (unsigned long)d_merge, (unsigned long)d_merge * 4ul, Q4V_MPS_FLOAT32);
    id desc_w_mm2     = mkDesc((id)mc->cls_mps_desc, s_desc, (unsigned long)pd, (unsigned long)d_merge, (unsigned long)d_merge * 4ul, Q4V_MPS_FLOAT32);
    id desc_merge_out = mkDesc((id)mc->cls_mps_desc, s_desc, (unsigned long)n_merged, (unsigned long)pd, (unsigned long)pd * 4ul, Q4V_MPS_FLOAT32);

    #define Q4V_MK_MAT(buf, off_bytes, desc) \
        msg0(initMat(msg0((id)mc->cls_mps_mat, s_alloc), s_initMat, (buf), (off_bytes), (desc)), s_autorelease)
    #define Q4V_MK_MM(tl, tr, r_rows, r_cols, k_cols, a_val, b_val) \
        msg0(initMM(msg0((id)mc->cls_mps_mm, s_alloc), s_initMM, mc->dev, (tl), (tr), \
                    (unsigned long)(r_rows), (unsigned long)(r_cols), (unsigned long)(k_cols), (a_val), (b_val)), s_autorelease)

    const float *wb = enc->weight_arena;
    id mat_hidden      = Q4V_MK_MAT(ws_buf, q4v_byte_off(ws, hidden), desc_pos_d);
    id mat_normed      = Q4V_MK_MAT(ws_buf, q4v_byte_off(ws, normed), desc_pos_d);
    id mat_qkv_out     = Q4V_MK_MAT(ws_buf, q4v_byte_off(ws, act_buf), desc_pos_3d);
    id mat_ff_mid      = Q4V_MK_MAT(ws_buf, q4v_byte_off(ws, act_buf), desc_pos_ff);
    id mat_Q           = Q4V_MK_MAT(ws_buf, q4v_byte_off(ws, Q_pack), desc_b_head);
    id mat_K           = Q4V_MK_MAT(ws_buf, q4v_byte_off(ws, K_pack), desc_b_head);
    id mat_V           = Q4V_MK_MAT(ws_buf, q4v_byte_off(ws, V_pack), desc_b_head);
    id mat_scores      = Q4V_MK_MAT(ws_buf, q4v_byte_off(ws, head_scores), desc_b_scores);
    id mat_ctx         = Q4V_MK_MAT(ws_buf, q4v_byte_off(ws, head_ctx), desc_b_head);
    id mat_attn_concat = Q4V_MK_MAT(ws_buf, q4v_byte_off(ws, attn_concat), desc_pos_d);
    id mat_merge_in    = Q4V_MK_MAT(ws_buf, q4v_byte_off(ws, normed), desc_merge_in);
    id mat_merge_mid   = Q4V_MK_MAT(ws_buf, q4v_byte_off(ws, act_buf), desc_merge_in);
    id mat_merge_out   = Q4V_MK_MAT(ws_buf, q4v_byte_off(ws, ws_out), desc_merge_out);
    id mat_mm0_w       = Q4V_MK_MAT(mc->weight_buf, q4v_byte_off(wb, enc->mm_0_w), desc_w_mm0);
    id mat_mm2_w       = Q4V_MK_MAT(mc->weight_buf, q4v_byte_off(wb, enc->mm_2_w), desc_w_mm2);

    id mm_qkv   = Q4V_MK_MM(0, 1, n_pos, 3 * d, d, 1.0, 0.0);
    id mm_qk    = Q4V_MK_MM(0, 1, n_pos, n_pos, head_dim, (double)scale, 0.0);
    id mm_pv    = Q4V_MK_MM(0, 0, n_pos, head_dim, n_pos, 1.0, 0.0);
    id mm_out   = Q4V_MK_MM(0, 1, n_pos, d, d, 1.0, 1.0);
    id mm_ff_up = Q4V_MK_MM(0, 1, n_pos, ff, d, 1.0, 0.0);
    id mm_ff_dn = Q4V_MK_MM(0, 1, n_pos, d, ff, 1.0, 1.0);
    id mm_0     = Q4V_MK_MM(0, 1, n_merged, d_merge, d_merge, 1.0, 0.0);
    id mm_2     = Q4V_MK_MM(0, 1, n_merged, pd, d_merge, 1.0, 0.0);
    setUL(mm_qk, s_batchSize, (unsigned long)n_head);
    setUL(mm_pv, s_batchSize, (unsigned long)n_head);

    Q4vMTLSize tg256 = { 256ul, 1ul, 1ul };
    Q4vMslLnArgs ln_args = { (uint32_t)n_pos, (uint32_t)d, eps };
    Q4vMslRopeArgs rope_args = { (uint32_t)n_pos, (uint32_t)n_head, (uint32_t)head_dim };
    Q4vMslSoftmaxArgs sm_args = { (uint32_t)(n_head * n_pos), (uint32_t)n_pos };

    unsigned long off_hidden      = q4v_byte_off(ws, hidden);
    unsigned long off_normed      = q4v_byte_off(ws, normed);
    unsigned long off_act         = q4v_byte_off(ws, act_buf);
    unsigned long off_Q           = q4v_byte_off(ws, Q_pack);
    unsigned long off_K           = q4v_byte_off(ws, K_pack);
    unsigned long off_V           = q4v_byte_off(ws, V_pack);
    unsigned long off_scores      = q4v_byte_off(ws, head_scores);
    unsigned long off_ctx         = q4v_byte_off(ws, head_ctx);
    unsigned long off_attn_concat = q4v_byte_off(ws, attn_concat);
    unsigned long off_rc          = q4v_byte_off(ws, rope_cos);
    unsigned long off_rs          = q4v_byte_off(ws, rope_sin);
    unsigned long off_ws_out      = q4v_byte_off(ws, ws_out);

    id cb = msg0(mc->queue, s_cmdBuf);
    if (!cb) {
        mc->pool_pop(pool);
        if (owns_ws) {
            q4v_objc_release(ws_buf);
            free(ws);
        }
        pthread_mutex_lock(&mc->ws_mu);
        if (!owns_ws) mc->ws_in_use = 0;
        mc->active_encodes--;
        pthread_mutex_unlock(&mc->ws_mu);
        return -1;
    }

    for (int il = 0; il < nl; il++) {
        const Qwen4VisionLayerF32 *L = &enc->layers[il];
        id mat_qkv_w   = Q4V_MK_MAT(mc->weight_buf, q4v_byte_off(wb, L->qkv_w), desc_w_qkv);
        id mat_out_w   = Q4V_MK_MAT(mc->weight_buf, q4v_byte_off(wb, L->out_w), desc_w_out);
        id mat_ff_up_w = Q4V_MK_MAT(mc->weight_buf, q4v_byte_off(wb, L->ffn_up_w), desc_w_ff_up);
        id mat_ff_dn_w = Q4V_MK_MAT(mc->weight_buf, q4v_byte_off(wb, L->ffn_down_w), desc_w_ff_dn);

        /* 1. LayerNorm 1 */
        id ce = msg0(cb, s_compEnc);
        setPso(ce, s_setPso, mc->pso_ln);
        setBuf(ce, s_setBuf, ws_buf, off_hidden, 0ul);
        setBuf(ce, s_setBuf, mc->weight_buf, q4v_byte_off(wb, L->ln1_w), 1ul);
        setBuf(ce, s_setBuf, mc->weight_buf, q4v_byte_off(wb, L->ln1_b), 2ul);
        setBuf(ce, s_setBuf, ws_buf, off_normed, 3ul);
        setBytes(ce, s_setBytes, &ln_args, sizeof ln_args, 4ul);
        Q4vMTLSize g_ln = { (unsigned long)n_pos, 1ul, 1ul };
        dispatchTG(ce, s_dispatch, g_ln, tg256);
        vmsg0(ce, s_endEnc);

        /* 2. QKV GEMM */
        encMM(mm_qkv, s_encMM, cb, mat_normed, mat_qkv_w, mat_qkv_out);

        /* 3. QKV bias + pack Q/K/V + 2D Vision RoPE */
        ce = msg0(cb, s_compEnc);
        Q4vMslBiasArgs b_qkv = { (uint32_t)(n_pos * 3 * d), (uint32_t)(3 * d) };
        setPso(ce, s_setPso, mc->pso_bias);
        setBuf(ce, s_setBuf, ws_buf, off_act, 0ul);
        setBuf(ce, s_setBuf, mc->weight_buf, q4v_byte_off(wb, L->qkv_b), 1ul);
        setBytes(ce, s_setBytes, &b_qkv, sizeof b_qkv, 2ul);
        Q4vMTLSize g_bqkv = { ((unsigned long)b_qkv.total + 255ul) / 256ul, 1ul, 1ul };
        dispatchTG(ce, s_dispatch, g_bqkv, tg256);

        setPso(ce, s_setPso, mc->pso_qkv_rope);
        setBuf(ce, s_setBuf, ws_buf, off_act, 0ul);
        setBuf(ce, s_setBuf, ws_buf, off_rc, 1ul);
        setBuf(ce, s_setBuf, ws_buf, off_rs, 2ul);
        setBuf(ce, s_setBuf, ws_buf, off_Q, 3ul);
        setBuf(ce, s_setBuf, ws_buf, off_K, 4ul);
        setBuf(ce, s_setBuf, ws_buf, off_V, 5ul);
        setBytes(ce, s_setBytes, &rope_args, sizeof rope_args, 6ul);
        unsigned long rope_tot = (unsigned long)n_pos * (unsigned long)n_head * (unsigned long)(head_dim / 2);
        Q4vMTLSize g_rope = { (rope_tot + 255ul) / 256ul, 1ul, 1ul };
        dispatchTG(ce, s_dispatch, g_rope, tg256);
        vmsg0(ce, s_endEnc);

        /* 4. Batched 16-head Q @ K^T * scale */
        encMM(mm_qk, s_encMM, cb, mat_Q, mat_K, mat_scores);

        /* 5. Row-wise Softmax */
        ce = msg0(cb, s_compEnc);
        setPso(ce, s_setPso, mc->pso_softmax);
        setBuf(ce, s_setBuf, ws_buf, off_scores, 0ul);
        setBytes(ce, s_setBytes, &sm_args, sizeof sm_args, 1ul);
        Q4vMTLSize g_sm = { (unsigned long)sm_args.n_rows, 1ul, 1ul };
        dispatchTG(ce, s_dispatch, g_sm, tg256);
        vmsg0(ce, s_endEnc);

        /* 6. Batched 16-head Softmax @ V */
        encMM(mm_pv, s_encMM, cb, mat_scores, mat_V, mat_ctx);

        /* 7. Concat heads -> attn_concat */
        ce = msg0(cb, s_compEnc);
        setPso(ce, s_setPso, mc->pso_concat);
        setBuf(ce, s_setBuf, ws_buf, off_ctx, 0ul);
        setBuf(ce, s_setBuf, ws_buf, off_attn_concat, 1ul);
        setBytes(ce, s_setBytes, &rope_args, sizeof rope_args, 2ul);
        Q4vMTLSize g_cat = { ((unsigned long)n_pos * (unsigned long)d + 255ul) / 256ul, 1ul, 1ul };
        dispatchTG(ce, s_dispatch, g_cat, tg256);
        vmsg0(ce, s_endEnc);

        /* 8. Attn out GEMM + Residual 1 (beta = 1.0 into hidden) */
        encMM(mm_out, s_encMM, cb, mat_attn_concat, mat_out_w, mat_hidden);

        /* 9. Attn out bias + LayerNorm 2 */
        ce = msg0(cb, s_compEnc);
        Q4vMslBiasArgs b_d = { (uint32_t)(n_pos * d), (uint32_t)d };
        setPso(ce, s_setPso, mc->pso_bias);
        setBuf(ce, s_setBuf, ws_buf, off_hidden, 0ul);
        setBuf(ce, s_setBuf, mc->weight_buf, q4v_byte_off(wb, L->out_b), 1ul);
        setBytes(ce, s_setBytes, &b_d, sizeof b_d, 2ul);
        Q4vMTLSize g_bd = { ((unsigned long)b_d.total + 255ul) / 256ul, 1ul, 1ul };
        dispatchTG(ce, s_dispatch, g_bd, tg256);

        setPso(ce, s_setPso, mc->pso_ln);
        setBuf(ce, s_setBuf, ws_buf, off_hidden, 0ul);
        setBuf(ce, s_setBuf, mc->weight_buf, q4v_byte_off(wb, L->ln2_w), 1ul);
        setBuf(ce, s_setBuf, mc->weight_buf, q4v_byte_off(wb, L->ln2_b), 2ul);
        setBuf(ce, s_setBuf, ws_buf, off_normed, 3ul);
        setBytes(ce, s_setBytes, &ln_args, sizeof ln_args, 4ul);
        dispatchTG(ce, s_dispatch, g_ln, tg256);
        vmsg0(ce, s_endEnc);

        /* 10. FFN up GEMM */
        encMM(mm_ff_up, s_encMM, cb, mat_normed, mat_ff_up_w, mat_ff_mid);

        /* 11. FFN up bias + gelu_pytorch_tanh */
        ce = msg0(cb, s_compEnc);
        uint32_t ff_tot = (uint32_t)(n_pos * ff);
        Q4vMslBiasArgs b_ff = { ff_tot, (uint32_t)ff };
        setPso(ce, s_setPso, mc->pso_bias);
        setBuf(ce, s_setBuf, ws_buf, off_act, 0ul);
        setBuf(ce, s_setBuf, mc->weight_buf, q4v_byte_off(wb, L->ffn_up_b), 1ul);
        setBytes(ce, s_setBytes, &b_ff, sizeof b_ff, 2ul);
        Q4vMTLSize g_ff = { ((unsigned long)ff_tot + 255ul) / 256ul, 1ul, 1ul };
        dispatchTG(ce, s_dispatch, g_ff, tg256);

        setPso(ce, s_setPso, mc->pso_gelu);
        setBuf(ce, s_setBuf, ws_buf, off_act, 0ul);
        setBytes(ce, s_setBytes, &ff_tot, sizeof ff_tot, 1ul);
        dispatchTG(ce, s_dispatch, g_ff, tg256);
        vmsg0(ce, s_endEnc);

        /* 12. FFN down GEMM + Residual 2 (beta = 1.0 into hidden) + FFN down bias */
        encMM(mm_ff_dn, s_encMM, cb, mat_ff_mid, mat_ff_dn_w, mat_hidden);

        ce = msg0(cb, s_compEnc);
        setPso(ce, s_setPso, mc->pso_bias);
        setBuf(ce, s_setBuf, ws_buf, off_hidden, 0ul);
        setBuf(ce, s_setBuf, mc->weight_buf, q4v_byte_off(wb, L->ffn_down_b), 1ul);
        setBytes(ce, s_setBytes, &b_d, sizeof b_d, 2ul);
        dispatchTG(ce, s_dispatch, g_bd, tg256);
        vmsg0(ce, s_endEnc);
    }

    /* Post-LayerNorm (`v.post_ln` over [n_pos, d]) + 2x2 spatial merger (`mm.0` -> GELU -> `mm.2`). */
    {
        id ce = msg0(cb, s_compEnc);
        setPso(ce, s_setPso, mc->pso_ln);
        setBuf(ce, s_setBuf, ws_buf, off_hidden, 0ul);
        setBuf(ce, s_setBuf, mc->weight_buf, q4v_byte_off(wb, enc->post_ln_w), 1ul);
        setBuf(ce, s_setBuf, mc->weight_buf, q4v_byte_off(wb, enc->post_ln_b), 2ul);
        setBuf(ce, s_setBuf, ws_buf, off_normed, 3ul);
        setBytes(ce, s_setBytes, &ln_args, sizeof ln_args, 4ul);
        Q4vMTLSize g_ln = { (unsigned long)n_pos, 1ul, 1ul };
        dispatchTG(ce, s_dispatch, g_ln, tg256);
        vmsg0(ce, s_endEnc);

        encMM(mm_0, s_encMM, cb, mat_merge_in, mat_mm0_w, mat_merge_mid);

        ce = msg0(cb, s_compEnc);
        uint32_t m0_tot = (uint32_t)(n_merged * d_merge);
        Q4vMslBiasArgs b_m0 = { m0_tot, (uint32_t)d_merge };
        setPso(ce, s_setPso, mc->pso_bias);
        setBuf(ce, s_setBuf, ws_buf, off_act, 0ul);
        setBuf(ce, s_setBuf, mc->weight_buf, q4v_byte_off(wb, enc->mm_0_b), 1ul);
        setBytes(ce, s_setBytes, &b_m0, sizeof b_m0, 2ul);
        Q4vMTLSize g_m0 = { ((unsigned long)m0_tot + 255ul) / 256ul, 1ul, 1ul };
        dispatchTG(ce, s_dispatch, g_m0, tg256);

        setPso(ce, s_setPso, mc->pso_gelu);
        setBuf(ce, s_setBuf, ws_buf, off_act, 0ul);
        setBytes(ce, s_setBytes, &m0_tot, sizeof m0_tot, 1ul);
        dispatchTG(ce, s_dispatch, g_m0, tg256);
        vmsg0(ce, s_endEnc);

        encMM(mm_2, s_encMM, cb, mat_merge_mid, mat_mm2_w, mat_merge_out);

        ce = msg0(cb, s_compEnc);
        uint32_t m2_tot = (uint32_t)(n_merged * pd);
        Q4vMslBiasArgs b_m2 = { m2_tot, (uint32_t)pd };
        setPso(ce, s_setPso, mc->pso_bias);
        setBuf(ce, s_setBuf, ws_buf, off_ws_out, 0ul);
        setBuf(ce, s_setBuf, mc->weight_buf, q4v_byte_off(wb, enc->mm_2_b), 1ul);
        setBytes(ce, s_setBytes, &b_m2, sizeof b_m2, 2ul);
        Q4vMTLSize g_m2 = { ((unsigned long)m2_tot + 255ul) / 256ul, 1ul, 1ul };
        dispatchTG(ce, s_dispatch, g_m2, tg256);
        vmsg0(ce, s_endEnc);
    }

    #undef Q4V_MK_MAT
    #undef Q4V_MK_MM

    vmsg0(cb, s_commit);
    vmsg0(cb, s_wait);
    unsigned long st = umsg0(cb, s_status);
    mc->pool_pop(pool);

    int ok = (st == 4ul);
    if (ok) {
        memcpy(out_embd, ws_out, (size_t)n_merged * (size_t)pd * sizeof(float));
    }

    if (owns_ws) {
        q4v_objc_release(ws_buf);
        free(ws);
    }
    pthread_mutex_lock(&mc->ws_mu);
    if (!owns_ws) mc->ws_in_use = 0;
    mc->active_encodes--;
    mc->last_use_ms = q4v_now_ms();
    pthread_mutex_unlock(&mc->ws_mu);
    return ok ? QWEN4_VISION_OK : -1;
}
#endif

static int q4v_encode_temporal_pair(const Qwen4VisionEncoder *enc,
                                    const float *frame0_chw,
                                    const float *frame1_chw,
                                    int width,
                                    int height,
                                    float *out_embd) {
#ifdef __APPLE__
    if (enc->backend_ctx) {
        int mrc = q4v_metal_encode_pair(enc, (Q4vMetalCtx *)enc->backend_ctx,
                                        frame0_chw, frame1_chw, width, height, out_embd);
        if (mrc == QWEN4_VISION_OK) return QWEN4_VISION_OK;
    }
#endif
    const int d        = (int)enc->hp.embedding_length;
    const int ff       = (int)enc->hp.feed_forward_length;
    const int n_head   = (int)enc->hp.head_count;
    const int head_dim = (int)enc->head_dim;
    const int ps       = (int)enc->hp.patch_size;
    const int nl       = (int)enc->hp.block_count;
    const int pd       = (int)enc->hp.projection_dim;
    const int grid_w   = width / ps;
    const int grid_h   = height / ps;
    const int n_pos    = grid_w * grid_h;
    const int n_merged = n_pos / 4;
    const int patch_in = 3 * ps * ps;
    const int d_merge  = 4 * d;
    const float eps    = enc->hp.ln_eps;
    const float scale  = 1.0f / sqrtf((float)head_dim);

    size_t max_act = (size_t)n_pos * (size_t)(ff > 3 * d ? ff : 3 * d);
    if ((size_t)n_merged * (size_t)d_merge > max_act) max_act = (size_t)n_merged * (size_t)d_merge;

    size_t ws_floats =
        (size_t)n_pos * (size_t)patch_in +      /* patch_cols */
        (size_t)n_pos * (size_t)d +             /* hidden */
        (size_t)n_pos * (size_t)d +             /* normed */
        max_act +                               /* qkv / ffn_mid / mm_mid */
        3u * (size_t)n_pos * (size_t)d +        /* Q_pack, K_pack, V_pack */
        (size_t)n_head * (size_t)n_pos * (size_t)n_pos + /* head_scores */
        (size_t)n_head * (size_t)n_pos * (size_t)head_dim + /* head_ctx */
        (size_t)n_pos * (size_t)d +             /* attn_concat */
        2u * (size_t)n_pos * (size_t)(head_dim / 2); /* rope_cos, rope_sin */

    float *ws = (float *)q4v_aligned_calloc_f32(ws_floats, NULL);
    if (!ws) return QWEN4_VISION_IO;

    float *cur = ws;
    float *patch_cols  = cur; cur += (size_t)n_pos * (size_t)patch_in;
    float *hidden      = cur; cur += (size_t)n_pos * (size_t)d;
    float *normed      = cur; cur += (size_t)n_pos * (size_t)d;
    float *act_buf     = cur; cur += max_act;
    float *Q_pack      = cur; cur += (size_t)n_pos * (size_t)d;
    float *K_pack      = cur; cur += (size_t)n_pos * (size_t)d;
    float *V_pack      = cur; cur += (size_t)n_pos * (size_t)d;
    float *head_scores = cur; cur += (size_t)n_head * (size_t)n_pos * (size_t)n_pos;
    float *head_ctx    = cur; cur += (size_t)n_head * (size_t)n_pos * (size_t)head_dim;
    float *attn_concat = cur; cur += (size_t)n_pos * (size_t)d;
    float *rope_cos    = cur; cur += (size_t)n_pos * (size_t)(head_dim / 2);
    float *rope_sin    = cur;

    /* 1. Temporal Conv3D(kt=2) patch projection in 2x2 spatial-merge order + bilinear pos_embed. */
    q4v_unfold_patches_merged_order(frame0_chw, width, height, ps, patch_cols);
    if (frame0_chw == frame1_chw || enc->temporal_patch_size == 1) {
        const float *pw = (enc->temporal_patch_size > 1) ? enc->patch_w_sum : enc->patch_w0;
        q4v_sgemm_nt(n_pos, d, patch_in, 1.0f, patch_cols, patch_in, pw, patch_in, 0.0f, hidden, d);
    } else {
        q4v_sgemm_nt(n_pos, d, patch_in, 1.0f, patch_cols, patch_in, enc->patch_w0, patch_in, 0.0f, hidden, d);
        q4v_unfold_patches_merged_order(frame1_chw, width, height, ps, patch_cols);
        q4v_sgemm_nt(n_pos, d, patch_in, 1.0f, patch_cols, patch_in, enc->patch_w1, patch_in, 1.0f, hidden, d);
    }
    q4v_add_patch_bias_and_pos_embd(enc, grid_w, grid_h, hidden);

    /* 2. Precompute 2D axial Vision RoPE cos/sin once for all 27 ViT blocks. */
    q4v_precompute_vision_rope(grid_w, grid_h, head_dim, enc->rope_freq_base, rope_cos, rope_sin);

    /* 3. 27 ViT blocks. */
    for (int il = 0; il < nl; il++) {
        const Qwen4VisionLayerF32 *L = &enc->layers[il];

        q4v_layernorm_rows(hidden, n_pos, d, eps, L->ln1_w, L->ln1_b, normed);
        q4v_sgemm_nt(n_pos, 3 * d, d, 1.0f, normed, d, L->qkv_w, d, 0.0f, act_buf, 3 * d);
        q4v_add_bias_rows(act_buf, n_pos, 3 * d, L->qkv_b);

        q4v_pack_qkv_and_apply_rope(act_buf, n_pos, n_head, head_dim,
                                    rope_cos, rope_sin, Q_pack, K_pack, V_pack);

#ifdef __APPLE__
        if (n_pos >= 64) {
            dispatch_apply((size_t)n_head, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t h) {
                const float *Qh = Q_pack + h * (size_t)n_pos * (size_t)head_dim;
                const float *Kh = K_pack + h * (size_t)n_pos * (size_t)head_dim;
                const float *Vh = V_pack + h * (size_t)n_pos * (size_t)head_dim;
                float *Sh = head_scores + h * (size_t)n_pos * (size_t)n_pos;
                float *Ch = head_ctx + h * (size_t)n_pos * (size_t)head_dim;
                q4v_sgemm_nt(n_pos, n_pos, head_dim, scale, Qh, head_dim, Kh, head_dim, 0.0f, Sh, n_pos);
                q4v_softmax_rows_inplace(Sh, n_pos, n_pos);
                q4v_sgemm_nn(n_pos, head_dim, n_pos, 1.0f, Sh, n_pos, Vh, head_dim, 0.0f, Ch, head_dim);
            });
        } else
#endif
        {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n_pos >= 64)
#endif
            for (int h = 0; h < n_head; h++) {
                const float *Qh = Q_pack + (size_t)h * (size_t)n_pos * (size_t)head_dim;
                const float *Kh = K_pack + (size_t)h * (size_t)n_pos * (size_t)head_dim;
                const float *Vh = V_pack + (size_t)h * (size_t)n_pos * (size_t)head_dim;
                float *Sh = head_scores + (size_t)h * (size_t)n_pos * (size_t)n_pos;
                float *Ch = head_ctx + (size_t)h * (size_t)n_pos * (size_t)head_dim;
                q4v_sgemm_nt(n_pos, n_pos, head_dim, scale, Qh, head_dim, Kh, head_dim, 0.0f, Sh, n_pos);
                q4v_softmax_rows_inplace(Sh, n_pos, n_pos);
                q4v_sgemm_nn(n_pos, head_dim, n_pos, 1.0f, Sh, n_pos, Vh, head_dim, 0.0f, Ch, head_dim);
            }
        }

        for (int h = 0; h < n_head; h++) {
            const float *Ch = head_ctx + (size_t)h * (size_t)n_pos * (size_t)head_dim;
            for (int p = 0; p < n_pos; p++) {
                memcpy(attn_concat + (size_t)p * (size_t)d + (size_t)(h * head_dim),
                       Ch + (size_t)p * (size_t)head_dim,
                       (size_t)head_dim * sizeof(float));
            }
        }

        /* Residual 1: hidden += attn_concat @ out_w^T + out_b */
        q4v_sgemm_nt(n_pos, d, d, 1.0f, attn_concat, d, L->out_w, d, 1.0f, hidden, d);
        q4v_add_bias_rows(hidden, n_pos, d, L->out_b);

        /* FFN + Residual 2 */
        q4v_layernorm_rows(hidden, n_pos, d, eps, L->ln2_w, L->ln2_b, normed);
        q4v_sgemm_nt(n_pos, ff, d, 1.0f, normed, d, L->ffn_up_w, d, 0.0f, act_buf, ff);
        q4v_add_bias_rows(act_buf, n_pos, ff, L->ffn_up_b);
        q4v_gelu_tanh_inplace(act_buf, (size_t)n_pos * (size_t)ff);
        q4v_sgemm_nt(n_pos, d, ff, 1.0f, act_buf, ff, L->ffn_down_w, ff, 1.0f, hidden, d);
        q4v_add_bias_rows(hidden, n_pos, d, L->ffn_down_b);
    }

    /* 4. Post-LayerNorm (`v.post_ln` over [n_pos, d]) + 2x2 `qwen3vl_merger` ([n_merged, 4*d] -> [n_merged, pd]). */
    q4v_layernorm_rows(hidden, n_pos, d, eps, enc->post_ln_w, enc->post_ln_b, normed);
    q4v_sgemm_nt(n_merged, d_merge, d_merge, 1.0f, normed, d_merge, enc->mm_0_w, d_merge, 0.0f, act_buf, d_merge);
    q4v_add_bias_rows(act_buf, n_merged, d_merge, enc->mm_0_b);
    q4v_gelu_tanh_inplace(act_buf, (size_t)n_merged * (size_t)d_merge);
    q4v_sgemm_nt(n_merged, pd, d_merge, 1.0f, act_buf, d_merge, enc->mm_2_w, d_merge, 0.0f, out_embd, pd);
    q4v_add_bias_rows(out_embd, n_merged, pd, enc->mm_2_b);

    free(ws);
    return QWEN4_VISION_OK;
}

int qwen4_vision_encode_planar_f32(const Qwen4VisionEncoder *enc,
                                   const float *frames_chw,
                                   int n_frames,
                                   int width,
                                   int height,
                                   float *out_embd,
                                   int64_t *out_n_vis_tokens,
                                   char *err,
                                   size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (out_n_vis_tokens) *out_n_vis_tokens = 0;
    if (!enc || !enc->weight_arena) {
        q4v_set_err(err, err_bytes, "uninitialized Qwen4VisionEncoder");
        return QWEN4_VISION_BAD_MMPROJ;
    }
    if (!frames_chw || !out_embd || n_frames < 1 || n_frames > (int)Q4V_MAX_FRAMES ||
        width < 1 || height < 1) {
        q4v_set_err(err, err_bytes, "invalid arguments to qwen4_vision_encode_planar_f32");
        return QWEN4_VISION_BAD_DIMS;
    }

    int64_t factor = enc->hp.patch_size * enc->hp.spatial_merge_size;
    if ((width % factor) != 0 || (height % factor) != 0) {
        q4v_set_err(err, err_bytes, "planar frame size %dx%d is not a multiple of %lld",
                    width, height, (long long)factor);
        return QWEN4_VISION_BAD_DIMS;
    }

    int tp = (int)enc->temporal_patch_size;
    int padded_frames = ((n_frames + tp - 1) / tp) * tp;
    int grid_t = padded_frames / tp;
    int merged_per_t = (width / (int)factor) * (height / (int)factor);
    int64_t total_vis_tokens = (int64_t)grid_t * (int64_t)merged_per_t;
    size_t frame_floats = 3u * (size_t)width * (size_t)height;
    size_t embd_per_t = (size_t)merged_per_t * (size_t)enc->hp.projection_dim;

    for (int t = 0; t < grid_t; t++) {
        int i0 = t * tp;
        int i1 = (tp > 1) ? (t * tp + 1) : i0;
        if (i0 >= n_frames) i0 = n_frames - 1;
        if (i1 >= n_frames) i1 = n_frames - 1;
        const float *f0 = frames_chw + (size_t)i0 * frame_floats;
        const float *f1 = frames_chw + (size_t)i1 * frame_floats;
        int rc = q4v_encode_temporal_pair(enc, f0, f1, width, height, out_embd + (size_t)t * embd_per_t);
        if (rc != QWEN4_VISION_OK) {
            q4v_set_err(err, err_bytes, "vision forward failed at temporal slice %d", t);
            return rc;
        }
    }

    if (out_n_vis_tokens) *out_n_vis_tokens = total_vis_tokens;
#if defined(_MSC_VER)
    g_q4v_encode_count++;
#else
    __atomic_fetch_add(&g_q4v_encode_count, 1ULL, __ATOMIC_RELAXED);
#endif
    return QWEN4_VISION_OK;
}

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
                                  size_t err_bytes) {
    if (err && err_bytes > 0) err[0] = '\0';
    if (out_embd) *out_embd = NULL;
    if (out_grid) memset(out_grid, 0, sizeof *out_grid);
    if (!enc || !enc->weight_arena) {
        q4v_set_err(err, err_bytes, "uninitialized Qwen4VisionEncoder");
        return QWEN4_VISION_BAD_MMPROJ;
    }
    if (!frames_rgb || !out_embd || n_frames < 1 || n_frames > (int)Q4V_MAX_FRAMES) {
        q4v_set_err(err, err_bytes, "invalid arguments to qwen4_vision_encode_video_rgb");
        return QWEN4_VISION_BAD_DIMS;
    }
    for (int f = 0; f < n_frames; f++) {
        if (!frames_rgb[f]) return QWEN4_VISION_BAD_DIMS;
    }

    int64_t min_px = (min_pixels > 0) ? min_pixels :
                     (n_frames > 1 ? QWEN4_VIS_VIDEO_MIN_PIXELS : QWEN4_VIS_IMAGE_MIN_PIXELS);
    int64_t max_px = (max_pixels > 0) ? max_pixels :
                     (n_frames > 1 ? QWEN4_VIS_VIDEO_MAX_PIXELS : QWEN4_VIS_IMAGE_MAX_PIXELS);

    Qwen4VisionGrid grid;
    int rc = qwen4_vision_smart_resize(height, width, n_frames,
                                       enc->hp.patch_size, enc->temporal_patch_size, enc->hp.spatial_merge_size,
                                       min_px, max_px, &grid);
    if (rc != QWEN4_VISION_OK) {
        q4v_set_err(err, err_bytes, "smart_resize refused %dx%d x %d frames (%s)",
                    width, height, n_frames, qwen4_vision_code_name((Qwen4VisionCode)rc));
        return rc;
    }

    int rw = (int)grid.resized_width;
    int rh = (int)grid.resized_height;
    size_t frame_floats = 3u * (size_t)rw * (size_t)rh;
    float *planar = (float *)malloc((size_t)n_frames * frame_floats * sizeof(float));
    uint8_t *resized_u8 = (uint8_t *)malloc((size_t)rw * (size_t)rh * 3u);
    if (!planar || !resized_u8) {
        free(planar);
        free(resized_u8);
        return QWEN4_VISION_IO;
    }

    for (int f = 0; f < n_frames; f++) {
        rc = qwen4_vision_resize_bicubic_rgb(frames_rgb[f], width, height, rw, rh, resized_u8);
        if (rc != QWEN4_VISION_OK) {
            free(planar);
            free(resized_u8);
            return rc;
        }
        qwen4_vision_normalize_planar_f32(resized_u8, rw, rh,
                                          enc->hp.image_mean, enc->hp.image_std,
                                          planar + (size_t)f * frame_floats);
    }
    free(resized_u8);

    size_t embd_floats = (size_t)grid.n_vis_tokens * (size_t)enc->hp.projection_dim;
    float *embd = (float *)malloc(embd_floats * sizeof(float));
    if (!embd) {
        free(planar);
        return QWEN4_VISION_IO;
    }

    int64_t n_vis = 0;
    rc = qwen4_vision_encode_planar_f32(enc, planar, n_frames, rw, rh, embd, &n_vis, err, err_bytes);
    free(planar);
    if (rc != QWEN4_VISION_OK) {
        free(embd);
        return rc;
    }

    *out_embd = embd;
    if (out_grid) *out_grid = grid;
    return QWEN4_VISION_OK;
}

int qwen4_vision_encode_rgb(const Qwen4VisionEncoder *enc,
                            const uint8_t *rgb,
                            int width,
                            int height,
                            int64_t min_pixels,
                            int64_t max_pixels,
                            float **out_embd,
                            Qwen4VisionGrid *out_grid,
                            char *err,
                            size_t err_bytes) {
    const uint8_t *frames[1] = { rgb };
    return qwen4_vision_encode_video_rgb(enc, frames, 1, width, height,
                                         min_pixels, max_pixels, out_embd, out_grid, err, err_bytes);
}

int qwen4_vision_encode_image(const Qwen4VisionEncoder *enc,
                              const char *path_or_data_url,
                              int64_t min_pixels,
                              int64_t max_pixels,
                              float **out_embd,
                              Qwen4VisionGrid *out_grid,
                              char *err,
                              size_t err_bytes) {
    Qwen4ImageRGB img;
    int rc = qwen4_vision_load_image(path_or_data_url, &img, err, err_bytes);
    if (rc != QWEN4_VISION_OK) return rc;
    rc = qwen4_vision_encode_rgb(enc, img.rgb, img.width, img.height,
                                 min_pixels, max_pixels, out_embd, out_grid, err, err_bytes);
    qwen4_image_free(&img);
    return rc;
}

/* ---- Dedicated EPD (`Encoder -> Prefill -> Decode`) Worker Queue (#1199) ---- */

#ifndef _WIN32
typedef struct Q4vEncodeJob {
    struct Q4vEncodeJob *next;
    const uint8_t       *rgb;
    int                  width;
    int                  height;
    int64_t              min_pixels;
    int64_t              max_pixels;
    float              **out_embd;
    Qwen4VisionGrid     *out_grid;
    char                *err;
    size_t               err_bytes;
    int                  rc;
    int                  done;
    pthread_cond_t       done_cv;
} Q4vEncodeJob;

struct Qwen4VisionWorker {
    const Qwen4VisionEncoder *enc;
    pthread_t                 thread;
    pthread_mutex_t           mu;
    pthread_cond_t            cv;
    Q4vEncodeJob             *head;
    Q4vEncodeJob             *tail;
    int                       stop;
};

static void *q4v_worker_loop(void *arg) {
    Qwen4VisionWorker *wk = (Qwen4VisionWorker *)arg;
    for (;;) {
        pthread_mutex_lock(&wk->mu);
        while (!wk->stop && !wk->head) {
            pthread_cond_wait(&wk->cv, &wk->mu);
        }
        if (wk->stop && !wk->head) {
            pthread_mutex_unlock(&wk->mu);
            break;
        }
        Q4vEncodeJob *job = wk->head;
        wk->head = job->next;
        if (!wk->head) wk->tail = NULL;
        pthread_mutex_unlock(&wk->mu);

        int rc = qwen4_vision_encode_rgb(wk->enc, job->rgb, job->width, job->height,
                                         job->min_pixels, job->max_pixels,
                                         job->out_embd, job->out_grid,
                                         job->err, job->err_bytes);

        pthread_mutex_lock(&wk->mu);
        job->rc = rc;
        job->done = 1;
        pthread_cond_signal(&job->done_cv);
        pthread_mutex_unlock(&wk->mu);
    }
    return NULL;
}

Qwen4VisionWorker *qwen4_vision_worker_create(const Qwen4VisionEncoder *enc) {
    if (!enc || !enc->weight_arena) return NULL;
    Qwen4VisionWorker *wk = (Qwen4VisionWorker *)calloc(1, sizeof(*wk));
    if (!wk) return NULL;
    wk->enc = enc;
    pthread_mutex_init(&wk->mu, NULL);
    pthread_cond_init(&wk->cv, NULL);
    if (pthread_create(&wk->thread, NULL, q4v_worker_loop, wk) != 0) {
        pthread_cond_destroy(&wk->cv);
        pthread_mutex_destroy(&wk->mu);
        free(wk);
        return NULL;
    }
    return wk;
}

void qwen4_vision_worker_destroy(Qwen4VisionWorker *wk) {
    if (!wk) return;
    pthread_mutex_lock(&wk->mu);
    wk->stop = 1;
    pthread_cond_broadcast(&wk->cv);
    pthread_mutex_unlock(&wk->mu);
    pthread_join(wk->thread, NULL);
    pthread_cond_destroy(&wk->cv);
    pthread_mutex_destroy(&wk->mu);
    free(wk);
}

int qwen4_vision_worker_encode_rgb(Qwen4VisionWorker *wk,
                                   const uint8_t *rgb,
                                   int width,
                                   int height,
                                   int64_t min_pixels,
                                   int64_t max_pixels,
                                   float **out_embd,
                                   Qwen4VisionGrid *out_grid,
                                   char *err,
                                   size_t err_bytes) {
    if (!wk) {
        return qwen4_vision_encode_rgb(NULL, rgb, width, height,
                                       min_pixels, max_pixels, out_embd, out_grid, err, err_bytes);
    }
    Q4vEncodeJob job;
    memset(&job, 0, sizeof(job));
    job.rgb = rgb;
    job.width = width;
    job.height = height;
    job.min_pixels = min_pixels;
    job.max_pixels = max_pixels;
    job.out_embd = out_embd;
    job.out_grid = out_grid;
    job.err = err;
    job.err_bytes = err_bytes;
    pthread_cond_init(&job.done_cv, NULL);

    pthread_mutex_lock(&wk->mu);
    if (wk->tail) wk->tail->next = &job;
    else wk->head = &job;
    wk->tail = &job;
    pthread_cond_signal(&wk->cv);
    while (!job.done) {
        pthread_cond_wait(&job.done_cv, &wk->mu);
    }
    pthread_mutex_unlock(&wk->mu);

    pthread_cond_destroy(&job.done_cv);
    return job.rc;
}
#else
struct Qwen4VisionWorker { const Qwen4VisionEncoder *enc; };
Qwen4VisionWorker *qwen4_vision_worker_create(const Qwen4VisionEncoder *enc) {
    if (!enc) return NULL;
    Qwen4VisionWorker *wk = (Qwen4VisionWorker *)calloc(1, sizeof(*wk));
    if (wk) wk->enc = enc;
    return wk;
}
void qwen4_vision_worker_destroy(Qwen4VisionWorker *wk) { free(wk); }
int qwen4_vision_worker_encode_rgb(Qwen4VisionWorker *wk, const uint8_t *rgb, int width, int height,
                                   int64_t min_pixels, int64_t max_pixels, float **out_embd,
                                   Qwen4VisionGrid *out_grid, char *err, size_t err_bytes) {
    return qwen4_vision_encode_rgb(wk ? wk->enc : NULL, rgb, width, height,
                                   min_pixels, max_pixels, out_embd, out_grid, err, err_bytes);
}
#endif

/* ---- OO-19: Bounded Server-Side VLM Spatial Tile Patch Embedding Cache ---- */

#define Q4V_TILE_CACHE_SLOTS 2048

typedef struct {
    uint8_t  valid;
    uint8_t  key32[32];
    uint8_t  mmproj_sha256[32];
    uint64_t salt_id;
    int32_t  toks_per_tile;
    int32_t  proj_dim;
    size_t   byte_size;
    uint64_t last_tick;
    float   *embd;
} Q4vTileEntry;

struct Qwen4VlmTileCache {
#ifndef _WIN32
    pthread_mutex_t mu;
#endif
    size_t          max_bytes;
    size_t          used_bytes;
    uint64_t        tick;
    uint64_t        hits;
    uint64_t        misses;
    Q4vTileEntry    entries[Q4V_TILE_CACHE_SLOTS];
};

static void q4v_secure_zero(void *ptr, size_t len) {
    if (!ptr || len == 0) return;
    volatile unsigned char *p = (volatile unsigned char *)ptr;
    while (len--) *p++ = 0;
}

static inline void q4v_tc_lock(Qwen4VlmTileCache *tc) {
#ifndef _WIN32
    if (tc) pthread_mutex_lock(&tc->mu);
#else
    (void)tc;
#endif
}

static inline void q4v_tc_unlock(Qwen4VlmTileCache *tc) {
#ifndef _WIN32
    if (tc) pthread_mutex_unlock(&tc->mu);
#else
    (void)tc;
#endif
}

Qwen4VlmTileCache *qwen4_vlm_tile_cache_create(size_t max_bytes) {
    if (max_bytes == 0) return NULL;
    Qwen4VlmTileCache *tc = (Qwen4VlmTileCache *)calloc(1, sizeof(*tc));
    if (!tc) return NULL;
#ifndef _WIN32
    pthread_mutex_init(&tc->mu, NULL);
#endif
    tc->max_bytes = max_bytes;
    return tc;
}

void qwen4_vlm_tile_cache_destroy(Qwen4VlmTileCache *tc, int zdr_zeroize) {
    if (!tc) return;
    for (int i = 0; i < Q4V_TILE_CACHE_SLOTS; i++) {
        if (tc->entries[i].embd) {
            if (zdr_zeroize && tc->entries[i].byte_size > 0) {
                q4v_secure_zero(tc->entries[i].embd, tc->entries[i].byte_size);
            }
            free(tc->entries[i].embd);
            tc->entries[i].embd = NULL;
        }
    }
    if (zdr_zeroize) q4v_secure_zero(tc->entries, sizeof(tc->entries));
#ifndef _WIN32
    pthread_mutex_destroy(&tc->mu);
#endif
    free(tc);
}

void qwen4_vlm_tile_cache_stats(const Qwen4VlmTileCache *tc,
                                uint64_t *out_hits,
                                uint64_t *out_misses,
                                size_t *out_used_bytes) {
    if (!tc) {
        if (out_hits)       *out_hits       = 0;
        if (out_misses)     *out_misses     = 0;
        if (out_used_bytes) *out_used_bytes = 0;
        return;
    }
    Qwen4VlmTileCache *mtc = (Qwen4VlmTileCache *)tc;
    q4v_tc_lock(mtc);
    if (out_hits)       *out_hits       = mtc->hits;
    if (out_misses)     *out_misses     = mtc->misses;
    if (out_used_bytes) *out_used_bytes = mtc->used_bytes;
    q4v_tc_unlock(mtc);
}

static int q4v_tc_lookup(Qwen4VlmTileCache *tc,
                         const uint8_t mmproj_sha[32],
                         uint64_t salt_id,
                         const uint8_t key32[32],
                         int32_t toks_per_tile,
                         int32_t proj_dim,
                         float *dst_out) {
    if (!tc || tc->max_bytes == 0) return 0;
    size_t want_b = (size_t)toks_per_tile * (size_t)proj_dim * sizeof(float);
    q4v_tc_lock(tc);
    for (int i = 0; i < Q4V_TILE_CACHE_SLOTS; i++) {
        Q4vTileEntry *e = &tc->entries[i];
        if (!e->valid || !e->embd) continue;
        if (e->salt_id == salt_id &&
            e->toks_per_tile == toks_per_tile &&
            e->proj_dim == proj_dim &&
            e->byte_size == want_b &&
            memcmp(e->key32, key32, 32u) == 0 &&
            memcmp(e->mmproj_sha256, mmproj_sha, 32u) == 0) {
            e->last_tick = ++tc->tick;
            tc->hits++;
            memcpy(dst_out, e->embd, want_b);
            q4v_tc_unlock(tc);
            return 1;
        }
    }
    tc->misses++;
    q4v_tc_unlock(tc);
    return 0;
}

static void q4v_tc_insert(Qwen4VlmTileCache *tc,
                          const uint8_t mmproj_sha[32],
                          uint64_t salt_id,
                          const uint8_t key32[32],
                          int32_t toks_per_tile,
                          int32_t proj_dim,
                          const float *src_embd,
                          int zdr_zeroize) {
    if (!tc || !src_embd) return;
    size_t want_b = (size_t)toks_per_tile * (size_t)proj_dim * sizeof(float);
    if (want_b == 0 || want_b > tc->max_bytes) return;

    float *copy_e = (float *)malloc(want_b);
    if (!copy_e) return;
    memcpy(copy_e, src_embd, want_b);

    q4v_tc_lock(tc);
    /* Update existing entry if key already resides in cache */
    for (int i = 0; i < Q4V_TILE_CACHE_SLOTS; i++) {
        Q4vTileEntry *e = &tc->entries[i];
        if (e->valid && e->salt_id == salt_id &&
            memcmp(e->key32, key32, 32u) == 0 &&
            memcmp(e->mmproj_sha256, mmproj_sha, 32u) == 0) {
            if (tc->used_bytes >= e->byte_size) tc->used_bytes -= e->byte_size;
            if (zdr_zeroize && e->embd && e->byte_size > 0) q4v_secure_zero(e->embd, e->byte_size);
            free(e->embd);
            e->embd = copy_e;
            e->toks_per_tile = toks_per_tile;
            e->proj_dim = proj_dim;
            e->byte_size = want_b;
            e->last_tick = ++tc->tick;
            tc->used_bytes += want_b;
            q4v_tc_unlock(tc);
            return;
        }
    }
    /* Evict LRU entries until byte budget + 1 free slot are available */
    for (;;) {
        int free_idx = -1;
        int lru_idx  = -1;
        uint64_t lru_tick = UINT64_MAX;
        for (int i = 0; i < Q4V_TILE_CACHE_SLOTS; i++) {
            if (!tc->entries[i].valid) {
                if (free_idx < 0) free_idx = i;
            } else if (tc->entries[i].last_tick < lru_tick) {
                lru_tick = tc->entries[i].last_tick;
                lru_idx  = i;
            }
        }
        if (free_idx >= 0 && tc->used_bytes + want_b <= tc->max_bytes) {
            Q4vTileEntry *dst = &tc->entries[free_idx];
            dst->valid         = 1;
            memcpy(dst->key32, key32, 32u);
            memcpy(dst->mmproj_sha256, mmproj_sha, 32u);
            dst->salt_id       = salt_id;
            dst->toks_per_tile = toks_per_tile;
            dst->proj_dim      = proj_dim;
            dst->byte_size     = want_b;
            dst->last_tick     = ++tc->tick;
            dst->embd          = copy_e;
            tc->used_bytes    += want_b;
            q4v_tc_unlock(tc);
            return;
        }
        if (lru_idx < 0) break;
        Q4vTileEntry *ev = &tc->entries[lru_idx];
        if (tc->used_bytes >= ev->byte_size) tc->used_bytes -= ev->byte_size;
        if (zdr_zeroize && ev->embd && ev->byte_size > 0) q4v_secure_zero(ev->embd, ev->byte_size);
        free(ev->embd);
        memset(ev, 0, sizeof(*ev));
    }
    q4v_tc_unlock(tc);
    free(copy_e);
}

int qwen4_vision_encode_rgb_tiled(const Qwen4VisionEncoder *enc,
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
                                  size_t err_bytes) {
    if (out_embd)        *out_embd        = NULL;
    if (out_tile_hits)   *out_tile_hits   = 0;
    if (out_tile_misses) *out_tile_misses = 0;
    if (!enc || !spec || !rgb || width <= 0 || height <= 0 || !out_embd || !out_grid ||
        spec->n_tiles <= 0 || spec->n_tiles > QWEN4_VLM_MAX_TILES || !spec->tile_keys32) {
        q4v_set_err(err, err_bytes, "invalid arguments to qwen4_vision_encode_rgb_tiled");
        return QWEN4_VISION_BAD_DIMS;
    }

    const int tile_px = (spec->tile_px > 0) ? spec->tile_px : 40;
    const int tiles_x = (width  + tile_px - 1) / tile_px;
    const int tiles_y = (height + tile_px - 1) / tile_px;
    if (tiles_x <= 0 || tiles_y <= 0 || tiles_x * tiles_y != spec->n_tiles) {
        q4v_set_err(err, err_bytes,
                    "psionic_vlm_tile_cache tile_keys_hex count (%d) != spatial grid (%dx%d=%d at tile_px=%d)",
                    spec->n_tiles, tiles_x, tiles_y, tiles_x * tiles_y, tile_px);
        return QWEN4_VISION_GRID_MISMATCH;
    }

    const int cell_px = (int)(enc->hp.patch_size * enc->hp.spatial_merge_size);
    if (cell_px <= 0) {
        q4v_set_err(err, err_bytes, "invalid vision encoder patch/merge parameters");
        return QWEN4_VISION_BAD_MMPROJ;
    }
    int tile_rw = ((tile_px + cell_px / 2) / cell_px) * cell_px;
    if (tile_rw < cell_px) tile_rw = cell_px;
    const int tmw = tile_rw / cell_px;
    const int tmh = tile_rw / cell_px;
    const int toks_per_tile = tmw * tmh;
    const int proj_dim = (int)enc->hp.projection_dim;

    Qwen4VisionGrid grid;
    memset(&grid, 0, sizeof(grid));
    grid.resized_height = (int64_t)tiles_y * tile_rw;
    grid.resized_width  = (int64_t)tiles_x * tile_rw;
    grid.padded_frames  = enc->temporal_patch_size > 0 ? enc->temporal_patch_size : 2;
    grid.grid_t         = 1;
    grid.merged_h       = (int64_t)tiles_y * tmh;
    grid.merged_w       = (int64_t)tiles_x * tmw;
    grid.grid_h         = grid.merged_h * enc->hp.spatial_merge_size;
    grid.grid_w         = grid.merged_w * enc->hp.spatial_merge_size;
    grid.n_patches      = grid.grid_t * grid.grid_h * grid.grid_w;
    grid.n_vis_tokens   = grid.merged_h * grid.merged_w;

    float *full_embd = (float *)malloc((size_t)grid.n_vis_tokens * (size_t)proj_dim * sizeof(float));
    float *tile_buf  = (float *)malloc((size_t)toks_per_tile * (size_t)proj_dim * sizeof(float));
    uint8_t *crop    = (uint8_t *)malloc((size_t)tile_px * (size_t)tile_px * 3u);
    if (!full_embd || !tile_buf || !crop) {
        free(full_embd); free(tile_buf); free(crop);
        q4v_set_err(err, err_bytes, "out of host memory in qwen4_vision_encode_rgb_tiled");
        return QWEN4_VISION_IO;
    }

    int hits = 0, misses = 0;
    const int64_t fixed_px = (int64_t)tile_rw * (int64_t)tile_rw;

    for (int ti = 0; ti < spec->n_tiles; ti++) {
        const int ty = ti / tiles_x;
        const int tx = ti % tiles_x;
        const uint8_t *tkey = spec->tile_keys32 + (size_t)ti * 32u;
        const int is_dirty  = (spec->has_dirty_list && spec->dirty_mask) ? (spec->dirty_mask[ti] != 0) : 0;

        int got_cached = 0;
        if (!is_dirty && !spec->zdr_mode && tc) {
            got_cached = q4v_tc_lookup(tc, enc->mmproj_sha256, spec->salt_id, tkey,
                                       toks_per_tile, proj_dim, tile_buf);
        }
        if (got_cached) {
            hits++;
        } else {
            misses++;
            const int x0 = tx * tile_px;
            const int y0 = ty * tile_px;
            for (int py = 0; py < tile_px; py++) {
                int sy = y0 + py;
                if (sy >= height) sy = height - 1;
                for (int px = 0; px < tile_px; px++) {
                    int sx = x0 + px;
                    if (sx >= width) sx = width - 1;
                    const uint8_t *sp = rgb + ((size_t)sy * (size_t)width + (size_t)sx) * 3u;
                    uint8_t *dp       = crop + ((size_t)py * (size_t)tile_px + (size_t)px) * 3u;
                    dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
                }
            }
            float *enc_tile = NULL;
            Qwen4VisionGrid tgrid;
            int rc = opt_worker
                   ? qwen4_vision_worker_encode_rgb(opt_worker, crop, tile_px, tile_px, fixed_px, fixed_px,
                                                    &enc_tile, &tgrid, err, err_bytes)
                   : qwen4_vision_encode_rgb(enc, crop, tile_px, tile_px, fixed_px, fixed_px,
                                             &enc_tile, &tgrid, err, err_bytes);
            if (rc != QWEN4_VISION_OK || !enc_tile || tgrid.n_vis_tokens != toks_per_tile) {
                free(enc_tile); free(full_embd); free(tile_buf); free(crop);
                if (rc == QWEN4_VISION_OK) {
                    q4v_set_err(err, err_bytes, "unexpected tile token count %lld != %d",
                                (long long)tgrid.n_vis_tokens, toks_per_tile);
                    rc = QWEN4_VISION_GRID_MISMATCH;
                }
                return rc;
            }
            memcpy(tile_buf, enc_tile, (size_t)toks_per_tile * (size_t)proj_dim * sizeof(float));
            free(enc_tile);
            if (!spec->zdr_mode && tc) {
                q4v_tc_insert(tc, enc->mmproj_sha256, spec->salt_id, tkey,
                              toks_per_tile, proj_dim, tile_buf, spec->zdr_mode);
            }
        }

        /* Scatter tile's tmh x tmw merged tokens into row-major [merged_h, merged_w, proj_dim] */
        for (int r = 0; r < tmh; r++) {
            float *dst_row = full_embd + (((size_t)(ty * tmh + r) * (size_t)grid.merged_w + (size_t)(tx * tmw)) * (size_t)proj_dim);
            const float *src_row = tile_buf + ((size_t)(r * tmw) * (size_t)proj_dim);
            memcpy(dst_row, src_row, (size_t)tmw * (size_t)proj_dim * sizeof(float));
        }
    }

    free(tile_buf);
    free(crop);
    *out_embd = full_embd;
    *out_grid = grid;
    if (out_tile_hits)   *out_tile_hits   = hits;
    if (out_tile_misses) *out_tile_misses = misses;
    return QWEN4_VISION_OK;
}
