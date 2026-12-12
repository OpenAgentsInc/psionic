/* Firm reason: 5 (pure C11 zero-copy mmap loader for upstream Inkling-2-Mini / Inkling-2-Mini-Base NVFP4+MXFP8 Safetensors checkpoints, config.json / hf_quant_config.json parser, and ch266 bit-exact reference dequantizers). */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "inkling-safetensors.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#define INK_ST_MAX_HEADER_BYTES (64ULL * 1024ULL * 1024ULL)
#define INK_NVFP4_BLOCK         16
#define INK_NVFP4_PACKED_BYTES  8
#define INK_MXFP8_BLOCK         32
#define INK_MXFP8_SCALE_MAX     246u
#define INK_MXFP8_TAIL_LAYERS   4

/* ---- Endian & float helpers ---- */

static inline uint16_t st_rd_le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t st_rd_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t st_rd_le64(const uint8_t *p) {
    return (uint64_t)st_rd_le32(p) | ((uint64_t)st_rd_le32(p + 4) << 32);
}

static inline float st_f32_from_bits(uint32_t bits) {
    float v = 0.0f;
    memcpy(&v, &bits, 4);
    return v;
}

static inline uint32_t st_f32_bits(float v) {
    uint32_t bits = 0;
    memcpy(&bits, &v, 4);
    return bits;
}

static inline double st_f64_from_bits(uint64_t bits) {
    double v = 0.0;
    memcpy(&v, &bits, 8);
    return v;
}

static inline float st_bf16_to_f32(uint16_t h) {
    return st_f32_from_bits((uint32_t)h << 16);
}

static inline float st_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 31u;
    uint32_t mant = h & 1023u;
    if (exp == 0u) {
        if (mant == 0u) return st_f32_from_bits(sign);
        float v = (float)mant * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    if (exp == 31u) return st_f32_from_bits(sign | 0x7f800000u | (mant << 13));
    return st_f32_from_bits(sign | ((exp + 112u) << 23) | (mant << 13));
}

/* ---- ch266 Layer Classification ---- */

int ink_st_layer_valid(int layer, int total_layers) {
    return total_layers >= INK_MXFP8_TAIL_LAYERS && layer >= 0 && layer < total_layers;
}

InkWeightFormat ink_st_classify_layer_format(int layer, int total_layers) {
    if (total_layers >= INK_MXFP8_TAIL_LAYERS && layer >= total_layers - INK_MXFP8_TAIL_LAYERS) {
        return INK_WFMT_MXFP8;
    }
    return INK_WFMT_NVFP4;
}

/* ---- ch266 Bit-Exact NVFP4 & MXFP8 Reference Dequantizers ---- */

static inline int ptr_ranges_overlap(const void *a, size_t alen, const void *b, size_t blen) {
    if (!a || !b || alen == 0 || blen == 0) return 0;
    uintptr_t a0 = (uintptr_t)a, a1 = a0 + alen;
    uintptr_t b0 = (uintptr_t)b, b1 = b0 + blen;
    return (a0 < b1) && (b0 < a1);
}

static inline double ch266_e4m3_mag(uint8_t code) {
    uint64_t exponent = (uint64_t)((code >> 3) & 15u);
    double fraction = (double)(code & 7u);
    if (exponent == 0u) {
        return fraction * st_f64_from_bits(1014ULL << 52);
    }
    return (8.0 + fraction) * st_f64_from_bits((exponent + 1013ULL) << 52);
}

static inline uint32_t ch266_nvfp4_bits(uint8_t code, uint8_t block_scale, double global_scale) {
    static const double e2m1_mag[8] = { 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    float mag = (float)(e2m1_mag[code & 7u] * ch266_e4m3_mag(block_scale) * global_scale);
    return (((uint32_t)code & 8u) << 28) | st_f32_bits(mag);
}

static inline uint32_t ch266_mxfp8_bits(uint8_t code, uint8_t scale) {
    double power = st_f64_from_bits(((uint64_t)scale + 896ULL) << 52);
    float mag = (float)(ch266_e4m3_mag(code & 127u) * power);
    return (((uint32_t)code & 128u) << 24) | st_f32_bits(mag);
}

InkWeightStatus ink_st_dequant_nvfp4(int64_t rows, int64_t cols,
                                     const uint8_t *packed, size_t packed_bytes,
                                     const uint8_t *block_scales, size_t scale_bytes,
                                     float global_scale,
                                     float *out, size_t out_elems) {
    if (rows < 1 || cols < INK_NVFP4_BLOCK || (cols % INK_NVFP4_BLOCK) != 0) {
        return INK_ST_SHAPE;
    }
    int64_t per_row = cols / INK_NVFP4_BLOCK;
    if (rows > INT64_MAX / per_row) return INK_ST_LIMIT;
    int64_t blocks = rows * per_row;
    if ((uint64_t)blocks > (uint64_t)SIZE_MAX / INK_NVFP4_BLOCK) return INK_ST_LIMIT;

    size_t need_packed = (size_t)blocks * INK_NVFP4_PACKED_BYTES;
    size_t need_scales = (size_t)blocks;
    size_t need_vals   = (size_t)blocks * INK_NVFP4_BLOCK;

    if (!packed || !block_scales || packed_bytes != need_packed || scale_bytes != need_scales) {
        return INK_ST_STORAGE;
    }
    if (!out || out_elems < need_vals) {
        return INK_ST_CAPACITY;
    }
    if (ptr_ranges_overlap(packed, packed_bytes, out, need_vals * sizeof(float)) ||
        ptr_ranges_overlap(block_scales, scale_bytes, out, need_vals * sizeof(float))) {
        return INK_ST_ALIAS;
    }

    uint32_t gs_bits = st_f32_bits(global_scale);
    /* ch266: strictly positive finite FP32 (rejects +0, -0, negative, Inf, NaN) */
    if (gs_bits == 0u || gs_bits >= 0x7f800000u) {
        return INK_ST_SCALE;
    }
    /* Pre-validate ALL block scales before touching destination buffer */
    for (size_t b = 0; b < need_scales; b++) {
        if (block_scales[b] >= 0x7fu) {
            return INK_ST_SCALE;
        }
    }

    double gs = (double)st_f32_from_bits(gs_bits);
    for (size_t i = 0; i < need_packed; i++) {
        uint8_t byte = packed[i];
        uint8_t bs   = block_scales[i / INK_NVFP4_PACKED_BYTES];
        out[2u * i]      = st_f32_from_bits(ch266_nvfp4_bits(byte & 15u, bs, gs));
        out[2u * i + 1u] = st_f32_from_bits(ch266_nvfp4_bits(byte >> 4, bs, gs));
    }
    return INK_ST_OK;
}

InkWeightStatus ink_st_dequant_mxfp8(int64_t rows, int64_t cols,
                                     const uint8_t *data, size_t data_bytes,
                                     const uint8_t *scales, size_t scale_bytes,
                                     float *out, size_t out_elems) {
    if (rows < 1 || cols < INK_MXFP8_BLOCK || (cols % INK_MXFP8_BLOCK) != 0) {
        return INK_ST_SHAPE;
    }
    int64_t per_row = cols / INK_MXFP8_BLOCK;
    if (rows > INT64_MAX / per_row) return INK_ST_LIMIT;
    int64_t blocks = rows * per_row;
    if ((uint64_t)blocks > (uint64_t)SIZE_MAX / INK_MXFP8_BLOCK) return INK_ST_LIMIT;

    size_t need_data   = (size_t)blocks * INK_MXFP8_BLOCK;
    size_t need_scales = (size_t)blocks;

    if (!data || !scales || data_bytes != need_data || scale_bytes != need_scales) {
        return INK_ST_STORAGE;
    }
    if (!out || out_elems < need_data) {
        return INK_ST_CAPACITY;
    }
    if (ptr_ranges_overlap(data, data_bytes, out, need_data * sizeof(float)) ||
        ptr_ranges_overlap(scales, scale_bytes, out, need_data * sizeof(float))) {
        return INK_ST_ALIAS;
    }

    /* Pre-validate ALL scales & FP8 codes before touching destination buffer */
    for (size_t b = 0; b < need_scales; b++) {
        if (scales[b] > INK_MXFP8_SCALE_MAX) {
            return INK_ST_SCALE;
        }
    }
    for (size_t i = 0; i < need_data; i++) {
        if ((data[i] & 127u) == 127u) {
            return INK_ST_CODE;
        }
    }

    for (size_t i = 0; i < need_data; i++) {
        out[i] = st_f32_from_bits(ch266_mxfp8_bits(data[i], scales[i / INK_MXFP8_BLOCK]));
    }
    return INK_ST_OK;
}

/* ---- Lightweight JSON Parsing ---- */

static const char *st_skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *st_parse_str(const char *p, const char *end, char *dst, size_t cap) {
    p = st_skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    size_t o = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < end) {
            char e = *p++;
            switch (e) {
                case '"': c = '"'; break;
                case '\\': c = '\\'; break;
                case '/': c = '/'; break;
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                default: c = e; break;
            }
        }
        if (dst && cap > 0 && o + 1 < cap) dst[o++] = c;
    }
    if (p >= end || *p != '"') return NULL;
    if (dst && cap > 0) dst[o] = '\0';
    return p + 1;
}

static const char *st_skip_val(const char *p, const char *end) {
    p = st_skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return st_parse_str(p, end, NULL, 0);
    if (*p == '{' || *p == '[') {
        char op = *p++, cl = (op == '{') ? '}' : ']';
        int depth = 1;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p = st_parse_str(p, end, NULL, 0);
                if (!p) return NULL;
                continue;
            }
            if (*p == op) depth++;
            else if (*p == cl) depth--;
            p++;
        }
        return (depth == 0) ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

/* Locate a sub-object "{...}" by key name inside [start, end). */
static int st_find_object_span(const char *start, const char *end, const char *key,
                               const char **out_s, const char **out_e) {
    const char *p = st_skip_ws(start, end);
    if (p >= end || *p != '{') return 0;
    p++;
    while (p < end) {
        p = st_skip_ws(p, end);
        if (p < end && *p == ',') { p++; continue; }
        if (p < end && *p == '}') return 0;
        char k[128];
        p = st_parse_str(p, end, k, sizeof k);
        if (!p) return 0;
        p = st_skip_ws(p, end);
        if (p >= end || *p != ':') return 0;
        p = st_skip_ws(p + 1, end);
        const char *vs = p;
        const char *ve = st_skip_val(vs, end);
        if (!ve) return 0;
        if (strcmp(k, key) == 0 && vs < ve && *vs == '{') {
            *out_s = vs;
            *out_e = ve;
            return 1;
        }
        p = ve;
    }
    return 0;
}

/* Find a numeric value (or first element of a numeric array, e.g. eos_token_id) at top level of object [start, end). */
static int st_obj_get_num(const char *start, const char *end, const char *key, double *out) {
    const char *p = st_skip_ws(start, end);
    if (p >= end || *p != '{') return 0;
    p++;
    while (p < end) {
        p = st_skip_ws(p, end);
        if (p < end && *p == ',') { p++; continue; }
        if (p < end && *p == '}') return 0;
        char k[128];
        p = st_parse_str(p, end, k, sizeof k);
        if (!p) return 0;
        p = st_skip_ws(p, end);
        if (p >= end || *p != ':') return 0;
        p = st_skip_ws(p + 1, end);
        const char *vs = p;
        const char *ve = st_skip_val(vs, end);
        if (!ve) return 0;
        if (strcmp(k, key) == 0) {
            const char *np = vs;
            if (np < ve && *np == '[') np = st_skip_ws(np + 1, ve);
            if (np < ve && (*np == '-' || (*np >= '0' && *np <= '9'))) {
                char tmp[64];
                size_t cp = (size_t)(ve - np);
                if (cp >= sizeof tmp) cp = sizeof tmp - 1;
                memcpy(tmp, np, cp);
                tmp[cp] = '\0';
                char *ep = NULL;
                double v = strtod(tmp, &ep);
                if (ep != tmp) {
                    *out = v;
                    return 1;
                }
            }
            return 0;
        }
        p = ve;
    }
    return 0;
}

static InkStDtype parse_dtype(const char *s, size_t *out_elem_bytes) {
    if (strcmp(s, "F32") == 0)     { *out_elem_bytes = 4; return INK_ST_DTYPE_F32; }
    if (strcmp(s, "BF16") == 0)    { *out_elem_bytes = 2; return INK_ST_DTYPE_BF16; }
    if (strcmp(s, "F16") == 0)     { *out_elem_bytes = 2; return INK_ST_DTYPE_F16; }
    if (strcmp(s, "U8") == 0)      { *out_elem_bytes = 1; return INK_ST_DTYPE_U8; }
    if (strcmp(s, "I8") == 0)      { *out_elem_bytes = 1; return INK_ST_DTYPE_I8; }
    if (strcmp(s, "F8_E4M3") == 0) { *out_elem_bytes = 1; return INK_ST_DTYPE_F8_E4M3; }
    if (strcmp(s, "I32") == 0)     { *out_elem_bytes = 4; return INK_ST_DTYPE_I32; }
    if (strcmp(s, "I64") == 0)     { *out_elem_bytes = 8; return INK_ST_DTYPE_I64; }
    *out_elem_bytes = 0;
    return INK_ST_DTYPE_UNKNOWN;
}

/* ---- Portable file mmap & small JSON read ---- */

static char *read_text_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0 || sz > 16L * 1024L * 1024L) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf); fclose(f); return NULL;
    }
    buf[sz] = '\0';
    fclose(f);
    if (out_len) *out_len = (size_t)sz;
    return buf;
}

static void init_inkling_defaults(InkSafetensors *st) {
    InkHParams *hp = &st->hp;
    memset(hp, 0, sizeof *hp);
    hp->n_vocab          = 201088;
    hp->n_vocab_unpadded = 200064;
    hp->n_embd           = 2304;
    hp->n_head           = 16;
    hp->n_head_kv        = 8;
    hp->head_dim         = 128;
    hp->n_ff_exp         = 512;
    hp->n_expert         = 128;
    hp->n_expert_used    = 8;
    hp->n_phys           = 24;
    hp->loop_start       = 6;
    hp->loop_end         = 18;
    hp->loop_count       = 3;
    hp->n_slot           = 24 + (3 - 1) * (18 - 6); /* 48 */
    hp->swa              = 1024;
    hp->conv_len         = 4;
    hp->block_size       = 4;
    hp->eos_token        = 200006;
    hp->rms_eps          = 1e-6f;
    st->model_max_length = 1048576;

    InkVisionConfig *vc = &st->vision;
    memset(vc, 0, sizeof *vc);
    vc->hidden_size           = 1024;
    vc->num_hidden_layers     = 23;
    vc->num_attention_heads   = 16;
    vc->mlp_ratio             = 4.0f;
    vc->intermediate_size     = 4096;
    vc->native_patch_size     = 20;
    vc->adapter_merge_size    = 2;
    vc->projection_hidden_dim = 4096;
    vc->text_hidden_size      = 2304;
    vc->posemb_grid_size      = 32;
    vc->layer_norm_eps        = 1e-5f;
}

static void parse_config_json(InkSafetensors *st, const char *cfg_txt, size_t cfg_len) {
    const char *root_s = cfg_txt;
    const char *root_e = cfg_txt + cfg_len;
    const char *tc_s = root_s, *tc_e = root_e;
    (void)st_find_object_span(root_s, root_e, "text_config", &tc_s, &tc_e);

    InkHParams *hp = &st->hp;
    double v = 0.0;
    if (st_obj_get_num(tc_s, tc_e, "hidden_size", &v))           hp->n_embd = (int64_t)llround(v);
    if (st_obj_get_num(tc_s, tc_e, "num_hidden_layers", &v))     hp->n_phys = (int64_t)llround(v);
    if (st_obj_get_num(tc_s, tc_e, "num_attention_heads", &v))   hp->n_head = (int64_t)llround(v);
    if (st_obj_get_num(tc_s, tc_e, "num_key_value_heads", &v))   hp->n_head_kv = (int64_t)llround(v);
    if (st_obj_get_num(tc_s, tc_e, "head_dim", &v))              hp->head_dim = (int64_t)llround(v);
    if (st_obj_get_num(tc_s, tc_e, "moe_intermediate_size", &v)) hp->n_ff_exp = (int64_t)llround(v);
    if (st_obj_get_num(tc_s, tc_e, "n_routed_experts", &v))      hp->n_expert = (int64_t)llround(v);
    if (st_obj_get_num(tc_s, tc_e, "num_experts_per_tok", &v))   hp->n_expert_used = (int64_t)llround(v);
    if (st_obj_get_num(tc_s, tc_e, "vocab_size", &v))            hp->n_vocab = (int64_t)llround(v);
    if (st_obj_get_num(tc_s, tc_e, "rms_norm_eps", &v))          hp->rms_eps = (float)v;
    if (st_obj_get_num(tc_s, tc_e, "sliding_window", &v))        hp->swa = (int64_t)llround(v);

    if (st_obj_get_num(tc_s, tc_e, "eos_token_id", &v) ||
        st_obj_get_num(root_s, root_e, "eos_token_id", &v)) {
        hp->eos_token = (int64_t)llround(v);
    }
    if (st_obj_get_num(tc_s, tc_e, "model_max_length", &v) ||
        st_obj_get_num(root_s, root_e, "model_max_length", &v) ||
        st_obj_get_num(tc_s, tc_e, "max_position_embeddings", &v)) {
        st->model_max_length = (int64_t)llround(v);
    }

    const char *lc_s = NULL, *lc_e = NULL;
    if (st_find_object_span(tc_s, tc_e, "loop_config", &lc_s, &lc_e) ||
        st_find_object_span(root_s, root_e, "loop_config", &lc_s, &lc_e)) {
        if (st_obj_get_num(lc_s, lc_e, "loop_start", &v) ||
            st_obj_get_num(lc_s, lc_e, "start_layer", &v)) hp->loop_start = (int64_t)llround(v);
        if (st_obj_get_num(lc_s, lc_e, "loop_end", &v) ||
            st_obj_get_num(lc_s, lc_e, "end_layer", &v))   hp->loop_end = (int64_t)llround(v);
        if (st_obj_get_num(lc_s, lc_e, "loop_count", &v) ||
            st_obj_get_num(lc_s, lc_e, "num_loops", &v))   hp->loop_count = (int64_t)llround(v);
    }
    if (hp->loop_count >= 1 && hp->loop_end >= hp->loop_start) {
        hp->n_slot = hp->n_phys + (hp->loop_count - 1) * (hp->loop_end - hp->loop_start);
    } else {
        hp->n_slot = hp->n_phys;
    }

    st->is_base_model = (hp->eos_token == 199999) ? 1 : 0;

    const char *vc_s = NULL, *vc_e = NULL;
    if (st_find_object_span(root_s, root_e, "vision_config", &vc_s, &vc_e)) {
        InkVisionConfig *vc = &st->vision;
        vc->present = 1;
        if (st_obj_get_num(vc_s, vc_e, "hidden_size", &v))           vc->hidden_size = (int32_t)llround(v);
        if (st_obj_get_num(vc_s, vc_e, "num_hidden_layers", &v))     vc->num_hidden_layers = (int32_t)llround(v);
        if (st_obj_get_num(vc_s, vc_e, "num_attention_heads", &v))   vc->num_attention_heads = (int32_t)llround(v);
        if (st_obj_get_num(vc_s, vc_e, "mlp_ratio", &v))             vc->mlp_ratio = (float)v;
        if (st_obj_get_num(vc_s, vc_e, "native_patch_size", &v) ||
            st_obj_get_num(vc_s, vc_e, "patch_size", &v))            vc->native_patch_size = (int32_t)llround(v);
        if (st_obj_get_num(vc_s, vc_e, "adapter_merge_size", &v) ||
            st_obj_get_num(vc_s, vc_e, "spatial_merge_size", &v))    vc->adapter_merge_size = (int32_t)llround(v);
        if (st_obj_get_num(vc_s, vc_e, "projection_hidden_dim", &v)) vc->projection_hidden_dim = (int32_t)llround(v);
        if (st_obj_get_num(vc_s, vc_e, "posemb_grid_size", &v))      vc->posemb_grid_size = (int32_t)llround(v);
        if (st_obj_get_num(vc_s, vc_e, "layer_norm_eps", &v))        vc->layer_norm_eps = (float)v;
        vc->intermediate_size = (int32_t)llround((double)vc->hidden_size * (double)vc->mlp_ratio);
        if (st_obj_get_num(vc_s, vc_e, "intermediate_size", &v))     vc->intermediate_size = (int32_t)llround(v);
        vc->text_hidden_size = (int32_t)hp->n_embd;
    }
}

int ink_st_open(const char *path_or_dir, InkSafetensors *out, char *err, size_t err_cap) {
    if (!path_or_dir || !path_or_dir[0] || !out) {
        if (err && err_cap) snprintf(err, err_cap, "invalid arguments to ink_st_open");
        return 1;
    }
    memset(out, 0, sizeof *out);
    out->fd = -1;
    init_inkling_defaults(out);

    struct stat st;
    if (stat(path_or_dir, &st) != 0) {
        if (err && err_cap) snprintf(err, err_cap, "cannot stat %s: %s", path_or_dir, strerror(errno));
        return 1;
    }

    char st_path[1024];
    char dir_path[1024];
    if (S_ISDIR(st.st_mode)) {
        snprintf(dir_path, sizeof dir_path, "%s", path_or_dir);
        snprintf(st_path, sizeof st_path, "%s/model-00001-of-00001.safetensors", path_or_dir);
        struct stat tst;
        if (stat(st_path, &tst) != 0) {
            snprintf(st_path, sizeof st_path, "%s/model.safetensors", path_or_dir);
        }
    } else {
        snprintf(st_path, sizeof st_path, "%s", path_or_dir);
        const char *sl = strrchr(path_or_dir, '/');
        if (sl) {
            size_t dlen = (size_t)(sl - path_or_dir);
            if (dlen >= sizeof dir_path) dlen = sizeof dir_path - 1;
            memcpy(dir_path, path_or_dir, dlen);
            dir_path[dlen] = '\0';
        } else {
            snprintf(dir_path, sizeof dir_path, ".");
        }
    }

    /* Zero-copy mmap of the safetensors file */
    struct stat fst;
    if (stat(st_path, &fst) != 0 || fst.st_size < 16) {
        if (err && err_cap) snprintf(err, err_cap, "missing or truncated safetensors: %s", st_path);
        return 1;
    }
    out->file_size = (size_t)fst.st_size;
#ifdef _WIN32
    FILE *fp = fopen(st_path, "rb");
    if (!fp) {
        if (err && err_cap) snprintf(err, err_cap, "cannot open %s", st_path);
        return 1;
    }
    out->map = (uint8_t *)malloc(out->file_size);
    if (!out->map || fread(out->map, 1, out->file_size, fp) != out->file_size) {
        fclose(fp);
        ink_st_close(out);
        if (err && err_cap) snprintf(err, err_cap, "failed reading %s", st_path);
        return 1;
    }
    fclose(fp);
    out->map_size = out->file_size;
#else
    int fd = open(st_path, O_RDONLY);
    if (fd < 0) {
        if (err && err_cap) snprintf(err, err_cap, "open(%s) failed: %s", st_path, strerror(errno));
        return 1;
    }
    void *m = mmap(NULL, out->file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
        close(fd);
        if (err && err_cap) snprintf(err, err_cap, "mmap(%s) failed: %s", st_path, strerror(errno));
        return 1;
    }
    out->fd = fd;
    out->map = (uint8_t *)m;
    out->map_size = out->file_size;
#endif

    /* Validate 8-byte LE header length */
    uint64_t hlen = st_rd_le64(out->map);
    if (hlen == 0 || hlen > INK_ST_MAX_HEADER_BYTES || 8ULL + hlen > (uint64_t)out->file_size) {
        if (err && err_cap) snprintf(err, err_cap, "invalid safetensors header length %llu", (unsigned long long)hlen);
        ink_st_close(out);
        return 1;
    }
    out->header_len  = hlen;
    out->data_offset = 8ULL + hlen;
    const uint8_t *data_base = out->map + out->data_offset;
    uint64_t data_avail = (uint64_t)out->file_size - out->data_offset;

    /* Parse JSON tensor directory */
    const char *p   = (const char *)(out->map + 8u);
    const char *end = p + hlen;
    p = st_skip_ws(p, end);
    if (p >= end || *p != '{') {
        if (err && err_cap) snprintf(err, err_cap, "safetensors header is not a JSON object");
        ink_st_close(out);
        return 1;
    }
    p++;

    while (p < end) {
        p = st_skip_ws(p, end);
        if (p < end && *p == ',') { p++; continue; }
        if (p < end && *p == '}') { p++; break; }

        char tname[192];
        p = st_parse_str(p, end, tname, sizeof tname);
        if (!p) { goto fail_header; }
        p = st_skip_ws(p, end);
        if (p >= end || *p != ':') { goto fail_header; }
        p = st_skip_ws(p + 1, end);

        if (strcmp(tname, "__metadata__") == 0) {
            p = st_skip_val(p, end);
            if (!p) goto fail_header;
            continue;
        }
        if (p >= end || *p != '{') goto fail_header;
        p++;

        char dtype_str[32] = "";
        int64_t shape[6] = {0};
        int ndims = 0;
        uint64_t off0 = 0, off1 = 0;
        int has_dtype = 0, has_shape = 0, has_offs = 0;

        while (p < end) {
            p = st_skip_ws(p, end);
            if (p < end && *p == ',') { p++; continue; }
            if (p < end && *p == '}') { p++; break; }
            char field[64];
            p = st_parse_str(p, end, field, sizeof field);
            if (!p) goto fail_header;
            p = st_skip_ws(p, end);
            if (p >= end || *p != ':') goto fail_header;
            p = st_skip_ws(p + 1, end);

            if (strcmp(field, "dtype") == 0) {
                p = st_parse_str(p, end, dtype_str, sizeof dtype_str);
                if (!p) goto fail_header;
                has_dtype = 1;
            } else if (strcmp(field, "shape") == 0) {
                if (p >= end || *p != '[') goto fail_header;
                p++;
                while (p < end) {
                    p = st_skip_ws(p, end);
                    if (p < end && *p == ',') { p++; continue; }
                    if (p < end && *p == ']') { p++; break; }
                    char *ep = NULL;
                    long long dv = strtoll(p, &ep, 10);
                    if (ep == p || dv < 0 || ndims >= 6) goto fail_header;
                    shape[ndims++] = (int64_t)dv;
                    p = ep;
                }
                has_shape = 1;
            } else if (strcmp(field, "data_offsets") == 0) {
                if (p >= end || *p != '[') goto fail_header;
                p = st_skip_ws(p + 1, end);
                char *ep0 = NULL;
                unsigned long long v0 = strtoull(p, &ep0, 10);
                if (ep0 == p) goto fail_header;
                p = st_skip_ws(ep0, end);
                if (p >= end || *p != ',') goto fail_header;
                p = st_skip_ws(p + 1, end);
                char *ep1 = NULL;
                unsigned long long v1 = strtoull(p, &ep1, 10);
                if (ep1 == p) goto fail_header;
                p = st_skip_ws(ep1, end);
                if (p >= end || *p != ']') goto fail_header;
                p++;
                off0 = (uint64_t)v0;
                off1 = (uint64_t)v1;
                has_offs = 1;
            } else {
                p = st_skip_val(p, end);
                if (!p) goto fail_header;
            }
        }

        if (!has_dtype || !has_shape || !has_offs) {
            if (err && err_cap) snprintf(err, err_cap, "incomplete safetensors metadata for %s", tname);
            ink_st_close(out);
            return 1;
        }
        size_t elem_sz = 0;
        InkStDtype dt = parse_dtype(dtype_str, &elem_sz);
        if (dt == INK_ST_DTYPE_UNKNOWN || elem_sz == 0) {
            if (err && err_cap) snprintf(err, err_cap, "unsupported dtype '%s' for %s", dtype_str, tname);
            ink_st_close(out);
            return 1;
        }
        uint64_t nelems = 1;
        for (int d = 0; d < ndims; d++) {
            if (shape[d] > 0 && nelems > UINT64_MAX / (uint64_t)shape[d]) {
                if (err && err_cap) snprintf(err, err_cap, "shape overflow for %s", tname);
                ink_st_close(out);
                return 1;
            }
            nelems *= (uint64_t)shape[d];
        }
        if (nelems > UINT64_MAX / elem_sz) {
            if (err && err_cap) snprintf(err, err_cap, "byte-length overflow for %s", tname);
            ink_st_close(out);
            return 1;
        }
        uint64_t expect_bytes = nelems * (uint64_t)elem_sz;
        size_t align = (elem_sz > 4u) ? 4u : elem_sz;
        if (off0 > off1 || off1 > data_avail || (off1 - off0) != expect_bytes ||
            (align > 1u && (off0 % align) != 0u)) {
            if (err && err_cap) {
                snprintf(err, err_cap, "invalid bounds/alignment for %s ([%llu,%llu], expect %llu, avail %llu)",
                         tname, (unsigned long long)off0, (unsigned long long)off1,
                         (unsigned long long)expect_bytes, (unsigned long long)data_avail);
            }
            ink_st_close(out);
            return 1;
        }

        if (out->n_tensors >= out->cap_tensors) {
            int ncap = (out->cap_tensors == 0) ? 128 : (out->cap_tensors * 2);
            InkStTensor *nt = (InkStTensor *)realloc(out->tensors, (size_t)ncap * sizeof(InkStTensor));
            if (!nt) {
                if (err && err_cap) snprintf(err, err_cap, "oom growing safetensors table");
                ink_st_close(out);
                return 1;
            }
            out->tensors = nt;
            out->cap_tensors = ncap;
        }
        InkStTensor *dst = &out->tensors[out->n_tensors++];
        memset(dst, 0, sizeof *dst);
        snprintf(dst->name, sizeof dst->name, "%s", tname);
        dst->dtype      = dt;
        dst->ndims      = ndims;
        memcpy(dst->shape, shape, sizeof shape);
        dst->data_start = off0;
        dst->data_end   = off1;
        dst->nbytes     = off1 - off0;
        dst->ptr        = data_base + off0;
    }

    /* Optional config.json & hf_quant_config.json */
    char cfg_path[1100];
    snprintf(cfg_path, sizeof cfg_path, "%s/config.json", dir_path);
    size_t cfg_len = 0;
    char *cfg_txt = read_text_file(cfg_path, &cfg_len);
    if (cfg_txt) {
        parse_config_json(out, cfg_txt, cfg_len);
        free(cfg_txt);
    }

    snprintf(cfg_path, sizeof cfg_path, "%s/hf_quant_config.json", dir_path);
    size_t qcfg_len = 0;
    char *qcfg_txt = read_text_file(cfg_path, &qcfg_len);
    if (qcfg_txt) {
        out->has_quant_config = 1;
        free(qcfg_txt);
    }

    /* Populate ch266 per-layer expert quantization formats */
    int n_layers = (int)out->hp.n_phys;
    if (n_layers > 64) n_layers = 64;
    for (int l = 0; l < n_layers; l++) {
        out->layer_wfmt[l] = ink_st_classify_layer_format(l, n_layers);
    }
    return 0;

fail_header:
    if (err && err_cap) snprintf(err, err_cap, "malformed JSON in safetensors header");
    ink_st_close(out);
    return 1;
}

void ink_st_close(InkSafetensors *st) {
    if (!st) return;
    free(st->tensors);
#ifdef _WIN32
    free(st->map);
#else
    if (st->map && st->map_size) munmap(st->map, st->map_size);
    if (st->fd >= 0) close(st->fd);
#endif
    memset(st, 0, sizeof *st);
    st->fd = -1;
}

const InkStTensor *ink_st_find(const InkSafetensors *st, const char *name) {
    if (!st || !name) return NULL;
    for (int i = 0; i < st->n_tensors; i++) {
        if (strcmp(st->tensors[i].name, name) == 0) return &st->tensors[i];
    }
    return NULL;
}

int ink_st_read_f32(const InkStTensor *t, float *dst, size_t max_elems) {
    if (!t || !t->ptr || !dst) return 1;
    uint64_t ne = 1;
    for (int d = 0; d < t->ndims; d++) ne *= (uint64_t)t->shape[d];
    if (ne > (uint64_t)max_elems) return 1;
    if (t->dtype == INK_ST_DTYPE_F32) {
        memcpy(dst, t->ptr, (size_t)ne * sizeof(float));
        return 0;
    }
    if (t->dtype == INK_ST_DTYPE_BF16) {
        for (uint64_t i = 0; i < ne; i++) dst[i] = st_bf16_to_f32(st_rd_le16(t->ptr + i * 2));
        return 0;
    }
    if (t->dtype == INK_ST_DTYPE_F16) {
        for (uint64_t i = 0; i < ne; i++) dst[i] = st_f16_to_f32(st_rd_le16(t->ptr + i * 2));
        return 0;
    }
    return 1;
}
