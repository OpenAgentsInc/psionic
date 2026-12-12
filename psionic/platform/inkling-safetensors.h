/* Firm reason: 5 (pure C11 zero-copy mmap loader for upstream Inkling-2-Mini / Inkling-2-Mini-Base NVFP4+MXFP8 Safetensors checkpoints, config.json / hf_quant_config.json parser, and ch266 bit-exact reference dequantizers). */
#ifndef PSIONIC_INKLING_SAFETENSORS_H
#define PSIONIC_INKLING_SAFETENSORS_H

#include "inkling-engine.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Matches InklingWeightFormat in psionic/lib/inkling-weights.coax (ch266). */
typedef enum {
    INK_WFMT_NVFP4 = 0,
    INK_WFMT_MXFP8 = 1,
    INK_WFMT_BF16  = 2,
    INK_WFMT_F32   = 3
} InkWeightFormat;

/* Matches InklingWeightStatus in psionic/lib/inkling-weights.coax (ch266). */
typedef enum {
    INK_ST_OK       = 0,
    INK_ST_SHAPE    = 1,
    INK_ST_LIMIT    = 2,
    INK_ST_STORAGE  = 3,
    INK_ST_CAPACITY = 4,
    INK_ST_ALIAS    = 5,
    INK_ST_SCALE    = 6,
    INK_ST_CODE     = 7,
    INK_ST_LAYER    = 8
} InkWeightStatus;

typedef enum {
    INK_ST_DTYPE_UNKNOWN = 0,
    INK_ST_DTYPE_F32     = 1,
    INK_ST_DTYPE_BF16    = 2,
    INK_ST_DTYPE_F16     = 3,
    INK_ST_DTYPE_U8      = 4,
    INK_ST_DTYPE_I8      = 5,
    INK_ST_DTYPE_F8_E4M3 = 6,
    INK_ST_DTYPE_I32     = 7,
    INK_ST_DTYPE_I64     = 8
} InkStDtype;

typedef struct {
    int     present;
    int32_t hidden_size;           /* 1024 */
    int32_t num_hidden_layers;     /* 23 */
    int32_t num_attention_heads;   /* 16 */
    float   mlp_ratio;             /* 4.0f */
    int32_t intermediate_size;     /* 4096 */
    int32_t native_patch_size;     /* 20 */
    int32_t adapter_merge_size;    /* 2 */
    int32_t projection_hidden_dim; /* 4096 */
    int32_t text_hidden_size;      /* 2304 */
    int32_t posemb_grid_size;      /* 32 */
    float   layer_norm_eps;        /* 1e-5f */
} InkVisionConfig;

typedef struct {
    char           name[192];
    InkStDtype     dtype;
    int            ndims;
    int64_t        shape[6];
    uint64_t       data_start; /* byte offset relative to data_offset */
    uint64_t       data_end;
    uint64_t       nbytes;
    const uint8_t *ptr;        /* direct zero-copy mmap pointer */
} InkStTensor;

typedef struct {
    int             fd;
    uint8_t        *map;
    size_t          file_size;
    size_t          map_size;
    uint64_t        header_len;
    uint64_t        data_offset;
    InkStTensor    *tensors;
    int             n_tensors;
    int             cap_tensors;
    InkHParams      hp;
    InkVisionConfig vision;
    int64_t         model_max_length; /* 524288 (Base) or 1048576 (Instruct) */
    int             is_base_model;
    int             has_quant_config;
    InkWeightFormat layer_wfmt[64];   /* ch266: 0..19 NVFP4, 20..23 MXFP8 */
} InkSafetensors;

/* ch266 layer classification: last 4 layers -> INK_WFMT_MXFP8, earlier layers -> INK_WFMT_NVFP4. */
int             ink_st_layer_valid(int layer, int total_layers);
InkWeightFormat ink_st_classify_layer_format(int layer, int total_layers);

/* Zero-copy mmap open of an upstream Inkling Safetensors directory (containing
   model-00001-of-00001.safetensors + config.json + optional hf_quant_config.json)
   or a direct .safetensors file path (with optional sibling config files). */
int  ink_st_open(const char *path_or_dir, InkSafetensors *out, char *err, size_t err_cap);
void ink_st_close(InkSafetensors *st);

/* Lookup tensor by exact name (returns NULL if absent). */
const InkStTensor *ink_st_find(const InkSafetensors *st, const char *name);

/* Convert F32 / BF16 / F16 safetensors tensor directly into caller float32 buffer. */
int ink_st_read_f32(const InkStTensor *t, float *dst, size_t max_elems);

/* Exact ch266 bounded CPU reference dequantizers (match psionic/lib/inkling-weights.coax
   and inkling-cuda.c:5940 bit-for-bit; fail closed preserving dst on invalid shapes,
   storage bounds, aliasing, NaN/negative/zero global scales, or invalid block scales). */
InkWeightStatus ink_st_dequant_nvfp4(int64_t rows, int64_t cols,
                                     const uint8_t *packed, size_t packed_bytes,
                                     const uint8_t *block_scales, size_t scale_bytes,
                                     float global_scale,
                                     float *out, size_t out_elems);

InkWeightStatus ink_st_dequant_mxfp8(int64_t rows, int64_t cols,
                                     const uint8_t *data, size_t data_bytes,
                                     const uint8_t *scales, size_t scale_bytes,
                                     float *out, size_t out_elems);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_INKLING_SAFETENSORS_H */
