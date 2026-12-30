/* Firm reason: 5 (C/ObjC Metal + public CoreML bridge header for psionic-zealot-gate-serve). */
#ifndef PSIONIC_ZEALOT_GATE_METAL_HOST_H
#define PSIONIC_ZEALOT_GATE_METAL_HOST_H

#include <stddef.h>
#include <stdint.h>

typedef struct ZgMetalEngine ZgMetalEngine;

typedef struct {
    const float  *norms;     /* [1666]: rms_a[768], rms_f[768], rms_q[64], rms_k[64], x0_alpha[1], pad[1] */
    const float  *scales;    /* [5132]: wqkv_sc[1024], wo_sc[768], wgate_sc[12], wffgu_sc[2560], wfd_sc[768] */
    const int8_t *wqkv_i8;   /* [1024, 768] */
    const int8_t *wo_i8;     /* [768, 768] */
    const int8_t *wgate_i8;  /* [12, 768] */
    const int8_t *wffgu_i8;  /* [2560, 768] */
    const int8_t *wfd_i8;    /* [768, 1280] */
} ZgMetalLayerView;

ZgMetalEngine *zg_metal_open(const char *shader_path, char *err, size_t errcap);
void zg_metal_close(ZgMetalEngine *eng);
const char *zg_metal_device_name(const ZgMetalEngine *eng);
int zg_coreml_probe_available(void);

int zg_metal_bind_zq8(
    ZgMetalEngine *eng,
    uint32_t window,
    float rope_theta,
    float eps,
    const int8_t *emb_codes,      /* [32768, 768] */
    const float  *emb_scales,     /* [32768] */
    const ZgMetalLayerView *layers, /* [16] */
    const float  *final_norm,     /* [768] */
    const float  *w_heads,        /* [26, 768] */
    const float  *b_heads,        /* [26] */
    char *err,
    size_t errcap
);

/* Single-command-buffer 16-layer (`k_loop=1`) or 20-layer (`k_loop=2`, repeating middle layers `L6..L9`
   with `alpha_loop * depth_scale * x0` injection, 0 extra disk weights!) W8A8 FeZealotQ8 forward pass. */
int zg_metal_forward_loop_ex(
    ZgMetalEngine *eng,
    const int32_t *token_ids,
    const int32_t *doc_ids,
    const int32_t *cand_ids,
    const int32_t *rope_pos,
    int n_tokens,
    int state_len,
    int ffn_dim,
    int k_loop,
    float *out_logits,
    double *out_gpu_ms,
    char *err,
    size_t errcap
);

void zg_metal_set_loop_alpha(ZgMetalEngine *eng, float alpha_loop);

/* Optional secondary frozen base trunk (`zealot-base-96m-q8-v1`) + ZCT1 LoRA cartridge forward
   returning final RMSNorm'd hidden states `out_xn[n_tokens, 768]` in a single Metal 4 command buffer. */
typedef struct {
    int          layer;  /* 0..15 */
    int          is_o;   /* 0=QKV LoRA (d_out=1024 or 768), 1=O LoRA (d_out=768) */
    int          rank;   /* <= 32 */
    int          d_out;  /* 1024 for w_qkv (768 Q + 128 K + 128 V), 768 for w_o */
    const float *a_mat;  /* [rank, 768] */
    const float *b_mat;  /* [d_out, rank] */
} ZgMetalLoraSlice;

int zg_metal_has_base_trunk(const ZgMetalEngine *eng);
int zg_metal_bind_base_trunk(
    ZgMetalEngine *eng,
    uint32_t window,
    float rope_theta,
    float eps,
    const int8_t *emb_codes,
    const float  *emb_scales,
    const ZgMetalLayerView *layers,
    const float  *final_norm,
    char *err,
    size_t errcap
);
int zg_metal_forward_cartridge_xn(
    ZgMetalEngine *eng,
    int use_base_trunk,
    const ZgMetalLoraSlice *slices,
    int n_slices,
    const int32_t *token_ids,
    const int32_t *doc_ids,
    const int32_t *cand_ids,
    const int32_t *rope_pos,
    int n_tokens,
    int state_len,
    int ffn_dim,
    float *out_xn,
    double *out_gpu_ms,
    char *err,
    size_t errcap
);

/* Single-command-buffer 16-layer W8A8 FeZealotQ8 forward pass -> out_logits [n_tokens, 26].
   `ffn_dim` may be 1280 (full) or 640 (MatFormer half-FFN slice, 0 extra disk/VRAM bytes). */
int zg_metal_forward_ex(
    ZgMetalEngine *eng,
    const int32_t *token_ids,
    const int32_t *doc_ids,
    const int32_t *cand_ids,
    const int32_t *rope_pos,
    int n_tokens,
    int state_len,
    int ffn_dim,
    float *out_logits,
    double *out_gpu_ms,
    char *err,
    size_t errcap
);

/* Full-width (ffn_dim = 1280) forward pass convenience wrapper. */
int zg_metal_forward(
    ZgMetalEngine *eng,
    const int32_t *token_ids,
    const int32_t *doc_ids,
    const int32_t *cand_ids,
    const int32_t *rope_pos,
    int n_tokens,
    int state_len,
    float *out_logits,
    double *out_gpu_ms,
    char *err,
    size_t errcap
);

typedef struct {
    const float  *rms_a;     /* [1024] */
    const float  *rms_f;     /* [1024] */
    const float  *rms_q;     /* [64] */
    const float  *rms_k;     /* [64] */
    const float  *wqkvg_sc;  /* [1552]: q[1024], k[256], v[256], gate[16] */
    const int8_t *wqkvg_i8;  /* [1600, 1024] (padded to multiple of 64) */
    const float  *wo_sc;     /* [1024] */
    const int8_t *wo_i8;     /* [1024, 1024] */
    const float  *wffgu_sc;  /* [5632]: MatFormer prefix-first [g_lo, u_lo, g_hi, u_hi] */
    const int8_t *wffgu_i8;  /* [5632, 1024] */
    const float  *wfd_sc;    /* [1024] */
    const int8_t *wfd_i8;    /* [1024, 2816] */
    const int8_t *wfd1408_i8;/* [1024, 1408] */
} ZgMetalLargeLayerView;

int zg_metal_bind_zq8l(
    ZgMetalEngine *eng,
    uint32_t window,
    float rope_theta,
    float eps,
    const int8_t *emb_codes,             /* [32768, 1024] */
    const float  *emb_scales,            /* [32768] */
    const ZgMetalLargeLayerView *layers, /* [24] */
    const float  *final_norm,            /* [1024] */
    const float  *w_heads,               /* [26, 1024] */
    const float  *b_heads,               /* [26] */
    char *err,
    size_t errcap
);

int zg_metal_forward_large_ex(
    ZgMetalEngine *eng,
    const int32_t *token_ids,
    const int32_t *doc_ids,
    const int32_t *cand_ids,
    const int32_t *rope_pos,
    int n_tokens,
    int state_len,
    int ffn_dim,
    float *out_logits,
    double *out_gpu_ms,
    char *err,
    size_t errcap
);

#endif
