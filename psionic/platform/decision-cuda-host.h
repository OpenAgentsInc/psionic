/* Firm reason: 5 (NVIDIA CUDA compute host header for psionic-decision-serve). */
#ifndef PSIONIC_DECISION_CUDA_HOST_H
#define PSIONIC_DECISION_CUDA_HOST_H

#include <stddef.h>
#include <stdint.h>

typedef struct NdCudaEngine NdCudaEngine;

typedef struct {
    int width;
    int layers;
    int heads;
    int kv_heads;
    int head_dim;
    int hidden;
    int vocab;
    int is_f32;
    float rms_eps;
    int orig_max_pos;
    float llama4_beta;
} NdCudaModelDesc;

typedef struct {
    const void *data;
    const void *blk_scales; /* NVFP4 F8_E4M3 block-16 scales [rows, cols/16], else NULL */
    float scale;            /* FP8 weight_scale or NVFP4 weight_scale_2, else 1.0f */
    int fmt;                /* 0=BF16, 1=F32, 2=Q8_0, 3=Q4_0, 4=FP8, 5=NVFP4 */
} NdCudaMatDesc;

typedef struct {
    const void *attn_norm;
    NdCudaMatDesc wq, wk, wv, wo;
    const void *ffn_norm;
    NdCudaMatDesc w1, w2, w3;
} NdCudaLayerPtrs;

NdCudaEngine *nd_cuda_open(char *err, size_t errcap);
void nd_cuda_close(NdCudaEngine *eng);
const char *nd_cuda_device_name(const NdCudaEngine *eng);

int nd_cuda_load_weights(
    NdCudaEngine *eng,
    const NdCudaModelDesc *desc,
    const void *embed_tokens,
    const NdCudaLayerPtrs *layers,
    const void *final_norm,
    const void *lm_head,
    const float *rope_freqs,
    char *err,
    size_t errcap
);

int nd_cuda_forward(
    NdCudaEngine *eng,
    const int32_t *token_ids,
    const int32_t *pos_ids,
    const int32_t *seg_ids,
    int n_tokens,
    int layout,
    const int32_t *readout_rows,
    const int32_t *cand_ids,
    int total_cands,
    float *out_logits,
    char *err,
    size_t errcap
);

#endif
