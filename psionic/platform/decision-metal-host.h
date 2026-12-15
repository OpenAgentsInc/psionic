/* Firm reason: 5 (C/ObjC Metal bridge header for psionic-decision-serve). */
#ifndef PSIONIC_DECISION_METAL_HOST_H
#define PSIONIC_DECISION_METAL_HOST_H

#include <stddef.h>
#include <stdint.h>

typedef struct NdMetalEngine NdMetalEngine;

typedef struct {
    int width;
    int layers;
    int heads;
    int kv_heads;
    int head_dim;
    int hidden;
    int vocab;
    int is_f32;
    int linear_fmt; /* 0 = BF16, 1 = F32, 2 = Q8_0, 3 = Q4_0 */
    float rms_eps;
    int orig_max_pos;
    float llama4_beta;
} NdMetalModelDesc;

typedef struct {
    const void *attn_norm;
    const void *wq;
    const void *wk;
    const void *wv;
    const void *wo;
    const void *ffn_norm;
    const void *w1;
    const void *w2;
    const void *w3;
} NdMetalLayerPtrs;

/* Open Metal device and compile decision-metal.metal (from shader_path). */
NdMetalEngine *nd_metal_open(const char *shader_path, char *err, size_t errcap);
void nd_metal_close(NdMetalEngine *eng);
const char *nd_metal_device_name(const NdMetalEngine *eng);

/* Upload/copy model weights into unified-memory Metal buffers. */
int nd_metal_load_weights(
    NdMetalEngine *eng,
    const NdMetalModelDesc *desc,
    const void *embed_tokens,
    const NdMetalLayerPtrs *layers,
    const void *final_norm,
    const void *lm_head,
    const float *rope_freqs,
    char *err,
    size_t errcap
);

/* Run full bidirectional or packed decision forward pass + sparse candidate readout on GPU. */
int nd_metal_forward(
    NdMetalEngine *eng,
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
