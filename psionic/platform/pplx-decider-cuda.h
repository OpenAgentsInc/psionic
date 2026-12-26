/* Firm reason: 5 (pure C11 CUDA Driver API host glue over Coax-lowered CUDA kernels via cuda-host.h for Perplexity Decider v1.3 PD-02 & PD-03; 0 .cu files). */
#ifndef PSIONIC_PPLX_DECIDER_CUDA_H
#define PSIONIC_PPLX_DECIDER_CUDA_H

#include "cuda-host.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PD_CUDA_MAX_LAYERS 64

typedef struct {
    int layers;
    int full_interval;
    int width;
    int hidden;
    int vocab;
    int readout_rows;
    int heads;
    int kv_heads;
    int head_dim;
    int rotary_dim;
    int linear_k_heads;
    int linear_v_heads;
    int linear_k_dim;
    int linear_v_dim;
    int max_tokens;
    int max_markers;
} PdGpuShape;

typedef struct {
    const float *a; /* F32 [rank, cols] or NULL */
    const float *b; /* F32 [rows, rank] or NULL */
} PdGpuLoraHost;

typedef struct {
    int is_full;
    const float *input_norm; /* F32 [width] */
    const float *post_norm;  /* F32 [width] */
    /* Linear GDN layer */
    const uint16_t *in_proj_qkv; /* BF16 [channels, width] */
    const uint16_t *in_proj_z;   /* BF16 [values, width] */
    const uint16_t *in_proj_a;   /* BF16 [v_heads, width] */
    const uint16_t *in_proj_b;   /* BF16 [v_heads, width] */
    const float    *conv1d;      /* F32 [channels * 4] */
    const float    *a_log;       /* F32 [v_heads] */
    const float    *dt_bias;     /* F32 [v_heads] */
    const float    *gdn_norm;    /* F32 [v_dim] */
    const uint16_t *out_proj;    /* BF16 [width, values] */
    /* Full attention layer */
    const uint16_t *q_proj;      /* BF16 [heads * 2 * head_dim, width] */
    const uint16_t *k_proj;      /* BF16 [kv_heads * head_dim, width] */
    const uint16_t *v_proj;      /* BF16 [kv_heads * head_dim, width] */
    const uint16_t *o_proj;      /* BF16 [width, heads * head_dim] */
    const float    *q_norm;      /* F32 [head_dim] */
    const float    *k_norm;      /* F32 [head_dim] */
    /* MLP */
    const uint16_t *gate_proj;   /* BF16 [hidden, width] */
    const uint16_t *up_proj;     /* BF16 [hidden, width] */
    const uint16_t *down_proj;   /* BF16 [width, hidden] */
    /* Optional Locate rank-64 LoRA pairs */
    PdGpuLoraHost l_in_qkv, l_in_z, l_in_a, l_in_b, l_out_proj;
    PdGpuLoraHost l_q, l_k, l_v, l_o;
    PdGpuLoraHost l_gate, l_up, l_down;
} PdGpuLayerHost;

typedef struct {
    const float *embed_locate; /* F32 [width] */
    const float *ts_w, *ts_b;  /* F32 [hw, width], [hw] */
    const float *te_w, *te_b;  /* F32 [hw, width], [hw] */
    const float *qs_w, *qs_b;  /* F32 [hw, width], [hw] */
    const float *qe_w, *qe_b;  /* F32 [hw, width], [hw] */
    const float *qp_w, *qp_b;  /* F32 [hw, width], [hw] */
    const float *thresh_w;     /* F32 [3, width] */
    const float *thresh_b;     /* F32 [3] */
    const float *width_bias;   /* F32 [32] */
    float start_bias;
    float end_bias;
} PdGpuLocateHost;

/* Matrix slot per layer: 0..4 mixer (qkv,z,a,b,out or q,k,v,o,-), 5..7 ffn (gate,up,down) */
#define PD_MAT_SLOTS_PER_LAYER 8
#define PD_MAX_MAT_SLOTS       (PD_CUDA_MAX_LAYERS * PD_MAT_SLOTS_PER_LAYER)

typedef struct {
    PcBuffer dev_buf;
    void    *pinned_host;
    size_t   bytes;
    int      rows, cols;
    int      streamed;
    PcBuffer lora_a;
    PcBuffer lora_b;
} PdCudaMatrix;

typedef struct {
    int      is_full;
    PcBuffer input_norm;
    PcBuffer post_norm;
    PcBuffer conv1d;
    PcBuffer a_log;
    PcBuffer dt_bias;
    PcBuffer gdn_norm;
    PcBuffer q_norm;
    PcBuffer k_norm;
    PdCudaMatrix mat[PD_MAT_SLOTS_PER_LAYER];
} PdCudaLayer;

typedef struct {
    int      ready;
    PdGpuShape sh;
    PcDeviceInfo dev;
    PcSpillSummary spills;
    PcModule mod;
    PcStream compute_stream;
    PcStream copy_stream;
    PcEvent  slot_ready[2];
    PcEvent  slot_free[2];
    PcBuffer stream_slot[2];
    size_t   slot_bytes;
    int      streamed_count;
    int      stream_order[PD_MAX_MAT_SLOTS];
    int      stream_order_len;

    /* Coax-lowered CUDA kernels */
    PcKernel k_dw_split, k_dw_project, k_dv_reduce;
    PcKernel k_squares, k_add_squares, k_scale, k_add, k_swiglu;
    PcKernel k_conv, k_gates, k_qk, k_scan, k_gate_norm;
    PcKernel k_embed_pplx, k_gather_rows, k_splice_rows;
    PcKernel k_f32_proj, k_lora_up_add, k_bf16_rows;
    PcKernel k_conv_isolated, k_scan_isolated;
    PcKernel k_prepare_q, k_prepare_k;
    PcKernel k_scores_nc, k_scores_iso, k_flash_pplx;
    PcKernel k_span_unary, k_span_pairs;

    /* Model weights */
    PcBuffer embed_dev;
    const uint16_t *embed_host_fallback;
    PcBuffer final_norm;
    PcBuffer readout_w;
    PdCudaLayer layers[PD_CUDA_MAX_LAYERS];

    /* Workspace buffers */
    PcBuffer ws_x0, ws_x1, ws_norm, ws_res, ws_out;
    PcBuffer ws_stage_a, ws_stage_b, ws_stage_c;
    PcBuffer ws_gates_ab, ws_ctx_state, ws_squares, ws_rope;
    PcBuffer ws_ids, ws_segs, ws_sel, ws_lora_mid, ws_logits;
    PcBuffer ws_mma_hi, ws_mma_lo, ws_mma_partial;
    int      mma_chunk_tokens;
    int      mma_partial_rows;
    PcBuffer ws_vis_pos, ws_vis_emb;
    int      vis_cap;

    /* Optional Locate LoRA + SpanHead v3 buffers */
    int      locate_loaded;
    int      lora_rank;
    float    lora_scale;
    int      head_width, max_span, proposals;
    float    start_bias, end_bias;
    PcBuffer embed_locate;
    PcBuffer sh_ts_w, sh_ts_b, sh_te_w, sh_te_b;
    PcBuffer sh_qs_w, sh_qs_b, sh_qe_w, sh_qe_b;
    PcBuffer sh_qp_w, sh_qp_b, sh_th_w, sh_th_b;
    PcBuffer sh_width_bias;
    PcBuffer sh_doc_h, sh_fld_h, sh_ts, sh_te, sh_qs, sh_qe, sh_qp, sh_th;
    PcBuffer sh_start_sc, sh_end_sc, sh_si, sh_ei, sh_pair_probs;
    int      sh_doc_cap, sh_q_cap;

    double   compile_sec;
    size_t   resident_bytes;
    size_t   streamed_bytes;
    size_t   workspace_bytes;
} PdCudaEngine;

int pd_cuda_open(
    PdCudaEngine *g,
    const PdGpuShape *sh,
    const uint16_t *embed_bf16,
    const float *final_norm_f32,
    const uint16_t *readout_bf16,
    const PdGpuLayerHost *host_layers,
    const char *cuda_src,
    size_t cuda_src_len,
    size_t vram_budget_override
);

int pd_cuda_load_locate(
    PdCudaEngine *g,
    int rank,
    float scale,
    int head_width,
    int max_span,
    int proposals,
    const PdGpuLayerHost *host_layers,
    const PdGpuLocateHost *loc
);

int pd_cuda_forward(
    PdCudaEngine *g,
    const int *ids,
    int T,
    uint8_t mode,
    const int *segs,
    const float *rope_cos_sin,
    const int *vis_pos,
    const float *vis_emb,
    int n_vis,
    int lora_on,
    const int *sel_idx,
    int n_sel,
    float *out_hidden,
    float *out_logits
);

int pd_cuda_span_head(
    PdCudaEngine *g,
    int t_doc,
    const int *state_pos,
    int n_q,
    const int *markers,
    float *out_ts,
    float *out_te,
    float *out_start_sc,
    float *out_end_sc,
    float *out_qp,
    float *out_thresh
);

int pd_cuda_span_pairs(
    PdCudaEngine *g,
    int t_doc,
    int n_q,
    int k,
    const int64_t *si,
    const int64_t *ei,
    float *out_pair_probs
);

void pd_cuda_close(PdCudaEngine *g);

#ifdef __cplusplus
}
#endif

#endif
