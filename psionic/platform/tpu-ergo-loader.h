/* Firm reason: 5 (pure-C11 streaming safetensors shard reader and TP-sharded PJRT
   uploader for Amazon-FMR/Ergo onto Cloud TPU devices; zero Python; matches exact
   tensor names, layouts, and TP sharding rules from psionic/lib/tpu/ergo-graph.coax
   and psionic/platform/ergo-tp16-fast.cu). */
#ifndef PSIONIC_TPU_ERGO_LOADER_H
#define PSIONIC_TPU_ERGO_LOADER_H

#include "tpu-host.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Exact @main input argument indices for psionic/lib/tpu/ergo-graph.coax. */
enum {
    PT_ERGO_ARG_TOK_IDS = 0,
    PT_ERGO_ARG_POS = 1,
    PT_ERGO_ARG_ROPE_COS = 2,
    PT_ERGO_ARG_ROPE_SIN = 3,
    PT_ERGO_ARG_K_LOCAL = 4,
    PT_ERGO_ARG_V_LOCAL = 5,
    PT_ERGO_ARG_K_GLOBAL = 6,
    PT_ERGO_ARG_V_GLOBAL = 7,
    PT_ERGO_ARG_TOK_EMB = 8,
    PT_ERGO_ARG_FINAL_NORM = 9,
    PT_ERGO_ARG_LM_HEAD = 10,
    PT_ERGO_ARG_L0_ATTN_NORM = 11,
    PT_ERGO_ARG_L0_WQKV = 12,
    PT_ERGO_ARG_L0_Q_NORM = 13,
    PT_ERGO_ARG_L0_K_NORM = 14,
    PT_ERGO_ARG_L0_WO = 15,
    PT_ERGO_ARG_L0_POST_ATTN = 16,
    PT_ERGO_ARG_L0_ATTN_BG = 17,
    PT_ERGO_ARG_L0_ATTN_RG = 18,
    PT_ERGO_ARG_L0_FFN_NORM = 19,
    PT_ERGO_ARG_L0_UP = 20,
    PT_ERGO_ARG_L0_DN = 21,
    PT_ERGO_ARG_L0_POST_FFN = 22,
    PT_ERGO_ARG_L0_FFN_BG = 23,
    PT_ERGO_ARG_L0_FFN_RG = 24,
    PT_ERGO_ARG_M_ATTN_NORM = 25,
    PT_ERGO_ARG_M_WQKV = 26,
    PT_ERGO_ARG_M_Q_NORM = 27,
    PT_ERGO_ARG_M_K_NORM = 28,
    PT_ERGO_ARG_M_WO = 29,
    PT_ERGO_ARG_M_POST_ATTN = 30,
    PT_ERGO_ARG_M_ATTN_BG = 31,
    PT_ERGO_ARG_M_ATTN_RG = 32,
    PT_ERGO_ARG_M_FFN_NORM = 33,
    PT_ERGO_ARG_M_ROUTER_W = 34,
    PT_ERGO_ARG_M_ROUTER_B = 35,
    PT_ERGO_ARG_M_UP_P = 36,
    PT_ERGO_ARG_M_UP_S = 37,
    PT_ERGO_ARG_M_DN_P = 38,
    PT_ERGO_ARG_M_DN_S = 39,
    PT_ERGO_ARG_M_ENORM = 40,
    PT_ERGO_ARG_M_SH_UP = 41,
    PT_ERGO_ARG_M_SH_DN = 42,
    PT_ERGO_ARG_M_SH_NORM = 43,
    PT_ERGO_ARG_M_POST_FFN = 44,
    PT_ERGO_ARG_M_FFN_BG = 45,
    PT_ERGO_ARG_M_FFN_RG = 46,
    PT_ERGO_NUM_ARGS = 47
};

typedef struct {
    int64_t n_layers;        /* 2..64 (layer 0 dense, layers 1..n_layers-1 MoE) */
    int64_t hidden;          /* 8192 */
    int64_t q_heads;         /* 64 */
    int64_t kv_heads;        /* 8 */
    int64_t head_dim;        /* 128 */
    int64_t dense_inter;     /* 32768 */
    int64_t moe_inter;       /* 4096 */
    int64_t shared_inter;    /* 8192 */
    int64_t experts;         /* 256 */
    int64_t vocab;           /* 262144 */
    int64_t local_window;    /* 512 */
    int64_t global_every;    /* 4 */
    int64_t max_global_seq;  /* e.g. 2048 */
    int64_t tp_ways;         /* 1..64 addressable PJRT devices */
    double rope_theta;       /* 1000000.0 (if <= 0, defaults to 1000000.0) */
} PtErgoLoaderConfig;

typedef struct {
    int64_t local_kv_cap;               /* <= 0 defaults to cfg->local_window */
    const PtMemoryLayout *param_layouts;/* optional [num_param_layouts] indexed by PT_ERGO_ARG_* */
    size_t num_param_layouts;
    const int *replica_for_local_dev;   /* optional [num_local_devs] logical replica IDs 0..global_replicas-1 */
    size_t num_local_devs;              /* 0 => single-host (num_local_devs = global_replicas, identity) */
    bool skip_kv_caches;                /* optional: skip initial KV alloc if caller resets later */
    bool mxfp4_f4_direct;               /* true => upload m_up_p/m_dn_p as native PJRT_Buffer_Type_F4E2M1FN */
    bool mxfp4_f8e5m2_ep;               /* true => lossless 2^6-biased f8E5M2 NN EP weights + col-sharded sh_dn */
    int64_t ep_ways;                    /* global replicas for EP MoE (0 or tp_ways => pure TP; e.g. 64/128/256) */
    bool bf16_kv;                       /* true => allocate/upload Ergo KV caches in BF16 instead of F32 */
    bool fp8_dense;                     /* true => 2^5-biased f8E4M3FN dense/attn/shared/lm_head weights */
} PtErgoLoadOptions;

typedef struct {
    PtErgoLoaderConfig cfg;
    int64_t local_kv_cap;                       /* allocated local KV ring capacity (>= local_window) */
    int64_t ep_ways;                            /* global EP replica count (defaults to cfg.tp_ways) */
    bool bf16_kv;                               /* true => KV caches stored in BF16 */
    bool mxfp4_f8e5m2_ep;                       /* true => MoE weights uploaded as NN f8E5M2 EP */
    bool fp8_dense;                             /* true => dense/attn/shared/lm_head uploaded as f8E4M3FN */
    uint64_t f8e5m2_overflow_count;             /* count of MXFP4 values clamped at f8E5M2 max (expect 0) */
    uint64_t f8e4m3_overflow_count;             /* count of BF16 weights clamped at f8E4M3FN 448/32=14.0 */
    size_t num_local_devs;                      /* local addressable device count (<= ep_ways) */
    PtReplicatedBuffer slots[PT_ERGO_NUM_ARGS]; /* slots 2..46 populated on load */
    PtMemoryLayout kv_layouts[4];               /* optional saved layouts for slots 4..7 */
    size_t bytes_per_device;                    /* total weight+rope+KV bytes uploaded/dev */
    double load_seconds;
} PtErgoModel;

/* Exact slot indices for Amazon-FMR/Ergo-dspark (matches ergo_dspark_multicycle args 49..62
   for slots 0..13 and dspark_draft_b8 args 9..21 for slots 1..13). */
enum {
    PT_DSPARK_SLOT_FC = 0,           /* [5, h_loc, hidden] BF16 */
    PT_DSPARK_SLOT_HIDDEN_NORM = 1,  /* [hidden] F32 */
    PT_DSPARK_SLOT_NORM = 2,         /* [hidden] F32 */
    PT_DSPARK_SLOT_MARKOV_W1 = 3,    /* [vl, markov_rank] BF16 */
    PT_DSPARK_SLOT_MARKOV_W2 = 4,    /* [vl, markov_rank] BF16 */
    PT_DSPARK_SLOT_IN_NORM = 5,      /* [ds_layers, hidden] F32 */
    PT_DSPARK_SLOT_POST_NORM = 6,    /* [ds_layers, hidden] F32 */
    PT_DSPARK_SLOT_Q_NORM = 7,       /* [ds_layers, head_dim] F32 */
    PT_DSPARK_SLOT_K_NORM = 8,       /* [ds_layers, head_dim] F32 */
    PT_DSPARK_SLOT_WQKV = 9,         /* [ds_layers, qkv_loc, hidden] BF16 */
    PT_DSPARK_SLOT_WO = 10,          /* [ds_layers, hidden, q_loc] BF16 */
    PT_DSPARK_SLOT_WGATE = 11,       /* [ds_layers, ds_loc, hidden] BF16 */
    PT_DSPARK_SLOT_WUP = 12,         /* [ds_layers, ds_loc, hidden] BF16 */
    PT_DSPARK_SLOT_WDOWN = 13,       /* [ds_layers, hidden, ds_loc] BF16 */
    PT_DSPARK_SLOT_K_CACHE = 14,     /* [ds_layers, max_seq, kvh_loc, head_dim] F32 */
    PT_DSPARK_SLOT_V_CACHE = 15,     /* [ds_layers, max_seq, kvh_loc, head_dim] F32 */
    PT_DSPARK_NUM_SLOTS = 16
};

typedef struct {
    int64_t ds_layers;       /* 5 */
    int64_t hidden;          /* 8192 */
    int64_t q_heads;         /* 64 */
    int64_t kv_heads;        /* 8 */
    int64_t head_dim;        /* 128 */
    int64_t ds_inter;        /* 16384 */
    int64_t markov_rank;     /* 256 */
    int64_t vocab;           /* 262144 */
    int64_t max_seq;         /* matches Ergo max_global_seq */
    int64_t tp_ways;         /* 1..64 global TP degree */
} PtDsparkLoaderConfig;

typedef struct {
    const PtMemoryLayout *slot_layouts; /* optional [num_slot_layouts] indexed by PT_DSPARK_SLOT_* */
    size_t num_slot_layouts;
    const int *replica_for_local_dev;   /* optional [num_local_devs] logical replica IDs 0..ep_ways-1 */
    size_t num_local_devs;              /* 0 => single-host (num_local_devs = cfg->tp_ways, identity) */
    int64_t ep_ways;                    /* global replica count when > cfg->tp_ways (uses rep % tp_ways) */
    bool bf16_kv;                       /* true => DSpark KV caches in BF16 instead of F32 */
    bool replicate_markov_w1;           /* true => upload full [vocab, R] BF16 markov_w1 replicated */
    bool fp8_dspark;                    /* true => unbiased IEEE f8E4M3FN DSpark layer weights (max=448.0) */
} PtDsparkLoadOptions;

typedef struct {
    PtDsparkLoaderConfig cfg;
    bool bf16_kv;
    bool fp8_dspark;
    uint64_t f8e4m3_overflow_count;
    size_t num_local_devs;
    PtReplicatedBuffer slots[PT_DSPARK_NUM_SLOTS];
    PtMemoryLayout kv_layouts[2];       /* optional saved layouts for K/V caches */
    size_t bytes_per_device;
    double load_seconds;
} PtDsparkModel;

/* Bit-exact MXFP4 (E2M1 nibble + UE8M0 scale) -> 2^6-biased f8E5M2 conversion (shift=6,
   unscale dot output by 2^-6 = 0.015625f). Returns encoded f8E5M2 byte; sets *overflow=1 on clamp. */
uint8_t pt_ergo_mxfp4_to_f8e5m2_bias6(uint8_t nibble, uint8_t ue8m0_scale, int *overflow);
float pt_ergo_f8e5m2_to_f32(uint8_t f8);

/* Exact round-to-nearest-even BF16 -> IEEE f8E4M3FN conversion (never emits NaN 0x7F/0xFF).
   bias5 scales by 2^5 (max 14.0, unscale by 0.03125f) for Ergo dense weights;
   unbiased uses scale 1.0 (max 448.0, no unscale) for DSpark weights. */
uint8_t pt_ergo_bf16_to_f8e4m3_bias5(uint16_t bf16, int *overflow);
uint8_t pt_ergo_bf16_to_f8e4m3_unbiased(uint16_t bf16, int *overflow);
float pt_ergo_f8e4m3_to_f32(uint8_t f8);

/* Precompute F32 branch_gate & residual_gate from F32 residual.scale in float64. */
void pt_ergo_precompute_residual_gate(const float *weight, size_t n,
                                      float *out_bg, float *out_rg);

/* Precompute interleaved RoPE cos/sin tables [max_seq, head_dim/2] in float64 -> F32. */
void pt_ergo_precompute_rope(int64_t max_seq, int64_t head_dim, double rope_theta,
                             float *out_cos, float *out_sin);

/* Stream Amazon-FMR/Ergo safetensors shards from model_dir directly onto TPU PJRT
   devices, with optional compiled-layout zero-copy upload, custom local_kv_cap,
   and multi-host replica subset sharding. Zero Python. */
PtStatus pt_ergo_load_safetensors_ex(const char *model_dir, const PtErgoLoaderConfig *cfg,
                                     const PtErgoLoadOptions *opts, PtErgoModel *out,
                                     char *err_buf, size_t err_cap);

/* Convenience M2 wrapper: single-host identity replicas, default layouts, local_kv_cap = local_window. */
PtStatus pt_ergo_load_safetensors(const char *model_dir, const PtErgoLoaderConfig *cfg,
                                  PtErgoModel *out, char *err_buf, size_t err_cap);

/* Zero-reset Ergo KV caches (slots 4..7) without reloading weights. */
PtStatus pt_ergo_reset_kv_caches(PtErgoModel *model);

/* Destroy all replicated device buffers owned by model. */
PtStatus pt_ergo_model_destroy(PtErgoModel *model);

/* Stream Amazon-FMR/Ergo-dspark model.safetensors from dspark_dir onto TPU devices. Zero Python. */
PtStatus pt_dspark_load_safetensors(const char *dspark_dir, const PtDsparkLoaderConfig *cfg,
                                    const PtDsparkLoadOptions *opts, PtDsparkModel *out,
                                    char *err_buf, size_t err_cap);

/* Zero-reset DSpark KV caches (slots 14..15) without reloading weights. */
PtStatus pt_dspark_reset_kv_caches(PtDsparkModel *model);

/* Destroy all replicated device buffers owned by DSpark model. */
PtStatus pt_dspark_model_destroy(PtDsparkModel *model);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_TPU_ERGO_LOADER_H */
