/* Firm reason: 5 (C/C++ platform interface for DeepSeek-V4.1 Metal 4 and CUDA .ptxb runtimes; all math, kernels, and #authority admission live in psionic/lib/deepseek/) */
#ifndef PSIONIC_DEEPSEEK_ENGINE_H
#define PSIONIC_DEEPSEEK_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DS_MAX_LAYERS     43
#define DS_KV_OWNERS      4
#define DS_INDEX_OWNERS   8
#define DS_ENGRAM_LAYERS  4
#define DS_DSPARK_LAYERS  3
#define DS_MAX_SPEC_TOK   6

/* Tensor quantization type IDs (matching psionic/lib/deepseek/quant-recipe.coax). */
enum {
    DS_QT_F32       = 0,
    DS_QT_Q8_0      = 8,
    DS_QT_Q6_K      = 14,
    DS_QT_IQ2_XXS   = 16,
    DS_QT_IQ2_XS    = 17,
    DS_QT_IQ3_XXS   = 18,
    DS_QT_IQ3_S     = 21,
    DS_QT_IQ2_S     = 22,
    DS_QT_BF16      = 30,
    DS_QT_FP4_UE8M0 = 100,
    DS_QT_FP8_UE8M0 = 101
};

typedef enum {
    DS_OK = 0,
    DS_ERR_ABSENT = 1,
    DS_ERR_ARG = 2,
    DS_ERR_ADMIT = 3,
    DS_ERR_COMPILE = 4,
    DS_ERR_MEMORY = 5,
    DS_ERR_DEVICE = 6,
    DS_ERR_IO = 7
} DsStatus;

typedef enum {
    DS_ROLE_COLOCATED   = 0,
    DS_ROLE_PREFILL_L20 = 1,
    DS_ROLE_DECODE      = 2,
    DS_ROLE_PP_STAGE    = 3
} DsRole;

typedef struct {
    int layers;             /* 40 in DeepSeek-V4.1-Flash */
    int dim;                /* multiple of 256 (5120 in V4.1-1214, 4096 in 1017, 256 in fast parity) */
    int q_heads;            /* 64 in V4.1 */
    int head_dim;           /* 512 (or 128/256<=512, multiple of 32, >= rope_dim) */
    int rope_dim;           /* 64 (even, <= idx_dim <= head_dim) */
    int idx_heads;          /* 32 */
    int idx_dim;            /* 128 (multiple of 32, <= 256) */
    int win_cap;            /* 128 circular sliding-window capacity */
    int block_size;         /* 8 in V4.1-1214 (or 64 in 1017) candidate block size */
    int keep_blocks;        /* 2048 in V4.1-1214 (or 32 in 1017) candidate blocks kept at layer 20 */
    int topk;               /* <= 2048 sparse compressed tokens selected (512 in V4.1) */
    int n_experts;          /* <= 384 routed experts per MoE layer */
    int top_k;              /* 6 in V4.1-1214, 8 in 1017 */
    int inter;              /* multiple of 32 MoE intermediate width (2304 in 1214) */
    int shared_inter;       /* multiple of 32 shared-expert width (2304 in 1214) */
    int vocab;              /* 129280 in V4.1 */
    int max_seq;            /* max sequence length */
    int max_chunk;          /* max prefill chunk tokens (e.g. 256) */
    float route_scale;      /* V4.1 routed weight scale (1.5f in 1214, 2.5f in 1017) */
    float swiglu_clamp;     /* 10.0f for V4.1 clamped SwiGLU */

    int kv_sources[DS_KV_OWNERS];        /* {2, 8, 14, 20} */
    int candidate_source;                /* 20 */
    int ratios[DS_MAX_LAYERS];           /* 0 for L0..1, 2 for L2..19, 1 for L20..39 in 1214 */
    int kv_owner_of_layer[DS_MAX_LAYERS];/* -1 for L0..1, 0..3 index into kv_sources */
    int engram_layers[DS_ENGRAM_LAYERS]; /* {1, 14, -1, -1} in 1214 */
    int engram_rows_total;               /* rows in each Engram host table (fallback when per_slot==0) */
    int engram_qtype;                    /* DS_QT_Q6_K (210B/row) or DS_QT_FP8_UE8M0 (264B/row) */

    int vram_slots_per_layer;            /* Ch 96 hot-expert VRAM cache slots (0..n_experts) */
    int role;                            /* DsRole: COLOCATED (0), PREFILL_L20 (1), DECODE (2), PP_STAGE (3) */

    /* DeepSeek-V4.1-Flash-1214 LoRA MLA, shared 8-owner Indexer, PP=4 stage slice & 3-layer DSpark MTP. */
    int q_lora_rank;                     /* 0 for unsplit wq, 1280 in 1214 */
    int has_kv_norm;                     /* 0 or 1 (kv_norm after wkv in 1214) */
    int o_groups;                        /* 0 for unsplit wo, 8 in 1214 */
    int o_lora_rank;                     /* 1024 in 1214 */
    int idx_uses_qrn;                    /* 1 when indexer.wq_b projects q_norm(wq_a(x)) [1280] */
    int use_shared_idx_owners;           /* 1 in 1214 ({2,8,14,20,24,28,32,36} share picks across layers) */
    int index_sources[DS_INDEX_OWNERS];  /* {2, 8, 14, 20, 24, 28, 32, 36} */
    int index_owner_of_layer[DS_MAX_LAYERS]; /* -1 or 0..7 index into index_sources */
    int engram_rows_per_slot[2];         /* {384006168, 384016682} in 1214 */

    int layer_start;                     /* inclusive first layer on this process (0 for colocated) */
    int layer_end;                       /* exclusive end layer on this process (0 => layers) */
    int has_embed;                       /* 1 on Stage 0, Stage 3 (for MTP), and colocated */
    int has_readout;                     /* 1 on Stage 3 and colocated */

    int dspark_layers;                   /* 0 or 3 (mtp.0..2) */
    int dspark_block_size;               /* 5 */
    int dspark_noise_token;              /* 128799 */
    int dspark_n_experts;                /* 128 */
    int dspark_top_k;                    /* 3 */
    int dspark_markov_rank;              /* 256 */
    float maya_tail_miss_thresh;         /* >0 on Maya-S: absorb cold tail misses below share & freeze boot slots */
    char cold_cache_dir[256];            /* optional NVMe cache dir for cold IQ2_S experts */
} DsModelConfig;

typedef struct {
    int qtype;
    const void *weights;      /* 2-byte aligned weight payload */
    size_t weight_bytes;
    const uint8_t *scales;    /* optional UE8M0 scales for FP4_UE8M0 / FP8_UE8M0 */
    size_t scale_bytes;
} DsQuantMatrix;

typedef struct {
    /* 4-stream F32 Sinkhorn-20 Hyper-Connections (2 sublayers: attn=0, ffn=1). */
    const float *hc_attn_fn;      /* [24 * 4 * dim] */
    const float *hc_attn_scale;   /* [3] */
    const float *hc_attn_base;    /* [24] */
    const float *hc_ffn_fn;       /* [24 * 4 * dim] */
    const float *hc_ffn_scale;    /* [3] */
    const float *hc_ffn_base;     /* [24] */

    /* Optional host-resident Engram table + BF16 q/k gate + projection wkv [5*dim, 24*256=6144]. */
    int has_engram;
    const uint8_t *host_engram_table; /* [engram_rows_total * (210 or 264)] on host RAM/mmap */
    size_t host_engram_bytes;
    const uint16_t *engram_q_bf16;    /* [4 * dim] */
    const uint16_t *engram_k_bf16;    /* [4 * dim] */
    DsQuantMatrix engram_wkv;         /* [5 * dim, 6144] (>= 8-bit Q8_0 / FP8 / BF16) */

    /* Attention & MLA trunk (>= 8-bit enforced). */
    const uint16_t *attn_norm_bf16;   /* [dim] */
    DsQuantMatrix wq;                 /* [q_heads * head_dim, dim] */
    DsQuantMatrix wkv;                /* [head_dim, dim] */
    DsQuantMatrix wo;                 /* [dim, q_heads * head_dim] */
    const float *attn_sink_f32;       /* [q_heads] */

    /* KV Compressor owner tensors (present when layer is in kv_sources). */
    int is_kv_owner;
    DsQuantMatrix comp_wkv;           /* [head_dim, dim] */
    DsQuantMatrix comp_wgate;         /* [head_dim, dim] (used when ratio == 2) */
    const uint16_t *comp_norm_bf16;   /* [head_dim] */
    const uint16_t *idx_wk_bf16;      /* [idx_dim, head_dim] */
    const uint16_t *idx_knorm_bf16;   /* [idx_dim] */

    /* Sparse Indexer query projections (present when ratios[l] > 0). */
    int has_indexer;
    DsQuantMatrix idx_wq;             /* [idx_heads * idx_dim, dim] */
    DsQuantMatrix idx_ww;             /* [idx_heads, dim] */

    /* FFN: Dense/Shared SwiGLU + 384-Expert Routed MoE (host experts + Ch 96 VRAM hot cache). */
    const uint16_t *ffn_norm_bf16;    /* [dim] */
    DsQuantMatrix shared_w1;          /* [shared_inter, dim] */
    DsQuantMatrix shared_w3;          /* [shared_inter, dim] */
    DsQuantMatrix shared_w2;          /* [dim, shared_inter] */

    int has_moe;
    DsQuantMatrix router_gate;        /* [n_experts, dim] (>= BF16/F32) */
    const float *router_bias_f32;     /* [n_experts] */
    int qtype_routed_gu;              /* w1, w3 format (FP4_UE8M0 or IQ2/IQ3) */
    int qtype_routed_dn;              /* w2 format (FP4_UE8M0 or IQ2/IQ3) */
    size_t expert_stride_bytes;       /* bytes per single expert (w1 + w3 + w2 packed) */
    size_t expert_scale_stride;       /* UE8M0 scale bytes per single expert (0 for IQ*) */
    size_t w3_byte_off;
    size_t w3_scale_off;
    size_t w2_byte_off;
    size_t w2_scale_off;
    const uint8_t *host_experts_w;    /* [n_experts * expert_stride_bytes] in host DDR5/mmap */
    const uint8_t *host_experts_sc;   /* [n_experts * expert_scale_stride] in host DDR5/mmap */
    const uint16_t *initial_heat;     /* optional [n_experts] profile heat for Ch 96 seeding */

    /* DeepSeek-V4.1-Flash-1214 LoRA MLA + split FP8_UE8M0 Engram scales (zero/NULL on 1017). */
    const uint8_t *host_engram_scales;/* optional [rows * 8] UE8M0 scales when safetensors unmerged */
    size_t host_engram_scales_bytes;
    DsQuantMatrix wq_a;               /* [q_lora_rank, dim] */
    const uint16_t *q_norm_bf16;      /* [q_lora_rank] */
    DsQuantMatrix wq_b;               /* [q_heads * head_dim, q_lora_rank] */
    const uint16_t *kv_norm_bf16;     /* [head_dim] */
    DsQuantMatrix wo_a;               /* [o_groups * o_lora_rank, (q_heads * head_dim) / o_groups] */
    DsQuantMatrix wo_b;               /* [dim, o_groups * o_lora_rank] */
} DsLayerWeights;

typedef struct {
    DsQuantMatrix embed;              /* [vocab, dim] (>= 8-bit BF16 / Q8_0 / F32) */
    const uint16_t *final_norm_bf16;  /* [dim] */
    DsQuantMatrix lm_head;            /* [vocab, dim] (>= 8-bit BF16 / Q8_0 / F32) */
    DsLayerWeights layers[DS_MAX_LAYERS];

    /* Precomputed #authority sparse-rope.coax [max_seq * rope_dim] [cos, sin] tables. */
    const float *rope_win_cs;
    const float *rope_comp_cs;

    /* Optional 129,280 -> 99,092 compressed token map (`engram-map.u32`) + 3-layer DSpark MTP. */
    const uint32_t *engram_token_map;
    DsLayerWeights dspark_layers[DS_DSPARK_LAYERS];
    DsQuantMatrix dspark_main_proj;           /* [dim, 3 * dim] */
    const uint16_t *dspark_main_norm_bf16;    /* [dim] */
    const uint16_t *dspark_final_norm_bf16;   /* [dim] */
    const uint16_t *dspark_markov_embed_bf16; /* [vocab * dspark_markov_rank] */
    DsQuantMatrix dspark_markov_head;         /* [vocab, dspark_markov_rank] */
    const uint16_t *dspark_conf_proj_bf16;    /* [dim + dspark_markov_rank] */
} DsModelWeights;

typedef struct DsEngine DsEngine;
typedef struct DsSnapshot DsSnapshot;

typedef struct {
    uint64_t prefill_tokens_total;
    uint64_t skipped_layer_tokens;
    uint64_t executed_layer_tokens;
    uint64_t hot_cache_hits;
    uint64_t hot_cache_misses;
    int last_prompt_skip_active;
    int last_tail_start;
    size_t gpu_weight_bytes;
    size_t gpu_total_alloc_bytes;
} DsEngineStats;

void ds_default_v41_topology(DsModelConfig *cfg);
void ds_default_v41_1214_topology(DsModelConfig *cfg);
size_t ds_quant_row_bytes(int qtype, int cols);
void ds_fill_iq_grids_u32(uint32_t out_words[4384]);
const char *ds_role_name(int role);
int ds_parse_role(const char *s, int *out_role);

/* Backend lifecycle & execution (implemented by deepseek-metal.c on macOS and deepseek-cuda.c on Linux/CUDA). */
const char *ds_backend_name(void);
const char *ds_last_error(void);
DsStatus ds_gpu_prewarm(void);

DsStatus ds_engine_open(
    const DsModelConfig *cfg,
    const DsModelWeights *weights,
    const void *kernel_image,      /* Metal: MSL text; CUDA: .ptxb binary or .cu text */
    size_t kernel_image_bytes,
    DsEngine **out_engine
);

void ds_engine_close(DsEngine *eng);
DsStatus ds_engine_reset(DsEngine *eng);
int ds_engine_seq_len(const DsEngine *eng);
int ds_engine_role(const DsEngine *eng);
void ds_engine_memory_bytes(const DsEngine *eng, size_t *out_weight_bytes, size_t *out_total_alloc_bytes);
void ds_engine_stats(const DsEngine *eng, DsEngineStats *out_stats);

/* Prefill `n_tokens` starting at current `seq_len`.
   When `enable_prompt_skip != 0` and `seq_len == 0` and `n_tokens > 2414` (generalized to
   `(layers - 1 - candidate_source) * (win_cap - 1) + 1`), layers `(candidate_source + 1)..<layers`
   skip prefix positions `< n_tokens - suffix_tokens` and produce 0-ULP bit-identical logits! */
DsStatus ds_engine_prefill(
    DsEngine *eng,
    const int32_t *token_ids,
    int n_tokens,
    int enable_prompt_skip,
    float *out_last_logits          /* [vocab] */
);

/* Single-token autoregressive decode step at current `seq_len`. */
DsStatus ds_engine_decode_step(
    DsEngine *eng,
    int32_t token_id,
    float *out_logits               /* [vocab] */
);

/* KV + compressor carry + Engram history snapshot save/restore for 4-slot LRU prefix cache. */
DsStatus ds_snapshot_create(const DsEngine *eng, DsSnapshot **out_snap);
void ds_snapshot_free(DsSnapshot *snap);
DsStatus ds_engine_save_snapshot(const DsEngine *eng, DsSnapshot *snap);
DsStatus ds_engine_restore_snapshot(DsEngine *eng, const DsSnapshot *snap);

/* Asymmetric L0..20 (`dg-split-v2`) prefix prefill pack & full-layer decode handoff (#1199). */
size_t ds_engine_prefill_v2_wire_bytes(const DsEngine *eng, int n_tokens);

DsStatus ds_engine_prefill_pack_v2(
    DsEngine *eng,
    const int32_t *token_ids,
    int n_tokens,
    int dspark_layers,
    const uint64_t weights_sha256[4],
    uint64_t salt_id,
    uint64_t request_id,
    uint8_t *out_wire,
    size_t out_wire_cap,
    size_t *out_wire_len
);

DsStatus ds_engine_receive_prefill_v2(
    DsEngine *eng,
    int dspark_layers,
    const uint64_t weights_sha256[4],
    uint64_t salt_id,
    uint64_t request_id,
    int expected_prompt_tokens,
    const uint8_t *wire,
    size_t wire_len,
    float *out_last_logits
);

/* Confidential --zdr synchronous GPU + host buffer zeroing and post-zeroing audit. */
DsStatus ds_engine_zero_zdr(DsEngine *eng);
DsStatus ds_engine_verify_zdr_clean(DsEngine *eng);

/* 3-layer DSpark MTP block-5 draft & speculative verify (0-ULP greedy bit-identity). */
DsStatus ds_engine_dspark_draft(
    DsEngine *eng,
    int32_t cur_tok,
    float conf_threshold,
    int32_t out_draft_ids[5],
    float out_conf[5],
    int *out_draft_k
);

DsStatus ds_engine_speculative_step(
    DsEngine *eng,
    int32_t cur_tok,
    const int32_t *draft_ids,
    int draft_k,
    int32_t out_emitted[DS_MAX_SPEC_TOK],
    int *out_n_emitted,
    float *out_bonus_logits
);

/* PP=4 pipeline-stage execution over #authority flash-split.coax boundary frames. */
size_t ds_engine_pp_max_frame_bytes(const DsEngine *eng, int max_batch_tokens);

DsStatus ds_engine_pp_forward(
    DsEngine *eng,
    uint64_t model_tag,
    const int32_t *token_ids,
    int n_tokens,
    int is_speculative,
    const uint8_t *in_wire,
    size_t in_wire_len,
    uint8_t *out_wire,
    size_t out_wire_cap,
    size_t *out_wire_len,
    int32_t *out_greedy_ids,
    float *out_last_logits
);

DsStatus ds_engine_pp_commit_speculative(
    DsEngine *eng,
    const int32_t *accepted_tokens,
    int n_accepted,
    int total_spec_tokens
);

/* Device VRAM query & reusable GPU Maya-S superblock quantizer (`DSK_QUANT_MAYA_SUPERBLOCK`). */
DsStatus ds_query_device_vram_bytes(size_t *out_total_bytes, int *out_unified);
DsStatus ds_gpu_reset_context(void);

typedef struct DsGpuQuantizer DsGpuQuantizer;

DsStatus ds_quantizer_open(
    const void *kernel_image,
    size_t kernel_image_bytes,
    size_t max_src_w_bytes,
    size_t max_src_sc_bytes,
    size_t max_dst_w_bytes,
    DsGpuQuantizer **out_q
);

void ds_quantizer_close(DsGpuQuantizer *q);

DsStatus ds_quantizer_run(
    DsGpuQuantizer *q,
    int rows,
    int cols,
    int src_qtype,
    int dst_qtype,
    const void *src_w,
    size_t src_w_bytes,
    const uint8_t *src_scales,
    size_t src_sc_bytes,
    const float *imp_f32, /* optional [cols], NULL when use_imp == 0 */
    void *dst_w,
    size_t dst_w_bytes
);

void ds_engine_export_layer_heat(const DsEngine *eng, int layer, uint16_t out_heat[384]);
size_t ds_gpu_vram_free_bytes(void);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_DEEPSEEK_ENGINE_H */
