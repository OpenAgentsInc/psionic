/* Firm reason: 5 (pure-C11 streaming Qwen/Qwen4-35B-A3B model.safetensors.index.json
   + multi-shard .safetensors reader, zero-HBM host-RAM mmap Layer-2 blk.1 128-shard
   3-gram PLE gather, atomic MoE-LoRA / rsLoRA + FP32 AdamW Spot preemption checkpoint
   writer/reader, and GGUF v3 --lora adapter exporter; delegates all schema, layout,
   packing, PLE hash, and GGUF extent admission to Coax #authority modules via
   psionic/platform/qwen4-train-coax.coax; zero Python). */
#ifndef PSIONIC_TPU_QWEN4_LOADER_H
#define PSIONIC_TPU_QWEN4_LOADER_H

#include "tpu-host.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PT_QWEN4_MAX_LAYERS     64
#define PT_QWEN4_MAX_DIMS       8
#define PT_QWEN4_MAX_PLE_NGRAM  4
#define PT_QWEN4_MAX_PLE_HEADS  32
#define PT_QWEN4_MAX_PLE_SHARDS 256
#define PT_QWEN4_NAME_CAP       192
#define PT_QWEN4_PLE_PAD_ID     248044

/* Safetensors element dtypes encountered in Qwen4-35B-A3B & LoRA checkpoints. */
typedef enum {
    PT_Q4_ST_UNKNOWN = 0,
    PT_Q4_ST_BF16    = 1, /* "BF16" (2 B/elem) */
    PT_Q4_ST_F32     = 2, /* "F32"  (4 B/elem) */
    PT_Q4_ST_F16     = 3, /* "F16"  (2 B/elem) */
    PT_Q4_ST_I64     = 4  /* "I64"  (8 B/elem: optional HF PLE metadata buffers) */
} PtQwen4StDtype;

/* Architecture & PLE configuration for Qwen4-35B-A3B (or scaled synthetic tests). */
typedef struct {
    int64_t  n_layer;
    int64_t  n_layer_nextn;
    int64_t  context_length;
    int64_t  n_embd;
    int64_t  n_vocab;
    int64_t  n_head;
    int64_t  n_head_kv;
    int64_t  key_length;
    int64_t  value_length;
    int64_t  rope_dim;
    int64_t  rope_sections[4];
    int64_t  n_expert;
    int64_t  n_expert_used;
    int64_t  n_ff_exp;
    int64_t  n_ff_shexp;
    int64_t  ssm_conv_kernel;
    int64_t  ssm_state_size;
    int64_t  ssm_group_count;
    int64_t  ssm_dt_rank;
    int64_t  ssm_inner_size;
    int64_t  hc_count;
    int64_t  hc_lowrank;
    int64_t  indexer_head_count;
    int64_t  indexer_key_length;
    int64_t  indexer_top_k;
    int64_t  full_attention_interval;
    bool     is_recurrent[PT_QWEN4_MAX_LAYERS];
    int64_t  compress_ratios[PT_QWEN4_MAX_LAYERS];
    int64_t  n_ple;
    int64_t  ple_layer;
    int64_t  ple_ngram_size;
    int64_t  ple_heads_per_ngram;
    int64_t  ple_conv_kernel;
    int64_t  ple_head_dim;
    int64_t  ple_eos_token_id;
    int64_t  ple_image_token_id;
    int64_t  ple_multipliers_len;
    int64_t  ple_offsets_len;
    int64_t  ple_vocabs_len;
    uint64_t ple_layer_multipliers[PT_QWEN4_MAX_PLE_NGRAM];
    uint32_t ple_head_offsets[PT_QWEN4_MAX_PLE_HEADS];
    uint32_t ple_head_vocab_sizes[PT_QWEN4_MAX_PLE_HEADS];
    int64_t  ple_rows;
    int64_t  ple_shards;         /* 128 on Qwen4-35B-A3B ([1250028, 128] BF16 per shard) */
    float    ple_embd_scale;     /* 1.0f if <= 0.0f */
    bool     vlm_hf_prefix;      /* true => model.language_model.*, false => model.* */
} PtQwen4Config;

/* Read-only mmap view of a single .safetensors shard. */
typedef struct {
    char           filename[256];
    char           full_path[1024];
    int            fd;
    size_t         file_size;
    size_t         header_len;
    size_t         data_size;
    const uint8_t *mmap_base;
    const uint8_t *data_base;
    char          *header_json;
} PtQwen4ShardMap;

/* Validated tensor descriptor bridged via safetensors-bridge.coax. */
typedef struct {
    char           name[PT_QWEN4_NAME_CAP];
    char           gguf_name[PT_QWEN4_NAME_CAP];
    int            shard_index;
    PtQwen4StDtype st_dtype;
    uint8_t        kind;         /* Q4TensorKind */
    uint8_t        param_group;  /* Q4ParamGroup (0..7) */
    uint8_t        lora_target;  /* Q4LoraTargetClass */
    uint8_t        transform;    /* Q4LayoutTransform */
    int32_t        layer;
    bool           per_expert;
    int32_t        expert_idx;
    int32_t        ple_shards;
    int32_t        shard_idx;
    int32_t        lora_rank;
    bool           lora_is_b;
    bool           trainable;
    bool           ple_mmap_frozen;
    bool           fp32_master;
    bool           fp32_ssm_state;
    bool           no_weight_decay;
    bool           tpu_transpose_2d;
    bool           is_vision_or_aux;
    int            ndims;
    int64_t        shape[PT_QWEN4_MAX_DIMS];
    uint64_t       data_offset_start;
    uint64_t       data_offset_end;
    uint64_t       num_bytes;
} PtQwen4TensorEntry;

/* Multi-shard Qwen4 Safetensors checkpoint index + converted FP32 GDN & 3D MoE buffers. */
typedef struct {
    PtQwen4Config       cfg;
    uint64_t            declared_total_bytes;
    uint64_t            observed_total_bytes;
    uint64_t            trunk_bytes;
    uint64_t            ple_mmap_bytes;      /* Host DDR5 RAM mmap bytes (~40.96 GB on 35B) */
    uint64_t            tpu_ple_hbm_bytes;   /* Strictly 0 B on Cloud TPU HBM */
    uint64_t            vision_aux_bytes;
    uint64_t            group_tensor_counts[8];
    uint64_t            group_param_counts[8];
    uint64_t            qsa_indexer_tensors;
    bool                qsa_indexer_all_frozen;
    char                base_sha256[65];
    size_t              num_shards;
    PtQwen4ShardMap    *shards;
    size_t              num_tensors;
    PtQwen4TensorEntry *tensors;
    /* Per-layer FP32 ssm_a = -exp(A_log) & dt_bias materialized via q4_ssm_a_from_hf_alog */
    bool                has_gdn_ssm_a[PT_QWEN4_MAX_LAYERS];
    float              *gdn_ssm_a_f32[PT_QWEN4_MAX_LAYERS];
    float              *gdn_dt_bias_f32[PT_QWEN4_MAX_LAYERS];
    /* Optional TPU ragged_dot stacked 3D [n_expert, cols_in, rows_out] F32 buffers */
    bool                has_packed_moe[PT_QWEN4_MAX_LAYERS];
    float              *moe_gate_tpu_3d[PT_QWEN4_MAX_LAYERS];
    float              *moe_up_tpu_3d[PT_QWEN4_MAX_LAYERS];
    float              *moe_down_tpu_3d[PT_QWEN4_MAX_LAYERS];
} PtQwen4Index;

/* Zero-HBM Host-RAM mmap Layer-2 (blk.1) 128-shard 3-gram PLE gather context. */
typedef struct {
    int64_t        ple_layer;
    int64_t        ple_shards;
    int64_t        rows_per_shard;
    int64_t        total_rows;
    int64_t        head_dim;
    int64_t        ngram_size;
    int64_t        heads_per_ngram;
    int64_t        n_heads;
    int64_t        vocab_size;
    int32_t        eos_pad_token;
    int32_t        image_token;
    float          embd_scale;
    uint64_t       multipliers[PT_QWEN4_MAX_PLE_NGRAM];
    uint32_t       head_offsets[PT_QWEN4_MAX_PLE_HEADS];
    uint32_t       head_vocab_sizes[PT_QWEN4_MAX_PLE_HEADS];
    const uint8_t *shard_ptrs[PT_QWEN4_MAX_PLE_SHARDS];
    PtQwen4StDtype shard_dtypes[PT_QWEN4_MAX_PLE_SHARDS];
    uint64_t       host_mmap_bytes;
    uint64_t       tpu_hbm_bytes; /* Always 0 */
} PtQwen4PleHost;

/* Single MoE-LoRA / rsLoRA (A, B) adapter pair descriptor pointing into flat state arrays. */
typedef struct {
    uint8_t  kind;                 /* Q4TensorKind */
    uint8_t  target_class;         /* Q4LoraTargetClass */
    int32_t  layer;
    int32_t  rank;
    int32_t  ndims;                /* 2 for dense/shared/PLE, 3 for 256-expert routed MoE */
    double   alpha;
    double   rslora_scale;         /* alpha / sqrt(rank) */
    double   effective_gguf_alpha; /* alpha * sqrt(rank) so GGUF (alpha_gguf / r) == alpha / sqrt(r) */
    int64_t  hf_a_dims[4];
    int64_t  hf_b_dims[4];
    int64_t  gguf_a_dims[4];
    int64_t  gguf_b_dims[4];
    size_t   a_elems;
    size_t   b_elems;
    size_t   offset_a;             /* Element offset into PtQwen4LoraSet.{theta,adam_m,adam_v} */
    size_t   offset_b;
    char     hf_name_a[PT_QWEN4_NAME_CAP];
    char     hf_name_b[PT_QWEN4_NAME_CAP];
    char     gguf_name_a[PT_QWEN4_NAME_CAP];
    char     gguf_name_b[PT_QWEN4_NAME_CAP];
} PtQwen4LoraPairDesc;

/* Contiguous FP32 master MoE-LoRA + AdamW (m, v) state for PJRT donation & Spot resume. */
typedef struct {
    PtQwen4Config        cfg;
    int32_t              r_attn;
    double               alpha_attn;
    int32_t              r_exp;
    double               alpha_exp;
    double               rslora_scale_attn;
    double               rslora_scale_exp;
    double               gguf_alpha_attn;
    double               gguf_alpha_exp;
    bool                 include_routed_3d;
    bool                 include_mtp;
    bool                 mtp_only;         /* Stage 6 frozen-trunk blk.40 MTP realignment */
    bool                 attn_only;        /* #1206 surgical attention-only LoRA (moe_lora=0) */
    bool                 exclude_gate;     /* #1206 exclude attn_gate / in_proj_z / gate_proj */
    size_t               num_pairs;
    PtQwen4LoraPairDesc *pairs;
    size_t               total_params;
    float               *theta_f32;        /* [total_params] FP32 master LoRA weights */
    float               *adam_m_f32;       /* [total_params] FP32 AdamW 1st moment */
    float               *adam_v_f32;       /* [total_params] FP32 AdamW 2nd moment */
} PtQwen4LoraSet;

/* Checkpoint lineage & Spot preemption resume metadata written to manifest.json. */
typedef struct {
    int64_t  step;
    int64_t  model_version;
    double   loss;
    uint64_t data_cursor;
    uint64_t rng_state;
    char     base_sha256[65];
    char     lora_sha256[65];
    char     opt_sha256[65];
    bool     has_optimizer;
} PtQwen4CheckpointMeta;

void pt_qwen4_35b_a3b_config(PtQwen4Config *cfg, bool enable_mtp);

PtStatus pt_qwen4_index_open(const char *model_dir,
                             const PtQwen4Config *cfg,
                             bool pack_experts_3d,
                             PtQwen4Index *out_idx,
                             char *err_buf,
                             size_t err_cap);

const PtQwen4TensorEntry *pt_qwen4_index_find(const PtQwen4Index *idx,
                                              const char *hf_name,
                                              const void **out_mmap_ptr);

void pt_qwen4_index_close(PtQwen4Index *idx);

PtStatus pt_qwen4_ple_bind_host(const PtQwen4Index *idx,
                                PtQwen4PleHost *out_ple,
                                char *err_buf,
                                size_t err_cap);

PtStatus pt_qwen4_ple_gather_host(const PtQwen4PleHost *ple,
                                  const int32_t *tokens,
                                  const int64_t *segment_id,
                                  const bool *state_reset,
                                  const uint8_t *is_embd,
                                  int64_t seq_len,
                                  int32_t *out_row_ids,
                                  uint16_t *out_bf16,
                                  float *out_f32,
                                  char *err_buf,
                                  size_t err_cap);

PtStatus pt_qwen4_lora_init(const PtQwen4Config *cfg,
                            int32_t r_attn,
                            double alpha_attn,
                            int32_t r_exp,
                            double alpha_exp,
                            bool include_routed_3d,
                            bool include_mtp,
                            bool mtp_only,
                            uint64_t init_seed,
                            PtQwen4LoraSet *out_lora,
                            char *err_buf,
                            size_t err_cap);

/* Initialize surgical attention-only FP32 LoRA state (#1206): targets ONLY decoder
   attention projections (linear_attn.{in_proj_qkv,out_proj}, self_attn.{q,k,v,o}_proj),
   with exclude_gate=true, r_exp=0, zero MoE/HC/PLE/MTP, validated by bi_admit_surgical_target. */
PtStatus pt_qwen4_lora_init_attn_only(const PtQwen4Config *cfg,
                                      int32_t r_attn,
                                      double alpha_attn,
                                      uint64_t init_seed,
                                      PtQwen4LoraSet *out_lora,
                                      char *err_buf,
                                      size_t err_cap);

void pt_qwen4_lora_free(PtQwen4LoraSet *lora);

PtStatus pt_qwen4_lora_sha256(const PtQwen4LoraSet *lora, char out_hex65[65]);

PtStatus pt_qwen4_save_lora_safetensors(const char *ckpt_dir,
                                        const PtQwen4LoraSet *lora,
                                        const PtQwen4CheckpointMeta *meta,
                                        char *err_buf,
                                        size_t err_cap);

PtStatus pt_qwen4_save_lora_safetensors_ex(const char *ckpt_dir,
                                           const PtQwen4LoraSet *lora,
                                           const PtQwen4CheckpointMeta *meta,
                                           bool save_optimizer,
                                           char *err_buf,
                                           size_t err_cap);

PtStatus pt_qwen4_load_lora_safetensors(const char *ckpt_dir,
                                        PtQwen4LoraSet *inout_lora,
                                        PtQwen4CheckpointMeta *out_meta,
                                        char *err_buf,
                                        size_t err_cap);

PtStatus pt_qwen4_load_lora_weights_only(const char *ckpt_dir,
                                         PtQwen4LoraSet *inout_lora,
                                         PtQwen4CheckpointMeta *out_meta,
                                         char *err_buf,
                                         size_t err_cap);

PtStatus pt_qwen4_export_lora_gguf(const char *out_gguf_path,
                                   const PtQwen4LoraSet *lora,
                                   const char *adapter_name,
                                   const PtQwen4CheckpointMeta *meta,
                                   bool export_bf16,
                                   char *err_buf,
                                   size_t err_cap);

PtStatus pt_qwen4_load_lora_gguf(const char *gguf_path,
                                 const PtQwen4Config *cfg,
                                 PtQwen4LoraSet *out_lora,
                                 double *out_gguf_alpha,
                                 char *err_buf,
                                 size_t err_cap);

/* Consolidate 3 specialist MoE-LoRA sets with base-anchor shrinkage via #authority ds_consolidate_lora_weights. */
PtStatus pt_qwen4_consolidate_loras(const PtQwen4LoraSet *spec0,
                                    const PtQwen4LoraSet *spec1,
                                    const PtQwen4LoraSet *spec2,
                                    const double mix3[3],
                                    PtQwen4LoraSet *out_lora,
                                    char *err_buf,
                                    size_t err_cap);

/* Export 2D block-diagonally fused GGUF v3 --lora sidecar compatible with psionic-qwen4-serve --lora
   (fuses hc_*_down+inject -> hc_*_down_inject, gdn_wqkv+wz -> attn_qkv_gate, gdn_beta+alpha -> ssm_beta_alpha
   via #authority ds_plan_fused_gguf_lora with exact rsLoRA B prescaling). */
PtStatus pt_qwen4_export_serve_lora_gguf(const char *out_gguf_path,
                                         const PtQwen4LoraSet *lora,
                                         const char *adapter_name,
                                         const PtQwen4CheckpointMeta *meta,
                                         bool export_bf16,
                                         bool include_mtp,
                                         char out_sha256_hex65[65],
                                         char *err_buf,
                                         size_t err_cap);

/* Export HF PEFT adapter_model.safetensors + adapter_config.json (#1206) with effective
   rsLoRA scale pre-folded into B so alpha == r, validating EVERY exported tensor via
   #authority bi_admit_surgical_target before writing disk artifacts. */
PtStatus pt_qwen4_export_peft_safetensors(const char *out_dir,
                                          const PtQwen4LoraSet *lora,
                                          const PtQwen4CheckpointMeta *meta,
                                          bool export_bf16,
                                          char out_sha256_hex65[65],
                                          char *err_buf,
                                          size_t err_cap);

/* Export GGUF v3 imatrix per-channel E[x^2] calibration importance artifact. */
PtStatus pt_qwen4_export_imatrix_gguf(const char *out_gguf_path,
                                      const char *base_sha256,
                                      int64_t n_tokens,
                                      size_t n_entries,
                                      const char *const *tensor_names,
                                      const int64_t *channel_counts,
                                      const float *const *importance_vecs,
                                      char out_sha256_hex65[65],
                                      char *err_buf,
                                      size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_TPU_QWEN4_LOADER_H */
