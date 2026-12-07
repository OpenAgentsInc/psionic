/* GGUF v3 single-file & multi-shard loader, qwen4exp metadata/tensor schema,
   universal GGML CPU row dequantizer, companion MTP & mmproj attachment, and
   host-lazy mmap 20B PLE gather for Psionic Qwen4. */
#ifndef PSIONIC_QWEN4_GGUF_H
#define PSIONIC_QWEN4_GGUF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QWEN4_GGML_F32     0u
#define QWEN4_GGML_F16     1u
#define QWEN4_GGML_Q4_0    2u
#define QWEN4_GGML_Q4_1    3u
#define QWEN4_GGML_Q5_0    6u
#define QWEN4_GGML_Q5_1    7u
#define QWEN4_GGML_Q8_0    8u
#define QWEN4_GGML_Q2_K    10u
#define QWEN4_GGML_Q3_K    11u
#define QWEN4_GGML_Q4_K    12u
#define QWEN4_GGML_Q5_K    13u
#define QWEN4_GGML_Q6_K    14u
#define QWEN4_GGML_IQ2_XXS 16u
#define QWEN4_GGML_IQ2_XS  17u
#define QWEN4_GGML_IQ3_XXS 18u
#define QWEN4_GGML_IQ4_NL  20u
#define QWEN4_GGML_IQ3_S   21u
#define QWEN4_GGML_IQ2_S   22u
#define QWEN4_GGML_IQ4_XS  23u
#define QWEN4_GGML_BF16    30u
#define QWEN4_GGML_Q4_S4   31u

#define QWEN4_TYPE_Q4_K    QWEN4_GGML_Q4_K

#define QWEN4_MAX_LAYERS     64
#define QWEN4_MAX_SHARDS     16
#define QWEN4_MAX_PLE_NGRAM  4
#define QWEN4_MAX_PLE_HEADS  32
#define QWEN4_MAX_VIS_LAYERS 64

/* Packed 32-bit offsets inside qwen4_type_grid_table() (4,384 uint32_t = 17,536 B). */
#define QWEN4_GRID_OFF_IQ2XXS 0u
#define QWEN4_GRID_OFF_IQ2XS  512u
#define QWEN4_GRID_OFF_IQ2S   1536u
#define QWEN4_GRID_OFF_IQ3XXS 3584u
#define QWEN4_GRID_OFF_IQ3S   3840u
#define QWEN4_GRID_OFF_KSIGNS 4352u
#define QWEN4_GRID_TOTAL_U32  4384u

/* Deterministic admission & refusal codes (0..18 match Qwen4AdmitStatus in gguf-admit.coax). */
typedef enum {
    QWEN4_ADMIT_OK                 = 0,
    QWEN4_ADMIT_BAD_GGUF_VERSION   = 1,
    QWEN4_ADMIT_BAD_ARCH           = 2,
    QWEN4_ADMIT_BAD_SHARDS         = 3,
    QWEN4_ADMIT_BAD_LAYERS         = 4,
    QWEN4_ADMIT_BAD_DIMS           = 5,
    QWEN4_ADMIT_BAD_ATTN           = 6,
    QWEN4_ADMIT_BAD_ROPE           = 7,
    QWEN4_ADMIT_BAD_SSM            = 8,
    QWEN4_ADMIT_BAD_MOE            = 9,
    QWEN4_ADMIT_BAD_HC             = 10,
    QWEN4_ADMIT_BAD_INDEXER        = 11,
    QWEN4_ADMIT_BAD_COMPRESS_RATIO = 12,
    QWEN4_ADMIT_BAD_MTP            = 13,
    QWEN4_ADMIT_BAD_PLE_COUNT      = 14,
    QWEN4_ADMIT_BAD_PLE_LAYER      = 15,
    QWEN4_ADMIT_BAD_PLE_HPARAMS    = 16,
    QWEN4_ADMIT_BAD_PLE_RANGE      = 17,
    QWEN4_ADMIT_BAD_TENSOR_EXTENT  = 18,
    QWEN4_ADMIT_BAD_TENSOR_SCHEMA  = 19,
    QWEN4_ADMIT_BAD_MMPROJ         = 20,
    QWEN4_ADMIT_IO                 = 21
} Qwen4AdmitCode;

typedef enum {
    QWEN4_BUDGET_OK            = 0,
    QWEN4_BUDGET_SHAPE         = 1,
    QWEN4_BUDGET_GPU_EXCEEDED  = 2,
    QWEN4_BUDGET_MMAP_EXCEEDED = 3
} Qwen4BudgetCode;

typedef struct {
    char     path[1024];
    uint8_t *map;
    size_t   file_size;
    size_t   map_size;
    uint64_t data_offset;
    uint64_t alignment;
    uint64_t n_tensors;
    uint64_t n_kv;
    uint32_t version;
    uint32_t split_no;
    uint32_t split_count;
    uint32_t split_tensors_count;
    int      has_split_count;
} Qwen4Shard;

typedef struct {
    const uint8_t *data;       /* Direct pointer into shard mmap (NULL in header_only mode if truncated) */
    uint64_t       offset;     /* Absolute byte offset from start of shard file */
    uint64_t       rel_offset; /* Relative byte offset from shard data_offset */
    uint64_t       nbytes;
    uint32_t       type;
    uint32_t       ndims;
    uint64_t       dims[4];
    int32_t        shard_idx;  /* Index in g->shards[], -1 for companion mtp_shard, -2 for mmproj */
    int            host_lazy;  /* 1 for per_layer_token_embd (never uploaded to GPU VRAM) */
    int            present;
} Qwen4Tensor;

typedef struct {
    Qwen4Tensor eh_proj;
    Qwen4Tensor enorm;
    Qwen4Tensor hnorm;
    Qwen4Tensor hc_head_norm;
    Qwen4Tensor hc_head_down;
    Qwen4Tensor hc_head_up;
} Qwen4NextNTensors;

typedef struct {
    /* Hyper-connection stream mixers (before attention/SSM and before MoE/FFN) */
    Qwen4Tensor hc_attn_norm;
    Qwen4Tensor hc_attn_up;
    Qwen4Tensor hc_attn_down_inject;
    Qwen4Tensor hc_attn_down;
    Qwen4Tensor hc_attn_inject;
    Qwen4Tensor hc_ffn_norm;
    Qwen4Tensor hc_ffn_up;
    Qwen4Tensor hc_ffn_down_inject;
    Qwen4Tensor hc_ffn_down;
    Qwen4Tensor hc_ffn_inject;

    /* Recurrent linear-attention (Gated DeltaNet SSM) tensors */
    Qwen4Tensor attn_qkv_gate;
    Qwen4Tensor attn_qkv;      /* Also holds merged full-attn QKV if unsplit */
    Qwen4Tensor attn_gate;
    Qwen4Tensor ssm_a;
    Qwen4Tensor ssm_beta_alpha;
    Qwen4Tensor ssm_beta;
    Qwen4Tensor ssm_alpha;
    Qwen4Tensor ssm_conv1d;
    Qwen4Tensor ssm_dt_bias;
    Qwen4Tensor ssm_norm;
    Qwen4Tensor ssm_out;

    /* Full-attention QSA + k-pool lightning indexer tensors */
    Qwen4Tensor attn_q;
    Qwen4Tensor attn_k;
    Qwen4Tensor attn_v;
    Qwen4Tensor attn_output;
    Qwen4Tensor attn_q_norm;
    Qwen4Tensor attn_k_norm;
    Qwen4Tensor indexer_q_proj;
    Qwen4Tensor indexer_k_proj;
    Qwen4Tensor indexer_q_norm;
    Qwen4Tensor indexer_k_norm;

    /* PLE sub-block tensors (only present on ple_layer, e.g. blk.1.*) */
    Qwen4Tensor ple_conv1d;
    Qwen4Tensor ple_key;
    Qwen4Tensor ple_value;
    Qwen4Tensor ple_norm_conv;
    Qwen4Tensor ple_norm_key;
    Qwen4Tensor ple_norm_query;

    /* MoE routed + sigmoid-gated shared expert (or dense FFN when n_expert == 0) */
    Qwen4Tensor ffn_gate_inp;
    Qwen4Tensor ffn_gate_exps;
    Qwen4Tensor ffn_up_exps;
    Qwen4Tensor ffn_gate_up_exps;
    Qwen4Tensor ffn_down_exps;
    Qwen4Tensor ffn_gate_inp_shexp;
    Qwen4Tensor ffn_gate_shexp;
    Qwen4Tensor ffn_up_shexp;
    Qwen4Tensor ffn_down_shexp;
    Qwen4Tensor ffn_gate;
    Qwen4Tensor ffn_up;
    Qwen4Tensor ffn_down;

    /* Optional NextN MTP head tensors (on layer il == n_layer, e.g. blk.40.nextn.*) */
    Qwen4NextNTensors nextn;
} Qwen4LayerTensors;

typedef struct {
    int64_t  n_layer;            /* Trunk blocks (e.g. 40) */
    int64_t  n_layer_nextn;      /* MTP NextN blocks (0 or 1) */
    int64_t  n_layer_all;        /* block_count = n_layer + n_layer_nextn */
    int64_t  context_length;
    int64_t  n_embd;
    int64_t  n_vocab;
    int64_t  n_head;
    int64_t  n_head_kv;
    int64_t  key_length;
    int64_t  value_length;
    float    rms_eps;
    int64_t  rope_dim;
    float    rope_freq_base;
    int64_t  rope_sections[4];
    int64_t  n_expert;
    int64_t  n_expert_used;
    int64_t  n_ff_exp;
    int64_t  n_ff_exp_arr[QWEN4_MAX_LAYERS];
    int64_t  n_ff_shexp;
    float    expert_weights_scale;
    int      has_expert_weights_scale;
    int64_t  ssm_conv_kernel;
    int64_t  ssm_state_size;
    int64_t  ssm_group_count;
    int64_t  ssm_dt_rank;
    int64_t  ssm_inner_size;
    int64_t  full_attention_interval;
    uint8_t  is_recurrent[QWEN4_MAX_LAYERS];
    int64_t  hc_count;
    int64_t  hc_lowrank;
    int64_t  hc_dim;
    int64_t  indexer_head_count;
    int64_t  indexer_key_length;
    int64_t  indexer_top_k;
    int64_t  compress_ratios[QWEN4_MAX_LAYERS];
    int64_t  indexer_kpool;
    int64_t  n_ple;
    int64_t  ple_layer;          /* 0-based layer index (1 for blk.1.*), or -1 if n_ple == 0 */
    int64_t  ple_ngram_size;
    int64_t  ple_heads_per_ngram;
    int64_t  ple_n_heads;
    int64_t  ple_conv_kernel;
    int64_t  ple_head_dim;
    int64_t  ple_eos_token_id;
    int64_t  ple_image_token_id;
    int32_t  ple_embd_token;
    uint64_t ple_layer_multipliers[QWEN4_MAX_PLE_NGRAM];
    uint32_t ple_head_offsets[QWEN4_MAX_PLE_HEADS];
    uint32_t ple_head_vocab_sizes[QWEN4_MAX_PLE_HEADS];
    int64_t  ple_min_rows;
    int64_t  ple_rows;
    float    ple_embd_scale;

    /* General & tokenizer metadata */
    char     name[128];
    char     size_label[64];
    char     tokenizer_model[64];
    char     tokenizer_pre[64];
    const char *chat_template;   /* Zero-copy view into shard[0] mmap (not NUL-terminated; use len) */
    uint64_t chat_template_len;
    int32_t  eos_token_id;
    int32_t  padding_token_id;
    int      add_bos_token;
    int      add_eos_token;
    uint32_t file_type;
} Qwen4GGUFHParams;

typedef struct {
    const char *text;            /* Zero-copy view into shard[0] mmap */
    uint32_t    len;
    int32_t     type;
} Qwen4VocabEntry;

typedef struct {
    Qwen4Tensor ln1_weight;
    Qwen4Tensor ln1_bias;
    Qwen4Tensor ln2_weight;
    Qwen4Tensor ln2_bias;
    Qwen4Tensor attn_qkv_weight;
    Qwen4Tensor attn_qkv_bias;
    Qwen4Tensor attn_q_weight;
    Qwen4Tensor attn_q_bias;
    Qwen4Tensor attn_k_weight;
    Qwen4Tensor attn_k_bias;
    Qwen4Tensor attn_v_weight;
    Qwen4Tensor attn_v_bias;
    Qwen4Tensor attn_out_weight;
    Qwen4Tensor attn_out_bias;
    Qwen4Tensor ffn_up_weight;
    Qwen4Tensor ffn_up_bias;
    Qwen4Tensor ffn_down_weight;
    Qwen4Tensor ffn_down_bias;
} Qwen4VisionLayerTensors;

typedef struct {
    int      has_vision_encoder;
    int      use_gelu;
    char     projector_type[64];
    int64_t  projection_dim;
    int64_t  image_size;
    int64_t  patch_size;
    int64_t  embedding_length;
    int64_t  feed_forward_length;
    int64_t  block_count;
    int64_t  head_count;
    int64_t  spatial_merge_size;
    float    ln_eps;
    float    image_mean[3];
    float    image_std[3];
    uint8_t  is_deepstack[QWEN4_MAX_VIS_LAYERS];
} Qwen4VisionHParams;

typedef struct {
    Qwen4Shard              shard;
    int                     header_only;
    Qwen4VisionHParams      hp;
    Qwen4Tensor             patch_embd_weight;
    Qwen4Tensor             patch_embd_weight_1;
    Qwen4Tensor             patch_embd_bias;
    Qwen4Tensor             position_embd_weight;
    Qwen4Tensor             post_ln_weight;
    Qwen4Tensor             post_ln_bias;
    Qwen4Tensor             mm_0_weight;
    Qwen4Tensor             mm_0_bias;
    Qwen4Tensor             mm_2_weight;
    Qwen4Tensor             mm_2_bias;
    Qwen4VisionLayerTensors layers[QWEN4_MAX_VIS_LAYERS];
    uint64_t                total_bytes;
} Qwen4MMProj;

typedef struct {
    Qwen4BudgetCode status;
    uint64_t        gpu_resident_weights_bytes;
    uint64_t        gpu_kv_state_bytes;
    uint64_t        gpu_resident_bytes;
    uint64_t        gpu_headroom_bytes;
    uint64_t        ple_mmap_bytes;
    uint64_t        total_checkpoint_bytes;
} Qwen4MemoryBudget;

typedef struct {
    const char        *path;          /* Primary GGUF path (single file or -00001-of-0000N.gguf) */
    const char *const *shard_paths;   /* Optional explicit ordered shard paths (overrides auto-discovery) */
    int                n_shard_paths;
    int                header_only;   /* 1 = allow truncated header dumps without full payload bytes */
    int                repack_lm_head;/* 0 = default auto, 1 = include output.weight, -1 = exclude */
} Qwen4OpenOpts;

typedef struct {
    uint8_t *base;
    size_t   file_size;
    size_t   map_size;
    char     path[1024];
} Qwen4Map;

typedef struct {
    int               n_shards;
    Qwen4Shard        shards[QWEN4_MAX_SHARDS];
    int               header_only;
    uint64_t          total_tensors;
    Qwen4GGUFHParams  hp;

    /* Root trunk tensors */
    Qwen4Tensor       tok_embd;
    Qwen4Tensor       output;
    int               output_tied;
    Qwen4Tensor       output_hc_norm;
    Qwen4Tensor       output_hc_down;
    Qwen4Tensor       output_hc_up;

    /* Host-lazy mmap PLE table (~14.08 GB Q5_0 or ~11.52 GB IQ4_NL; NEVER copied to GPU VRAM) */
    Qwen4Tensor       per_layer_tok_embd;
    Qwen4Tensor       per_layer_tok_embd_scale;

    /* 0..n_layer-1 trunk blocks + optional n_layer MTP block */
    Qwen4LayerTensors layers[QWEN4_MAX_LAYERS];

    /* Zero-copy vocabulary views into shards[0].map */
    Qwen4VocabEntry  *vocab;
    int64_t           n_vocab_entries;

    /* Optional companion MTP GGUF (mtp-Qwen4-35B-A3B-*.gguf) */
    int               has_companion_mtp;
    Qwen4Shard        mtp_shard;
    uint64_t          mtp_file_tensor_bytes;

    /* Optional companion multimodal vision projector GGUF (mmproj-Qwen4-35B-A3B-*.gguf) */
    int               has_mmproj;
    Qwen4MMProj       mmproj;

    /* Separated GPU-resident vs host-mmap PLE byte accounting */
    uint64_t          trunk_gpu_bytes;
    uint64_t          mtp_gpu_bytes;
    uint64_t          mmproj_gpu_bytes;
    uint64_t          gpu_resident_weights_bytes;
    uint64_t          ple_mmap_bytes;

    /* Automatic first-load Q4_K 2D trunk repack mmap cache (16 GB sub-4b presets) */
    Qwen4Map          repack_map;
    uint32_t          repacked_tensors;
    uint64_t          repacked_saved_bytes;
} Qwen4GGUF;

const char *qwen4_admit_code_name(Qwen4AdmitCode code);

int  qwen4_gguf_open(const char *path, Qwen4GGUF *g, char *err, size_t err_bytes);
int  qwen4_gguf_open_ex(const Qwen4OpenOpts *opts, Qwen4GGUF *g, char *err, size_t err_bytes);
void qwen4_gguf_close(Qwen4GGUF *g);

int  qwen4_gguf_attach_mtp(Qwen4GGUF *g, const char *mtp_path, int header_only,
                           char *err, size_t err_bytes);

int  qwen4_mmproj_open(const char *path, int header_only, Qwen4MMProj *mm,
                       char *err, size_t err_bytes);
void qwen4_mmproj_close(Qwen4MMProj *mm);
int  qwen4_gguf_attach_mmproj(Qwen4GGUF *g, const char *mmproj_path, int header_only,
                              char *err, size_t err_bytes);

/* Memory budget planner separating GPU-resident trunk/MTP/mmproj/KV/scratch from host-mmap PLE. */
Qwen4BudgetCode qwen4_gguf_plan_budget(const Qwen4GGUF *g,
                                       uint64_t gpu_vram_limit_bytes,
                                       uint64_t host_mmap_limit_bytes,
                                       int64_t  context_tokens,
                                       int      kv_elem_bytes,
                                       int      idx_elem_bytes,
                                       uint64_t scratch_gpu_bytes,
                                       uint64_t margin_gpu_bytes,
                                       Qwen4MemoryBudget *out);

/* Quantization block traits & bit-accurate CPU F32 row dequantization. */
int             qwen4_type_block_elems(uint32_t type);
int             qwen4_type_block_bytes(uint32_t type);
int             qwen4_type_supported(uint32_t type);
const char     *qwen4_type_name(uint32_t type);
uint64_t        qwen4_type_row_bytes(uint32_t type, uint64_t n_elems);
uint64_t        qwen4_type_tensor_bytes(uint32_t type, uint32_t ndims, const uint64_t dims[4]);
const uint32_t *qwen4_type_grid_table(size_t *out_u32_count);
const int8_t   *qwen4_type_iq4nl_table(void);
int             qwen4_dequant_row_f32(uint32_t type, const uint8_t *src, float *dst, int64_t n);
int             qwen4_dequant_q4s4_row_f32(const uint8_t *strip_base, int dr, float *dst, int64_t cols);
void            qwen4_pack_4rows_q4k_to_q4s4(const uint8_t *const q4k_rows[4], uint8_t *dst_4rows, uint64_t cols);
int             qwen4_quantize_row_q4_K(const float *src, uint8_t *dst, int64_t n);

static inline int quantize_row_q4_K(const float *src, void *dst, int64_t n) {
    return qwen4_quantize_row_q4_K(src, (uint8_t *)dst, n);
}

/* Host-side PLE n-gram hash, MADV_WILLNEED page prefetch, and lazy mmap F32 gather.
   prev_tokens has length n_tokens * (ple_ngram_size - 1), oldest-first per token (-1 = missing/null).
   out_rows has length n_tokens * ple_n_heads (head fastest, token slowest, matching llama.cpp). */
int qwen4_ple_hash_ngram_rows(const Qwen4GGUF *g,
                              const int32_t *tokens,
                              const uint8_t *is_embd,
                              size_t n_tokens,
                              const int32_t *prev_tokens,
                              int32_t *out_rows);
int qwen4_ple_prefetch_rows(const Qwen4GGUF *g, const int32_t *row_indices, size_t n_rows);
int qwen4_ple_gather_f32(const Qwen4GGUF *g,
                         const int32_t *row_indices,
                         size_t n_rows,
                         int prefetch,
                         float *dst,
                         char *err,
                         size_t err_bytes);

/* Zero-tensor streaming GGUF v3 header inspector (< 50 ms, zero mmap, zero tensor payload reads). */
typedef struct {
    int      ok;
    char     path[1024];
    int64_t  size_bytes;
    int      gguf_version;
    char     kind[32];            /* "chat", "vision_projector", "lora_adapter", "embedding", "reranker" */
    char     architecture[64];
    char     quantization[32];
    int64_t  block_count;
    int64_t  embedding_length;
    int64_t  head_count;
    int64_t  head_count_kv;
    int64_t  key_length;
    int64_t  value_length;
    int64_t  sliding_window;
    int64_t  attention_layer_count;
    int64_t  recurrent_layer_count;
    int64_t  ssm_state_bytes_per_seq;
    int      ple_enabled;
    int64_t  gpu_resident_bytes;
    int64_t  ple_mmap_bytes;
    int64_t  n_layer_nextn;
    int64_t  context_length;
    int      split_no;
    int      split_count;
    int      template_present;
    char     template_sha256[65];
    int      template_supports_tools;
    char     template_thinking_mode[32]; /* "none", "enable_thinking", "reasoning_effort", "always" */
    char     error[256];
} Qwen4GgufInspect;

int qwen4_gguf_inspect_file(const char *path, Qwen4GgufInspect *out);

/* Low-rank LoRA adapter loader (GGUF v3 `.lora_a`/`.lora_b` & Safetensors `.lora_A.weight`/`.lora_B.weight`).
   Validates every target projection & (in_dim, out_dim) against base_gguf and zero-pads rank r -> r_pad (multiple of 32)
   for direct F32 execution on existing Metal/CUDA matvec & MMA kernels without mutating base weights. */
typedef struct {
    char     target_name[128];    /* Canonical GGUF weight name, e.g. "output.weight" or "blk.3.attn_q.weight" */
    int      ndims;               /* 2 for dense/trunk/shared, 3 for stacked 3D routed MoE experts */
    int      n_experts;           /* 1 for 2D, 256 (hp.n_expert) for 3D routed MoE experts */
    int      in_dim;              /* cols */
    int      out_dim;             /* rows */
    int      rank;                /* raw rank r >= 1 */
    int      rank_pad;            /* ((r + 31) / 32) * 32 */
    float   *a_pad;               /* [n_experts * rank_pad * in_dim] F32 row-major */
    float   *b_pad;               /* [n_experts * out_dim * rank_pad] F32 row-major, pre-scaled by user_scale * (alpha / r) */
} Qwen4LoraPair;

typedef struct {
    char           path[1024];
    float          alpha;
    float          alpha_exp;
    float          user_scale;
    Qwen4LoraPair *pairs;
    int            n_pairs;
    int            skipped_mtp_pairs;
    int            max_rank_pad;
    uint64_t       total_gpu_bytes;
} Qwen4LoraAdapter;

int  qwen4_lora_load_file(const char *path,
                          float user_scale,
                          const Qwen4GGUF *base_gguf,
                          Qwen4LoraAdapter *out,
                          char *err,
                          size_t err_bytes);
void qwen4_lora_free(Qwen4LoraAdapter *a);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_QWEN4_GGUF_H */
