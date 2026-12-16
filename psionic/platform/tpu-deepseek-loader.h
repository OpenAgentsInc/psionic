/* Firm reason: 5 (pure-C11 model.safetensors.index.json + multi-shard safetensors header
   parser, exact F8_E4M3/UE8M0/FP4/BF16/F32 tensor validator, and zero-copy mmap Host 4-Gram
   Engram gather routine for deepseek-ai/DeepSeek-V4.1-Flash-1214 (and 1017); zero Python). */
#ifndef PSIONIC_TPU_DEEPSEEK_LOADER_H
#define PSIONIC_TPU_DEEPSEEK_LOADER_H

#include "tpu-host.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Safetensors dtype codes recognized in DeepSeek-V4.1-Flash-1214 shards. */
typedef enum {
    PT_DS_DTYPE_UNKNOWN = 0,
    PT_DS_DTYPE_F32 = 1,      /* "F32"     (4 B/elem: attn_sink, gate.bias*, hc_*) */
    PT_DS_DTYPE_BF16 = 2,     /* "BF16"    (2 B/elem: embed, head, norms, gate.weight, compressor/indexer/engram q/k) */
    PT_DS_DTYPE_F8_E4M3 = 3,  /* "F8_E4M3" (1 B/elem: dense/attn/shared/engram.embed/engram.wkv weights) */
    PT_DS_DTYPE_F8_E8M0 = 4,  /* "F8_E8M0" (1 B/elem: UE8M0 [32,32] or per-row/32 scales) */
    PT_DS_DTYPE_U8 = 5,       /* "U8"      (1 B/elem: UE8M0 scales or packed FP4 E2M1 x2 bytes) */
    PT_DS_DTYPE_I8 = 6        /* "I8"      (1 B/elem: packed FP4 E2M1 x2 routed expert weights) */
} PtDeepseekStDtype;

/* Semantic tensor category classified during DeepSeek-V4.1 header validation. */
typedef enum {
    PT_DS_ROLE_OTHER = 0,
    PT_DS_ROLE_EMBED_HEAD,       /* embed.weight, head.weight, norm.weight */
    PT_DS_ROLE_NORM_OR_SINK,     /* per-layer RMSNorms & F32 attn_sink */
    PT_DS_ROLE_HYPER_CONN,       /* F32 hc_{attn,ffn}_{base,fn,scale} */
    PT_DS_ROLE_ROUTER_GATE,      /* BF16 gate.weight + F32 gate.bias / gate.bias_vl */
    PT_DS_ROLE_FP8_WEIGHT,       /* F8_E4M3 weight paired with [32,32] UE8M0 scale */
    PT_DS_ROLE_FP8_SCALE,        /* UE8M0 [rows/32, cols/32] scale for FP8 weight */
    PT_DS_ROLE_EXPERT_FP4_WEIGHT,/* packed I8/U8 FP4 E2M1 [out, in/2] expert weight */
    PT_DS_ROLE_EXPERT_FP4_SCALE, /* UE8M0 [out, in/32] scale for packed FP4 expert */
    PT_DS_ROLE_ENGRAM_WEIGHT,    /* F8_E4M3 [engram_rows, 256] Engram table */
    PT_DS_ROLE_ENGRAM_SCALE,     /* UE8M0 [engram_rows, 8] Engram scale table */
    PT_DS_ROLE_SPARSE_BF16,      /* BF16 compressor / indexer / engram q_weight,k_weight / DSpark heads */
    PT_DS_ROLE_VISION            /* BF16 vision.*, aligner.*, image_* */
} PtDeepseekTensorRole;

/* Architecture configuration for DeepSeek-V4.1-Flash-1214 (or scaled synthetic tests). */
typedef struct {
    int64_t vocab;                   /* 129280 */
    int64_t hidden;                  /* 5120 */
    int64_t n_layers;                /* 40 */
    int64_t q_heads;                 /* 64 */
    int64_t kv_heads;                /* 1 */
    int64_t head_dim;                /* 512 */
    int64_t qk_rope_dim;             /* 64 */
    int64_t q_lora;                  /* 1280 */
    int64_t o_lora;                  /* 1024 */
    int64_t o_groups;                /* 8 */
    int64_t experts;                 /* 384 */
    int64_t top_k;                   /* 6 */
    int64_t moe_inter;               /* 2304 */
    int64_t hc_mult;                 /* 4 */
    int64_t index_heads;             /* 32 */
    int64_t index_dim;               /* 128 */
    int64_t engram_layers[2];        /* {1, 14} */
    int64_t engram_rows[2];          /* {384006168, 384016682} (if 0, derived from engram_vocab_size) */
    int64_t engram_vocab_size;       /* 16000000 */
    int64_t engram_compressed_vocab; /* 99092 (if <= 0, defaults to vocab) */
    int64_t engram_max_ngram;        /* 4 */
    int64_t engram_heads;            /* 8 */
    int64_t engram_dim;              /* 256 */
    int64_t engram_pad_id;           /* 2 */
    int64_t dspark_layers;           /* 3 */
    int64_t dspark_experts;          /* 128 */
    int64_t dspark_top_k;            /* 3 */
    int64_t dspark_targets;          /* 3 */
    int64_t dspark_markov_rank;      /* 256 */
    int64_t quant_block;             /* 32 */
    bool require_complete_backbone;  /* true => require embed/head/norm + all n_layers core tensors */
} PtDeepseekLoaderConfig;

/* Validated tensor metadata entry from model.safetensors.index.json + shard header. */
typedef struct {
    char name[160];
    int shard_index;
    PtDeepseekStDtype dtype;
    PtDeepseekTensorRole role;
    int ndims;
    int64_t shape[4];
    uint64_t data_offset_start;
    uint64_t data_offset_end;
    uint64_t num_bytes;
} PtDeepseekTensorDesc;

/* Open read-only mmap view of a single .safetensors shard. */
typedef struct {
    char filename[256];
    char full_path[1024];
    int fd;
    size_t file_size;
    size_t header_len;
    size_t data_size;
    const uint8_t *mmap_base;
    const uint8_t *data_base;
    char *header_json;
} PtDeepseekShardMap;

/* Parsed & validated multi-shard DeepSeek-V4.1 checkpoint index + mmap shard table. */
typedef struct {
    PtDeepseekLoaderConfig cfg;
    uint64_t declared_total_bytes; /* metadata.total_size from index.json (0 if omitted) */
    uint64_t observed_total_bytes; /* exact sum of validated tensor byte spans */
    uint64_t routed_expert_bytes;  /* sum of FP4 weight + UE8M0 scale bytes across backbone experts */
    uint64_t engram_embed_bytes;   /* sum of layers.{l0,l1}.engram.embed.{weight,scale} bytes */
    uint64_t non_engram_bytes;     /* observed_total_bytes - engram_embed_bytes */
    size_t num_shards;
    PtDeepseekShardMap *shards;
    size_t num_tensors;
    PtDeepseekTensorDesc *tensors;
} PtDeepseekIndex;

/* Zero-copy mmap Host Engram Gather handle for layers 1 and 14. */
typedef struct {
    int64_t layer_ids[2];            /* {1, 14} */
    int64_t rows[2];                 /* {384006168, 384016682} or derived scaled prime sums */
    int64_t heads;                   /* 8 */
    int64_t head_dim;                /* 256 */
    int64_t vocab;                   /* raw tokenizer vocab upper bound */
    int64_t compressed_vocab;        /* 99092 for V4.1 */
    int32_t pad_id;                  /* compressed pad id (2 for V4.1) */
    int64_t primes[2][24];           /* [layer_slot][order * 8 + head] distinct prime moduli */
    int64_t offsets[2][24];          /* [layer_slot][order * 8 + head] cumulative bucket offsets */
    uint64_t multipliers[2][4];      /* [layer_slot][shift 0..3] odd 64-bit hash multipliers */
    const uint8_t *f8_weight[2];     /* mmap pointer to layers.{l0,l1}.engram.embed.weight [rows, 256] */
    const uint8_t *ue8m0_scale[2];   /* mmap pointer to layers.{l0,l1}.engram.embed.scale  [rows, 8] */
    const uint32_t *token_map;       /* optional [vocab] raw->compressed token ID table (NULL => identity) */
    uint32_t *owned_token_map;       /* internal copy when copied via pt_deepseek_engram_set_token_map */
    /* IR2 (#1194) multi-host disjoint prime-bucket Range sharding (0 B TPU HBM, summed via engram_ici_sum): */
    bool sharded_mode[2];            /* true when slot is distributed across hosts via bucket_mask[slot] */
    uint32_t bucket_mask[2];         /* bit b (0..23) set iff this host owns prime bucket b of slot */
    const uint8_t *bucket_f8[2][24]; /* [slot][b] -> [primes[slot][b], 256] F8_E4M3 rows (NULL if unowned) */
    const uint8_t *bucket_sc[2][24]; /* [slot][b] -> [primes[slot][b], 8]   UE8M0 scales (NULL if unowned) */
    uint8_t *owned_bucket_allocs[4]; /* heap allocations owned by this handle (freed in pt_deepseek_engram_close) */
} PtDeepseekEngramHost;

/* Populate pinned DeepSeek-V4.1-Flash-1214 architecture defaults. */
void pt_deepseek_v41_default_config(PtDeepseekLoaderConfig *cfg);

/* Derive the 48 disjoint prime bucket sizes, cumulative offsets, row counts, and
   multipliers for layers {l0, l1} starting above `engram_vocab_size - 1`.
   Matches inference/engram.py EngramLayout.from_args & psionic/fixtures/deepseek/engram-constants.coax. */
PtStatus pt_deepseek_engram_derive_layout(const PtDeepseekLoaderConfig *cfg,
                                          int64_t out_primes[2][24],
                                          int64_t out_offsets[2][24],
                                          int64_t out_rows[2]);

/* Exact scalar decode of one F8_E4M3 byte + UE8M0 scale byte -> IEEE BF16 bits
   (round-to-nearest-even, signed zero preserved; returns false on scale=255, E4M3=0x7F/0xFF, or overflow). */
bool pt_deepseek_f8e4m3_ue8m0_to_bf16(uint8_t f8_code, uint8_t ue8m0_scale, uint16_t *out_bf16);

/* Exact scalar decode of one packed FP4 E2M1 nibble (0..15) + UE8M0 scale -> F32.
   Returns false if nibble >= 16, ue8m0_scale == 255, or product overflows F32. */
bool pt_deepseek_fp4e2m1_ue8m0_to_f32(uint8_t nibble, uint8_t ue8m0_scale, float *out_f32);

/* Parse `model_dir/model.safetensors.index.json`, mmap all referenced `.safetensors` shards
   read-only, parse every shard header, and validate all tensor dtypes, shapes, `[32,32]` UE8M0
   scale pairs, packed FP4 384-expert shapes, norms/HC/routers, and Engram table extents. */
PtStatus pt_deepseek_index_open(const char *model_dir, const PtDeepseekLoaderConfig *cfg,
                                PtDeepseekIndex *out_idx, char *err_buf, size_t err_cap);

/* Look up a validated tensor descriptor by canonical name (without leading "model.")
   and optionally return its zero-copy mmap byte pointer. */
const PtDeepseekTensorDesc *pt_deepseek_index_find(const PtDeepseekIndex *idx,
                                                   const char *name,
                                                   const void **out_mmap_ptr);

/* Unmap all shards and free index metadata. */
void pt_deepseek_index_close(PtDeepseekIndex *idx);

/* Bind a zero-copy Host Engram Gather context directly onto an open PtDeepseekIndex's
   mmap'd layer 1 & layer 14 engram.embed.{weight,scale} tensors. */
PtStatus pt_deepseek_engram_bind_index(const PtDeepseekIndex *idx,
                                       const uint32_t *optional_token_map,
                                       PtDeepseekEngramHost *out_eng,
                                       char *err_buf, size_t err_cap);

/* Optional: copy and validate a [vocab] raw->compressed token ID table into `eng`. */
PtStatus pt_deepseek_engram_set_token_map(PtDeepseekEngramHost *eng,
                                          const uint32_t *token_map,
                                          size_t count);

/* Release any owned token_map memory (mmap pointers remain owned by PtDeepseekIndex). */
void pt_deepseek_engram_close(PtDeepseekEngramHost *eng);

/* Zero-copy mmap Host 4-Gram Engram Gather (`[B, 8, 256]` BF16):
   - `layer_id` must be `eng->layer_ids[0]` (1) or `eng->layer_ids[1]` (14).
   - `ngram_tokens_b4` has shape `[batch_size, 4]`: `[tok_t, tok_{t-1}, tok_{t-2}, tok_{t-3}]`
     for each batch item (`-1` marks missing start-of-sequence or dead/image lookback, which
     pads itself and all older positions with `eng->pad_id`, matching inference/engram.py).
   - Computes the 8 4-gram prime-bucket row indices into `out_row_ids_b8` (optional, may be NULL)
     and gathers + decodes `[batch_size, 8, 256]` BF16 vectors into `out_bf16_b_8_256` in microseconds!
   - Atomic publication: `out_bf16_b_8_256` is untouched if any input or table byte is invalid. */
PtStatus pt_deepseek_engram_gather_host(const PtDeepseekEngramHost *eng,
                                        int64_t layer_id,
                                        const int32_t *ngram_tokens_b4,
                                        int64_t batch_size,
                                        int64_t *out_row_ids_b8,
                                        uint16_t *out_bf16_b_8_256);

/* Full 3-order (2-gram + 3-gram + 4-gram) Host Engram Gather (`[B, 24, 256]` BF16):
   computes all 24 prime-bucket row indices matching `eg_hash` in `psionic/lib/deepseek/engram-hash.coax`
   and gathers `[batch_size, 24, 256]` BF16 vectors feeding `engram.wkv.weight [25600, 6144]`. */
PtStatus pt_deepseek_engram_gather_all_orders_host(const PtDeepseekEngramHost *eng,
                                                   int64_t layer_id,
                                                   const int32_t *ngram_tokens_b4,
                                                   int64_t batch_size,
                                                   int64_t *out_row_ids_b24,
                                                   uint16_t *out_bf16_b_24_256);

/* Load raw little-endian uint32_t[expected_vocab] compressed token map (e.g. engram-map.u32). */
PtStatus pt_deepseek_load_token_map_file(const char *path, size_t expected_vocab,
                                         uint32_t **out_map, char *err_buf, size_t err_cap);

/* Open & mmap a single Engram shard file (slot 0 = layer 1 / shard 47; slot 1 = layer 14 / shard 48)
   into `out_shard` and bind `out_eng->f8_weight[slot]` + `out_eng->ue8m0_scale[slot]` without
   requiring any other shards on disk (for multi-host split Engram: Node 0 -> slot 0, Node 1 -> slot 1). */
PtStatus pt_deepseek_engram_open_single_shard(const char *shard_path,
                                              const PtDeepseekLoaderConfig *cfg,
                                              int slot,
                                              const uint32_t *optional_token_map,
                                              PtDeepseekShardMap *out_shard,
                                              PtDeepseekEngramHost *out_eng,
                                              char *err_buf, size_t err_cap);

/* Close a standalone PtDeepseekShardMap opened via pt_deepseek_engram_open_single_shard. */
void pt_deepseek_shard_close(PtDeepseekShardMap *shard);

/* Stream only the owned prime buckets `bucket_mask` (bits 0..23) of Engram `slot` (0 or 1)
   from local file or remote `gs://`/`http(s)://` URI directly into compact RAM (zero disk,
   0 B TPU HBM). When `out_proj_bytes` != NULL, also Range-fetches the compact ~150 MiB
   `engram.{q_weight,k_weight,wkv.weight,wkv.scale}` tail into `*out_proj_shard` for HBM upload! */
PtStatus pt_deepseek_engram_stream_bucket_subset(const char *shard_uri_or_path,
                                                 const char *bearer_token,
                                                 const PtDeepseekLoaderConfig *cfg,
                                                 int slot,
                                                 uint32_t bucket_mask,
                                                 int io_threads,
                                                 const uint32_t *optional_token_map,
                                                 PtDeepseekEngramHost *out_eng,
                                                 PtDeepseekShardMap *out_proj_shard,
                                                 char *err_buf, size_t err_cap);

/* ---- Streaming Hybrid TPxEP PJRT Weight Uploader (`@main` 57-Arg Signature) ---- */

enum {
    PT_DS41_ARG_TOK_IDS        = 0,
    PT_DS41_ARG_POS            = 1,
    PT_DS41_ARG_ENGRAM_IN      = 2,
    PT_DS41_ARG_WIN_KV         = 3,
    PT_DS41_ARG_COMP_KV        = 4,
    PT_DS41_ARG_IDX_K          = 5,
    PT_DS41_ARG_COMP_CARRY     = 6,
    PT_DS41_ARG_TOK_EMB        = 7,
    PT_DS41_ARG_ROPE_WIN_CS    = 8,
    PT_DS41_ARG_ROPE_YARN_CS   = 9,
    PT_DS41_ARG_ENG_WKV_F8     = 10,
    PT_DS41_ARG_ENG_WKV_SC     = 11,
    PT_DS41_ARG_ENG_QKW        = 12,
    PT_DS41_ARG_HC_ATTN_FN     = 13,
    PT_DS41_ARG_HC_ATTN_SCALE  = 14,
    PT_DS41_ARG_HC_ATTN_BASE   = 15,
    PT_DS41_ARG_HC_FFN_FN      = 16,
    PT_DS41_ARG_HC_FFN_SCALE   = 17,
    PT_DS41_ARG_HC_FFN_BASE    = 18,
    PT_DS41_ARG_ATTN_NORM_W    = 19,
    PT_DS41_ARG_WQ_A_F8        = 20,
    PT_DS41_ARG_WQ_A_SC        = 21,
    PT_DS41_ARG_Q_NORM_W       = 22,
    PT_DS41_ARG_WQ_B_F8        = 23,
    PT_DS41_ARG_WQ_B_SC        = 24,
    PT_DS41_ARG_WKV_F8         = 25,
    PT_DS41_ARG_WKV_SC         = 26,
    PT_DS41_ARG_KV_NORM_W      = 27,
    PT_DS41_ARG_COMP_WKV_BF    = 28,
    PT_DS41_ARG_COMP_WGATE_BF  = 29,
    PT_DS41_ARG_COMP_NORM_W    = 30,
    PT_DS41_ARG_IDX_WK_BF      = 31,
    PT_DS41_ARG_IDX_KNORM_W    = 32,
    PT_DS41_ARG_IDX_WQB_F8     = 33,
    PT_DS41_ARG_IDX_WQB_SC     = 34,
    PT_DS41_ARG_IDX_WPROJ_BF   = 35,
    PT_DS41_ARG_ATTN_SINK      = 36,
    PT_DS41_ARG_WO_A_BF        = 37,
    PT_DS41_ARG_WO_B_F8        = 38,
    PT_DS41_ARG_WO_B_SC        = 39,
    PT_DS41_ARG_FFN_NORM_W     = 40,
    PT_DS41_ARG_MOE_GATE_W     = 41,
    PT_DS41_ARG_MOE_GATE_B     = 42,
    PT_DS41_ARG_MOE_W1_P       = 43,
    PT_DS41_ARG_MOE_W1_S       = 44,
    PT_DS41_ARG_MOE_W3_P       = 45,
    PT_DS41_ARG_MOE_W3_S       = 46,
    PT_DS41_ARG_MOE_W2_P       = 47,
    PT_DS41_ARG_MOE_W2_S       = 48,
    PT_DS41_ARG_SH_W1_F8       = 49,
    PT_DS41_ARG_SH_W1_SC       = 50,
    PT_DS41_ARG_SH_W3_F8       = 51,
    PT_DS41_ARG_SH_W3_SC       = 52,
    PT_DS41_ARG_SH_W2_F8       = 53,
    PT_DS41_ARG_SH_W2_SC       = 54,
    PT_DS41_ARG_FINAL_NORM_W   = 55,
    PT_DS41_ARG_LM_HEAD        = 56,
    PT_DS41_DECODE_NUM_ARGS    = 57
};

/* ---- 3-Layer DSpark MTP Drafter PJRT Weight Slots (`@main` 48-Arg Signature) ---- */
enum {
    PT_DS41_DSPARK_ARG_TOK_IDS        = 0,
    PT_DS41_DSPARK_ARG_POS            = 1,
    PT_DS41_DSPARK_ARG_TAPS           = 2,
    PT_DS41_DSPARK_ARG_MTP_WIN_KV     = 3,
    PT_DS41_DSPARK_ARG_TOK_EMB        = 4,  /* shared with slots[PT_DS41_ARG_TOK_EMB] */
    PT_DS41_DSPARK_ARG_ROPE_WIN_CS    = 5,  /* shared with slots[PT_DS41_ARG_ROPE_WIN_CS] */
    PT_DS41_DSPARK_ARG_MAIN_PROJ_F8   = 6,
    PT_DS41_DSPARK_ARG_MAIN_PROJ_SC   = 7,
    PT_DS41_DSPARK_ARG_MAIN_NORM_W    = 8,
    PT_DS41_DSPARK_ARG_HC_ATTN_FN     = 9,
    PT_DS41_DSPARK_ARG_HC_ATTN_SCALE  = 10,
    PT_DS41_DSPARK_ARG_HC_ATTN_BASE   = 11,
    PT_DS41_DSPARK_ARG_HC_FFN_FN      = 12,
    PT_DS41_DSPARK_ARG_HC_FFN_SCALE   = 13,
    PT_DS41_DSPARK_ARG_HC_FFN_BASE    = 14,
    PT_DS41_DSPARK_ARG_ATTN_NORM_W    = 15,
    PT_DS41_DSPARK_ARG_WQ_A_F8        = 16,
    PT_DS41_DSPARK_ARG_WQ_A_SC        = 17,
    PT_DS41_DSPARK_ARG_Q_NORM_W       = 18,
    PT_DS41_DSPARK_ARG_WQ_B_F8        = 19,
    PT_DS41_DSPARK_ARG_WQ_B_SC        = 20,
    PT_DS41_DSPARK_ARG_WKV_F8         = 21,
    PT_DS41_DSPARK_ARG_WKV_SC         = 22,
    PT_DS41_DSPARK_ARG_KV_NORM_W      = 23,
    PT_DS41_DSPARK_ARG_ATTN_SINK      = 24,
    PT_DS41_DSPARK_ARG_WO_A_BF        = 25,
    PT_DS41_DSPARK_ARG_WO_B_F8        = 26,
    PT_DS41_DSPARK_ARG_WO_B_SC        = 27,
    PT_DS41_DSPARK_ARG_FFN_NORM_W     = 28,
    PT_DS41_DSPARK_ARG_MOE_GATE_W     = 29,
    PT_DS41_DSPARK_ARG_MOE_GATE_B     = 30,
    PT_DS41_DSPARK_ARG_MOE_W1_P       = 31,
    PT_DS41_DSPARK_ARG_MOE_W1_S       = 32,
    PT_DS41_DSPARK_ARG_MOE_W3_P       = 33,
    PT_DS41_DSPARK_ARG_MOE_W3_S       = 34,
    PT_DS41_DSPARK_ARG_MOE_W2_P       = 35,
    PT_DS41_DSPARK_ARG_MOE_W2_S       = 36,
    PT_DS41_DSPARK_ARG_SH_W1_F8       = 37,
    PT_DS41_DSPARK_ARG_SH_W1_SC       = 38,
    PT_DS41_DSPARK_ARG_SH_W3_F8       = 39,
    PT_DS41_DSPARK_ARG_SH_W3_SC       = 40,
    PT_DS41_DSPARK_ARG_SH_W2_F8       = 41,
    PT_DS41_DSPARK_ARG_SH_W2_SC       = 42,
    PT_DS41_DSPARK_ARG_MTP_NORM_W     = 43,
    PT_DS41_DSPARK_ARG_LM_HEAD        = 44, /* shared with slots[PT_DS41_ARG_LM_HEAD] */
    PT_DS41_DSPARK_ARG_MARKOV_EMB     = 45,
    PT_DS41_DSPARK_ARG_MARKOV_HEAD    = 46,
    PT_DS41_DSPARK_ARG_CONF_W         = 47,
    PT_DS41_DSPARK_NUM_ARGS           = 48
};

/* Pluggable ICI collective transport for IR2 (#1194) distributed shard broadcast & expert all_to_all.
   When NULL and num_nodes > 1, pt_deepseek_tpu_stream_load compiles and executes the Coax
   StableHLO modules emitted via `mlir_emit_ops` directly on TPU ICI via PJRT! */
typedef struct {
    void *ctx;
    PtStatus (*sum_replicated_i32)(void *ctx, const int32_t *host_contrib_words,
                                   int32_t *out_summed_words, size_t n_words,
                                   int32_t local_err, int32_t *out_global_err);
    PtStatus (*all_to_all_i32)(void *ctx, const int32_t *const *send_per_local_dev,
                               int32_t *const *recv_per_local_dev, size_t elems_per_peer,
                               const int32_t local_ctrl[2], int32_t out_global_ctrl[2]);
} PtDeepseekIciOps;

typedef struct {
    size_t (*emit_ici_bcast)(uint8_t *out, size_t cap, int num_replicas, int chunk_u32);
    size_t (*emit_ici_all_to_all)(uint8_t *out, size_t cap, int num_replicas, int elems_per_peer);
    PtStatus (*plan_shards)(int n_hosts, int local_devs_per_host, int tp_ways, int ep_ways,
                            const int64_t *shard_bytes, const uint8_t *shard_roles,
                            const int64_t *seed_host_bytes, size_t n_shards,
                            int64_t *out_owner_host, int64_t *out_host_bytes);
    const int64_t *device_ids; /* optional physical topology device_ids for pmap_ordered */
    size_t num_device_ids;
} PtDeepseekDistCoaxOps;

typedef struct {
    int tp_ways;                      /* e.g. 4 or 8 */
    int ep_ways;                      /* <= 1 => pure TP; > 1 => hybrid TPxEP (e.g. 32 or 64) */
    int64_t kv_batch;                 /* 1 for single-stream decode + chunked prefill */
    int64_t sliding_window;           /* 128 */
    int64_t max_comp_seq;             /* e.g. 4096 or 8192 */
    int64_t max_seq;                  /* e.g. 8192 or 16384 */
    const int *replica_map;           /* optional [num_local_devs] logical replica IDs */
    size_t num_replica_map;
    const PtMemoryLayout *param_layouts; /* optional [57] compiled XLA parameter layouts */
    size_t num_param_layouts;
    bool load_dspark;                 /* true => also load 3-layer mtp.0..2 DSpark weights to HBM */
    const PtMemoryLayout *dspark_param_layouts; /* optional [48] compiled XLA DSpark layouts */
    size_t num_dspark_param_layouts;
    const char *eng_proj_shard_path;  /* optional compact safetensors holding engram.{wkv,q_weight,k_weight} */
    bool bf16_dense;                  /* true => lossless CPU F8+UE8M0 -> BF16 upload for dense/shared matmuls */
    bool fp8_moe;                     /* true => lossless 2^6-biased f8E5M2 upload for routed MoE experts */
    bool tp_shard_comp_kv;            /* true => sequence-shard comp_kv/idx_k across tp_ways + [1, rd] analytic RoPE */
    /* IR2 (#1194) disjoint multi-host GCS shard partitioning + TPU ICI collective distribution: */
    int node_id;                      /* 0..num_nodes-1 */
    int num_nodes;                    /* <= 1 => single-host; > 1 => distributed disjoint shard load */
    int io_threads;                   /* parallel HTTP/HTTPS Range threads per host (0 => default 32) */
    size_t ici_pkt_words;             /* i32 words per peer in all_to_all (0 => default 4,194,304 = 16 MiB) */
    const char *bearer_token;         /* optional OAuth2 token for gs:// URIs (NULL => auto-fetch) */
    const int64_t *seed_host_bytes;   /* optional [num_nodes] pre-assigned Engram bytes for LPT balancing */
    bool has_preloaded_eng_proj;      /* true on all hosts when preloaded_eng_proj holds Engram proj tails */
    const PtDeepseekShardMap *preloaded_eng_proj[2]; /* optional in-memory Engram proj tails on owner nodes */
    const PtDeepseekDistCoaxOps *coax_ops; /* Coax #authority shard-plan + StableHLO ICI emitters */
    const PtDeepseekIciOps *ici_ops;  /* optional custom/test ICI transport (NULL => real PJRT ICI) */
    const char *lora_safetensors_path;/* optional PEFT adapter_model.safetensors (local or gs://) merged in FP64 -> BF16 */
    double lora_scale;                /* 0.0 => default 1.0 when lora_safetensors_path != NULL; otherwise explicit multiplier */
} PtDeepseekTpuLoadOptions;

typedef struct PtDeepseekAttnLora PtDeepseekAttnLora;

/* Load and validate a PEFT attention-only safetensors LoRA (`wq_a`, `wq_b`, `wkv`, `wo_b`
   across layers `0..n_layers-1`, F32 or BF16 weights) from local disk or `gs://` URI.
   Fails closed on any MoE, Engram, norm, router, out-of-range layer, or unpaired tensor. */
PtStatus pt_deepseek_attn_lora_open(const char *uri_or_path,
                                    const char *bearer_token,
                                    int io_threads,
                                    const PtDeepseekLoaderConfig *cfg,
                                    PtDeepseekAttnLora **out_lora,
                                    char out_sha256_hex[65],
                                    char *err_buf, size_t err_cap);

void pt_deepseek_attn_lora_close(PtDeepseekAttnLora *lora);

/* Apply `W_out[l, r, c] = bf16_rne(bf16_to_f64(W_in[l, r, c]) + scale * dot_f64(B[l, row_off+r, :], A[l, :, col_off+c]))`
   across `n_layers` slices of `bf16_buf` (`[n_layers, slice_rows, slice_cols]`). */
PtStatus pt_deepseek_attn_lora_apply_bf16(const PtDeepseekAttnLora *lora,
                                          const char *mod_name,
                                          double scale,
                                          int64_t n_layers,
                                          int64_t full_rows, int64_t full_cols,
                                          int64_t row_off, int64_t slice_rows,
                                          int64_t col_off, int64_t slice_cols,
                                          uint16_t *bf16_buf,
                                          char *err_buf, size_t err_cap);

typedef struct {
    PtDeepseekLoaderConfig cfg;
    int tp_ways;
    int ep_ways;
    int num_replicas;
    bool bf16_dense;
    bool fp8_moe;
    bool tp_shard_comp_kv;
    bool has_lora;
    char lora_sha256[65];
    uint64_t fp8_moe_ovf;
    int64_t kv_batch;
    int64_t sliding_window;
    int64_t max_comp_seq;
    int64_t max_seq;
    size_t num_local_devs;
    size_t bytes_per_device;
    double load_seconds;
    PtMemoryLayout kv_layouts[4];     /* layouts for slots 3..6 (win_kv, comp_kv, idx_k, comp_carry) */
    PtReplicatedBuffer slots[PT_DS41_DECODE_NUM_ARGS]; /* slots[3..56] populated on TPU HBM */
    bool has_dspark;                  /* true when mtp.0..2 DSpark weights are loaded in dspark_slots */
    PtReplicatedBuffer dspark_slots[PT_DS41_DSPARK_NUM_ARGS]; /* dspark_slots[3,6..43,45..47] on TPU HBM */
} PtDeepseekTpuWeights;

/* Stream DeepSeek-V4.1 shards one-by-one (honoring OA_WAIT_FOR_SHARD=1 and
   OA_DELETE_SHARD_AFTER_READ=1), slice local TP/EP shards, precompute base & YaRN RoPE
   tables, allocate zeroed KV caches (slots 3..6), and upload all 50 weight slots (7..56). */
PtStatus pt_deepseek_tpu_stream_load(const char *model_dir,
                                     const PtDeepseekLoaderConfig *cfg,
                                     const PtDeepseekTpuLoadOptions *opts,
                                     PtDeepseekTpuWeights *out_weights,
                                     char *err_buf, size_t err_cap);

/* Re-zero donated KV & compressor carry buffers (slots 3..6) on all local devices. */
PtStatus pt_deepseek_tpu_reset_kv_caches(PtDeepseekTpuWeights *weights);

/* Re-zero donated 3-layer DSpark window KV cache (dspark_slots[3]) on all local devices. */
PtStatus pt_deepseek_tpu_reset_dspark_kv(PtDeepseekTpuWeights *weights);

/* Release all PJRT device buffers in `weights`. */
PtStatus pt_deepseek_tpu_weights_destroy(PtDeepseekTpuWeights *weights);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_TPU_DEEPSEEK_LOADER_H */
