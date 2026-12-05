/* Firm reason: 5 (pure-C11 model.safetensors.index.json + multi-shard safetensors header
   parser, exact F8_E4M3/UE8M0/FP4/BF16/F32 tensor validator, and zero-copy mmap Host 4-Gram
   Engram gather routine for deepseek-ai/DeepSeek-V4.1-Flash-1017; zero Python). */
#ifndef PSIONIC_TPU_DEEPSEEK_LOADER_H
#define PSIONIC_TPU_DEEPSEEK_LOADER_H

#include "tpu-host.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Safetensors dtype codes recognized in DeepSeek-V4.1-Flash-1017 shards. */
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

/* Architecture configuration for DeepSeek-V4.1-Flash-1017 (or scaled synthetic tests). */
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
} PtDeepseekEngramHost;

/* Populate pinned DeepSeek-V4.1-Flash-1017 architecture defaults. */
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

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_TPU_DEEPSEEK_LOADER_H */
