/* Firm reason: 5 (shared C11 multi-LoRA LRU adapter pool, PEFT Safetensors + GGUF LoRA parser, CUDA-Graph-safe PsSlotLoraDesc/PsSlotLoraTable descriptors, and CPU SGMV reference for Qwen4 and Inkling). */
#ifndef PSIONIC_SGMV_LORA_H
#define PSIONIC_SGMV_LORA_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define PS_LORA_POOL_MAX      64
#ifndef PS_BATCH_MAX_SLOTS
#define PS_BATCH_MAX_SLOTS    32
#endif
#define PS_LORA_ID_MAX        128
#define PS_LORA_PATH_MAX      512
#define PS_LORA_KEY_MAX       160

typedef enum {
    PS_LORA_FMT_NONE             = 0,
    PS_LORA_FMT_PEFT_SAFETENSORS = 1,
    PS_LORA_FMT_GGUF             = 2
} PsLoraFormat;

typedef enum {
    PS_LORA_SITE_UNKNOWN          = 0,
    PS_LORA_SITE_ATTN_Q           = 1,
    PS_LORA_SITE_ATTN_K           = 2,
    PS_LORA_SITE_ATTN_V           = 3,
    PS_LORA_SITE_ATTN_R           = 4,
    PS_LORA_SITE_ATTN_OUTPUT      = 5,
    PS_LORA_SITE_ATTN_GATE        = 6,
    PS_LORA_SITE_FFN_GATE_UP_EXPS = 7,
    PS_LORA_SITE_FFN_DOWN_EXPS    = 8,
    PS_LORA_SITE_ATTN_RES         = 9,
    PS_LORA_SITE_TOKEN_EMBD       = 10,
    PS_LORA_SITE_OUTPUT           = 11,
    PS_LORA_SITE_GDN_QKV          = 12,
    PS_LORA_SITE_GDN_OUT          = 13
} PsLoraSite;

/* Fixed-size CUDA-Graph-safe indirect descriptor for one batch slot at one target site.
   Uploaded via a tiny (~1 KiB) async H2D memcpy before cuGraphLaunch; scale == 0.0f
   triggers an immediate zero-op exit so base-model & multi-checkpoint slots coexist in
   one captured multi-slot CUDA Graph with zero invalidation. */
typedef struct {
    uint64_t a_ptr;   /* Device or host pointer to A [rank, in_dim] row-major f32 */
    uint64_t b_ptr;   /* Device or host pointer to B [out_dim, rank] row-major f32 */
    int32_t  rank;    /* LoRA rank r (0 => inactive) */
    int32_t  in_dim;  /* Input feature width */
    int32_t  out_dim; /* Output feature width */
    float    scale;   /* Effective scale (alpha/r or alpha/sqrt(r)) * slot_mult; 0.0f => zero-op */
} PsSlotLoraDesc;

typedef struct {
    PsSlotLoraDesc slots[PS_BATCH_MAX_SLOTS];
    int32_t        n_slots;
    uint32_t       reserved;
} PsSlotLoraTable;

typedef struct {
    char       key[PS_LORA_KEY_MAX];
    int32_t    layer_idx; /* -1 for global (token_embd / output), >= 0 for transformer block */
    PsLoraSite site;
    int32_t    rank;
    int32_t    in_dim;
    int32_t    out_dim;
    int32_t    n_experts; /* 1 for 2D linear, >1 for 3D batched MoE experts */
    float     *a_f32;     /* [n_experts * rank * in_dim] */
    float     *b_f32;     /* [n_experts * out_dim * rank] */
    uint64_t   a_dev_ptr; /* Optional device address when staged on GPU */
    uint64_t   b_dev_ptr;
    size_t     bytes;
} PsLoraPair;

typedef struct {
    int          active;
    char         id[PS_LORA_ID_MAX];
    char         path[PS_LORA_PATH_MAX];
    PsLoraFormat format;
    int32_t      rank;
    float        lora_alpha;
    int          use_rslora;
    float        base_scale;  /* alpha / r (standard) or alpha / sqrt(r) (rsLoRA) */
    uint64_t     fingerprint;
    size_t       total_bytes;
    PsLoraPair  *pairs;
    int          n_pairs;
    int          ref_count;      /* Number of active batch slots currently pinning this adapter */
    uint64_t     last_used_tick; /* Monotonic LRU counter */
} PsLoraAdapter;

typedef struct {
#ifdef _WIN32
    CRITICAL_SECTION lock;
#else
    pthread_mutex_t  lock;
#endif
    int           initialized;
    size_t        budget_bytes; /* 0 => unlimited */
    size_t        used_bytes;
    uint64_t      tick;
    uint64_t      cache_hits;
    uint64_t      cache_misses;
    uint64_t      evictions;
    PsLoraAdapter entries[PS_LORA_POOL_MAX];
    int           slot_adapter_idx[PS_BATCH_MAX_SLOTS];    /* -1 = base model */
    float         slot_scale_mult[PS_BATCH_MAX_SLOTS];     /* multiplier on adapter->base_scale */
    void        (*on_adapter_free)(PsLoraAdapter *adapter, void *ctx);
    void         *on_adapter_free_ctx;
} PsLoraAdapterPool;

/* Lifecycle */
int  ps_lora_pool_init(PsLoraAdapterPool *pool, size_t budget_bytes);
void ps_lora_pool_destroy(PsLoraAdapterPool *pool);

/* Load a PEFT Safetensors (dir or .safetensors + optional sibling adapter_config.json)
   or Psionic GGUF LoRA into the LRU pool. If adapter_id is already resident, touches LRU
   and returns 0 with its existing index. Evicts oldest unpinned adapter(s) as needed to
   respect budget_bytes and PS_LORA_POOL_MAX. */
int  ps_lora_pool_load(PsLoraAdapterPool *pool, const char *adapter_id, const char *path,
                       int *out_pool_idx, char *err, size_t err_cap);

/* Unload an adapter by ID. Refuses with non-zero if currently pinned by an active batch slot. */
int  ps_lora_pool_unload(PsLoraAdapterPool *pool, const char *adapter_id);

/* Find adapter index in [0..PS_LORA_POOL_MAX-1], or -1 if not resident. Touches LRU on hit. */
int  ps_lora_pool_find(PsLoraAdapterPool *pool, const char *adapter_id);

/* Copy up to max_out active adapter IDs into out_ids; returns number of warm adapters written. */
int  ps_lora_pool_list_warm(PsLoraAdapterPool *pool, char (*out_ids)[PS_LORA_ID_MAX], int max_out);

/* Pin or unpin (adapter_id == NULL or "") a batch slot [0..PS_BATCH_MAX_SLOTS-1] to an adapter.
   scale_mult <= 0.0f defaults to 1.0f (using adapter->base_scale verbatim). */
int  ps_lora_pool_pin_slot(PsLoraAdapterPool *pool, int batch_slot,
                           const char *adapter_id, float scale_mult);

/* Build CUDA-Graph-safe PsSlotLoraTable for slots [0..n_slots-1] at (layer_idx, site).
   When use_device_ptrs == 0, populates host pointers (for CPU SGMV); when != 0, device pointers. */
int  ps_lora_pool_build_slot_table(PsLoraAdapterPool *pool, int layer_idx, PsLoraSite site,
                                   int n_slots, int use_device_ptrs, PsSlotLoraTable *out_table);

/* Build PsSlotLoraTable matched by normalized PEFT/GGUF key string (e.g. "layers.0.self_attn.q_proj"). */
int  ps_lora_pool_build_slot_table_by_key(PsLoraAdapterPool *pool, const char *norm_key,
                                          int n_slots, int use_device_ptrs, PsSlotLoraTable *out_table);

/* Build CUDA-Graph-safe PsSlotLoraTable for an arbitrary list of per-slot adapter IDs
   (slot_adapter_ids[s] == NULL or "" => base model zero-op descriptor). */
int  ps_lora_pool_build_table_for_ids(PsLoraAdapterPool *pool, int layer_idx, PsLoraSite site,
                                      const char *const *slot_adapter_ids,
                                      const float *slot_scale_mults,
                                      int n_slots, int use_device_ptrs,
                                      PsSlotLoraTable *out_table);

/* Exact CPU reference batched SGMV:
   For each slot s in [0..n_slots-1]:
     if table->slots[s].scale == 0.0f => zero-op fast path (y[s] untouched)
     else y[s, :] += scale * (x[s, :] @ A^T) @ B^T
   where x is [n_slots, in_dim], y is [n_slots, out_dim], A is [rank, in_dim], B is [out_dim, rank]. */
int  ps_sgmv_lora_apply_cpu(const PsSlotLoraTable *table, const float *x, float *y,
                            int n_slots, int in_dim, int out_dim);

/* Qwen4 CUDA-Graph-safe dynamic SGMV multi-LoRA session hooks (implemented in qwen4-cuda.c,
   with weak fallbacks in qwen4-serve.c for non-CUDA backends). */
struct Qwen4Session;
int         qwen4_sgmv_pool_load(struct Qwen4Session *s, const char *adapter_id,
                                 const char *path, float scale, char *err, size_t err_bytes);
int         qwen4_sgmv_pool_unload(struct Qwen4Session *s, const char *adapter_id);
int         qwen4_sgmv_pool_list_warm(struct Qwen4Session *s,
                                      char (*out_ids)[PS_LORA_ID_MAX], int max_out);
int         qwen4_sgmv_pin_slot(struct Qwen4Session *s, const char *adapter_id, float scale);
const char *qwen4_sgmv_slot_adapter_id(const struct Qwen4Session *s);
uint64_t    qwen4_cuda_graph_launches_total(const struct Qwen4Session *s);
uint64_t    qwen4_cuda_graph_captures_total(const struct Qwen4Session *s);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_SGMV_LORA_H */
