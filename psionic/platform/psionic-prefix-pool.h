/* Firm reason: 5 (model-agnostic C11 G1 VRAM + G2 pinned-RAM LRU prefix pool shared by qwen4-serve and inkling-serve). */
#ifndef PSIONIC_PREFIX_POOL_H
#define PSIONIC_PREFIX_POOL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PS_PREFIX_POOL_MAX_SLOTS_CAP 256

typedef enum {
    PS_PREFIX_TIER_NONE = 0,
    PS_PREFIX_TIER_G1   = 1, /* Fast accelerator VRAM tier */
    PS_PREFIX_TIER_G2   = 2  /* Host pinned RAM spill tier */
} PsPrefixTier;

typedef struct {
    int     max_slots;   /* 1..256 (<=0 => default 16) */
    int     max_tokens;  /* max tokens per cached prefix (<=0 => default 262144) */
    int64_t g1_vram_mb;  /* G1 VRAM budget in MiB (0 => default 1024, <0 => disable G1) */
    int64_t g2_ram_mb;   /* G2 pinned host-RAM budget in MiB (0 => default 2048, <0 => disable G2) */
    int     ttl_sec;     /* entry TTL in seconds (0 => no TTL unless zdr_mode != 0 -> 3600s) */
    int     zdr_mode;    /* non-zero => strict volatile zeroization on eviction/TTL/overwrite/destroy */
} PsPrefixPoolConfig;

/* Optional custom allocator/copy/zero hooks (e.g., CUDA device VRAM / pinned RAM).
   When NULL or individual fields are NULL, falls back to standard host memory + volatile zeroing. */
typedef struct {
    void  *ctx;
    void  *(*alloc_g1)(void *ctx, size_t bytes);
    void   (*free_g1)(void *ctx, void *ptr, size_t bytes);
    int    (*copy_to_g1)(void *ctx, void *dst_g1, const void *src_host, size_t bytes);
    int    (*copy_from_g1)(void *ctx, void *dst_host, const void *src_g1, size_t bytes);
    void   (*zero_g1)(void *ctx, void *ptr_g1, size_t bytes);
    void  *(*alloc_g2)(void *ctx, size_t bytes);
    void   (*free_g2)(void *ctx, void *ptr, size_t bytes);
    void   (*zero_g2)(void *ctx, void *ptr_g2, size_t bytes);
} PsPrefixPoolOps;

typedef struct {
    int      max_slots;
    int      max_tokens;
    int      active_slots;
    int      g1_slots;
    int      g2_slots;
    int64_t  g1_budget_mb;
    int64_t  g2_budget_mb;
    int64_t  g1_used_bytes;
    int64_t  g2_used_bytes;
    uint64_t g1_hits;
    uint64_t g2_hits;
    uint64_t misses;
    uint64_t g1_demotions;
    uint64_t g2_promotions;
    uint64_t evictions;
    uint64_t ttl_sweeps;
    uint64_t zdr_zeroings;
    double   last_g1_restore_ms;
    double   last_g2_restore_ms;
} PsPrefixPoolStats;

typedef struct PsPrefixPool PsPrefixPool;

/* Explicit volatile zeroization barrier safe against dead-store elimination. */
void ps_prefix_pool_zero_buffer(void *ptr, size_t len);

/* Populate cfg with sane defaults. */
void ps_prefix_pool_config_default(PsPrefixPoolConfig *cfg);

/* Create/destroy thread-safe prefix pool. Returns 0 on success, -1 on error. */
int  ps_prefix_pool_create(const PsPrefixPoolConfig *cfg, PsPrefixPool **out_pool);
int  ps_prefix_pool_create_ex(const PsPrefixPoolConfig *cfg, const PsPrefixPoolOps *ops,
                              PsPrefixPool **out_pool);
void ps_prefix_pool_destroy(PsPrefixPool *pool);

/* Save opaque prefix state blob keyed by (salt_id, tokens[0..n_tokens-1]).
   If an identical (salt_id, tokens) entry exists, replaces it in place.
   Otherwise places in G1 (demoting LRU G1 entries to G2 or evicting as needed),
   falling back to G2 if blob_bytes exceeds G1 budget.
   Returns 0 on success, -1 on error or if blob does not fit in any enabled tier. */
int ps_prefix_pool_save(PsPrefixPool *pool,
                        uint64_t salt_id,
                        const int32_t *tokens,
                        int n_tokens,
                        const void *blob,
                        size_t blob_bytes,
                        int64_t now_ms);

/* Lookup longest matching prefix stored under the EXACT same salt_id.
   NEVER matches across different salt_id values.
   Sweeps expired entries before matching.
   If out_blob != NULL and out_cap >= matched blob_bytes, copies the blob into out_blob.
   If out_blob == NULL, performs a metadata-only query (sets *out_blob_bytes and *out_matched_tokens).
   Returns:
     1  on hit (sets *out_matched_tokens, *out_blob_bytes, *out_tier if non-NULL)
     0  on miss (increments misses counter)
    -2  if hit found but out_blob != NULL and out_cap < blob_bytes (sets *out_blob_bytes)
    -1  on invalid argument */
int ps_prefix_pool_lookup(PsPrefixPool *pool,
                          uint64_t salt_id,
                          const int32_t *tokens,
                          int n_tokens,
                          int64_t now_ms,
                          void *out_blob,
                          size_t out_cap,
                          size_t *out_blob_bytes,
                          int *out_matched_tokens,
                          int *out_tier);

/* Evict the single least-recently-used entry across the pool. Returns 1 if evicted, 0 if empty. */
int ps_prefix_pool_evict_lru(PsPrefixPool *pool);

/* Evict all entries belonging to salt_id. Returns number of entries evicted. */
int ps_prefix_pool_evict_salt(PsPrefixPool *pool, uint64_t salt_id);

/* Sweep and evict all entries with expires_ms > 0 && now_ms >= expires_ms. Returns count swept. */
int ps_prefix_pool_sweep_expired(PsPrefixPool *pool, int64_t now_ms);

/* Evict all entries (zeroing buffers if zdr_mode != 0). */
void ps_prefix_pool_clear(PsPrefixPool *pool);

/* Snapshot live pool statistics in a thread-safe manner. */
void ps_prefix_pool_stats(PsPrefixPool *pool, PsPrefixPoolStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_PREFIX_POOL_H */
