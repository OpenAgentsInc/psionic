/* Firm reason: 5 (model-agnostic C11 G1 VRAM + G2 pinned-RAM LRU prefix pool shared by qwen4-serve and inkling-serve). */
#ifndef _WIN32
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include "psionic-prefix-pool.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
typedef CRITICAL_SECTION PsPoolMutex;
static void ps_pool_mutex_init(PsPoolMutex *m) { InitializeCriticalSection(m); }
static void ps_pool_mutex_destroy(PsPoolMutex *m) { DeleteCriticalSection(m); }
static void ps_pool_mutex_lock(PsPoolMutex *m) { EnterCriticalSection(m); }
static void ps_pool_mutex_unlock(PsPoolMutex *m) { LeaveCriticalSection(m); }
static double ps_pool_now_ms(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return freq.QuadPart > 0 ? ((double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart) : 0.0;
}
#else
#include <pthread.h>
typedef pthread_mutex_t PsPoolMutex;
static void ps_pool_mutex_init(PsPoolMutex *m) { pthread_mutex_init(m, NULL); }
static void ps_pool_mutex_destroy(PsPoolMutex *m) { pthread_mutex_destroy(m); }
static void ps_pool_mutex_lock(PsPoolMutex *m) { pthread_mutex_lock(m); }
static void ps_pool_mutex_unlock(PsPoolMutex *m) { pthread_mutex_unlock(m); }
static double ps_pool_now_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

#define PS_POOL_DEFAULT_SLOTS       16
#define PS_POOL_DEFAULT_MAX_TOKENS  262144
#define PS_POOL_DEFAULT_G1_MB       1024
#define PS_POOL_DEFAULT_G2_MB       2048
#define PS_POOL_DEFAULT_ZDR_TTL_SEC 3600

void ps_prefix_pool_zero_buffer(void *ptr, size_t len) {
    if (!ptr || len == 0) return;
    volatile uint8_t *vp = (volatile uint8_t *)ptr;
    for (size_t i = 0; i < len; i++) {
        vp[i] = 0u;
    }
}

static void *default_alloc_host(void *ctx, size_t bytes) {
    (void)ctx;
    return malloc(bytes > 0 ? bytes : 1u);
}

static void default_free_host(void *ctx, void *ptr, size_t bytes) {
    (void)ctx;
    (void)bytes;
    free(ptr);
}

static int default_copy_host(void *ctx, void *dst, const void *src, size_t bytes) {
    (void)ctx;
    if (bytes > 0 && dst && src) memcpy(dst, src, bytes);
    return 0;
}

static void default_zero_host(void *ctx, void *ptr, size_t bytes) {
    (void)ctx;
    ps_prefix_pool_zero_buffer(ptr, bytes);
}

static uint64_t ps_hash_tokens(uint64_t salt_id, const int32_t *tokens, int n_tokens) {
    uint64_t h = 14695981039346656037ULL ^ (salt_id * 0x9E3779B97F4A7C15ULL);
    const uint8_t *p = (const uint8_t *)tokens;
    size_t n = (size_t)n_tokens * sizeof(int32_t);
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct {
    int          occupied;
    int          tier;        /* PS_PREFIX_TIER_G1 or PS_PREFIX_TIER_G2 */
    uint64_t     salt_id;
    uint64_t     token_hash;
    int32_t     *tokens;
    int          n_tokens;
    void        *blob;
    size_t       blob_bytes;
    uint64_t     lru_tick;
    int64_t      created_ms;
    int64_t      expires_ms;  /* 0 => never expires */
} PsPrefixEntry;

struct PsPrefixPool {
    PsPoolMutex      mu;
    PsPrefixPoolOps  ops;
    int              max_slots;
    int              max_tokens;
    int64_t          g1_budget_mb;
    int64_t          g2_budget_mb;
    int64_t          g1_budget_bytes;
    int64_t          g2_budget_bytes;
    int64_t          ttl_ms;
    int              zdr_mode;
    uint64_t         tick_seq;

    PsPrefixEntry   *entries;
    int              active_slots;
    int              g1_slots;
    int              g2_slots;
    int64_t          g1_used_bytes;
    int64_t          g2_used_bytes;

    uint64_t         g1_hits;
    uint64_t         g2_hits;
    uint64_t         misses;
    uint64_t         g1_demotions;
    uint64_t         g2_promotions;
    uint64_t         evictions;
    uint64_t         ttl_sweeps;
    uint64_t         zdr_zeroings;
    double           last_g1_restore_ms;
    double           last_g2_restore_ms;
};

void ps_prefix_pool_config_default(PsPrefixPoolConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_slots  = PS_POOL_DEFAULT_SLOTS;
    cfg->max_tokens = PS_POOL_DEFAULT_MAX_TOKENS;
    cfg->g1_vram_mb = PS_POOL_DEFAULT_G1_MB;
    cfg->g2_ram_mb  = PS_POOL_DEFAULT_G2_MB;
    cfg->ttl_sec    = 0;
    cfg->zdr_mode   = 0;
}

static void ps_entry_release_locked(PsPrefixPool *pool, PsPrefixEntry *e, int count_eviction) {
    if (!e || !e->occupied) return;
    if (e->blob) {
        if (pool->zdr_mode) {
            if (e->tier == PS_PREFIX_TIER_G1) {
                pool->ops.zero_g1(pool->ops.ctx, e->blob, e->blob_bytes);
            } else {
                pool->ops.zero_g2(pool->ops.ctx, e->blob, e->blob_bytes);
            }
            pool->zdr_zeroings++;
        }
        if (e->tier == PS_PREFIX_TIER_G1) {
            pool->ops.free_g1(pool->ops.ctx, e->blob, e->blob_bytes);
            pool->g1_used_bytes -= (int64_t)e->blob_bytes;
            if (pool->g1_used_bytes < 0) pool->g1_used_bytes = 0;
            if (pool->g1_slots > 0) pool->g1_slots--;
        } else if (e->tier == PS_PREFIX_TIER_G2) {
            pool->ops.free_g2(pool->ops.ctx, e->blob, e->blob_bytes);
            pool->g2_used_bytes -= (int64_t)e->blob_bytes;
            if (pool->g2_used_bytes < 0) pool->g2_used_bytes = 0;
            if (pool->g2_slots > 0) pool->g2_slots--;
        }
        e->blob = NULL;
    }
    if (e->tokens) {
        if (pool->zdr_mode && e->n_tokens > 0) {
            ps_prefix_pool_zero_buffer(e->tokens, (size_t)e->n_tokens * sizeof(int32_t));
        }
        free(e->tokens);
        e->tokens = NULL;
    }
    e->occupied = 0;
    e->tier = PS_PREFIX_TIER_NONE;
    e->salt_id = 0;
    e->token_hash = 0;
    e->n_tokens = 0;
    e->blob_bytes = 0;
    e->lru_tick = 0;
    e->created_ms = 0;
    e->expires_ms = 0;
    if (pool->active_slots > 0) pool->active_slots--;
    if (count_eviction) pool->evictions++;
}

static int ps_find_lru_in_tier_locked(const PsPrefixPool *pool, int tier, int exclude_idx) {
    int best = -1;
    uint64_t best_tick = UINT64_MAX;
    for (int i = 0; i < pool->max_slots; i++) {
        if (i == exclude_idx) continue;
        const PsPrefixEntry *e = &pool->entries[i];
        if (!e->occupied) continue;
        if (tier != PS_PREFIX_TIER_NONE && e->tier != tier) continue;
        if (best < 0 || e->lru_tick < best_tick) {
            best = i;
            best_tick = e->lru_tick;
        }
    }
    return best;
}

static int ps_ensure_g2_space_locked(PsPrefixPool *pool, int64_t need_bytes, int exclude_idx) {
    if (pool->g2_budget_bytes <= 0 || need_bytes > pool->g2_budget_bytes) return -1;
    while (pool->g2_used_bytes + need_bytes > pool->g2_budget_bytes) {
        int victim = ps_find_lru_in_tier_locked(pool, PS_PREFIX_TIER_G2, exclude_idx);
        if (victim < 0) return -1;
        ps_entry_release_locked(pool, &pool->entries[victim], 1);
    }
    return 0;
}

static int ps_demote_g1_entry_locked(PsPrefixPool *pool, int idx) {
    PsPrefixEntry *e = &pool->entries[idx];
    if (!e->occupied || e->tier != PS_PREFIX_TIER_G1) return -1;
    if (pool->g2_budget_bytes <= 0 || (int64_t)e->blob_bytes > pool->g2_budget_bytes) {
        ps_entry_release_locked(pool, e, 1);
        return 0;
    }
    if (ps_ensure_g2_space_locked(pool, (int64_t)e->blob_bytes, idx) != 0) {
        ps_entry_release_locked(pool, e, 1);
        return 0;
    }
    void *g2_buf = pool->ops.alloc_g2(pool->ops.ctx, e->blob_bytes);
    if (!g2_buf) {
        ps_entry_release_locked(pool, e, 1);
        return 0;
    }
    if (pool->ops.copy_from_g1(pool->ops.ctx, g2_buf, e->blob, e->blob_bytes) != 0) {
        if (pool->zdr_mode) {
            pool->ops.zero_g2(pool->ops.ctx, g2_buf, e->blob_bytes);
            pool->zdr_zeroings++;
        }
        pool->ops.free_g2(pool->ops.ctx, g2_buf, e->blob_bytes);
        ps_entry_release_locked(pool, e, 1);
        return 0;
    }
    if (pool->zdr_mode) {
        pool->ops.zero_g1(pool->ops.ctx, e->blob, e->blob_bytes);
        pool->zdr_zeroings++;
    }
    pool->ops.free_g1(pool->ops.ctx, e->blob, e->blob_bytes);
    pool->g1_used_bytes -= (int64_t)e->blob_bytes;
    if (pool->g1_used_bytes < 0) pool->g1_used_bytes = 0;
    if (pool->g1_slots > 0) pool->g1_slots--;

    e->blob = g2_buf;
    e->tier = PS_PREFIX_TIER_G2;
    pool->g2_used_bytes += (int64_t)e->blob_bytes;
    pool->g2_slots++;
    pool->g1_demotions++;
    return 0;
}

static int ps_ensure_g1_space_locked(PsPrefixPool *pool, int64_t need_bytes, int exclude_idx) {
    if (pool->g1_budget_bytes <= 0 || need_bytes > pool->g1_budget_bytes) return -1;
    while (pool->g1_used_bytes + need_bytes > pool->g1_budget_bytes) {
        int victim = ps_find_lru_in_tier_locked(pool, PS_PREFIX_TIER_G1, exclude_idx);
        if (victim < 0) return -1;
        ps_demote_g1_entry_locked(pool, victim);
    }
    return 0;
}

static int ps_sweep_expired_locked(PsPrefixPool *pool, int64_t now_ms) {
    if (now_ms <= 0) return 0;
    int swept = 0;
    for (int i = 0; i < pool->max_slots; i++) {
        PsPrefixEntry *e = &pool->entries[i];
        if (e->occupied && e->expires_ms > 0 && now_ms >= e->expires_ms) {
            ps_entry_release_locked(pool, e, 1);
            pool->ttl_sweeps++;
            swept++;
        }
    }
    return swept;
}

int ps_prefix_pool_create_ex(const PsPrefixPoolConfig *cfg, const PsPrefixPoolOps *ops,
                             PsPrefixPool **out_pool) {
    if (!out_pool) return -1;
    *out_pool = NULL;

    PsPrefixPoolConfig eff;
    if (cfg) {
        eff = *cfg;
    } else {
        ps_prefix_pool_config_default(&eff);
    }
    if (eff.max_slots <= 0) eff.max_slots = PS_POOL_DEFAULT_SLOTS;
    if (eff.max_slots > PS_PREFIX_POOL_MAX_SLOTS_CAP) eff.max_slots = PS_PREFIX_POOL_MAX_SLOTS_CAP;
    if (eff.max_tokens <= 0) eff.max_tokens = PS_POOL_DEFAULT_MAX_TOKENS;

    int64_t g1_mb = (eff.g1_vram_mb == 0) ? PS_POOL_DEFAULT_G1_MB : (eff.g1_vram_mb < 0 ? 0 : eff.g1_vram_mb);
    int64_t g2_mb = (eff.g2_ram_mb == 0) ? PS_POOL_DEFAULT_G2_MB : (eff.g2_ram_mb < 0 ? 0 : eff.g2_ram_mb);
    int ttl_sec = eff.ttl_sec;
    if (ttl_sec <= 0 && eff.zdr_mode) ttl_sec = PS_POOL_DEFAULT_ZDR_TTL_SEC;

    PsPrefixPool *p = (PsPrefixPool *)calloc(1, sizeof(*p));
    if (!p) return -1;
    p->entries = (PsPrefixEntry *)calloc((size_t)eff.max_slots, sizeof(PsPrefixEntry));
    if (!p->entries) {
        free(p);
        return -1;
    }

    ps_pool_mutex_init(&p->mu);
    p->max_slots       = eff.max_slots;
    p->max_tokens      = eff.max_tokens;
    p->g1_budget_mb    = g1_mb;
    p->g2_budget_mb    = g2_mb;
    p->g1_budget_bytes = g1_mb * 1024LL * 1024LL;
    p->g2_budget_bytes = g2_mb * 1024LL * 1024LL;
    p->ttl_ms          = (ttl_sec > 0) ? ((int64_t)ttl_sec * 1000LL) : 0LL;
    p->zdr_mode        = eff.zdr_mode ? 1 : 0;

    p->ops.ctx          = ops ? ops->ctx : NULL;
    p->ops.alloc_g1     = (ops && ops->alloc_g1) ? ops->alloc_g1 : default_alloc_host;
    p->ops.free_g1      = (ops && ops->free_g1) ? ops->free_g1 : default_free_host;
    p->ops.copy_to_g1   = (ops && ops->copy_to_g1) ? ops->copy_to_g1 : default_copy_host;
    p->ops.copy_from_g1 = (ops && ops->copy_from_g1) ? ops->copy_from_g1 : default_copy_host;
    p->ops.zero_g1      = (ops && ops->zero_g1) ? ops->zero_g1 : default_zero_host;
    p->ops.alloc_g2     = (ops && ops->alloc_g2) ? ops->alloc_g2 : default_alloc_host;
    p->ops.free_g2      = (ops && ops->free_g2) ? ops->free_g2 : default_free_host;
    p->ops.zero_g2      = (ops && ops->zero_g2) ? ops->zero_g2 : default_zero_host;

    *out_pool = p;
    return 0;
}

int ps_prefix_pool_create(const PsPrefixPoolConfig *cfg, PsPrefixPool **out_pool) {
    return ps_prefix_pool_create_ex(cfg, NULL, out_pool);
}

void ps_prefix_pool_destroy(PsPrefixPool *pool) {
    if (!pool) return;
    ps_pool_mutex_lock(&pool->mu);
    for (int i = 0; i < pool->max_slots; i++) {
        if (pool->entries[i].occupied) {
            ps_entry_release_locked(pool, &pool->entries[i], 0);
        }
    }
    free(pool->entries);
    pool->entries = NULL;
    ps_pool_mutex_unlock(&pool->mu);
    ps_pool_mutex_destroy(&pool->mu);
    free(pool);
}

int ps_prefix_pool_save(PsPrefixPool *pool,
                        uint64_t salt_id,
                        const int32_t *tokens,
                        int n_tokens,
                        const void *blob,
                        size_t blob_bytes,
                        int64_t now_ms) {
    if (!pool || !tokens || n_tokens <= 0 || n_tokens > pool->max_tokens) return -1;
    if (blob_bytes > 0 && !blob) return -1;
    if (blob_bytes == 0) return -1;

    ps_pool_mutex_lock(&pool->mu);
    if (now_ms > 0) (void)ps_sweep_expired_locked(pool, now_ms);

    uint64_t th = ps_hash_tokens(salt_id, tokens, n_tokens);
    int slot = -1;

    /* Check if identical (salt_id, tokens) already exists -> replace it. */
    for (int i = 0; i < pool->max_slots; i++) {
        PsPrefixEntry *e = &pool->entries[i];
        if (e->occupied && e->salt_id == salt_id && e->n_tokens == n_tokens &&
            e->token_hash == th &&
            memcmp(e->tokens, tokens, (size_t)n_tokens * sizeof(int32_t)) == 0) {
            ps_entry_release_locked(pool, e, 0);
            slot = i;
            break;
        }
    }

    /* Otherwise find free slot or evict global LRU slot. */
    if (slot < 0) {
        for (int i = 0; i < pool->max_slots; i++) {
            if (!pool->entries[i].occupied) {
                slot = i;
                break;
            }
        }
    }
    if (slot < 0) {
        slot = ps_find_lru_in_tier_locked(pool, PS_PREFIX_TIER_NONE, -1);
        if (slot < 0) {
            ps_pool_mutex_unlock(&pool->mu);
            return -1;
        }
        ps_entry_release_locked(pool, &pool->entries[slot], 1);
    }

    int target_tier = PS_PREFIX_TIER_NONE;
    void *dst_blob = NULL;

    if (pool->g1_budget_bytes > 0 && (int64_t)blob_bytes <= pool->g1_budget_bytes) {
        if (ps_ensure_g1_space_locked(pool, (int64_t)blob_bytes, slot) == 0) {
            dst_blob = pool->ops.alloc_g1(pool->ops.ctx, blob_bytes);
            if (dst_blob) {
                if (pool->ops.copy_to_g1(pool->ops.ctx, dst_blob, blob, blob_bytes) == 0) {
                    target_tier = PS_PREFIX_TIER_G1;
                } else {
                    if (pool->zdr_mode) {
                        pool->ops.zero_g1(pool->ops.ctx, dst_blob, blob_bytes);
                        pool->zdr_zeroings++;
                    }
                    pool->ops.free_g1(pool->ops.ctx, dst_blob, blob_bytes);
                    dst_blob = NULL;
                }
            }
        }
    }

    if (target_tier == PS_PREFIX_TIER_NONE &&
        pool->g2_budget_bytes > 0 && (int64_t)blob_bytes <= pool->g2_budget_bytes) {
        if (ps_ensure_g2_space_locked(pool, (int64_t)blob_bytes, slot) == 0) {
            dst_blob = pool->ops.alloc_g2(pool->ops.ctx, blob_bytes);
            if (dst_blob) {
                memcpy(dst_blob, blob, blob_bytes);
                target_tier = PS_PREFIX_TIER_G2;
            }
        }
    }

    if (target_tier == PS_PREFIX_TIER_NONE || !dst_blob) {
        ps_pool_mutex_unlock(&pool->mu);
        return -1;
    }

    int32_t *tok_copy = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    if (!tok_copy) {
        if (target_tier == PS_PREFIX_TIER_G1) {
            if (pool->zdr_mode) {
                pool->ops.zero_g1(pool->ops.ctx, dst_blob, blob_bytes);
                pool->zdr_zeroings++;
            }
            pool->ops.free_g1(pool->ops.ctx, dst_blob, blob_bytes);
        } else {
            if (pool->zdr_mode) {
                pool->ops.zero_g2(pool->ops.ctx, dst_blob, blob_bytes);
                pool->zdr_zeroings++;
            }
            pool->ops.free_g2(pool->ops.ctx, dst_blob, blob_bytes);
        }
        ps_pool_mutex_unlock(&pool->mu);
        return -1;
    }
    memcpy(tok_copy, tokens, (size_t)n_tokens * sizeof(int32_t));

    PsPrefixEntry *e = &pool->entries[slot];
    e->occupied   = 1;
    e->tier       = target_tier;
    e->salt_id    = salt_id;
    e->token_hash = th;
    e->tokens     = tok_copy;
    e->n_tokens   = n_tokens;
    e->blob       = dst_blob;
    e->blob_bytes = blob_bytes;
    e->lru_tick   = ++pool->tick_seq;
    e->created_ms = now_ms;
    e->expires_ms = (pool->ttl_ms > 0 && now_ms > 0) ? (now_ms + pool->ttl_ms) : 0LL;

    pool->active_slots++;
    if (target_tier == PS_PREFIX_TIER_G1) {
        pool->g1_slots++;
        pool->g1_used_bytes += (int64_t)blob_bytes;
    } else {
        pool->g2_slots++;
        pool->g2_used_bytes += (int64_t)blob_bytes;
    }

    ps_pool_mutex_unlock(&pool->mu);
    return 0;
}

int ps_prefix_pool_lookup(PsPrefixPool *pool,
                          uint64_t salt_id,
                          const int32_t *tokens,
                          int n_tokens,
                          int64_t now_ms,
                          void *out_blob,
                          size_t out_cap,
                          size_t *out_blob_bytes,
                          int *out_matched_tokens,
                          int *out_tier) {
    if (out_blob_bytes) *out_blob_bytes = 0;
    if (out_matched_tokens) *out_matched_tokens = 0;
    if (out_tier) *out_tier = PS_PREFIX_TIER_NONE;
    if (!pool || !tokens || n_tokens <= 0) return -1;

    ps_pool_mutex_lock(&pool->mu);
    if (now_ms > 0) (void)ps_sweep_expired_locked(pool, now_ms);

    int best_idx = -1;
    int best_len = 0;
    for (int i = 0; i < pool->max_slots; i++) {
        const PsPrefixEntry *e = &pool->entries[i];
        if (!e->occupied) continue;
        /* Strict tenant salt isolation: NEVER match across different salt_id. */
        if (e->salt_id != salt_id) continue;
        if (e->n_tokens <= 0 || e->n_tokens > n_tokens) continue;
        if (e->n_tokens < best_len) continue;
        if (e->n_tokens == best_len && best_idx >= 0 &&
            pool->entries[best_idx].tier == PS_PREFIX_TIER_G1 && e->tier != PS_PREFIX_TIER_G1) {
            continue;
        }
        if (memcmp(e->tokens, tokens, (size_t)e->n_tokens * sizeof(int32_t)) == 0) {
            best_idx = i;
            best_len = e->n_tokens;
        }
    }

    if (best_idx < 0) {
        pool->misses++;
        ps_pool_mutex_unlock(&pool->mu);
        return 0;
    }

    PsPrefixEntry *e = &pool->entries[best_idx];
    if (out_blob_bytes) *out_blob_bytes = e->blob_bytes;
    if (out_matched_tokens) *out_matched_tokens = e->n_tokens;
    if (out_tier) *out_tier = e->tier;

    if (out_blob != NULL) {
        if (out_cap < e->blob_bytes) {
            ps_pool_mutex_unlock(&pool->mu);
            return -2;
        }
        double t0 = ps_pool_now_ms();
        int copy_rc = 0;
        if (e->tier == PS_PREFIX_TIER_G1) {
            copy_rc = pool->ops.copy_from_g1(pool->ops.ctx, out_blob, e->blob, e->blob_bytes);
            double dt = ps_pool_now_ms() - t0;
            if (copy_rc != 0) {
                ps_pool_mutex_unlock(&pool->mu);
                return -1;
            }
            pool->g1_hits++;
            pool->last_g1_restore_ms = dt;
        } else {
            memcpy(out_blob, e->blob, e->blob_bytes);
            double dt = ps_pool_now_ms() - t0;
            pool->g2_hits++;
            pool->last_g2_restore_ms = dt;
            /* Best-effort promote hot G2 entry back into G1 VRAM. */
            if (pool->g1_budget_bytes > 0 && (int64_t)e->blob_bytes <= pool->g1_budget_bytes) {
                if (ps_ensure_g1_space_locked(pool, (int64_t)e->blob_bytes, best_idx) == 0) {
                    void *g1_buf = pool->ops.alloc_g1(pool->ops.ctx, e->blob_bytes);
                    if (g1_buf) {
                        if (pool->ops.copy_to_g1(pool->ops.ctx, g1_buf, e->blob, e->blob_bytes) == 0) {
                            if (pool->zdr_mode) {
                                pool->ops.zero_g2(pool->ops.ctx, e->blob, e->blob_bytes);
                                pool->zdr_zeroings++;
                            }
                            pool->ops.free_g2(pool->ops.ctx, e->blob, e->blob_bytes);
                            pool->g2_used_bytes -= (int64_t)e->blob_bytes;
                            if (pool->g2_used_bytes < 0) pool->g2_used_bytes = 0;
                            if (pool->g2_slots > 0) pool->g2_slots--;
                            e->blob = g1_buf;
                            e->tier = PS_PREFIX_TIER_G1;
                            pool->g1_used_bytes += (int64_t)e->blob_bytes;
                            pool->g1_slots++;
                            pool->g2_promotions++;
                        } else {
                            if (pool->zdr_mode) {
                                pool->ops.zero_g1(pool->ops.ctx, g1_buf, e->blob_bytes);
                                pool->zdr_zeroings++;
                            }
                            pool->ops.free_g1(pool->ops.ctx, g1_buf, e->blob_bytes);
                        }
                    }
                }
            }
        }
        e->lru_tick = ++pool->tick_seq;
        if (pool->ttl_ms > 0 && now_ms > 0) {
            e->expires_ms = now_ms + pool->ttl_ms;
        }
    }

    ps_pool_mutex_unlock(&pool->mu);
    return 1;
}

int ps_prefix_pool_evict_lru(PsPrefixPool *pool) {
    if (!pool) return 0;
    ps_pool_mutex_lock(&pool->mu);
    int victim = ps_find_lru_in_tier_locked(pool, PS_PREFIX_TIER_NONE, -1);
    if (victim >= 0) {
        ps_entry_release_locked(pool, &pool->entries[victim], 1);
        ps_pool_mutex_unlock(&pool->mu);
        return 1;
    }
    ps_pool_mutex_unlock(&pool->mu);
    return 0;
}

int ps_prefix_pool_evict_salt(PsPrefixPool *pool, uint64_t salt_id) {
    if (!pool) return 0;
    ps_pool_mutex_lock(&pool->mu);
    int evicted = 0;
    for (int i = 0; i < pool->max_slots; i++) {
        if (pool->entries[i].occupied && pool->entries[i].salt_id == salt_id) {
            ps_entry_release_locked(pool, &pool->entries[i], 1);
            evicted++;
        }
    }
    ps_pool_mutex_unlock(&pool->mu);
    return evicted;
}

int ps_prefix_pool_sweep_expired(PsPrefixPool *pool, int64_t now_ms) {
    if (!pool) return 0;
    ps_pool_mutex_lock(&pool->mu);
    int swept = ps_sweep_expired_locked(pool, now_ms);
    ps_pool_mutex_unlock(&pool->mu);
    return swept;
}

void ps_prefix_pool_clear(PsPrefixPool *pool) {
    if (!pool) return;
    ps_pool_mutex_lock(&pool->mu);
    for (int i = 0; i < pool->max_slots; i++) {
        if (pool->entries[i].occupied) {
            ps_entry_release_locked(pool, &pool->entries[i], 1);
        }
    }
    ps_pool_mutex_unlock(&pool->mu);
}

void ps_prefix_pool_stats(PsPrefixPool *pool, PsPrefixPoolStats *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!pool) return;
    ps_pool_mutex_lock(&pool->mu);
    out_stats->max_slots          = pool->max_slots;
    out_stats->max_tokens         = pool->max_tokens;
    out_stats->active_slots       = pool->active_slots;
    out_stats->g1_slots           = pool->g1_slots;
    out_stats->g2_slots           = pool->g2_slots;
    out_stats->g1_budget_mb       = pool->g1_budget_mb;
    out_stats->g2_budget_mb       = pool->g2_budget_mb;
    out_stats->g1_used_bytes      = pool->g1_used_bytes;
    out_stats->g2_used_bytes      = pool->g2_used_bytes;
    out_stats->g1_hits            = pool->g1_hits;
    out_stats->g2_hits            = pool->g2_hits;
    out_stats->misses             = pool->misses;
    out_stats->g1_demotions       = pool->g1_demotions;
    out_stats->g2_promotions      = pool->g2_promotions;
    out_stats->evictions          = pool->evictions;
    out_stats->ttl_sweeps         = pool->ttl_sweeps;
    out_stats->zdr_zeroings       = pool->zdr_zeroings;
    out_stats->last_g1_restore_ms = pool->last_g1_restore_ms;
    out_stats->last_g2_restore_ms = pool->last_g2_restore_ms;
    ps_pool_mutex_unlock(&pool->mu);
}
