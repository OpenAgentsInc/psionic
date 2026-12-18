/* Breakable prefill CUDA graphs (`PcBreakableGraph`) and single-buffer per-device
   logits aliasing (`PcGraphSharedOutput`) (#1270). */
#define _POSIX_C_SOURCE 200809L
#include "cuda-breakable-graph.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

static INIT_ONCE        g_bg_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_bg_cs;
static BOOL CALLBACK pc_bg_init_cs(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&g_bg_cs);
    return TRUE;
}
static void pc_bg_lock(void) {
    InitOnceExecuteOnce(&g_bg_once, pc_bg_init_cs, NULL, NULL);
    EnterCriticalSection(&g_bg_cs);
}
static void pc_bg_unlock(void) { LeaveCriticalSection(&g_bg_cs); }
#define PC_BG_TLS __declspec(thread)
#else
#include <pthread.h>

static pthread_mutex_t g_bg_mu = PTHREAD_MUTEX_INITIALIZER;
static void pc_bg_lock(void)   { pthread_mutex_lock(&g_bg_mu); }
static void pc_bg_unlock(void) { pthread_mutex_unlock(&g_bg_mu); }
#define PC_BG_TLS _Thread_local
#endif

#define PC_MAX_TRACKED_DEVICES 64

/* ---- Process-wide CUDA graph memory pool lease ---- */

struct PcGraphPoolLease {
    int      device_ordinal;
    uint64_t pool_id;
    size_t   refs;
};

static PcGraphPoolLease *g_active_pools[PC_MAX_TRACKED_DEVICES];
static uint64_t          g_next_pool_id = 1u;

static int pc_norm_dev(int device_ordinal) {
    if (device_ordinal < 0) {
        int d = pc_device_ordinal();
        device_ordinal = (d >= 0) ? d : 0;
    }
    if (device_ordinal >= PC_MAX_TRACKED_DEVICES) {
        device_ordinal %= PC_MAX_TRACKED_DEVICES;
    }
    return device_ordinal;
}

PcStatus pc_graph_pool_acquire(int device_ordinal, PcGraphPoolLease **out_lease) {
    if (!out_lease) return PC_ARGUMENT;
    *out_lease = NULL;
    int dev = pc_norm_dev(device_ordinal);
    pc_bg_lock();
    PcGraphPoolLease *cur = g_active_pools[dev];
    if (cur) {
        cur->refs++;
        *out_lease = cur;
        pc_bg_unlock();
        return PC_OK;
    }
    cur = (PcGraphPoolLease *)calloc(1, sizeof(*cur));
    if (!cur) {
        pc_bg_unlock();
        return PC_MEMORY;
    }
    cur->device_ordinal = dev;
    cur->pool_id        = g_next_pool_id++;
    cur->refs           = 1u;
    g_active_pools[dev] = cur;
    *out_lease          = cur;
    pc_bg_unlock();
    return PC_OK;
}

void pc_graph_pool_retain(PcGraphPoolLease *lease) {
    if (!lease) return;
    pc_bg_lock();
    lease->refs++;
    pc_bg_unlock();
}

void pc_graph_pool_release(PcGraphPoolLease *lease) {
    if (!lease) return;
    int do_free = 0;
    pc_bg_lock();
    if (lease->refs > 0 && --lease->refs == 0) {
        if (lease->device_ordinal >= 0 && lease->device_ordinal < PC_MAX_TRACKED_DEVICES &&
            g_active_pools[lease->device_ordinal] == lease) {
            g_active_pools[lease->device_ordinal] = NULL;
        }
        do_free = 1;
    }
    pc_bg_unlock();
    if (do_free) {
        (void)pc_trim_graph_mem();
        free(lease);
    }
}

uint64_t pc_graph_pool_id(const PcGraphPoolLease *lease) {
    return lease ? lease->pool_id : 0u;
}

int pc_graph_pool_device(const PcGraphPoolLease *lease) {
    return lease ? lease->device_ordinal : -1;
}

size_t pc_graph_pool_refcount(const PcGraphPoolLease *lease) {
    if (!lease) return 0u;
    pc_bg_lock();
    size_t r = lease->refs;
    pc_bg_unlock();
    return r;
}

void pc_graph_pool_reset_for_test(void) {
    pc_bg_lock();
    for (int i = 0; i < PC_MAX_TRACKED_DEVICES; i++) {
        g_active_pools[i] = NULL;
    }
    g_next_pool_id = 1u;
    pc_bg_unlock();
}

/* ---- Segmented Breakable CUDA Graph (`PcBreakableGraph`) ---- */

typedef struct {
    PcBreakableEagerFn fn;
    void              *ctx;
    void              *owned_copy;
} PcBreakableBreak;

typedef struct {
    int64_t           key[PC_BREAKABLE_MAX_KEY_WORDS];
    size_t            key_len;
    uint64_t          last_used;
    PcGraph          *segments;
    size_t           *seg_nodes;
    size_t            n_segments;
    size_t            cap_segments;
    size_t            total_nodes;
    PcBreakableBreak *breaks;
    size_t            n_breaks;
    size_t            cap_breaks;
} PcBreakableEntry;

struct PcBreakableGraph {
    int               device_ordinal;
    size_t            max_entries;
    int               warmup_runs;
    uint64_t          instantiate_flags;
    PcGraphPoolLease *pool_lease;
    PcBreakableEntry *entries;
    size_t            n_entries;
    uint64_t          lru_clock;
    PcBreakableEntry *building;
    PcStream          capture_stream;
    int               segment_open;
    PcBreakableStats  stats;
};

static PC_BG_TLS PcBreakableGraph *tl_active          = NULL;
static PC_BG_TLS int               tl_in_capture_mode = 0;
static PC_BG_TLS int               tl_warming         = 0;
static PC_BG_TLS int               tl_capturing       = 0;

int pc_breakable_is_active(void)        { return tl_active != NULL ? 1 : 0; }
int pc_breakable_in_capture_mode(void)  { return tl_in_capture_mode; }
int pc_breakable_is_warming(void)       { return tl_warming; }
int pc_breakable_is_capturing(void)     { return tl_capturing; }
int pc_breakable_cc_async_allowed(void) { return (!pc_in_capture() && !tl_capturing) ? 1 : 0; }

static void pc_breakable_free_entry_contents(PcBreakableEntry *e) {
    if (!e) return;
    /* Destroy CUDA graph exec owners BEFORE freeing eager break context storage. */
    for (size_t i = 0; i < e->n_segments; i++) {
        if (e->segments[i]) {
            (void)pc_graph_free(e->segments[i]);
            e->segments[i] = NULL;
        }
    }
    free(e->segments);
    free(e->seg_nodes);
    for (size_t i = 0; i < e->n_breaks; i++) {
        free(e->breaks[i].owned_copy);
        e->breaks[i].owned_copy = NULL;
        e->breaks[i].ctx        = NULL;
    }
    free(e->breaks);
    memset(e, 0, sizeof(*e));
}

void pc_breakable_default_config(PcBreakableConfig *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->device_ordinal    = -1;
    cfg->max_entries       = PC_BREAKABLE_DEFAULT_MAX_ENTRIES;
    cfg->warmup_runs       = PC_BREAKABLE_DEFAULT_WARMUPS;
    cfg->instantiate_flags = PC_GRAPH_SKIP_EMPTY;
    cfg->shared_pool       = NULL;
}

PcStatus pc_breakable_create(const PcBreakableConfig *cfg, PcBreakableGraph **out_bg) {
    if (!out_bg) return PC_ARGUMENT;
    *out_bg = NULL;
    PcBreakableConfig def_cfg;
    if (!cfg) {
        pc_breakable_default_config(&def_cfg);
        cfg = &def_cfg;
    }
    if (cfg->warmup_runs < 0) return PC_ARGUMENT;
    size_t max_ent = cfg->max_entries > 0 ? cfg->max_entries : PC_BREAKABLE_DEFAULT_MAX_ENTRIES;

    PcBreakableGraph *bg = (PcBreakableGraph *)calloc(1, sizeof(*bg));
    if (!bg) return PC_MEMORY;
    bg->entries = (PcBreakableEntry *)calloc(max_ent, sizeof(*bg->entries));
    if (!bg->entries) {
        free(bg);
        return PC_MEMORY;
    }
    bg->device_ordinal    = pc_norm_dev(cfg->device_ordinal);
    bg->max_entries       = max_ent;
    bg->warmup_runs       = cfg->warmup_runs;
    bg->instantiate_flags = cfg->instantiate_flags;

    if (cfg->shared_pool) {
        pc_graph_pool_retain(cfg->shared_pool);
        bg->pool_lease = cfg->shared_pool;
    } else {
        PcStatus ps = pc_graph_pool_acquire(bg->device_ordinal, &bg->pool_lease);
        if (ps != PC_OK) {
            free(bg->entries);
            free(bg);
            return ps;
        }
    }
    bg->stats.pool_id = pc_graph_pool_id(bg->pool_lease);
    *out_bg = bg;
    return PC_OK;
}

void pc_breakable_clear(PcBreakableGraph *bg) {
    if (!bg) return;
    for (size_t i = 0; i < bg->n_entries; i++) {
        pc_breakable_free_entry_contents(&bg->entries[i]);
    }
    bg->n_entries            = 0;
    bg->stats.cached_entries = 0;
}

void pc_breakable_destroy(PcBreakableGraph *bg) {
    if (!bg) return;
    if (bg->segment_open && bg->capture_stream) {
        (void)pc_capture_abort(bg->capture_stream);
        bg->segment_open = 0;
    }
    pc_breakable_clear(bg);
    free(bg->entries);
    bg->entries = NULL;
    /* Release pool lease AFTER all graph segments have been destroyed. */
    pc_graph_pool_release(bg->pool_lease);
    bg->pool_lease = NULL;
    free(bg);
}

static PcStatus pc_breakable_begin_segment(PcBreakableGraph *bg) {
    PcStatus st = pc_capture_begin(bg->capture_stream);
    if (st == PC_OK) {
        bg->segment_open = 1;
    }
    return st;
}

static PcStatus pc_breakable_end_segment(PcBreakableGraph *bg) {
    if (!bg->segment_open) return PC_ARGUMENT;
    PcBreakableEntry *e = bg->building;
    if (e->n_segments == e->cap_segments) {
        size_t ncap = e->cap_segments ? (e->cap_segments * 2u) : 8u;
        PcGraph *ns = (PcGraph *)realloc(e->segments, ncap * sizeof(*ns));
        if (!ns) return PC_MEMORY;
        e->segments = ns;
        size_t *nn = (size_t *)realloc(e->seg_nodes, ncap * sizeof(*nn));
        if (!nn) return PC_MEMORY;
        e->seg_nodes    = nn;
        e->cap_segments = ncap;
    }
    PcGraph g_exec = NULL;
    size_t  nodes  = 0;
    bg->segment_open = 0;
    PcStatus st = pc_capture_end_ex(bg->capture_stream, bg->instantiate_flags, &g_exec, &nodes);
    if (st != PC_OK) {
        if (g_exec) (void)pc_graph_free(g_exec);
        return st;
    }
    e->segments[e->n_segments]  = g_exec;
    e->seg_nodes[e->n_segments] = nodes;
    e->total_nodes             += nodes;
    e->n_segments++;
    return PC_OK;
}

PcStatus pc_breakable_eager(PcStream stream,
                            PcBreakableEagerFn fn,
                            const void *eager_ctx,
                            size_t ctx_bytes) {
    if (!fn || !stream) return PC_ARGUMENT;
    if (!tl_active || !tl_capturing) {
        if (pc_in_capture()) return PC_DRIVER;
        return fn(stream, (void *)(uintptr_t)eager_ctx);
    }
    PcBreakableGraph *bg = tl_active;
    if (stream != bg->capture_stream || !bg->building) return PC_ARGUMENT;

    PcStatus st = pc_breakable_end_segment(bg);
    if (st != PC_OK) return st;

    PcBreakableEntry *e = bg->building;
    if (e->n_breaks == e->cap_breaks) {
        size_t ncap = e->cap_breaks ? (e->cap_breaks * 2u) : 8u;
        PcBreakableBreak *nb = (PcBreakableBreak *)realloc(e->breaks, ncap * sizeof(*nb));
        if (!nb) return PC_MEMORY;
        e->breaks     = nb;
        e->cap_breaks = ncap;
    }
    void *owned = NULL;
    void *use_ctx = (void *)(uintptr_t)eager_ctx;
    if (ctx_bytes > 0) {
        if (!eager_ctx) return PC_ARGUMENT;
        owned = malloc(ctx_bytes);
        if (!owned) return PC_MEMORY;
        memcpy(owned, eager_ctx, ctx_bytes);
        use_ctx = owned;
    }
    e->breaks[e->n_breaks].fn         = fn;
    e->breaks[e->n_breaks].ctx        = use_ctx;
    e->breaks[e->n_breaks].owned_copy = owned;
    e->n_breaks++;

    return pc_breakable_begin_segment(bg);
}

static PcStatus pc_breakable_replay_entry(const PcBreakableEntry *e, PcStream stream) {
    for (size_t i = 0; i < e->n_segments; i++) {
        if (e->segments[i]) {
            PcStatus st = pc_replay(e->segments[i], stream);
            if (st != PC_OK) return st;
        }
        if (i < e->n_breaks) {
            PcStatus st = e->breaks[i].fn(stream, e->breaks[i].ctx);
            if (st != PC_OK) return st;
        }
    }
    return PC_OK;
}

PcStatus pc_breakable_run(PcBreakableGraph *bg,
                          PcStream stream,
                          const int64_t *key_words,
                          size_t key_len,
                          int allow_capture,
                          PcBreakableBodyFn body_fn,
                          void *body_ctx) {
    if (!bg || !stream || !body_fn || !key_words ||
        key_len == 0 || key_len > PC_BREAKABLE_MAX_KEY_WORDS) {
        return PC_ARGUMENT;
    }
    if (tl_active != NULL || pc_in_capture()) {
        return PC_ARGUMENT;
    }

    size_t hit_idx = (size_t)-1;
    for (size_t i = 0; i < bg->n_entries; i++) {
        if (bg->entries[i].key_len == key_len &&
            memcmp(bg->entries[i].key, key_words, key_len * sizeof(int64_t)) == 0) {
            hit_idx = i;
            break;
        }
    }

    if (hit_idx != (size_t)-1) {
        bg->stats.cache_hits++;
        PcBreakableEntry *hit = &bg->entries[hit_idx];
        hit->last_used = ++bg->lru_clock;
        bg->stats.last_segments    = hit->n_segments;
        bg->stats.last_breaks      = hit->n_breaks;
        bg->stats.last_total_nodes = hit->total_nodes;

        tl_active          = bg;
        tl_in_capture_mode = 0;
        tl_warming         = 0;
        tl_capturing       = 0;
        PcStatus rst = pc_breakable_replay_entry(hit, stream);
        tl_active = NULL;
        if (rst == PC_OK) bg->stats.replays++;
        return rst;
    }

    if (!allow_capture) {
        return PC_ARGUMENT;
    }

    PcBreakableEntry fresh;
    memset(&fresh, 0, sizeof(fresh));
    memcpy(fresh.key, key_words, key_len * sizeof(int64_t));
    fresh.key_len = key_len;

    tl_active          = bg;
    tl_in_capture_mode = 1;
    tl_warming         = 1;
    tl_capturing       = 0;

    for (int w = 0; w < bg->warmup_runs; w++) {
        PcStatus wst = body_fn(stream, body_ctx);
        if (wst != PC_OK) {
            tl_warming         = 0;
            tl_in_capture_mode = 0;
            tl_active          = NULL;
            bg->stats.capture_aborts++;
            return wst;
        }
    }

    tl_warming = 0;
    /* Return unused eager warmup scratch to driver before graph instantiation. */
    (void)pc_empty_cache();

    bg->building       = &fresh;
    bg->capture_stream = stream;
    bg->segment_open   = 0;
    tl_capturing       = 1;

    PcStatus cst = pc_breakable_begin_segment(bg);
    if (cst == PC_OK) {
        cst = body_fn(stream, body_ctx);
    }
    if (cst == PC_OK) {
        cst = pc_breakable_end_segment(bg);
    }

    tl_capturing       = 0;
    tl_in_capture_mode = 0;
    bg->building       = NULL;
    bg->capture_stream = NULL;

    if (cst != PC_OK) {
        if (bg->segment_open) {
            (void)pc_capture_abort(stream);
            bg->segment_open = 0;
        }
        tl_active = NULL;
        pc_breakable_free_entry_contents(&fresh);
        bg->stats.capture_aborts++;
        return cst;
    }

    size_t slot = 0;
    if (bg->n_entries < bg->max_entries) {
        slot = bg->n_entries++;
    } else {
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < bg->n_entries; i++) {
            if (bg->entries[i].last_used < oldest) {
                oldest = bg->entries[i].last_used;
                slot   = i;
            }
        }
        pc_breakable_free_entry_contents(&bg->entries[slot]);
        bg->stats.evictions++;
    }

    fresh.last_used            = ++bg->lru_clock;
    bg->entries[slot]          = fresh;
    bg->stats.captures++;
    bg->stats.cached_entries   = bg->n_entries;
    bg->stats.last_segments    = fresh.n_segments;
    bg->stats.last_breaks      = fresh.n_breaks;
    bg->stats.last_total_nodes = fresh.total_nodes;

    PcStatus rst = pc_breakable_replay_entry(&bg->entries[slot], stream);
    tl_active = NULL;
    if (rst == PC_OK) bg->stats.replays++;
    return rst;
}

PcStatus pc_breakable_stats(const PcBreakableGraph *bg, PcBreakableStats *out_stats) {
    if (!bg || !out_stats) return PC_ARGUMENT;
    *out_stats = bg->stats;
    return PC_OK;
}

/* ---- Per-Device Single-Buffer Logits Sharing (`PcGraphSharedOutput`) ---- */

typedef struct {
    char   tag[PC_GSO_TAG_CAP];
    size_t slice_bytes;
} PcGsoBucket;

struct PcGraphSharedOutput {
    int         device_ordinal;
    PcBuffer    buffer;
    size_t      allocated_bytes;
    size_t      max_rows;
    size_t      max_vocab;
    size_t      refs;
    PcGsoBucket buckets[PC_GSO_MAX_BUCKETS];
    size_t      n_buckets;
    size_t      unshared_total_bytes;
};

static PcGraphSharedOutput *g_shared_outputs[PC_MAX_TRACKED_DEVICES];

static int pc_mul_size_checked(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static int pc_logits_bytes_checked(size_t rows, size_t vocab, size_t *out_bytes) {
    size_t elems = 0;
    if (rows == 0 || vocab == 0) return 1;
    if (pc_mul_size_checked(rows, vocab, &elems)) return 1;
    if (pc_mul_size_checked(elems, sizeof(float), out_bytes)) return 1;
    return 0;
}

static int pc_graph_trace_enabled(void) {
    const char *e = getenv("PSIONIC_GRAPH_TRACE");
    return (e && e[0] && strcmp(e, "0") != 0) ? 1 : 0;
}

PcStatus pc_graph_shared_output_for_device(int device_ordinal,
                                           size_t max_rows,
                                           size_t max_vocab,
                                           PcGraphSharedOutput **out_gso) {
    if (!out_gso) return PC_ARGUMENT;
    *out_gso = NULL;
    size_t req_bytes = 0;
    if (pc_logits_bytes_checked(max_rows, max_vocab, &req_bytes)) {
        return PC_ARGUMENT;
    }
    int dev = pc_norm_dev(device_ordinal);

    pc_bg_lock();
    PcGraphSharedOutput *cur = g_shared_outputs[dev];
    if (cur && cur->allocated_bytes >= req_bytes) {
        if (max_rows > cur->max_rows && max_rows * cur->max_vocab * sizeof(float) <= cur->allocated_bytes) {
            cur->max_rows = max_rows;
        }
        cur->refs++;
        *out_gso = cur;
        pc_bg_unlock();
        return PC_OK;
    }
    pc_bg_unlock();

    (void)pc_empty_cache();
    PcBuffer new_buf = 0;
    size_t aligned_bytes = (req_bytes + 255u) & ~(size_t)255u;
    PcStatus ast = pc_alloc(aligned_bytes, &new_buf);
    if (ast != PC_OK) return ast;

    PcGraphSharedOutput *fresh = (PcGraphSharedOutput *)calloc(1, sizeof(*fresh));
    if (!fresh) {
        (void)pc_free(new_buf);
        return PC_MEMORY;
    }
    fresh->device_ordinal  = dev;
    fresh->buffer          = new_buf;
    fresh->allocated_bytes = req_bytes;
    fresh->max_rows        = max_rows;
    fresh->max_vocab       = max_vocab;
    fresh->refs            = 1u;

    PcGraphSharedOutput *evicted_unreferenced = NULL;
    pc_bg_lock();
    cur = g_shared_outputs[dev];
    if (cur && cur->allocated_bytes >= req_bytes) {
        cur->refs++;
        *out_gso = cur;
        pc_bg_unlock();
        (void)pc_free(new_buf);
        free(fresh);
        return PC_OK;
    }
    if (cur && cur->refs == 0) {
        evicted_unreferenced = cur;
    }
    g_shared_outputs[dev] = fresh;
    *out_gso = fresh;
    pc_bg_unlock();

    if (evicted_unreferenced) {
        if (evicted_unreferenced->buffer) (void)pc_free(evicted_unreferenced->buffer);
        free(evicted_unreferenced);
    }
    return PC_OK;
}

void pc_graph_shared_output_retain(PcGraphSharedOutput *gso) {
    if (!gso) return;
    pc_bg_lock();
    gso->refs++;
    pc_bg_unlock();
}

void pc_graph_shared_output_release(PcGraphSharedOutput *gso) {
    if (!gso) return;
    PcBuffer to_free = 0;
    int do_free = 0;
    pc_bg_lock();
    if (gso->refs > 0 && --gso->refs == 0) {
        if (gso->device_ordinal >= 0 && gso->device_ordinal < PC_MAX_TRACKED_DEVICES &&
            g_shared_outputs[gso->device_ordinal] == gso) {
            g_shared_outputs[gso->device_ordinal] = NULL;
        }
        to_free     = gso->buffer;
        gso->buffer = 0;
        do_free     = 1;
    }
    pc_bg_unlock();
    if (do_free) {
        if (to_free) (void)pc_free(to_free);
        free(gso);
    }
}

PcStatus pc_graph_shared_output_slice(PcGraphSharedOutput *gso,
                                      size_t rows,
                                      size_t vocab_size,
                                      PcBuffer *out_buf,
                                      size_t *out_slice_bytes) {
    if (out_buf) *out_buf = 0;
    if (out_slice_bytes) *out_slice_bytes = 0;
    if (!gso || !out_buf) return PC_ARGUMENT;
    size_t slice_b = 0;
    if (pc_logits_bytes_checked(rows, vocab_size, &slice_b)) return PC_ARGUMENT;
    pc_bg_lock();
    if (!gso->buffer || slice_b > gso->allocated_bytes) {
        pc_bg_unlock();
        return PC_ARGUMENT;
    }
    *out_buf = gso->buffer;
    if (out_slice_bytes) *out_slice_bytes = slice_b;
    pc_bg_unlock();
    return PC_OK;
}

PcStatus pc_graph_shared_output_bind_bucket(PcGraphSharedOutput *gso,
                                            const char *bucket_tag,
                                            size_t rows,
                                            size_t vocab_size,
                                            PcBuffer *out_buf,
                                            size_t *out_bucket_saved_bytes) {
    if (out_bucket_saved_bytes) *out_bucket_saved_bytes = 0;
    size_t slice_b = 0;
    PcStatus st = pc_graph_shared_output_slice(gso, rows, vocab_size, out_buf, &slice_b);
    if (st != PC_OK) return st;

    const char *tag = (bucket_tag && bucket_tag[0]) ? bucket_tag : "unnamed";
    size_t delta_saved = 0;
    size_t total_saved = 0;

    pc_bg_lock();
    size_t prev_saved = (gso->unshared_total_bytes > gso->allocated_bytes)
                      ? (gso->unshared_total_bytes - gso->allocated_bytes) : 0u;
    int found = 0;
    for (size_t i = 0; i < gso->n_buckets; i++) {
        if (strncmp(gso->buckets[i].tag, tag, PC_GSO_TAG_CAP - 1u) == 0) {
            if (slice_b > gso->buckets[i].slice_bytes) {
                gso->unshared_total_bytes += (slice_b - gso->buckets[i].slice_bytes);
                gso->buckets[i].slice_bytes = slice_b;
            }
            found = 1;
            break;
        }
    }
    if (!found) {
        if (gso->n_buckets < PC_GSO_MAX_BUCKETS) {
            PcGsoBucket *b = &gso->buckets[gso->n_buckets++];
            memset(b->tag, 0, sizeof(b->tag));
            strncpy(b->tag, tag, PC_GSO_TAG_CAP - 1u);
            b->slice_bytes = slice_b;
        }
        gso->unshared_total_bytes += slice_b;
    }
    total_saved = (gso->unshared_total_bytes > gso->allocated_bytes)
                ? (gso->unshared_total_bytes - gso->allocated_bytes) : 0u;
    delta_saved = (total_saved > prev_saved) ? (total_saved - prev_saved) : 0u;
    size_t alloc_b = gso->allocated_bytes;
    pc_bg_unlock();

    if (out_bucket_saved_bytes) *out_bucket_saved_bytes = delta_saved;
    if (pc_graph_trace_enabled() && !found) {
        fprintf(stderr,
                "[PcGraphSharedOutput] bucket=%s rows=%zu vocab=%zu slice=%.2f MiB "
                "bucket_saved=%.2f MiB total_saved=%.2f MiB (shared_buf=%.2f MiB)\n",
                tag, rows, vocab_size,
                (double)slice_b / (1024.0 * 1024.0),
                (double)delta_saved / (1024.0 * 1024.0),
                (double)total_saved / (1024.0 * 1024.0),
                (double)alloc_b / (1024.0 * 1024.0));
    }
    return PC_OK;
}

int pc_graph_shared_output_owns_ptr(const PcGraphSharedOutput *gso, PcBuffer ptr) {
    if (!gso || !ptr) return 0;
    PcGraphSharedOutput *m = (PcGraphSharedOutput *)(uintptr_t)gso;
    pc_bg_lock();
    int owns = (m->buffer != 0 && ptr >= m->buffer && ptr < m->buffer + (PcBuffer)m->allocated_bytes) ? 1 : 0;
    pc_bg_unlock();
    return owns;
}

PcBuffer pc_graph_shared_output_base(const PcGraphSharedOutput *gso) {
    return gso ? gso->buffer : 0;
}

size_t pc_graph_shared_output_max_rows(const PcGraphSharedOutput *gso) {
    return gso ? gso->max_rows : 0u;
}

PcStatus pc_graph_shared_output_stats(const PcGraphSharedOutput *gso,
                                      PcGraphSharedOutputStats *out_stats) {
    if (!gso || !out_stats) return PC_ARGUMENT;
    PcGraphSharedOutput *m = (PcGraphSharedOutput *)(uintptr_t)gso;
    pc_bg_lock();
    out_stats->device_ordinal       = m->device_ordinal;
    out_stats->buffer               = m->buffer;
    out_stats->allocated_bytes      = m->allocated_bytes;
    out_stats->max_rows             = m->max_rows;
    out_stats->max_vocab            = m->max_vocab;
    out_stats->bound_buckets        = m->n_buckets;
    out_stats->unshared_total_bytes = m->unshared_total_bytes;
    out_stats->saved_bytes          = (m->unshared_total_bytes > m->allocated_bytes)
                                    ? (m->unshared_total_bytes - m->allocated_bytes) : 0u;
    pc_bg_unlock();
    return PC_OK;
}
