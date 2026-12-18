/* Breakable prefill CUDA graphs (`PcBreakableGraph`) and single-buffer per-device
   logits aliasing (`PcGraphSharedOutput`) (#1270).
   Kept separate from `cuda-host.c` so standalone single-file `cuda-host.c` builds
   need zero extra link units; linked into `{qwen4,dflash2,deepseek}-cuda-build.sh`. */
#ifndef PSIONIC_CUDA_BREAKABLE_GRAPH_H
#define PSIONIC_CUDA_BREAKABLE_GRAPH_H

#include "cuda-host.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PC_BREAKABLE_DEFAULT_MAX_ENTRIES 16u
#define PC_BREAKABLE_MAX_KEY_WORDS       16u
#define PC_BREAKABLE_DEFAULT_WARMUPS      2
#define PC_GSO_MAX_BUCKETS              128u
#define PC_GSO_TAG_CAP                   48u

typedef struct PcGraphPoolLease    PcGraphPoolLease;
typedef struct PcBreakableGraph    PcBreakableGraph;
typedef struct PcGraphSharedOutput PcGraphSharedOutput;

/* ---- Process-wide reference-counted CUDA graph memory pool lease ---- */

/* Acquires a reference to the process-wide graph memory pool on `device_ordinal`
   (`< 0` uses `pc_device_ordinal()`). While at least one runner holds a lease,
   all captures on that device share the same `pool_id`. When the last holder
   releases its lease, driver graph memory is trimmed (`pc_trim_graph_mem`) and
   the next acquisition mints a fresh `pool_id` (released IDs are never reused). */
PcStatus pc_graph_pool_acquire(int device_ordinal, PcGraphPoolLease **out_lease);
void     pc_graph_pool_retain(PcGraphPoolLease *lease);
void     pc_graph_pool_release(PcGraphPoolLease *lease);
uint64_t pc_graph_pool_id(const PcGraphPoolLease *lease);
int      pc_graph_pool_device(const PcGraphPoolLease *lease);
size_t   pc_graph_pool_refcount(const PcGraphPoolLease *lease);
void     pc_graph_pool_reset_for_test(void);

/* ---- Segmented Breakable CUDA Graph (`PcBreakableGraph`) ---- */

typedef PcStatus (*PcBreakableBodyFn)(PcStream stream, void *body_ctx);
typedef PcStatus (*PcBreakableEagerFn)(PcStream stream, void *eager_ctx);

typedef struct {
    int               device_ordinal;    /* < 0 uses pc_device_ordinal() */
    size_t            max_entries;       /* 0 uses PC_BREAKABLE_DEFAULT_MAX_ENTRIES */
    int               warmup_runs;       /* default 2 via pc_breakable_default_config */
    uint64_t          instantiate_flags; /* passed to pc_capture_end_ex */
    PcGraphPoolLease *shared_pool;       /* NULL acquires process-wide pool lease */
} PcBreakableConfig;

typedef struct {
    uint64_t captures;
    uint64_t cache_hits;
    uint64_t replays;
    uint64_t evictions;
    uint64_t capture_aborts;
    size_t   cached_entries;
    size_t   last_segments;
    size_t   last_breaks;
    size_t   last_total_nodes;
    uint64_t pool_id;
} PcBreakableStats;

void     pc_breakable_default_config(PcBreakableConfig *cfg);
PcStatus pc_breakable_create(const PcBreakableConfig *cfg, PcBreakableGraph **out_bg);
void     pc_breakable_destroy(PcBreakableGraph *bg);
void     pc_breakable_clear(PcBreakableGraph *bg);

/* Thread-local execution/capture state queries:
   - `is_active`:       1 across warmup + capture + replay inside `pc_breakable_run`
   - `in_capture_mode`: 1 across warmup + capture (0 during replay)
   - `is_warming`:      1 during pre-capture warmup runs
   - `is_capturing`:    1 while recording a CUDA graph segment (0 inside eager breaks)
   - `cc_async_allowed`:1 when `PcAsyncD2HWorker` / `%globaltimer` / host ops are legal */
int pc_breakable_is_active(void);
int pc_breakable_in_capture_mode(void);
int pc_breakable_is_warming(void);
int pc_breakable_is_capturing(void);
int pc_breakable_cc_async_allowed(void);

/* Splits an active `pc_breakable_run` capture around an eager callback `fn` that
   writes directly into caller-owned stable device buffers (zero bridge copies).
   - Outside capture (during warmup or eager execution), invokes `fn(stream, ...)` inline.
   - During capture, ends the current `PcGraph` segment, records `fn` (copying `ctx_bytes`
     of `eager_ctx` into entry-owned storage when `ctx_bytes > 0`, or retaining the raw
     pointer when `ctx_bytes == 0`), and opens the next `PcGraph` segment. */
PcStatus pc_breakable_eager(PcStream stream,
                            PcBreakableEagerFn fn,
                            const void *eager_ctx,
                            size_t ctx_bytes);

/* Captures (on first sight of `key_words[0..key_len)` when `allow_capture != 0`) and
   replays the segmented graph + eager breaks in exact recorded order:
   `segment[0] -> break[0] -> segment[1] -> ... -> segment[K]`. */
PcStatus pc_breakable_run(PcBreakableGraph *bg,
                          PcStream stream,
                          const int64_t *key_words,
                          size_t key_len,
                          int allow_capture,
                          PcBreakableBodyFn body_fn,
                          void *body_ctx);

PcStatus pc_breakable_stats(const PcBreakableGraph *bg, PcBreakableStats *out_stats);

/* ---- Per-Device Single-Buffer Logits Sharing (`PcGraphSharedOutput`) ---- */

typedef struct {
    int      device_ordinal;
    PcBuffer buffer;
    size_t   allocated_bytes;
    size_t   max_rows;
    size_t   max_vocab;
    size_t   bound_buckets;
    size_t   unshared_total_bytes;
    size_t   saved_bytes;
} PcGraphSharedOutputStats;

/* Acquires or grows the per-device shared FP32 logits buffer (`[max_rows, max_vocab]` floats).
   Calls `pc_empty_cache()` prior to allocating so allocator scratch never causes OOM.
   Existing smaller instances stay alive until their holders call `pc_graph_shared_output_release`. */
PcStatus pc_graph_shared_output_for_device(int device_ordinal,
                                           size_t max_rows,
                                           size_t max_vocab,
                                           PcGraphSharedOutput **out_gso);

void     pc_graph_shared_output_retain(PcGraphSharedOutput *gso);
void     pc_graph_shared_output_release(PcGraphSharedOutput *gso);

/* Returns the leading `[0 .. rows * vocab_size)` FP32 slice view of `gso`'s device buffer. */
PcStatus pc_graph_shared_output_slice(PcGraphSharedOutput *gso,
                                      size_t rows,
                                      size_t vocab_size,
                                      PcBuffer *out_buf,
                                      size_t *out_slice_bytes);

/* Binds a named graph/session bucket (`bucket_tag`) onto the leading `[0 .. rows * vocab_size)`
   slice of `gso`, deduplicating repeat captures of the same `bucket_tag`, and reports the
   VRAM bytes saved by aliasing this bucket instead of allocating a dedicated buffer. */
PcStatus pc_graph_shared_output_bind_bucket(PcGraphSharedOutput *gso,
                                            const char *bucket_tag,
                                            size_t rows,
                                            size_t vocab_size,
                                            PcBuffer *out_buf,
                                            size_t *out_bucket_saved_bytes);

int      pc_graph_shared_output_owns_ptr(const PcGraphSharedOutput *gso, PcBuffer ptr);
PcBuffer pc_graph_shared_output_base(const PcGraphSharedOutput *gso);
size_t   pc_graph_shared_output_max_rows(const PcGraphSharedOutput *gso);
PcStatus pc_graph_shared_output_stats(const PcGraphSharedOutput *gso,
                                      PcGraphSharedOutputStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif
