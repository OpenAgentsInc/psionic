/* Firm reason: 5 (shared C11/C++14 POSIX/tmpfs/GCS I/O helper for #authority
   psionic/lib/l3-cache.coax and psionic/lib/cache-security.coax across qwen4-serve,
   inkling-serve, deepseek-tpu-serve, and ergo-tpu-serve; all hashing, admission,
   SSD P/E rolling-24h endurance ring math, LRU eviction, 2-turn sidecar pruning,
   and longest-prefix restore policies live in #authority Coax). */
#ifndef PSIONIC_L3_CACHE_H
#define PSIONIC_L3_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PSIONIC_L3_BLOCK_TOKENS         2048
#define PSIONIC_L3_SYS_MIN_TOKENS       512
#define PSIONIC_L3_ID_BYTES             32
#define PSIONIC_L3_MAX_TURN_SIDECARS    2
#define PSIONIC_L3_MAX_CHAIN_BLOCKS     64
#define PSIONIC_L3_MAX_FENCE_LAYERS     128

/* Refusal codes matching #authority psionic/lib/l3-cache.coax */
#define PSIONIC_L3_OK                   0
#define PSIONIC_L3_REFUSE_SHAPE         1
#define PSIONIC_L3_REFUSE_ZDR           2
#define PSIONIC_L3_REFUSE_NO_CACHE      3
#define PSIONIC_L3_REFUSE_STEP_STRIDE   4
#define PSIONIC_L3_REFUSE_CAPACITY      5
#define PSIONIC_L3_REFUSE_PE_ENDURANCE  6
#define PSIONIC_L3_ERR_IO               7

#define PSIONIC_DMA_MAX_STAGE_BUFFERS   2u

#ifndef PSIONIC_PREFAULT_HOST_PAGES_DEFINED
#define PSIONIC_PREFAULT_HOST_PAGES_DEFINED 1
/* Deterministically fault every 4096 B virtual page of `[buf, buf + len)` into writable
   MMU PTEs before D2H checkpoint / prefix-cache DMA so OS minor page faults never stall
   PCIe / unified-memory copy engines. */
static inline void psionic_prefault_host_pages(void *buf, size_t len) {
    if (!buf || len == 0) return;
    volatile uint8_t *p = (volatile uint8_t *)buf;
    for (size_t off = 0; off < len; off += 4096u) {
        p[off] = 0u;
    }
    p[len - 1u] = 0u;
}
#endif

typedef struct {
    void  *ptr;
    size_t bytes;
} PsionicL3MutSpan;

typedef struct {
    const void *ptr;
    size_t      bytes;
} PsionicL3ConstSpan;

/* Pluggable remote object store callbacks (e.g. gs:// or http(s):// via tpu-gcs-peer.c)
   so Desktop Metal/CUDA servers carry zero network client link dependencies while Cloud TPU
   DPA slices pull/push shared 2,048-token L3 blocks across hosts & Spot preemptions. */
typedef struct {
    void *ctx;
    /* Fetch remote object `<remote_prefix>/<rel_path>` into a malloc'd buffer `*out_buf` (`*out_len`).
       Returns 0 on success, non-zero on miss/error. */
    int (*fetch_alloc)(void *ctx, const char *rel_path, uint8_t **out_buf, size_t *out_len);
    /* Optional: publish local staged file `local_path` to `<remote_prefix>/<rel_path>`. */
    int (*put_file)(void *ctx, const char *rel_path, const char *local_path);
} PsionicL3RemoteOps;

typedef struct {
    const char               *cache_dir;              /* Local NVMe dir, tmpfs path, or gs:// URI */
    const char               *local_stage_dir;        /* Optional local tmpfs staging dir when cache_dir is gs:// */
    int64_t                   requested_max_gib;      /* 0 => default (8 GiB Desktop, 64 GiB Pylon) */
    int64_t                   requested_write_gib_day;/* -1 => default (32 GiB Desktop, 0 cloud); 0 => unbounded */
    int                       is_pylon;               /* 1 on Pylon / TPU server, 0 on Desktop */
    int                       is_cloud_ephemeral;     /* 1 on tmpfs / gs:// / Spot TPU, 0 on local SSD */
    int                       zdr_mode;               /* 1 when --zdr is active */
    int                       encrypt_disk_cache;     /* 1 to wrap all .l3b and .l3s in PSQ4ENC2 v2 */
    int64_t                   cache_ttl_sec;          /* >0 expires sidecars older than cache_ttl_sec */
    PsionicL3RemoteOps        remote_ops;
} PsionicL3Config;

typedef struct {
    uint64_t hits_blocks;
    uint64_t hits_tokens;
    uint64_t restores;
    uint64_t commits;
    uint64_t blocks_written;
    uint64_t blocks_deduped;
    uint64_t bytes_written_total;
    uint64_t bytes_read_total;
    uint64_t lru_evictions;
    uint64_t sidecars_pruned;
    uint64_t refused_zdr;
    uint64_t refused_no_cache;
    uint64_t refused_step_stride;
    uint64_t refused_capacity;
    uint64_t refused_pe_endurance;
    double   last_restore_ms;
    int      last_restored_tokens;
} PsionicL3Stats;

typedef struct PsionicL3Store PsionicL3Store;

/* Per-layer L2/L3 load-back readiness fence (`LayerDoneCounter`, Issue #1272):
   tracks monotonic block completions per layer via #authority `l3_fence_*` +
   release/acquire atomics + condition-variable wakeup so Layer `l` attention can
   begin as soon as Layer `l` finishes loading all `n_blocks` spans while Layer `l+1`
   transfers in parallel, and copy-on-write / retire gates on `wait_all`. */
typedef struct PsionicLayerDoneCounter PsionicLayerDoneCounter;

PsionicLayerDoneCounter *psionic_layer_done_create(int n_layers, int n_blocks);
void psionic_layer_done_destroy(PsionicLayerDoneCounter *counter);
int  psionic_layer_done_reset(PsionicLayerDoneCounter *counter, int n_layers, int n_blocks);
int  psionic_layer_done_n_layers(const PsionicLayerDoneCounter *counter);
int  psionic_layer_done_n_blocks(const PsionicLayerDoneCounter *counter);
int  psionic_layer_done_complete_block(PsionicLayerDoneCounter *counter, int layer_idx, int block_idx);
void psionic_layer_done_abort(PsionicLayerDoneCounter *counter);
int  psionic_layer_done_is_layer_ready(const PsionicLayerDoneCounter *counter, int layer_idx);
int  psionic_layer_done_is_all_ready(const PsionicLayerDoneCounter *counter);
/* Waits up to `timeout_ms` (< 0 => wait indefinitely) for `layer_idx` (or all layers)
   to become ready. Returns 0 when ready, -1 on timeout/invalid/aborted. */
int  psionic_layer_done_wait_layer(PsionicLayerDoneCounter *counter, int layer_idx, int timeout_ms);
int  psionic_layer_done_wait_all(PsionicLayerDoneCounter *counter, int timeout_ms);

/* Callback invoked per 2,048-token block `k` in `[0 ..< n_blocks)` during commit to populate
   direct L1 ConstSpans (`spans[0 ..< *out_n_spans]`, up to `max_spans`) for block `k` WITHOUT
   allocating an L2 DRAM copy (`cap[1] = 0`). If the engine prefers writing into a scratch
   buffer (e.g. packed FP4 on TPU), it may point spans into caller-owned scratch valid until
   the next callback invocation. Returns 0 on success. */
typedef int (*PsionicL3GatherBlockFn)(void *engine_ctx,
                                      int block_idx,
                                      PsionicL3ConstSpan *out_spans,
                                      size_t max_spans,
                                      size_t *out_n_spans,
                                      size_t *out_block_bytes);

/* Callback invoked per 2,048-token block `k` in `[0 ..< n_blocks)` during restore:
   either returns mutable L1 destination spans (`out_spans[0 ..< *out_n_spans]`) for direct
   `pread` / streaming decrypt into GPU unified memory (`cap[1] = 0`), OR if `*out_n_spans == 0`
   is paired with `consume_block_fn`, consumes the verified block bytes. */
typedef int (*PsionicL3PrepareBlockLoadFn)(void *engine_ctx,
                                           int block_idx,
                                           int total_restored_tokens,
                                           PsionicL3MutSpan *out_spans,
                                           size_t max_spans,
                                           size_t *out_n_spans);

typedef int (*PsionicL3FinishBlockLoadFn)(void *engine_ctx,
                                          int block_idx,
                                          int total_restored_tokens);

/* Callback invoked after all `n_blocks` 2,048-token KV blocks have been streamed into L1,
   providing the verified boundary recurrent/window sidecar payload (`sidecar_buf[0..sidecar_len)`)
   and exact token prefix (`tokens[0..n_tokens)`). Returns 0 on success. */
typedef int (*PsionicL3ApplySidecarFn)(void *engine_ctx,
                                       const int32_t *tokens,
                                       int n_tokens,
                                       int n_blocks,
                                       int has_logits,
                                       const uint8_t *sidecar_buf,
                                       size_t sidecar_len);

int  psionic_l3_open(const PsionicL3Config *cfg, PsionicL3Store **out_store, char *err, size_t err_cap);
void psionic_l3_close(PsionicL3Store *store);

/* Derive a canonical 32-byte SHA-256 model digest from a hex string or arbitrary identifier. */
void psionic_l3_model_sha256_from_str(const char *hex_or_id, uint8_t out_sha32[32]);

/* Compute chained salted SHA-256 block_ids[0 ..< n_blocks] via #authority l3_hash_chain. */
int  psionic_l3_compute_chain_ids(const uint8_t model_sha32[32],
                                  uint64_t quant_profile,
                                  uint64_t tenant_salt_id,
                                  const int32_t *tokens,
                                  int n_blocks,
                                  uint8_t *out_ids32);

/* Query current rolling-24h write bytes and configured limits. */
int64_t psionic_l3_max_bytes(const PsionicL3Store *store);
int64_t psionic_l3_daily_write_cap_bytes(const PsionicL3Store *store);
int64_t psionic_l3_rolling_24h_bytes(PsionicL3Store *store, int64_t now_epoch_sec);
void    psionic_l3_get_stats(const PsionicL3Store *store, PsionicL3Stats *out_stats);

/* Commit newly stepped 2,048-token append-only KV blocks + compact boundary sidecar to L3,
   enforcing #authority ZDR, cache_prompt, >=2,048 step stride (or >=512 system prefix once),
   --l3-max-gib LRU eviction, --l3-max-write-gib-per-day SSD P/E endurance ring, PSQ4ENC2
   encryption (when enabled), and automatic pruning of superseded intermediate turn sidecars
   beyond the 2 most recent per conversation.
   `io_now_epoch_sec` <= 0 uses wall-clock `time(NULL)`.
   Returns PSIONIC_L3_OK (0) on commit, or a typed PSIONIC_L3_REFUSE_* / PSIONIC_L3_ERR_IO code. */
int psionic_l3_commit(PsionicL3Store *store,
                      const uint8_t model_sha32[32],
                      uint64_t quant_profile,
                      uint64_t tenant_salt_id,
                      const uint8_t tenant_enc_key32[32], /* required when encrypt_disk_cache=1 */
                      int cache_prompt,
                      const int32_t *tokens,
                      int n_tokens,
                      int prev_ckpt_tokens,
                      int is_sys_prefix,
                      int has_logits,
                      int64_t io_now_epoch_sec,
                      PsionicL3GatherBlockFn gather_block_fn,
                      void *engine_ctx,
                      const PsionicL3ConstSpan *sidecar_spans,
                      size_t n_sidecar_spans);

/* Restore the longest valid L3 checkpoint prefix matching `req_tokens[0 ..< req_n_tokens)`
   directly into L1 (`cap[1] = 0`), streaming 2,048-token blocks layer-by-layer and applying
   the boundary recurrent/window sidecar.
   On hit, writes restored token count (> 0) into `*out_restored_tokens` and returns PSIONIC_L3_OK.
   On miss or refusal, sets `*out_restored_tokens = 0` and returns 0 (miss) or refusal code. */
int psionic_l3_restore(PsionicL3Store *store,
                       const uint8_t model_sha32[32],
                       uint64_t quant_profile,
                       uint64_t tenant_salt_id,
                       const uint8_t tenant_enc_key32[32],
                       int cache_prompt,
                       const int32_t *req_tokens,
                       int req_n_tokens,
                       int64_t io_now_epoch_sec,
                       PsionicL3PrepareBlockLoadFn prepare_block_fn,
                       PsionicL3FinishBlockLoadFn finish_block_fn,
                       PsionicL3ApplySidecarFn apply_sidecar_fn,
                       void *engine_ctx,
                       int *out_restored_tokens);

/* Same as `psionic_l3_restore`, additionally signaling `io_fence` per layer span as each
   2,048-token block streams in from L3 (and aborting `io_fence` on I/O error). */
int psionic_l3_restore_fenced(PsionicL3Store *store,
                              const uint8_t model_sha32[32],
                              uint64_t quant_profile,
                              uint64_t tenant_salt_id,
                              const uint8_t tenant_enc_key32[32],
                              int cache_prompt,
                              const int32_t *req_tokens,
                              int req_n_tokens,
                              int64_t io_now_epoch_sec,
                              PsionicL3PrepareBlockLoadFn prepare_block_fn,
                              PsionicL3FinishBlockLoadFn finish_block_fn,
                              PsionicL3ApplySidecarFn apply_sidecar_fn,
                              void *engine_ctx,
                              PsionicLayerDoneCounter *io_fence,
                              int *out_restored_tokens);

typedef struct PsionicL3AsyncRestore PsionicL3AsyncRestore;

/* Asynchronous pipelined L3 restore:
   Authenticates the boundary sidecar, invokes `prepare_block_fn` + `apply_sidecar_fn`
   (restoring recurrent GDN/PLE state and non-block tail KV), resets `io_fence` to
   `(n_layers, n_blocks)`, and spawns a background loader streaming `.l3b` KV spans into L1
   while signaling `psionic_layer_done_complete_block(io_fence, span_idx, block_idx)` as
   each layer span completes (layer-major on plaintext `.l3b` so Layer 0 wakes across all
   blocks before Layer 1..N-1 finish, and chunk-authenticated on PSQ4ENC2).
   When `*out_async != NULL`, caller MUST call `psionic_l3_async_wait(*out_async)` before
   freeing or resetting the target L1 buffers or closing `store`. */
int psionic_l3_restore_pipelined(PsionicL3Store *store,
                                 const uint8_t model_sha32[32],
                                 uint64_t quant_profile,
                                 uint64_t tenant_salt_id,
                                 const uint8_t tenant_enc_key32[32],
                                 int cache_prompt,
                                 const int32_t *req_tokens,
                                 int req_n_tokens,
                                 int64_t io_now_epoch_sec,
                                 PsionicL3PrepareBlockLoadFn prepare_block_fn,
                                 PsionicL3FinishBlockLoadFn finish_block_fn,
                                 PsionicL3ApplySidecarFn apply_sidecar_fn,
                                 void *engine_ctx,
                                 PsionicLayerDoneCounter *io_fence,
                                 PsionicL3AsyncRestore **out_async,
                                 int *out_restored_tokens);

int psionic_l3_async_wait(PsionicL3AsyncRestore *async);

/* Lookup whether a specific conversation/prefix already has a saved checkpoint on L3
   and return its highest committed token count (0 if none), so prev_ckpt_tokens and
   sys_already_saved are accurate even across cold restarts! */
int psionic_l3_query_committed_prefix(PsionicL3Store *store,
                                      const uint8_t model_sha32[32],
                                      uint64_t quant_profile,
                                      uint64_t tenant_salt_id,
                                      const uint8_t tenant_enc_key32[32],
                                      const int32_t *tokens,
                                      int n_tokens,
                                      int *out_has_sys_prefix);

/* When `--l3-cache-dir` is enabled on a local POSIX directory without `--zdr`,
   `--encrypt-disk-cache`, or an explicit `--cache-master-key-file`, persist or reload
   a `0600` 32-byte CSPRNG salt seed (`<root_dir>/l3-salt.key`) so tenant-salted L3
   block chains survive `kill -9` + cold server restarts out of the box. */
int psionic_l3_sync_default_salt_key(PsionicL3Store *store, uint8_t io_master_key32[32]);

/* ---- AC-09 (`psionic#1280`): `--cache-ram`-Bounded Host Prefix + Pinned DMA Staging Pool ---- */
typedef struct {
    size_t   cache_ram_limit_bytes; /* Configured --cache-ram / G2 host budget ceiling (> 0) */
    size_t   stage_buf_bytes;       /* Bytes per reusable DMA staging buffer (0 => auto <= 8 MiB) */
    uint32_t max_stage_buffers;     /* Strictly clamped to <= PSIONIC_DMA_MAX_STAGE_BUFFERS (2) */
    uint32_t max_entries;           /* Max resident pageable prefix entries (0 => default 256) */
} PsionicCacheRamConfig;

typedef struct {
    size_t   cache_ram_limit_bytes;
    size_t   pinned_staging_bytes;  /* Exact bytes reserved by <= 2 reusable staging buffers */
    uint32_t pinned_staging_count;  /* Always <= 2 */
    size_t   external_reserved_bytes;
    size_t   in_flight_entry_bytes;
    size_t   cache_resident_bytes;
    size_t   combined_used_bytes;   /* pinned + external + in_flight + resident */
    size_t   peak_combined_bytes;   /* High-water mark across all steps (<= cache_ram_limit_bytes) */
    uint64_t saves_completed;
    uint64_t hits_completed;
    uint64_t lru_evictions;
    uint64_t stage_acquisitions;
    uint64_t cpu_copyout_chunks;
    uint64_t prefaulted_pages;
    uint64_t refused_over_budget;
} PsionicCacheRamStats;

typedef struct PsionicCacheRamPool PsionicCacheRamPool;

/* Fill `stage_dst[0 ..< chunk_bytes)` (one of the <= 2 reusable pinned staging buffers)
   from device/checkpoint source at `[src_offset ..< src_offset + chunk_bytes)`. Returns 0 on OK. */
typedef int (*PsionicDmaStageFillFn)(void *fill_ctx, void *stage_dst, size_t src_offset, size_t chunk_bytes);

int  psionic_cache_ram_open(const PsionicCacheRamConfig *cfg, PsionicCacheRamPool **out_pool);
void psionic_cache_ram_close(PsionicCacheRamPool *pool);
int  psionic_cache_ram_reserve_external(void *pool_ctx, size_t bytes);
void psionic_cache_ram_release_external(void *pool_ctx, size_t bytes);
int  psionic_cache_ram_save_staged(PsionicCacheRamPool *pool,
                                   uint64_t key_hash,
                                   uint64_t salt_id,
                                   size_t total_bytes,
                                   PsionicDmaStageFillFn fill_fn,
                                   void *fill_ctx);
int  psionic_cache_ram_lookup(PsionicCacheRamPool *pool,
                              uint64_t key_hash,
                              uint64_t salt_id,
                              void *dst_buf,
                              size_t expected_bytes);
void psionic_cache_ram_get_stats(const PsionicCacheRamPool *pool, PsionicCacheRamStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_L3_CACHE_H */
