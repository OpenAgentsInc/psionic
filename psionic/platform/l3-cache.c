/* Firm reason: 5 (shared C11/C++14 POSIX/tmpfs/GCS I/O helper for #authority
   psionic/lib/l3-cache.coax and psionic/lib/cache-security.coax across qwen4-serve,
   inkling-serve, deepseek-tpu-serve, and ergo-tpu-serve; all block hashing, read/write
   admission, SSD P/E rolling-24h endurance ring math, LRU eviction, 2-turn sidecar
   pruning, and longest-prefix restore selection live in #authority Coax). */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif

#include "l3-cache.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#include <process.h>
typedef CRITICAL_SECTION   l3_mutex_t;
typedef CONDITION_VARIABLE l3_cond_t;
typedef HANDLE             l3_thread_t;
static void l3_mutex_init(l3_mutex_t *m)              { InitializeCriticalSection(m); }
static void l3_mutex_destroy(l3_mutex_t *m)           { DeleteCriticalSection(m); }
static void l3_mutex_lock(l3_mutex_t *m)              { EnterCriticalSection(m); }
static void l3_mutex_unlock(l3_mutex_t *m)            { LeaveCriticalSection(m); }
static void l3_cond_init(l3_cond_t *c)                { InitializeConditionVariable(c); }
static void l3_cond_destroy(l3_cond_t *c)             { (void)c; }
static void l3_cond_wait(l3_cond_t *c, l3_mutex_t *m) { SleepConditionVariableCS(c, m, INFINITE); }
static void l3_cond_signal(l3_cond_t *c)              { WakeConditionVariable(c); }
static void l3_cond_broadcast(l3_cond_t *c)           { WakeAllConditionVariable(c); }
static int  l3_fsync_fd(int fd)                       { return _commit(fd); }
static int  l3_getuid_int(void)                       { return 0; }
static ssize_t l3_os_pread(int fd, void *buf, size_t cnt, off_t off) {
    if (_lseeki64(fd, (__int64)off, SEEK_SET) < 0) return -1;
    return (ssize_t)_read(fd, buf, (unsigned int)cnt);
}
#else
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
typedef pthread_mutex_t l3_mutex_t;
typedef pthread_cond_t  l3_cond_t;
typedef pthread_t       l3_thread_t;
static void l3_mutex_init(l3_mutex_t *m)              { pthread_mutex_init(m, NULL); }
static void l3_mutex_destroy(l3_mutex_t *m)           { pthread_mutex_destroy(m); }
static void l3_mutex_lock(l3_mutex_t *m)              { pthread_mutex_lock(m); }
static void l3_mutex_unlock(l3_mutex_t *m)            { pthread_mutex_unlock(m); }
static void l3_cond_init(l3_cond_t *c)                { pthread_cond_init(c, NULL); }
static void l3_cond_destroy(l3_cond_t *c)             { pthread_cond_destroy(c); }
static void l3_cond_wait(l3_cond_t *c, l3_mutex_t *m) { pthread_cond_wait(c, m); }
static void l3_cond_signal(l3_cond_t *c)              { pthread_cond_signal(c); }
static void l3_cond_broadcast(l3_cond_t *c)           { pthread_cond_broadcast(c); }
static int  l3_fsync_fd(int fd)                       { return fsync(fd); }
static int  l3_getuid_int(void)                       { return (int)getuid(); }
static ssize_t l3_os_pread(int fd, void *buf, size_t cnt, off_t off) {
    return pread(fd, buf, cnt, off);
}
#endif

/* Exact Coax C ABI view/struct definitions matching `coax header` for
   `psionic/lib/l3-cache.coax` and `psionic/lib/cache-security.coax`. */
#ifdef __cplusplus
extern "C" {
#ifndef _Bool
#define _Bool bool
#define PSIONIC_L3_UNDEF_BOOL 1
#endif
#endif

#ifndef COAX_STRING_DEFINED
#define COAX_STRING_DEFINED
typedef struct { const char *data; int64_t count; } coax_string;
#endif

#ifndef COAX_coax_v_u8_DEFINED
#define COAX_coax_v_u8_DEFINED
typedef struct { uint8_t *data; int64_t count; } coax_v_u8;
#endif

#ifndef COAX_coax_rv_u8_DEFINED
#define COAX_coax_rv_u8_DEFINED
typedef struct { const uint8_t *data; int64_t count; } coax_rv_u8;
#endif

#ifndef COAX_coax_rv_s32_DEFINED
#define COAX_coax_rv_s32_DEFINED
typedef struct { const int32_t *data; int64_t count; } coax_rv_s32;
#endif

#ifndef COAX_coax_v_s32_DEFINED
#define COAX_coax_v_s32_DEFINED
typedef struct { int32_t *data; int64_t count; } coax_v_s32;
#endif

#ifndef COAX_coax_v_s64_DEFINED
#define COAX_coax_v_s64_DEFINED
typedef struct { int64_t *data; int64_t count; } coax_v_s64;
#endif

#ifndef COAX_coax_rv_s64_DEFINED
#define COAX_coax_rv_s64_DEFINED
typedef struct { const int64_t *data; int64_t count; } coax_rv_s64;
#endif

#ifndef COAX_coax_v_u64_DEFINED
#define COAX_coax_v_u64_DEFINED
typedef struct { uint64_t *data; int64_t count; } coax_v_u64;
#endif

#ifndef COAX_coax_rv_u64_DEFINED
#define COAX_coax_rv_u64_DEFINED
typedef struct { const uint64_t *data; int64_t count; } coax_rv_u64;
#endif

#ifndef COAX_coax_rv_bool_DEFINED
#define COAX_coax_rv_bool_DEFINED
typedef struct { const _Bool *data; int64_t count; } coax_rv_bool;
#endif

#ifndef COAX_coax_a8_u32_DEFINED
#define COAX_coax_a8_u32_DEFINED
typedef struct { uint32_t e[8]; } coax_a8_u32;
#endif

#ifndef COAX_coax_t_S_Digest_DEFINED
#define COAX_coax_t_S_Digest_DEFINED
typedef struct { coax_a8_u32 words; uint32_t error; } coax_t_S_Digest;
#endif

/* #authority psionic/lib/l3-cache.coax */
int64_t l3_block_count(int64_t n_tokens);
int64_t l3_effective_max_bytes(int64_t requested_gib, _Bool is_pylon);
int64_t l3_effective_daily_write_cap(int64_t requested_gib_per_day, _Bool is_cloud_ephemeral);
_Bool   l3_hash_span(coax_rv_u8 model_sha256, uint64_t quant_profile, uint64_t tenant_salt, coax_rv_u8 prev_block_id, coax_rv_s32 tokens, coax_v_u8 out_id);
_Bool   l3_hash_block(coax_rv_u8 model_sha256, uint64_t quant_profile, uint64_t tenant_salt, coax_rv_u8 prev_block_id, coax_rv_s32 tokens, coax_v_u8 out_id);
int64_t l3_hash_chain(coax_rv_u8 model_sha256, uint64_t quant_profile, uint64_t tenant_salt, coax_rv_s32 tokens, int64_t n_blocks, coax_v_u8 out_ids);
int64_t l3_admit_read(_Bool zdr, _Bool cache_prompt, int64_t n_tokens);
int64_t l3_admit_write(_Bool zdr, _Bool cache_prompt, int64_t total_tokens, int64_t prev_ckpt_tokens, _Bool is_sys_prefix, _Bool sys_already_saved, int64_t write_bytes, int64_t max_cache_bytes, int64_t daily_cap_bytes, int64_t rolling_24h_bytes);
int64_t l3_ring_rolling_bytes(coax_rv_s64 hours, coax_rv_s64 bytes, int64_t now_sec);
_Bool   l3_ring_record_write(coax_v_s64 hours, coax_v_s64 bytes, int64_t now_sec, int64_t write_bytes);
_Bool   l3_ring_pack(coax_rv_s64 hours, coax_rv_s64 bytes, coax_v_u8 out_hdr);
_Bool   l3_ring_unpack(coax_rv_u8 hdr, coax_v_s64 out_hours, coax_v_s64 out_bytes);
int64_t l3_pick_lru_victim(coax_rv_bool valid, coax_rv_bool pinned, coax_rv_s64 size_bytes, coax_rv_s64 last_used_ms, int64_t current_bytes, int64_t need_bytes, int64_t max_bytes);
int64_t l3_pick_sidecar_prune(coax_rv_bool valid, coax_rv_bool is_system, coax_rv_u64 conv_tag, coax_rv_u64 salt_id, coax_rv_s64 seq_order, uint64_t target_conv_tag, uint64_t target_salt_id);
int64_t l3_plan_restore(coax_rv_bool valid, coax_rv_bool blocks_present, coax_rv_bool has_logits, coax_rv_s64 pos, coax_rv_s64 common_prefix, coax_rv_s64 seq_order, int64_t req_tokens);
_Bool   l3_fence_init(coax_v_s32 done_blocks, int64_t n_layers, int64_t n_blocks);
_Bool   l3_fence_complete_layer_block(coax_v_s32 done_blocks, int64_t n_layers, int64_t n_blocks, int64_t layer_idx, int64_t block_idx);
_Bool   l3_fence_layer_ready(coax_rv_s32 done_blocks, int64_t n_layers, int64_t n_blocks, int64_t layer_idx);
_Bool   l3_fence_all_ready(coax_rv_s32 done_blocks, int64_t n_layers, int64_t n_blocks);

/* #authority psionic/lib/cache-security.coax + http-guard.coax + @coax/crypto/sha256 */
_Bool    hg_host_ok(coax_string host_hdr, coax_string bind_host, coax_string allow_list);
_Bool    hg_origin_ok(coax_string origin_hdr, coax_string allow_list);
uint64_t cs_chunk_count_for(uint64_t plain_bytes);
_Bool    cs_derive_tenant(coax_rv_u8 master_key, coax_rv_u8 domain, coax_v_u8 out_enc_key, coax_v_u64 out_salt_id);
_Bool    cs_derive_scoped_tenant(coax_rv_u8 master_key, coax_rv_u8 domain, coax_rv_u8 membership_scope_id, int64_t request_tier, _Bool private_flag, coax_v_u8 out_enc_key, coax_v_u8 out_lookup_key, coax_v_u64 out_salt_id);
_Bool    cs_l3_filename_v3(coax_rv_u8 lookup_key, coax_rv_u8 membership_scope_id, int64_t request_tier, _Bool private_flag, uint64_t salt_id, coax_rv_u8 chain_hash32, coax_v_u8 out_hex32);
_Bool    cs_seal_header(coax_rv_u8 tenant_key, coax_rv_u8 base_nonce, uint64_t plain_bytes, uint64_t salt_id, coax_v_u8 out_hdr80);
_Bool    cs_open_header(coax_rv_u8 tenant_key, uint64_t expected_salt_id, coax_rv_u8 hdr80, coax_v_u64 out_meta, coax_v_u8 out_base_nonce);
_Bool    cs_seal_chunk(coax_rv_u8 tenant_key, coax_rv_u8 base_nonce, uint64_t plain_bytes, uint64_t chunk_count, uint64_t chunk_idx, coax_rv_u8 plain, coax_v_u8 out_box);
_Bool    cs_open_chunk(coax_rv_u8 tenant_key, coax_rv_u8 base_nonce, uint64_t plain_bytes, uint64_t chunk_count, uint64_t chunk_idx, coax_rv_u8 box, coax_v_u8 out_plain);
coax_t_S_Digest S_hash(coax_string input);

#ifdef __cplusplus
#ifdef PSIONIC_L3_UNDEF_BOOL
#undef _Bool
#undef PSIONIC_L3_UNDEF_BOOL
#endif
}
#endif

#ifdef PSIONIC_HAS_OACI_COAX
#undef PSIONIC_HAS_OACI_COAX
#endif
#include "psionic-serve-security.h"

#define L3_BLK_MAGIC        "PSL3BLK1"
#define L3_BLK_HDR_BYTES    64u
#define L3_SID_MAGIC        "PSL3SID1"
#define L3_SID_HDR_BYTES    96u
#define L3_RING_HDR_BYTES   432u
#define L3_RING_SLOTS       24
#define L3_MAX_BLOCKS_IDX   4096
#define L3_MAX_SIDECARS_IDX 512

typedef struct {
    int      valid;
    int      pin_refs;
    uint8_t  id[32];
    char     hex[65];
    int64_t  disk_bytes;
    int64_t  last_used_ms;
} L3BlockEntry;

typedef struct {
    int       valid;
    int       parsed;        /* 0 when encrypted on disk and not yet opened for its tenant */
    char      filename[160]; /* basename inside <root>/sidecars/ */
    int       is_system;
    int       has_logits;
    int       n_tokens;
    int       n_blocks;
    uint64_t  quant_profile;
    uint64_t  salt_id;
    uint64_t  conv_tag;
    int64_t   created_sec;
    int64_t   seq_order;
    int64_t   disk_bytes;
    size_t    payload_offset; /* byte offset of sidecar_payload inside plaintext image */
    size_t    payload_bytes;
    uint8_t   model_sha32[32];
    uint8_t   block_ids[PSIONIC_L3_MAX_CHAIN_BLOCKS * 32];
    int32_t  *tokens;
} L3SidecarEntry;

struct PsionicL3Store {
    l3_mutex_t         mu;
    char               root_dir[1024];
    char               blocks_dir[1152];
    char               sidecars_dir[1152];
    char               ring_path[1152];
    char               remote_uri[1024];
    int                is_remote_uri;
    int                zdr_mode;
    int                encrypt_disk_cache;
    int64_t            cache_ttl_sec;
    int64_t            max_bytes;
    int64_t            daily_cap_bytes;
    int64_t            current_block_bytes;
    int64_t            next_seq_order;
    int64_t            ring_hours[L3_RING_SLOTS];
    int64_t            ring_bytes[L3_RING_SLOTS];
    PsionicL3RemoteOps remote_ops;
    PsionicL3Stats     stats;
    L3BlockEntry       blocks[L3_MAX_BLOCKS_IDX];
    L3SidecarEntry     sidecars[L3_MAX_SIDECARS_IDX];
};

struct PsionicLayerDoneCounter {
    l3_mutex_t      mu;
#ifndef _WIN32
    pthread_cond_t  cv;
#endif
    int32_t         n_layers;
    int32_t         n_blocks;
    int32_t         aborted;
    int32_t         done_blocks[PSIONIC_L3_MAX_FENCE_LAYERS];
};

PsionicLayerDoneCounter *psionic_layer_done_create(int n_layers, int n_blocks) {
    PsionicLayerDoneCounter *c = (PsionicLayerDoneCounter *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    l3_mutex_init(&c->mu);
#ifndef _WIN32
    pthread_cond_init(&c->cv, NULL);
#endif
    if (psionic_layer_done_reset(c, n_layers, n_blocks) != 0) {
        psionic_layer_done_destroy(c);
        return NULL;
    }
    return c;
}

void psionic_layer_done_destroy(PsionicLayerDoneCounter *c) {
    if (!c) return;
#ifndef _WIN32
    pthread_cond_destroy(&c->cv);
#endif
    l3_mutex_destroy(&c->mu);
    free(c);
}

int psionic_layer_done_reset(PsionicLayerDoneCounter *c, int n_layers, int n_blocks) {
    if (!c) return -1;
    l3_mutex_lock(&c->mu);
    int32_t tmp[PSIONIC_L3_MAX_FENCE_LAYERS];
    memset(tmp, 0, sizeof(tmp));
    coax_v_s32 v = { tmp, PSIONIC_L3_MAX_FENCE_LAYERS };
    if (!l3_fence_init(v, (int64_t)n_layers, (int64_t)n_blocks)) {
        l3_mutex_unlock(&c->mu);
        return -1;
    }
    __atomic_store_n(&c->n_layers, (int32_t)n_layers, __ATOMIC_RELEASE);
    __atomic_store_n(&c->n_blocks, (int32_t)n_blocks, __ATOMIC_RELEASE);
    __atomic_store_n(&c->aborted, 0, __ATOMIC_RELEASE);
    for (int i = 0; i < n_layers; i++) {
        __atomic_store_n(&c->done_blocks[i], tmp[i], __ATOMIC_RELEASE);
    }
#ifndef _WIN32
    pthread_cond_broadcast(&c->cv);
#endif
    l3_mutex_unlock(&c->mu);
    return 0;
}

int psionic_layer_done_n_layers(const PsionicLayerDoneCounter *c) {
    if (!c) return 0;
    return (int)__atomic_load_n(&c->n_layers, __ATOMIC_ACQUIRE);
}

int psionic_layer_done_n_blocks(const PsionicLayerDoneCounter *c) {
    if (!c) return 0;
    return (int)__atomic_load_n(&c->n_blocks, __ATOMIC_ACQUIRE);
}

int psionic_layer_done_complete_block(PsionicLayerDoneCounter *c, int layer_idx, int block_idx) {
    if (!c) return -1;
    l3_mutex_lock(&c->mu);
    if (c->aborted) {
        l3_mutex_unlock(&c->mu);
        return -1;
    }
    int32_t snap[PSIONIC_L3_MAX_FENCE_LAYERS];
    for (int i = 0; i < c->n_layers && i < PSIONIC_L3_MAX_FENCE_LAYERS; i++) {
        snap[i] = __atomic_load_n(&c->done_blocks[i], __ATOMIC_ACQUIRE);
    }
    coax_v_s32 v = { snap, PSIONIC_L3_MAX_FENCE_LAYERS };
    if (!l3_fence_complete_layer_block(v, (int64_t)c->n_layers, (int64_t)c->n_blocks,
                                       (int64_t)layer_idx, (int64_t)block_idx)) {
        l3_mutex_unlock(&c->mu);
        return -1;
    }
    __atomic_store_n(&c->done_blocks[layer_idx], snap[layer_idx], __ATOMIC_RELEASE);
#ifndef _WIN32
    if (snap[layer_idx] == c->n_blocks) {
        pthread_cond_broadcast(&c->cv);
    }
#endif
    l3_mutex_unlock(&c->mu);
    return 0;
}

void psionic_layer_done_abort(PsionicLayerDoneCounter *c) {
    if (!c) return;
    l3_mutex_lock(&c->mu);
    __atomic_store_n(&c->aborted, 1, __ATOMIC_RELEASE);
#ifndef _WIN32
    pthread_cond_broadcast(&c->cv);
#endif
    l3_mutex_unlock(&c->mu);
}

int psionic_layer_done_is_layer_ready(const PsionicLayerDoneCounter *c, int layer_idx) {
    if (!c) return 0;
    if (__atomic_load_n(&c->aborted, __ATOMIC_ACQUIRE) != 0) return 0;
    int32_t nl = __atomic_load_n(&c->n_layers, __ATOMIC_ACQUIRE);
    int32_t nb = __atomic_load_n(&c->n_blocks, __ATOMIC_ACQUIRE);
    if (nl < 1 || nl > PSIONIC_L3_MAX_FENCE_LAYERS || layer_idx < 0 || layer_idx >= nl) return 0;
    int32_t snap[PSIONIC_L3_MAX_FENCE_LAYERS];
    for (int i = 0; i < nl; i++) {
        snap[i] = __atomic_load_n(&c->done_blocks[i], __ATOMIC_ACQUIRE);
    }
    coax_rv_s32 rv = { snap, (int64_t)nl };
    return l3_fence_layer_ready(rv, (int64_t)nl, (int64_t)nb, (int64_t)layer_idx) ? 1 : 0;
}

int psionic_layer_done_is_all_ready(const PsionicLayerDoneCounter *c) {
    if (!c) return 0;
    if (__atomic_load_n(&c->aborted, __ATOMIC_ACQUIRE) != 0) return 0;
    int32_t nl = __atomic_load_n(&c->n_layers, __ATOMIC_ACQUIRE);
    int32_t nb = __atomic_load_n(&c->n_blocks, __ATOMIC_ACQUIRE);
    if (nl < 1 || nl > PSIONIC_L3_MAX_FENCE_LAYERS) return 0;
    int32_t snap[PSIONIC_L3_MAX_FENCE_LAYERS];
    for (int i = 0; i < nl; i++) {
        snap[i] = __atomic_load_n(&c->done_blocks[i], __ATOMIC_ACQUIRE);
    }
    coax_rv_s32 rv = { snap, (int64_t)nl };
    return l3_fence_all_ready(rv, (int64_t)nl, (int64_t)nb) ? 1 : 0;
}

int psionic_layer_done_wait_layer(PsionicLayerDoneCounter *c, int layer_idx, int timeout_ms) {
    if (!c) return -1;
    if (psionic_layer_done_is_layer_ready(c, layer_idx)) return 0;
    l3_mutex_lock(&c->mu);
    if (layer_idx < 0 || layer_idx >= c->n_layers) {
        l3_mutex_unlock(&c->mu);
        return -1;
    }
#ifndef _WIN32
    struct timespec dl;
    if (timeout_ms >= 0) {
        struct timeval tv;
        gettimeofday(&tv, NULL);
        int64_t ns = (int64_t)tv.tv_usec * 1000LL + (int64_t)(timeout_ms % 1000) * 1000000LL;
        dl.tv_sec  = tv.tv_sec + (time_t)(timeout_ms / 1000) + (time_t)(ns / 1000000000LL);
        dl.tv_nsec = (long)(ns % 1000000000LL);
    }
    while (!c->aborted && __atomic_load_n(&c->done_blocks[layer_idx], __ATOMIC_ACQUIRE) != c->n_blocks) {
        if (timeout_ms == 0) {
            l3_mutex_unlock(&c->mu);
            return -1;
        }
        int rc = (timeout_ms < 0)
                     ? pthread_cond_wait(&c->cv, &c->mu)
                     : pthread_cond_timedwait(&c->cv, &c->mu, &dl);
        if (rc == ETIMEDOUT && __atomic_load_n(&c->done_blocks[layer_idx], __ATOMIC_ACQUIRE) != c->n_blocks) {
            l3_mutex_unlock(&c->mu);
            return -1;
        }
    }
#endif
    int ok = (!c->aborted && __atomic_load_n(&c->done_blocks[layer_idx], __ATOMIC_ACQUIRE) == c->n_blocks) ? 0 : -1;
    l3_mutex_unlock(&c->mu);
    return ok;
}

int psionic_layer_done_wait_all(PsionicLayerDoneCounter *c, int timeout_ms) {
    if (!c) return -1;
    if (psionic_layer_done_is_all_ready(c)) return 0;
    l3_mutex_lock(&c->mu);
    if (c->n_layers < 1 || c->n_layers > PSIONIC_L3_MAX_FENCE_LAYERS) {
        l3_mutex_unlock(&c->mu);
        return -1;
    }
#ifndef _WIN32
    struct timespec dl;
    if (timeout_ms >= 0) {
        struct timeval tv;
        gettimeofday(&tv, NULL);
        int64_t ns = (int64_t)tv.tv_usec * 1000LL + (int64_t)(timeout_ms % 1000) * 1000000LL;
        dl.tv_sec  = tv.tv_sec + (time_t)(timeout_ms / 1000) + (time_t)(ns / 1000000000LL);
        dl.tv_nsec = (long)(ns % 1000000000LL);
    }
    for (;;) {
        if (c->aborted) {
            l3_mutex_unlock(&c->mu);
            return -1;
        }
        int all_ok = 1;
        for (int i = 0; i < c->n_layers; i++) {
            if (__atomic_load_n(&c->done_blocks[i], __ATOMIC_ACQUIRE) != c->n_blocks) {
                all_ok = 0;
                break;
            }
        }
        if (all_ok) {
            l3_mutex_unlock(&c->mu);
            return 0;
        }
        if (timeout_ms == 0) {
            l3_mutex_unlock(&c->mu);
            return -1;
        }
        int rc = (timeout_ms < 0)
                     ? pthread_cond_wait(&c->cv, &c->mu)
                     : pthread_cond_timedwait(&c->cv, &c->mu, &dl);
        if (rc == ETIMEDOUT) {
            int post_ok = 1;
            for (int i = 0; i < c->n_layers; i++) {
                if (__atomic_load_n(&c->done_blocks[i], __ATOMIC_ACQUIRE) != c->n_blocks) { post_ok = 0; break; }
            }
            l3_mutex_unlock(&c->mu);
            return post_ok ? 0 : -1;
        }
    }
#else
    int ok = psionic_layer_done_is_all_ready(c) ? 0 : -1;
    l3_mutex_unlock(&c->mu);
    return ok;
#endif
}

static int64_t l3_now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (int64_t)tv.tv_sec * 1000LL + (int64_t)(tv.tv_usec / 1000);
}

static int64_t l3_effective_now_sec(int64_t io_now_epoch_sec) {
    if (io_now_epoch_sec > 0) return io_now_epoch_sec;
    return (int64_t)time(NULL);
}

static void l3_put_u32_le(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t l3_get_u32_le(const uint8_t *src) {
    return (uint32_t)src[0] |
           ((uint32_t)src[1] << 8) |
           ((uint32_t)src[2] << 16) |
           ((uint32_t)src[3] << 24);
}

static void l3_put_u64_le(uint8_t *dst, uint64_t v) {
    l3_put_u32_le(dst, (uint32_t)(v & 0xFFFFFFFFULL));
    l3_put_u32_le(dst + 4, (uint32_t)(v >> 32));
}

static uint64_t l3_get_u64_le(const uint8_t *src) {
    return (uint64_t)l3_get_u32_le(src) | ((uint64_t)l3_get_u32_le(src + 4) << 32);
}

static void l3_bytes_to_hex(const uint8_t *src, size_t n, char *out_hex) {
    static const char k_hex[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        out_hex[i * 2]     = k_hex[(src[i] >> 4) & 0x0Fu];
        out_hex[i * 2 + 1] = k_hex[src[i] & 0x0Fu];
    }
    out_hex[n * 2] = '\0';
}

static int l3_hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static int l3_hex_to_bytes(const char *hex, size_t n_bytes, uint8_t *out) {
    for (size_t i = 0; i < n_bytes; i++) {
        int hi = l3_hex_nibble(hex[i * 2]);
        int lo = l3_hex_nibble(hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 0;
}

void psionic_l3_model_sha256_from_str(const char *hex_or_id, uint8_t out_sha32[32]) {
    if (!out_sha32) return;
    memset(out_sha32, 0, 32);
    if (!hex_or_id || !hex_or_id[0]) {
        hex_or_id = "psionic-default-model";
    }
    size_t len = strlen(hex_or_id);
    if (len == 64 && l3_hex_to_bytes(hex_or_id, 32, out_sha32) == 0) {
        return;
    }
    coax_string s_in = { hex_or_id, (int64_t)len };
    coax_t_S_Digest d = S_hash(s_in);
    for (int i = 0; i < 8; i++) {
        uint32_t w = d.words.e[i];
        out_sha32[i * 4 + 0] = (uint8_t)((w >> 24) & 0xFFu);
        out_sha32[i * 4 + 1] = (uint8_t)((w >> 16) & 0xFFu);
        out_sha32[i * 4 + 2] = (uint8_t)((w >> 8) & 0xFFu);
        out_sha32[i * 4 + 3] = (uint8_t)(w & 0xFFu);
    }
}

int psionic_l3_compute_chain_ids(const uint8_t model_sha32[32],
                                 uint64_t quant_profile,
                                 uint64_t tenant_salt_id,
                                 const int32_t *tokens,
                                 int n_blocks,
                                 uint8_t *out_ids32) {
    if (!model_sha32 || n_blocks < 0 || n_blocks > PSIONIC_L3_MAX_CHAIN_BLOCKS) return -1;
    if (n_blocks == 0) return 0;
    if (!tokens || !out_ids32) return -1;
    coax_rv_u8  c_ms  = { model_sha32, 32 };
    coax_rv_s32 c_tok = { tokens, (int64_t)n_blocks * (int64_t)PSIONIC_L3_BLOCK_TOKENS };
    coax_v_u8   c_out = { out_ids32, (int64_t)n_blocks * 32LL };
    int64_t got = l3_hash_chain(c_ms, quant_profile, tenant_salt_id, c_tok, (int64_t)n_blocks, c_out);
    return (got == (int64_t)n_blocks) ? 0 : -1;
}

static void l3_free_sidecar_entry(L3SidecarEntry *e) {
    if (!e) return;
    if (e->tokens) {
        psionic_secure_zero(e->tokens, (size_t)e->n_tokens * sizeof(int32_t));
        free(e->tokens);
        e->tokens = NULL;
    }
    memset(e, 0, sizeof(*e));
}

static int l3_find_block_slot(const PsionicL3Store *store, const uint8_t id32[32]) {
    for (int i = 0; i < L3_MAX_BLOCKS_IDX; i++) {
        if (store->blocks[i].valid && memcmp(store->blocks[i].id, id32, 32) == 0) {
            return i;
        }
    }
    return -1;
}

static int l3_alloc_block_slot(PsionicL3Store *store) {
    for (int i = 0; i < L3_MAX_BLOCKS_IDX; i++) {
        if (!store->blocks[i].valid) return i;
    }
    return -1;
}

static int l3_alloc_sidecar_slot(PsionicL3Store *store) {
    for (int i = 0; i < L3_MAX_SIDECARS_IDX; i++) {
        if (!store->sidecars[i].valid) return i;
    }
    return -1;
}

static int l3_save_ring_locked(PsionicL3Store *store) {
    if (store->zdr_mode) return 0;
    uint8_t hdr[L3_RING_HDR_BYTES];
    coax_rv_s64 c_h = { store->ring_hours, L3_RING_SLOTS };
    coax_rv_s64 c_b = { store->ring_bytes, L3_RING_SLOTS };
    coax_v_u8   c_o = { hdr, (int64_t)sizeof(hdr) };
    if (!l3_ring_pack(c_h, c_b, c_o)) return -1;

    char tmp_path[1280];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", store->ring_path, (int)getpid());
    FILE *fp = psionic_fopen_0600_write(tmp_path);
    if (!fp) return -1;
    int ok = (fwrite(hdr, 1, sizeof(hdr), fp) == sizeof(hdr)) ? 1 : 0;
    if (fflush(fp) != 0) ok = 0;
    int fd = fileno(fp);
    if (fd >= 0) (void)l3_fsync_fd(fd);
    if (fclose(fp) != 0) ok = 0;
    if (!ok) {
        (void)unlink(tmp_path);
        return -1;
    }
#ifdef _WIN32
    (void)remove(store->ring_path);
#endif
    if (rename(tmp_path, store->ring_path) != 0) {
        (void)unlink(tmp_path);
        return -1;
    }
#ifndef _WIN32
    (void)chmod(store->ring_path, 0600);
#endif
    return 0;
}

static void l3_load_ring_locked(PsionicL3Store *store) {
    for (int i = 0; i < L3_RING_SLOTS; i++) {
        store->ring_hours[i] = -1;
        store->ring_bytes[i] = 0;
    }
    if (store->zdr_mode) return;
    FILE *fp = fopen(store->ring_path, "rb");
    if (!fp) return;
    uint8_t hdr[L3_RING_HDR_BYTES];
    size_t n = fread(hdr, 1, sizeof(hdr), fp);
    fclose(fp);
    if (n != sizeof(hdr)) return;
    int64_t tmp_h[L3_RING_SLOTS];
    int64_t tmp_b[L3_RING_SLOTS];
    coax_rv_u8 c_in = { hdr, (int64_t)sizeof(hdr) };
    coax_v_s64 c_oh = { tmp_h, L3_RING_SLOTS };
    coax_v_s64 c_ob = { tmp_b, L3_RING_SLOTS };
    if (l3_ring_unpack(c_in, c_oh, c_ob)) {
        memcpy(store->ring_hours, tmp_h, sizeof(tmp_h));
        memcpy(store->ring_bytes, tmp_b, sizeof(tmp_b));
    }
}

/* Parse plaintext sidecar header + block_ids + tokens from an in-memory buffer or file prefix. */
static int l3_parse_sidecar_buf(const uint8_t *buf, size_t len, L3SidecarEntry *e) {
    if (!buf || len < L3_SID_HDR_BYTES || !e) return -1;
    if (memcmp(buf, L3_SID_MAGIC, 8) != 0) return -1;
    uint32_t ver   = l3_get_u32_le(buf + 8);
    uint32_t flags = l3_get_u32_le(buf + 12);
    int32_t  ntok  = (int32_t)l3_get_u32_le(buf + 16);
    int32_t  nblk  = (int32_t)l3_get_u32_le(buf + 20);
    uint64_t qprof = l3_get_u64_le(buf + 24);
    uint64_t salt  = l3_get_u64_le(buf + 32);
    uint64_t ctag  = l3_get_u64_le(buf + 40);
    int64_t  csec  = (int64_t)l3_get_u64_le(buf + 48);
    uint64_t pbytes= l3_get_u64_le(buf + 56);
    if (ver != 1u || ntok <= 0 || ntok > PSIONIC_L3_MAX_CHAIN_BLOCKS * PSIONIC_L3_BLOCK_TOKENS + PSIONIC_L3_BLOCK_TOKENS) {
        return -1;
    }
    if (nblk < 0 || nblk > PSIONIC_L3_MAX_CHAIN_BLOCKS || nblk != (int32_t)l3_block_count(ntok)) {
        return -1;
    }
    size_t ids_bytes = (size_t)nblk * 32u;
    size_t tok_bytes = (size_t)ntok * sizeof(int32_t);
    size_t hdr_total = L3_SID_HDR_BYTES + ids_bytes + tok_bytes;
    if (len < hdr_total || (uint64_t)(len - hdr_total) < pbytes) {
        return -1;
    }
    int32_t *tok_copy = (int32_t *)malloc(tok_bytes);
    if (!tok_copy) return -1;
    const uint8_t *tok_src = buf + L3_SID_HDR_BYTES + ids_bytes;
    for (int i = 0; i < ntok; i++) {
        tok_copy[i] = (int32_t)l3_get_u32_le(tok_src + (size_t)i * 4u);
    }

    if (e->tokens) {
        psionic_secure_zero(e->tokens, (size_t)e->n_tokens * sizeof(int32_t));
        free(e->tokens);
    }
    e->parsed         = 1;
    e->is_system      = (flags & 1u) ? 1 : 0;
    e->has_logits     = (flags & 2u) ? 1 : 0;
    e->n_tokens       = ntok;
    e->n_blocks       = nblk;
    e->quant_profile  = qprof;
    e->salt_id        = salt;
    e->conv_tag       = ctag;
    e->created_sec    = csec;
    e->payload_offset = hdr_total;
    e->payload_bytes  = (size_t)pbytes;
    memcpy(e->model_sha32, buf + 64, 32);
    if (ids_bytes > 0) {
        memcpy(e->block_ids, buf + L3_SID_HDR_BYTES, ids_bytes);
    }
    e->tokens = tok_copy;
    return 0;
}

static int l3_parse_plaintext_sidecar_file(const char *path, L3SidecarEntry *e) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint8_t hdr[L3_SID_HDR_BYTES];
    if (fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        fclose(fp);
        return -1;
    }
    if (memcmp(hdr, L3_SID_MAGIC, 8) != 0 || l3_get_u32_le(hdr + 8) != 1u) {
        fclose(fp);
        return -1;
    }
    int32_t  ntok   = (int32_t)l3_get_u32_le(hdr + 16);
    int32_t  nblk   = (int32_t)l3_get_u32_le(hdr + 20);
    uint64_t pbytes = l3_get_u64_le(hdr + 56);
    if (ntok <= 0 || ntok > (PSIONIC_L3_MAX_CHAIN_BLOCKS + 1) * PSIONIC_L3_BLOCK_TOKENS ||
        nblk < 0 || nblk > PSIONIC_L3_MAX_CHAIN_BLOCKS) {
        fclose(fp);
        return -1;
    }
    size_t meta_bytes = L3_SID_HDR_BYTES + (size_t)nblk * 32u + (size_t)ntok * 4u;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long fsz = ftell(fp);
    if (fsz < 0 || (uint64_t)fsz != (uint64_t)meta_bytes + pbytes || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }
    uint8_t *meta = (uint8_t *)malloc(meta_bytes);
    if (!meta) { fclose(fp); return -1; }
    if (fread(meta, 1, meta_bytes, fp) != meta_bytes) {
        free(meta);
        fclose(fp);
        return -1;
    }
    fclose(fp);

    /* Temporarily zero payload_bytes check slice by passing synthetic check or parsing directly */
    uint32_t flags = l3_get_u32_le(meta + 12);
    if (nblk != (int32_t)l3_block_count(ntok)) {
        free(meta);
        return -1;
    }
    int32_t *tok_copy = (int32_t *)malloc((size_t)ntok * sizeof(int32_t));
    if (!tok_copy) { free(meta); return -1; }
    const uint8_t *tok_src = meta + L3_SID_HDR_BYTES + (size_t)nblk * 32u;
    for (int i = 0; i < ntok; i++) {
        tok_copy[i] = (int32_t)l3_get_u32_le(tok_src + (size_t)i * 4u);
    }
    e->parsed         = 1;
    e->is_system      = (flags & 1u) ? 1 : 0;
    e->has_logits     = (flags & 2u) ? 1 : 0;
    e->n_tokens       = ntok;
    e->n_blocks       = nblk;
    e->quant_profile  = l3_get_u64_le(meta + 24);
    e->salt_id        = l3_get_u64_le(meta + 32);
    e->conv_tag       = l3_get_u64_le(meta + 40);
    e->created_sec    = (int64_t)l3_get_u64_le(meta + 48);
    e->payload_offset = meta_bytes;
    e->payload_bytes  = (size_t)pbytes;
    memcpy(e->model_sha32, meta + 64, 32);
    if (nblk > 0) memcpy(e->block_ids, meta + L3_SID_HDR_BYTES, (size_t)nblk * 32u);
    e->tokens         = tok_copy;
    free(meta);
    return 0;
}

static void l3_scan_existing_locked(PsionicL3Store *store) {
    if (store->zdr_mode) return;

    DIR *bd = opendir(store->blocks_dir);
    if (bd) {
        struct dirent *de;
        while ((de = readdir(bd)) != NULL) {
            size_t len = strlen(de->d_name);
            if (len != 68 || strcmp(de->d_name + 64, ".l3b") != 0) continue;
            uint8_t id32[32];
            if (l3_hex_to_bytes(de->d_name, 32, id32) != 0) continue;
            char full[1400];
            snprintf(full, sizeof(full), "%s/%s", store->blocks_dir, de->d_name);
            struct stat st;
            if (stat(full, &st) != 0 || st.st_size <= 0) continue;
            int slot = l3_alloc_block_slot(store);
            if (slot < 0) break;
            store->blocks[slot].valid = 1;
            memcpy(store->blocks[slot].id, id32, 32);
            memcpy(store->blocks[slot].hex, de->d_name, 64);
            store->blocks[slot].hex[64] = '\0';
            store->blocks[slot].disk_bytes = (int64_t)st.st_size;
            store->blocks[slot].last_used_ms = (int64_t)st.st_mtime * 1000LL;
            store->current_block_bytes += (int64_t)st.st_size;
        }
        closedir(bd);
    }

    DIR *sd = opendir(store->sidecars_dir);
    if (sd) {
        struct dirent *de;
        while ((de = readdir(sd)) != NULL) {
            size_t len = strlen(de->d_name);
            if (len < 5 || len >= sizeof(store->sidecars[0].filename)) continue;
            if (strcmp(de->d_name + len - 4, ".l3s") != 0) continue;
            if (strncmp(de->d_name, "blk_", 4) == 0) continue; /* remote alias copy */
            char full[1400];
            snprintf(full, sizeof(full), "%s/%s", store->sidecars_dir, de->d_name);
            struct stat st;
            if (stat(full, &st) != 0 || st.st_size <= 0) continue;
            int slot = l3_alloc_sidecar_slot(store);
            if (slot < 0) break;
            L3SidecarEntry *e = &store->sidecars[slot];
            memset(e, 0, sizeof(*e));
            e->valid = 1;
            memcpy(e->filename, de->d_name, len + 1);
            e->disk_bytes = (int64_t)st.st_size;
            e->seq_order  = ++store->next_seq_order;
            if (!store->encrypt_disk_cache && !psionic_file_has_enc_v2_magic(full)) {
                if (l3_parse_plaintext_sidecar_file(full, e) != 0) {
                    l3_free_sidecar_entry(e);
                }
            }
        }
        closedir(sd);
    }
}

/* Lazily decrypt & index any unparsed PSQ4ENC2 sidecars belonging to `(tenant_salt_id, tenant_enc_key32)`. */
static void l3_ensure_tenant_sidecars_parsed_locked(PsionicL3Store *store,
                                                    uint64_t tenant_salt_id,
                                                    const uint8_t tenant_enc_key32[32]) {
    if (!store->encrypt_disk_cache || !tenant_enc_key32) return;
    for (int i = 0; i < L3_MAX_SIDECARS_IDX; i++) {
        L3SidecarEntry *e = &store->sidecars[i];
        if (!e->valid || e->parsed) continue;
        char full[1400];
        snprintf(full, sizeof(full), "%s/%s", store->sidecars_dir, e->filename);
        uint8_t *plain = NULL;
        size_t plain_len = 0;
        if (psionic_open_file_v2_to_buf(full, tenant_enc_key32, tenant_salt_id, &plain, &plain_len) == 0 && plain) {
            (void)l3_parse_sidecar_buf(plain, plain_len, e);
            psionic_secure_zero(plain, plain_len);
            free(plain);
        }
    }
}

int psionic_l3_open(const PsionicL3Config *cfg, PsionicL3Store **out_store, char *err, size_t err_cap) {
    if (out_store) *out_store = NULL;
    if (err && err_cap > 0) err[0] = '\0';
    if (!cfg || !out_store || !cfg->cache_dir || !cfg->cache_dir[0]) {
        if (err && err_cap > 0) snprintf(err, err_cap, "l3_open: invalid config or empty cache_dir");
        return -1;
    }

    PsionicL3Store *st = (PsionicL3Store *)calloc(1, sizeof(PsionicL3Store));
    if (!st) {
        if (err && err_cap > 0) snprintf(err, err_cap, "l3_open: out of memory");
        return -1;
    }
    l3_mutex_init(&st->mu);

    int is_uri = (strncmp(cfg->cache_dir, "gs://", 5) == 0 ||
                  strncmp(cfg->cache_dir, "http://", 7) == 0 ||
                  strncmp(cfg->cache_dir, "https://", 8) == 0) ? 1 : 0;
    st->is_remote_uri      = is_uri;
    st->zdr_mode           = cfg->zdr_mode ? 1 : 0;
    st->encrypt_disk_cache = cfg->encrypt_disk_cache ? 1 : 0;
    st->cache_ttl_sec      = cfg->cache_ttl_sec;
    st->remote_ops         = cfg->remote_ops;
    st->next_seq_order     = 1;

    int is_cloud = (cfg->is_cloud_ephemeral || is_uri) ? 1 : 0;
    st->max_bytes       = l3_effective_max_bytes(cfg->requested_max_gib, cfg->is_pylon != 0);
    st->daily_cap_bytes = l3_effective_daily_write_cap(cfg->requested_write_gib_day, is_cloud != 0);

    if (is_uri) {
        snprintf(st->remote_uri, sizeof(st->remote_uri), "%s", cfg->cache_dir);
        if (cfg->local_stage_dir && cfg->local_stage_dir[0]) {
            snprintf(st->root_dir, sizeof(st->root_dir), "%s", cfg->local_stage_dir);
        } else {
            snprintf(st->root_dir, sizeof(st->root_dir), "/tmp/psionic-l3-stage-%d", l3_getuid_int());
        }
    } else {
        snprintf(st->root_dir, sizeof(st->root_dir), "%s", cfg->cache_dir);
    }

    size_t rlen = strlen(st->root_dir);
    while (rlen > 1 && st->root_dir[rlen - 1] == '/') {
        st->root_dir[--rlen] = '\0';
    }
    snprintf(st->blocks_dir,   sizeof(st->blocks_dir),   "%s/blocks",      st->root_dir);
    snprintf(st->sidecars_dir, sizeof(st->sidecars_dir), "%s/sidecars",    st->root_dir);
    snprintf(st->ring_path,    sizeof(st->ring_path),    "%s/l3-ring.hdr", st->root_dir);

    if (!st->zdr_mode) {
        if (psionic_mkdir_0700_recursive(st->root_dir) != 0 ||
            psionic_mkdir_0700_recursive(st->blocks_dir) != 0 ||
            psionic_mkdir_0700_recursive(st->sidecars_dir) != 0) {
            if (err && err_cap > 0) snprintf(err, err_cap, "l3_open: failed to create 0700 dirs under %s", st->root_dir);
            l3_mutex_destroy(&st->mu);
            free(st);
            return -1;
        }
        l3_load_ring_locked(st);
        l3_scan_existing_locked(st);
    } else {
        for (int i = 0; i < L3_RING_SLOTS; i++) {
            st->ring_hours[i] = -1;
            st->ring_bytes[i] = 0;
        }
    }

    *out_store = st;
    return 0;
}

void psionic_l3_close(PsionicL3Store *store) {
    if (!store) return;
    l3_mutex_lock(&store->mu);
    for (int i = 0; i < L3_MAX_SIDECARS_IDX; i++) {
        if (store->sidecars[i].valid) {
            l3_free_sidecar_entry(&store->sidecars[i]);
        }
    }
    l3_mutex_unlock(&store->mu);
    l3_mutex_destroy(&store->mu);
    psionic_secure_zero(store, sizeof(*store));
    free(store);
}

int64_t psionic_l3_max_bytes(const PsionicL3Store *store) {
    return store ? store->max_bytes : 0;
}

int64_t psionic_l3_daily_write_cap_bytes(const PsionicL3Store *store) {
    return store ? store->daily_cap_bytes : 0;
}

int64_t psionic_l3_rolling_24h_bytes(PsionicL3Store *store, int64_t now_epoch_sec) {
    if (!store) return 0;
    l3_mutex_lock(&store->mu);
    int64_t now_s = l3_effective_now_sec(now_epoch_sec);
    coax_rv_s64 c_h = { store->ring_hours, L3_RING_SLOTS };
    coax_rv_s64 c_b = { store->ring_bytes, L3_RING_SLOTS };
    int64_t val = l3_ring_rolling_bytes(c_h, c_b, now_s);
    l3_mutex_unlock(&store->mu);
    return (val >= 0) ? val : 0;
}

void psionic_l3_get_stats(const PsionicL3Store *store, PsionicL3Stats *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!store) return;
    l3_mutex_lock((l3_mutex_t *)&store->mu);
    *out_stats = store->stats;
    l3_mutex_unlock((l3_mutex_t *)&store->mu);
}

/* Stream scatter-gather spans directly to `.l3b` (plaintext or PSQ4ENC2 v2) with zero L2 DRAM copy. */
static int l3_write_block_spans(const char *dst_path,
                                const uint8_t block_id[32],
                                uint64_t quant_profile,
                                const PsionicL3ConstSpan *spans,
                                size_t n_spans,
                                size_t payload_bytes,
                                int encrypt,
                                const uint8_t tenant_key32[32],
                                uint64_t salt_id,
                                int64_t *out_disk_bytes) {
    uint8_t bhdr[L3_BLK_HDR_BYTES];
    memcpy(bhdr, L3_BLK_MAGIC, 8);
    l3_put_u32_le(bhdr + 8,  1u);
    l3_put_u32_le(bhdr + 12, (uint32_t)n_spans);
    l3_put_u64_le(bhdr + 16, (uint64_t)payload_bytes);
    l3_put_u64_le(bhdr + 24, quant_profile);
    memcpy(bhdr + 32, block_id, 32);

    char tmp_path[1536];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", dst_path, (int)getpid());
    FILE *fp = psionic_fopen_0600_write(tmp_path);
    if (!fp) return -1;

    int ok = 1;
    uint64_t plain_total = (uint64_t)L3_BLK_HDR_BYTES + (uint64_t)payload_bytes;
    int64_t disk_written = 0;

    if (!encrypt) {
        if (fwrite(bhdr, 1, sizeof(bhdr), fp) != sizeof(bhdr)) ok = 0;
        for (size_t s = 0; ok && s < n_spans; s++) {
            if (spans[s].bytes == 0) continue;
            if (!spans[s].ptr || fwrite(spans[s].ptr, 1, spans[s].bytes, fp) != spans[s].bytes) {
                ok = 0;
                break;
            }
        }
        disk_written = (int64_t)plain_total;
    } else {
        if (!tenant_key32) ok = 0;
        uint8_t base_nonce[24];
        uint8_t hdr80[PSIONIC_ENC_V2_HDR_BYTES];
        if (ok && psionic_csprng_bytes(base_nonce, sizeof(base_nonce)) != 0) ok = 0;
        coax_rv_u8 c_tk = { tenant_key32, 32 };
        coax_rv_u8 c_bn = { base_nonce, 24 };
        coax_v_u8  c_hd = { hdr80, (int64_t)sizeof(hdr80) };
        if (ok && !cs_seal_header(c_tk, c_bn, plain_total, salt_id, c_hd)) ok = 0;
        if (ok && fwrite(hdr80, 1, sizeof(hdr80), fp) != sizeof(hdr80)) ok = 0;

        uint64_t n_chunks = cs_chunk_count_for(plain_total);
        uint8_t  pchunk[PSIONIC_ENC_V2_CHUNK_MAX];
        uint8_t  bchunk[PSIONIC_ENC_V2_CHUNK_MAX + PSIONIC_ENC_V2_TAG_BYTES];
        size_t   fill = 0;
        uint64_t ci   = 0;

        /* Feed 64-byte block header followed by each L1 span directly into 4096-byte AEAD frames. */
        size_t total_seg = 1u + n_spans;
        for (size_t seg = 0; ok && seg < total_seg; seg++) {
            const uint8_t *src = (seg == 0) ? bhdr : (const uint8_t *)spans[seg - 1u].ptr;
            size_t rem = (seg == 0) ? sizeof(bhdr) : spans[seg - 1u].bytes;
            if (rem > 0 && !src) { ok = 0; break; }
            size_t off = 0;
            while (rem > 0) {
                size_t take = PSIONIC_ENC_V2_CHUNK_MAX - fill;
                if (take > rem) take = rem;
                memcpy(pchunk + fill, src + off, take);
                fill += take;
                off  += take;
                rem  -= take;
                if (fill == PSIONIC_ENC_V2_CHUNK_MAX) {
                    size_t blen = fill + PSIONIC_ENC_V2_TAG_BYTES;
                    coax_rv_u8 c_pl = { pchunk, (int64_t)fill };
                    coax_v_u8  c_bx = { bchunk, (int64_t)blen };
                    if (!cs_seal_chunk(c_tk, c_bn, plain_total, n_chunks, ci, c_pl, c_bx) ||
                        fwrite(bchunk, 1, blen, fp) != blen) {
                        ok = 0;
                        break;
                    }
                    ci++;
                    fill = 0;
                }
            }
        }
        if (ok && fill > 0) {
            size_t blen = fill + PSIONIC_ENC_V2_TAG_BYTES;
            coax_rv_u8 c_pl = { pchunk, (int64_t)fill };
            coax_v_u8  c_bx = { bchunk, (int64_t)blen };
            if (!cs_seal_chunk(c_tk, c_bn, plain_total, n_chunks, ci, c_pl, c_bx) ||
                fwrite(bchunk, 1, blen, fp) != blen) {
                ok = 0;
            }
            ci++;
        }
        if (ok && ci != n_chunks) ok = 0;
        disk_written = (int64_t)(PSIONIC_ENC_V2_HDR_BYTES + plain_total + n_chunks * PSIONIC_ENC_V2_TAG_BYTES);
        psionic_secure_zero(pchunk, sizeof(pchunk));
        psionic_secure_zero(bchunk, sizeof(bchunk));
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        psionic_secure_zero(hdr80, sizeof(hdr80));
    }

    if (fflush(fp) != 0) ok = 0;
    int fd = fileno(fp);
    if (fd >= 0) (void)l3_fsync_fd(fd);
    if (fclose(fp) != 0) ok = 0;
    if (!ok) {
        psionic_wipe_and_unlink(tmp_path);
        return -1;
    }
#ifdef _WIN32
    (void)remove(dst_path);
#endif
    if (rename(tmp_path, dst_path) != 0) {
        psionic_wipe_and_unlink(tmp_path);
        return -1;
    }
#ifndef _WIN32
    (void)chmod(dst_path, 0600);
#endif
    if (out_disk_bytes) *out_disk_bytes = disk_written;
    return 0;
}

static void l3_zero_mut_spans(PsionicL3MutSpan *spans, size_t n_spans) {
    for (size_t i = 0; i < n_spans; i++) {
        if (spans[i].ptr && spans[i].bytes > 0) {
            psionic_secure_zero(spans[i].ptr, spans[i].bytes);
        }
    }
}

static ssize_t l3_pread_full(int fd, void *dst, size_t len, off_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0;
    while (done < len) {
        ssize_t r = l3_os_pread(fd, p + done, len - done, off + (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        done += (size_t)r;
    }
    return (ssize_t)done;
}

/* Stream `.l3b` directly into L1 unified GPU spans (`cap[1] = 0`) via `pread` or 4KB AEAD chunks. */
static int l3_read_block_into_spans(const char *path,
                                    const uint8_t expected_id[32],
                                    uint64_t expected_quant,
                                    int encrypt,
                                    const uint8_t tenant_key32[32],
                                    uint64_t expected_salt_id,
                                    PsionicL3MutSpan *spans,
                                    size_t n_spans,
                                    int block_idx,
                                    PsionicLayerDoneCounter *io_fence,
                                    uint64_t *out_bytes_read) {
    int fence_nl = io_fence ? psionic_layer_done_n_layers(io_fence) : 0;
    size_t want_payload = 0;
    for (size_t s = 0; s < n_spans; s++) {
        if (spans[s].bytes > 0 && !spans[s].ptr) return -1;
        want_payload += spans[s].bytes;
    }
    uint64_t want_plain = (uint64_t)L3_BLK_HDR_BYTES + (uint64_t)want_payload;

    int fd = open(path, O_RDONLY
#ifdef O_CLOEXEC
                  | O_CLOEXEC
#endif
    );
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return -1;
    }

    if (!encrypt) {
        if ((uint64_t)st.st_size != want_plain) {
            close(fd);
            return -1;
        }
        uint8_t bhdr[L3_BLK_HDR_BYTES];
        if (l3_pread_full(fd, bhdr, sizeof(bhdr), 0) != (ssize_t)sizeof(bhdr)) {
            close(fd);
            return -1;
        }
        if (memcmp(bhdr, L3_BLK_MAGIC, 8) != 0 ||
            l3_get_u32_le(bhdr + 8) != 1u ||
            l3_get_u64_le(bhdr + 16) != (uint64_t)want_payload ||
            l3_get_u64_le(bhdr + 24) != expected_quant ||
            memcmp(bhdr + 32, expected_id, 32) != 0) {
            close(fd);
            return -1;
        }
        off_t cur = (off_t)L3_BLK_HDR_BYTES;
        for (size_t s = 0; s < n_spans; s++) {
            if (spans[s].bytes > 0) {
                if (spans[s].bytes >= 65536u) {
                    psionic_prefault_host_pages(spans[s].ptr, spans[s].bytes);
                }
                if (l3_pread_full(fd, spans[s].ptr, spans[s].bytes, cur) != (ssize_t)spans[s].bytes) {
                    l3_zero_mut_spans(spans, n_spans);
                    close(fd);
                    return -1;
                }
                cur += (off_t)spans[s].bytes;
            }
            if (io_fence && (int)s < fence_nl) {
                if (psionic_layer_done_complete_block(io_fence, (int)s, block_idx) != 0) {
                    l3_zero_mut_spans(spans, n_spans);
                    close(fd);
                    return -1;
                }
            }
        }
        if (io_fence) {
            for (int rem_l = (int)n_spans; rem_l < fence_nl; rem_l++) {
                if (psionic_layer_done_complete_block(io_fence, rem_l, block_idx) != 0) {
                    l3_zero_mut_spans(spans, n_spans);
                    close(fd);
                    return -1;
                }
            }
        }
        close(fd);
        if (out_bytes_read) *out_bytes_read = (uint64_t)st.st_size;
        return 0;
    }

    if (!tenant_key32 || (uint64_t)st.st_size <= PSIONIC_ENC_V2_HDR_BYTES) {
        close(fd);
        return -1;
    }
    uint8_t hdr80[PSIONIC_ENC_V2_HDR_BYTES];
    if (l3_pread_full(fd, hdr80, sizeof(hdr80), 0) != (ssize_t)sizeof(hdr80)) {
        close(fd);
        return -1;
    }
    uint64_t meta[2] = { 0, 0 };
    uint8_t base_nonce[24];
    coax_rv_u8 c_tk = { tenant_key32, 32 };
    coax_rv_u8 c_hd = { hdr80, (int64_t)sizeof(hdr80) };
    coax_v_u64 c_mt = { meta, 2 };
    coax_v_u8  c_bn = { base_nonce, 24 };
    if (!cs_open_header(c_tk, expected_salt_id, c_hd, c_mt, c_bn)) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        close(fd);
        return -1;
    }
    uint64_t plain_bytes = meta[0];
    uint64_t n_chunks    = meta[1];
    uint64_t expected_fsz = (uint64_t)PSIONIC_ENC_V2_HDR_BYTES + plain_bytes +
                            n_chunks * (uint64_t)PSIONIC_ENC_V2_TAG_BYTES;
    if (plain_bytes != want_plain || expected_fsz != (uint64_t)st.st_size) {
        psionic_secure_zero(base_nonce, sizeof(base_nonce));
        close(fd);
        return -1;
    }

    coax_rv_u8 c_bn_ro = { base_nonce, 24 };
    for (size_t s = 0; s < n_spans; s++) {
        if (spans[s].bytes >= 65536u && spans[s].ptr) {
            psionic_prefault_host_pages(spans[s].ptr, spans[s].bytes);
        }
    }
    uint8_t bchunk[PSIONIC_ENC_V2_CHUNK_MAX + PSIONIC_ENC_V2_TAG_BYTES];
    uint8_t pchunk[PSIONIC_ENC_V2_CHUNK_MAX];
    uint8_t bhdr[L3_BLK_HDR_BYTES];
    size_t  bhdr_fill = 0;
    size_t  span_idx  = 0;
    size_t  span_off  = 0;
    off_t   fcur      = (off_t)PSIONIC_ENC_V2_HDR_BYTES;
    int     ok        = 1;

    for (uint64_t ci = 0; ci < n_chunks; ci++) {
        uint64_t poff = ci * PSIONIC_ENC_V2_CHUNK_MAX;
        uint64_t prem = plain_bytes - poff;
        size_t   clen = (size_t)((prem > PSIONIC_ENC_V2_CHUNK_MAX) ? PSIONIC_ENC_V2_CHUNK_MAX : prem);
        size_t   blen = clen + PSIONIC_ENC_V2_TAG_BYTES;
        if (l3_pread_full(fd, bchunk, blen, fcur) != (ssize_t)blen) {
            ok = 0;
            break;
        }
        fcur += (off_t)blen;
        coax_rv_u8 c_bx = { bchunk, (int64_t)blen };
        coax_v_u8  c_pl = { pchunk, (int64_t)clen };
        if (!cs_open_chunk(c_tk, c_bn_ro, plain_bytes, n_chunks, ci, c_bx, c_pl)) {
            ok = 0;
            break;
        }

        size_t coff = 0;
        if (bhdr_fill < L3_BLK_HDR_BYTES) {
            size_t need = L3_BLK_HDR_BYTES - bhdr_fill;
            size_t take = (clen < need) ? clen : need;
            memcpy(bhdr + bhdr_fill, pchunk, take);
            bhdr_fill += take;
            coff += take;
            if (bhdr_fill == L3_BLK_HDR_BYTES) {
                if (memcmp(bhdr, L3_BLK_MAGIC, 8) != 0 ||
                    l3_get_u32_le(bhdr + 8) != 1u ||
                    l3_get_u64_le(bhdr + 16) != (uint64_t)want_payload ||
                    l3_get_u64_le(bhdr + 24) != expected_quant ||
                    memcmp(bhdr + 32, expected_id, 32) != 0) {
                    ok = 0;
                    break;
                }
            }
        }
        while (coff < clen) {
            while (span_idx < n_spans && span_off == spans[span_idx].bytes) {
                if (io_fence && (int)span_idx < fence_nl) {
                    if (psionic_layer_done_complete_block(io_fence, (int)span_idx, block_idx) != 0) {
                        ok = 0;
                        break;
                    }
                }
                span_idx++;
                span_off = 0;
            }
            if (!ok) break;
            if (span_idx >= n_spans) { ok = 0; break; }
            size_t rem_span = spans[span_idx].bytes - span_off;
            size_t rem_chk  = clen - coff;
            size_t take     = (rem_chk < rem_span) ? rem_chk : rem_span;
            memcpy((uint8_t *)spans[span_idx].ptr + span_off, pchunk + coff, take);
            span_off += take;
            coff     += take;
            if (span_off == spans[span_idx].bytes) {
                if (io_fence && (int)span_idx < fence_nl) {
                    if (psionic_layer_done_complete_block(io_fence, (int)span_idx, block_idx) != 0) {
                        ok = 0;
                        break;
                    }
                }
                span_idx++;
                span_off = 0;
            }
        }
        if (!ok) break;
    }

    if (ok) {
        while (span_idx < n_spans && spans[span_idx].bytes == 0) {
            if (io_fence && (int)span_idx < fence_nl) {
                if (psionic_layer_done_complete_block(io_fence, (int)span_idx, block_idx) != 0) {
                    ok = 0;
                    break;
                }
            }
            span_idx++;
        }
        if (ok && io_fence) {
            for (int rem_l = (int)n_spans; rem_l < fence_nl; rem_l++) {
                if (psionic_layer_done_complete_block(io_fence, rem_l, block_idx) != 0) {
                    ok = 0;
                    break;
                }
            }
        }
    }

    psionic_secure_zero(bchunk, sizeof(bchunk));
    psionic_secure_zero(pchunk, sizeof(pchunk));
    psionic_secure_zero(base_nonce, sizeof(base_nonce));
    close(fd);

    if (!ok) {
        l3_zero_mut_spans(spans, n_spans);
        return -1;
    }
    if (out_bytes_read) *out_bytes_read = (uint64_t)st.st_size;
    return 0;
}

static int l3_common_prefix_tokens(const int32_t *a, int na, const int32_t *b, int nb) {
    int lim = (na < nb) ? na : nb;
    int i = 0;
    while (i < lim && a[i] == b[i]) i++;
    return i;
}

/* Derive or inherit a conversation tag so Turn 1 -> Turn 2 -> Turn 3 -> ... in the same
   conversation share one `conv_tag` and #authority `l3_pick_sidecar_prune` retains the
   system checkpoint + 2 most recent turns per conversation while isolating distinct chats. */
static uint64_t l3_resolve_conv_tag_locked(const PsionicL3Store *store,
                                           const uint8_t model_sha32[32],
                                           uint64_t quant_profile,
                                           uint64_t tenant_salt_id,
                                           const int32_t *tokens,
                                           int n_tokens) {
    int best_turn = -1;
    int best_sys_len = 0;
    for (int i = 0; i < L3_MAX_SIDECARS_IDX; i++) {
        const L3SidecarEntry *e = &store->sidecars[i];
        if (!e->valid || !e->parsed) continue;
        if (e->salt_id != tenant_salt_id || e->quant_profile != quant_profile) continue;
        if (memcmp(e->model_sha32, model_sha32, 32) != 0) continue;
        if (e->n_tokens <= n_tokens && l3_common_prefix_tokens(e->tokens, e->n_tokens, tokens, n_tokens) == e->n_tokens) {
            if (e->is_system) {
                if (e->n_tokens > best_sys_len) best_sys_len = e->n_tokens;
            } else {
                if (best_turn < 0 || e->n_tokens > store->sidecars[best_turn].n_tokens) {
                    best_turn = i;
                }
            }
        }
    }
    if (best_turn >= 0) {
        return store->sidecars[best_turn].conv_tag;
    }
    int anchor = best_sys_len + 512;
    if (anchor < PSIONIC_L3_BLOCK_TOKENS) anchor = PSIONIC_L3_BLOCK_TOKENS;
    if (anchor > n_tokens) anchor = n_tokens;
    uint8_t zero_prev[32];
    uint8_t dig[32];
    memset(zero_prev, 0, sizeof(zero_prev));
    coax_rv_u8  c_ms = { model_sha32, 32 };
    coax_rv_u8  c_pv = { zero_prev, 32 };
    coax_rv_s32 c_tk = { tokens, (int64_t)anchor };
    coax_v_u8   c_dg = { dig, 32 };
    if (!l3_hash_span(c_ms, quant_profile, tenant_salt_id, c_pv, c_tk, c_dg)) {
        return 1ULL;
    }
    uint64_t tag = l3_get_u64_le(dig);
    return (tag == 0ULL) ? 1ULL : tag;
}

static int l3_all_sidecar_blocks_present_locked(PsionicL3Store *store, const L3SidecarEntry *e) {
    for (int k = 0; k < e->n_blocks; k++) {
        const uint8_t *bid = e->block_ids + (size_t)k * 32u;
        if (l3_find_block_slot(store, bid) < 0) return 0;
    }
    return 1;
}

typedef struct {
    PsionicL3RemoteOps ops;
    const char        *blocks_dir;
    const uint8_t     *block_ids;
    const int         *missing_indices;
    int                n_missing;
    int                tid;
    int                n_threads;
    size_t            *out_lens;
    int                err;
} L3RemoteStageWorker;

static void *l3_remote_stage_worker_main(void *varg) {
    L3RemoteStageWorker *w = (L3RemoteStageWorker *)varg;
    for (int m = w->tid; m < w->n_missing; m += w->n_threads) {
        int j = w->missing_indices[m];
        const uint8_t *bid = w->block_ids + (size_t)j * 32u;
        char jhex[65];
        l3_bytes_to_hex(bid, 32, jhex);
        char rel_blk[160];
        snprintf(rel_blk, sizeof(rel_blk), "blocks/%s.l3b", jhex);
        uint8_t *bbuf = NULL;
        size_t blen = 0;
        if (w->ops.fetch_alloc(w->ops.ctx, rel_blk, &bbuf, &blen) != 0 || !bbuf || blen == 0) {
            free(bbuf);
            w->err = 1;
            return NULL;
        }
        char local_blk[1400];
        snprintf(local_blk, sizeof(local_blk), "%s/%s.l3b", w->blocks_dir, jhex);
        FILE *bfp = psionic_fopen_0600_write(local_blk);
        if (!bfp || fwrite(bbuf, 1, blen, bfp) != blen) {
            if (bfp) fclose(bfp);
            free(bbuf);
            w->err = 1;
            return NULL;
        }
        fclose(bfp);
        free(bbuf);
        w->out_lens[m] = blen;
    }
    return NULL;
}

/* On a remote GCS/HTTP store when local tmpfs does not yet have blocks/sidecars cached,
   probe deterministic block-boundary sidecar `sidecars/blk_<hex(block_id[k])>.l3s` and its
   constituent `blocks/<hex(block_id[j])>.l3b` objects in parallel via `remote_ops.fetch_alloc`. */
static void l3_try_stage_remote_prefix_locked(PsionicL3Store *store,
                                              const uint8_t model_sha32[32],
                                              uint64_t quant_profile,
                                              uint64_t tenant_salt_id,
                                              const uint8_t tenant_enc_key32[32],
                                              const int32_t *req_tokens,
                                              int req_n_tokens) {
    if (!store->remote_ops.fetch_alloc || store->zdr_mode) return;
    int max_blk = (int)l3_block_count(req_n_tokens);
    if (max_blk <= 0) return;
    if (max_blk > PSIONIC_L3_MAX_CHAIN_BLOCKS) max_blk = PSIONIC_L3_MAX_CHAIN_BLOCKS;

    uint8_t chain_ids[PSIONIC_L3_MAX_CHAIN_BLOCKS * 32];
    if (psionic_l3_compute_chain_ids(model_sha32, quant_profile, tenant_salt_id, req_tokens, max_blk, chain_ids) != 0) {
        return;
    }

    /* Check if we already have a local sidecar covering `max_blk * 2048` tokens */
    for (int i = 0; i < L3_MAX_SIDECARS_IDX; i++) {
        const L3SidecarEntry *e = &store->sidecars[i];
        if (!e->valid || !e->parsed) continue;
        if (e->salt_id == tenant_salt_id && e->quant_profile == quant_profile &&
            memcmp(e->model_sha32, model_sha32, 32) == 0 &&
            e->n_tokens >= max_blk * PSIONIC_L3_BLOCK_TOKENS &&
            l3_common_prefix_tokens(e->tokens, e->n_tokens, req_tokens, req_n_tokens) >= max_blk * PSIONIC_L3_BLOCK_TOKENS &&
            l3_all_sidecar_blocks_present_locked(store, e)) {
            return;
        }
    }

    for (int k = max_blk - 1; k >= 0; k--) {
        char bhex[65];
        l3_bytes_to_hex(chain_ids + (size_t)k * 32u, 32, bhex);
        char rel_sid[160];
        snprintf(rel_sid, sizeof(rel_sid), "sidecars/blk_%s.l3s", bhex);
        uint8_t *sbuf = NULL;
        size_t slen = 0;
        if (store->remote_ops.fetch_alloc(store->remote_ops.ctx, rel_sid, &sbuf, &slen) != 0 || !sbuf || slen == 0) {
            free(sbuf);
            continue;
        }
        char local_fname[160];
        snprintf(local_fname, sizeof(local_fname), "remote_%s.l3s", bhex);
        char local_sid[1400];
        snprintf(local_sid, sizeof(local_sid), "%s/%s", store->sidecars_dir, local_fname);
        FILE *fp = psionic_fopen_0600_write(local_sid);
        if (!fp || fwrite(sbuf, 1, slen, fp) != slen) {
            if (fp) fclose(fp);
            free(sbuf);
            continue;
        }
        fclose(fp);
        free(sbuf);

        int sslot = l3_alloc_sidecar_slot(store);
        if (sslot < 0) break;
        L3SidecarEntry *se = &store->sidecars[sslot];
        memset(se, 0, sizeof(*se));
        se->valid      = 1;
        snprintf(se->filename, sizeof(se->filename), "%s", local_fname);
        se->disk_bytes = (int64_t)slen;
        se->seq_order  = ++store->next_seq_order;
        if (store->encrypt_disk_cache) {
            l3_ensure_tenant_sidecars_parsed_locked(store, tenant_salt_id, tenant_enc_key32);
        } else {
            if (l3_parse_plaintext_sidecar_file(local_sid, se) != 0) {
                l3_free_sidecar_entry(se);
                (void)unlink(local_sid);
                continue;
            }
        }
        if (!se->parsed) {
            l3_free_sidecar_entry(se);
            (void)unlink(local_sid);
            continue;
        }

        /* Stage any missing `.l3b` blocks `0..k` concurrently into local stage dir */
        int missing_idx[PSIONIC_L3_MAX_CHAIN_BLOCKS];
        size_t out_lens[PSIONIC_L3_MAX_CHAIN_BLOCKS];
        int n_missing = 0;
        for (int j = 0; j < se->n_blocks && j < PSIONIC_L3_MAX_CHAIN_BLOCKS; j++) {
            const uint8_t *bid = se->block_ids + (size_t)j * 32u;
            if (l3_find_block_slot(store, bid) >= 0) continue;
            out_lens[n_missing] = 0;
            missing_idx[n_missing++] = j;
        }

        int all_ok = 1;
        if (n_missing > 0) {
#ifndef _WIN32
            int nth = (n_missing > 8) ? 8 : n_missing;
            L3RemoteStageWorker jobs[8];
            pthread_t ths[8];
            for (int t = 0; t < nth; t++) {
                jobs[t].ops             = store->remote_ops;
                jobs[t].blocks_dir      = store->blocks_dir;
                jobs[t].block_ids       = se->block_ids;
                jobs[t].missing_indices = missing_idx;
                jobs[t].n_missing       = n_missing;
                jobs[t].tid             = t;
                jobs[t].n_threads       = nth;
                jobs[t].out_lens        = out_lens;
                jobs[t].err             = 0;
                if (t > 0) {
                    if (pthread_create(&ths[t], NULL, l3_remote_stage_worker_main, &jobs[t]) != 0) {
                        for (int p = 1; p < t; p++) (void)pthread_join(ths[p], NULL);
                        nth = 1;
                        jobs[0].n_threads = 1;
                        break;
                    }
                }
            }
            (void)l3_remote_stage_worker_main(&jobs[0]);
            if (jobs[0].err) all_ok = 0;
            for (int t = 1; t < nth; t++) {
                (void)pthread_join(ths[t], NULL);
                if (jobs[t].err) all_ok = 0;
            }
#else
            L3RemoteStageWorker single;
            single.ops             = store->remote_ops;
            single.blocks_dir      = store->blocks_dir;
            single.block_ids       = se->block_ids;
            single.missing_indices = missing_idx;
            single.n_missing       = n_missing;
            single.tid             = 0;
            single.n_threads       = 1;
            single.out_lens        = out_lens;
            single.err             = 0;
            (void)l3_remote_stage_worker_main(&single);
            if (single.err) all_ok = 0;
#endif
        }

        if (all_ok) {
            int64_t ts_ms = l3_now_ms();
            for (int m = 0; m < n_missing; m++) {
                int j = missing_idx[m];
                const uint8_t *bid = se->block_ids + (size_t)j * 32u;
                int bslot = l3_alloc_block_slot(store);
                if (bslot >= 0) {
                    store->blocks[bslot].valid = 1;
                    memcpy(store->blocks[bslot].id, bid, 32);
                    l3_bytes_to_hex(bid, 32, store->blocks[bslot].hex);
                    store->blocks[bslot].disk_bytes = (int64_t)out_lens[m];
                    store->blocks[bslot].last_used_ms = ts_ms;
                    store->current_block_bytes += (int64_t)out_lens[m];
                }
            }
            break;
        }
    }
}

int psionic_l3_query_committed_prefix(PsionicL3Store *store,
                                      const uint8_t model_sha32[32],
                                      uint64_t quant_profile,
                                      uint64_t tenant_salt_id,
                                      const uint8_t tenant_enc_key32[32],
                                      const int32_t *tokens,
                                      int n_tokens,
                                      int *out_has_sys_prefix) {
    if (out_has_sys_prefix) *out_has_sys_prefix = 0;
    if (!store || store->zdr_mode || !model_sha32 || !tokens || n_tokens <= 0) return 0;

    l3_mutex_lock(&store->mu);
    l3_ensure_tenant_sidecars_parsed_locked(store, tenant_salt_id, tenant_enc_key32);

    int best_committed = 0;
    int has_sys = 0;
    for (int i = 0; i < L3_MAX_SIDECARS_IDX; i++) {
        const L3SidecarEntry *e = &store->sidecars[i];
        if (!e->valid || !e->parsed) continue;
        if (e->salt_id != tenant_salt_id || e->quant_profile != quant_profile) continue;
        if (memcmp(e->model_sha32, model_sha32, 32) != 0) continue;
        if (!l3_all_sidecar_blocks_present_locked(store, e)) continue;
        if (e->n_tokens <= n_tokens && l3_common_prefix_tokens(e->tokens, e->n_tokens, tokens, n_tokens) == e->n_tokens) {
            if (e->is_system) has_sys = 1;
            if (e->n_tokens > best_committed) best_committed = e->n_tokens;
        }
    }
    l3_mutex_unlock(&store->mu);
    if (out_has_sys_prefix) *out_has_sys_prefix = has_sys;
    return best_committed;
}

static void l3_evict_lru_blocks_locked(PsionicL3Store *store,
                                       int64_t need_bytes,
                                       const uint8_t *pinned_ids,
                                       int n_pinned) {
    while (store->current_block_bytes + need_bytes > store->max_bytes) {
        bool    v_arr[L3_MAX_BLOCKS_IDX];
        bool    p_arr[L3_MAX_BLOCKS_IDX];
        int64_t s_arr[L3_MAX_BLOCKS_IDX];
        int64_t u_arr[L3_MAX_BLOCKS_IDX];
        for (int i = 0; i < L3_MAX_BLOCKS_IDX; i++) {
            v_arr[i] = (store->blocks[i].valid != 0);
            p_arr[i] = (v_arr[i] && store->blocks[i].pin_refs > 0);
            if (v_arr[i] && !p_arr[i] && pinned_ids) {
                for (int p = 0; p < n_pinned; p++) {
                    if (memcmp(store->blocks[i].id, pinned_ids + (size_t)p * 32u, 32) == 0) {
                        p_arr[i] = true;
                        break;
                    }
                }
            }
            s_arr[i] = v_arr[i] ? store->blocks[i].disk_bytes : 0;
            u_arr[i] = v_arr[i] ? store->blocks[i].last_used_ms : 0;
        }
        coax_rv_bool c_v = { v_arr, L3_MAX_BLOCKS_IDX };
        coax_rv_bool c_p = { p_arr, L3_MAX_BLOCKS_IDX };
        coax_rv_s64  c_s = { s_arr, L3_MAX_BLOCKS_IDX };
        coax_rv_s64  c_u = { u_arr, L3_MAX_BLOCKS_IDX };
        int64_t vic = l3_pick_lru_victim(c_v, c_p, c_s, c_u, store->current_block_bytes, need_bytes, store->max_bytes);
        if (vic < 0 || vic >= L3_MAX_BLOCKS_IDX) break;

        char bpath[1400];
        snprintf(bpath, sizeof(bpath), "%s/%s.l3b", store->blocks_dir, store->blocks[vic].hex);
        psionic_wipe_and_unlink(bpath);
        store->current_block_bytes -= store->blocks[vic].disk_bytes;
        if (store->current_block_bytes < 0) store->current_block_bytes = 0;
        memset(&store->blocks[vic], 0, sizeof(store->blocks[vic]));
        store->stats.lru_evictions++;
    }
}

static void l3_prune_conversation_sidecars_locked(PsionicL3Store *store,
                                                  uint64_t conv_tag,
                                                  uint64_t salt_id) {
    for (;;) {
        bool     v_arr[L3_MAX_SIDECARS_IDX];
        bool     sys_arr[L3_MAX_SIDECARS_IDX];
        uint64_t ct_arr[L3_MAX_SIDECARS_IDX];
        uint64_t sl_arr[L3_MAX_SIDECARS_IDX];
        int64_t  sq_arr[L3_MAX_SIDECARS_IDX];
        for (int i = 0; i < L3_MAX_SIDECARS_IDX; i++) {
            const L3SidecarEntry *e = &store->sidecars[i];
            v_arr[i]   = (e->valid && e->parsed);
            sys_arr[i] = v_arr[i] ? (e->is_system != 0) : false;
            ct_arr[i]  = v_arr[i] ? e->conv_tag : 0ULL;
            sl_arr[i]  = v_arr[i] ? e->salt_id : 0ULL;
            sq_arr[i]  = v_arr[i] ? e->seq_order : 0LL;
        }
        coax_rv_bool c_v  = { v_arr,   L3_MAX_SIDECARS_IDX };
        coax_rv_bool c_sy = { sys_arr, L3_MAX_SIDECARS_IDX };
        coax_rv_u64  c_ct = { ct_arr,  L3_MAX_SIDECARS_IDX };
        coax_rv_u64  c_sl = { sl_arr,  L3_MAX_SIDECARS_IDX };
        coax_rv_s64  c_sq = { sq_arr,  L3_MAX_SIDECARS_IDX };
        int64_t vic = l3_pick_sidecar_prune(c_v, c_sy, c_ct, c_sl, c_sq, conv_tag, salt_id);
        if (vic < 0 || vic >= L3_MAX_SIDECARS_IDX) break;

        char spath[1400];
        snprintf(spath, sizeof(spath), "%s/%s", store->sidecars_dir, store->sidecars[vic].filename);
        psionic_wipe_and_unlink(spath);
        l3_free_sidecar_entry(&store->sidecars[vic]);
        store->stats.sidecars_pruned++;
    }
}

int psionic_l3_commit(PsionicL3Store *store,
                      const uint8_t model_sha32[32],
                      uint64_t quant_profile,
                      uint64_t tenant_salt_id,
                      const uint8_t tenant_enc_key32[32],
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
                      size_t n_sidecar_spans) {
    if (!store) return PSIONIC_L3_REFUSE_SHAPE;
    if (!model_sha32 || (!tokens && n_tokens > 0)) return PSIONIC_L3_REFUSE_SHAPE;
    if (store->encrypt_disk_cache && !tenant_enc_key32 && !store->zdr_mode && cache_prompt) {
        return PSIONIC_L3_ERR_IO;
    }

    l3_mutex_lock(&store->mu);
    int64_t now_s  = l3_effective_now_sec(io_now_epoch_sec);
    int64_t now_ms = l3_now_ms();
    l3_ensure_tenant_sidecars_parsed_locked(store, tenant_salt_id, tenant_enc_key32);

    /* Fast-path check for ZDR / cache_prompt / stride BEFORE touching block gather callbacks */
    coax_rv_s64 c_rh = { store->ring_hours, L3_RING_SLOTS };
    coax_rv_s64 c_rb = { store->ring_bytes, L3_RING_SLOTS };
    int64_t rolling_24h = l3_ring_rolling_bytes(c_rh, c_rb, now_s);
    if (rolling_24h < 0) rolling_24h = 0;

    /* Check if identical system prefix or identical checkpoint already exists on L3 */
    int sys_already_saved = 0;
    for (int i = 0; i < L3_MAX_SIDECARS_IDX; i++) {
        const L3SidecarEntry *e = &store->sidecars[i];
        if (!e->valid || !e->parsed) continue;
        if (e->salt_id != tenant_salt_id || e->quant_profile != quant_profile) continue;
        if (memcmp(e->model_sha32, model_sha32, 32) != 0) continue;
        if (!l3_all_sidecar_blocks_present_locked(store, e)) continue;
        if (e->is_system && e->n_tokens == n_tokens &&
            l3_common_prefix_tokens(e->tokens, e->n_tokens, tokens, n_tokens) == n_tokens) {
            sys_already_saved = 1;
        }
        if (e->n_tokens <= n_tokens &&
            l3_common_prefix_tokens(e->tokens, e->n_tokens, tokens, n_tokens) == e->n_tokens &&
            e->n_tokens > prev_ckpt_tokens) {
            prev_ckpt_tokens = e->n_tokens;
        }
    }

    int64_t pre_rc = l3_admit_write(store->zdr_mode != 0,
                                    cache_prompt != 0,
                                    (int64_t)n_tokens,
                                    (int64_t)prev_ckpt_tokens,
                                    is_sys_prefix != 0,
                                    sys_already_saved != 0,
                                    1LL,
                                    store->max_bytes,
                                    store->daily_cap_bytes,
                                    rolling_24h);
    if (pre_rc != PSIONIC_L3_OK) {
        if (pre_rc == PSIONIC_L3_REFUSE_ZDR)          store->stats.refused_zdr++;
        if (pre_rc == PSIONIC_L3_REFUSE_NO_CACHE)     store->stats.refused_no_cache++;
        if (pre_rc == PSIONIC_L3_REFUSE_STEP_STRIDE)  store->stats.refused_step_stride++;
        if (pre_rc == PSIONIC_L3_REFUSE_CAPACITY)     store->stats.refused_capacity++;
        if (pre_rc == PSIONIC_L3_REFUSE_PE_ENDURANCE) store->stats.refused_pe_endurance++;
        l3_mutex_unlock(&store->mu);
        return (int)pre_rc;
    }

    int n_blocks = (int)l3_block_count(n_tokens);
    if (n_blocks < 0 || n_blocks > PSIONIC_L3_MAX_CHAIN_BLOCKS) {
        l3_mutex_unlock(&store->mu);
        return PSIONIC_L3_REFUSE_SHAPE;
    }
    if (n_blocks > 0 && !gather_block_fn) {
        l3_mutex_unlock(&store->mu);
        return PSIONIC_L3_REFUSE_SHAPE;
    }

    uint8_t chain_ids[PSIONIC_L3_MAX_CHAIN_BLOCKS * 32];
    if (n_blocks > 0 &&
        psionic_l3_compute_chain_ids(model_sha32, quant_profile, tenant_salt_id, tokens, n_blocks, chain_ids) != 0) {
        l3_mutex_unlock(&store->mu);
        return PSIONIC_L3_REFUSE_SHAPE;
    }

    /* Calculate exact new bytes to write (append-only: existing blocks on disk are NEVER rewritten!) */
    uint8_t block_missing[PSIONIC_L3_MAX_CHAIN_BLOCKS];
    int64_t new_block_bytes = 0;
    for (int k = 0; k < n_blocks; k++) {
        int slot = l3_find_block_slot(store, chain_ids + (size_t)k * 32u);
        if (slot >= 0) {
            block_missing[k] = 0;
            store->blocks[slot].last_used_ms = now_ms;
        } else {
            block_missing[k] = 1;
            PsionicL3ConstSpan sp[128];
            size_t n_sp = 0;
            size_t b_bytes = 0;
            if (gather_block_fn(engine_ctx, k, sp, 128, &n_sp, &b_bytes) != 0) {
                l3_mutex_unlock(&store->mu);
                return PSIONIC_L3_ERR_IO;
            }
            uint64_t plain_b = (uint64_t)L3_BLK_HDR_BYTES + (uint64_t)b_bytes;
            uint64_t disk_b  = store->encrypt_disk_cache
                ? (PSIONIC_ENC_V2_HDR_BYTES + plain_b + cs_chunk_count_for(plain_b) * PSIONIC_ENC_V2_TAG_BYTES)
                : plain_b;
            new_block_bytes += (int64_t)disk_b;
        }
    }

    size_t sidecar_payload_bytes = 0;
    for (size_t s = 0; s < n_sidecar_spans; s++) {
        if (sidecar_spans[s].bytes > 0 && !sidecar_spans[s].ptr) {
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_REFUSE_SHAPE;
        }
        sidecar_payload_bytes += sidecar_spans[s].bytes;
    }
    uint64_t sid_plain = (uint64_t)L3_SID_HDR_BYTES + (uint64_t)n_blocks * 32ULL +
                         (uint64_t)n_tokens * 4ULL + (uint64_t)sidecar_payload_bytes;
    uint64_t sid_disk  = store->encrypt_disk_cache
        ? (PSIONIC_ENC_V2_HDR_BYTES + sid_plain + cs_chunk_count_for(sid_plain) * PSIONIC_ENC_V2_TAG_BYTES)
        : sid_plain;
    int64_t total_write_bytes = new_block_bytes + (int64_t)sid_disk;

    /* Exact #authority admission with true `total_write_bytes` against max_bytes & daily P/E cap */
    int64_t adm = l3_admit_write(store->zdr_mode != 0,
                                 cache_prompt != 0,
                                 (int64_t)n_tokens,
                                 (int64_t)prev_ckpt_tokens,
                                 is_sys_prefix != 0,
                                 sys_already_saved != 0,
                                 total_write_bytes,
                                 store->max_bytes,
                                 store->daily_cap_bytes,
                                 rolling_24h);
    if (adm != PSIONIC_L3_OK) {
        if (adm == PSIONIC_L3_REFUSE_ZDR)          store->stats.refused_zdr++;
        if (adm == PSIONIC_L3_REFUSE_NO_CACHE)     store->stats.refused_no_cache++;
        if (adm == PSIONIC_L3_REFUSE_STEP_STRIDE)  store->stats.refused_step_stride++;
        if (adm == PSIONIC_L3_REFUSE_CAPACITY)     store->stats.refused_capacity++;
        if (adm == PSIONIC_L3_REFUSE_PE_ENDURANCE) store->stats.refused_pe_endurance++;
        l3_mutex_unlock(&store->mu);
        return (int)adm;
    }

    /* Ensure all pinned blocks + new_block_bytes fit inside `max_bytes` after LRU eviction */
    int64_t pinned_existing_bytes = 0;
    for (int k = 0; k < n_blocks; k++) {
        if (!block_missing[k]) {
            int slot = l3_find_block_slot(store, chain_ids + (size_t)k * 32u);
            if (slot >= 0) pinned_existing_bytes += store->blocks[slot].disk_bytes;
        }
    }
    if (pinned_existing_bytes + new_block_bytes > store->max_bytes) {
        store->stats.refused_capacity++;
        l3_mutex_unlock(&store->mu);
        return PSIONIC_L3_REFUSE_CAPACITY;
    }

    if (new_block_bytes > 0) {
        l3_evict_lru_blocks_locked(store, new_block_bytes, chain_ids, n_blocks);
        if (store->current_block_bytes + new_block_bytes > store->max_bytes) {
            store->stats.refused_capacity++;
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_REFUSE_CAPACITY;
        }
    }

    /* Stream missing 2,048-token blocks directly from L1 to L3 (`cap[1] = 0`) */
    int64_t actual_written = 0;
    for (int k = 0; k < n_blocks; k++) {
        if (!block_missing[k]) {
            store->stats.blocks_deduped++;
            continue;
        }
        PsionicL3ConstSpan sp[128];
        size_t n_sp = 0;
        size_t b_bytes = 0;
        if (gather_block_fn(engine_ctx, k, sp, 128, &n_sp, &b_bytes) != 0) {
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_ERR_IO;
        }
        char bhex[65];
        l3_bytes_to_hex(chain_ids + (size_t)k * 32u, 32, bhex);
        char bpath[1400];
        snprintf(bpath, sizeof(bpath), "%s/%s.l3b", store->blocks_dir, bhex);
        int64_t disk_b = 0;
        if (l3_write_block_spans(bpath, chain_ids + (size_t)k * 32u, quant_profile,
                                 sp, n_sp, b_bytes, store->encrypt_disk_cache,
                                 tenant_enc_key32, tenant_salt_id, &disk_b) != 0) {
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_ERR_IO;
        }
        int bslot = l3_alloc_block_slot(store);
        if (bslot >= 0) {
            store->blocks[bslot].valid = 1;
            memcpy(store->blocks[bslot].id, chain_ids + (size_t)k * 32u, 32);
            memcpy(store->blocks[bslot].hex, bhex, 65);
            store->blocks[bslot].disk_bytes = disk_b;
            store->blocks[bslot].last_used_ms = now_ms;
            store->current_block_bytes += disk_b;
        }
        if (store->remote_ops.put_file) {
            char rel_blk[160];
            snprintf(rel_blk, sizeof(rel_blk), "blocks/%s.l3b", bhex);
            (void)store->remote_ops.put_file(store->remote_ops.ctx, rel_blk, bpath);
        }
        actual_written += disk_b;
        store->stats.blocks_written++;
    }

    /* Assemble & atomically write compact boundary sidecar `.l3s` */
    uint64_t conv_tag = l3_resolve_conv_tag_locked(store, model_sha32, quant_profile, tenant_salt_id, tokens, n_tokens);
    int64_t  seq      = ++store->next_seq_order;
    uint32_t sflags   = (is_sys_prefix ? 1u : 0u) | (has_logits ? 2u : 0u);

    uint8_t *sid_buf = (uint8_t *)malloc((size_t)sid_plain);
    if (!sid_buf) {
        l3_mutex_unlock(&store->mu);
        return PSIONIC_L3_ERR_IO;
    }
    memcpy(sid_buf, L3_SID_MAGIC, 8);
    l3_put_u32_le(sid_buf + 8,  1u);
    l3_put_u32_le(sid_buf + 12, sflags);
    l3_put_u32_le(sid_buf + 16, (uint32_t)n_tokens);
    l3_put_u32_le(sid_buf + 20, (uint32_t)n_blocks);
    l3_put_u64_le(sid_buf + 24, quant_profile);
    l3_put_u64_le(sid_buf + 32, tenant_salt_id);
    l3_put_u64_le(sid_buf + 40, conv_tag);
    l3_put_u64_le(sid_buf + 48, (uint64_t)now_s);
    l3_put_u64_le(sid_buf + 56, (uint64_t)sidecar_payload_bytes);
    memcpy(sid_buf + 64, model_sha32, 32);

    size_t cur = L3_SID_HDR_BYTES;
    if (n_blocks > 0) {
        memcpy(sid_buf + cur, chain_ids, (size_t)n_blocks * 32u);
        cur += (size_t)n_blocks * 32u;
    }
    for (int i = 0; i < n_tokens; i++) {
        l3_put_u32_le(sid_buf + cur + (size_t)i * 4u, (uint32_t)tokens[i]);
    }
    cur += (size_t)n_tokens * 4u;
    for (size_t s = 0; s < n_sidecar_spans; s++) {
        if (sidecar_spans[s].bytes > 0) {
            memcpy(sid_buf + cur, sidecar_spans[s].ptr, sidecar_spans[s].bytes);
            cur += sidecar_spans[s].bytes;
        }
    }

    char sfname[160];
    snprintf(sfname, sizeof(sfname), "%s_%016llx_%08d_%08llx.l3s",
             is_sys_prefix ? "sys" : "trn",
             (unsigned long long)conv_tag,
             n_tokens,
             (unsigned long long)seq);
    char spath[1400];
    snprintf(spath, sizeof(spath), "%s/%s", store->sidecars_dir, sfname);

    int sid_ok = 0;
    if (store->encrypt_disk_cache) {
        sid_ok = (psionic_seal_buf_to_file_v2(sid_buf, (size_t)sid_plain, spath, tenant_enc_key32, tenant_salt_id) == 0) ? 1 : 0;
    } else {
        char stmp[1440];
        snprintf(stmp, sizeof(stmp), "%s.tmp.%d", spath, (int)getpid());
        FILE *sfp = psionic_fopen_0600_write(stmp);
        if (sfp) {
            int wok = (fwrite(sid_buf, 1, (size_t)sid_plain, sfp) == (size_t)sid_plain) ? 1 : 0;
            if (fflush(sfp) != 0) wok = 0;
            int sfd = fileno(sfp);
            if (sfd >= 0) (void)l3_fsync_fd(sfd);
            if (fclose(sfp) != 0) wok = 0;
#ifdef _WIN32
            if (wok) (void)remove(spath);
#endif
            if (wok && rename(stmp, spath) == 0) {
#ifndef _WIN32
                (void)chmod(spath, 0600);
#endif
                sid_ok = 1;
            } else {
                psionic_wipe_and_unlink(stmp);
            }
        }
    }

    if (!sid_ok) {
        psionic_secure_zero(sid_buf, (size_t)sid_plain);
        free(sid_buf);
        l3_mutex_unlock(&store->mu);
        return PSIONIC_L3_ERR_IO;
    }

    /* Publish remote deterministic block-boundary alias when `remote_ops.put_file` is configured */
    if (store->remote_ops.put_file && n_blocks >= 1) {
        char last_hex[65];
        l3_bytes_to_hex(chain_ids + (size_t)(n_blocks - 1) * 32u, 32, last_hex);
        char rel_sid[160];
        snprintf(rel_sid, sizeof(rel_sid), "sidecars/blk_%s.l3s", last_hex);
        (void)store->remote_ops.put_file(store->remote_ops.ctx, rel_sid, spath);
    }

    int sslot = l3_alloc_sidecar_slot(store);
    if (sslot < 0) {
        /* Reclaim oldest sidecar slot if table is full */
        int oldest = 0;
        for (int i = 1; i < L3_MAX_SIDECARS_IDX; i++) {
            if (store->sidecars[i].seq_order < store->sidecars[oldest].seq_order) oldest = i;
        }
        char opath[1400];
        snprintf(opath, sizeof(opath), "%s/%s", store->sidecars_dir, store->sidecars[oldest].filename);
        psionic_wipe_and_unlink(opath);
        l3_free_sidecar_entry(&store->sidecars[oldest]);
        sslot = oldest;
    }
    L3SidecarEntry *se = &store->sidecars[sslot];
    memset(se, 0, sizeof(*se));
    se->valid      = 1;
    snprintf(se->filename, sizeof(se->filename), "%s", sfname);
    se->disk_bytes = (int64_t)sid_disk;
    se->seq_order  = seq;
    (void)l3_parse_sidecar_buf(sid_buf, (size_t)sid_plain, se);

    psionic_secure_zero(sid_buf, (size_t)sid_plain);
    free(sid_buf);

    actual_written += (int64_t)sid_disk;

    /* Record write bytes in #authority rolling-24h SSD P/E endurance ring and persist atomically */
    coax_v_s64 c_vh = { store->ring_hours, L3_RING_SLOTS };
    coax_v_s64 c_vb = { store->ring_bytes, L3_RING_SLOTS };
    if (l3_ring_record_write(c_vh, c_vb, now_s, actual_written)) {
        (void)l3_save_ring_locked(store);
    }

    /* Automatically prune superseded intermediate turn sidecars beyond the 2 most recent! */
    if (!is_sys_prefix) {
        l3_prune_conversation_sidecars_locked(store, conv_tag, tenant_salt_id);
    }

    store->stats.commits++;
    store->stats.bytes_written_total += (uint64_t)actual_written;
    l3_mutex_unlock(&store->mu);
    return PSIONIC_L3_OK;
}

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
                              int *out_restored_tokens) {
    if (out_restored_tokens) *out_restored_tokens = 0;
    if (!store || !model_sha32 || !req_tokens || !apply_sidecar_fn || !out_restored_tokens) {
        if (io_fence) psionic_layer_done_abort(io_fence);
        return PSIONIC_L3_REFUSE_SHAPE;
    }

    l3_mutex_lock(&store->mu);
    int64_t adm = l3_admit_read(store->zdr_mode != 0, cache_prompt != 0, (int64_t)req_n_tokens);
    if (adm != PSIONIC_L3_OK) {
        if (adm == PSIONIC_L3_REFUSE_ZDR)      store->stats.refused_zdr++;
        if (adm == PSIONIC_L3_REFUSE_NO_CACHE) store->stats.refused_no_cache++;
        if (io_fence) psionic_layer_done_abort(io_fence);
        l3_mutex_unlock(&store->mu);
        return (int)adm;
    }

    struct timeval t0, t1;
    gettimeofday(&t0, NULL);
    int64_t now_s  = l3_effective_now_sec(io_now_epoch_sec);
    int64_t now_ms = l3_now_ms();

    l3_ensure_tenant_sidecars_parsed_locked(store, tenant_salt_id, tenant_enc_key32);
    l3_try_stage_remote_prefix_locked(store, model_sha32, quant_profile, tenant_salt_id,
                                      tenant_enc_key32, req_tokens, req_n_tokens);

    bool    v_arr[L3_MAX_SIDECARS_IDX];
    bool    bp_arr[L3_MAX_SIDECARS_IDX];
    bool    hl_arr[L3_MAX_SIDECARS_IDX];
    int64_t pos_arr[L3_MAX_SIDECARS_IDX];
    int64_t cp_arr[L3_MAX_SIDECARS_IDX];
    int64_t sq_arr[L3_MAX_SIDECARS_IDX];

    for (int i = 0; i < L3_MAX_SIDECARS_IDX; i++) {
        const L3SidecarEntry *e = &store->sidecars[i];
        bool ok = (e->valid && e->parsed &&
                   e->salt_id == tenant_salt_id &&
                   e->quant_profile == quant_profile &&
                   memcmp(e->model_sha32, model_sha32, 32) == 0);
        if (ok && store->cache_ttl_sec > 0 && (now_s - e->created_sec) > store->cache_ttl_sec) {
            ok = false;
        }
        if (ok) {
            /* Verify chained salted block IDs match the sidecar's own tokens */
            uint8_t verify_ids[PSIONIC_L3_MAX_CHAIN_BLOCKS * 32];
            if (e->n_blocks > 0 &&
                (psionic_l3_compute_chain_ids(model_sha32, quant_profile, tenant_salt_id,
                                              e->tokens, e->n_blocks, verify_ids) != 0 ||
                 memcmp(verify_ids, e->block_ids, (size_t)e->n_blocks * 32u) != 0)) {
                ok = false;
            }
        }
        v_arr[i]   = ok;
        bp_arr[i]  = ok ? (l3_all_sidecar_blocks_present_locked(store, e) != 0) : false;
        hl_arr[i]  = ok ? (e->has_logits != 0) : false;
        pos_arr[i] = ok ? (int64_t)e->n_tokens : 0LL;
        cp_arr[i]  = ok ? (int64_t)l3_common_prefix_tokens(e->tokens, e->n_tokens, req_tokens, req_n_tokens) : 0LL;
        sq_arr[i]  = ok ? e->seq_order : 0LL;
    }

    coax_rv_bool c_v  = { v_arr,   L3_MAX_SIDECARS_IDX };
    coax_rv_bool c_bp = { bp_arr,  L3_MAX_SIDECARS_IDX };
    coax_rv_bool c_hl = { hl_arr,  L3_MAX_SIDECARS_IDX };
    coax_rv_s64  c_ps = { pos_arr, L3_MAX_SIDECARS_IDX };
    coax_rv_s64  c_cp = { cp_arr,  L3_MAX_SIDECARS_IDX };
    coax_rv_s64  c_sq = { sq_arr,  L3_MAX_SIDECARS_IDX };
    int64_t pick = l3_plan_restore(c_v, c_bp, c_hl, c_ps, c_cp, c_sq, (int64_t)req_n_tokens);
    if (pick < 0 || pick >= L3_MAX_SIDECARS_IDX) {
        if (io_fence) {
            int nl = psionic_layer_done_n_layers(io_fence);
            if (nl > 0) (void)psionic_layer_done_reset(io_fence, nl, 0);
        }
        l3_mutex_unlock(&store->mu);
        return PSIONIC_L3_OK; /* clean cache miss: *out_restored_tokens == 0 */
    }

    L3SidecarEntry *se = &store->sidecars[pick];
    if (io_fence) {
        int nl = psionic_layer_done_n_layers(io_fence);
        if (nl <= 0 || psionic_layer_done_reset(io_fence, nl, se->n_blocks) != 0) {
            psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_REFUSE_SHAPE;
        }
    }
    char spath[1400];
    snprintf(spath, sizeof(spath), "%s/%s", store->sidecars_dir, se->filename);

    /* Load & authenticate sidecar payload first before modifying engine L1 buffers */
    uint8_t *sid_payload = NULL;
    size_t   sid_payload_len = se->payload_bytes;
    uint64_t bytes_read = 0;

    if (store->encrypt_disk_cache) {
        if (!tenant_enc_key32) {
            if (io_fence) psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_ERR_IO;
        }
        uint8_t *plain = NULL;
        size_t plain_len = 0;
        if (psionic_open_file_v2_to_buf(spath, tenant_enc_key32, tenant_salt_id, &plain, &plain_len) != 0 ||
            !plain || plain_len != se->payload_offset + se->payload_bytes) {
            if (plain) { psionic_secure_zero(plain, plain_len); free(plain); }
            if (io_fence) psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_ERR_IO;
        }
        if (sid_payload_len > 0) {
            sid_payload = (uint8_t *)malloc(sid_payload_len);
            if (!sid_payload) {
                psionic_secure_zero(plain, plain_len);
                free(plain);
                if (io_fence) psionic_layer_done_abort(io_fence);
                l3_mutex_unlock(&store->mu);
                return PSIONIC_L3_ERR_IO;
            }
            memcpy(sid_payload, plain + se->payload_offset, sid_payload_len);
        }
        bytes_read += (uint64_t)se->disk_bytes;
        psionic_secure_zero(plain, plain_len);
        free(plain);
    } else {
        int sfd = open(spath, O_RDONLY
#ifdef O_CLOEXEC
                       | O_CLOEXEC
#endif
        );
        if (sfd < 0) {
            if (io_fence) psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_ERR_IO;
        }
        if (sid_payload_len > 0) {
            sid_payload = (uint8_t *)malloc(sid_payload_len);
            if (!sid_payload ||
                l3_pread_full(sfd, sid_payload, sid_payload_len, (off_t)se->payload_offset) != (ssize_t)sid_payload_len) {
                free(sid_payload);
                close(sfd);
                if (io_fence) psionic_layer_done_abort(io_fence);
                l3_mutex_unlock(&store->mu);
                return PSIONIC_L3_ERR_IO;
            }
        }
        close(sfd);
        bytes_read += (uint64_t)se->disk_bytes;
    }

    /* Stream all `se->n_blocks` 2,048-token KV blocks directly from L3 into L1 (`cap[1] = 0`) */
    for (int k = 0; k < se->n_blocks; k++) {
        if (!prepare_block_fn) {
            if (sid_payload) { psionic_secure_zero(sid_payload, sid_payload_len); free(sid_payload); }
            if (io_fence) psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_REFUSE_SHAPE;
        }
        PsionicL3MutSpan msp[128];
        size_t n_msp = 0;
        if (prepare_block_fn(engine_ctx, k, se->n_tokens, msp, 128, &n_msp) != 0) {
            if (sid_payload) { psionic_secure_zero(sid_payload, sid_payload_len); free(sid_payload); }
            if (io_fence) psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_ERR_IO;
        }
        const uint8_t *bid = se->block_ids + (size_t)k * 32u;
        int bslot = l3_find_block_slot(store, bid);
        if (bslot < 0) {
            if (sid_payload) { psionic_secure_zero(sid_payload, sid_payload_len); free(sid_payload); }
            if (io_fence) psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_ERR_IO;
        }
        char bpath[1400];
        snprintf(bpath, sizeof(bpath), "%s/%s.l3b", store->blocks_dir, store->blocks[bslot].hex);
        uint64_t bread = 0;
        if (l3_read_block_into_spans(bpath, bid, quant_profile, store->encrypt_disk_cache,
                                     tenant_enc_key32, tenant_salt_id, msp, n_msp, k, io_fence, &bread) != 0) {
            if (sid_payload) { psionic_secure_zero(sid_payload, sid_payload_len); free(sid_payload); }
            if (io_fence) psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_ERR_IO;
        }
        store->blocks[bslot].last_used_ms = now_ms;
        bytes_read += bread;
        if (finish_block_fn && finish_block_fn(engine_ctx, k, se->n_tokens) != 0) {
            if (sid_payload) { psionic_secure_zero(sid_payload, sid_payload_len); free(sid_payload); }
            if (io_fence) psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_ERR_IO;
        }
    }

    int app_rc = apply_sidecar_fn(engine_ctx, se->tokens, se->n_tokens, se->n_blocks,
                                  se->has_logits, sid_payload, sid_payload_len);
    if (sid_payload) {
        psionic_secure_zero(sid_payload, sid_payload_len);
        free(sid_payload);
    }
    if (app_rc != 0) {
        if (io_fence) psionic_layer_done_abort(io_fence);
        l3_mutex_unlock(&store->mu);
        return PSIONIC_L3_ERR_IO;
    }

    gettimeofday(&t1, NULL);
    double elapsed_ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 +
                        (double)(t1.tv_usec - t0.tv_usec) / 1000.0;
    *out_restored_tokens             = se->n_tokens;
    store->stats.restores           += 1;
    store->stats.hits_blocks        += (uint64_t)se->n_blocks;
    store->stats.hits_tokens        += (uint64_t)se->n_tokens;
    store->stats.bytes_read_total   += bytes_read;
    store->stats.last_restore_ms     = elapsed_ms;
    store->stats.last_restored_tokens = se->n_tokens;
    l3_mutex_unlock(&store->mu);
    return PSIONIC_L3_OK;
}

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
                       int *out_restored_tokens) {
    return psionic_l3_restore_fenced(store, model_sha32, quant_profile, tenant_salt_id,
                                     tenant_enc_key32, cache_prompt, req_tokens, req_n_tokens,
                                     io_now_epoch_sec, prepare_block_fn, finish_block_fn,
                                     apply_sidecar_fn, engine_ctx, NULL, out_restored_tokens);
}

struct PsionicL3AsyncRestore {
    PsionicL3Store            *store;
    int                        n_blocks;
    int                        n_tokens;
    int                        bslots[PSIONIC_L3_MAX_CHAIN_BLOCKS];
    uint8_t                    block_ids[PSIONIC_L3_MAX_CHAIN_BLOCKS][32];
    char                       bpaths[PSIONIC_L3_MAX_CHAIN_BLOCKS][1400];
    PsionicL3MutSpan           spans[PSIONIC_L3_MAX_CHAIN_BLOCKS][PSIONIC_L3_MAX_FENCE_LAYERS];
    size_t                     n_spans[PSIONIC_L3_MAX_CHAIN_BLOCKS];
    uint64_t                   quant_profile;
    int                        encrypt;
    int                        has_tenant_key;
    uint8_t                    tenant_key32[32];
    uint64_t                   tenant_salt_id;
    PsionicL3FinishBlockLoadFn finish_block_fn;
    void                      *engine_ctx;
    PsionicLayerDoneCounter   *io_fence;
    struct timeval             t0;
    uint64_t                   bytes_read;
    int                        rc;
    int                        threaded;
#ifndef _WIN32
    pthread_t                  thr;
#endif
};

static void l3_zero_all_job_spans(PsionicL3AsyncRestore *job) {
    for (int k = 0; k < job->n_blocks; k++) {
        l3_zero_mut_spans(job->spans[k], job->n_spans[k]);
    }
}

static void *l3_async_restore_worker_main(void *varg) {
    PsionicL3AsyncRestore *job = (PsionicL3AsyncRestore *)varg;
    const int fence_nl = job->io_fence ? psionic_layer_done_n_layers(job->io_fence) : 0;

    if (!job->encrypt) {
        int fds[PSIONIC_L3_MAX_CHAIN_BLOCKS];
        off_t span_offs[PSIONIC_L3_MAX_CHAIN_BLOCKS][PSIONIC_L3_MAX_FENCE_LAYERS];
        size_t max_n_spans = 0;
        for (int k = 0; k < job->n_blocks; k++) fds[k] = -1;

        for (int k = 0; k < job->n_blocks; k++) {
            size_t want_payload = 0;
            for (size_t s = 0; s < job->n_spans[k]; s++) {
                if (job->spans[k][s].bytes > 0 && !job->spans[k][s].ptr) {
                    for (int p = 0; p < k; p++) if (fds[p] >= 0) close(fds[p]);
                    l3_zero_all_job_spans(job);
                    if (job->io_fence) psionic_layer_done_abort(job->io_fence);
                    job->rc = PSIONIC_L3_ERR_IO;
                    return NULL;
                }
                span_offs[k][s] = (off_t)L3_BLK_HDR_BYTES + (off_t)want_payload;
                want_payload += job->spans[k][s].bytes;
            }
            if (job->n_spans[k] > max_n_spans) max_n_spans = job->n_spans[k];
            uint64_t want_plain = (uint64_t)L3_BLK_HDR_BYTES + (uint64_t)want_payload;
            int fd = open(job->bpaths[k], O_RDONLY
#ifdef O_CLOEXEC
                          | O_CLOEXEC
#endif
            );
            if (fd < 0) {
                for (int p = 0; p < k; p++) if (fds[p] >= 0) close(fds[p]);
                l3_zero_all_job_spans(job);
                if (job->io_fence) psionic_layer_done_abort(job->io_fence);
                job->rc = PSIONIC_L3_ERR_IO;
                return NULL;
            }
            struct stat st;
            uint8_t bhdr[L3_BLK_HDR_BYTES];
            if (fstat(fd, &st) != 0 || st.st_size <= 0 || (uint64_t)st.st_size != want_plain ||
                l3_pread_full(fd, bhdr, sizeof(bhdr), 0) != (ssize_t)sizeof(bhdr) ||
                memcmp(bhdr, L3_BLK_MAGIC, 8) != 0 ||
                l3_get_u32_le(bhdr + 8) != 1u ||
                l3_get_u64_le(bhdr + 16) != (uint64_t)want_payload ||
                l3_get_u64_le(bhdr + 24) != job->quant_profile ||
                memcmp(bhdr + 32, job->block_ids[k], 32) != 0) {
                close(fd);
                for (int p = 0; p < k; p++) if (fds[p] >= 0) close(fds[p]);
                l3_zero_all_job_spans(job);
                if (job->io_fence) psionic_layer_done_abort(job->io_fence);
                job->rc = PSIONIC_L3_ERR_IO;
                return NULL;
            }
            fds[k] = fd;
            job->bytes_read += (uint64_t)st.st_size;
        }

        /* Stream layer-major across all `n_blocks` so Layer 0 wakes as soon as its spans
           complete across blocks `0 ..< n_blocks` while later layers continue streaming! */
        for (size_t s = 0; s < max_n_spans; s++) {
            for (int k = 0; k < job->n_blocks; k++) {
                if (s < job->n_spans[k] && job->spans[k][s].bytes > 0) {
                    if (l3_pread_full(fds[k], job->spans[k][s].ptr, job->spans[k][s].bytes,
                                      span_offs[k][s]) != (ssize_t)job->spans[k][s].bytes) {
                        for (int p = 0; p < job->n_blocks; p++) if (fds[p] >= 0) close(fds[p]);
                        l3_zero_all_job_spans(job);
                        if (job->io_fence) psionic_layer_done_abort(job->io_fence);
                        job->rc = PSIONIC_L3_ERR_IO;
                        return NULL;
                    }
                }
                if (job->io_fence && (int)s < fence_nl) {
                    if (psionic_layer_done_complete_block(job->io_fence, (int)s, k) != 0) {
                        for (int p = 0; p < job->n_blocks; p++) if (fds[p] >= 0) close(fds[p]);
                        l3_zero_all_job_spans(job);
                        psionic_layer_done_abort(job->io_fence);
                        job->rc = PSIONIC_L3_ERR_IO;
                        return NULL;
                    }
                }
            }
        }
        if (job->io_fence) {
            for (int rem_l = (int)max_n_spans; rem_l < fence_nl; rem_l++) {
                for (int k = 0; k < job->n_blocks; k++) {
                    if (psionic_layer_done_complete_block(job->io_fence, rem_l, k) != 0) {
                        for (int p = 0; p < job->n_blocks; p++) if (fds[p] >= 0) close(fds[p]);
                        l3_zero_all_job_spans(job);
                        psionic_layer_done_abort(job->io_fence);
                        job->rc = PSIONIC_L3_ERR_IO;
                        return NULL;
                    }
                }
            }
        }
        for (int k = 0; k < job->n_blocks; k++) {
            if (fds[k] >= 0) close(fds[k]);
            if (job->finish_block_fn && job->finish_block_fn(job->engine_ctx, k, job->n_tokens) != 0) {
                for (int p = k + 1; p < job->n_blocks; p++) if (fds[p] >= 0) close(fds[p]);
                l3_zero_all_job_spans(job);
                if (job->io_fence) psionic_layer_done_abort(job->io_fence);
                job->rc = PSIONIC_L3_ERR_IO;
                return NULL;
            }
        }
        job->rc = PSIONIC_L3_OK;
        return NULL;
    }

    for (int k = 0; k < job->n_blocks; k++) {
        uint64_t bread = 0;
        if (l3_read_block_into_spans(job->bpaths[k], job->block_ids[k], job->quant_profile,
                                     1, job->has_tenant_key ? job->tenant_key32 : NULL,
                                     job->tenant_salt_id, job->spans[k], job->n_spans[k],
                                     k, job->io_fence, &bread) != 0) {
            l3_zero_all_job_spans(job);
            if (job->io_fence) psionic_layer_done_abort(job->io_fence);
            job->rc = PSIONIC_L3_ERR_IO;
            return NULL;
        }
        job->bytes_read += bread;
        if (job->finish_block_fn && job->finish_block_fn(job->engine_ctx, k, job->n_tokens) != 0) {
            l3_zero_all_job_spans(job);
            if (job->io_fence) psionic_layer_done_abort(job->io_fence);
            job->rc = PSIONIC_L3_ERR_IO;
            return NULL;
        }
    }
    job->rc = PSIONIC_L3_OK;
    return NULL;
}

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
                                 int *out_restored_tokens) {
    if (out_async) *out_async = NULL;
    if (out_restored_tokens) *out_restored_tokens = 0;
    if (!store || !model_sha32 || !req_tokens || !apply_sidecar_fn || !out_async || !out_restored_tokens) {
        if (io_fence) psionic_layer_done_abort(io_fence);
        return PSIONIC_L3_REFUSE_SHAPE;
    }

    l3_mutex_lock(&store->mu);
    int64_t adm = l3_admit_read(store->zdr_mode != 0, cache_prompt != 0, (int64_t)req_n_tokens);
    if (adm != PSIONIC_L3_OK) {
        if (adm == PSIONIC_L3_REFUSE_ZDR)      store->stats.refused_zdr++;
        if (adm == PSIONIC_L3_REFUSE_NO_CACHE) store->stats.refused_no_cache++;
        if (io_fence) psionic_layer_done_abort(io_fence);
        l3_mutex_unlock(&store->mu);
        return (int)adm;
    }

    struct timeval t0, t1;
    gettimeofday(&t0, NULL);
    int64_t now_s  = l3_effective_now_sec(io_now_epoch_sec);
    int64_t now_ms = l3_now_ms();

    l3_ensure_tenant_sidecars_parsed_locked(store, tenant_salt_id, tenant_enc_key32);
    l3_try_stage_remote_prefix_locked(store, model_sha32, quant_profile, tenant_salt_id,
                                      tenant_enc_key32, req_tokens, req_n_tokens);

    bool    v_arr[L3_MAX_SIDECARS_IDX];
    bool    bp_arr[L3_MAX_SIDECARS_IDX];
    bool    hl_arr[L3_MAX_SIDECARS_IDX];
    int64_t pos_arr[L3_MAX_SIDECARS_IDX];
    int64_t cp_arr[L3_MAX_SIDECARS_IDX];
    int64_t sq_arr[L3_MAX_SIDECARS_IDX];

    for (int i = 0; i < L3_MAX_SIDECARS_IDX; i++) {
        const L3SidecarEntry *e = &store->sidecars[i];
        bool ok = (e->valid && e->parsed &&
                   e->salt_id == tenant_salt_id &&
                   e->quant_profile == quant_profile &&
                   memcmp(e->model_sha32, model_sha32, 32) == 0);
        if (ok && store->cache_ttl_sec > 0 && (now_s - e->created_sec) > store->cache_ttl_sec) {
            ok = false;
        }
        if (ok) {
            uint8_t verify_ids[PSIONIC_L3_MAX_CHAIN_BLOCKS * 32];
            if (e->n_blocks > 0 &&
                (psionic_l3_compute_chain_ids(model_sha32, quant_profile, tenant_salt_id,
                                              e->tokens, e->n_blocks, verify_ids) != 0 ||
                 memcmp(verify_ids, e->block_ids, (size_t)e->n_blocks * 32u) != 0)) {
                ok = false;
            }
        }
        v_arr[i]   = ok;
        bp_arr[i]  = ok ? (l3_all_sidecar_blocks_present_locked(store, e) != 0) : false;
        hl_arr[i]  = ok ? (e->has_logits != 0) : false;
        pos_arr[i] = ok ? (int64_t)e->n_tokens : 0LL;
        cp_arr[i]  = ok ? (int64_t)l3_common_prefix_tokens(e->tokens, e->n_tokens, req_tokens, req_n_tokens) : 0LL;
        sq_arr[i]  = ok ? e->seq_order : 0LL;
    }

    coax_rv_bool c_v  = { v_arr,   L3_MAX_SIDECARS_IDX };
    coax_rv_bool c_bp = { bp_arr,  L3_MAX_SIDECARS_IDX };
    coax_rv_bool c_hl = { hl_arr,  L3_MAX_SIDECARS_IDX };
    coax_rv_s64  c_ps = { pos_arr, L3_MAX_SIDECARS_IDX };
    coax_rv_s64  c_cp = { cp_arr,  L3_MAX_SIDECARS_IDX };
    coax_rv_s64  c_sq = { sq_arr,  L3_MAX_SIDECARS_IDX };
    int64_t pick = l3_plan_restore(c_v, c_bp, c_hl, c_ps, c_cp, c_sq, (int64_t)req_n_tokens);
    if (pick < 0 || pick >= L3_MAX_SIDECARS_IDX) {
        if (io_fence) {
            int nl = psionic_layer_done_n_layers(io_fence);
            if (nl > 0) (void)psionic_layer_done_reset(io_fence, nl, 0);
        }
        l3_mutex_unlock(&store->mu);
        return PSIONIC_L3_OK;
    }

    L3SidecarEntry *se = &store->sidecars[pick];
    if (io_fence) {
        int nl = psionic_layer_done_n_layers(io_fence);
        if (nl <= 0 || psionic_layer_done_reset(io_fence, nl, se->n_blocks) != 0) {
            psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_REFUSE_SHAPE;
        }
    }

    char spath[1400];
    snprintf(spath, sizeof(spath), "%s/%s", store->sidecars_dir, se->filename);

    uint8_t *sid_payload = NULL;
    size_t   sid_payload_len = se->payload_bytes;
    uint64_t sid_bytes_read = 0;

    if (store->encrypt_disk_cache) {
        if (!tenant_enc_key32) {
            if (io_fence) psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_ERR_IO;
        }
        uint8_t *plain = NULL;
        size_t plain_len = 0;
        if (psionic_open_file_v2_to_buf(spath, tenant_enc_key32, tenant_salt_id, &plain, &plain_len) != 0 ||
            !plain || plain_len != se->payload_offset + se->payload_bytes) {
            if (plain) { psionic_secure_zero(plain, plain_len); free(plain); }
            if (io_fence) psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_ERR_IO;
        }
        if (sid_payload_len > 0) {
            sid_payload = (uint8_t *)malloc(sid_payload_len);
            if (!sid_payload) {
                psionic_secure_zero(plain, plain_len);
                free(plain);
                if (io_fence) psionic_layer_done_abort(io_fence);
                l3_mutex_unlock(&store->mu);
                return PSIONIC_L3_ERR_IO;
            }
            memcpy(sid_payload, plain + se->payload_offset, sid_payload_len);
        }
        sid_bytes_read += (uint64_t)se->disk_bytes;
        psionic_secure_zero(plain, plain_len);
        free(plain);
    } else {
        int sfd = open(spath, O_RDONLY
#ifdef O_CLOEXEC
                       | O_CLOEXEC
#endif
        );
        if (sfd < 0) {
            if (io_fence) psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_ERR_IO;
        }
        if (sid_payload_len > 0) {
            sid_payload = (uint8_t *)malloc(sid_payload_len);
            if (!sid_payload ||
                l3_pread_full(sfd, sid_payload, sid_payload_len, (off_t)se->payload_offset) != (ssize_t)sid_payload_len) {
                free(sid_payload);
                close(sfd);
                if (io_fence) psionic_layer_done_abort(io_fence);
                l3_mutex_unlock(&store->mu);
                return PSIONIC_L3_ERR_IO;
            }
        }
        close(sfd);
        sid_bytes_read += (uint64_t)se->disk_bytes;
    }

    PsionicL3AsyncRestore *job = NULL;
    if (se->n_blocks > 0) {
        if (!prepare_block_fn || se->n_blocks > PSIONIC_L3_MAX_CHAIN_BLOCKS) {
            if (sid_payload) { psionic_secure_zero(sid_payload, sid_payload_len); free(sid_payload); }
            if (io_fence) psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_REFUSE_SHAPE;
        }
        job = (PsionicL3AsyncRestore *)calloc(1, sizeof(*job));
        if (!job) {
            if (sid_payload) { psionic_secure_zero(sid_payload, sid_payload_len); free(sid_payload); }
            if (io_fence) psionic_layer_done_abort(io_fence);
            l3_mutex_unlock(&store->mu);
            return PSIONIC_L3_ERR_IO;
        }
        job->store           = store;
        job->n_blocks        = se->n_blocks;
        job->n_tokens        = se->n_tokens;
        job->quant_profile   = quant_profile;
        job->encrypt         = store->encrypt_disk_cache;
        job->has_tenant_key  = (tenant_enc_key32 != NULL) ? 1 : 0;
        if (tenant_enc_key32) memcpy(job->tenant_key32, tenant_enc_key32, 32u);
        job->tenant_salt_id  = tenant_salt_id;
        job->finish_block_fn = finish_block_fn;
        job->engine_ctx      = engine_ctx;
        job->io_fence        = io_fence;
        job->t0              = t0;

        int pinned_k = 0;
        for (int k = 0; k < se->n_blocks; k++) {
            size_t n_msp = 0;
            if (prepare_block_fn(engine_ctx, k, se->n_tokens,
                                 job->spans[k], PSIONIC_L3_MAX_FENCE_LAYERS, &n_msp) != 0 ||
                n_msp > PSIONIC_L3_MAX_FENCE_LAYERS) {
                for (int p = 0; p < pinned_k; p++) store->blocks[job->bslots[p]].pin_refs--;
                psionic_secure_zero(job->tenant_key32, sizeof(job->tenant_key32));
                free(job);
                if (sid_payload) { psionic_secure_zero(sid_payload, sid_payload_len); free(sid_payload); }
                if (io_fence) psionic_layer_done_abort(io_fence);
                l3_mutex_unlock(&store->mu);
                return PSIONIC_L3_ERR_IO;
            }
            job->n_spans[k] = n_msp;
            const uint8_t *bid = se->block_ids + (size_t)k * 32u;
            int bslot = l3_find_block_slot(store, bid);
            if (bslot < 0) {
                for (int p = 0; p < pinned_k; p++) store->blocks[job->bslots[p]].pin_refs--;
                psionic_secure_zero(job->tenant_key32, sizeof(job->tenant_key32));
                free(job);
                if (sid_payload) { psionic_secure_zero(sid_payload, sid_payload_len); free(sid_payload); }
                if (io_fence) psionic_layer_done_abort(io_fence);
                l3_mutex_unlock(&store->mu);
                return PSIONIC_L3_ERR_IO;
            }
            job->bslots[k] = bslot;
            memcpy(job->block_ids[k], bid, 32u);
            snprintf(job->bpaths[k], sizeof(job->bpaths[k]), "%s/%s.l3b",
                     store->blocks_dir, store->blocks[bslot].hex);
            store->blocks[bslot].last_used_ms = now_ms;
            store->blocks[bslot].pin_refs++;
            pinned_k++;
        }
    }

    int app_rc = apply_sidecar_fn(engine_ctx, se->tokens, se->n_tokens, se->n_blocks,
                                  se->has_logits, sid_payload, sid_payload_len);
    if (sid_payload) {
        psionic_secure_zero(sid_payload, sid_payload_len);
        free(sid_payload);
    }
    if (app_rc != 0) {
        if (job) {
            for (int k = 0; k < job->n_blocks; k++) store->blocks[job->bslots[k]].pin_refs--;
            psionic_secure_zero(job->tenant_key32, sizeof(job->tenant_key32));
            free(job);
        }
        if (io_fence) psionic_layer_done_abort(io_fence);
        l3_mutex_unlock(&store->mu);
        return PSIONIC_L3_ERR_IO;
    }

    gettimeofday(&t1, NULL);
    double elapsed_ms = (double)(t1.tv_sec - t0.tv_sec) * 1000.0 +
                        (double)(t1.tv_usec - t0.tv_usec) / 1000.0;
    *out_restored_tokens              = se->n_tokens;
    store->stats.restores            += 1;
    store->stats.hits_blocks         += (uint64_t)se->n_blocks;
    store->stats.hits_tokens         += (uint64_t)se->n_tokens;
    store->stats.bytes_read_total    += sid_bytes_read;
    store->stats.last_restore_ms      = elapsed_ms;
    store->stats.last_restored_tokens = se->n_tokens;
    l3_mutex_unlock(&store->mu);

    if (!job) {
        return PSIONIC_L3_OK;
    }

#ifndef _WIN32
    if (pthread_create(&job->thr, NULL, l3_async_restore_worker_main, job) == 0) {
        job->threaded = 1;
        *out_async = job;
        return PSIONIC_L3_OK;
    }
#endif
    (void)l3_async_restore_worker_main(job);
    int sync_rc = psionic_l3_async_wait(job);
    if (sync_rc != PSIONIC_L3_OK) {
        *out_restored_tokens = 0;
        return sync_rc;
    }
    return PSIONIC_L3_OK;
}

int psionic_l3_async_wait(PsionicL3AsyncRestore *async) {
    if (!async) return PSIONIC_L3_OK;
#ifndef _WIN32
    if (async->threaded) {
        (void)pthread_join(async->thr, NULL);
        async->threaded = 0;
    }
#endif
    if (async->store) {
        struct timeval t1;
        gettimeofday(&t1, NULL);
        double elapsed_ms = (double)(t1.tv_sec - async->t0.tv_sec) * 1000.0 +
                            (double)(t1.tv_usec - async->t0.tv_usec) / 1000.0;
        l3_mutex_lock(&async->store->mu);
        for (int k = 0; k < async->n_blocks; k++) {
            int bs = async->bslots[k];
            if (bs >= 0 && bs < L3_MAX_BLOCKS_IDX && async->store->blocks[bs].pin_refs > 0) {
                async->store->blocks[bs].pin_refs--;
            }
        }
        async->store->stats.bytes_read_total += async->bytes_read;
        if (async->rc == PSIONIC_L3_OK) {
            async->store->stats.last_restore_ms = elapsed_ms;
        }
        l3_mutex_unlock(&async->store->mu);
    }
    int rc = async->rc;
    psionic_secure_zero(async->tenant_key32, sizeof(async->tenant_key32));
    free(async);
    return rc;
}

int psionic_l3_sync_default_salt_key(PsionicL3Store *store, uint8_t io_master_key32[32]) {
    if (!store || !io_master_key32 || store->zdr_mode || store->encrypt_disk_cache ||
        store->is_remote_uri || !store->root_dir[0]) {
        return 0;
    }
    l3_mutex_lock(&store->mu);
    char kpath[1200];
    char tpath[1232];
    snprintf(kpath, sizeof(kpath), "%s/l3-salt.key", store->root_dir);
    snprintf(tpath, sizeof(tpath), "%s/l3-salt.key.tmp.%d", store->root_dir, (int)getpid());

    int loaded = 0;
#ifndef _WIN32
    struct stat st;
    if (lstat(kpath, &st) == 0 && S_ISREG(st.st_mode) && !S_ISLNK(st.st_mode) &&
        (int)st.st_uid == l3_getuid_int() && ((st.st_mode & 077) == 0) && st.st_size == 32) {
        FILE *fp = fopen(kpath, "rb");
        if (fp) {
            uint8_t buf[32];
            if (fread(buf, 1, 32u, fp) == 32u) {
                memcpy(io_master_key32, buf, 32u);
                loaded = 1;
            }
            psionic_secure_zero(buf, sizeof(buf));
            fclose(fp);
        }
    }
#else
    FILE *fp_r = fopen(kpath, "rb");
    if (fp_r) {
        uint8_t buf[32];
        if (fread(buf, 1, 32u, fp_r) == 32u) {
            memcpy(io_master_key32, buf, 32u);
            loaded = 1;
        }
        psionic_secure_zero(buf, sizeof(buf));
        fclose(fp_r);
    }
#endif
    if (loaded) {
        l3_mutex_unlock(&store->mu);
        return 0;
    }

    FILE *fp = psionic_fopen_0600_write(tpath);
    if (!fp) {
        l3_mutex_unlock(&store->mu);
        return -1;
    }
    int ok = (fwrite(io_master_key32, 1, 32u, fp) == 32u && fflush(fp) == 0);
    if (ok) (void)l3_fsync_fd(fileno(fp));
    if (fclose(fp) != 0) ok = 0;
    if (!ok || rename(tpath, kpath) != 0) {
        (void)unlink(tpath);
        l3_mutex_unlock(&store->mu);
        return -1;
    }
    l3_mutex_unlock(&store->mu);
    return 0;
}

/* ---- AC-09 (`psionic#1280`): `--cache-ram`-Bounded Host Prefix + Pinned DMA Staging Pool ---- */

typedef struct {
    int       valid;
    uint64_t  key_hash;
    uint64_t  salt_id;
    uint64_t  last_used_seq;
    uint32_t  readers;
    size_t    bytes;
    uint8_t  *data;
} L3RamCacheEntry;

typedef struct {
    uint32_t stage_slot;
    uint8_t *dst;
    size_t   bytes;
    int     *done_flag;
} L3DmaCopyJob;

#define L3_DMA_COPY_RING_CAP 16u

struct PsionicCacheRamPool {
    l3_mutex_t       mu;
    l3_cond_t        space_cv;
    l3_cond_t        stage_cv;
    l3_cond_t        copy_work_cv;
    l3_cond_t        copy_done_cv;
    size_t           limit_bytes;
    size_t           stage_buf_bytes;
    uint32_t         n_stage_bufs;
    void            *stage_bufs[PSIONIC_DMA_MAX_STAGE_BUFFERS];
    int              stage_mlocked[PSIONIC_DMA_MAX_STAGE_BUFFERS];
    int              stage_busy[PSIONIC_DMA_MAX_STAGE_BUFFERS];
    size_t           pinned_staging_bytes;
    size_t           external_reserved_bytes;
    size_t           in_flight_entry_bytes;
    size_t           cache_resident_bytes;
    size_t           peak_combined_bytes;
    uint64_t         lru_clock;
    uint64_t         saves_completed;
    uint64_t         hits_completed;
    uint64_t         lru_evictions;
    uint64_t         stage_acquisitions;
    uint64_t         cpu_copyout_chunks;
    uint64_t         prefaulted_pages;
    uint64_t         refused_over_budget;
    uint32_t         max_entries;
    L3RamCacheEntry *entries;
    L3DmaCopyJob     copy_ring[L3_DMA_COPY_RING_CAP];
    size_t           copy_head;
    size_t           copy_count;
    int              stopping;
    int              worker_started;
    l3_thread_t      worker_thread;
};

static size_t l3_ram_combined_locked(const PsionicCacheRamPool *p) {
    return p->pinned_staging_bytes + p->external_reserved_bytes +
           p->in_flight_entry_bytes + p->cache_resident_bytes;
}

static void l3_ram_observe_peak_locked(PsionicCacheRamPool *p) {
    size_t cur = l3_ram_combined_locked(p);
    if (cur > p->peak_combined_bytes) {
        p->peak_combined_bytes = cur;
    }
}

static void *l3_alloc_page_aligned(size_t bytes) {
    if (bytes == 0) bytes = 4096u;
#ifdef _WIN32
    return _aligned_malloc(bytes, 4096u);
#else
    size_t align = 4096u;
    long os_pg = sysconf(_SC_PAGESIZE);
    if (os_pg > (long)align && ((os_pg & (os_pg - 1L)) == 0L)) align = (size_t)os_pg;
    void *ptr = NULL;
    if (posix_memalign(&ptr, align, bytes) != 0) return NULL;
    return ptr;
#endif
}

static void l3_free_page_aligned(void *ptr) {
    if (!ptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static void l3_prefault_host_buf_best_effort(void *buf, size_t len) {
    if (!buf || len == 0) return;
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
    if (madvise(buf, len, MADV_POPULATE_WRITE) == 0) return;
#endif
    psionic_prefault_host_pages(buf, len);
}

static int l3_evict_one_lru_entry_locked(PsionicCacheRamPool *p) {
    int victim = -1;
    uint64_t best_seq = UINT64_MAX;
    for (uint32_t i = 0; i < p->max_entries; i++) {
        const L3RamCacheEntry *e = &p->entries[i];
        if (!e->valid || e->readers > 0) continue;
        if (e->last_used_seq < best_seq) {
            best_seq = e->last_used_seq;
            victim = (int)i;
        }
    }
    if (victim < 0) return 0;
    L3RamCacheEntry *ve = &p->entries[victim];
    uint8_t *old_data = ve->data;
    size_t old_bytes  = ve->bytes;
    memset(ve, 0, sizeof(*ve));
    if (p->cache_resident_bytes >= old_bytes) p->cache_resident_bytes -= old_bytes;
    else p->cache_resident_bytes = 0;
    p->lru_evictions++;
    psionic_secure_zero(old_data, old_bytes);
    l3_free_page_aligned(old_data);
    return 1;
}

static void l3_ram_copy_worker_loop(PsionicCacheRamPool *p) {
    for (;;) {
        L3DmaCopyJob job;
        l3_mutex_lock(&p->mu);
        while (!p->stopping && p->copy_count == 0u) {
            l3_cond_wait(&p->copy_work_cv, &p->mu);
        }
        if (p->copy_count == 0u) {
            l3_mutex_unlock(&p->mu);
            return;
        }
        job = p->copy_ring[p->copy_head];
        memset(&p->copy_ring[p->copy_head], 0, sizeof(p->copy_ring[p->copy_head]));
        p->copy_head = (p->copy_head + 1u) % L3_DMA_COPY_RING_CAP;
        p->copy_count--;
        l3_mutex_unlock(&p->mu);

        if (job.bytes > 0u && job.dst && job.stage_slot < p->n_stage_bufs && p->stage_bufs[job.stage_slot]) {
            memcpy(job.dst, p->stage_bufs[job.stage_slot], job.bytes);
        }

        l3_mutex_lock(&p->mu);
        if (job.stage_slot < p->n_stage_bufs) {
            p->stage_busy[job.stage_slot] = 0;
            l3_cond_signal(&p->stage_cv);
        }
        p->cpu_copyout_chunks++;
        if (job.done_flag) *job.done_flag = 1;
        l3_cond_broadcast(&p->copy_done_cv);
        l3_mutex_unlock(&p->mu);
    }
}

#ifdef _WIN32
static unsigned __stdcall l3_ram_worker_entry(void *arg) {
    l3_ram_copy_worker_loop((PsionicCacheRamPool *)arg);
    return 0;
}
#else
static void *l3_ram_worker_entry(void *arg) {
    l3_ram_copy_worker_loop((PsionicCacheRamPool *)arg);
    return NULL;
}
#endif

int psionic_cache_ram_open(const PsionicCacheRamConfig *cfg, PsionicCacheRamPool **out_pool) {
    if (!out_pool) return -1;
    *out_pool = NULL;
    if (!cfg || cfg->cache_ram_limit_bytes < 8192u) return -1;

    PsionicCacheRamPool *p = (PsionicCacheRamPool *)calloc(1, sizeof(*p));
    if (!p) return -1;
    l3_mutex_init(&p->mu);
    l3_cond_init(&p->space_cv);
    l3_cond_init(&p->stage_cv);
    l3_cond_init(&p->copy_work_cv);
    l3_cond_init(&p->copy_done_cv);

    p->limit_bytes = cfg->cache_ram_limit_bytes;
    p->max_entries = (cfg->max_entries > 0u) ? cfg->max_entries : 256u;
    if (p->max_entries > 4096u) p->max_entries = 4096u;
    p->entries = (L3RamCacheEntry *)calloc(p->max_entries, sizeof(L3RamCacheEntry));
    if (!p->entries) {
        psionic_cache_ram_close(p);
        return -1;
    }

    uint32_t want_stage = (cfg->max_stage_buffers == 0u)
        ? PSIONIC_DMA_MAX_STAGE_BUFFERS
        : cfg->max_stage_buffers;
    if (want_stage > PSIONIC_DMA_MAX_STAGE_BUFFERS) {
        want_stage = PSIONIC_DMA_MAX_STAGE_BUFFERS;
    }

    size_t max_stage_budget = (p->limit_bytes / 4u) & ~(size_t)4095u;
    if (max_stage_budget < 4096u) max_stage_budget = 4096u;
    size_t sbytes = cfg->stage_buf_bytes;
    if (sbytes == 0u) {
        sbytes = max_stage_budget / (size_t)want_stage;
        if (sbytes > 8u * 1024u * 1024u) sbytes = 8u * 1024u * 1024u;
        sbytes &= ~(size_t)4095u;
        if (sbytes < 4096u) sbytes = 4096u;
    } else {
        sbytes = (sbytes + 4095u) & ~(size_t)4095u;
        if ((size_t)want_stage * sbytes > p->limit_bytes / 2u) {
            size_t half = (p->limit_bytes / 2u) & ~(size_t)4095u;
            if (half / (size_t)want_stage >= 4096u) {
                sbytes = (half / (size_t)want_stage) & ~(size_t)4095u;
            } else if (half >= 4096u) {
                want_stage = 1u;
                sbytes = half;
            } else {
                want_stage = 0u;
            }
        }
    }

    p->stage_buf_bytes = sbytes;
    for (uint32_t b = 0; b < want_stage; b++) {
        if (p->pinned_staging_bytes + sbytes >= p->limit_bytes) break;
        void *sb = l3_alloc_page_aligned(sbytes);
        if (!sb) break;
        l3_prefault_host_buf_best_effort(sb, sbytes);
#if !defined(_WIN32)
        if (mlock(sb, sbytes) == 0) {
            p->stage_mlocked[p->n_stage_bufs] = 1;
        }
#endif
        p->stage_bufs[p->n_stage_bufs] = sb;
        p->n_stage_bufs++;
        p->pinned_staging_bytes += sbytes;
    }
    l3_ram_observe_peak_locked(p);

#ifdef _WIN32
    uintptr_t th = _beginthreadex(NULL, 0, l3_ram_worker_entry, p, 0, NULL);
    if (th == 0) {
        psionic_cache_ram_close(p);
        return -1;
    }
    p->worker_thread = (HANDLE)th;
#else
    if (pthread_create(&p->worker_thread, NULL, l3_ram_worker_entry, p) != 0) {
        psionic_cache_ram_close(p);
        return -1;
    }
#endif
    p->worker_started = 1;
    *out_pool = p;
    return 0;
}

void psionic_cache_ram_close(PsionicCacheRamPool *p) {
    if (!p) return;
    if (p->worker_started) {
        l3_mutex_lock(&p->mu);
        p->stopping = 1;
        l3_cond_broadcast(&p->copy_work_cv);
        l3_cond_broadcast(&p->space_cv);
        l3_cond_broadcast(&p->stage_cv);
        l3_mutex_unlock(&p->mu);
#ifdef _WIN32
        WaitForSingleObject(p->worker_thread, INFINITE);
        CloseHandle(p->worker_thread);
#else
        pthread_join(p->worker_thread, NULL);
#endif
        p->worker_started = 0;
    }
    if (p->entries) {
        for (uint32_t i = 0; i < p->max_entries; i++) {
            if (p->entries[i].valid && p->entries[i].data) {
                psionic_secure_zero(p->entries[i].data, p->entries[i].bytes);
                l3_free_page_aligned(p->entries[i].data);
            }
        }
        free(p->entries);
        p->entries = NULL;
    }
    for (uint32_t b = 0; b < p->n_stage_bufs; b++) {
        if (p->stage_bufs[b]) {
            psionic_secure_zero(p->stage_bufs[b], p->stage_buf_bytes);
#if !defined(_WIN32)
            if (p->stage_mlocked[b]) {
                (void)munlock(p->stage_bufs[b], p->stage_buf_bytes);
            }
#endif
            l3_free_page_aligned(p->stage_bufs[b]);
            p->stage_bufs[b] = NULL;
        }
    }
    l3_cond_destroy(&p->copy_done_cv);
    l3_cond_destroy(&p->copy_work_cv);
    l3_cond_destroy(&p->stage_cv);
    l3_cond_destroy(&p->space_cv);
    l3_mutex_destroy(&p->mu);
    free(p);
}

int psionic_cache_ram_reserve_external(void *pool_ctx, size_t bytes) {
    PsionicCacheRamPool *p = (PsionicCacheRamPool *)pool_ctx;
    if (!p) return -1;
    if (bytes == 0u) return 0;
    l3_mutex_lock(&p->mu);
    while (l3_ram_combined_locked(p) + bytes > p->limit_bytes) {
        if (!l3_evict_one_lru_entry_locked(p)) {
            p->refused_over_budget++;
            l3_mutex_unlock(&p->mu);
            return -1;
        }
    }
    p->external_reserved_bytes += bytes;
    l3_ram_observe_peak_locked(p);
    l3_mutex_unlock(&p->mu);
    return 0;
}

void psionic_cache_ram_release_external(void *pool_ctx, size_t bytes) {
    PsionicCacheRamPool *p = (PsionicCacheRamPool *)pool_ctx;
    if (!p || bytes == 0u) return;
    l3_mutex_lock(&p->mu);
    if (p->external_reserved_bytes >= bytes) p->external_reserved_bytes -= bytes;
    else p->external_reserved_bytes = 0u;
    l3_cond_broadcast(&p->space_cv);
    l3_mutex_unlock(&p->mu);
}

int psionic_cache_ram_save_staged(PsionicCacheRamPool *p,
                                  uint64_t key_hash,
                                  uint64_t salt_id,
                                  size_t total_bytes,
                                  PsionicDmaStageFillFn fill_fn,
                                  void *fill_ctx) {
    if (!p || !fill_fn || total_bytes == 0u) return PSIONIC_L3_REFUSE_SHAPE;

    l3_mutex_lock(&p->mu);
    /* Single entry + fixed <= 2 staging buffers + external pinned reservation must fit inside `--cache-ram`. */
    if (p->pinned_staging_bytes + p->external_reserved_bytes + total_bytes > p->limit_bytes) {
        p->refused_over_budget++;
        l3_mutex_unlock(&p->mu);
        return PSIONIC_L3_REFUSE_CAPACITY;
    }

    /* Wait/evict until `total_bytes` fits strictly under `p->limit_bytes` BEFORE allocating host pages,
       so even under C = 16 concurrent threads `combined_used_bytes <= limit_bytes` never spikes! */
    for (;;) {
        if (p->stopping) {
            l3_mutex_unlock(&p->mu);
            return PSIONIC_L3_ERR_IO;
        }
        if (p->pinned_staging_bytes + p->external_reserved_bytes + total_bytes > p->limit_bytes) {
            p->refused_over_budget++;
            l3_mutex_unlock(&p->mu);
            return PSIONIC_L3_REFUSE_CAPACITY;
        }
        while (l3_ram_combined_locked(p) + total_bytes > p->limit_bytes) {
            if (!l3_evict_one_lru_entry_locked(p)) break;
        }
        if (l3_ram_combined_locked(p) + total_bytes <= p->limit_bytes) {
            p->in_flight_entry_bytes += total_bytes;
            l3_ram_observe_peak_locked(p);
            break;
        }
        l3_cond_wait(&p->space_cv, &p->mu);
    }
    l3_mutex_unlock(&p->mu);

    uint8_t *entry_buf = (uint8_t *)l3_alloc_page_aligned(total_bytes);
    if (!entry_buf) {
        l3_mutex_lock(&p->mu);
        p->in_flight_entry_bytes -= total_bytes;
        l3_cond_broadcast(&p->space_cv);
        l3_mutex_unlock(&p->mu);
        return PSIONIC_L3_ERR_IO;
    }

    /* Deterministically pre-fault pageable destination pages BEFORE DMA/copy-out begins! */
    l3_prefault_host_buf_best_effort(entry_buf, total_bytes);
    uint64_t pf_pages = (uint64_t)((total_bytes + 4095u) / 4096u);

    int err_rc = 0;
    if (p->n_stage_bufs == 0u || p->stage_buf_bytes == 0u) {
        if (fill_fn(fill_ctx, entry_buf, 0u, total_bytes) != 0) err_rc = PSIONIC_L3_ERR_IO;
    } else {
        size_t off = 0u;
        while (off < total_bytes) {
            size_t chunk = (total_bytes - off > p->stage_buf_bytes) ? p->stage_buf_bytes : (total_bytes - off);
            uint32_t sslot = 0u;

            l3_mutex_lock(&p->mu);
            for (;;) {
                if (p->stopping) {
                    l3_mutex_unlock(&p->mu);
                    err_rc = PSIONIC_L3_ERR_IO;
                    break;
                }
                int found = -1;
                for (uint32_t b = 0; b < p->n_stage_bufs; b++) {
                    if (!p->stage_busy[b]) { found = (int)b; break; }
                }
                if (found >= 0) {
                    sslot = (uint32_t)found;
                    p->stage_busy[sslot] = 1;
                    p->stage_acquisitions++;
                    break;
                }
                l3_cond_wait(&p->stage_cv, &p->mu);
            }
            l3_mutex_unlock(&p->mu);
            if (err_rc != 0) break;

            int fill_rc = fill_fn(fill_ctx, p->stage_bufs[sslot], off, chunk);
            if (fill_rc != 0) {
                l3_mutex_lock(&p->mu);
                p->stage_busy[sslot] = 0;
                l3_cond_signal(&p->stage_cv);
                l3_mutex_unlock(&p->mu);
                err_rc = PSIONIC_L3_ERR_IO;
                break;
            }

            /* Hand off staging buffer `sslot` to background CPU copy-out worker -> `entry_buf + off`. */
            int chunk_done = 0;
            l3_mutex_lock(&p->mu);
            while (!p->stopping && p->copy_count >= L3_DMA_COPY_RING_CAP) {
                l3_cond_wait(&p->copy_done_cv, &p->mu);
            }
            if (p->stopping) {
                p->stage_busy[sslot] = 0;
                l3_cond_signal(&p->stage_cv);
                l3_mutex_unlock(&p->mu);
                err_rc = PSIONIC_L3_ERR_IO;
                break;
            }
            size_t tail = (p->copy_head + p->copy_count) % L3_DMA_COPY_RING_CAP;
            p->copy_ring[tail].stage_slot = sslot;
            p->copy_ring[tail].dst        = entry_buf + off;
            p->copy_ring[tail].bytes      = chunk;
            p->copy_ring[tail].done_flag  = &chunk_done;
            p->copy_count++;
            l3_cond_signal(&p->copy_work_cv);
            while (!chunk_done && !p->stopping) {
                l3_cond_wait(&p->copy_done_cv, &p->mu);
            }
            if (!chunk_done) err_rc = PSIONIC_L3_ERR_IO;
            l3_mutex_unlock(&p->mu);
            if (err_rc != 0) break;

            off += chunk;
        }
    }

    l3_mutex_lock(&p->mu);
    p->prefaulted_pages += pf_pages;
    if (err_rc != 0) {
        p->in_flight_entry_bytes -= total_bytes;
        l3_cond_broadcast(&p->space_cv);
        l3_mutex_unlock(&p->mu);
        psionic_secure_zero(entry_buf, total_bytes);
        l3_free_page_aligned(entry_buf);
        return err_rc;
    }

    /* Replace existing entry with identical `(key_hash, salt_id)` or insert into free/LRU slot. */
    int target_slot = -1;
    for (uint32_t i = 0; i < p->max_entries; i++) {
        L3RamCacheEntry *e = &p->entries[i];
        if (e->valid && e->key_hash == key_hash && e->salt_id == salt_id && e->readers == 0) {
            target_slot = (int)i;
            break;
        }
    }
    if (target_slot >= 0) {
        L3RamCacheEntry *e = &p->entries[target_slot];
        uint8_t *old_d = e->data;
        size_t old_b = e->bytes;
        if (p->cache_resident_bytes >= old_b) p->cache_resident_bytes -= old_b;
        else p->cache_resident_bytes = 0u;
        memset(e, 0, sizeof(*e));
        psionic_secure_zero(old_d, old_b);
        l3_free_page_aligned(old_d);
    } else {
        for (uint32_t i = 0; i < p->max_entries; i++) {
            if (!p->entries[i].valid) { target_slot = (int)i; break; }
        }
        while (target_slot < 0) {
            if (l3_evict_one_lru_entry_locked(p)) {
                for (uint32_t i = 0; i < p->max_entries; i++) {
                    if (!p->entries[i].valid) { target_slot = (int)i; break; }
                }
            } else if (p->stopping) {
                break;
            } else {
                l3_cond_wait(&p->space_cv, &p->mu);
                for (uint32_t i = 0; i < p->max_entries; i++) {
                    if (!p->entries[i].valid) { target_slot = (int)i; break; }
                }
            }
        }
    }

    p->in_flight_entry_bytes -= total_bytes;
    if (target_slot >= 0) {
        L3RamCacheEntry *e = &p->entries[target_slot];
        e->valid         = 1;
        e->key_hash      = key_hash;
        e->salt_id       = salt_id;
        e->last_used_seq = ++p->lru_clock;
        e->readers       = 0u;
        e->bytes         = total_bytes;
        e->data          = entry_buf;
        p->cache_resident_bytes += total_bytes;
        p->saves_completed++;
        l3_ram_observe_peak_locked(p);
        entry_buf = NULL;
    }
    l3_cond_broadcast(&p->space_cv);
    l3_mutex_unlock(&p->mu);

    if (entry_buf) {
        psionic_secure_zero(entry_buf, total_bytes);
        l3_free_page_aligned(entry_buf);
        return PSIONIC_L3_ERR_IO;
    }
    return PSIONIC_L3_OK;
}

int psionic_cache_ram_lookup(PsionicCacheRamPool *p,
                             uint64_t key_hash,
                             uint64_t salt_id,
                             void *dst_buf,
                             size_t expected_bytes) {
    if (!p || !dst_buf || expected_bytes == 0u) return -1;
    l3_mutex_lock(&p->mu);
    int hit = -1;
    for (uint32_t i = 0; i < p->max_entries; i++) {
        L3RamCacheEntry *e = &p->entries[i];
        if (e->valid && e->key_hash == key_hash && e->salt_id == salt_id && e->bytes == expected_bytes) {
            hit = (int)i;
            break;
        }
    }
    if (hit < 0) {
        l3_mutex_unlock(&p->mu);
        return -1;
    }
    L3RamCacheEntry *he = &p->entries[hit];
    he->readers++;
    he->last_used_seq = ++p->lru_clock;
    const uint8_t *src = he->data;
    l3_mutex_unlock(&p->mu);

    psionic_prefault_host_pages(dst_buf, expected_bytes);
    memcpy(dst_buf, src, expected_bytes);

    l3_mutex_lock(&p->mu);
    if (he->readers > 0u) he->readers--;
    p->hits_completed++;
    if (he->readers == 0u) l3_cond_broadcast(&p->space_cv);
    l3_mutex_unlock(&p->mu);
    return 0;
}

void psionic_cache_ram_get_stats(const PsionicCacheRamPool *p, PsionicCacheRamStats *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!p) return;
    l3_mutex_lock((l3_mutex_t *)&p->mu);
    out_stats->cache_ram_limit_bytes   = p->limit_bytes;
    out_stats->pinned_staging_bytes    = p->pinned_staging_bytes;
    out_stats->pinned_staging_count    = p->n_stage_bufs;
    out_stats->external_reserved_bytes = p->external_reserved_bytes;
    out_stats->in_flight_entry_bytes   = p->in_flight_entry_bytes;
    out_stats->cache_resident_bytes    = p->cache_resident_bytes;
    out_stats->combined_used_bytes     = l3_ram_combined_locked(p);
    out_stats->peak_combined_bytes     = p->peak_combined_bytes;
    out_stats->saves_completed         = p->saves_completed;
    out_stats->hits_completed          = p->hits_completed;
    out_stats->lru_evictions           = p->lru_evictions;
    out_stats->stage_acquisitions      = p->stage_acquisitions;
    out_stats->cpu_copyout_chunks      = p->cpu_copyout_chunks;
    out_stats->prefaulted_pages        = p->prefaulted_pages;
    out_stats->refused_over_budget     = p->refused_over_budget;
    l3_mutex_unlock((l3_mutex_t *)&p->mu);
}
