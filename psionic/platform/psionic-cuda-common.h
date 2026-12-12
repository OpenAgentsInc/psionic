/* Firm reason: 5 (header-only C11 CUDA/Blackwell sm_120 L2 pinning, multi-slot graph buckets, and ZDR device zeroing helpers shared by qwen4-cuda.c and inkling-cuda.c). */
#ifndef PSIONIC_CUDA_COMMON_H
#define PSIONIC_CUDA_COMMON_H

#include "cuda-host.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Blackwell sm_120 (RTX PRO 6000) & Hopper sm_90 L2 persistence window constants (96585bea). */
#define PS_CUDA_L2_PERSIST_CAP_BYTES               (80ULL * 1024ULL * 1024ULL)
#define PS_CUDA_CU_LIMIT_PERSISTING_L2_CACHE_SIZE  6
#define PS_CUDA_CU_STREAM_ATTR_ACCESS_POLICY_WINDOW 1
#define PS_CUDA_ACCESS_PROP_NORMAL                 0
#define PS_CUDA_ACCESS_PROP_PERSISTING             1
#define PS_CUDA_ACCESS_PROP_STREAMING              2

/* Fixed multi-slot CUDA Graph buckets: B = 1, 2, 4, 8, 16, 32. */
#define PS_CUDA_GRAPH_BUCKET_COUNT 6
#define PS_CUDA_GRAPH_MAX_SLOTS    32

typedef struct {
    void  *base_ptr;
    size_t num_bytes;
    float  hit_ratio;
    int    hit_prop;
    int    miss_prop;
} PsCudaAccessPolicyWindow;

typedef union {
    PsCudaAccessPolicyWindow access_policy_window;
    uint64_t                 pad[8]; /* Matches 64-byte CUstreamAttrValue ABI */
} PsCudaStreamAttrValue;

typedef int (*PsCuCtxSetLimitFn)(int limit, size_t value);
typedef int (*PsCuStreamSetAttributeFn)(void *stream, int attr_id, const PsCudaStreamAttrValue *value);

static inline void *ps_cuda_resolve_driver_sym(const char *sym_name) {
    if (!sym_name) return NULL;
#ifdef _WIN32
    HMODULE mod = GetModuleHandleA("nvcuda.dll");
    if (!mod) return NULL;
    return (void *)GetProcAddress(mod, sym_name);
#else
    void *handle = NULL;
#ifdef RTLD_NOLOAD
    handle = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!handle) handle = dlopen("libcuda.so", RTLD_NOW | RTLD_NOLOAD);
    if (!handle) handle = dlopen("/usr/lib/x86_64-linux-gnu/libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!handle) handle = dlopen("/usr/lib64/libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
#endif
    if (!handle) return NULL;
    void *sym = dlsym(handle, sym_name);
    dlclose(handle);
    return sym;
#endif
}

/* Pin a hot device address range (e.g. embeddings, unembed, MoE routers) into Blackwell/Hopper
   persisting L2 cache (capped at 80 MiB). Safe no-op returning PC_ABSENT if libcuda is not loaded. */
static inline PcStatus ps_cuda_pin_l2_window(PcStream stream, PcBuffer base_ptr, size_t num_bytes,
                                             float hit_ratio, size_t persist_limit_bytes) {
    if (!stream || base_ptr == 0 || num_bytes == 0) return PC_ARGUMENT;
    if (hit_ratio < 0.0f) hit_ratio = 0.0f;
    if (hit_ratio > 1.0f) hit_ratio = 1.0f;
    if (persist_limit_bytes > PS_CUDA_L2_PERSIST_CAP_BYTES) {
        persist_limit_bytes = PS_CUDA_L2_PERSIST_CAP_BYTES;
    }

    void *set_limit_sym = ps_cuda_resolve_driver_sym("cuCtxSetLimit");
    void *set_attr_sym  = ps_cuda_resolve_driver_sym("cuStreamSetAttribute");
    if (!set_attr_sym) set_attr_sym = ps_cuda_resolve_driver_sym("cuStreamSetAttribute_v2");
    if (!set_limit_sym && !set_attr_sym) return PC_ABSENT;

    if (set_limit_sym && persist_limit_bytes > 0) {
        PsCuCtxSetLimitFn fn_limit = NULL;
        memcpy(&fn_limit, &set_limit_sym, sizeof fn_limit);
        if (fn_limit(PS_CUDA_CU_LIMIT_PERSISTING_L2_CACHE_SIZE, persist_limit_bytes) != 0) {
            return PC_DRIVER;
        }
    }
    if (set_attr_sym) {
        PsCuStreamSetAttributeFn fn_attr = NULL;
        memcpy(&fn_attr, &set_attr_sym, sizeof fn_attr);
        PsCudaStreamAttrValue val;
        memset(&val, 0, sizeof val);
        val.access_policy_window.base_ptr  = (void *)(uintptr_t)base_ptr;
        val.access_policy_window.num_bytes = num_bytes;
        val.access_policy_window.hit_ratio = hit_ratio;
        val.access_policy_window.hit_prop  = PS_CUDA_ACCESS_PROP_PERSISTING;
        val.access_policy_window.miss_prop = PS_CUDA_ACCESS_PROP_NORMAL;
        if (fn_attr(stream, PS_CUDA_CU_STREAM_ATTR_ACCESS_POLICY_WINDOW, &val) != 0) {
            return PC_DRIVER;
        }
    }
    return PC_OK;
}

static inline PcStatus ps_cuda_unpin_l2_window(PcStream stream) {
    if (!stream) return PC_ARGUMENT;
    void *set_attr_sym = ps_cuda_resolve_driver_sym("cuStreamSetAttribute");
    if (!set_attr_sym) set_attr_sym = ps_cuda_resolve_driver_sym("cuStreamSetAttribute_v2");
    if (!set_attr_sym) return PC_ABSENT;
    PsCuStreamSetAttributeFn fn_attr = NULL;
    memcpy(&fn_attr, &set_attr_sym, sizeof fn_attr);
    PsCudaStreamAttrValue val;
    memset(&val, 0, sizeof val);
    val.access_policy_window.base_ptr  = NULL;
    val.access_policy_window.num_bytes = 0;
    val.access_policy_window.hit_ratio = 0.0f;
    val.access_policy_window.hit_prop  = PS_CUDA_ACCESS_PROP_NORMAL;
    val.access_policy_window.miss_prop = PS_CUDA_ACCESS_PROP_NORMAL;
    return fn_attr(stream, PS_CUDA_CU_STREAM_ATTR_ACCESS_POLICY_WINDOW, &val) == 0 ? PC_OK : PC_DRIVER;
}

/* ---- Multi-Slot CUDA Graph Buckets (B = 1, 2, 4, 8, 16, 32) ---- */

typedef struct {
    PcGraph  graphs[PS_CUDA_GRAPH_BUCKET_COUNT];
    uint64_t graph_gen[PS_CUDA_GRAPH_BUCKET_COUNT];
    uint64_t current_gen;
    uint64_t hits;
    uint64_t misses;
    uint64_t invalidations;
} PsMultiSlotGraphBucket;

static inline int ps_cuda_graph_bucket_size(int bucket_idx) {
    static const int sizes[PS_CUDA_GRAPH_BUCKET_COUNT] = { 1, 2, 4, 8, 16, 32 };
    if (bucket_idx < 0 || bucket_idx >= PS_CUDA_GRAPH_BUCKET_COUNT) return 0;
    return sizes[bucket_idx];
}

static inline int ps_cuda_graph_bucket_index(int n_slots) {
    if (n_slots < 1 || n_slots > PS_CUDA_GRAPH_MAX_SLOTS) return -1;
    if (n_slots <= 1) return 0;
    if (n_slots <= 2) return 1;
    if (n_slots <= 4) return 2;
    if (n_slots <= 8) return 3;
    if (n_slots <= 16) return 4;
    return 5;
}

static inline void ps_cuda_graph_bucket_init(PsMultiSlotGraphBucket *b) {
    if (!b) return;
    memset(b, 0, sizeof *b);
    b->current_gen = 1ULL;
}

static inline PcGraph ps_cuda_graph_bucket_lookup(PsMultiSlotGraphBucket *b, int n_slots,
                                                  int *out_bucket_size) {
    if (out_bucket_size) *out_bucket_size = 0;
    if (!b) return NULL;
    int idx = ps_cuda_graph_bucket_index(n_slots);
    if (idx < 0) return NULL;
    if (out_bucket_size) *out_bucket_size = ps_cuda_graph_bucket_size(idx);
    if (b->graphs[idx] && b->graph_gen[idx] == b->current_gen) {
        b->hits++;
        return b->graphs[idx];
    }
    b->misses++;
    return NULL;
}

static inline int ps_cuda_graph_bucket_store(PsMultiSlotGraphBucket *b, int n_slots,
                                             PcGraph graph, PcGraph *out_replaced) {
    if (out_replaced) *out_replaced = NULL;
    if (!b) return -1;
    int idx = ps_cuda_graph_bucket_index(n_slots);
    if (idx < 0) return -1;
    if (out_replaced) *out_replaced = b->graphs[idx];
    b->graphs[idx]    = graph;
    b->graph_gen[idx] = graph ? b->current_gen : 0ULL;
    return idx;
}

static inline void ps_cuda_graph_bucket_invalidate(PsMultiSlotGraphBucket *b,
                                                   PcStatus (*free_fn)(PcGraph)) {
    if (!b) return;
    for (int i = 0; i < PS_CUDA_GRAPH_BUCKET_COUNT; i++) {
        if (b->graphs[i]) {
            if (free_fn) (void)free_fn(b->graphs[i]);
            b->graphs[i] = NULL;
        }
        b->graph_gen[i] = 0ULL;
    }
    b->current_gen++;
    if (b->current_gen == 0ULL) b->current_gen = 1ULL;
    b->invalidations++;
}

/* ---- ZDR Device & Host Memory Zeroing Helpers (#1213) ---- */

static inline void ps_cuda_secure_zero_host(void *ptr, size_t nbytes) {
    if (!ptr || nbytes == 0) return;
    volatile uint8_t *vp = (volatile uint8_t *)ptr;
    for (size_t i = 0; i < nbytes; i++) vp[i] = 0u;
}

/* Zero [base + offset_bytes, base + offset_bytes + nbytes) on device using pc_fill + tail upload. */
static inline PcStatus ps_cuda_zero_device_range(PcBuffer base, size_t offset_bytes,
                                                 size_t nbytes, PcStream stream) {
    if (base == 0) return PC_OK;
    if (nbytes == 0) return PC_OK;
    PcBuffer dst = base + (uint64_t)offset_bytes;
    size_t words = nbytes / 4u;
    size_t rem   = nbytes & 3u;
    if (words > 0) {
        PcStatus st = pc_fill(dst, 0u, words, stream);
        if (st != PC_OK) return st;
    }
    if (rem > 0) {
        static const uint8_t zeros[4] = { 0u, 0u, 0u, 0u };
        PcStatus st = pc_upload(dst + (uint64_t)(words * 4u), zeros, rem, stream);
        if (st != PC_OK) return st;
    }
    return PC_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* PSIONIC_CUDA_COMMON_H */
