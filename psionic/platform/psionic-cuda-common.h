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

/* Blackwell sm_120 (RTX PRO 6000) & Hopper sm_90 L2 persistence window constants (96585bea)
   and Programmatic Dependent Launch (PDL / griddepcontrol) launch attributes (IE-08 / #1232). */
#define PS_CUDA_L2_PERSIST_CAP_BYTES                            (80ULL * 1024ULL * 1024ULL)
#define PS_CUDA_CU_LIMIT_PERSISTING_L2_CACHE_SIZE               6
#define PS_CUDA_CU_STREAM_ATTR_ACCESS_POLICY_WINDOW             1
#define PS_CUDA_ACCESS_PROP_NORMAL                              0
#define PS_CUDA_ACCESS_PROP_PERSISTING                          1
#define PS_CUDA_ACCESS_PROP_STREAMING                           2
/* CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION (CUDA 12.8 ABI = 6). */
#define PS_CUDA_CU_LAUNCH_ATTR_PROGRAMMATIC_STREAM_SERIALIZATION 6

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

typedef union {
    int      programmatic_stream_serialization_allowed;
    uint64_t pad[8]; /* Matches 64-byte CUlaunchAttributeValue ABI */
} PsCuLaunchAttrValue;

typedef struct {
    int                 id;
    char                pad[4];
    PsCuLaunchAttrValue value;
} PsCuLaunchAttribute;

typedef struct {
    unsigned int         gridDimX;
    unsigned int         gridDimY;
    unsigned int         gridDimZ;
    unsigned int         blockDimX;
    unsigned int         blockDimY;
    unsigned int         blockDimZ;
    unsigned int         sharedMemBytes;
    void                *hStream;
    PsCuLaunchAttribute *attrs;
    unsigned int         numAttrs;
} PsCuLaunchConfig;

typedef int (*PsCuCtxSetLimitFn)(int limit, size_t value);
typedef int (*PsCuStreamSetAttributeFn)(void *stream, int attr_id, const PsCudaStreamAttrValue *value);
typedef int (*PsCuLaunchKernelExFn)(const PsCuLaunchConfig *config, void *f, void **kernelParams, void **extra);
typedef int (*PsCuFuncSetAttributeFn)(void *hfunc, int attrib, int value);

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

/* ---- Programmatic Dependent Launch (PDL / griddepcontrol) Helpers (IE-08) ---- */

static inline PsCuLaunchKernelExFn ps_cuda_get_launch_ex_fn(void) {
    static int probed = 0;
    static PsCuLaunchKernelExFn cached = NULL;
    if (!probed) {
        void *sym = ps_cuda_resolve_driver_sym("cuLaunchKernelEx");
        if (sym) memcpy(&cached, &sym, sizeof cached);
        probed = 1;
    }
    return cached;
}

static inline int ps_cuda_pdl_available(void) {
    return ps_cuda_get_launch_ex_fn() != NULL ? 1 : 0;
}

static inline PcStatus ps_cuda_set_max_dyn_smem(PcKernel kernel, unsigned int dyn_bytes) {
    if (!kernel || dyn_bytes == 0u) return PC_OK;
    void *sym = ps_cuda_resolve_driver_sym("cuFuncSetAttribute");
    if (!sym) return PC_ABSENT;
    PsCuFuncSetAttributeFn fn = NULL;
    memcpy(&fn, &sym, sizeof fn);
    /* CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8 */
    return fn(kernel, 8, (int)dyn_bytes) == 0 ? PC_OK : PC_DRIVER;
}

static inline PcStatus ps_cuda_launch_groups_pdl_smem(PcKernel kernel, int64_t groups, int threads,
                                                      unsigned int smem_bytes,
                                                      const PcArg *args, int count, PcStream stream,
                                                      int enable_pdl) {
    if (!enable_pdl || pc_prof_active()) {
        return pc_launch_groups_smem(kernel, groups, threads, smem_bytes, args, count, stream);
    }
    PsCuLaunchKernelExFn fn_ex = ps_cuda_get_launch_ex_fn();
    if (!fn_ex) {
        return pc_launch_groups_smem(kernel, groups, threads, smem_bytes, args, count, stream);
    }
    if (!kernel || groups < 0 || groups > 2147483647LL ||
        threads < 32 || threads > 1024 || (threads % 32) != 0 ||
        count < 0 || count > 79 || (count && !args)) {
        return PC_ARGUMENT;
    }
    if (groups == 0) return PC_OK;

    typedef struct { uint64_t data; int64_t count; } PsCuViewArg;
    typedef union { int64_t i; uint32_t u; float f; double d; PsCuViewArg v; } PsCuSlot;
    PsCuSlot slot[80];
    void *pointers[80];
    slot[0].i = groups;
    pointers[0] = &slot[0].i;
    for (int k = 0; k < count; k++) {
        const PcArg *a = &args[k];
        switch (a->kind) {
            case PC_ARG_INT: slot[k + 1].i = a->i; pointers[k + 1] = &slot[k + 1].i; break;
            case PC_ARG_U32:
                if (a->i < 0 || a->i > 4294967295LL) return PC_ARGUMENT;
                slot[k + 1].u = (uint32_t)a->i;
                pointers[k + 1] = &slot[k + 1].u;
                break;
            case PC_ARG_F32: slot[k + 1].f = (float)a->f; pointers[k + 1] = &slot[k + 1].f; break;
            case PC_ARG_F64: slot[k + 1].d = a->f; pointers[k + 1] = &slot[k + 1].d; break;
            case PC_ARG_VIEW:
                if (a->count < 0) return PC_ARGUMENT;
                slot[k + 1].v.data  = a->data;
                slot[k + 1].v.count = a->count;
                pointers[k + 1] = &slot[k + 1].v;
                break;
            default: return PC_ARGUMENT;
        }
    }

    PsCuLaunchAttribute attr;
    memset(&attr, 0, sizeof attr);
    attr.id = PS_CUDA_CU_LAUNCH_ATTR_PROGRAMMATIC_STREAM_SERIALIZATION;
    attr.value.programmatic_stream_serialization_allowed = 1;

    PsCuLaunchConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.gridDimX       = (unsigned int)groups;
    cfg.gridDimY       = 1u;
    cfg.gridDimZ       = 1u;
    cfg.blockDimX      = (unsigned int)threads;
    cfg.blockDimY      = 1u;
    cfg.blockDimZ      = 1u;
    cfg.sharedMemBytes = smem_bytes;
    cfg.hStream        = stream;
    cfg.attrs          = &attr;
    cfg.numAttrs       = 1u;

    int rc = fn_ex(&cfg, kernel, pointers, NULL);
    if (rc != 0) {
        return pc_launch_groups_smem(kernel, groups, threads, smem_bytes, args, count, stream);
    }
    return PC_OK;
}

static inline PcStatus ps_cuda_launch_groups_pdl(PcKernel kernel, int64_t groups, int threads,
                                                 const PcArg *args, int count, PcStream stream,
                                                 int enable_pdl) {
    return ps_cuda_launch_groups_pdl_smem(kernel, groups, threads, 0u, args, count, stream, enable_pdl);
}

/* ---- Multi-Slot CUDA Graph Buckets (B = 1, 2, 4, 8, 16, 32) ---- */

typedef struct {
    PcGraph  graphs[PS_CUDA_GRAPH_BUCKET_COUNT];
    uint64_t graph_gen[PS_CUDA_GRAPH_BUCKET_COUNT];
    uint64_t current_gen;
    uint64_t hits;
    uint64_t misses;
    uint64_t invalidations;
    int      pdl_enabled;
    uint64_t pdl_launches;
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
