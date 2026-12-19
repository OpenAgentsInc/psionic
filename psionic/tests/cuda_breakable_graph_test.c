/* Deterministic unit + ASan/UBSan + optional real-GPU test for Breakable Prefill CUDA Graphs
   (`PcBreakableGraph`) and single-buffer `PcGraphSharedOutput` logits sharing (#1270):
     1. Build mock driver/NVML library:
          cc -std=c11 -O2 -Wall -Wextra -Werror -DBUILD_MOCK_LIB -shared -fPIC \
             psionic/tests/cuda_breakable_graph_test.c -o /tmp/libmock_bg.so
     2. Build test runner:
          cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
             -Ipsionic/platform psionic/tests/cuda_breakable_graph_test.c \
             psionic/platform/cuda-host.c psionic/platform/cuda-cc-worker.c \
             psionic/platform/cuda-breakable-graph.c -ldl -lpthread -o /tmp/cuda_breakable_graph_test
     3. Run deterministic mock suite:
          /tmp/cuda_breakable_graph_test --mock-lib /tmp/libmock_bg.so
     4. Optional real-GPU benchmark & 0-diff parity suite (< 8 MiB VRAM):
          /tmp/cuda_breakable_graph_test --real-gpu
*/
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef BUILD_MOCK_LIB

#include <pthread.h>

typedef int   CUresult;
typedef int   CUdevice;
typedef void *CUcontext;

typedef struct {
    unsigned int version;
    unsigned int environment;
    unsigned int ccFeature;
    unsigned int devToolsMode;
    unsigned int multiGpuMode;
} MockNvmlSettingsV1;

typedef struct {
    int      op;
    uint64_t dst;
    uint64_t src;
    size_t   count;
    uint32_t val;
} MockGraphNode;

typedef struct {
    int           id;
    int           capturing;
    size_t        captured_nodes;
    int           recorded_ops[256];
    MockGraphNode recorded_nodes[256];
} MockStream;

typedef struct {
    int recorded;
} MockEvent;

typedef struct {
    int           tag;
    size_t        n_nodes;
    int           ops[256];
    MockGraphNode nodes[256];
} MockGraph;

typedef struct {
    int           exec_id;
    size_t        n_nodes;
    int           ops[256];
    MockGraphNode nodes[256];
} MockGraphExec;

typedef struct {
    char name[64];
    int  op_code;
} MockKernel;

typedef struct {
    MockKernel kernels[8];
} MockModule;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_begin_capture_calls  = 0;
static uint64_t g_end_capture_calls    = 0;
static uint64_t g_instantiate_calls    = 0;
static uint64_t g_graph_launch_calls   = 0;
static uint64_t g_graph_destroy_calls  = 0;
static uint64_t g_exec_destroy_calls   = 0;
static uint64_t g_mempool_trim_calls   = 0;
static uint64_t g_graph_trim_calls     = 0;
static uint64_t g_mem_alloc_calls      = 0;
static uint64_t g_mem_free_calls       = 0;
static int      g_trim_during_capture  = 0;
static int      g_fail_instantiate_nth = -1;
static int      g_next_exec_id         = 1;
static int      g_trace[512];
static size_t   g_trace_len            = 0;
static int      g_dummy_pool_token     = 77;

static void mock_push_trace_locked(int code) {
    if (g_trace_len < sizeof(g_trace) / sizeof(g_trace[0])) {
        g_trace[g_trace_len++] = code;
    }
}

void mock_bg_reset(void) {
    pthread_mutex_lock(&g_mu);
    g_begin_capture_calls  = 0;
    g_end_capture_calls    = 0;
    g_instantiate_calls    = 0;
    g_graph_launch_calls   = 0;
    g_graph_destroy_calls  = 0;
    g_exec_destroy_calls   = 0;
    g_mempool_trim_calls   = 0;
    g_graph_trim_calls     = 0;
    g_mem_alloc_calls      = 0;
    g_mem_free_calls       = 0;
    g_trim_during_capture  = 0;
    g_fail_instantiate_nth = -1;
    g_next_exec_id         = 1;
    g_trace_len            = 0;
    pthread_mutex_unlock(&g_mu);
}

void mock_bg_record_eager_tag(int code) {
    pthread_mutex_lock(&g_mu);
    mock_push_trace_locked(code);
    pthread_mutex_unlock(&g_mu);
}

void mock_bg_set_fail_instantiate_nth(int nth) {
    pthread_mutex_lock(&g_mu);
    g_fail_instantiate_nth = nth;
    pthread_mutex_unlock(&g_mu);
}

size_t mock_bg_copy_trace(int *out, size_t cap) {
    pthread_mutex_lock(&g_mu);
    size_t n = g_trace_len < cap ? g_trace_len : cap;
    if (n > 0 && out) memcpy(out, g_trace, n * sizeof(int));
    pthread_mutex_unlock(&g_mu);
    return n;
}

void mock_bg_clear_trace(void) {
    pthread_mutex_lock(&g_mu);
    g_trace_len = 0;
    pthread_mutex_unlock(&g_mu);
}

uint64_t mock_bg_get_begin_captures(void) { pthread_mutex_lock(&g_mu); uint64_t v = g_begin_capture_calls; pthread_mutex_unlock(&g_mu); return v; }
uint64_t mock_bg_get_end_captures(void)   { pthread_mutex_lock(&g_mu); uint64_t v = g_end_capture_calls;   pthread_mutex_unlock(&g_mu); return v; }
uint64_t mock_bg_get_instantiates(void)   { pthread_mutex_lock(&g_mu); uint64_t v = g_instantiate_calls;   pthread_mutex_unlock(&g_mu); return v; }
uint64_t mock_bg_get_graph_launches(void) { pthread_mutex_lock(&g_mu); uint64_t v = g_graph_launch_calls;  pthread_mutex_unlock(&g_mu); return v; }
uint64_t mock_bg_get_graph_destroys(void) { pthread_mutex_lock(&g_mu); uint64_t v = g_graph_destroy_calls; pthread_mutex_unlock(&g_mu); return v; }
uint64_t mock_bg_get_exec_destroys(void)  { pthread_mutex_lock(&g_mu); uint64_t v = g_exec_destroy_calls;  pthread_mutex_unlock(&g_mu); return v; }
uint64_t mock_bg_get_mempool_trims(void)  { pthread_mutex_lock(&g_mu); uint64_t v = g_mempool_trim_calls;  pthread_mutex_unlock(&g_mu); return v; }
uint64_t mock_bg_get_graph_trims(void)    { pthread_mutex_lock(&g_mu); uint64_t v = g_graph_trim_calls;    pthread_mutex_unlock(&g_mu); return v; }
uint64_t mock_bg_get_mem_allocs(void)     { pthread_mutex_lock(&g_mu); uint64_t v = g_mem_alloc_calls;     pthread_mutex_unlock(&g_mu); return v; }
uint64_t mock_bg_get_mem_frees(void)      { pthread_mutex_lock(&g_mu); uint64_t v = g_mem_free_calls;      pthread_mutex_unlock(&g_mu); return v; }
int      mock_bg_get_trim_in_cap(void)    { pthread_mutex_lock(&g_mu); int v = g_trim_during_capture;      pthread_mutex_unlock(&g_mu); return v; }

int nvmlInit_v2(void) { return 0; }
int nvmlShutdown(void) { return 0; }
int nvmlSystemGetConfComputeSettings(MockNvmlSettingsV1 *s) {
    if (!s) return 1;
    s->ccFeature = 0;
    s->multiGpuMode = 0;
    return 0;
}

CUresult cuInit(unsigned flags) { (void)flags; return 0; }
CUresult cuDriverGetVersion(int *v) { if (v) *v = 12090; return 0; }
CUresult cuDeviceGetCount(int *c) { if (c) *c = 1; return 0; }
CUresult cuDeviceGet(CUdevice *d, int ord) { if (d) *d = ord; return 0; }
CUresult cuDeviceGetName(char *name, int len, CUdevice d) {
    (void)d;
    if (name && len > 0) snprintf(name, (size_t)len, "Mock RTX Breakable GPU");
    return 0;
}
CUresult cuDeviceGetAttribute(int *val, int attr, CUdevice d) {
    (void)d;
    if (!val) return 1;
    switch (attr) {
        case 75: *val = 8; break;
        case 76: *val = 9; break;
        case 16: *val = 76; break;
        case 1:  *val = 1024; break;
        case 8:  *val = 49152; break;
        case 38: *val = 67108864; break;
        default: *val = 1; break;
    }
    return 0;
}
CUresult cuDevicePrimaryCtxRetain(CUcontext *ctx, CUdevice d) {
    (void)d;
    if (ctx) *ctx = (void *)(uintptr_t)0xBEEFCAFEULL;
    return 0;
}
CUresult cuDevicePrimaryCtxRelease_v2(CUdevice d) { (void)d; return 0; }
CUresult cuDevicePrimaryCtxReset_v2(CUdevice d) { (void)d; return 0; }
CUresult cuCtxSetCurrent(CUcontext c) { (void)c; return 0; }
CUresult cuCtxSynchronize(void) { return 0; }
CUresult cuMemGetInfo_v2(size_t *f, size_t *t) {
    if (f) *f = 16ULL << 30;
    if (t) *t = 24ULL << 30;
    return 0;
}
CUresult cuModuleLoadDataEx(void **mod, const void *img, unsigned nopt, void *opts, void **vals) {
    (void)img; (void)nopt; (void)opts; (void)vals;
    MockModule *m = (MockModule *)calloc(1, sizeof(*m));
    if (!m) return 2;
    for (int i = 0; i < 8; i++) {
        snprintf(m->kernels[i].name, sizeof(m->kernels[i].name), "k_%d", i);
        m->kernels[i].op_code = 100 + i;
    }
    *mod = m;
    return 0;
}
CUresult cuModuleUnload(void *mod) { free(mod); return 0; }
CUresult cuModuleGetFunction(void **fn, void *mod, const char *name) {
    MockModule *m = (MockModule *)mod;
    if (!m || !fn || !name) return 1;
    int idx = (name[0] == 'k' && name[1] == '_' && name[2] >= '0' && name[2] <= '7') ? (name[2] - '0') : 0;
    *fn = &m->kernels[idx];
    return 0;
}
CUresult cuMemAlloc_v2(uint64_t *dptr, size_t bytes) {
    void *p = calloc(1, bytes > 0 ? bytes : 16u);
    if (!p) return 2;
    pthread_mutex_lock(&g_mu);
    g_mem_alloc_calls++;
    pthread_mutex_unlock(&g_mu);
    *dptr = (uint64_t)(uintptr_t)p;
    return 0;
}
CUresult cuMemFree_v2(uint64_t dptr) {
    if (dptr) {
        pthread_mutex_lock(&g_mu);
        g_mem_free_calls++;
        pthread_mutex_unlock(&g_mu);
        free((void *)(uintptr_t)dptr);
    }
    return 0;
}
CUresult cuMemAllocHost_v2(void **pp, size_t bytes) {
    *pp = calloc(1, bytes > 0 ? bytes : 16u);
    return *pp ? 0 : 2;
}
CUresult cuMemFreeHost(void *p) { free(p); return 0; }
CUresult cuMemcpyHtoDAsync_v2(uint64_t dst, const void *src, size_t bytes, void *st) {
    MockStream *ms = (MockStream *)st;
    if (ms && ms->capturing) {
        if (ms->captured_nodes < 256) {
            ms->recorded_ops[ms->captured_nodes] = 900;
            memset(&ms->recorded_nodes[ms->captured_nodes], 0, sizeof(MockGraphNode));
            ms->recorded_nodes[ms->captured_nodes].op = 900;
        }
        ms->captured_nodes++;
        return 0;
    }
    if (dst && src && bytes) memcpy((void *)(uintptr_t)dst, src, bytes);
    return 0;
}
CUresult cuMemcpyDtoHAsync_v2(void *dst, uint64_t src, size_t bytes, void *st) {
    MockStream *ms = (MockStream *)st;
    if (ms && ms->capturing) return 901; /* illegal D2H during stream capture */
    if (dst && src && bytes) memcpy(dst, (const void *)(uintptr_t)src, bytes);
    return 0;
}
CUresult cuMemcpyDtoDAsync_v2(uint64_t dst, uint64_t src, size_t bytes, void *st) {
    MockStream *ms = (MockStream *)st;
    if (ms && ms->capturing) {
        if (ms->captured_nodes < 256) {
            ms->recorded_ops[ms->captured_nodes] = 901;
            ms->recorded_nodes[ms->captured_nodes] = (MockGraphNode){ 901, dst, src, bytes, 0u };
        }
        ms->captured_nodes++;
        return 0;
    }
    if (dst && src && bytes) memmove((void *)(uintptr_t)dst, (const void *)(uintptr_t)src, bytes);
    return 0;
}
CUresult cuMemsetD32Async(uint64_t dst, unsigned val, size_t words, void *st) {
    MockStream *ms = (MockStream *)st;
    if (ms && ms->capturing) {
        if (ms->captured_nodes < 256) {
            ms->recorded_ops[ms->captured_nodes] = 902;
            ms->recorded_nodes[ms->captured_nodes] = (MockGraphNode){ 902, dst, 0u, words, (uint32_t)val };
        }
        ms->captured_nodes++;
        return 0;
    }
    uint32_t *p = (uint32_t *)(uintptr_t)dst;
    for (size_t i = 0; i < words; i++) p[i] = val;
    return 0;
}
CUresult cuStreamCreate(void **st, unsigned flags) {
    (void)flags;
    MockStream *ms = (MockStream *)calloc(1, sizeof(*ms));
    if (!ms) return 2;
    *st = ms;
    return 0;
}
CUresult cuStreamSynchronize(void *st) {
    MockStream *ms = (MockStream *)st;
    if (ms && ms->capturing) return 900;
    return 0;
}
CUresult cuStreamDestroy_v2(void *st) { free(st); return 0; }
CUresult cuStreamBeginCapture_v2(void *st, int mode) {
    (void)mode;
    MockStream *ms = (MockStream *)st;
    if (!ms || ms->capturing) return 900;
    ms->capturing      = 1;
    ms->captured_nodes = 0;
    pthread_mutex_lock(&g_mu);
    g_begin_capture_calls++;
    pthread_mutex_unlock(&g_mu);
    return 0;
}
CUresult cuStreamEndCapture(void *st, void **out_graph) {
    MockStream *ms = (MockStream *)st;
    if (!ms || !ms->capturing || !out_graph) return 900;
    ms->capturing = 0;
    MockGraph *g = (MockGraph *)calloc(1, sizeof(*g));
    if (!g) return 2;
    g->n_nodes = ms->captured_nodes;
    size_t cpy = g->n_nodes < 256 ? g->n_nodes : 256;
    if (cpy > 0) {
        memcpy(g->ops, ms->recorded_ops, cpy * sizeof(int));
        memcpy(g->nodes, ms->recorded_nodes, cpy * sizeof(MockGraphNode));
    }
    pthread_mutex_lock(&g_mu);
    g_end_capture_calls++;
    pthread_mutex_unlock(&g_mu);
    *out_graph = g;
    return 0;
}
CUresult cuGraphGetNodes(void *graph, void **nodes, size_t *num_nodes) {
    MockGraph *g = (MockGraph *)graph;
    if (!g || !num_nodes) return 1;
    (void)nodes;
    *num_nodes = g->n_nodes;
    return 0;
}
CUresult cuGraphInstantiateWithFlags(void **out_exec, void *graph, unsigned long long flags) {
    (void)flags;
    MockGraph *g = (MockGraph *)graph;
    if (!g || !out_exec) return 1;
    pthread_mutex_lock(&g_mu);
    uint64_t call_no = ++g_instantiate_calls;
    int fail_now = (g_fail_instantiate_nth > 0 && (uint64_t)g_fail_instantiate_nth == call_no) ? 1 : 0;
    int eid = fail_now ? 0 : g_next_exec_id++;
    pthread_mutex_unlock(&g_mu);
    if (fail_now) return 2; /* CUDA_ERROR_OUT_OF_MEMORY */
    MockGraphExec *ex = (MockGraphExec *)calloc(1, sizeof(*ex));
    if (!ex) return 2;
    ex->exec_id = eid;
    ex->n_nodes = g->n_nodes;
    size_t cpy  = g->n_nodes < 256 ? g->n_nodes : 256;
    if (cpy > 0) {
        memcpy(ex->ops, g->ops, cpy * sizeof(int));
        memcpy(ex->nodes, g->nodes, cpy * sizeof(MockGraphNode));
    }
    *out_exec = ex;
    return 0;
}
CUresult cuGraphCreate(void **out, unsigned flags) {
    (void)flags;
    *out = calloc(1, sizeof(MockGraph));
    return *out ? 0 : 2;
}
CUresult cuGraphAddKernelNode(void **n, void *g, const void *const *d, size_t nd, const void *p) {
    (void)g; (void)d; (void)nd; (void)p;
    if (n) *n = (void *)(uintptr_t)1;
    return 0;
}
CUresult cuGraphExecKernelNodeSetParams(void *e, void *n, const void *p) {
    (void)e; (void)n; (void)p;
    return 0;
}
CUresult cuGraphLaunch(void *exec, void *st) {
    MockGraphExec *ex = (MockGraphExec *)exec;
    MockStream *ms = (MockStream *)st;
    if (!ex || (ms && ms->capturing)) return 900;
    for (size_t i = 0; i < ex->n_nodes && i < 256; i++) {
        const MockGraphNode *nd = &ex->nodes[i];
        if (nd->op == 901 && nd->dst && nd->src && nd->count) {
            memmove((void *)(uintptr_t)nd->dst, (const void *)(uintptr_t)nd->src, nd->count);
        } else if (nd->op == 902 && nd->dst && nd->count) {
            uint32_t *p = (uint32_t *)(uintptr_t)nd->dst;
            for (size_t k = 0; k < nd->count; k++) p[k] = nd->val;
        }
    }
    pthread_mutex_lock(&g_mu);
    g_graph_launch_calls++;
    mock_push_trace_locked(1000 + ex->exec_id);
    for (size_t i = 0; i < ex->n_nodes && i < 256; i++) {
        mock_push_trace_locked(ex->ops[i]);
    }
    pthread_mutex_unlock(&g_mu);
    return 0;
}
CUresult cuGraphDestroy(void *g) {
    if (g) {
        pthread_mutex_lock(&g_mu);
        g_graph_destroy_calls++;
        pthread_mutex_unlock(&g_mu);
        free(g);
    }
    return 0;
}
CUresult cuGraphExecDestroy(void *ex) {
    if (ex) {
        pthread_mutex_lock(&g_mu);
        g_exec_destroy_calls++;
        pthread_mutex_unlock(&g_mu);
        free(ex);
    }
    return 0;
}
CUresult cuDeviceGetDefaultMemPool(void **pool_out, CUdevice d) {
    (void)d;
    if (!pool_out) return 1;
    *pool_out = &g_dummy_pool_token;
    return 0;
}
CUresult cuMemPoolTrimTo(void *pool, size_t min_bytes) {
    (void)pool; (void)min_bytes;
    pthread_mutex_lock(&g_mu);
    g_mempool_trim_calls++;
    pthread_mutex_unlock(&g_mu);
    return 0;
}
CUresult cuDeviceGraphMemTrim(CUdevice d) {
    (void)d;
    pthread_mutex_lock(&g_mu);
    g_graph_trim_calls++;
    pthread_mutex_unlock(&g_mu);
    return 0;
}
CUresult cuEventCreate(void **ev, unsigned flags) {
    (void)flags;
    *ev = calloc(1, sizeof(MockEvent));
    return *ev ? 0 : 2;
}
CUresult cuEventDestroy_v2(void *ev) { free(ev); return 0; }
CUresult cuEventRecord(void *ev, void *st) {
    (void)st;
    if (ev) ((MockEvent *)ev)->recorded = 1;
    return 0;
}
CUresult cuEventSynchronize(void *ev) { (void)ev; return 0; }
CUresult cuStreamWaitEvent(void *st, void *ev, unsigned flags) { (void)st; (void)ev; (void)flags; return 0; }
CUresult cuEventElapsedTime_v2(float *ms, void *a, void *b) { (void)a; (void)b; if (ms) *ms = 0.1f; return 0; }
CUresult cuLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz,
                        unsigned bx, unsigned by, unsigned bz,
                        unsigned smem, void *st, void **params, void **extra) {
    (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)smem; (void)params; (void)extra;
    MockKernel *mk = (MockKernel *)f;
    MockStream *ms = (MockStream *)st;
    int code = mk ? mk->op_code : 199;
    if (ms && ms->capturing) {
        if (ms->captured_nodes < 256) {
            ms->recorded_ops[ms->captured_nodes] = code;
            memset(&ms->recorded_nodes[ms->captured_nodes], 0, sizeof(MockGraphNode));
            ms->recorded_nodes[ms->captured_nodes].op = code;
        }
        ms->captured_nodes++;
        return 0;
    }
    pthread_mutex_lock(&g_mu);
    mock_push_trace_locked(code);
    pthread_mutex_unlock(&g_mu);
    return 0;
}
CUresult cuGetErrorString(CUresult r, const char **str) {
    (void)r;
    if (str) *str = "mock error";
    return 0;
}

#else /* !BUILD_MOCK_LIB */

#include "cuda-host.h"
#include "cuda-cc-worker.h"
#include "cuda-breakable-graph.h"
#include <dlfcn.h>

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,         \
                    ##__VA_ARGS__);                                                \
            return 1;                                                              \
        }                                                                          \
    } while (0)

typedef struct {
    void     (*reset)(void);
    void     (*record_eager_tag)(int);
    void     (*set_fail_instantiate_nth)(int);
    size_t   (*copy_trace)(int *, size_t);
    void     (*clear_trace)(void);
    uint64_t (*get_begin_captures)(void);
    uint64_t (*get_end_captures)(void);
    uint64_t (*get_instantiates)(void);
    uint64_t (*get_graph_launches)(void);
    uint64_t (*get_graph_destroys)(void);
    uint64_t (*get_exec_destroys)(void);
    uint64_t (*get_mempool_trims)(void);
    uint64_t (*get_graph_trims)(void);
    uint64_t (*get_mem_allocs)(void);
    uint64_t (*get_mem_frees)(void);
} MockBgSyms;

static int load_mock_syms(const char *path, MockBgSyms *m) {
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    CHECK(h != NULL, "dlopen(%s) failed: %s", path, dlerror());
#define SYM(field, name) do { \
    *(void **)&m->field = dlsym(h, name); \
    CHECK(m->field != NULL, "missing symbol %s", name); \
} while (0)
    SYM(reset,                    "mock_bg_reset");
    SYM(record_eager_tag,         "mock_bg_record_eager_tag");
    SYM(set_fail_instantiate_nth, "mock_bg_set_fail_instantiate_nth");
    SYM(copy_trace,               "mock_bg_copy_trace");
    SYM(clear_trace,              "mock_bg_clear_trace");
    SYM(get_begin_captures,       "mock_bg_get_begin_captures");
    SYM(get_end_captures,         "mock_bg_get_end_captures");
    SYM(get_instantiates,         "mock_bg_get_instantiates");
    SYM(get_graph_launches,       "mock_bg_get_graph_launches");
    SYM(get_graph_destroys,       "mock_bg_get_graph_destroys");
    SYM(get_exec_destroys,        "mock_bg_get_exec_destroys");
    SYM(get_mempool_trims,        "mock_bg_get_mempool_trims");
    SYM(get_graph_trims,          "mock_bg_get_graph_trims");
    SYM(get_mem_allocs,           "mock_bg_get_mem_allocs");
    SYM(get_mem_frees,            "mock_bg_get_mem_frees");
#undef SYM
    return 0;
}

typedef struct {
    const MockBgSyms *m;
    int               break_tag;
    int               saw_not_in_cap;
} EagerBreakDesc;

typedef struct {
    const MockBgSyms *m;
    PcKernel          k0, k1, k2;
    PcBuffer          buf;
    int               warmup_calls;
    int               fail_mid_seg1;
    int               try_nested_run;
    PcBreakableGraph *bg_self;
} SegBodyCtx;

static PcStatus on_eager_break(PcStream st, void *raw) {
    (void)st;
    EagerBreakDesc *d = (EagerBreakDesc *)raw;
    if (pc_in_capture() || pc_breakable_is_capturing() || !pc_breakable_cc_async_allowed()) {
        return PC_DRIVER;
    }
    d->saw_not_in_cap = 1;
    if (!pc_breakable_is_warming()) {
        d->m->record_eager_tag(d->break_tag);
    }
    return PC_OK;
}

static PcStatus seg3_body(PcStream st, void *raw) {
    SegBodyCtx *c = (SegBodyCtx *)raw;
    if (pc_breakable_is_warming()) c->warmup_calls++;
    if (c->try_nested_run) {
        int64_t nkey[1] = { 99 };
        PcStatus nst = pc_breakable_run(c->bg_self, st, nkey, 1, 1, seg3_body, c);
        if (nst == PC_ARGUMENT) return PC_OK;
        return PC_DRIVER;
    }
    PcArg a[1] = {{ .kind = PC_ARG_VIEW, .data = c->buf, .count = 16 }};
    if (pc_launch(c->k0, 16, 32, a, 1, st) != PC_OK) return PC_DRIVER;

    /* Stack-local descriptor copied by value (`sizeof(eb0)`) across capture->replay! */
    EagerBreakDesc eb0 = { c->m, 2000, 0 };
    PcStatus bst = pc_breakable_eager(st, on_eager_break, &eb0, sizeof(eb0));
    if (bst != PC_OK) return bst;

    if (pc_launch(c->k1, 16, 32, a, 1, st) != PC_OK) return PC_DRIVER;
    if (c->fail_mid_seg1 && pc_breakable_is_capturing()) {
        return PC_DRIVER;
    }

    EagerBreakDesc eb1 = { c->m, 2001, 0 };
    bst = pc_breakable_eager(st, on_eager_break, &eb1, sizeof(eb1));
    if (bst != PC_OK) return bst;

    if (pc_launch(c->k2, 16, 32, a, 1, st) != PC_OK) return PC_DRIVER;
    return PC_OK;
}

static PcStatus back_to_back_breaks_body(PcStream st, void *raw) {
    SegBodyCtx *c = (SegBodyCtx *)raw;
    PcArg a[1] = {{ .kind = PC_ARG_VIEW, .data = c->buf, .count = 16 }};
    if (pc_launch(c->k0, 16, 32, a, 1, st) != PC_OK) return PC_DRIVER;
    EagerBreakDesc eb0 = { c->m, 2010, 0 };
    EagerBreakDesc eb1 = { c->m, 2011, 0 };
    if (pc_breakable_eager(st, on_eager_break, &eb0, sizeof(eb0)) != PC_OK) return PC_DRIVER;
    /* Zero kernel nodes between eb0 and eb1 -> empty segment skipped cleanly! */
    return pc_breakable_eager(st, on_eager_break, &eb1, sizeof(eb1));
}

typedef struct {
    const MockBgSyms *m;
    PcAsyncD2HWorker *worker;
    PcBuffer          d_src;
    uint32_t         *h_dst;
    size_t            words;
    int               cc_checks_ok;
} CcBreakCtx;

static PcStatus cc_eager_break(PcStream st, void *raw) {
    CcBreakCtx *c = (CcBreakCtx *)raw;
    if (!pc_breakable_cc_async_allowed() || pc_in_capture()) return PC_DRIVER;
    if (pc_breakable_is_warming()) return PC_OK;
    c->cc_checks_ok++;
    return pc_cc_worker_d2h_sync(c->worker, st, c->h_dst, c->d_src, c->words * sizeof(uint32_t));
}

static PcStatus cc_body(PcStream st, void *raw) {
    CcBreakCtx *c = (CcBreakCtx *)raw;
    if (pc_breakable_is_capturing() && pc_breakable_cc_async_allowed()) {
        /* Inside a captured segment, CC async D2H MUST be marked disallowed! */
        return PC_DRIVER;
    }
    if (pc_fill(c->d_src, 0xA55A1270u, c->words, st) != PC_OK) return PC_DRIVER;
    return pc_breakable_eager(st, cc_eager_break, c, 0);
}

typedef struct {
    PcKernel k0, k1;
    PcBuffer d_in;
    PcBuffer d_res_a;
    PcBuffer d_res_b;
    size_t   words;
    int      has_ple;
    uint32_t ple_salt;
    PcBuffer out_res_hc;
    int      body_invocations;
} MockPingPongCtx;

typedef struct {
    MockPingPongCtx *parent;
    PcBuffer         d_res_in;
    PcBuffer         d_res_out;
} MockPingPongPleDesc;

static PcStatus mock_pingpong_eager_ple(PcStream st, void *raw) {
    const MockPingPongPleDesc *d = (const MockPingPongPleDesc *)raw;
    MockPingPongCtx *c = d->parent;
    size_t bytes = c->words * sizeof(uint32_t);
    if (pc_in_capture() || pc_breakable_is_capturing()) return PC_DRIVER;
    if (pc_breakable_is_warming()) {
        return pc_copy_d2d(d->d_res_out, d->d_res_in, bytes, st);
    }
    uint32_t tmp[64];
    if (c->words > 64) return PC_ARGUMENT;
    if (pc_download(tmp, d->d_res_in, bytes, st) != PC_OK) return PC_DRIVER;
    if (pc_sync_stream(st) != PC_OK) return PC_DRIVER;
    for (size_t i = 0; i < c->words; i++) {
        tmp[i] = (tmp[i] ^ c->ple_salt) + (uint32_t)(i * 17u + 3u);
    }
    return pc_upload(d->d_res_out, tmp, bytes, st);
}

static PcStatus mock_pingpong_pf_body(PcStream st, void *raw) {
    MockPingPongCtx *c = (MockPingPongCtx *)raw;
    size_t bytes = c->words * sizeof(uint32_t);
    c->body_invocations++;

    /* Segment 0: embed chunk input into `d_res_a`. */
    if (pc_copy_d2d(c->d_res_a, c->d_in, bytes, st) != PC_OK) return PC_DRIVER;
    PcArg a0[1] = {{ .kind = PC_ARG_VIEW, .data = c->d_res_a, .count = (int64_t)c->words }};
    if (pc_launch(c->k0, (int64_t)c->words, 32, a0, 1, st) != PC_OK) return PC_DRIVER;

    PcBuffer res_cur = c->d_res_a;
    PcBuffer res_alt = c->d_res_b;
    if (c->has_ple) {
        MockPingPongPleDesc pd = { c, res_cur, res_alt };
        PcStatus pst = pc_breakable_eager(st, mock_pingpong_eager_ple, &pd, sizeof(pd));
        if (pst != PC_OK) return pst;
        PcBuffer sw = res_cur; res_cur = res_alt; res_alt = sw;
    }

    /* Final segment: trunk tail on `res_cur`, then normalize `res_cur -> d_res_b` so cache-hit
       replays (where `body_fn` is NOT invoked) always expose live output in `d_res_b` (#1270). */
    PcArg a1[1] = {{ .kind = PC_ARG_VIEW, .data = res_cur, .count = (int64_t)c->words }};
    if (pc_launch(c->k1, (int64_t)c->words, 32, a1, 1, st) != PC_OK) return PC_DRIVER;
    if (res_cur != c->d_res_b) {
        if (pc_copy_d2d(c->d_res_b, res_cur, bytes, st) != PC_OK) return PC_DRIVER;
        res_cur = c->d_res_b;
    }
    c->out_res_hc = c->d_res_b;
    return PC_OK;
}

static int run_mock_suite(const char *mock_lib_path) {
    MockBgSyms m;
    if (load_mock_syms(mock_lib_path, &m) != 0) return 1;

    setenv("PSIONIC_LIBCUDA", mock_lib_path, 1);
    setenv("PSIONIC_LIBNVML", mock_lib_path, 1);
    setenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE", "0", 1);
    setenv("PSIONIC_NO_PTX_CACHE", "1", 1);
    pc_cc_reset_for_test();
    pc_graph_pool_reset_for_test();
    m.reset();

    PcDeviceInfo info;
    CHECK(pc_open(&info) == PC_OK, "pc_open failed: %s", pc_log());

    const char *fake_ptx = ".version 8.0\n.target sm_89\n.address_size 64\n";
    PcModule mod = NULL;
    double csec = 0.0;
    CHECK(pc_compile(fake_ptx, strlen(fake_ptx), "mock_bg.ptx", &mod, &csec) == PC_OK, "pc_compile failed");
    PcKernel k0 = NULL, k1 = NULL, k2 = NULL;
    CHECK(pc_kernel(mod, "k_0", &k0) == PC_OK, "pc_kernel k_0");
    CHECK(pc_kernel(mod, "k_1", &k1) == PC_OK, "pc_kernel k_1");
    CHECK(pc_kernel(mod, "k_2", &k2) == PC_OK, "pc_kernel k_2");

    PcStream st = NULL;
    PcBuffer buf = 0;
    CHECK(pc_stream(&st) == PC_OK, "pc_stream");
    CHECK(pc_alloc(256, &buf) == PC_OK, "pc_alloc");

    /* ---- 1. Segmented capture + exact segment-0 -> eager-0 -> segment-1 -> eager-1 -> segment-2 replay ---- */
    PcBreakableConfig cfg;
    pc_breakable_default_config(&cfg);
    cfg.max_entries = 2;
    PcBreakableGraph *bg = NULL;
    CHECK(pc_breakable_create(&cfg, &bg) == PC_OK, "pc_breakable_create");

    SegBodyCtx bctx = { &m, k0, k1, k2, buf, 0, 0, 0, bg };
    int64_t key256[2] = { 256, 0 };
    m.clear_trace();
    CHECK(pc_breakable_run(bg, st, key256, 2, 1, seg3_body, &bctx) == PC_OK, "pc_breakable_run capture 256");
    CHECK(bctx.warmup_calls == 2, "expected 2 warmups before capture, got %d", bctx.warmup_calls);
    CHECK(m.get_mempool_trims() >= 1, "expected pc_empty_cache mempool trim before capture");
    CHECK(m.get_begin_captures() == 3 && m.get_end_captures() == 3 && m.get_instantiates() == 3,
          "expected 3 captured segments");

    /* Clobber stack-local space and replay cached bucket 256; verify exact 8-event replay trace! */
    m.clear_trace();
    CHECK(pc_breakable_run(bg, st, key256, 2, 0, seg3_body, &bctx) == PC_OK, "pc_breakable_run hit 256");
    CHECK(m.get_begin_captures() == 3 && m.get_instantiates() == 3, "cache hit must not re-capture");
    int trace[32] = {0};
    size_t tlen = m.copy_trace(trace, 32);
    /* Expected: [seg0 launch 1001, op 100, eager0 2000, seg1 launch 1002, op 101, eager1 2001, seg2 launch 1003, op 102] */
    const int expected_order[8] = { 1001, 100, 2000, 1002, 101, 2001, 1003, 102 };
    CHECK(tlen == 8, "expected 8 trace events on replay, got %zu", tlen);
    for (size_t i = 0; i < 8; i++) {
        CHECK(trace[i] == expected_order[i], "trace[%zu] = %d != expected %d", i, trace[i], expected_order[i]);
    }

    /* ---- 2. Shape-bucket caching, allow_capture=0 guard, nested-run rejection, & LRU eviction ---- */
    int64_t key512[2]  = { 512, 0 };
    int64_t key1024[2] = { 1024, 0 };
    CHECK(pc_breakable_run(bg, st, key512, 2, 0, seg3_body, &bctx) == PC_ARGUMENT, "uncaptured shape must fail when allow_capture=0");
    CHECK(pc_breakable_run(bg, st, key512, 2, 1, seg3_body, &bctx) == PC_OK, "capture 512");
    /* Touch 256 so 512 becomes LRU victim when 1024 is captured (max_entries=2). */
    CHECK(pc_breakable_run(bg, st, key256, 2, 0, seg3_body, &bctx) == PC_OK, "touch 256");
    uint64_t exec_destroys_before = m.get_exec_destroys();
    CHECK(pc_breakable_run(bg, st, key1024, 2, 1, seg3_body, &bctx) == PC_OK, "capture 1024 evicting 512");
    CHECK(m.get_exec_destroys() == exec_destroys_before + 3, "evicting 512 must destroy its 3 graph segments");
    CHECK(pc_breakable_run(bg, st, key256, 2, 0, seg3_body, &bctx) == PC_OK, "256 must still be cached");
    CHECK(pc_breakable_run(bg, st, key512, 2, 0, seg3_body, &bctx) == PC_ARGUMENT, "512 must have been evicted");

    SegBodyCtx nested_ctx = bctx;
    nested_ctx.try_nested_run = 1;
    int64_t key_nested[1] = { 77 };
    CHECK(pc_breakable_run(bg, st, key_nested, 1, 1, seg3_body, &nested_ctx) == PC_OK, "nested pc_breakable_run rejected cleanly");

    /* Back-to-back eager breaks + trailing empty segment (PC_GRAPH_SKIP_EMPTY): 3 segments, only 1 instantiated! */
    uint64_t inst_pre_empty = m.get_instantiates();
    int64_t key_empty[1] = { 333 };
    CHECK(pc_breakable_run(bg, st, key_empty, 1, 1, back_to_back_breaks_body, &bctx) == PC_OK, "empty-segment body");
    CHECK(m.get_instantiates() == inst_pre_empty + 1, "empty segments must skip cuGraphInstantiate");
    m.clear_trace();
    CHECK(pc_breakable_run(bg, st, key_empty, 1, 0, back_to_back_breaks_body, &bctx) == PC_OK, "replay empty-segment body");
    tlen = m.copy_trace(trace, 32);
    CHECK(tlen == 4 && trace[1] == 100 && trace[2] == 2010 && trace[3] == 2011,
          "expected [launch, k0, eb0, eb1] trace on skipped empty segments, got len=%zu", tlen);

    /* ---- 3. Process-wide shared graph memory pool reuse & release ---- */
    PcBreakableGraph *bg2 = NULL;
    CHECK(pc_breakable_create(&cfg, &bg2) == PC_OK, "create second runner");
    PcBreakableStats st1, st2;
    CHECK(pc_breakable_stats(bg, &st1) == PC_OK && pc_breakable_stats(bg2, &st2) == PC_OK, "stats");
    CHECK(st1.pool_id == st2.pool_id && st1.pool_id == 1u, "runners on same device must share process-wide pool_id");
    uint64_t gtrim_before = m.get_graph_trims();
    pc_breakable_destroy(bg2);
    CHECK(m.get_graph_trims() == gtrim_before, "graph pool must stay pinned while bg1 still holds lease");

    /* ---- 4. Capture-abort cleanup (mid-body error & cuGraphInstantiate OOM) ---- */
    SegBodyCtx fail_ctx = bctx;
    fail_ctx.fail_mid_seg1 = 1;
    int64_t key_fail1[2] = { 2048, 0 };
    CHECK(pc_breakable_run(bg, st, key_fail1, 2, 1, seg3_body, &fail_ctx) == PC_DRIVER, "mid-capture failure must propagate");
    CHECK(pc_in_capture() == 0 && !pc_breakable_is_active() && !pc_breakable_is_capturing(),
          "stream capture state must be cleanly aborted on mid-body error");

    uint64_t inst_so_far = m.get_instantiates();
    m.set_fail_instantiate_nth((int)(inst_so_far + 3)); /* fail on segment-2 cuGraphInstantiate */
    int64_t key_fail2[2] = { 4096, 0 };
    CHECK(pc_breakable_run(bg, st, key_fail2, 2, 1, seg3_body, &bctx) == PC_DRIVER, "instantiate OOM must propagate");
    m.set_fail_instantiate_nth(-1);
    CHECK(pc_in_capture() == 0 && !pc_breakable_is_active(), "clean state after instantiate failure");
    CHECK(pc_breakable_stats(bg, &st1) == PC_OK && st1.capture_aborts == 2, "expected 2 recorded capture aborts");

    /* Verify stream and runner recover cleanly right after aborted captures! */
    CHECK(pc_breakable_run(bg, st, key_fail2, 2, 1, seg3_body, &bctx) == PC_OK, "recovery capture after abort");

    pc_breakable_destroy(bg);
    CHECK(m.get_graph_trims() == gtrim_before + 1, "releasing last pool holder must trim graph memory");
    PcBreakableGraph *bg3 = NULL;
    CHECK(pc_breakable_create(&cfg, &bg3) == PC_OK, "create third runner after pool release");
    CHECK(pc_breakable_stats(bg3, &st1) == PC_OK && st1.pool_id == 2u,
          "released pool_id must never be reused (expected 2, got %llu)", (unsigned long long)st1.pool_id);

    /* ---- 5. Confidential Compute (#1267) compatibility ---- */
    setenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE", "1", 1);
    pc_cc_reset_for_test();
    CHECK(pc_is_confidential_compute() == 1, "CC override must enable CC mode");
    PcAsyncD2HWorker *cc_w = NULL;
    CHECK(pc_cc_worker_create(8, &cc_w) == PC_OK, "pc_cc_worker_create");
    PcBuffer d_cc = 0;
    CHECK(pc_alloc(16 * sizeof(uint32_t), &d_cc) == PC_OK, "pc_alloc d_cc");
    uint32_t *h_cc = NULL;
    CHECK(pc_host_alloc(16 * sizeof(uint32_t), (void **)&h_cc) == PC_OK && pc_host_is_pageable(h_cc) == 1,
          "CC host staging must be pageable");
    CcBreakCtx cctx = { &m, cc_w, d_cc, h_cc, 16, 0 };
    int64_t cc_key[1] = { 128 };
    CHECK(pc_breakable_run(bg3, st, cc_key, 1, 1, cc_body, &cctx) == PC_OK, "CC breakable capture+replay");
    CHECK(cctx.cc_checks_ok == 1, "CC eager break must run once on replay");
    for (size_t i = 0; i < 16; i++) {
        CHECK(h_cc[i] == 0xA55A1270u, "CC D2H word[%zu] = 0x%x", i, h_cc[i]);
    }
    pc_host_free(h_cc);
    pc_free(d_cc);
    pc_cc_worker_destroy(cc_w);
    pc_breakable_destroy(bg3);

    setenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE", "0", 1);
    pc_cc_reset_for_test();

    /* ---- 6. PcGraphSharedOutput single-buffer logits aliasing & VRAM savings ---- */
    uint64_t allocs_before = m.get_mem_allocs();
    uint64_t frees_before  = m.get_mem_frees();
    PcGraphSharedOutput *gso1 = NULL, *gso2 = NULL;
    const size_t V = 248320u;
    CHECK(pc_graph_shared_output_for_device(0, 12u, V, &gso1) == PC_OK, "gso1 create");
    CHECK(pc_graph_shared_output_for_device(0, 8u,  V, &gso2) == PC_OK, "gso2 reuse");
    CHECK(gso1 == gso2, "smaller request on same device must share PcGraphSharedOutput");
    CHECK(m.get_mem_allocs() == allocs_before + 1, "must allocate exactly 1 shared device logits buffer");

    PcBuffer s_base = pc_graph_shared_output_base(gso1);
    PcBuffer slice = 0;
    size_t b_saved = 0, sum_bucket_saved = 0;
    CHECK(pc_graph_shared_output_slice(gso1, 13u, V, &slice, NULL) == PC_ARGUMENT, "overflow rows must fail");

    CHECK(pc_graph_shared_output_bind_bucket(gso1, "qwen4.primary", 12u, V, &slice, &b_saved) == PC_OK, "bind primary");
    CHECK(slice == s_base && b_saved == 0u, "first full-cap bucket pays base allocation (0 saved yet)");
    sum_bucket_saved += b_saved;

    CHECK(pc_graph_shared_output_bind_bucket(gso1, "qwen4.verify[1][8]", 8u, V, &slice, &b_saved) == PC_OK, "bind verify 8");
    CHECK(slice == s_base && b_saved == 8u * V * sizeof(float), "verify[8] must save 8*V*4 bytes");
    sum_bucket_saved += b_saved;

    CHECK(pc_graph_shared_output_bind_bucket(gso1, "qwen4.dflash_draft", 7u, V, &slice, &b_saved) == PC_OK, "bind dflash 7");
    CHECK(slice == s_base && b_saved == 7u * V * sizeof(float), "dflash[7] must save 7*V*4 bytes");
    sum_bucket_saved += b_saved;

    /* Re-binding an existing bucket tag on graph re-capture must NOT double-count savings! */
    CHECK(pc_graph_shared_output_bind_bucket(gso1, "qwen4.verify[1][8]", 8u, V, &slice, &b_saved) == PC_OK, "rebind verify 8");
    CHECK(b_saved == 0u, "duplicate bucket tag must save 0 incremental bytes");

    PcGraphSharedOutputStats gstats;
    CHECK(pc_graph_shared_output_stats(gso1, &gstats) == PC_OK, "gso stats");
    CHECK(gstats.bound_buckets == 3u, "expected 3 distinct bound buckets");
    CHECK(gstats.allocated_bytes == 12u * V * sizeof(float), "allocated_bytes mismatch");
    CHECK(gstats.saved_bytes == sum_bucket_saved && gstats.saved_bytes == 15u * V * sizeof(float),
          "saved_bytes %zu != expected %zu", gstats.saved_bytes, (size_t)(15u * V * sizeof(float)));

    pc_graph_shared_output_release(gso2);
    CHECK(m.get_mem_frees() == frees_before, "buffer must remain live until last ref releases");
    pc_graph_shared_output_release(gso1);
    CHECK(m.get_mem_frees() == frees_before + 1, "buffer must be freed when last ref releases");

    /* ---- 7. Ping-pong residual swap normalization across cache miss + 2nd-chunk cache hit (#1270) ---- */
    {
        const size_t PW = 16u;
        const size_t PB = PW * sizeof(uint32_t);
        PcBuffer d_pp_in = 0, d_res_a = 0, d_res_b = 0;
        CHECK(pc_alloc(PB, &d_pp_in) == PC_OK && pc_alloc(PB, &d_res_a) == PC_OK &&
              pc_alloc(PB, &d_res_b) == PC_OK, "ping-pong alloc");
        PcBreakableConfig pcfg;
        pc_breakable_default_config(&pcfg);
        PcBreakableGraph *pbg = NULL;
        CHECK(pc_breakable_create(&pcfg, &pbg) == PC_OK, "pbg create");

        for (int has_ple = 1; has_ple >= 0; has_ple--) {
            MockPingPongCtx pctx = { k0, k1, d_pp_in, d_res_a, d_res_b, PW, has_ple, 0u, 0u, 0 };
            int64_t pkey[2] = { (int64_t)PW, (int64_t)has_ple };
            PcBreakableStats pst_before, pst_after;
            CHECK(pc_breakable_stats(pbg, &pst_before) == PC_OK, "pbg stats pre");

            for (int chunk = 0; chunk < 2; chunk++) {
                uint32_t h_in[16], h_res_a[16] = {0}, h_out[16] = {0};
                uint32_t salt = (chunk == 0) ? 0x13572468u : 0xCAFE1270u;
                for (size_t i = 0; i < PW; i++) {
                    h_in[i] = (uint32_t)((chunk + 1) * 1000 + (int)i * 11);
                }
                CHECK(pc_upload(d_pp_in, h_in, PB, st) == PC_OK, "upload pp chunk %d", chunk);
                /* Poison `d_res_b` before replay so stale buffer aliases fail deterministically. */
                CHECK(pc_fill(d_res_b, 0xDEAD0000u + (uint32_t)chunk, PW, st) == PC_OK, "poison d_res_b");

                pctx.ple_salt   = salt;
                pctx.out_res_hc = d_res_b;
                CHECK(pc_breakable_run(pbg, st, pkey, 2, 1, mock_pingpong_pf_body, &pctx) == PC_OK,
                      "ping-pong run has_ple=%d chunk=%d", has_ple, chunk);
                pctx.out_res_hc = d_res_b;
                PcBuffer final_hc = pctx.out_res_hc;
                CHECK(final_hc == d_res_b, "expected normalized out_res_hc == d_res_b");
                CHECK(pctx.body_invocations == 3,
                      "body_fn must run only on chunk-0 warmup+capture (got %d at chunk %d)",
                      pctx.body_invocations, chunk);

                CHECK(pc_download(h_res_a, d_res_a, PB, st) == PC_OK &&
                      pc_download(h_out, final_hc, PB, st) == PC_OK &&
                      pc_sync_stream(st) == PC_OK, "download pp chunk %d", chunk);
                for (size_t i = 0; i < PW; i++) {
                    uint32_t exp = has_ple ? ((h_in[i] ^ salt) + (uint32_t)(i * 17u + 3u)) : h_in[i];
                    CHECK(h_out[i] == exp,
                          "has_ple=%d chunk=%d final_hc[%zu]=0x%x != expected 0x%x",
                          has_ple, chunk, i, h_out[i], exp);
                    if (has_ple) {
                        CHECK(h_res_a[i] == h_in[i] && h_out[i] != h_res_a[i],
                              "stale d_res_a would corrupt MTP state on chunk %d", chunk);
                    }
                }
            }
            CHECK(pc_breakable_stats(pbg, &pst_after) == PC_OK, "pbg stats post");
            CHECK(pst_after.captures == pst_before.captures + 1u &&
                  pst_after.cache_hits == pst_before.cache_hits + 1u,
                  "expected 1 capture + 1 cache hit for has_ple=%d", has_ple);
        }

        pc_breakable_destroy(pbg);
        pc_free(d_pp_in);
        pc_free(d_res_a);
        pc_free(d_res_b);
    }

    pc_free(buf);
    pc_destroy_stream(st);
    pc_unload(mod);
    CHECK(pc_reset_context() == PC_OK, "pc_reset_context");

    printf("PASS: deterministic mock PcBreakableGraph + PcGraphSharedOutput suite (saved %.2f MiB across 3 buckets)\n",
           (double)gstats.saved_bytes / (1024.0 * 1024.0));
    return 0;
}

/* ---- Real NVIDIA GPU (< 8 MiB VRAM) Breakable Graph Benchmark & 0-Diff Parity Suite ---- */

static const char *G_REAL_GPU_PTX =
    ".version 7.8\n"
    ".target sm_75\n"
    ".address_size 64\n"
    "\n"
    ".visible .entry bg_affine_step(\n"
    "    .param .u64 p_items,\n"
    "    .param .f32 p_scale,\n"
    "    .param .f32 p_bias,\n"
    "    .param .align 8 .b8 p_x[16]\n"
    ") {\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .b32  %r<4>;\n"
    "    .reg .b64  %rd<6>;\n"
    "    .reg .f32  %f<5>;\n"
    "    ld.param.u64 %rd1, [p_items];\n"
    "    mov.u32 %r1, %ctaid.x;\n"
    "    mov.u32 %r2, %ntid.x;\n"
    "    mov.u32 %r3, %tid.x;\n"
    "    mad.lo.u32 %r1, %r1, %r2, %r3;\n"
    "    cvt.u64.u32 %rd2, %r1;\n"
    "    setp.ge.u64 %p1, %rd2, %rd1;\n"
    "    @%p1 bra DONE1;\n"
    "    ld.param.f32 %f1, [p_scale];\n"
    "    ld.param.f32 %f2, [p_bias];\n"
    "    ld.param.u64 %rd3, [p_x];\n"
    "    shl.b64 %rd4, %rd2, 2;\n"
    "    add.u64 %rd5, %rd3, %rd4;\n"
    "    ld.global.f32 %f3, [%rd5];\n"
    "    fma.rn.f32 %f4, %f3, %f1, %f2;\n"
    "    st.global.f32 [%rd5], %f4;\n"
    "DONE1:\n"
    "    ret;\n"
    "}\n"
    "\n"
    ".visible .entry bg_eager_attn_step(\n"
    "    .param .u64 p_items,\n"
    "    .param .u64 p_pos,\n"
    "    .param .align 8 .b8 p_in[16],\n"
    "    .param .align 8 .b8 p_out[16]\n"
    ") {\n"
    "    .reg .pred %p<2>;\n"
    "    .reg .b32  %r<5>;\n"
    "    .reg .b64  %rd<8>;\n"
    "    .reg .f32  %f<5>;\n"
    "    ld.param.u64 %rd1, [p_items];\n"
    "    mov.u32 %r1, %ctaid.x;\n"
    "    mov.u32 %r2, %ntid.x;\n"
    "    mov.u32 %r3, %tid.x;\n"
    "    mad.lo.u32 %r1, %r1, %r2, %r3;\n"
    "    cvt.u64.u32 %rd2, %r1;\n"
    "    setp.ge.u64 %p1, %rd2, %rd1;\n"
    "    @%p1 bra DONE2;\n"
    "    ld.param.u64 %rd3, [p_pos];\n"
    "    add.u64 %rd4, %rd2, %rd3;\n"
    "    and.b64 %rd4, %rd4, 63;\n"
    "    cvt.rn.f32.u64 %f1, %rd4;\n"
    "    mul.rn.f32 %f1, %f1, 0f3B800000;\n" /* 1/256 = 0.00390625 */
    "    ld.param.u64 %rd5, [p_in];\n"
    "    ld.param.u64 %rd6, [p_out];\n"
    "    shl.b64 %rd7, %rd2, 2;\n"
    "    add.u64 %rd5, %rd5, %rd7;\n"
    "    add.u64 %rd6, %rd6, %rd7;\n"
    "    ld.global.f32 %f2, [%rd5];\n"
    "    add.rn.f32 %f3, %f2, %f1;\n"
    "    st.global.f32 [%rd6], %f3;\n"
    "DONE2:\n"
    "    ret;\n"
    "}\n";

typedef struct {
    PcKernel k_affine;
    PcKernel k_attn;
    PcBuffer d_in;
    PcBuffer d_work;
    PcBuffer d_state;
    int64_t  n_elems;
    int64_t  live_pos;
    int      launches_per_seg;
} RealGpuBgCtx;

typedef struct {
    RealGpuBgCtx *parent;
    int           break_idx;
} RealGpuBreakDesc;

static PcStatus real_gpu_eager_attn(PcStream st, void *raw) {
    const RealGpuBreakDesc *d = (const RealGpuBreakDesc *)raw;
    RealGpuBgCtx *c = d->parent;
    if (pc_breakable_is_warming()) {
        /* Stateful KV/recurrent buffers stay untouched during warmup; scratch d_work stays valid. */
        return PC_OK;
    }
    int64_t eff_pos = c->live_pos + (int64_t)d->break_idx * 17;
    /* Update persistent state from d_work + eff_pos, then write back to caller-owned d_work! */
    PcArg args1[3] = {
        { .kind = PC_ARG_INT,  .i = eff_pos },
        { .kind = PC_ARG_VIEW, .data = c->d_work,  .count = c->n_elems },
        { .kind = PC_ARG_VIEW, .data = c->d_state, .count = c->n_elems }
    };
    if (pc_launch(c->k_attn, c->n_elems, 128, args1, 3, st) != PC_OK) return PC_DRIVER;
    PcArg args2[3] = {
        { .kind = PC_ARG_INT,  .i = eff_pos + 3 },
        { .kind = PC_ARG_VIEW, .data = c->d_state, .count = c->n_elems },
        { .kind = PC_ARG_VIEW, .data = c->d_work,  .count = c->n_elems }
    };
    return pc_launch(c->k_attn, c->n_elems, 128, args2, 3, st);
}

static PcStatus real_gpu_breakable_body(PcStream st, void *raw) {
    RealGpuBgCtx *c = (RealGpuBgCtx *)raw;
    /* Segment 0 starts from read-only input `d_in` -> scratch `d_work` (matching embed(tok_ids) -> d_res_a). */
    if (pc_copy_d2d(c->d_work, c->d_in, (size_t)c->n_elems * sizeof(float), st) != PC_OK) return PC_DRIVER;
    for (int seg = 0; seg < 4; seg++) {
        for (int j = 0; j < c->launches_per_seg; j++) {
            float sc = 0.998046875f;
            float bi = (float)((seg * 64 + j) & 31) * (1.0f / 512.0f);
            PcArg args[3] = {
                { .kind = PC_ARG_F32,  .f = sc },
                { .kind = PC_ARG_F32,  .f = bi },
                { .kind = PC_ARG_VIEW, .data = c->d_work, .count = c->n_elems }
            };
            if (pc_launch(c->k_affine, c->n_elems, 128, args, 3, st) != PC_OK) return PC_DRIVER;
        }
        if (seg < 3) {
            RealGpuBreakDesc bd = { c, seg };
            PcStatus bst = pc_breakable_eager(st, real_gpu_eager_attn, &bd, sizeof(bd));
            if (bst != PC_OK) return bst;
        }
    }
    return PC_OK;
}

typedef struct {
    PcKernel k_affine;
    PcKernel k_attn;
    PcBuffer d_in;
    PcBuffer d_res_a;
    PcBuffer d_res_b;
    int64_t  n_elems;
    int64_t  live_pos;
    int      has_ple;
    PcBuffer out_res_hc;
    int      body_calls;
} RealGpuPingPongCtx;

typedef struct {
    RealGpuPingPongCtx *parent;
    PcBuffer            d_res_in;
    PcBuffer            d_res_out;
} RealGpuPleDesc;

static PcStatus real_gpu_eager_ple_swap(PcStream st, void *raw) {
    const RealGpuPleDesc *d = (const RealGpuPleDesc *)raw;
    RealGpuPingPongCtx *c = d->parent;
    if (pc_breakable_is_warming()) {
        return pc_copy_d2d(d->d_res_out, d->d_res_in, (size_t)c->n_elems * sizeof(float), st);
    }
    PcArg args[3] = {
        { .kind = PC_ARG_INT,  .i = c->live_pos + 19 },
        { .kind = PC_ARG_VIEW, .data = d->d_res_in,  .count = c->n_elems },
        { .kind = PC_ARG_VIEW, .data = d->d_res_out, .count = c->n_elems }
    };
    return pc_launch(c->k_attn, c->n_elems, 128, args, 3, st);
}

static PcStatus real_gpu_pingpong_body(PcStream st, void *raw) {
    RealGpuPingPongCtx *c = (RealGpuPingPongCtx *)raw;
    size_t bytes = (size_t)c->n_elems * sizeof(float);
    c->body_calls++;
    if (pc_copy_d2d(c->d_res_a, c->d_in, bytes, st) != PC_OK) return PC_DRIVER;
    PcArg a0[3] = {
        { .kind = PC_ARG_F32,  .f = 1.125f },
        { .kind = PC_ARG_F32,  .f = 0.25f },
        { .kind = PC_ARG_VIEW, .data = c->d_res_a, .count = c->n_elems }
    };
    if (pc_launch(c->k_affine, c->n_elems, 128, a0, 3, st) != PC_OK) return PC_DRIVER;

    PcBuffer res_cur = c->d_res_a;
    PcBuffer res_alt = c->d_res_b;
    if (c->has_ple) {
        RealGpuPleDesc pd = { c, res_cur, res_alt };
        PcStatus pst = pc_breakable_eager(st, real_gpu_eager_ple_swap, &pd, sizeof(pd));
        if (pst != PC_OK) return pst;
        PcBuffer sw = res_cur; res_cur = res_alt; res_alt = sw;
    }

    PcArg a1[3] = {
        { .kind = PC_ARG_F32,  .f = 0.875f },
        { .kind = PC_ARG_F32,  .f = 0.0625f },
        { .kind = PC_ARG_VIEW, .data = res_cur, .count = c->n_elems }
    };
    if (pc_launch(c->k_affine, c->n_elems, 128, a1, 3, st) != PC_OK) return PC_DRIVER;
    if (res_cur != c->d_res_b) {
        if (pc_copy_d2d(c->d_res_b, res_cur, bytes, st) != PC_OK) return PC_DRIVER;
        res_cur = c->d_res_b;
    }
    c->out_res_hc = c->d_res_b;
    return PC_OK;
}

static int run_real_gpu_suite(void) {
    unsetenv("PSIONIC_LIBCUDA");
    unsetenv("PSIONIC_LIBNVML");
    unsetenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE");
    pc_cc_reset_for_test();
    pc_graph_pool_reset_for_test();

    PcDeviceInfo info;
    CHECK(pc_open(&info) == PC_OK, "real GPU pc_open failed: %s", pc_log());
    printf("[real-gpu] device=%s sm_%d%d free=%.1f MiB\n",
           info.name, info.major, info.minor, (double)info.free_bytes / (1024.0 * 1024.0));

    PcModule mod = NULL;
    double csec = 0.0;
    CHECK(pc_compile(G_REAL_GPU_PTX, strlen(G_REAL_GPU_PTX), "bg_real_gpu.ptx", &mod, &csec) == PC_OK,
          "PTX compile failed: %s", pc_log());
    PcKernel k_affine = NULL, k_attn = NULL;
    CHECK(pc_kernel(mod, "bg_affine_step", &k_affine) == PC_OK, "k_affine");
    CHECK(pc_kernel(mod, "bg_eager_attn_step", &k_attn) == PC_OK, "k_attn");

    PcStream st = NULL;
    CHECK(pc_stream(&st) == PC_OK, "pc_stream");

    const int64_t N = 4096;
    const size_t  B = (size_t)N * sizeof(float);
    PcBuffer d_in = 0, d_work_ref = 0, d_work_bg = 0, d_state_ref = 0, d_state_bg = 0;
    CHECK(pc_alloc(B, &d_in) == PC_OK && pc_alloc(B, &d_work_ref) == PC_OK &&
          pc_alloc(B, &d_work_bg) == PC_OK && pc_alloc(B, &d_state_ref) == PC_OK &&
          pc_alloc(B, &d_state_bg) == PC_OK, "alloc <128 KiB");

    float *h_init = (float *)calloc((size_t)N, sizeof(float));
    float *h_ref  = (float *)calloc((size_t)N, sizeof(float));
    float *h_bg   = (float *)calloc((size_t)N, sizeof(float));
    float *h_sref = (float *)calloc((size_t)N, sizeof(float));
    float *h_sbg  = (float *)calloc((size_t)N, sizeof(float));
    CHECK(h_init && h_ref && h_bg && h_sref && h_sbg, "host alloc");
    for (int64_t i = 0; i < N; i++) h_init[i] = (float)(i % 97) * 0.015625f;
    CHECK(pc_upload(d_in, h_init, B, st) == PC_OK &&
          pc_fill(d_state_ref, 0u, (size_t)N, st) == PC_OK &&
          pc_fill(d_state_bg,  0u, (size_t)N, st) == PC_OK &&
          pc_sync_stream(st) == PC_OK, "upload init");

    PcBreakableConfig cfg;
    pc_breakable_default_config(&cfg);
    PcBreakableGraph *bg = NULL;
    CHECK(pc_breakable_create(&cfg, &bg) == PC_OK, "pc_breakable_create");

    /* 1. Multi-step bit-exact (0 diff bytes) parity across 8 dynamic positions on BOTH output & state! */
    RealGpuBgCtx ref_ctx = { k_affine, k_attn, d_in, d_work_ref, d_state_ref, N, 0, 40 };
    RealGpuBgCtx bg_ctx  = { k_affine, k_attn, d_in, d_work_bg,  d_state_bg,  N, 0, 40 };
    int64_t key[1] = { N };

    for (int step = 0; step < 8; step++) {
        ref_ctx.live_pos = (int64_t)step * 64;
        bg_ctx.live_pos  = (int64_t)step * 64;
        for (int64_t i = 0; i < N; i++) h_init[i] = (float)((i + step * 13) % 97) * 0.015625f;
        CHECK(pc_upload(d_in, h_init, B, st) == PC_OK, "upload step %d", step);
        CHECK(real_gpu_breakable_body(st, &ref_ctx) == PC_OK, "eager step %d", step);
        CHECK(pc_breakable_run(bg, st, key, 1, 1, real_gpu_breakable_body, &bg_ctx) == PC_OK, "bg step %d", step);
    }
    CHECK(pc_download(h_ref,  d_work_ref,  B, st) == PC_OK &&
          pc_download(h_bg,   d_work_bg,   B, st) == PC_OK &&
          pc_download(h_sref, d_state_ref, B, st) == PC_OK &&
          pc_download(h_sbg,  d_state_bg,  B, st) == PC_OK &&
          pc_sync_stream(st) == PC_OK, "download parity");
    size_t diff_bytes = 0;
    const uint8_t *br = (const uint8_t *)h_ref,  *bb = (const uint8_t *)h_bg;
    const uint8_t *sr = (const uint8_t *)h_sref, *sb_p = (const uint8_t *)h_sbg;
    for (size_t i = 0; i < B; i++) {
        if (br[i] != bb[i]) diff_bytes++;
        if (sr[i] != sb_p[i]) diff_bytes++;
    }
    CHECK(diff_bytes == 0, "breakable graph parity mismatch: %zu diff bytes", diff_bytes);

    /* 2. Benchmark 200 iterations of 4-segment/3-break PcBreakableGraph vs eager launches (160 dense + 3 attn)! */
    const int ITERS = 200;
    CHECK(pc_sync_stream(st) == PC_OK, "sync pre-eager");
    double t0 = pc_seconds();
    for (int it = 0; it < ITERS; it++) {
        ref_ctx.live_pos = (int64_t)it * 64;
        CHECK(real_gpu_breakable_body(st, &ref_ctx) == PC_OK, "bench eager");
    }
    CHECK(pc_sync_stream(st) == PC_OK, "sync eager");
    double eager_us = ((pc_seconds() - t0) * 1e6) / (double)ITERS;

    double t1 = pc_seconds();
    for (int it = 0; it < ITERS; it++) {
        bg_ctx.live_pos = (int64_t)it * 64;
        CHECK(pc_breakable_run(bg, st, key, 1, 0, real_gpu_breakable_body, &bg_ctx) == PC_OK, "bench bg");
    }
    CHECK(pc_sync_stream(st) == PC_OK, "sync bg");
    double bg_us = ((pc_seconds() - t1) * 1e6) / (double)ITERS;
    printf("[real-gpu] 4-seg/160-kernel prefill microbench: eager=%.1f us/step vs breakable_graph=%.1f us/step (%.2fx speedup, 0 diff bytes)\n",
           eager_us, bg_us, bg_us > 0.0 ? (eager_us / bg_us) : 0.0);

    /* 3. Real GPU PcGraphSharedOutput aliasing across 3 captured graph buckets (1.00 MiB shared buffer)! */
    const size_t GV = 32768u;
    PcGraphSharedOutput *gso = NULL;
    CHECK(pc_graph_shared_output_for_device(pc_device_ordinal(), 8u, GV, &gso) == PC_OK, "real gso");
    const size_t bucket_rows[3] = { 1u, 4u, 7u };
    const char  *bucket_tags[3] = { "real.verify_1", "real.verify_4", "real.draft_7" };
    PcGraph      bucket_graphs[3] = { NULL, NULL, NULL };
    for (int bi = 0; bi < 3; bi++) {
        PcBuffer sbuf = 0;
        size_t bsaved = 0;
        CHECK(pc_graph_shared_output_bind_bucket(gso, bucket_tags[bi], bucket_rows[bi], GV, &sbuf, &bsaved) == PC_OK,
              "bind %s", bucket_tags[bi]);
        CHECK(pc_empty_cache() == PC_OK && pc_capture_begin(st) == PC_OK, "cap begin %d", bi);
        int64_t elems = (int64_t)(bucket_rows[bi] * GV);
        PcArg fargs[3] = {
            { .kind = PC_ARG_F32,  .f = 0.0f },
            { .kind = PC_ARG_F32,  .f = (float)(bi + 1) * 1.25f },
            { .kind = PC_ARG_VIEW, .data = sbuf, .count = elems }
        };
        CHECK(pc_launch(k_affine, elems, 256, fargs, 3, st) == PC_OK, "cap launch %d", bi);
        CHECK(pc_capture_end(st, &bucket_graphs[bi]) == PC_OK, "cap end %d", bi);
    }
    PcGraphSharedOutputStats gst;
    CHECK(pc_graph_shared_output_stats(gso, &gst) == PC_OK, "real gso stats");
    float *h_gso = (float *)calloc(8u * GV, sizeof(float));
    CHECK(h_gso != NULL, "h_gso");
    for (int bi = 0; bi < 3; bi++) {
        CHECK(pc_replay(bucket_graphs[bi], st) == PC_OK, "replay bucket %d", bi);
        size_t sb = bucket_rows[bi] * GV * sizeof(float);
        CHECK(pc_download(h_gso, pc_graph_shared_output_base(gso), sb, st) == PC_OK &&
              pc_sync_stream(st) == PC_OK, "download bucket %d", bi);
        float exp_v = (float)(bi + 1) * 1.25f;
        size_t bdiff = 0;
        for (size_t e = 0; e < bucket_rows[bi] * GV; e++) {
            if (memcmp(&h_gso[e], &exp_v, sizeof(float)) != 0) bdiff += sizeof(float);
        }
        CHECK(bdiff == 0, "bucket %d shared slice mismatch: %zu diff bytes", bi, bdiff);
        pc_graph_free(bucket_graphs[bi]);
    }
    printf("[real-gpu] PcGraphSharedOutput: shared=%.2f MiB, unshared=%.2f MiB, saved=%.2f MiB across %zu buckets (0 diff bytes)\n",
           (double)gst.allocated_bytes / (1024.0 * 1024.0),
           (double)gst.unshared_total_bytes / (1024.0 * 1024.0),
           (double)gst.saved_bytes / (1024.0 * 1024.0),
           gst.bound_buckets);
    CHECK(gst.saved_bytes == 4u * GV * sizeof(float), "expected 4*GV*4 saved bytes");

    /* 4. Real GPU ping-pong residual swap parity across cache miss + 2nd/3rd-chunk cache hits (#1270)! */
    {
        PcBuffer d_pp_a_ref = 0, d_pp_b_ref = 0, d_pp_a_bg = 0, d_pp_b_bg = 0;
        CHECK(pc_alloc(B, &d_pp_a_ref) == PC_OK && pc_alloc(B, &d_pp_b_ref) == PC_OK &&
              pc_alloc(B, &d_pp_a_bg) == PC_OK && pc_alloc(B, &d_pp_b_bg) == PC_OK, "alloc real ping-pong");
        for (int has_ple = 1; has_ple >= 0; has_ple--) {
            RealGpuPingPongCtx r_ref = { k_affine, k_attn, d_in, d_pp_a_ref, d_pp_b_ref, N, 0, has_ple, 0, 0 };
            RealGpuPingPongCtx r_bg  = { k_affine, k_attn, d_in, d_pp_a_bg,  d_pp_b_bg,  N, 0, has_ple, 0, 0 };
            int64_t pkey[2] = { N + 1, (int64_t)has_ple };
            for (int chunk = 0; chunk < 3; chunk++) {
                r_ref.live_pos = (int64_t)chunk * 512;
                r_bg.live_pos  = (int64_t)chunk * 512;
                for (int64_t i = 0; i < N; i++) {
                    h_init[i] = (float)(((i * 7) + chunk * 29) % 113) * 0.03125f;
                }
                CHECK(pc_upload(d_in, h_init, B, st) == PC_OK, "pp upload");
                CHECK(pc_fill(d_pp_b_bg, 0x7FC00000u, (size_t)N, st) == PC_OK, "pp poison NaN");
                CHECK(real_gpu_pingpong_body(st, &r_ref) == PC_OK, "pp eager");
                r_bg.out_res_hc = d_pp_b_bg;
                CHECK(pc_breakable_run(bg, st, pkey, 2, 1, real_gpu_pingpong_body, &r_bg) == PC_OK, "pp bg");
                r_bg.out_res_hc = d_pp_b_bg;
                CHECK(r_bg.body_calls == 3, "pp body_calls=%d != 3 on chunk %d", r_bg.body_calls, chunk);
                CHECK(pc_download(h_ref, r_ref.out_res_hc, B, st) == PC_OK &&
                      pc_download(h_bg,  r_bg.out_res_hc,  B, st) == PC_OK &&
                      pc_sync_stream(st) == PC_OK, "pp download");
                CHECK(memcmp(h_ref, h_bg, B) == 0,
                      "real-gpu ping-pong mismatch (has_ple=%d chunk=%d)", has_ple, chunk);
            }
        }
        pc_free(d_pp_a_ref); pc_free(d_pp_b_ref); pc_free(d_pp_a_bg); pc_free(d_pp_b_bg);
    }

    free(h_gso);
    pc_graph_shared_output_release(gso);
    pc_breakable_destroy(bg);
    free(h_init); free(h_ref); free(h_bg); free(h_sref); free(h_sbg);
    pc_free(d_in); pc_free(d_work_ref); pc_free(d_work_bg); pc_free(d_state_ref); pc_free(d_state_bg);
    pc_destroy_stream(st);
    pc_unload(mod);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--mock-lib") == 0) {
        return run_mock_suite(argv[2]);
    }
    if (argc == 2 && strcmp(argv[1], "--real-gpu") == 0) {
        return run_real_gpu_suite();
    }
    fprintf(stderr, "usage: %s --mock-lib <path> | --real-gpu\n", argv[0]);
    return 2;
}
#endif /* !BUILD_MOCK_LIB */
