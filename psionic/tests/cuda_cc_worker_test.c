/* Deterministic unit + ASan/UBSan test for NVIDIA Confidential Computing runtime hygiene (#1267):
     1. Build mock driver/NVML library:
          cc -std=c11 -O2 -Wall -Wextra -Werror -DBUILD_MOCK_LIB -shared -fPIC \
             psionic/tests/cuda_cc_worker_test.c -o /tmp/libmock_cc.so
     2. Build test runner:
          cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
             -Ipsionic/platform psionic/tests/cuda_cc_worker_test.c \
             psionic/platform/cuda-host.c psionic/platform/cuda-cc-worker.c \
             -ldl -lpthread -o /tmp/cuda_cc_worker_test
     3. Run deterministic mock suite:
          /tmp/cuda_cc_worker_test --mock-lib /tmp/libmock_cc.so
     4. Optional real-GPU smoke suite (< 4 MiB VRAM):
          /tmp/cuda_cc_worker_test --real-gpu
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
    unsigned int environment;
    unsigned int ccFeature;
    unsigned int devToolsMode;
} MockNvmlState;

typedef struct {
    int      id;
    uint64_t sync_calls;
} MockStream;

typedef struct {
    int       recorded;
    uint64_t  sync_calls;
} MockEvent;

typedef struct MockKernel {
    char name[64];
    struct MockKernel *next;
} MockKernel;

typedef struct {
    MockKernel *kernels;
} MockModule;

static pthread_mutex_t g_mock_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_host_alloc_calls    = 0;
static uint64_t g_event_elapsed_calls = 0;
static uint64_t g_stream_sync_calls   = 0;
static uint64_t g_stream_wait_calls   = 0;
static uint64_t g_event_sync_calls    = 0;
static uint64_t g_nvml_state_calls    = 0;
static uint64_t g_gt_counter_ns       = 1000000000ULL;
static int      g_d2h_sleep_us        = 0;
static int      g_next_stream_id      = 1;

void mock_reset_counters(void) {
    pthread_mutex_lock(&g_mock_mu);
    g_host_alloc_calls    = 0;
    g_event_elapsed_calls = 0;
    g_stream_sync_calls   = 0;
    g_stream_wait_calls   = 0;
    g_event_sync_calls    = 0;
    g_nvml_state_calls    = 0;
    g_d2h_sleep_us        = 0;
    pthread_mutex_unlock(&g_mock_mu);
}

void mock_set_d2h_sleep_us(int us) {
    pthread_mutex_lock(&g_mock_mu);
    g_d2h_sleep_us = us;
    pthread_mutex_unlock(&g_mock_mu);
}

uint64_t mock_get_host_alloc_calls(void)    { pthread_mutex_lock(&g_mock_mu); uint64_t v = g_host_alloc_calls;    pthread_mutex_unlock(&g_mock_mu); return v; }
uint64_t mock_get_event_elapsed_calls(void) { pthread_mutex_lock(&g_mock_mu); uint64_t v = g_event_elapsed_calls; pthread_mutex_unlock(&g_mock_mu); return v; }
uint64_t mock_get_stream_sync_calls(void)   { pthread_mutex_lock(&g_mock_mu); uint64_t v = g_stream_sync_calls;   pthread_mutex_unlock(&g_mock_mu); return v; }
uint64_t mock_get_stream_wait_calls(void)   { pthread_mutex_lock(&g_mock_mu); uint64_t v = g_stream_wait_calls;   pthread_mutex_unlock(&g_mock_mu); return v; }
uint64_t mock_get_event_sync_calls(void)    { pthread_mutex_lock(&g_mock_mu); uint64_t v = g_event_sync_calls;    pthread_mutex_unlock(&g_mock_mu); return v; }
uint64_t mock_get_nvml_state_calls(void)    { pthread_mutex_lock(&g_mock_mu); uint64_t v = g_nvml_state_calls;    pthread_mutex_unlock(&g_mock_mu); return v; }

/* ---- Mock NVML entry points ---- */
int nvmlInit_v2(void) {
    const char *m = getenv("MOCK_NVML_MODE");
    if (m && strcmp(m, "init_fail") == 0) return 999;
    return 0;
}

int nvmlShutdown(void) {
    return 0;
}

int nvmlSystemGetConfComputeSettings(MockNvmlSettingsV1 *s) {
    if (!s) return 1;
    unsigned int expected_v1 = (unsigned int)(sizeof(MockNvmlSettingsV1) | (1u << 24));
    if (s->version != expected_v1) return 7; /* NVML_ERROR_INVALID_ARGUMENT */
    const char *m = getenv("MOCK_NVML_MODE");
    if (!m || strcmp(m, "settings_off") == 0) {
        s->ccFeature = 0;
        s->multiGpuMode = 0;
        return 0;
    }
    if (strcmp(m, "settings_cc") == 0) {
        s->ccFeature = 1;
        s->multiGpuMode = 0;
        return 0;
    }
    if (strcmp(m, "settings_ppcie") == 0) {
        s->ccFeature = 0;
        s->multiGpuMode = 1;
        return 0;
    }
    if (strcmp(m, "fallback_state_on") == 0 || strcmp(m, "fallback_state_off") == 0) {
        return 3; /* NVML_ERROR_NOT_SUPPORTED */
    }
    return 3;
}

int nvmlSystemGetConfComputeState(MockNvmlState *st) {
    if (!st) return 1;
    pthread_mutex_lock(&g_mock_mu);
    g_nvml_state_calls++;
    pthread_mutex_unlock(&g_mock_mu);
    const char *m = getenv("MOCK_NVML_MODE");
    if (m && strcmp(m, "fallback_state_on") == 0) {
        st->environment = 1;
        st->ccFeature = 1;
        st->devToolsMode = 0;
        return 0;
    }
    st->environment = 0;
    st->ccFeature = 0;
    st->devToolsMode = 0;
    return 0;
}

/* ---- Mock CUDA Driver API entry points ---- */
CUresult cuInit(unsigned flags) { (void)flags; return 0; }
CUresult cuDriverGetVersion(int *v) { if (v) *v = 12090; return 0; }
CUresult cuDeviceGetCount(int *c) { if (c) *c = 1; return 0; }
CUresult cuDeviceGet(CUdevice *d, int ordinal) { if (d) *d = ordinal; return 0; }
CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
    (void)dev;
    if (name && len > 0) snprintf(name, (size_t)len, "Mock H100 CC GPU");
    return 0;
}
CUresult cuDeviceGetAttribute(int *pi, int attrib, CUdevice dev) {
    (void)dev;
    if (!pi) return 1;
    int sm = 89;
    const char *sm_env = getenv("MOCK_CUDA_SM");
    if (sm_env && *sm_env) sm = atoi(sm_env);
    switch (attrib) {
        case 75: *pi = sm / 10; break;
        case 76: *pi = sm % 10; break;
        case 16: *pi = 132; break;
        case 1:  *pi = 1024; break;
        case 8:  *pi = 49152; break;
        case 38: *pi = 50 * 1024 * 1024; break;
        case 36: *pi = 2619000; break;
        case 37: *pi = 5120; break;
        case 95: *pi = 1; break;
        case 108: *pi = 32 * 1024 * 1024; break;
        case 109: *pi = 64 * 1024 * 1024; break;
        default: *pi = 0; break;
    }
    return 0;
}
CUresult cuDevicePrimaryCtxRetain(CUcontext *ctx, CUdevice dev) { (void)dev; if (ctx) *ctx = (void *)(uintptr_t)0xCAFE0001ULL; return 0; }
CUresult cuDevicePrimaryCtxRelease_v2(CUdevice dev) { (void)dev; return 0; }
CUresult cuDevicePrimaryCtxReset_v2(CUdevice dev) { (void)dev; return 0; }
CUresult cuCtxSetCurrent(CUcontext ctx) { (void)ctx; return 0; }
CUresult cuCtxSynchronize(void) { return 0; }
CUresult cuMemGetInfo_v2(size_t *f, size_t *t) {
    if (f) *f = 80ULL << 30;
    if (t) *t = 80ULL << 30;
    return 0;
}
CUresult cuModuleLoadDataEx(void **mod, const void *img, unsigned nopt, void *opts, void **vals) {
    (void)nopt; (void)opts; (void)vals;
    if (!mod || !img) return 1;
    MockModule *m = (MockModule *)calloc(1, sizeof(MockModule));
    *mod = m;
    return 0;
}
CUresult cuModuleUnload(void *mod) {
    MockModule *m = (MockModule *)mod;
    if (m) {
        MockKernel *k = m->kernels;
        while (k) {
            MockKernel *nx = k->next;
            free(k);
            k = nx;
        }
        free(m);
    }
    return 0;
}
CUresult cuModuleGetFunction(void **fn, void *mod, const char *name) {
    if (!fn || !mod || !name) return 1;
    MockModule *m = (MockModule *)mod;
    MockKernel *k = (MockKernel *)calloc(1, sizeof(MockKernel));
    snprintf(k->name, sizeof(k->name), "%s", name);
    k->next = m->kernels;
    m->kernels = k;
    *fn = k;
    return 0;
}
CUresult cuMemAlloc_v2(uint64_t *dptr, size_t bytes) {
    if (!dptr || bytes == 0) return 1;
    void *p = calloc(1, bytes);
    if (!p) return 2;
    *dptr = (uint64_t)(uintptr_t)p;
    return 0;
}
CUresult cuMemFree_v2(uint64_t dptr) {
    free((void *)(uintptr_t)dptr);
    return 0;
}
CUresult cuMemAllocHost_v2(void **pp, size_t bytes) {
    if (!pp) return 1;
    pthread_mutex_lock(&g_mock_mu);
    g_host_alloc_calls++;
    pthread_mutex_unlock(&g_mock_mu);
    *pp = calloc(1, bytes > 0 ? bytes : 16u);
    return *pp ? 0 : 2;
}
CUresult cuMemFreeHost(void *p) { free(p); return 0; }
CUresult cuMemcpyHtoDAsync_v2(uint64_t dst, const void *src, size_t bytes, void *stream) {
    (void)stream;
    if (bytes > 0) memcpy((void *)(uintptr_t)dst, src, bytes);
    return 0;
}
CUresult cuMemcpyDtoHAsync_v2(void *dst, uint64_t src, size_t bytes, void *stream) {
    (void)stream;
    pthread_mutex_lock(&g_mock_mu);
    int slp = g_d2h_sleep_us;
    pthread_mutex_unlock(&g_mock_mu);
    if (slp > 0) {
        struct timespec ts;
        ts.tv_sec  = slp / 1000000;
        ts.tv_nsec = (long)(slp % 1000000) * 1000L;
        nanosleep(&ts, NULL);
    }
    if (bytes > 0) memcpy(dst, (const void *)(uintptr_t)src, bytes);
    return 0;
}
CUresult cuMemcpyDtoDAsync_v2(uint64_t dst, uint64_t src, size_t bytes, void *stream) {
    (void)stream;
    if (bytes > 0) memcpy((void *)(uintptr_t)dst, (const void *)(uintptr_t)src, bytes);
    return 0;
}
CUresult cuMemsetD32Async(uint64_t dst, unsigned val, size_t words, void *stream) {
    (void)stream;
    uint32_t *p = (uint32_t *)(uintptr_t)dst;
    for (size_t i = 0; i < words; i++) p[i] = val;
    return 0;
}
CUresult cuStreamCreate(void **st, unsigned flags) {
    (void)flags;
    MockStream *s = (MockStream *)calloc(1, sizeof(MockStream));
    pthread_mutex_lock(&g_mock_mu);
    s->id = g_next_stream_id++;
    pthread_mutex_unlock(&g_mock_mu);
    *st = s;
    return 0;
}
CUresult cuStreamSynchronize(void *st) {
    pthread_mutex_lock(&g_mock_mu);
    g_stream_sync_calls++;
    if (st) ((MockStream *)st)->sync_calls++;
    pthread_mutex_unlock(&g_mock_mu);
    return 0;
}
CUresult cuStreamDestroy_v2(void *st) { free(st); return 0; }
CUresult cuStreamBeginCapture_v2(void *st, int mode) { (void)st; (void)mode; return 0; }
CUresult cuStreamEndCapture(void *st, void **g) { (void)st; if (g) *g = calloc(1, 8); return 0; }
CUresult cuGraphInstantiateWithFlags(void **ge, void *g, unsigned long long fl) { (void)g; (void)fl; if (ge) *ge = calloc(1, 8); return 0; }
CUresult cuGraphCreate(void **g, unsigned fl) { (void)fl; if (g) *g = calloc(1, 8); return 0; }
CUresult cuGraphAddKernelNode(void **n, void *g, const void *const *d, size_t nd, const void *p) { (void)g; (void)d; (void)nd; (void)p; if (n) *n = (void *)1; return 0; }
CUresult cuGraphExecKernelNodeSetParams(void *ge, void *n, const void *p) { (void)ge; (void)n; (void)p; return 0; }
CUresult cuGraphLaunch(void *ge, void *st) { (void)ge; (void)st; return 0; }
CUresult cuGraphDestroy(void *g) { free(g); return 0; }
CUresult cuGraphExecDestroy(void *ge) { free(ge); return 0; }
CUresult cuEventCreate(void **ev, unsigned fl) { (void)fl; *ev = calloc(1, sizeof(MockEvent)); return 0; }
CUresult cuEventDestroy_v2(void *ev) { free(ev); return 0; }
CUresult cuEventRecord(void *ev, void *st) { (void)st; if (ev) ((MockEvent *)ev)->recorded = 1; return 0; }
CUresult cuEventSynchronize(void *ev) {
    pthread_mutex_lock(&g_mock_mu);
    g_event_sync_calls++;
    if (ev) ((MockEvent *)ev)->sync_calls++;
    pthread_mutex_unlock(&g_mock_mu);
    return 0;
}
CUresult cuStreamWaitEvent(void *st, void *ev, unsigned fl) {
    (void)st; (void)ev; (void)fl;
    pthread_mutex_lock(&g_mock_mu);
    g_stream_wait_calls++;
    pthread_mutex_unlock(&g_mock_mu);
    return 0;
}
CUresult cuEventElapsedTime_v2(float *ms, void *a, void *b) {
    (void)a; (void)b;
    pthread_mutex_lock(&g_mock_mu);
    g_event_elapsed_calls++;
    pthread_mutex_unlock(&g_mock_mu);
    if (ms) *ms = 0.25f;
    return 0;
}
CUresult cuLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz,
                        unsigned bx, unsigned by, unsigned bz, unsigned smem,
                        void *st, void **params, void **extra) {
    (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)smem; (void)st; (void)extra;
    MockKernel *k = (MockKernel *)f;
    if (k && strcmp(k->name, "pc_globaltimer_write") == 0 && params && params[0]) {
        uint64_t addr = *(const uint64_t *)params[0];
        pthread_mutex_lock(&g_mock_mu);
        g_gt_counter_ns += 12500ULL;
        uint64_t v = g_gt_counter_ns;
        pthread_mutex_unlock(&g_mock_mu);
        *(uint64_t *)(uintptr_t)addr = v;
    }
    return 0;
}
CUresult cuCtxSetLimit(int lim, size_t val) { (void)lim; (void)val; return 0; }
CUresult cuGetErrorString(CUresult r, const char **out) {
    (void)r;
    if (out) *out = "mock_cuda_error";
    return 0;
}

#else /* !BUILD_MOCK_LIB */

#include "cuda-host.h"
#include "cuda-cc-worker.h"

#include <dlfcn.h>
#include <pthread.h>

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

typedef void     (*MockResetFn)(void);
typedef void     (*MockSetSleepFn)(int);
typedef uint64_t (*MockGetU64Fn)(void);

typedef struct {
    void          *dl;
    MockResetFn    reset;
    MockSetSleepFn set_sleep;
    MockGetU64Fn   host_allocs;
    MockGetU64Fn   ev_elapsed;
    MockGetU64Fn   stream_syncs;
    MockGetU64Fn   stream_waits;
    MockGetU64Fn   ev_syncs;
    MockGetU64Fn   nvml_states;
} MockApi;

static void load_mock_api(const char *path, MockApi *m) {
    memset(m, 0, sizeof(*m));
    m->dl = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    CHECK(m->dl != NULL, "dlopen(%s) failed: %s", path, dlerror());
    void *s;
    s = dlsym(m->dl, "mock_reset_counters");     memcpy(&m->reset, &s, sizeof s);
    s = dlsym(m->dl, "mock_set_d2h_sleep_us");   memcpy(&m->set_sleep, &s, sizeof s);
    s = dlsym(m->dl, "mock_get_host_alloc_calls");    memcpy(&m->host_allocs, &s, sizeof s);
    s = dlsym(m->dl, "mock_get_event_elapsed_calls"); memcpy(&m->ev_elapsed, &s, sizeof s);
    s = dlsym(m->dl, "mock_get_stream_sync_calls");   memcpy(&m->stream_syncs, &s, sizeof s);
    s = dlsym(m->dl, "mock_get_stream_wait_calls");   memcpy(&m->stream_waits, &s, sizeof s);
    s = dlsym(m->dl, "mock_get_event_sync_calls");    memcpy(&m->ev_syncs, &s, sizeof s);
    s = dlsym(m->dl, "mock_get_nvml_state_calls");    memcpy(&m->nvml_states, &s, sizeof s);
    CHECK(m->reset && m->set_sleep && m->host_allocs && m->ev_elapsed && m->stream_syncs, "missing mock helpers");
}

static void write_u16_le(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}
static void write_u64_le(uint8_t *p, uint64_t v) {
    write_u32_le(p, (uint32_t)v);
    write_u32_le(p + 4, (uint32_t)(v >> 32));
}

/* Builds a minimal 1-entry .ptxb bundle (zero SHA-256 = skip digest check per cuda-host.c:785) */
static size_t build_single_slice_ptxb(uint8_t *buf, size_t cap, uint32_t sm, uint32_t flags,
                                      const uint8_t *payload, size_t payload_len) {
    size_t offset = 72u; /* (16 + 56) = 72, 8-byte aligned */
    size_t total  = offset + payload_len + (flags == PC_PTXB_FLAG_PTX ? 1u : 0u);
    CHECK(total <= cap, "ptxb buffer too small");
    memset(buf, 0, total);
    memcpy(buf, PC_PTXB_MAGIC, PC_PTXB_MAGIC_LEN);
    write_u16_le(buf + 6, PC_PTXB_VERSION);
    write_u32_le(buf + 8, 1u);
    write_u32_le(buf + 12, 0u);
    write_u32_le(buf + 16, sm);
    write_u32_le(buf + 20, flags);
    write_u64_le(buf + 24, offset);
    write_u64_le(buf + 32, payload_len);
    memcpy(buf + offset, payload, payload_len);
    return total;
}

typedef struct {
    PcBuffer src;
    uint32_t *dst;
    size_t   bytes;
    const MockApi *mock;
    uint64_t syncs_at_cleanup;
    int      cleaned;
} PartialFailCtx;

static PcStatus partial_fail_copy_cb(PcStream d2h_stream, void *user_ctx) {
    PartialFailCtx *ctx = (PartialFailCtx *)user_ctx;
    /* Enqueue first half of copy, then return failure! */
    PcStatus st = pc_download_raw(ctx->dst, ctx->src, ctx->bytes, d2h_stream);
    CHECK(st == PC_OK, "partial copy enqueue failed");
    return PC_DRIVER;
}

static void partial_fail_cleanup_cb(void *user_ctx) {
    PartialFailCtx *ctx = (PartialFailCtx *)user_ctx;
    if (ctx->mock) ctx->syncs_at_cleanup = ctx->mock->stream_syncs();
    ctx->cleaned = 1;
}

typedef struct {
    PcCopyDone **dones;
    int          count;
    int          ok_count;
} DrainWaitArgs;

static void *drain_wait_thread(void *arg) {
    DrainWaitArgs *a = (DrainWaitArgs *)arg;
    for (int i = 0; i < a->count; i++) {
        if (pc_cc_done_wait_and_release(a->dones[i]) == PC_OK) {
            a->ok_count++;
        }
    }
    return NULL;
}

static void test_override_and_nvml_matrix(const MockApi *m) {
    int en = -1;
    CHECK(pc_parse_cc_override(NULL, &en) == 0 && en == 0, "NULL override");
    CHECK(pc_parse_cc_override("", &en) == 0 && en == 0, "empty override");
    CHECK(pc_parse_cc_override("1", &en) == 1 && en == 1, "1 override");
    CHECK(pc_parse_cc_override("TRUE", &en) == 1 && en == 1, "TRUE override");
    CHECK(pc_parse_cc_override("Yes", &en) == 1 && en == 1, "Yes override");
    CHECK(pc_parse_cc_override("y", &en) == 1 && en == 1, "y override");
    CHECK(pc_parse_cc_override("0", &en) == 1 && en == 0, "0 override");
    CHECK(pc_parse_cc_override("False", &en) == 1 && en == 0, "False override");
    CHECK(pc_parse_cc_override("no", &en) == 1 && en == 0, "no override");
    CHECK(pc_parse_cc_override("N", &en) == 1 && en == 0, "N override");
    CHECK(pc_parse_cc_override("bogus", &en) == -1, "bogus override must fail");
    CHECK(pc_parse_cc_override("2", &en) == -1, "2 override must fail");

    /* Invalid PSIONIC_FORCE_CONFIDENTIAL_COMPUTE must fail closed in pc_open! */
    setenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE", "invalid_bool", 1);
    pc_cc_reset_for_test();
    PcDeviceInfo info;
    CHECK(pc_open(&info) == PC_ARGUMENT, "pc_open must fail closed on invalid override");
    CHECK(strstr(pc_log(), "PSIONIC_FORCE_CONFIDENTIAL_COMPUTE") != NULL, "pc_log must name env var");

    /* Unset override -> NVML Settings -> State fallback matrix */
    unsetenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE");
    m->reset();

    setenv("MOCK_NVML_MODE", "settings_cc", 1);
    pc_cc_reset_for_test();
    CHECK(pc_is_confidential_compute() == 1, "NVML settings ccFeature=1");
    CHECK(m->nvml_states() == 0, "State should not be called when Settings succeeds");

    setenv("MOCK_NVML_MODE", "settings_ppcie", 1);
    pc_cc_reset_for_test();
    CHECK(pc_is_confidential_compute() == 1, "NVML settings multiGpuMode=PPCIE");

    setenv("MOCK_NVML_MODE", "settings_off", 1);
    pc_cc_reset_for_test();
    CHECK(pc_is_confidential_compute() == 0, "NVML settings disabled");

    setenv("MOCK_NVML_MODE", "fallback_state_on", 1);
    pc_cc_reset_for_test();
    CHECK(pc_is_confidential_compute() == 1, "NVML Settings NOT_SUPPORTED -> State=1 fallback");
    CHECK(m->nvml_states() == 1, "State must be queried once on NOT_SUPPORTED");

    setenv("MOCK_NVML_MODE", "fallback_state_off", 1);
    pc_cc_reset_for_test();
    CHECK(pc_is_confidential_compute() == 0, "NVML Settings NOT_SUPPORTED -> State=0 fallback");

    setenv("MOCK_NVML_MODE", "init_fail", 1);
    pc_cc_reset_for_test();
    CHECK(pc_is_confidential_compute() == 0, "NVML init failure defaults off");
}

static void test_mock_full_suite(const char *mock_path) {
    MockApi m;
    load_mock_api(mock_path, &m);
    setenv("PSIONIC_LIBCUDA", mock_path, 1);
    setenv("PSIONIC_LIBNVML", mock_path, 1);
    setenv("PSIONIC_NO_PTX_CACHE", "1", 1);
    setenv("MOCK_CUDA_SM", "89", 1);

    test_override_and_nvml_matrix(&m);

    /* Open device with CC=0 first: verify pinned cuMemAllocHost is used */
    setenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE", "0", 1);
    pc_cc_reset_for_test();
    m.reset();
    PcDeviceInfo info;
    CHECK(pc_open(&info) == PC_OK, "pc_open CC=0 failed: %s", pc_log());
    void *pin_buf = NULL;
    CHECK(pc_host_alloc(4096, &pin_buf) == PC_OK && pin_buf != NULL, "pc_host_alloc CC=0");
    CHECK(pc_host_is_pageable(pin_buf) == 0, "CC=0 buffer should be pinned");
    CHECK(m.host_allocs() == 1, "cuMemAllocHost should be called once under CC=0");
    CHECK(pc_host_free(pin_buf) == PC_OK, "pc_host_free CC=0");

    /* Switch to CC=1: verify pageable 64B-aligned allocation with zero cuMemAllocHost calls */
    setenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE", "1", 1);
    pc_cc_reset_for_test();
    CHECK(pc_is_confidential_compute() == 1, "CC=1 forced");
    uint64_t ha_before = m.host_allocs();
    void *page_buf = NULL;
    CHECK(pc_host_alloc(8192, &page_buf) == PC_OK && page_buf != NULL, "pc_host_alloc CC=1");
    CHECK(((uintptr_t)page_buf & 63u) == 0u, "CC=1 pageable buffer must be 64B aligned");
    CHECK(pc_host_is_pageable(page_buf) == 1, "CC=1 buffer must be tracked as pageable");
    CHECK(m.host_allocs() == ha_before, "CC=1 must make zero cuMemAllocHost calls");

    /* Flip CC back to 0 and verify pc_host_free still frees page_buf via pageable path cleanly! */
    setenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE", "0", 1);
    pc_cc_reset_for_test();
    CHECK(pc_host_free(page_buf) == PC_OK, "pc_host_free across CC reset");
    CHECK(pc_host_is_pageable(page_buf) == 0, "page_buf removed from pageable table");

    /* Re-enable CC=1 for PcAsyncD2HWorker + globaltimer + CUDA_DISABLE_PTX_JIT=1 tests */
    setenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE", "1", 1);
    pc_cc_reset_for_test();

    PcStream prod = NULL;
    CHECK(pc_stream(&prod) == PC_OK, "pc_stream(prod)");
    PcAsyncD2HWorker *worker = NULL;
    CHECK(pc_cc_worker_create(8, &worker) == PC_OK && worker != NULL, "pc_cc_worker_create");

    /* 1. Multi-item FIFO ordering + multi-slice (>4 heap slices & <=4 inline slices) */
    enum { N_ITEMS = 16, WORDS_PER = 64 };
    PcBuffer dev_bufs[N_ITEMS];
    uint32_t *host_dsts[N_ITEMS];
    PcCopyDone *dones[N_ITEMS];
    m.set_sleep(400); /* 0.4ms simulated encrypted bounce stall per D2H */
    for (int i = 0; i < N_ITEMS; i++) {
        CHECK(pc_alloc(WORDS_PER * sizeof(uint32_t), &dev_bufs[i]) == PC_OK, "pc_alloc");
        CHECK(pc_host_alloc(WORDS_PER * sizeof(uint32_t), (void **)&host_dsts[i]) == PC_OK, "pc_host_alloc");
        uint32_t pat[WORDS_PER];
        for (int w = 0; w < WORDS_PER; w++) pat[w] = (uint32_t)(0xA5000000u | ((unsigned)i << 8) | (unsigned)w);
        CHECK(pc_upload(dev_bufs[i], pat, sizeof(pat), prod) == PC_OK, "pc_upload");
        if (i % 3 == 0) {
            /* 6 slices -> exercises heap_slices path */
            PcCcD2HSlice sl6[6];
            size_t chunk_w = 10;
            for (int s = 0; s < 5; s++) {
                sl6[s].dst   = host_dsts[i] + (size_t)s * chunk_w;
                sl6[s].src   = dev_bufs[i] + (uint64_t)((size_t)s * chunk_w * sizeof(uint32_t));
                sl6[s].bytes = chunk_w * sizeof(uint32_t);
            }
            sl6[5].dst   = host_dsts[i] + 50;
            sl6[5].src   = dev_bufs[i] + 50u * sizeof(uint32_t);
            sl6[5].bytes = 14u * sizeof(uint32_t);
            CHECK(pc_cc_worker_submit_d2h_batch(worker, prod, sl6, 6u, &dones[i]) == PC_OK, "submit_d2h_batch(6)");
        } else {
            CHECK(pc_cc_worker_submit_d2h(worker, prod, host_dsts[i], dev_bufs[i],
                                          WORDS_PER * sizeof(uint32_t), &dones[i]) == PC_OK, "submit_d2h");
        }
    }
    for (int i = 0; i < N_ITEMS; i++) {
        CHECK(pc_cc_done_wait_and_release(dones[i]) == PC_OK, "done_wait(%d)", i);
        for (int w = 0; w < WORDS_PER; w++) {
            uint32_t exp = (uint32_t)(0xA5000000u | ((unsigned)i << 8) | (unsigned)w);
            CHECK(host_dsts[i][w] == exp, "mismatch item %d word %d: got 0x%x exp 0x%x", i, w, host_dsts[i][w], exp);
        }
    }
    CHECK(m.ev_syncs() >= N_ITEMS && m.stream_waits() >= N_ITEMS, "event sync + stream wait recorded");

    /* 2. Partial-copy failure propagation & unconditional stream fence BEFORE cleanup/done */
    uint64_t syncs_before = m.stream_syncs();
    PartialFailCtx pf;
    memset(&pf, 0, sizeof(pf));
    pf.src   = dev_bufs[0];
    pf.dst   = host_dsts[0];
    pf.bytes = 16u * sizeof(uint32_t);
    pf.mock  = &m;
    memset(pf.dst, 0, pf.bytes);
    PcCopyDone *pf_done = NULL;
    CHECK(pc_cc_worker_submit_fn(worker, prod, partial_fail_copy_cb, partial_fail_cleanup_cb, &pf, &pf_done) == PC_OK, "submit_fn");
    PcStatus pf_st = pc_cc_done_wait_and_release(pf_done);
    CHECK(pf_st == PC_DRIVER, "expected PC_DRIVER on partial failure, got %d", (int)pf_st);
    CHECK(pf.cleaned == 1, "cleanup_fn must run");
    CHECK(pf.syncs_at_cleanup > syncs_before, "d2h_stream MUST be synchronized BEFORE cleanup_fn and done signal!");

    /* 3. Graceful shutdown drain: enqueue 8 slow copies and immediately destroy worker */
    m.set_sleep(1500);
    PcCopyDone *drain_dones[8];
    for (int i = 0; i < 8; i++) {
        memset(host_dsts[i], 0, WORDS_PER * sizeof(uint32_t));
        CHECK(pc_cc_worker_submit_d2h(worker, prod, host_dsts[i], dev_bufs[i],
                                      WORDS_PER * sizeof(uint32_t), &drain_dones[i]) == PC_OK, "submit drain %d", i);
    }
    DrainWaitArgs dwa = { drain_dones, 8, 0 };
    pthread_t waiter_th;
    CHECK(pthread_create(&waiter_th, NULL, drain_wait_thread, &dwa) == 0, "pthread_create waiter");
    pc_cc_worker_destroy(worker);
    worker = NULL;
    pthread_join(waiter_th, NULL);
    CHECK(dwa.ok_count == 8, "all 8 queued items must drain cleanly on destroy (got %d)", dwa.ok_count);
    for (int i = 0; i < 8; i++) {
        CHECK(host_dsts[i][0] == (uint32_t)(0xA5000000u | ((unsigned)i << 8)), "drained data intact %d", i);
    }
    m.set_sleep(0);

    for (int i = 0; i < N_ITEMS; i++) {
        pc_host_free(host_dsts[i]);
        pc_free(dev_bufs[i]);
    }

    /* 4. Device %globaltimer + CUDA_DISABLE_PTX_JIT=1 + PC_PASS_PROF zero-cuEventElapsedTime check */
    CHECK(pc_destroy_stream(prod) == PC_OK, "pc_destroy_stream(prod)");
    prod = NULL;
    CHECK(pc_reset_context() == PC_OK, "pc_reset_context");
    setenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE", "1", 1);
    setenv("CUDA_DISABLE_PTX_JIT", "1", 1);
    setenv("PC_PASS_PROF", "1", 1);
    setenv("PC_PASS_PROF_STEP", "1", 1);
    pc_cc_reset_for_test();
    m.reset();

    CHECK(pc_open(&info) == PC_OK, "pc_open with PC_PASS_PROF=1 & CUDA_DISABLE_PTX_JIT=1");
    CHECK(pc_stream(&prod) == PC_OK, "pc_stream");

    /* PTX-only .ptxb MUST be rejected under CUDA_DISABLE_PTX_JIT=1 */
    const char *sample_ptx = ".version 7.0\n.target sm_75\n.address_size 64\n.visible .entry dummy_k() { ret; }\n";
    uint8_t ptx_bundle[512];
    size_t ptx_blen = build_single_slice_ptxb(ptx_bundle, sizeof(ptx_bundle), 75u, PC_PTXB_FLAG_PTX,
                                              (const uint8_t *)sample_ptx, strlen(sample_ptx));
    PcModule bad_mod = NULL;
    CHECK(pc_compile_bytes(ptx_bundle, ptx_blen, "ptx_only.ptxb", &bad_mod, NULL) == PC_COMPILE,
          "PTX-only .ptxb must fail under CUDA_DISABLE_PTX_JIT=1");
    CHECK(pc_verify_no_ptx_jit() == PC_COMPILE, "pc_verify_no_ptx_jit must fail before native CUBIN load");

    /* Native ELF CUBIN .ptxb for sm_89 MUST succeed with zero PTX JIT */
    uint8_t fake_elf[32] = { 0x7f, 'E', 'L', 'F', 2, 1, 1, 0x33 };
    uint8_t cub_bundle[256];
    size_t cub_blen = build_single_slice_ptxb(cub_bundle, sizeof(cub_bundle), 89u, PC_PTXB_FLAG_CUBIN,
                                              fake_elf, sizeof(fake_elf));
    PcModule ok_mod = NULL;
    CHECK(pc_compile_bytes(cub_bundle, cub_blen, "cubin_sm89.ptxb", &ok_mod, NULL) == PC_OK,
          "native sm_89 CUBIN .ptxb must load under CUDA_DISABLE_PTX_JIT=1: %s", pc_log());
    CHECK(pc_ptx_jit_fallback_count() == 0, "0 PTX JIT fallbacks");
    CHECK(pc_native_cubin_load_count() == 1, "1 native CUBIN load");
    CHECK(pc_verify_no_ptx_jit() == PC_OK, "pc_verify_no_ptx_jit must pass: %s", pc_log());

    /* Verify pc_record_globaltimer monotonic delta > 0 under CUDA_DISABLE_PTX_JIT=1 */
    PcBuffer gt_dev = 0;
    uint64_t gt_host[2] = {0, 0};
    CHECK(pc_alloc(2u * sizeof(uint64_t), &gt_dev) == PC_OK, "pc_alloc gt_dev");
    CHECK(pc_record_globaltimer(gt_dev, 0, prod) == PC_OK, "pc_record_globaltimer(0): %s", pc_log());
    CHECK(pc_record_globaltimer(gt_dev, 1, prod) == PC_OK, "pc_record_globaltimer(1): %s", pc_log());
    CHECK(pc_download(gt_host, gt_dev, sizeof(gt_host), prod) == PC_OK, "pc_download gt");

    /* Also launch a profiled kernel to verify PC_PASS_PROF uses %globaltimer instead of cuEventElapsedTime */
    PcKernel dummy_k = NULL;
    CHECK(pc_kernel(ok_mod, "dummy_k", &dummy_k) == PC_OK, "pc_kernel");
    uint64_t elapsed_before = m.ev_elapsed();
    CHECK(pc_launch(dummy_k, 32, 32, NULL, 0, prod) == PC_OK, "pc_launch profiled");
    CHECK(pc_sync_stream(prod) == PC_OK, "pc_sync_stream flushes PC_PASS_PROF");
    CHECK(m.ev_elapsed() == elapsed_before, "PC_PASS_PROF under CC must make ZERO cuEventElapsedTime calls!");
    CHECK(gt_host[0] > 0 && gt_host[1] > gt_host[0], "globaltimer monotonic delta > 0 (%llu -> %llu)",
          (unsigned long long)gt_host[0], (unsigned long long)gt_host[1]);

    pc_free(gt_dev);
    pc_unload(ok_mod);
    pc_destroy_stream(prod);
    pc_reset_context();
    dlclose(m.dl);
    printf("PASS: cuda_cc_worker_test (mock NVML/CUDA + ASan/UBSan suite)\n");
}

static void test_real_gpu_smoke(void) {
    unsetenv("PSIONIC_LIBCUDA");
    unsetenv("PSIONIC_LIBNVML");
    setenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE", "1", 1);
    setenv("CUDA_DISABLE_PTX_JIT", "1", 1);
    pc_cc_reset_for_test();

    PcDeviceInfo info;
    PcStatus st = pc_open(&info);
    if (st == PC_ABSENT) {
        printf("SKIP: no live CUDA GPU available for --real-gpu (%s)\n", pc_log());
        return;
    }
    CHECK(st == PC_OK, "real GPU pc_open failed: %s", pc_log());
    CHECK(pc_is_confidential_compute() == 1, "forced CC=1 on real GPU");

    PcStream s = NULL;
    CHECK(pc_stream(&s) == PC_OK, "real GPU pc_stream");
    PcAsyncD2HWorker *w = NULL;
    CHECK(pc_cc_worker_create(16, &w) == PC_OK, "real GPU pc_cc_worker_create");

    /* Allocate < 1 MiB device & pageable host buffers */
    const size_t n_words = 1024;
    PcBuffer d_buf = 0, d_gt = 0;
    uint32_t *h_dst = NULL;
    uint32_t h_src[1024];
    for (size_t i = 0; i < n_words; i++) h_src[i] = (uint32_t)(0xCAFE0000u ^ (uint32_t)(i * 17u));

    CHECK(pc_alloc(n_words * sizeof(uint32_t), &d_buf) == PC_OK, "real GPU pc_alloc");
    CHECK(pc_alloc(2u * sizeof(uint64_t), &d_gt) == PC_OK, "real GPU pc_alloc gt");
    CHECK(pc_host_alloc(n_words * sizeof(uint32_t), (void **)&h_dst) == PC_OK, "real GPU pageable alloc");
    CHECK(pc_host_is_pageable(h_dst) == 1, "real GPU h_dst must be pageable under CC=1");

    /* Record %globaltimer before & after upload + fill on real GPU under CUDA_DISABLE_PTX_JIT=1! */
    CHECK(pc_record_globaltimer(d_gt, 0, s) == PC_OK, "real GPU globaltimer(0): %s", pc_log());
    CHECK(pc_upload(d_buf, h_src, sizeof(h_src), s) == PC_OK, "real GPU upload");
    CHECK(pc_record_globaltimer(d_gt, 1, s) == PC_OK, "real GPU globaltimer(1): %s", pc_log());

    uint64_t gt_stamps[2] = {0, 0};
    PcCcD2HSlice slices[2] = {
        { h_dst, d_buf, sizeof(h_src) },
        { gt_stamps, d_gt, sizeof(gt_stamps) }
    };
    CHECK(pc_cc_worker_d2h_batch_sync(w, s, slices, 2u) == PC_OK, "real GPU PcAsyncD2HWorker batch sync");
    CHECK(pc_ptx_jit_fallback_count() == 0, "real GPU 0 PTX JIT fallbacks");
    for (size_t i = 0; i < n_words; i++) {
        CHECK(h_dst[i] == h_src[i], "real GPU D2H mismatch at %zu", i);
    }
    CHECK(gt_stamps[0] > 0 && gt_stamps[1] > gt_stamps[0],
          "real GPU %%globaltimer monotonic delta > 0 (%llu -> %llu, dt=%llu ns)",
          (unsigned long long)gt_stamps[0], (unsigned long long)gt_stamps[1],
          (unsigned long long)(gt_stamps[1] - gt_stamps[0]));

    pc_cc_worker_destroy(w);
    pc_host_free(h_dst);
    pc_free(d_gt);
    pc_free(d_buf);
    pc_destroy_stream(s);
    pc_reset_context();
    printf("PASS: real GPU smoke (%s sm_%d%d, globaltimer dt=%llu ns, 0 PTX JIT)\n",
           info.name, info.major, info.minor, (unsigned long long)(gt_stamps[1] - gt_stamps[0]));
}

int main(int argc, char **argv) {
    const char *mock_lib = NULL;
    int real_gpu = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--mock-lib") == 0 && i + 1 < argc) {
            mock_lib = argv[++i];
        } else if (strcmp(argv[i], "--real-gpu") == 0) {
            real_gpu = 1;
        }
    }
    if (mock_lib) {
        test_mock_full_suite(mock_lib);
    }
    if (real_gpu) {
        test_real_gpu_smoke();
    }
    if (!mock_lib && !real_gpu) {
        fprintf(stderr, "Usage: %s [--mock-lib <path>] [--real-gpu]\n", argv[0]);
        return 2;
    }
    return 0;
}
#endif
