/* Firm reason: 5 (AC-09 / psionic#1280 Apple Metal 3/4 hardware fault-injection queue/residency
   recovery, 1,000-op async H2D/compute/D2H self-queue MTLSharedEvent guard, C=16 concurrent
   --cache-ram bounded <=2 pinned DMA staging, and pre-faulted D2H latency verification suite). */
/*
 * SPDX-License-Identifier: Apache-2.0
 */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef BUILD_MOCK_CUDA_LIB
/* Minimal mock CUDA driver shared library so `cuda-host.c` + `cuda-cc-worker.c` staged
   `cuMemAllocHost` (`<= 2` ring buffers) + `--cache-ram` budget accounting can be verified
   deterministically on macOS alongside Apple Metal M5 Max hardware tests. */
#include <pthread.h>

typedef int   CUresult;
typedef int   CUdevice;
typedef void *CUcontext;

static pthread_mutex_t g_mc_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_mc_host_allocs   = 0;
static uint64_t g_mc_host_frees    = 0;
static size_t   g_mc_pinned_live   = 0;
static size_t   g_mc_pinned_peak   = 0;
static uint64_t g_mc_d2h_calls     = 0;

typedef struct {
    size_t bytes;
    uint64_t magic;
} MockPinnedHdr;

void mock_ac09_reset(void) {
    pthread_mutex_lock(&g_mc_mu);
    g_mc_host_allocs = 0;
    g_mc_host_frees  = 0;
    g_mc_pinned_live = 0;
    g_mc_pinned_peak = 0;
    g_mc_d2h_calls   = 0;
    pthread_mutex_unlock(&g_mc_mu);
}
uint64_t mock_ac09_host_allocs(void) { pthread_mutex_lock(&g_mc_mu); uint64_t v = g_mc_host_allocs; pthread_mutex_unlock(&g_mc_mu); return v; }
uint64_t mock_ac09_host_frees(void)  { pthread_mutex_lock(&g_mc_mu); uint64_t v = g_mc_host_frees;  pthread_mutex_unlock(&g_mc_mu); return v; }
size_t   mock_ac09_pinned_live(void) { pthread_mutex_lock(&g_mc_mu); size_t v = g_mc_pinned_live;   pthread_mutex_unlock(&g_mc_mu); return v; }
size_t   mock_ac09_pinned_peak(void) { pthread_mutex_lock(&g_mc_mu); size_t v = g_mc_pinned_peak;   pthread_mutex_unlock(&g_mc_mu); return v; }
uint64_t mock_ac09_d2h_calls(void)   { pthread_mutex_lock(&g_mc_mu); uint64_t v = g_mc_d2h_calls;   pthread_mutex_unlock(&g_mc_mu); return v; }

CUresult cuInit(unsigned flags) { (void)flags; return 0; }
CUresult cuDriverGetVersion(int *v) { if (v) *v = 12090; return 0; }
CUresult cuDeviceGetCount(int *c) { if (c) *c = 1; return 0; }
CUresult cuDeviceGet(CUdevice *d, int ord) { if (d) *d = ord; return 0; }
CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
    (void)dev;
    if (name && len > 0) snprintf(name, (size_t)len, "Mock PCIe Gen5 GPU");
    return 0;
}
CUresult cuDeviceGetAttribute(int *pi, int attrib, CUdevice dev) {
    (void)dev;
    if (!pi) return 1;
    switch (attrib) {
        case 75: *pi = 9; break;
        case 76: *pi = 0; break;
        case 16: *pi = 132; break;
        case 1:  *pi = 1024; break;
        case 8:  *pi = 49152; break;
        case 38: *pi = 50 * 1024 * 1024; break;
        default: *pi = 0; break;
    }
    return 0;
}
CUresult cuDevicePrimaryCtxRetain(CUcontext *ctx, CUdevice dev) { (void)dev; if (ctx) *ctx = (void *)(uintptr_t)0xAC090001ULL; return 0; }
CUresult cuDevicePrimaryCtxRelease_v2(CUdevice dev) { (void)dev; return 0; }
CUresult cuDevicePrimaryCtxReset_v2(CUdevice dev) { (void)dev; return 0; }
CUresult cuCtxSetCurrent(CUcontext ctx) { (void)ctx; return 0; }
CUresult cuCtxSynchronize(void) { return 0; }
CUresult cuMemGetInfo_v2(size_t *f, size_t *t) { if (f) *f = 80ULL << 30; if (t) *t = 80ULL << 30; return 0; }
CUresult cuModuleLoadDataEx(void **m, const void *i, unsigned n, void *o, void **v) { (void)i;(void)n;(void)o;(void)v; if (m) *m = calloc(1, 8); return 0; }
CUresult cuModuleUnload(void *m) { free(m); return 0; }
CUresult cuModuleGetFunction(void **f, void *m, const char *nm) { (void)m;(void)nm; if (f) *f = (void *)1; return 0; }
CUresult cuMemAlloc_v2(uint64_t *dptr, size_t bytes) {
    void *p = calloc(1, bytes ? bytes : 16u);
    if (!p) return 2;
    *dptr = (uint64_t)(uintptr_t)p;
    return 0;
}
CUresult cuMemFree_v2(uint64_t dptr) { free((void *)(uintptr_t)dptr); return 0; }
CUresult cuMemAllocHost_v2(void **pp, size_t bytes) {
    if (!pp) return 1;
    size_t sz = bytes ? bytes : 64u;
    uint8_t *raw = (uint8_t *)calloc(1, sz + 64u);
    if (!raw) return 2;
    MockPinnedHdr *h = (MockPinnedHdr *)raw;
    h->bytes = sz;
    h->magic = 0xAC09BEEFCAFE0001ULL;
    pthread_mutex_lock(&g_mc_mu);
    g_mc_host_allocs++;
    g_mc_pinned_live += sz;
    if (g_mc_pinned_live > g_mc_pinned_peak) g_mc_pinned_peak = g_mc_pinned_live;
    pthread_mutex_unlock(&g_mc_mu);
    *pp = raw + 64u;
    return 0;
}
CUresult cuMemFreeHost(void *p) {
    if (!p) return 0;
    uint8_t *raw = (uint8_t *)p - 64u;
    MockPinnedHdr *h = (MockPinnedHdr *)raw;
    if (h->magic == 0xAC09BEEFCAFE0001ULL) {
        pthread_mutex_lock(&g_mc_mu);
        g_mc_host_frees++;
        if (g_mc_pinned_live >= h->bytes) g_mc_pinned_live -= h->bytes;
        else g_mc_pinned_live = 0;
        pthread_mutex_unlock(&g_mc_mu);
        h->magic = 0;
    }
    free(raw);
    return 0;
}
CUresult cuMemcpyHtoDAsync_v2(uint64_t dst, const void *src, size_t bytes, void *s) {
    (void)s;
    if (bytes > 0) memcpy((void *)(uintptr_t)dst, src, bytes);
    return 0;
}
CUresult cuMemcpyDtoHAsync_v2(void *dst, uint64_t src, size_t bytes, void *s) {
    (void)s;
    pthread_mutex_lock(&g_mc_mu);
    g_mc_d2h_calls++;
    pthread_mutex_unlock(&g_mc_mu);
    if (bytes > 0) memcpy(dst, (const void *)(uintptr_t)src, bytes);
    return 0;
}
CUresult cuMemcpyDtoDAsync_v2(uint64_t dst, uint64_t src, size_t bytes, void *s) {
    (void)s;
    if (bytes > 0) memcpy((void *)(uintptr_t)dst, (const void *)(uintptr_t)src, bytes);
    return 0;
}
CUresult cuMemsetD32Async(uint64_t dst, unsigned val, size_t words, void *s) {
    (void)s;
    uint32_t *p = (uint32_t *)(uintptr_t)dst;
    for (size_t i = 0; i < words; i++) p[i] = val;
    return 0;
}
CUresult cuStreamCreate(void **st, unsigned fl) { (void)fl; *st = calloc(1, 8); return 0; }
CUresult cuStreamSynchronize(void *st) { (void)st; return 0; }
CUresult cuStreamDestroy_v2(void *st) { free(st); return 0; }
CUresult cuStreamBeginCapture_v2(void *st, int m) { (void)st;(void)m; return 0; }
CUresult cuStreamEndCapture(void *st, void **g) { (void)st; if (g) *g = calloc(1, 8); return 0; }
CUresult cuGraphInstantiateWithFlags(void **ge, void *g, unsigned long long fl) { (void)g;(void)fl; if (ge) *ge = calloc(1, 8); return 0; }
CUresult cuGraphCreate(void **g, unsigned fl) { (void)fl; if (g) *g = calloc(1, 8); return 0; }
CUresult cuGraphAddKernelNode(void **n, void *g, const void *const *d, size_t nd, const void *p) { (void)g;(void)d;(void)nd;(void)p; if (n) *n = (void *)1; return 0; }
CUresult cuGraphExecKernelNodeSetParams(void *ge, void *n, const void *p) { (void)ge;(void)n;(void)p; return 0; }
CUresult cuGraphLaunch(void *ge, void *st) { (void)ge;(void)st; return 0; }
CUresult cuGraphDestroy(void *g) { free(g); return 0; }
CUresult cuGraphExecDestroy(void *ge) { free(ge); return 0; }
CUresult cuEventCreate(void **ev, unsigned fl) { (void)fl; *ev = calloc(1, 8); return 0; }
CUresult cuEventDestroy_v2(void *ev) { free(ev); return 0; }
CUresult cuEventRecord(void *ev, void *st) { (void)ev;(void)st; return 0; }
CUresult cuEventSynchronize(void *ev) { (void)ev; return 0; }
CUresult cuStreamWaitEvent(void *st, void *ev, unsigned fl) { (void)st;(void)ev;(void)fl; return 0; }
CUresult cuEventElapsedTime_v2(float *ms, void *a, void *b) { (void)a;(void)b; if (ms) *ms = 0.1f; return 0; }
CUresult cuLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                        unsigned sm, void *st, void **pa, void **ex) {
    (void)f;(void)gx;(void)gy;(void)gz;(void)bx;(void)by;(void)bz;(void)sm;(void)st;(void)pa;(void)ex;
    return 0;
}
CUresult cuCtxSetLimit(int l, size_t v) { (void)l;(void)v; return 0; }
CUresult cuGetErrorString(CUresult r, const char **o) { (void)r; if (o) *o = "mock_err"; return 0; }

#else /* !BUILD_MOCK_CUDA_LIB */

#include <dlfcn.h>
#include <mach/mach.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>

#include "metal-host.h"
#include "cuda-host.h"
#include "cuda-cc-worker.h"
#include "l3-cache.h"

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static double mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static size_t query_proc_phys_footprint(void) {
    task_vm_info_data_t vm_info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm_info, &count) == KERN_SUCCESS) {
        return (size_t)vm_info.phys_footprint;
    }
    return 0u;
}

/* Two-stage synthetic forward kernel (Coax metal-compute launch ABI) exercising:
   1. Resident wrapped + read-only weight buffers (`w1`, `w2`, `bias`)
   2. Transient KV/recurrent state accumulation (`kv_state`) so an un-reset poisoned slot would drift!
   3. Exact IEEE deterministic arithmetic (`#pragma METAL fp contract(off)`) */
static const char AC09_MSL_SRC[] =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct FwdArgs {\n"
"    int64_t items;\n"
"    int64_t cols;\n"
"    device const float *x_ptr;     int64_t x_cnt;\n"
"    device const float *w_ptr;     int64_t w_cnt;\n"
"    device const float *b_ptr;     int64_t b_cnt;\n"
"    device float       *state_ptr; int64_t state_cnt;\n"
"    device float       *out_ptr;   int64_t out_cnt;\n"
"};\n"
"kernel void ac09_fwd_step(\n"
"        constant FwdArgs &a [[buffer(0)]],\n"
"        device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint gid [[thread_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    if ((int64_t)gid >= a.items) return;\n"
"    int64_t C = a.cols;\n"
"    device const float *wr = a.w_ptr + (int64_t)gid * C;\n"
"    float acc = a.b_ptr[gid];\n"
"    for (int64_t k = 0; k < C; k++) {\n"
"        acc += a.x_ptr[k] * wr[k];\n"
"    }\n"
"    float st = a.state_ptr[gid] * 0.5f + acc;\n"
"    a.state_ptr[gid] = st;\n"
"    a.out_ptr[gid] = st;\n"
"}\n"
"struct ScaleAddArgs {\n"
"    int64_t items;\n"
"    int64_t step_tag;\n"
"    device const uint32_t *src_ptr; int64_t src_cnt;\n"
"    device uint32_t       *dst_ptr; int64_t dst_cnt;\n"
"};\n"
"kernel void ac09_u32_transform(\n"
"        constant ScaleAddArgs &a [[buffer(0)]],\n"
"        device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint gid [[thread_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    if ((int64_t)gid >= a.items) return;\n"
"    uint32_t v = a.src_ptr[gid];\n"
"    a.dst_ptr[gid] = (v ^ (uint32_t)a.step_tag) + 0x9E3779B9u + gid;\n"
"}\n";

static uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16u);
}

static PmStatus run_synthetic_forward(PmKernel k_fwd, int use_m5_mm,
                                      int rows, int cols, int n_tok,
                                      PmBuffer w_ro, PmBuffer w_mmap_bf16, PmBuffer b_ro,
                                      PmBuffer x_buf, PmBuffer xh_buf, PmBuffer sf_buf,
                                      PmBuffer mm_out_buf, PmBuffer state_buf, PmBuffer logits_buf,
                                      int slot) {
    PmBatch batch = NULL;
    PmStatus st = pm_is_m4() ? pm_begin_concurrent_slot(&batch, slot) : pm_begin_concurrent(&batch);
    if (st != PM_OK) return st;

    if (use_m5_mm) {
        st = pm_m5_encode_cvt_tf32_f16(batch, n_tok, cols, x_buf, 0, xh_buf, 0, sf_buf, 0);
        if (st != PM_OK) { pm_abort(batch); return st; }
        pm_barrier(batch);
        st = pm_m5_encode_mm_tf32_f16(batch, PM_M5_WT_BF16, rows, cols, n_tok,
                                      w_mmap_bf16, 0, (int64_t)rows * (cols / 2),
                                      NULL, 0, 0,
                                      x_buf, 0, xh_buf, 0, sf_buf, 0, mm_out_buf, 0);
        if (st != PM_OK) { pm_abort(batch); return st; }
        pm_barrier(batch);
    }

    PmBuffer feat_in = use_m5_mm ? mm_out_buf : x_buf;
    int64_t feat_cols = use_m5_mm ? rows : cols;
    PmArg args[6] = {
        { PM_ARG_INT,  feat_cols, 0.0, NULL,      0, 0 },
        { PM_ARG_VIEW, 0,         0.0, feat_in,   0, feat_cols },
        { PM_ARG_VIEW, 0,         0.0, w_ro,      0, (int64_t)rows * feat_cols },
        { PM_ARG_VIEW, 0,         0.0, b_ro,      0, rows },
        { PM_ARG_VIEW, 0,         0.0, state_buf, 0, rows },
        { PM_ARG_VIEW, 0,         0.0, logits_buf,0, rows }
    };
    st = pm_launch(batch, k_fwd, rows, 1, 128, args, 6);
    if (st != PM_OK) { pm_abort(batch); return st; }

    double gpu_s = 0.0;
    return pm_wait(batch, &gpu_s);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

/* ---- Deliverable 3.1: Metal 4 & Metal 3 Fault-Injection Recovery (< 25 ms, 0 Weight Reallocs, 50 Cycles, 0 B Leak) ---- */
static void test_metal_fault_recovery_suite(PmModule mod, PmKernel k_fwd, const PmDeviceInfo *dinfo) {
    printf("\n=== [1/3] Metal 3/4 Non-Fatal Command-Buffer Fault Recovery & 50-Cycle Leak Gate (%s, Apple Family %d, M4=%d) ===\n",
           dinfo->name, dinfo->apple_family, pm_is_m4());

    PmM5SelfTestReport m5_rep;
    memset(&m5_rep, 0, sizeof(m5_rep));
    CHECK(pm_m5_tensorops_selftest(&m5_rep, 0) == PM_OK, "pm_m5_tensorops_selftest failed");
    int use_m5_mm = m5_rep.verified ? 1 : 0;

    /* Keep total Metal allocations <= 32 MiB (well below 256 MiB and 4 GiB heavy-lock threshold). */
    const int ROWS = 512;
    const int COLS = 512;
    const int N_TOK = 16;

    size_t page_sz = (size_t)sysconf(_SC_PAGESIZE);
    size_t mmap_bytes = ((size_t)ROWS * (size_t)COLS * sizeof(uint16_t) + page_sz - 1u) & ~(page_sz - 1u);
    void *mmap_weights = mmap(NULL, mmap_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    CHECK(mmap_weights != MAP_FAILED, "mmap weight backing failed");
    uint16_t *bf16_w = (uint16_t *)mmap_weights;
    for (int r = 0; r < ROWS; r++) {
        for (int c = 0; c < COLS; c++) {
            float v = (float)(((r * 13 + c * 7) % 31) - 15) * 0.03125f;
            bf16_w[r * COLS + c] = f32_to_bf16_bits(v);
        }
    }

    PmBuffer w_mmap_bf16 = NULL, w_ro = NULL, b_ro = NULL;
    PmBuffer x_buf = NULL, xh_buf = NULL, sf_buf = NULL, mm_out_buf = NULL, state_buf = NULL, logits_buf = NULL;
    CHECK(pm_wrap(mmap_weights, mmap_bytes, &w_mmap_bf16) == PM_OK, "pm_wrap weights");
    CHECK(pm_alloc((size_t)ROWS * (size_t)ROWS * sizeof(float), &w_ro) == PM_OK, "pm_alloc w_ro");
    CHECK(pm_alloc((size_t)ROWS * sizeof(float), &b_ro) == PM_OK, "pm_alloc b_ro");
    CHECK(pm_alloc((size_t)N_TOK * (size_t)COLS * sizeof(float), &x_buf) == PM_OK, "pm_alloc x_buf");
    CHECK(pm_alloc((size_t)N_TOK * (size_t)COLS * sizeof(uint16_t), &xh_buf) == PM_OK, "pm_alloc xh_buf");
    CHECK(pm_alloc((size_t)N_TOK * 8u, &sf_buf) == PM_OK, "pm_alloc sf_buf");
    CHECK(pm_alloc((size_t)N_TOK * (size_t)ROWS * sizeof(float), &mm_out_buf) == PM_OK, "pm_alloc mm_out_buf");
    CHECK(pm_alloc((size_t)ROWS * sizeof(float), &state_buf) == PM_OK, "pm_alloc state_buf");
    CHECK(pm_alloc((size_t)ROWS * sizeof(float), &logits_buf) == PM_OK, "pm_alloc logits_buf");

    float *w_ptr = (float *)pm_contents(w_ro);
    float *b_ptr = (float *)pm_contents(b_ro);
    float *x_ptr = (float *)pm_contents(x_buf);
    for (int i = 0; i < ROWS * ROWS; i++) w_ptr[i] = (float)(((i * 17) % 29) - 14) * 0.015625f;
    for (int i = 0; i < ROWS; i++) b_ptr[i] = (float)((i % 11) - 5) * 0.125f;
    for (int i = 0; i < N_TOK * COLS; i++) x_ptr[i] = (float)(((i * 23) % 37) - 18) * 0.0625f;

    pm_mark_readonly(w_ro);
    pm_mark_readonly(b_ro);
    pm_commit_residency();

    const uint64_t allocs_baseline = pm_user_buffer_alloc_count();
    const uint64_t addr_w_mmap     = pm_buffer_gpu_address(w_mmap_bf16);
    const uint64_t addr_w_ro       = pm_buffer_gpu_address(w_ro);
    const uint64_t addr_b_ro       = pm_buffer_gpu_address(b_ro);
    const void    *ptr_w_mmap      = pm_contents(w_mmap_bf16);
    const void    *ptr_w_ro        = pm_contents(w_ro);

    /* 1. Compute golden 2-step reference output (proving stateful KV/recurrent sensitivity too). */
    CHECK(pm_zero_buffer(state_buf, 0, 0) == PM_OK, "pm_zero_buffer(state)");
    CHECK(run_synthetic_forward(k_fwd, use_m5_mm, ROWS, COLS, N_TOK, w_ro, w_mmap_bf16, b_ro,
                                x_buf, xh_buf, sf_buf, mm_out_buf, state_buf, logits_buf, 0) == PM_OK,
          "reference step 1 failed: %s", pm_log());
    float ref_step1[512], ref_step2[512];
    memcpy(ref_step1, pm_contents(logits_buf), sizeof(ref_step1));

    CHECK(run_synthetic_forward(k_fwd, use_m5_mm, ROWS, COLS, N_TOK, w_ro, w_mmap_bf16, b_ro,
                                x_buf, xh_buf, sf_buf, mm_out_buf, state_buf, logits_buf, 1) == PM_OK,
          "reference step 2 failed: %s", pm_log());
    memcpy(ref_step2, pm_contents(logits_buf), sizeof(ref_step2));

    /* 2. Env-var one-shot fault injection (`PSIONIC_METAL_INJECT_CB_FAULT_ONCE=1`) + explicit recovery. */
    uint64_t rec_before = pm_recover_count();
    setenv("PSIONIC_METAL_INJECT_CB_FAULT_ONCE", "1", 1);
    PmStatus env_fault_st = run_synthetic_forward(k_fwd, use_m5_mm, ROWS, COLS, N_TOK, w_ro, w_mmap_bf16, b_ro,
                                                  x_buf, xh_buf, sf_buf, mm_out_buf, state_buf, logits_buf, 0);
    unsetenv("PSIONIC_METAL_INJECT_CB_FAULT_ONCE");
    CHECK(env_fault_st == PM_ERR, "expected PM_ERR on PSIONIC_METAL_INJECT_CB_FAULT_ONCE=1, got %d", (int)env_fault_st);
    CHECK(pm_is_queue_poisoned() == 1, "queue must be marked poisoned after CB error");

    double t_rec0 = mono_ms();
    CHECK(pm_recover_queue() == PM_OK, "pm_recover_queue failed: %s", pm_log());
    double first_rec_ms = mono_ms() - t_rec0;
    CHECK(first_rec_ms < 25.0, "first pm_recover_queue took %.3f ms (exceeds 25 ms ceiling!)", first_rec_ms);
    CHECK(pm_is_queue_poisoned() == 0, "queue must be healthy after pm_recover_queue");
    CHECK(pm_recover_count() == rec_before + 1, "pm_recover_count mismatch");
    CHECK(pm_user_buffer_alloc_count() == allocs_baseline, "0 weight MTLBuffer reallocations allowed");
    CHECK(pm_buffer_gpu_address(w_mmap_bf16) == addr_w_mmap &&
          pm_buffer_gpu_address(w_ro) == addr_w_ro &&
          pm_buffer_gpu_address(b_ro) == addr_b_ro &&
          pm_contents(w_mmap_bf16) == ptr_w_mmap &&
          pm_contents(w_ro) == ptr_w_ro,
          "resident weight MTLBuffer GPU address or CPU pointer changed across recovery!");

    /* Reset affected slot state and verify immediate next forward pass is 100% bit-exact! */
    CHECK(pm_zero_buffer(state_buf, 0, 0) == PM_OK, "slot state reset failed");
    memset(pm_contents(logits_buf), 0xCD, sizeof(ref_step1));
    CHECK(run_synthetic_forward(k_fwd, use_m5_mm, ROWS, COLS, N_TOK, w_ro, w_mmap_bf16, b_ro,
                                x_buf, xh_buf, sf_buf, mm_out_buf, state_buf, logits_buf, 0) == PM_OK,
          "post-recovery forward pass 1 failed: %s", pm_log());
    CHECK(memcmp(pm_contents(logits_buf), ref_step1, sizeof(ref_step1)) == 0,
          "post-recovery step 1 logits NOT bit-exact to reference!");
    CHECK(run_synthetic_forward(k_fwd, use_m5_mm, ROWS, COLS, N_TOK, w_ro, w_mmap_bf16, b_ro,
                                x_buf, xh_buf, sf_buf, mm_out_buf, state_buf, logits_buf, 1) == PM_OK,
          "post-recovery forward pass 2 failed: %s", pm_log());
    CHECK(memcmp(pm_contents(logits_buf), ref_step2, sizeof(ref_step2)) == 0,
          "post-recovery step 2 logits NOT bit-exact to reference!");

    /* 3. 50-cycle `pm_inject_cb_fault_once()` -> `pm_recover_queue()` stress & 0 B Metal leak gate! */
    enum { N_CYCLES = 50 };
    double rec_times[N_CYCLES];
    PmDeviceInfo mem_warm = {0}, mem_after = {0};
    size_t rss_warm = 0, rss_after = 0;

    for (int c = 0; c < N_CYCLES; c++) {
        if (c == 5) {
            CHECK(pm_sync_queues() == PM_OK, "pm_sync_queues warmup");
            CHECK(pm_memory(&mem_warm) == PM_OK, "pm_memory warmup");
            rss_warm = query_proc_phys_footprint();
        }
        pm_inject_cb_fault_once();
        PmStatus fst = run_synthetic_forward(k_fwd, use_m5_mm, ROWS, COLS, N_TOK, w_ro, w_mmap_bf16, b_ro,
                                             x_buf, xh_buf, sf_buf, mm_out_buf, state_buf, logits_buf, c & 1);
        CHECK(fst == PM_ERR, "cycle %d: expected PM_ERR on injected fault, got %d", c, (int)fst);

        double t0 = mono_ms();
        PmStatus rst = pm_recover_queue();
        double dt = mono_ms() - t0;
        rec_times[c] = dt;
        CHECK(rst == PM_OK, "cycle %d: pm_recover_queue failed: %s", c, pm_log());
        CHECK(dt < 25.0, "cycle %d: pm_recover_queue took %.3f ms (>= 25.0 ms!)", c, dt);
        CHECK(pm_user_buffer_alloc_count() == allocs_baseline,
              "cycle %d: user MTLBuffer reallocation detected (%llu != %llu)",
              c, (unsigned long long)pm_user_buffer_alloc_count(), (unsigned long long)allocs_baseline);

        /* Reset transient slot state & verify bit-exact output on very next step */
        CHECK(pm_zero_buffer(state_buf, 0, 0) == PM_OK, "cycle %d: zero state", c);
        PmStatus ok1 = run_synthetic_forward(k_fwd, use_m5_mm, ROWS, COLS, N_TOK, w_ro, w_mmap_bf16, b_ro,
                                             x_buf, xh_buf, sf_buf, mm_out_buf, state_buf, logits_buf, 0);
        CHECK(ok1 == PM_OK, "cycle %d: recovered forward failed: %s", c, pm_log());
        CHECK(memcmp(pm_contents(logits_buf), ref_step1, sizeof(ref_step1)) == 0,
              "cycle %d: recovered output drifted from bit-exact reference!", c);
    }

    CHECK(pm_sync_queues() == PM_OK, "pm_sync_queues post-50");
    CHECK(pm_memory(&mem_after) == PM_OK, "pm_memory post-50");
    rss_after = query_proc_phys_footprint();

    /* Metal driver's `device.currentAllocatedSize` tracks every live MTLBuffer/ring/allocator byte on GPU:
       must be 0 B growth across cycles 5..49! */
    ssize_t mtl_delta = (ssize_t)mem_after.allocated_bytes - (ssize_t)mem_warm.allocated_bytes;
    CHECK(mtl_delta <= 0, "Metal GPU allocated_bytes leaked +%zd B across 50 fault-recover cycles (%zu -> %zu)!",
          mtl_delta, mem_warm.allocated_bytes, mem_after.allocated_bytes);

    qsort(rec_times, N_CYCLES, sizeof(double), cmp_double);
    double sum_ms = 0.0;
    for (int c = 0; c < N_CYCLES; c++) sum_ms += rec_times[c];
    double avg_ms = sum_ms / (double)N_CYCLES;
    double p50_ms = rec_times[N_CYCLES / 2];
    double p99_ms = rec_times[N_CYCLES - 1];

    /* 4. Also verify Metal 3 (`PM_METAL3=1`) command-buffer fault recovery path (< 25 ms, bit-exact) */
    setenv("PM_METAL3", "1", 1);
    CHECK(pm_recover_queue() == PM_OK && pm_is_m4() == 0, "switch to Metal 3 queue failed");
    pm_inject_cb_fault_once();
    CHECK(run_synthetic_forward(k_fwd, 0, ROWS, COLS, N_TOK, w_ro, w_mmap_bf16, b_ro,
                                x_buf, xh_buf, sf_buf, mm_out_buf, state_buf, logits_buf, 0) == PM_ERR,
          "Metal 3 fault injection must return PM_ERR");
    double t_m3 = mono_ms();
    CHECK(pm_recover_queue() == PM_OK, "Metal 3 pm_recover_queue failed");
    double m3_rec_ms = mono_ms() - t_m3;
    CHECK(m3_rec_ms < 25.0, "Metal 3 pm_recover_queue took %.3f ms (>= 25 ms)", m3_rec_ms);
    CHECK(pm_zero_buffer(state_buf, 0, 0) == PM_OK, "Metal 3 zero state");
    float ref_m3[512];
    CHECK(run_synthetic_forward(k_fwd, 0, ROWS, COLS, N_TOK, w_ro, w_mmap_bf16, b_ro,
                                x_buf, xh_buf, sf_buf, mm_out_buf, state_buf, logits_buf, 0) == PM_OK,
          "Metal 3 recovered step 1");
    memcpy(ref_m3, pm_contents(logits_buf), sizeof(ref_m3));
    pm_inject_cb_fault_once();
    /* Test auto-recovery on next batch even when caller omits explicit pm_recover_queue()! */
    CHECK(run_synthetic_forward(k_fwd, 0, ROWS, COLS, N_TOK, w_ro, w_mmap_bf16, b_ro,
                                x_buf, xh_buf, sf_buf, mm_out_buf, state_buf, logits_buf, 0) == PM_ERR,
          "Metal 3 second fault");
    CHECK(pm_zero_buffer(state_buf, 0, 0) == PM_OK, "Metal 3 zero state 2");
    CHECK(run_synthetic_forward(k_fwd, 0, ROWS, COLS, N_TOK, w_ro, w_mmap_bf16, b_ro,
                                x_buf, xh_buf, sf_buf, mm_out_buf, state_buf, logits_buf, 0) == PM_OK,
          "Metal 3 auto-recovered step");
    CHECK(memcmp(pm_contents(logits_buf), ref_m3, sizeof(ref_m3)) == 0, "Metal 3 bit-exact match");

    /* Restore Metal 4 queue */
    unsetenv("PM_METAL3");
    CHECK(pm_recover_queue() == PM_OK, "restore Metal 4 queue");
    CHECK(pm_user_buffer_alloc_count() == allocs_baseline, "zero user buffer reallocations across M4<->M3 recovery");

    printf("  [OK] First recovery: %.3f ms | 50-cycle M4 recovery: min=%.3f ms p50=%.3f ms avg=%.3f ms max=%.3f ms (< 25.0 ms)\n",
           first_rec_ms, rec_times[0], p50_ms, avg_ms, p99_ms);
    printf("  [OK] Metal 3 recovery: %.3f ms | Weight MTLBuffer reallocs: 0 | Metal GPU leak: %zd B (rss warm=%zu KiB -> end=%zu KiB)\n",
           m3_rec_ms, mtl_delta, rss_warm / 1024u, rss_after / 1024u);

    (void)mod;
    pm_free(logits_buf);
    pm_free(state_buf);
    pm_free(mm_out_buf);
    pm_free(sf_buf);
    pm_free(xh_buf);
    pm_free(x_buf);
    pm_free(b_ro);
    pm_free(w_ro);
    pm_free(w_mmap_bf16);
    munmap(mmap_weights, mmap_bytes);
}

/* ---- Deliverable 3.2: 1,000 Interleaved H2D / Compute / D2H + Event Submissions (0 Deadlocks, 0 Self-Queue Waits) ---- */
static void test_interleaved_1000_async_events(PmKernel k_u32) {
    printf("\n=== [2/3] 1,000 Interleaved H2D / Compute / D2H + MTLSharedEvent Guard Verification ===\n");

    enum { WORDS = 1024, TOTAL_OPS = 1000 };
    const size_t BYTES = (size_t)WORDS * sizeof(uint32_t);

    PmBuffer d_in = NULL, d_mid = NULL, d_out = NULL;
    CHECK(pm_alloc(BYTES, &d_in) == PM_OK, "pm_alloc d_in");
    CHECK(pm_alloc(BYTES, &d_mid) == PM_OK, "pm_alloc d_mid");
    CHECK(pm_alloc(BYTES, &d_out) == PM_OK, "pm_alloc d_out");
    pm_commit_residency();

    PmEvent ev_blit = NULL, ev_m4 = NULL;
    CHECK(pm_event_create(&ev_blit) == PM_OK, "pm_event_create(ev_blit)");
    CHECK(pm_event_create(&ev_m4) == PM_OK, "pm_event_create(ev_m4)");

    /* Negative guard check: uncommitted future event value MUST be refused, never encoded as a deadlock wait! */
    {
        PmBatch nb = NULL;
        CHECK(pm_begin_concurrent_slot(&nb, 0) == PM_OK, "begin negative check");
        CHECK(pm_event_wait_batch(nb, ev_blit, 999999ULL) == PM_ARGUMENT,
              "waiting on uncommitted PmEvent value must return PM_ARGUMENT");
        if (pm_is_m4()) {
            uint64_t bad_t = 0;
            int bad_s = 0;
            CHECK(pm_submit_async_after(nb, 999999999ULL, &bad_t, &bad_s) == PM_ARGUMENT,
                  "waiting on uncommitted future m4 ticket must return PM_ARGUMENT");
        } else {
            pm_abort(nb);
        }
    }

    uint32_t h_src[WORDS], h_dst[WORDS];
    uint64_t elided_before = pm_self_queue_event_waits_elided();
    double t0 = mono_ms();

    /* Execute 1,000 interleaved GPU submissions (250 rounds x 4 ops = 1,000 H2D / Compute / D2D / D2H + Event ops):
       Op 1: H2D async blit (`h_src -> d_in`, signals `ev_blit`)
       Op 2: Compute stage A (`d_in -> d_mid`, cross-queue waits `ev_blit`, signals `m4_ticket` & `ev_m4`)
       Op 3: Compute stage B (`d_mid -> d_out`, attempts SAME-QUEUE wait on `ev_m4` & `m4_ticket` -> MUST ELIDE!)
       Op 4: D2H async blit (`d_out -> h_dst`, cross-queue waits `m4_ticket2`, signals `ev_blit`) */
    const int ROUNDS = TOTAL_OPS / 4; /* 250 * 4 = 1,000 submissions */
    int ops_executed = 0;

    for (int r = 0; r < ROUNDS; r++) {
        /* Switch between Metal 4 hybrid dual-queue (rounds 0..199) and Metal 3 single-queue (rounds 200..249)
           so BOTH cross-queue and unified single-queue self-wait guards are exercised live! */
        if (r == 200) {
            CHECK(pm_sync_queues() == PM_OK, "sync before M3 phase");
            setenv("PM_METAL3", "1", 1);
            CHECK(pm_recover_queue() == PM_OK, "switch to M3 for rounds 200..249");
        }

        uint32_t tag1 = (uint32_t)(0x13570000u ^ (uint32_t)r);
        uint32_t tag2 = (uint32_t)(0x24680000u ^ (uint32_t)(r * 3));
        for (int i = 0; i < WORDS; i++) {
            h_src[i] = (uint32_t)(r * 1009 + i * 37 + 11);
            h_dst[i] = 0u;
        }

        /* Op 1: Async H2D + signal ev_blit */
        uint64_t v_h2d = 0;
        CHECK(pm_copy_h2d_async(d_in, 0, h_src, BYTES, 0, ev_blit, &v_h2d) == PM_OK, "H2D round %d", r);
        ops_executed++;

        /* Op 2: Compute stage A waiting on ev_blit */
        PmBatch b1 = NULL;
        CHECK((pm_is_m4() ? pm_begin_concurrent_slot(&b1, 0) : pm_begin_concurrent(&b1)) == PM_OK, "begin b1 %d", r);
        CHECK(pm_event_wait_batch(b1, ev_blit, v_h2d) == PM_OK, "wait ev_blit %d", r);
        PmArg a1[3] = {
            { PM_ARG_INT,  (int64_t)tag1, 0.0, NULL,  0, 0 },
            { PM_ARG_VIEW, 0,             0.0, d_in,  0, WORDS },
            { PM_ARG_VIEW, 0,             0.0, d_mid, 0, WORDS }
        };
        CHECK(pm_launch(b1, k_u32, WORDS, 1, 128, a1, 3) == PM_OK, "launch b1 %d", r);
        uint64_t t1 = 0, v_m4 = 0;
        int sl1 = 0;
        CHECK(pm_submit_async(b1, &t1, &sl1) == PM_OK, "submit b1 %d", r);
        CHECK(pm_event_record_m4(ev_m4, &v_m4) == PM_OK, "record ev_m4 %d", r);
        ops_executed++;

        /* Op 3: Compute stage B on SAME compute queue attempting both `pm_event_wait_batch(ev_m4)`
           and `pm_submit_async_after(t1)` -> self-queue guard MUST elide both waits cleanly! */
        PmBatch b2 = NULL;
        CHECK((pm_is_m4() ? pm_begin_concurrent_slot(&b2, 1) : pm_begin_concurrent(&b2)) == PM_OK, "begin b2 %d", r);
        CHECK(pm_event_wait_batch(b2, ev_m4, v_m4) == PM_OK, "same-queue wait ev_m4 %d", r);
        PmArg a2[3] = {
            { PM_ARG_INT,  (int64_t)tag2, 0.0, NULL,  0, 0 },
            { PM_ARG_VIEW, 0,             0.0, d_mid, 0, WORDS },
            { PM_ARG_VIEW, 0,             0.0, d_out, 0, WORDS }
        };
        CHECK(pm_launch(b2, k_u32, WORDS, 1, 128, a2, 3) == PM_OK, "launch b2 %d", r);
        uint64_t t2 = 0;
        int sl2 = 0;
        CHECK(pm_submit_async_after(b2, t1, &t2, &sl2) == PM_OK, "submit_after b2 %d", r);
        ops_executed++;

        /* Op 4: Async D2H waiting on compute ticket `t2` + signaling `ev_blit` */
        uint64_t v_d2h = 0;
        CHECK(pm_copy_d2h_async(h_dst, d_out, 0, BYTES, t2, ev_blit, &v_d2h) == PM_OK, "D2H round %d", r);
        CHECK(pm_event_wait_cpu(ev_blit, v_d2h, 5000) == PM_OK, "CPU wait D2H %d", r);
        if (t2 > 0) CHECK(pm_wait_ticket(t2, sl2, NULL) == PM_OK, "wait_ticket t2 %d", r);
        ops_executed++;

        for (int i = 0; i < WORDS; i++) {
            uint32_t m1 = (h_src[i] ^ tag1) + 0x9E3779B9u + (uint32_t)i;
            uint32_t exp = (m1 ^ tag2) + 0x9E3779B9u + (uint32_t)i;
            CHECK(h_dst[i] == exp, "round %d word %d mismatch: got 0x%x exp 0x%x", r, i, h_dst[i], exp);
        }
    }

    unsetenv("PM_METAL3");
    CHECK(pm_recover_queue() == PM_OK, "restore M4 after M3 phase");

    double elapsed_ms = mono_ms() - t0;
    uint64_t self_encoded = pm_self_queue_event_waits_encoded();
    uint64_t self_elided  = pm_self_queue_event_waits_elided() - elided_before;

    CHECK(ops_executed == TOTAL_OPS, "expected %d ops, ran %d", TOTAL_OPS, ops_executed);
    CHECK(self_encoded == 0ULL, "expected 0 self-queue MTLSharedEvent waits encoded, got %llu",
          (unsigned long long)self_encoded);
    CHECK(self_elided >= (uint64_t)ROUNDS, "expected self-queue guard to elide >= %d waits, got %llu",
          ROUNDS, (unsigned long long)self_elided);

    printf("  [OK] %d interleaved H2D/compute/D2H + event ops completed in %.1f ms (0 deadlocks, 0 self-queue waits encoded, %llu same-queue waits elided)\n",
           ops_executed, elapsed_ms, (unsigned long long)self_elided);

    pm_event_destroy(ev_m4);
    pm_event_destroy(ev_blit);
    pm_free(d_out);
    pm_free(d_mid);
    pm_free(d_in);
}

/* ---- Deliverable 3.3: C = 16 Concurrent Prefix Saves under --cache-ram Cap + Pre-Faulted Latency ---- */
typedef struct {
    PsionicCacheRamPool *pool;
    PcAsyncD2HWorker    *cc_worker;
    PcStream             prod_stream;
    PcBuffer             dev_src;
    size_t               blob_bytes;
    int                  tid;
    int                  iters;
    size_t               limit_bytes;
    size_t               observed_peak;
} ConcurrentSaveArg;

typedef struct {
    PcAsyncD2HWorker *cc_worker;
    PcStream          prod_stream;
    PcBuffer          dev_src;
    uint64_t          seed;
} StageFillCtx;

static int stage_fill_from_worker_or_pattern(void *vctx, void *stage_dst, size_t src_offset, size_t chunk_bytes) {
    StageFillCtx *ctx = (StageFillCtx *)vctx;
    if (ctx->cc_worker && (ctx->seed & 1ULL) == 0ULL) {
        /* Route even saves through `PcAsyncD2HWorker` (`<= 2` `cuMemAllocHost` buffers) */
        if (pc_cc_worker_d2h_sync(ctx->cc_worker, ctx->prod_stream, stage_dst,
                                  ctx->dev_src + (uint64_t)src_offset, chunk_bytes) != PC_OK) {
            return -1;
        }
    } else {
        uint64_t *w = (uint64_t *)stage_dst;
        size_t nw = chunk_bytes / sizeof(uint64_t);
        size_t base_w = src_offset / sizeof(uint64_t);
        for (size_t i = 0; i < nw; i++) {
            w[i] = ctx->seed ^ ((uint64_t)(base_w + i) * 0x9E3779B97F4A7C15ULL);
        }
    }
    return 0;
}

static void *concurrent_save_thread(void *varg) {
    ConcurrentSaveArg *a = (ConcurrentSaveArg *)varg;
    size_t local_peak = 0u;
    for (int it = 0; it < a->iters; it++) {
        uint64_t key = ((uint64_t)(unsigned)a->tid << 16) | (uint64_t)(unsigned)it;
        StageFillCtx fctx;
        fctx.cc_worker   = a->cc_worker;
        fctx.prod_stream = a->prod_stream;
        fctx.dev_src     = a->dev_src;
        fctx.seed        = 0xAC09000000000000ULL ^ (key * 0x517CC1B727220A95ULL);

        int rc = psionic_cache_ram_save_staged(a->pool, key, 1001ULL, a->blob_bytes,
                                               stage_fill_from_worker_or_pattern, &fctx);
        CHECK(rc == PSIONIC_L3_OK, "thread %d iter %d: psionic_cache_ram_save_staged failed (%d)", a->tid, it, rc);

        PsionicCacheRamStats st;
        psionic_cache_ram_get_stats(a->pool, &st);
        CHECK(st.combined_used_bytes <= a->limit_bytes,
              "thread %d iter %d: combined_used_bytes (%zu) exceeded --cache-ram (%zu)!",
              a->tid, it, st.combined_used_bytes, a->limit_bytes);
        CHECK(st.peak_combined_bytes <= a->limit_bytes,
              "thread %d iter %d: peak_combined_bytes (%zu) exceeded --cache-ram (%zu)!",
              a->tid, it, st.peak_combined_bytes, a->limit_bytes);
        if (st.peak_combined_bytes > local_peak) local_peak = st.peak_combined_bytes;
    }
    a->observed_peak = local_peak;
    return NULL;
}

static void test_cache_ram_bounded_staging_and_prefault(const char *mock_cuda_lib) {
    printf("\n=== [3/3] C=16 Concurrent --cache-ram Bounded <=2 Pinned DMA Staging & Pre-Fault Latency ===\n");

    /* 1. Pre-faulted vs. cold unmapped fresh `mmap` D2H memcpy benchmark + `mincore` residency proof */
    const size_t BENCH_BYTES = 32u * 1024u * 1024u; /* 32 MiB = 8,192 x 4 KiB pages */
    const int BENCH_TRIALS = 8;
    uint8_t *src_img = (uint8_t *)malloc(BENCH_BYTES);
    CHECK(src_img != NULL, "malloc src_img");
    for (size_t i = 0; i < BENCH_BYTES; i += 64u) src_img[i] = (uint8_t)((i >> 6) ^ 0x5Au);

    /* Verify `mincore` residency right after `psionic_prefault_host_pages` on fresh `mmap`! */
    {
        void *mc_buf = mmap(NULL, BENCH_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        CHECK(mc_buf != MAP_FAILED, "mmap mc_buf");
        psionic_prefault_host_pages(mc_buf, BENCH_BYTES);
        size_t os_pg = (size_t)sysconf(_SC_PAGESIZE);
        size_t n_pg = BENCH_BYTES / os_pg;
#ifdef __APPLE__
        char *vec = (char *)calloc(n_pg, 1);
#else
        unsigned char *vec = (unsigned char *)calloc(n_pg, 1);
#endif
        CHECK(vec != NULL && mincore(mc_buf, BENCH_BYTES, vec) == 0, "mincore failed");
        size_t resident_pg = 0;
        for (size_t p = 0; p < n_pg; p++) {
            if (vec[p] & 1) resident_pg++;
        }
        CHECK(resident_pg == n_pg, "expected all %zu OS pages resident after psionic_prefault_host_pages, got %zu",
              n_pg, resident_pg);
        free(vec);
        munmap(mc_buf, BENCH_BYTES);
    }

    double cold_ms_sum = 0.0, prefaulted_ms_sum = 0.0;
    for (int t = 0; t < BENCH_TRIALS; t++) {
        void *cold_dst = mmap(NULL, BENCH_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        CHECK(cold_dst != MAP_FAILED, "mmap cold_dst");
        double tc0 = mono_ms();
        memcpy(cold_dst, src_img, BENCH_BYTES);
        double tc1 = mono_ms();
        cold_ms_sum += (tc1 - tc0);
        CHECK(((volatile uint8_t *)cold_dst)[BENCH_BYTES - 64u] == src_img[BENCH_BYTES - 64u], "cold copy check");
        munmap(cold_dst, BENCH_BYTES);

        void *warm_dst = mmap(NULL, BENCH_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        CHECK(warm_dst != MAP_FAILED, "mmap warm_dst");
        psionic_prefault_host_pages(warm_dst, BENCH_BYTES);
        double tw0 = mono_ms();
        memcpy(warm_dst, src_img, BENCH_BYTES);
        double tw1 = mono_ms();
        prefaulted_ms_sum += (tw1 - tw0);
        CHECK(memcmp(warm_dst, src_img, BENCH_BYTES) == 0, "prefaulted copy bit-exact check");
        munmap(warm_dst, BENCH_BYTES);
    }
    free(src_img);
    double cold_avg_ms = cold_ms_sum / (double)BENCH_TRIALS;
    double warm_avg_ms = prefaulted_ms_sum / (double)BENCH_TRIALS;
    CHECK(warm_avg_ms < cold_avg_ms, "pre-faulted D2H copy (%.3f ms) should beat cold unmapped copy (%.3f ms)!",
          warm_avg_ms, cold_avg_ms);

    /* 2. Concurrent C = 16 prefix-save + `<= 2` pinned staging simulation under strict 32 MiB `--cache-ram` ceiling */
    const size_t CACHE_RAM_CAP = 32u * 1024u * 1024u; /* 32 MiB hard ceiling */
    const size_t BLOB_BYTES    =  2u * 1024u * 1024u; /* 2 MiB per prefix snapshot */

    PsionicCacheRamConfig rcfg;
    memset(&rcfg, 0, sizeof(rcfg));
    rcfg.cache_ram_limit_bytes = CACHE_RAM_CAP;
    rcfg.stage_buf_bytes       = 1u * 1024u * 1024u; /* 1 MiB x 2 = 2 MiB in-pool staging */
    rcfg.max_stage_buffers     = 8u;                 /* Request 8 -> MUST hard-clamp to <= 2! */
    rcfg.max_entries           = 64u;

    PsionicCacheRamPool *pool = NULL;
    CHECK(psionic_cache_ram_open(&rcfg, &pool) == 0 && pool != NULL, "psionic_cache_ram_open");
    PsionicCacheRamStats init_st;
    psionic_cache_ram_get_stats(pool, &init_st);
    CHECK(init_st.pinned_staging_count == 2u, "expected pool staging buffers clamped to 2, got %u",
          init_st.pinned_staging_count);
    CHECK(init_st.pinned_staging_bytes == 2u * 1024u * 1024u, "expected 2 MiB staging bytes");

    /* Attach `PcAsyncD2HWorker` (`cuda-cc-worker.c`) sharing the EXACT SAME `--cache-ram` budget! */
    void *mock_dl = NULL;
    uint64_t (*fn_host_allocs)(void) = NULL;
    size_t   (*fn_pinned_peak)(void) = NULL;
    size_t   (*fn_pinned_live)(void) = NULL;
    PcAsyncD2HWorker *cc_worker = NULL;
    PcStream prod_stream = NULL;
    PcBuffer dev_src = 0;

    if (mock_cuda_lib && mock_cuda_lib[0]) {
        mock_dl = dlopen(mock_cuda_lib, RTLD_NOW | RTLD_GLOBAL);
        CHECK(mock_dl != NULL, "dlopen(%s) failed: %s", mock_cuda_lib, dlerror());
        void (*fn_reset)(void) = NULL;
        void *sym;
        sym = dlsym(mock_dl, "mock_ac09_reset");       memcpy(&fn_reset, &sym, sizeof(sym));
        sym = dlsym(mock_dl, "mock_ac09_host_allocs"); memcpy(&fn_host_allocs, &sym, sizeof(sym));
        sym = dlsym(mock_dl, "mock_ac09_pinned_peak"); memcpy(&fn_pinned_peak, &sym, sizeof(sym));
        sym = dlsym(mock_dl, "mock_ac09_pinned_live"); memcpy(&fn_pinned_live, &sym, sizeof(sym));
        CHECK(fn_reset && fn_host_allocs && fn_pinned_peak && fn_pinned_live, "missing mock_ac09 symbols");
        fn_reset();

        setenv("PSIONIC_LIBCUDA", mock_cuda_lib, 1);
        setenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE", "0", 1);
        pc_cc_reset_for_test();
        PcDeviceInfo cinfo;
        CHECK(pc_open(&cinfo) == PC_OK, "pc_open mock CUDA failed: %s", pc_log());
        CHECK(pc_stream(&prod_stream) == PC_OK, "pc_stream");
        CHECK(pc_alloc(BLOB_BYTES, &dev_src) == PC_OK, "pc_alloc dev_src");
        uint8_t *pat = (uint8_t *)malloc(BLOB_BYTES);
        for (size_t i = 0; i < BLOB_BYTES; i++) pat[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
        CHECK(pc_upload(dev_src, pat, BLOB_BYTES, prod_stream) == PC_OK, "pc_upload");
        free(pat);

        PcCcWorkerStagedConfig wcfg;
        memset(&wcfg, 0, sizeof(wcfg));
        wcfg.queue_cap             = 32u;
        wcfg.cache_ram_limit_bytes = CACHE_RAM_CAP;
        wcfg.staging_buf_bytes     = 1u * 1024u * 1024u; /* 1 MiB x 2 = 2 MiB CUDA cuMemAllocHost staging */
        wcfg.max_staging_buffers   = 8u;                 /* Request 8 -> MUST hard-clamp to <= 2! */
        wcfg.prefault_dst          = 1;
        wcfg.budget_ctx            = pool;
        wcfg.reserve_budget        = psionic_cache_ram_reserve_external;
        wcfg.release_budget        = psionic_cache_ram_release_external;
        CHECK(pc_cc_worker_create_staged(&wcfg, &cc_worker) == PC_OK && cc_worker != NULL,
              "pc_cc_worker_create_staged failed");
        CHECK(pc_cc_worker_staging_buffer_count(cc_worker) == 2u,
              "expected PcAsyncD2HWorker staging buffer count == 2, got %zu",
              pc_cc_worker_staging_buffer_count(cc_worker));
        CHECK(pc_cc_worker_staging_bytes(cc_worker) == 2u * 1024u * 1024u,
              "expected 2 MiB CUDA pinned staging bytes");
        CHECK(fn_host_allocs() == 2ULL, "cuMemAllocHost must be called at most 2 times (got %llu)",
              (unsigned long long)fn_host_allocs());
    }

    /* Verify an oversized single save (30 MiB when 4 MiB is reserved by staging inside 32 MiB cap) refuses cleanly! */
    StageFillCtx dummy_ctx = { cc_worker, prod_stream, dev_src, 1ULL };
    CHECK(psionic_cache_ram_save_staged(pool, 0xDEADULL, 1001ULL, 30u * 1024u * 1024u,
                                        stage_fill_from_worker_or_pattern, &dummy_ctx) == PSIONIC_L3_REFUSE_CAPACITY,
          "oversized save exceeding remaining --cache-ram budget must return PSIONIC_L3_REFUSE_CAPACITY");

    enum { N_THREADS = 16, ITERS_PER_THREAD = 8 };
    pthread_t ths[N_THREADS];
    ConcurrentSaveArg args[N_THREADS];
    double t_c0 = mono_ms();
    for (int t = 0; t < N_THREADS; t++) {
        args[t].pool          = pool;
        args[t].cc_worker     = cc_worker;
        args[t].prod_stream   = prod_stream;
        args[t].dev_src       = dev_src;
        args[t].blob_bytes    = BLOB_BYTES;
        args[t].tid           = t;
        args[t].iters         = ITERS_PER_THREAD;
        args[t].limit_bytes   = CACHE_RAM_CAP;
        args[t].observed_peak = 0u;
        CHECK(pthread_create(&ths[t], NULL, concurrent_save_thread, &args[t]) == 0, "pthread_create %d", t);
    }
    for (int t = 0; t < N_THREADS; t++) {
        pthread_join(ths[t], NULL);
        CHECK(args[t].observed_peak <= CACHE_RAM_CAP, "thread %d peak %zu > %zu", t, args[t].observed_peak, CACHE_RAM_CAP);
    }
    double conc_ms = mono_ms() - t_c0;

    PsionicCacheRamStats fin_st;
    psionic_cache_ram_get_stats(pool, &fin_st);
    CHECK(fin_st.saves_completed == (uint64_t)(N_THREADS * ITERS_PER_THREAD), "saves_completed mismatch");
    CHECK(fin_st.peak_combined_bytes <= CACHE_RAM_CAP,
          "peak_combined_bytes (%zu) exceeded --cache-ram ceiling (%zu)!",
          fin_st.peak_combined_bytes, CACHE_RAM_CAP);
    CHECK(fin_st.lru_evictions > 0ULL, "LRU evictions must fire when streaming 256 MiB through 32 MiB cap");
    CHECK(fin_st.prefaulted_pages >= (uint64_t)(N_THREADS * ITERS_PER_THREAD) * (BLOB_BYTES / 4096u),
          "prefaulted_pages counter too low");

    /* Verify at least one resident entry restores bit-exact! */
    uint8_t *verify_buf = (uint8_t *)malloc(BLOB_BYTES);
    CHECK(verify_buf != NULL, "malloc verify_buf");
    int restored_any = 0;
    for (int t = N_THREADS - 1; t >= 0 && !restored_any; t--) {
        uint64_t key = ((uint64_t)(unsigned)t << 16) | (uint64_t)(unsigned)(ITERS_PER_THREAD - 1);
        if (psionic_cache_ram_lookup(pool, key, 1001ULL, verify_buf, BLOB_BYTES) == 0) {
            uint64_t seed = 0xAC09000000000000ULL ^ (key * 0x517CC1B727220A95ULL);
            if ((seed & 1ULL) == 0ULL && cc_worker) {
                for (size_t i = 0; i < BLOB_BYTES; i += 4099u) {
                    uint8_t exp = (uint8_t)((i * 131u + 17u) & 0xFFu);
                    CHECK(verify_buf[i] == exp, "restored CUDA staged byte mismatch at %zu", i);
                }
            } else {
                const uint64_t *w = (const uint64_t *)verify_buf;
                for (size_t i = 0; i < BLOB_BYTES / 8u; i += 513u) {
                    uint64_t exp = seed ^ ((uint64_t)i * 0x9E3779B97F4A7C15ULL);
                    CHECK(w[i] == exp, "restored pattern word mismatch at %zu", i);
                }
            }
            restored_any = 1;
        }
    }
    CHECK(restored_any == 1, "expected at least one recent prefix entry resident for lookup verification");
    free(verify_buf);

    uint64_t cc_chunks = 0, cc_pf_pages = 0, cu_allocs = 0;
    size_t cu_peak = 0;
    if (cc_worker) {
        cc_chunks   = pc_cc_worker_staged_chunks(cc_worker);
        cc_pf_pages = pc_cc_worker_prefault_pages(cc_worker);
        cu_allocs   = fn_host_allocs();
        cu_peak     = fn_pinned_peak();
        CHECK(cu_allocs == 2ULL, "cuMemAllocHost must remain capped at 2 across all 128 concurrent saves (got %llu)",
              (unsigned long long)cu_allocs);
        CHECK(cc_chunks > 0ULL && cc_pf_pages > 0ULL, "expected PcAsyncD2HWorker staged chunks & prefault pages > 0");
        pc_cc_worker_destroy(cc_worker);
        CHECK(fn_pinned_live() == 0u, "0 B pinned leak after pc_cc_worker_destroy");
        pc_free(dev_src);
        pc_destroy_stream(prod_stream);
        pc_reset_context();
        dlclose(mock_dl);
    }

    PsionicCacheRamStats post_close_ext;
    psionic_cache_ram_get_stats(pool, &post_close_ext);
    CHECK(post_close_ext.external_reserved_bytes == 0u, "external pinned bytes must release to 0 on worker destroy");
    psionic_cache_ram_close(pool);

    printf("  [OK] Pre-faulted 32 MiB D2H copy: %.3f ms (%.1f GB/s) vs cold unmapped: %.3f ms (%.1f GB/s) -> %.2fx faster (100%% mincore resident)\n",
           warm_avg_ms, (32.0 / 1024.0) / (warm_avg_ms * 1e-3),
           cold_avg_ms, (32.0 / 1024.0) / (cold_avg_ms * 1e-3),
           cold_avg_ms / (warm_avg_ms > 1e-6 ? warm_avg_ms : 1e-6));
    printf("  [OK] C=16 concurrent saves (%d x 2 MiB = 256 MiB in %.1f ms): peak_cache_plus_staging=%zu B <= %zu B (--cache-ram 32 MiB), pinned_bufs=%u (cuMemAllocHost=%llu, cu_peak=%zu B), evictions=%llu\n",
           N_THREADS * ITERS_PER_THREAD, conc_ms,
           fin_st.peak_combined_bytes, CACHE_RAM_CAP,
           fin_st.pinned_staging_count, (unsigned long long)cu_allocs, cu_peak,
           (unsigned long long)fin_st.lru_evictions);
}

int main(int argc, char **argv) {
    /* Hard watchdog alarm so any queue or event deadlock fails immediately instead of hanging. */
    alarm(60);

    const char *mock_cuda_lib = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--mock-cuda-lib") == 0 && i + 1 < argc) {
            mock_cuda_lib = argv[++i];
        }
    }

    PmDeviceInfo dinfo;
    PmStatus ost = pm_open(&dinfo);
    if (ost == PM_ABSENT) {
        printf("SKIP: no Apple Metal device present\n");
        return 0;
    }
    CHECK(ost == PM_OK, "pm_open failed: %s", pm_log());

    PmModule mod = NULL;
    double comp_s = 0.0;
    CHECK(pm_compile(AC09_MSL_SRC, strlen(AC09_MSL_SRC), "ac09_test_mod", &mod, &comp_s) == PM_OK,
          "pm_compile failed: %s", pm_log());
    PmKernel k_fwd = NULL, k_u32 = NULL;
    CHECK(pm_kernel(mod, "ac09_fwd_step", &k_fwd) == PM_OK, "pm_kernel(ac09_fwd_step): %s", pm_log());
    CHECK(pm_kernel(mod, "ac09_u32_transform", &k_u32) == PM_OK, "pm_kernel(ac09_u32_transform): %s", pm_log());

    test_metal_fault_recovery_suite(mod, k_fwd, &dinfo);
    test_interleaved_1000_async_events(k_u32);
    test_cache_ram_bounded_staging_and_prefault(mock_cuda_lib);

    pm_kernel_free(k_u32);
    pm_kernel_free(k_fwd);
    pm_unload(mod);

    printf("\nPASS: metal_dma_ac09_test (AC-09 Metal 3/4 recovery + 1,000-op event guard + C=16 --cache-ram ceiling)\n");
    return 0;
}
#endif /* !BUILD_MOCK_CUDA_LIB */
