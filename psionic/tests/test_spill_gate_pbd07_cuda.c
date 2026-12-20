/* Firm reason: 5 (portable C11 + ASan/UBSan mock-CUDA & #authority parity harness
   for PBD-07 psionic#1291: verifies CUDA ptxas -v / CU_JIT_LOG_VERBOSE zero-spill
   CI gate, allow_spill waiver bounds, exact failure diagnostics, and bounded 500ms
   fail-open manifest.lock timeout in cuda-host.c against kernel-spill-policy.coax). */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifdef BUILD_MOCK_LIB

typedef int   CUresult;
typedef int   CUdevice;
typedef void *CUcontext;

typedef struct {
    char  *info_buf;
    size_t info_cap;
    int    verbose;
    int    want_spill;
} MockLinkState;

static void write_mock_ptxas_log(char *buf, size_t cap, int want_spill) {
    if (!buf || cap < 2) return;
    if (want_spill) {
        snprintf(buf, cap,
                 "info    : 0 bytes gmem\n"
                 "info    : Compiling entry function 'q4_synth_hot_spill' for 'sm_90a'\n"
                 "info    : Function properties for q4_synth_hot_spill\n"
                 "    16 bytes stack frame, 32 bytes spill stores, 48 bytes spill loads\n"
                 "info    : Used 128 registers, 4096 bytes smem, 368 bytes cmem[0]\n");
    } else {
        snprintf(buf, cap,
                 "info    : 0 bytes gmem\n"
                 "info    : Compiling entry function 'q4_clean_decode_gemv' for 'sm_90a'\n"
                 "info    : Function properties for q4_clean_decode_gemv\n"
                 "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                 "info    : Used 56 registers, 8192 bytes smem, 384 bytes cmem[0]\n");
    }
}

CUresult cuInit(unsigned flags) { (void)flags; return 0; }
CUresult cuDriverGetVersion(int *v) { if (v) *v = 12080; return 0; }
CUresult cuDeviceGetCount(int *c) { if (c) *c = 1; return 0; }
CUresult cuDeviceGet(CUdevice *d, int ord) { if (d) *d = ord; return 0; }
CUresult cuDeviceGetName(char *name, int len, CUdevice d) {
    (void)d;
    if (name && len > 0) snprintf(name, (size_t)len, "Mock NVIDIA H100 80GB");
    return 0;
}
CUresult cuDeviceGetAttribute(int *val, int attr, CUdevice d) {
    (void)d;
    if (!val) return 1;
    switch (attr) {
        case 75: *val = 9; break;
        case 76: *val = 0; break;
        case 16: *val = 132; break;
        case 18: *val = 0; break;
        case 1:  *val = 1024; break;
        case 8:  *val = 49152; break;
        case 38: *val = 50 * 1048576; break;
        case 97: *val = 232448; break;
        default: *val = 0; break;
    }
    return 0;
}
CUresult cuDevicePrimaryCtxRetain(CUcontext *ctx, CUdevice d) { (void)d; if (ctx) *ctx = (void *)(uintptr_t)0x90A0ULL; return 0; }
CUresult cuDevicePrimaryCtxRelease_v2(CUdevice d) { (void)d; return 0; }
CUresult cuDevicePrimaryCtxReset_v2(CUdevice d) { (void)d; return 0; }
CUresult cuCtxSetCurrent(CUcontext c) { (void)c; return 0; }
CUresult cuCtxSynchronize(void) { return 0; }
CUresult cuMemGetInfo_v2(size_t *f, size_t *t) { if (f) *f = 76ULL << 30; if (t) *t = 80ULL << 30; return 0; }

CUresult cuLinkCreate_v2(unsigned nopt, int *opts, void **vals, void **out_state) {
    MockLinkState *st = (MockLinkState *)calloc(1, sizeof *st);
    if (!st) return 2;
    for (unsigned i = 0; i < nopt && opts && vals; i++) {
        if (opts[i] == 3) st->info_buf = (char *)vals[i];
        else if (opts[i] == 4) st->info_cap = (size_t)(uintptr_t)vals[i];
        else if (opts[i] == 12) st->verbose = (int)(uintptr_t)vals[i];
    }
    *out_state = st;
    return 0;
}
CUresult cuLinkAddData_v2(void *state, int type, void *data, size_t sz, const char *name,
                          unsigned nopt, int *opts, void **vals) {
    (void)type; (void)sz; (void)name; (void)nopt; (void)opts; (void)vals;
    MockLinkState *st = (MockLinkState *)state;
    if (st && data && strstr((const char *)data, "q4_synth_hot_spill") != NULL) {
        st->want_spill = 1;
    }
    return 0;
}
CUresult cuLinkComplete(void *state, void **cubin_out, size_t *sz_out) {
    static const uint8_t k_fake_elf[16] = { 0x7f, 'E', 'L', 'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    MockLinkState *st = (MockLinkState *)state;
    if (st && st->verbose && st->info_buf && st->info_cap > 0) {
        write_mock_ptxas_log(st->info_buf, st->info_cap, st->want_spill);
    }
    if (cubin_out) *cubin_out = (void *)k_fake_elf;
    if (sz_out) *sz_out = sizeof k_fake_elf;
    return 0;
}
CUresult cuLinkDestroy(void *state) { free(state); return 0; }

CUresult cuModuleLoadDataEx(void **mod, const void *img, unsigned nopt, int *opts, void **vals) {
    char *ibuf = NULL;
    size_t icap = 0;
    int verb = 0;
    for (unsigned i = 0; i < nopt && opts && vals; i++) {
        if (opts[i] == 3) ibuf = (char *)vals[i];
        else if (opts[i] == 4) icap = (size_t)(uintptr_t)vals[i];
        else if (opts[i] == 12) verb = (int)(uintptr_t)vals[i];
    }
    if (verb && ibuf && icap > 0 && img) {
        const uint8_t *b = (const uint8_t *)img;
        if (!(b[0] == 0x7f && b[1] == 'E' && b[2] == 'L' && b[3] == 'F')) {
            int sp = strstr((const char *)img, "q4_synth_hot_spill") != NULL;
            write_mock_ptxas_log(ibuf, icap, sp);
        }
    }
    void *m = calloc(1, 16);
    if (!m) return 2;
    *mod = m;
    return 0;
}
CUresult cuModuleUnload(void *mod) { free(mod); return 0; }
CUresult cuModuleGetFunction(void **fn, void *mod, const char *name) { (void)mod; (void)name; *fn = (void *)(uintptr_t)0xCAFEULL; return 0; }
CUresult cuMemAlloc_v2(uint64_t *dptr, size_t b) { void *p = calloc(1, b ? b : 16u); *dptr = (uint64_t)(uintptr_t)p; return p ? 0 : 2; }
CUresult cuMemFree_v2(uint64_t dptr) { if (dptr) free((void *)(uintptr_t)dptr); return 0; }
CUresult cuMemAllocHost_v2(void **pp, size_t b) { *pp = calloc(1, b ? b : 16u); return *pp ? 0 : 2; }
CUresult cuMemFreeHost(void *p) { free(p); return 0; }
CUresult cuMemcpyHtoDAsync_v2(uint64_t d, const void *s, size_t b, void *st) { (void)st; if (d && s && b) memcpy((void *)(uintptr_t)d, s, b); return 0; }
CUresult cuMemcpyDtoHAsync_v2(void *d, uint64_t s, size_t b, void *st) { (void)st; if (d && s && b) memcpy(d, (const void *)(uintptr_t)s, b); return 0; }
CUresult cuMemcpyDtoDAsync_v2(uint64_t d, uint64_t s, size_t b, void *st) { (void)st; if (d && s && b) memmove((void *)(uintptr_t)d, (const void *)(uintptr_t)s, b); return 0; }
CUresult cuMemsetD32Async(uint64_t d, unsigned v, size_t w, void *st) { (void)st; uint32_t *p = (uint32_t *)(uintptr_t)d; for (size_t i = 0; i < w; i++) p[i] = v; return 0; }
CUresult cuStreamCreate(void **st, unsigned f) { (void)f; *st = calloc(1, 8); return *st ? 0 : 2; }
CUresult cuStreamSynchronize(void *st) { (void)st; return 0; }
CUresult cuStreamDestroy_v2(void *st) { free(st); return 0; }
CUresult cuStreamBeginCapture_v2(void *st, int m) { (void)st; (void)m; return 0; }
CUresult cuStreamEndCapture(void *st, void **g) { (void)st; *g = calloc(1, 8); return 0; }
CUresult cuGraphInstantiateWithFlags(void **e, void *g, unsigned long long f) { (void)g; (void)f; *e = calloc(1, 8); return 0; }
CUresult cuGraphCreate(void **g, unsigned f) { (void)f; *g = calloc(1, 8); return 0; }
CUresult cuGraphAddKernelNode(void **n, void *g, const void *const *d, size_t nd, const void *p) { (void)g; (void)d; (void)nd; (void)p; *n = (void *)1; return 0; }
CUresult cuGraphExecKernelNodeSetParams(void *e, void *n, const void *p) { (void)e; (void)n; (void)p; return 0; }
CUresult cuGraphLaunch(void *e, void *st) { (void)e; (void)st; return 0; }
CUresult cuGraphDestroy(void *g) { free(g); return 0; }
CUresult cuGraphExecDestroy(void *e) { free(e); return 0; }
CUresult cuEventCreate(void **ev, unsigned f) { (void)f; *ev = calloc(1, 8); return 0; }
CUresult cuEventDestroy_v2(void *ev) { free(ev); return 0; }
CUresult cuEventRecord(void *ev, void *st) { (void)ev; (void)st; return 0; }
CUresult cuEventSynchronize(void *ev) { (void)ev; return 0; }
CUresult cuEventElapsedTime_v2(float *ms, void *a, void *b) { (void)a; (void)b; if (ms) *ms = 0.1f; return 0; }
CUresult cuStreamWaitEvent(void *st, void *ev, unsigned f) { (void)st; (void)ev; (void)f; return 0; }
CUresult cuLaunchKernel(void *fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned smem, void *st, void **kp, void **ex) {
    (void)fn; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)smem; (void)st; (void)kp; (void)ex;
    return 0;
}
CUresult cuGetErrorString(CUresult r, const char **s) { (void)r; if (s) *s = "mock_err"; return 0; }

#else /* !BUILD_MOCK_LIB */

#include "cuda-host.h"
#include "pbd07_coax.h"

#define CHECK(cond)                                                                     \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            fprintf(stderr, "FAIL %s:%d: %s (pc_log=%s)\n",                             \
                    __FILE__, __LINE__, #cond, pc_log());                               \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

static double mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <libmock_cuda.so> <work-dir>\n", argv[0]);
        return 2;
    }
    const char *mock_cuda = argv[1];
    const char *work_dir  = argv[2];

    /* 1. Direct C vs #authority Coax parity on clean, waived, exceeded-waiver, and unwaived-spilling ptxas logs. */
    {
        static const char *k_clean_waived =
            "ptxas info    : 0 bytes gmem\n"
            "ptxas info    : Compiling entry function 'q4_gdn_recurrence' for 'sm_90a'\n"
            "ptxas info    : Function properties for q4_gdn_recurrence\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 64 registers, 14336 bytes smem, 384 bytes cmem[0], 8 bytes cmem[2]\n"
            "ptxas info    : Compiling entry function 'ink_proj_mma' for 'sm_90a'\n"
            "ptxas info    : Function properties for ink_proj_mma\n"
            "    64 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 90 registers, 8192 bytes smem, 400 bytes cmem[0]\n";

        PcSpillSummary csum;
        CHECK(pc_verify_ptxas_log_zero_spill(k_clean_waived, strlen(k_clean_waived), 1, &csum) == PC_OK);
        CHECK(csum.total_kernels == 2 && csum.spilling_kernels == 1 &&
              csum.waived_kernels == 1 && csum.unwaived_spilling_kernels == 0);
        CHECK(csum.max_regs == 90 && csum.max_smem_bytes == 14336 && csum.max_cmem_bytes == 400);

        int64_t ksum[15] = {0};
        uint8_t kbad[128] = {0};
        CHECK(ksp_parse_ptxas_log(1, 1,
                                  (coax_rv_u8){(const uint8_t *)k_clean_waived, (int64_t)strlen(k_clean_waived)},
                                  (coax_v_s64){ksum, 15},
                                  (coax_v_u8){kbad, 128}) == true);
        CHECK(ksum[0] == csum.total_kernels && ksum[2] == csum.waived_kernels &&
              ksum[3] == csum.unwaived_spilling_kernels && ksum[4] == csum.max_regs);

        /* Waiver ceiling exceeded: ink_proj_mma at 80 B (> 64 B cap) MUST fail strict gate! */
        static const char *k_exceed_waiver =
            "ptxas info    : Compiling entry function 'ink_proj_mma' for 'sm_90a'\n"
            "    80 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 90 registers, 8192 bytes smem, 400 bytes cmem[0]\n";
        CHECK(pc_verify_ptxas_log_zero_spill(k_exceed_waiver, strlen(k_exceed_waiver), 1, &csum) == PC_COMPILE);
        CHECK(csum.unwaived_spilling_kernels == 1 && strcmp(csum.first_bad_kernel, "ink_proj_mma") == 0);
        CHECK(strstr(pc_log(), "(kernel=ink_proj_mma, regs=90, spill_stores=0, spill_loads=0, stack_frame=80)") != NULL);
        CHECK(ksp_parse_ptxas_log(1, 1,
                                  (coax_rv_u8){(const uint8_t *)k_exceed_waiver, (int64_t)strlen(k_exceed_waiver)},
                                  (coax_v_s64){ksum, 15},
                                  (coax_v_u8){kbad, 128}) == false);

        /* Unwaived hot kernel spill -> deterministic failure with exact (kernel, regs, spill_stores, spill_loads)! */
        static const char *k_hot_spill =
            "ptxas info    : Compiling entry function 'q4_synth_hot_spill' for 'sm_90a'\n"
            "    16 bytes stack frame, 32 bytes spill stores, 48 bytes spill loads\n"
            "ptxas info    : Used 128 registers, 4096 bytes smem, 368 bytes cmem[0]\n";
        CHECK(pc_verify_ptxas_log_zero_spill(k_hot_spill, strlen(k_hot_spill), 1, &csum) == PC_COMPILE);
        CHECK(csum.first_bad_regs == 128 && csum.first_bad_spill_stores == 32 && csum.first_bad_spill_loads == 48);
        CHECK(strstr(pc_log(), "(kernel=q4_synth_hot_spill, regs=128, spill_stores=32, spill_loads=48, stack_frame=16)") != NULL);

        /* BUG-C3-07 regression: 3x 999999999 int32 overflow & >=10-digit / leading-zero spill counts
           MUST saturate cleanly to INT32_MAX with zero signed-int UB and fail strict_gate=1 in lockstep! */
        static const char *k_ovf_spill =
            "ptxas info    : Compiling entry function 'q4_hot_overflow_kernel' for 'sm_90a'\n"
            "    999999999 bytes spill stores, 999999999 bytes spill stores, 999999999 bytes spill stores\n"
            "ptxas info    : Used 64 registers, 4096 bytes smem\n";
        CHECK(pc_verify_ptxas_log_zero_spill(k_ovf_spill, strlen(k_ovf_spill), 1, &csum) == PC_COMPILE);
        CHECK(csum.unwaived_spilling_kernels == 1 && csum.first_bad_spill_stores == 2147483647 &&
              csum.total_spill_stores_bytes == 2147483647);
        CHECK(ksp_parse_ptxas_log(1, 1,
                                  (coax_rv_u8){(const uint8_t *)k_ovf_spill, (int64_t)strlen(k_ovf_spill)},
                                  (coax_v_s64){ksum, 15},
                                  (coax_v_u8){kbad, 128}) == false);
        CHECK(ksum[3] == csum.unwaived_spilling_kernels && ksum[7] == csum.total_spill_stores_bytes &&
              ksum[11] == csum.first_bad_spill_stores);

        static const char *k_leading_zero_spill =
            "ptxas info    : Compiling entry function 'q4_hot_leading_zero_spill' for 'sm_90a'\n"
            "    0000000004 bytes spill stores, 1000000000 bytes spill loads, 0 bytes stack frame\n"
            "ptxas info    : Used 64 registers, 4096 bytes smem\n";
        CHECK(pc_verify_ptxas_log_zero_spill(k_leading_zero_spill, strlen(k_leading_zero_spill), 1, &csum) == PC_COMPILE);
        CHECK(csum.unwaived_spilling_kernels == 1 && csum.first_bad_spill_stores == 4 &&
              csum.first_bad_spill_loads == 1000000000);
        CHECK(ksp_parse_ptxas_log(1, 1,
                                  (coax_rv_u8){(const uint8_t *)k_leading_zero_spill, (int64_t)strlen(k_leading_zero_spill)},
                                  (coax_v_s64){ksum, 15},
                                  (coax_v_u8){kbad, 128}) == false);
        CHECK(ksum[11] == 4 && ksum[12] == 1000000000);
    }

    /* 2. Live mock-CUDA driver runtime CU_JIT_LOG_VERBOSE spill gate & bounded 500ms manifest.lock fail-open! */
    {
        char cache_dir[512];
        snprintf(cache_dir, sizeof cache_dir, "%s/cuda-kcache", work_dir);
        CHECK(mkdir(cache_dir, 0700) == 0);

        setenv("PSIONIC_LIBCUDA", mock_cuda, 1);
        setenv("PSIONIC_KERNEL_CACHE", "1", 1);
        setenv("PSIONIC_KERNEL_CACHE_DIR", cache_dir, 1);
        setenv("PSIONIC_STRICT_SPILL_GATE", "1", 1);

        PcDeviceInfo dinfo;
        CHECK(pc_open(&dinfo) == PC_OK);

        static const char *k_ptx_clean =
            ".version 8.0\n.target sm_90\n.address_size 64\n"
            ".visible .entry q4_clean_decode_gemv() { ret; }\n";
        PcModule m_ok = NULL;
        double sec = 0.0;
        CHECK(pc_compile_bytes(k_ptx_clean, strlen(k_ptx_clean), "clean.ptx", &m_ok, &sec) == PC_OK);
        CHECK(m_ok != NULL);
        CHECK(pc_unload(m_ok) == PC_OK);

        static const char *k_ptx_spill =
            ".version 8.0\n.target sm_90\n.address_size 64\n"
            ".visible .entry q4_synth_hot_spill() { ret; }\n";
        PcModule m_bad = NULL;
        CHECK(pc_compile_bytes(k_ptx_spill, strlen(k_ptx_spill), "spill.ptx", &m_bad, &sec) == PC_COMPILE);
        CHECK(m_bad == NULL);
        CHECK(strstr(pc_log(), "(kernel=q4_synth_hot_spill, regs=128, spill_stores=32, spill_loads=48, stack_frame=16)") != NULL);

        /* Hold exclusive flock on manifest.lock in child process with 500ms timeout -> < 1s fail-open! */
        char lock_dir[512], lock_file[576];
        snprintf(lock_dir, sizeof lock_dir, "%s/cuda-locked-cache", work_dir);
        CHECK(mkdir(lock_dir, 0700) == 0);
        snprintf(lock_file, sizeof lock_file, "%s/manifest.lock", lock_dir);

        int rdy[2], rel[2];
        CHECK(pipe(rdy) == 0 && pipe(rel) == 0);
        pid_t pid = fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            close(rdy[0]);
            close(rel[1]);
            int lfd = open(lock_file, O_RDWR | O_CREAT, 0600);
            if (lfd < 0 || flock(lfd, LOCK_EX | LOCK_NB) != 0) _exit(2);
            if (write(rdy[1], "L", 1) != 1) _exit(3);
            close(rdy[1]);
            char c = 0;
            (void)read(rel[0], &c, 1);
            (void)flock(lfd, LOCK_UN);
            close(lfd);
            close(rel[0]);
            _exit(0);
        }
        close(rdy[1]);
        close(rel[0]);
        char ch = 0;
        CHECK(read(rdy[0], &ch, 1) == 1 && ch == 'L');
        close(rdy[0]);

        unsetenv("PSIONIC_STRICT_SPILL_GATE");
        setenv("PSIONIC_KERNEL_CACHE_DIR", lock_dir, 1);
        setenv("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", "500", 1);

        int fb0 = pc_cache_timeout_fallbacks();
        static const char *k_ptx_lock =
            ".version 8.0\n.target sm_90\n.address_size 64\n"
            ".visible .entry q4_lock_test_kernel() { ret; }\n";
        PcModule m_lock = NULL;
        double t0 = mono_ms();
        CHECK(pc_compile_bytes(k_ptx_lock, strlen(k_ptx_lock), "lock.ptx", &m_lock, &sec) == PC_OK);
        double elapsed_ms = mono_ms() - t0;
        CHECK(m_lock != NULL);
        CHECK(pc_cache_timeout_fallbacks() - fb0 == 1);
        CHECK(elapsed_ms >= 450.0 && elapsed_ms < 1000.0);
        CHECK(pc_unload(m_lock) == PC_OK);

        CHECK(write(rel[1], "U", 1) == 1);
        close(rel[1]);
        int wst = 0;
        CHECK(waitpid(pid, &wst, 0) == pid && WIFEXITED(wst) && WEXITSTATUS(wst) == 0);
        unsetenv("PSIONIC_KERNEL_CACHE_TIMEOUT_MS");

        printf("[PBD-07 CUDA] ptxas -v / CU_JIT_LOG_VERBOSE zero-spill gate, allow_spill caps, and %.1f ms manifest.lock fail-open (fallbacks=+1) verified\n",
               elapsed_ms);
    }

    return 0;
}
#endif
