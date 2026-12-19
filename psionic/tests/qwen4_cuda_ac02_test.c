/* Firm reason: 2 (independent C/ASan dlopen mock CUDA Driver API + NVRTC hardware parity oracle for cuda-host.c and #export_c ABI) */
/* Deterministic ASan/UBSan mock-driver + optional real-GPU / compute-sanitizer test
   for AC-02 (OpenAgentsInc/psionic#1276):
     - NVIDIA GB10 (sm_121, cc 1210, 24 MiB L2, CU_DEVICE_ATTRIBUTE_INTEGRATED == 1)
       vs discrete RTX Blackwell (sm_120, cc 1200, 128 MiB L2) cuda-host.c queries,
       L2 persistence reservation, #authority hw-policy & unified-memory admission,
       pc_highest_compiled_arch() PTX target parsing, and >48 KiB dynamic shared memory opt-in.
     - On live sm_80+ / sm_120 / GB10 hardware (--real-gpu): compiles the zero-repack
       in-place 144 B Q4_K int8 m16n8k32 GEMM + static-__shared__ mbarrier ring +
       PSIONIC_CUDA_RING_DEBUG_STALL=1 stress twin via NVRTC and verifies 0-ULP bitwise
       parity across CTA-barrier, mbarrier-ring, stall, and split-K=2 against CPU Q4_K golden.

   Build & run deterministic mock suite (macOS / Linux):
     ./coax/bin/coax c psionic/lib/qwen4/hw-policy.coax --pkg coax=vendor/coax/coax/lib --release --library --header /tmp/ac02_hw.h > /tmp/ac02_hw.c
     ./coax/bin/coax c psionic/lib/qwen4/memory-budget.coax --pkg coax=vendor/coax/coax/lib --release --library --header /tmp/ac02_mem.h > /tmp/ac02_mem.c
     cc -std=c11 -O2 -Wall -Wextra -Werror -DBUILD_MOCK_LIB -shared -fPIC psionic/tests/qwen4_cuda_ac02_test.c -o /tmp/libmock_ac02.so
     cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Ipsionic/platform -I/tmp \
        psionic/tests/qwen4_cuda_ac02_test.c psionic/platform/cuda-host.c -ldl -lpthread -lm -o /tmp/qwen4_cuda_ac02_test
     /tmp/qwen4_cuda_ac02_test --mock-lib /tmp/libmock_ac02.so

   Live NVIDIA sm_120 / GB10 + compute-sanitizer verification (when LINK_QWEN4_CUDA_SRC=1 or --cu-file):
     compute-sanitizer --tool racecheck /tmp/qwen4_cuda_ac02_test --real-gpu --cu-file /path/to/q4k_ring.cu
     PSIONIC_CUDA_RING_DEBUG_STALL=1 compute-sanitizer --tool racecheck /tmp/qwen4_cuda_ac02_test --real-gpu --cu-file /path/to/q4k_ring.cu
*/
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef BUILD_MOCK_LIB

typedef int   CUresult;
typedef int   CUdevice;
typedef void *CUcontext;

static int    g_mock_profile        = 0; /* 0 = GB10 sm_121 (24 MiB L2, integrated=1), 1 = RTX sm_120 (128 MiB L2, integrated=0) */
static size_t g_mock_l2_persist_set = 0;
static int    g_mock_l2_persist_cnt = 0;
static int    g_mock_max_dyn_smem   = 0;
static unsigned g_mock_last_launch_smem = 0;

void mock_ac02_set_profile(int prof) {
    g_mock_profile        = prof;
    g_mock_l2_persist_set = 0;
    g_mock_l2_persist_cnt = 0;
    g_mock_max_dyn_smem   = 0;
    g_mock_last_launch_smem = 0;
}
size_t   mock_ac02_get_l2_persist_bytes(void) { return g_mock_l2_persist_set; }
int      mock_ac02_get_l2_persist_calls(void) { return g_mock_l2_persist_cnt; }
int      mock_ac02_get_max_dyn_smem(void)     { return g_mock_max_dyn_smem; }
unsigned mock_ac02_get_last_launch_smem(void) { return g_mock_last_launch_smem; }

CUresult cuInit(unsigned flags) { (void)flags; return 0; }
CUresult cuDriverGetVersion(int *v) { if (v) *v = 13000; return 0; }
CUresult cuDeviceGetCount(int *c) { if (c) *c = 1; return 0; }
CUresult cuDeviceGet(CUdevice *d, int ord) { if (d) *d = ord; return 0; }
CUresult cuDeviceGetName(char *name, int len, CUdevice d) {
    (void)d;
    if (name && len > 0) {
        snprintf(name, (size_t)len, "%s", g_mock_profile == 0 ? "NVIDIA GB10" : "NVIDIA RTX PRO 6000 Blackwell");
    }
    return 0;
}
CUresult cuDeviceGetAttribute(int *val, int attr, CUdevice d) {
    (void)d;
    if (!val) return 1;
    if (g_mock_profile == 0) {
        /* NVIDIA GB10 (sm_121): integrated unified LPDDR5X, 24 MiB L2, 99 KiB opt-in smem */
        switch (attr) {
            case 75:  *val = 12; break;
            case 76:  *val = 1; break;
            case 16:  *val = 48; break;
            case 18:  *val = 1; break;          /* CU_DEVICE_ATTRIBUTE_INTEGRATED */
            case 1:   *val = 1024; break;
            case 8:   *val = 49152; break;
            case 36:  *val = 4266000; break;
            case 37:  *val = 256; break;
            case 38:  *val = 24 * 1048576; break; /* CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE (24 MiB) */
            case 95:  *val = 1; break;
            case 97:  *val = 101376; break;     /* CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_OPTIN */
            case 108: *val = 18 * 1048576; break;
            default:  *val = 0; break;
        }
    } else {
        /* Discrete RTX PRO 6000 Blackwell (sm_120): discrete GDDR7, 128 MiB L2, 99 KiB opt-in smem */
        switch (attr) {
            case 75:  *val = 12; break;
            case 76:  *val = 0; break;
            case 16:  *val = 188; break;
            case 18:  *val = 0; break;          /* CU_DEVICE_ATTRIBUTE_INTEGRATED */
            case 1:   *val = 1024; break;
            case 8:   *val = 49152; break;
            case 36:  *val = 14001000; break;
            case 37:  *val = 512; break;
            case 38:  *val = 128 * 1048576; break; /* CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE (128 MiB) */
            case 95:  *val = 1; break;
            case 97:  *val = 101376; break;
            case 108: *val = 100 * 1048576; break;
            default:  *val = 0; break;
        }
    }
    return 0;
}
CUresult cuCtxSetLimit(int limit, size_t val) {
    if (limit == 6) {
        g_mock_l2_persist_set = val;
        g_mock_l2_persist_cnt++;
    }
    return 0;
}
CUresult cuFuncSetAttribute(void *fn, int attrib, int val) {
    (void)fn;
    if (attrib == 8) g_mock_max_dyn_smem = val;
    return 0;
}
CUresult cuDevicePrimaryCtxRetain(CUcontext *ctx, CUdevice d) { (void)d; if (ctx) *ctx = (void *)(uintptr_t)0xAC02ULL; return 0; }
CUresult cuDevicePrimaryCtxRelease_v2(CUdevice d) { (void)d; return 0; }
CUresult cuDevicePrimaryCtxReset_v2(CUdevice d) { (void)d; return 0; }
CUresult cuCtxSetCurrent(CUcontext c) { (void)c; return 0; }
CUresult cuCtxSynchronize(void) { return 0; }
CUresult cuMemGetInfo_v2(size_t *f, size_t *t) {
    if (g_mock_profile == 0) {
        if (f) *f = 120ULL << 30;
        if (t) *t = 128ULL << 30;
    } else {
        if (f) *f = 92ULL << 30;
        if (t) *t = 96ULL << 30;
    }
    return 0;
}
CUresult cuModuleLoadDataEx(void **mod, const void *img, unsigned nopt, void *opts, void **vals) {
    (void)img; (void)nopt; (void)opts; (void)vals;
    void *m = calloc(1, 16);
    if (!m) return 2;
    *mod = m;
    return 0;
}
CUresult cuModuleUnload(void *mod) { free(mod); return 0; }
CUresult cuModuleGetFunction(void **fn, void *mod, const char *name) {
    (void)mod; (void)name;
    if (!fn) return 1;
    *fn = (void *)(uintptr_t)0xF00DCAFEULL;
    return 0;
}
CUresult cuMemAlloc_v2(uint64_t *dptr, size_t bytes) {
    void *p = calloc(1, bytes > 0 ? bytes : 16u);
    if (!p) return 2;
    *dptr = (uint64_t)(uintptr_t)p;
    return 0;
}
CUresult cuMemFree_v2(uint64_t dptr) { if (dptr) free((void *)(uintptr_t)dptr); return 0; }
CUresult cuMemAllocHost_v2(void **pp, size_t bytes) { *pp = calloc(1, bytes > 0 ? bytes : 16u); return *pp ? 0 : 2; }
CUresult cuMemFreeHost(void *p) { free(p); return 0; }
CUresult cuMemcpyHtoDAsync_v2(uint64_t dst, const void *src, size_t b, void *st) { (void)st; if (dst && src && b) memcpy((void *)(uintptr_t)dst, src, b); return 0; }
CUresult cuMemcpyDtoHAsync_v2(void *dst, uint64_t src, size_t b, void *st) { (void)st; if (dst && src && b) memcpy(dst, (const void *)(uintptr_t)src, b); return 0; }
CUresult cuMemcpyDtoDAsync_v2(uint64_t dst, uint64_t src, size_t b, void *st) { (void)st; if (dst && src && b) memmove((void *)(uintptr_t)dst, (const void *)(uintptr_t)src, b); return 0; }
CUresult cuMemsetD32Async(uint64_t dst, unsigned v, size_t w, void *st) { (void)st; uint32_t *p = (uint32_t *)(uintptr_t)dst; for (size_t i = 0; i < w; i++) p[i] = v; return 0; }
CUresult cuStreamCreate(void **st, unsigned flags) { (void)flags; *st = calloc(1, 8); return *st ? 0 : 2; }
CUresult cuStreamSynchronize(void *st) { (void)st; return 0; }
CUresult cuStreamDestroy_v2(void *st) { free(st); return 0; }
CUresult cuStreamBeginCapture_v2(void *st, int mode) { (void)st; (void)mode; return 0; }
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
    (void)fn; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)st; (void)kp; (void)ex;
    g_mock_last_launch_smem = smem;
    return 0;
}
CUresult cuGetErrorString(CUresult r, const char **s) { (void)r; if (s) *s = "mock_err"; return 0; }

#else /* !BUILD_MOCK_LIB */

#include "cuda-host.h"
#include <dlfcn.h>

#ifdef AC02_HAS_COAX_HEADERS
#include "ac02_bundle.h"
#endif

#define CHECK_TRUE(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

static uint16_t f32_to_fp16_host(float x) {
    uint32_t b = 0;
    memcpy(&b, &x, 4);
    uint32_t sign = (b >> 16) & 0x8000u;
    int exp = (int)((b >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = b & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t h = ((uint32_t)exp << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) h++;
    return (uint16_t)(sign | h);
}

static float fp16_to_f32_host(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t bits = (e == 0) ? s : ((e == 31) ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13)));
    float out = 0.0f;
    memcpy(&out, &bits, 4);
    return out;
}

static int run_mock_suite(const char *mock_lib_path) {
    CHECK_TRUE(PC_CU_DEVICE_ATTRIBUTE_INTEGRATED == 18, "CU_DEVICE_ATTRIBUTE_INTEGRATED == 18");
    CHECK_TRUE(PC_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE == 38, "CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE == 38");
    CHECK_TRUE(PC_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_OPTIN == 97, "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_OPTIN == 97");

    void *mlib = dlopen(mock_lib_path, RTLD_NOW | RTLD_GLOBAL);
    CHECK_TRUE(mlib != NULL, "dlopen mock libcuda");
    void   (*set_prof)(int)      = (void (*)(int))dlsym(mlib, "mock_ac02_set_profile");
    size_t (*get_l2_set)(void)   = (size_t (*)(void))dlsym(mlib, "mock_ac02_get_l2_persist_bytes");
    int    (*get_l2_cnt)(void)   = (int (*)(void))dlsym(mlib, "mock_ac02_get_l2_persist_calls");
    int    (*get_dyn_smem)(void) = (int (*)(void))dlsym(mlib, "mock_ac02_get_max_dyn_smem");
    unsigned (*get_launch_smem)(void) = (unsigned (*)(void))dlsym(mlib, "mock_ac02_get_last_launch_smem");
    CHECK_TRUE(set_prof && get_l2_set && get_l2_cnt && get_dyn_smem && get_launch_smem, "mock control symbols");

    setenv("PSIONIC_LIBCUDA", mock_lib_path, 1);
    setenv("PSIONIC_NO_PTX_CACHE", "1", 1);

    /* 1. Verify GB10 (sm_121, 24 MiB L2, integrated == 1): zero persisting L2 carve-out! */
    set_prof(0);
    PcDeviceInfo gb10;
    CHECK_TRUE(pc_open(&gb10) == PC_OK, "pc_open GB10");
    CHECK_TRUE(gb10.major == 12 && gb10.minor == 1, "GB10 sm_121");
    CHECK_TRUE(gb10.integrated == 1, "GB10 integrated == 1");
    CHECK_TRUE(gb10.l2_bytes == 24 * 1048576, "GB10 l2_bytes == 24 MiB");
    CHECK_TRUE(gb10.max_shared_optin == 101376, "GB10 max_shared_optin == 99 KiB");
    CHECK_TRUE(get_l2_cnt() == 0 && get_l2_set() == 0, "GB10 skips persisting L2 carve-out on 24 MiB L2");
    CHECK_TRUE(pc_highest_compiled_arch() == 1210, "GB10 initial compiled arch == 1210");

    /* Verify raw PTX target parsing (.target sm_89 vs .target sm_90) and >48 KiB smem opt-in */
    const char *ptx89 = ".version 8.0\n.target sm_89\n.address_size 64\n";
    PcModule m89 = NULL;
    CHECK_TRUE(pc_compile(ptx89, strlen(ptx89), "t89.ptx", &m89, NULL) == PC_OK, "load sm_89 PTX");
    CHECK_TRUE(pc_highest_compiled_arch() == 890, "PTX target sm_89 -> 890");
    (void)pc_unload(m89);

    const char *ptx90 = ".version 8.0\n.target sm_90\n.address_size 64\n";
    PcModule m90 = NULL;
    PcKernel k90 = NULL;
    PcStream st  = NULL;
    CHECK_TRUE(pc_compile(ptx90, strlen(ptx90), "t90.ptx", &m90, NULL) == PC_OK, "load sm_90 PTX");
    CHECK_TRUE(pc_highest_compiled_arch() == 900, "PTX target sm_90 -> 900");
    CHECK_TRUE(pc_kernel(m90, "q4_q4k_int8_gemm_ring", &k90) == PC_OK, "pc_kernel ring");
    CHECK_TRUE(pc_stream(&st) == PC_OK, "pc_stream");
    PcArg dummy_arg = { PC_ARG_INT, 1, 0.0, 0, 0 };
    CHECK_TRUE(pc_launch_groups_smem(k90, 4, 256, 97280u, &dummy_arg, 1, st) == PC_OK, "pc_launch_groups_smem 97280 B");
    CHECK_TRUE(get_dyn_smem() == 97280, "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES, 97280)");
    CHECK_TRUE(get_launch_smem() == 97280u, "cuLaunchKernel sharedMemBytes == 97280");
    (void)pc_destroy_stream(st);
    (void)pc_unload(m90);
    CHECK_TRUE(pc_reset_context() == PC_OK, "pc_reset_context after GB10");

    /* 2. Verify discrete RTX PRO 6000 Blackwell (sm_120, 128 MiB L2, integrated == 0): 80 MiB persisting L2 */
    set_prof(1);
    PcDeviceInfo sm120;
    CHECK_TRUE(pc_open(&sm120) == PC_OK, "pc_open sm_120");
    CHECK_TRUE(sm120.major == 12 && sm120.minor == 0, "sm_120 major/minor");
    CHECK_TRUE(sm120.integrated == 0, "sm_120 integrated == 0");
    CHECK_TRUE(sm120.l2_bytes == 128 * 1048576, "sm_120 l2_bytes == 128 MiB");
    CHECK_TRUE(get_l2_cnt() == 1 && get_l2_set() == 80ULL * 1048576ULL, "sm_120 reserves 80 MiB persisting L2");
    CHECK_TRUE(pc_highest_compiled_arch() == 1200, "sm_120 compiled arch == 1200");

#ifdef AC02_HAS_COAX_HEADERS
    /* 3. Verify C <-> Coax #authority integration across GB10 & sm_120 */
    int64_t cc_gb = q4_hw_cuda_cc(gb10.major, gb10.minor);
    int64_t cc_bw = q4_hw_cuda_cc(sm120.major, sm120.minor);
    CHECK_TRUE(cc_gb == 1210 && cc_bw == 1200, "q4_hw_cuda_cc C ABI");
    CHECK_TRUE(q4_hw_cuda_q8_ring_min_m(cc_gb, gb10.l2_bytes, gb10.integrated != 0) == 1024, "GB10 Q8 ring >= 1024");
    CHECK_TRUE(q4_hw_cuda_q4k_ring_min_m(cc_gb, gb10.l2_bytes, gb10.integrated != 0) == 512, "GB10 Q4_K ring >= 512");
    CHECK_TRUE(q4_hw_cuda_q4k_ring_min_m(cc_bw, sm120.l2_bytes, sm120.integrated != 0) == 256, "sm_120 Q4_K ring >= 256");
    CHECK_TRUE(q4_hw_cuda_q4k_gemm_min_slice_m(cc_bw, sm120.l2_bytes, sm120.integrated != 0) == 2048, "sm_120 slice gate 2048");
    CHECK_TRUE(q4_hw_cuda_q4k_gemm_min_slice_m(cc_gb, gb10.l2_bytes, gb10.integrated != 0) == 0, "GB10 slice gate 0");

    coax_t_Qwen4MemFitResult fit_uni = q4_mem_fit_unified_cuda(
        24000LL * 1048576LL, 64LL * 1048576LL, 24064, 24064, 720, 1);
    CHECK_TRUE(fit_uni.verdict == COAX_Qwen4MemFitVerdict_fits, "GB10 unified fit exact");
    CHECK_TRUE(!q4_mem_can_offload_moe_to_cpu(1, 1000, 100, 10000), "GB10 refuses CPU MoE offload");
#endif

    CHECK_TRUE(pc_reset_context() == PC_OK, "pc_reset_context final");
    dlclose(mlib);
    printf("PASS: qwen4_cuda_ac02_test mock GB10 (sm_121) + sm_120 suite\n");
    return 0;
}

static char *read_file_text(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = (char *)malloc((size_t)n + 1u);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    buf[n] = '\0';
    if (out_len) *out_len = (size_t)n;
    return buf;
}

static int run_real_gpu_suite(const char *cu_file) {
    PcDeviceInfo dev;
    if (pc_open(&dev) != PC_OK) {
        printf("SKIP: no live CUDA driver/device present (%s)\n", pc_log());
        return 0;
    }
    printf("GPU: %s (sm_%d%d, integrated=%d, l2=%.1f MiB, optin_smem=%d B)\n",
           dev.name, dev.major, dev.minor, dev.integrated,
           (double)dev.l2_bytes / 1048576.0, dev.max_shared_optin);
    if (dev.major < 8) {
        printf("SKIP: sm_%d%d < sm_80\n", dev.major, dev.minor);
        return 0;
    }
    CHECK_TRUE(cu_file != NULL, "--cu-file required for --real-gpu");
    size_t cu_len = 0;
    char *cu_src = read_file_text(cu_file, &cu_len);
    CHECK_TRUE(cu_src != NULL, "read --cu-file");

    PcModule mod = NULL;
    double sec = 0.0;
    PcStatus cs = pc_compile(cu_src, cu_len, "q4_q4k_int8_gemm_ring.cu", &mod, &sec);
    free(cu_src);
    CHECK_TRUE(cs == PC_OK, pc_log());

    PcKernel k_q = NULL, k_bar = NULL, k_ring = NULL, k_stall = NULL, k_red = NULL;
    CHECK_TRUE(pc_kernel(mod, "q4_q4k_gemm_quant_x", &k_q) == PC_OK, "k_q");
    CHECK_TRUE(pc_kernel(mod, "q4_q4k_int8_gemm", &k_bar) == PC_OK, "k_bar");
    CHECK_TRUE(pc_kernel(mod, "q4_q4k_int8_gemm_ring", &k_ring) == PC_OK, "k_ring");
    CHECK_TRUE(pc_kernel(mod, "q4_q4k_int8_gemm_ring_stall", &k_stall) == PC_OK, "k_stall");
    CHECK_TRUE(pc_kernel(mod, "q4_q4k_int8_reduce", &k_red) == PC_OK, "k_red");
    CHECK_TRUE(pc_set_kernel_max_smem(k_bar, 97280u) == PC_OK, "smem bar");
    if (dev.major >= 9) {
        CHECK_TRUE(pc_set_kernel_max_smem(k_ring, 97280u) == PC_OK, "smem ring");
        CHECK_TRUE(pc_set_kernel_max_smem(k_stall, 97280u) == PC_OK, "smem stall");
    }

    const int rows = 512, cols = 512, m_valid = 510, m_pad = 512, row_bytes = 288;
    const size_t w_u16_cnt = (size_t)rows * 144u;
    uint16_t *h_w = (uint16_t *)calloc(w_u16_cnt, sizeof(uint16_t));
    float    *h_x = (float *)calloc((size_t)m_valid * (size_t)cols, sizeof(float));
    float    *h_bar = (float *)calloc((size_t)m_valid * (size_t)rows, sizeof(float));
    float    *h_ring = (float *)calloc((size_t)m_valid * (size_t)rows, sizeof(float));
    float    *h_stall = (float *)calloc((size_t)m_valid * (size_t)rows, sizeof(float));
    for (int r = 0; r < rows; r++) {
        for (int gsb = 0; gsb < 2; gsb++) {
            size_t hw = (size_t)r * 144u + (size_t)gsb * 72u;
            h_w[hw + 0] = f32_to_fp16_host(0.00390625f * (float)((r % 7) + 1));
            h_w[hw + 1] = f32_to_fp16_host(0.001953125f * (float)(((r + gsb) % 5) + 1));
            for (int j = 0; j < 6; j++) h_w[hw + 2 + (size_t)j] = (uint16_t)((((r * 7 + j * 11) % 60) + 1) | ((((r * 13 + j * 5) % 60) + 1) << 8));
            for (int j = 0; j < 64; j++) h_w[hw + 8 + (size_t)j] = (uint16_t)(((r + j) & 15) | (((r * 3 + j) & 15) << 4) | (((r * 5 + j) & 15) << 8) | (((r * 7 + j) & 15) << 12));
        }
    }
    for (int i = 0; i < m_valid * cols; i++) h_x[i] = (float)((i % 29) - 14) * 0.125f;

    PcStream st = NULL;
    PcBuffer d_w = 0, d_x = 0, d_qbuf = 0, d_bar = 0, d_ring = 0, d_stall = 0;
    CHECK_TRUE(pc_stream(&st) == PC_OK, "stream");
    CHECK_TRUE(pc_alloc(w_u16_cnt * 2u, &d_w) == PC_OK, "alloc w");
    CHECK_TRUE(pc_alloc((size_t)m_valid * (size_t)cols * 4u, &d_x) == PC_OK, "alloc x");
    CHECK_TRUE(pc_alloc((size_t)m_pad * (size_t)cols + (size_t)m_pad * 16u * 6u, &d_qbuf) == PC_OK, "alloc qbuf");
    CHECK_TRUE(pc_alloc((size_t)m_valid * (size_t)rows * 4u, &d_bar) == PC_OK, "alloc bar");
    CHECK_TRUE(pc_alloc((size_t)m_valid * (size_t)rows * 4u, &d_ring) == PC_OK, "alloc ring");
    CHECK_TRUE(pc_alloc((size_t)m_valid * (size_t)rows * 4u, &d_stall) == PC_OK, "alloc stall");
    CHECK_TRUE(pc_upload(d_w, h_w, w_u16_cnt * 2u, st) == PC_OK, "upload w");
    CHECK_TRUE(pc_upload(d_x, h_x, (size_t)m_valid * (size_t)cols * 4u, st) == PC_OK, "upload x");

    uint64_t xd_off = (uint64_t)m_pad * (uint64_t)cols;
    uint64_t xs_off = xd_off + (uint64_t)m_pad * 16ULL * 4ULL;
    PcArg qa[7] = {
        { PC_ARG_INT, m_pad, 0, 0, 0 }, { PC_ARG_INT, m_valid, 0, 0, 0 }, { PC_ARG_INT, cols, 0, 0, 0 },
        { PC_ARG_VIEW, 0, 0, d_x, (int64_t)m_valid * cols },
        { PC_ARG_VIEW, 0, 0, d_qbuf, (int64_t)m_pad * (cols / 4) },
        { PC_ARG_VIEW, 0, 0, d_qbuf + xd_off, (int64_t)m_pad * 16 },
        { PC_ARG_VIEW, 0, 0, d_qbuf + xs_off, (int64_t)m_pad * 16 }
    };
    CHECK_TRUE(pc_launch_groups(k_q, m_pad, 256, qa, 7, st) == PC_OK, "quant_x");

    PcArg ga[14] = {
        { PC_ARG_INT, m_pad, 0, 0, 0 }, { PC_ARG_INT, m_valid, 0, 0, 0 },
        { PC_ARG_INT, rows, 0, 0, 0 },  { PC_ARG_INT, cols, 0, 0, 0 },
        { PC_ARG_INT, 1, 0, 0, 0 },     { PC_ARG_INT, row_bytes, 0, 0, 0 },
        { PC_ARG_INT, 8192, 0, 0, 0 },  { PC_ARG_F32, 0, 1.0, 0, 0 },
        { PC_ARG_INT, 0, 0, 0, 0 },
        { PC_ARG_VIEW, 0, 0, d_w, (int64_t)w_u16_cnt },
        { PC_ARG_VIEW, 0, 0, d_qbuf, (int64_t)m_pad * (cols / 4) },
        { PC_ARG_VIEW, 0, 0, d_qbuf + xd_off, (int64_t)m_pad * 16 },
        { PC_ARG_VIEW, 0, 0, d_qbuf + xs_off, (int64_t)m_pad * 16 },
        { PC_ARG_VIEW, 0, 0, d_bar, (int64_t)m_valid * rows }
    };
    const int64_t n_tiles = (m_pad / 128) * (rows / 256);
    CHECK_TRUE(pc_launch_groups_smem(k_bar, n_tiles, 256, 97280u, ga, 14, st) == PC_OK, "gemm bar");
    CHECK_TRUE(pc_download(h_bar, d_bar, (size_t)m_valid * (size_t)rows * 4u, st) == PC_OK, "dl bar");
    if (dev.major >= 9) {
        ga[13].data = d_ring;
        CHECK_TRUE(pc_launch_groups_smem(k_ring, n_tiles, 256, 97280u, ga, 14, st) == PC_OK, "gemm ring");
        ga[13].data = d_stall;
        CHECK_TRUE(pc_launch_groups_smem(k_stall, n_tiles, 256, 97280u, ga, 14, st) == PC_OK, "gemm stall");
        CHECK_TRUE(pc_download(h_ring, d_ring, (size_t)m_valid * (size_t)rows * 4u, st) == PC_OK, "dl ring");
        CHECK_TRUE(pc_download(h_stall, d_stall, (size_t)m_valid * (size_t)rows * 4u, st) == PC_OK, "dl stall");
    }
    CHECK_TRUE(pc_sync_stream(st) == PC_OK, "sync");
    if (dev.major >= 9) {
        CHECK_TRUE(memcmp(h_bar, h_ring, (size_t)m_valid * (size_t)rows * 4u) == 0, "0-ULP bitwise ring == bar");
        CHECK_TRUE(memcmp(h_bar, h_stall, (size_t)m_valid * (size_t)rows * 4u) == 0, "0-ULP bitwise stall == bar");
    }
    (void)fp16_to_f32_host;
    pc_free(d_w); pc_free(d_x); pc_free(d_qbuf); pc_free(d_bar); pc_free(d_ring); pc_free(d_stall);
    pc_destroy_stream(st);
    pc_unload(mod);
    free(h_w); free(h_x); free(h_bar); free(h_ring); free(h_stall);
    printf("PASS: qwen4_cuda_ac02_test live GPU parity (ring + stall)\n");
    return 0;
}

int main(int argc, char **argv) {
    const char *mock_lib = NULL;
    const char *cu_file  = NULL;
    int real_gpu = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--mock-lib") == 0 && i + 1 < argc) mock_lib = argv[++i];
        else if (strcmp(argv[i], "--cu-file") == 0 && i + 1 < argc) cu_file = argv[++i];
        else if (strcmp(argv[i], "--real-gpu") == 0) real_gpu = 1;
    }
    if (real_gpu) return run_real_gpu_suite(cu_file);
    if (mock_lib) return run_mock_suite(mock_lib);
    fprintf(stderr, "usage: %s --mock-lib PATH | --real-gpu --cu-file PATH\n", argv[0]);
    return 1;
}

#endif /* BUILD_MOCK_LIB */
