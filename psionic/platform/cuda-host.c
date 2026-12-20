/* Device effects for Coax-generated CUDA kernels (see cuda-host.h).
   The driver API and NVRTC are reached through dlopen (LoadLibraryA on
   Windows); their few types are declared here, so no CUDA header or toolkit
   is needed to build, and one source serves Linux and Windows. */
#define _GNU_SOURCE
#include "cuda-host.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
/* The driver API is __stdcall on Windows; on x86_64 that is the one ABI. */
/* For a full path, LOAD_WITH_ALTERED_SEARCH_PATH looks for the DLL's own
   dependencies (nvrtc-builtins64_*.dll) in its folder; a bare name loads as usual. */
static void *pc_lib_open(const char *path) {
    int full = strchr(path, '\\') || strchr(path, '/');
    return (void *)LoadLibraryExA(path, NULL, full ? LOAD_WITH_ALTERED_SEARCH_PATH : 0);
}
static void *pc_lib_symbol(void *lib, const char *name) { return (void *)(uintptr_t)GetProcAddress((HMODULE)lib, name); }
static void pc_lib_close(void *lib) { if (lib) FreeLibrary((HMODULE)lib); }
static double pc_now(void) {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#elif defined(__APPLE__)
#include <malloc/malloc.h>
#include <sys/sysctl.h>
#endif
static void *pc_lib_open(const char *path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); }
static void *pc_lib_symbol(void *lib, const char *name) { return dlsym(lib, name); }
static void pc_lib_close(void *lib) { if (lib) dlclose(lib); }
static double pc_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
#endif

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
/* Legacy driver entry points below use CUDA_KERNEL_NODE_PARAMS_v1. */
typedef struct {
    PcKernel func;
    unsigned gridDimX,gridDimY,gridDimZ,blockDimX,blockDimY,blockDimZ,sharedMemBytes;
    void **kernelParams, **extra;
} PcNodeParams;
typedef struct {void *graph,*exec;void **nodes;size_t count,capacity;} PcProgramData;
typedef struct {int64_t i;uint32_t u;float f;double d;struct {PcBuffer data;int64_t count;} v;} PcSlot;
typedef struct { PcKernel func; char name[64]; } PcKNameEntry;
typedef struct {
    const char *name;
    int64_t items;
    int block;
    PcEvent ev_start;
    PcEvent ev_stop;
    int gt_slot_start;
    int gt_slot_stop;
    int used_gt;
} PcProfRec;

typedef struct {
    void   *base_ptr;
    size_t  num_bytes;
    float   hitRatio;
    int     hitProp;
    int     missProp;
} PcAccessPolicyWindow;
typedef union {
    PcAccessPolicyWindow accessPolicyWindow;
    int                  programmaticStreamSerializationAllowed;
    char                 pad[64];
} PcAttrValue;
typedef struct {
    int         id;
    char        pad[4];
    PcAttrValue value;
} PcLaunchAttribute;
typedef struct {
    unsigned           gridDimX, gridDimY, gridDimZ;
    unsigned           blockDimX, blockDimY, blockDimZ;
    unsigned           sharedMemBytes;
    PcStream           hStream;
    PcLaunchAttribute *attrs;
    unsigned           numAttrs;
} PcLaunchConfig;

static struct {
    void *cuda, *nvrtc;
    CUcontext context;
    CUdevice device;
    int major, minor, sms, coop_launch, integrated, max_shared_optin, driver_version, ready;
    int last_compiled_arch;
    int pdl_enabled;
    char log[16384];
    int prof_mode;
    int prof_target_step;
    int prof_seq;
    int prof_count;
    int prof_cap;
    int prof_unprofiled_launches;
    int in_capture;
    PcProfRec *prof_recs;
    PcBuffer prof_gt_dev;
    uint64_t *prof_gt_host;
    int prof_gt_cap;
    PcModule gt_mod;
    PcKernel gt_kernel;
    int ptx_jit_fallbacks;
    int native_cubin_loads;
    PcKNameEntry knames[512];
    int n_knames;
    CUresult (*cuInit)(unsigned);
    CUresult (*cuDriverGetVersion)(int *);
    CUresult (*cuDeviceGetCount)(int *);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDeviceGetName)(char *, int, CUdevice);
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice);
    CUresult (*cuDevicePrimaryCtxReset)(CUdevice);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuCtxSynchronize)(void);
    CUresult (*cuMemGetInfo)(size_t *, size_t *);
    CUresult (*cuModuleLoadDataEx)(PcModule *, const void *, unsigned, void *, void **);
    CUresult (*cuModuleUnload)(PcModule);
    CUresult (*cuModuleGetFunction)(PcKernel *, PcModule, const char *);
    CUresult (*cuLinkCreate)(unsigned, void *, void **, void **);
    CUresult (*cuLinkAddData)(void *, int, void *, size_t, const char *, unsigned, void *, void **);
    CUresult (*cuLinkComplete)(void *, void **, size_t *);
    CUresult (*cuLinkDestroy)(void *);
    CUresult (*cuMemAlloc)(PcBuffer *, size_t);
    CUresult (*cuMemFree)(PcBuffer);
    CUresult (*cuMemAllocHost)(void **, size_t);
    CUresult (*cuMemFreeHost)(void *);
    CUresult (*cuMemcpyHtoDAsync)(PcBuffer, const void *, size_t, PcStream);
    CUresult (*cuMemcpyDtoHAsync)(void *, PcBuffer, size_t, PcStream);
    CUresult (*cuMemcpyDtoDAsync)(PcBuffer, PcBuffer, size_t, PcStream);
    CUresult (*cuMemsetD32Async)(PcBuffer, unsigned, size_t, PcStream);
    CUresult (*cuStreamCreate)(PcStream *, unsigned);
    CUresult (*cuStreamSynchronize)(PcStream);
    CUresult (*cuStreamDestroy)(PcStream);
    CUresult (*cuStreamBeginCapture)(PcStream, int);
    CUresult (*cuStreamEndCapture)(PcStream, void **);
    CUresult (*cuGraphInstantiate)(void **, void *, unsigned long long);
    CUresult (*cuGraphCreate)(void **, unsigned);
    CUresult (*cuGraphAddKernelNode)(void **,void *,const void *const *,size_t,const PcNodeParams *);
    CUresult (*cuGraphExecKernelNodeSetParams)(void *,void *,const PcNodeParams *);
    CUresult (*cuGraphLaunch)(void *, PcStream);
    CUresult (*cuGraphDestroy)(void *);
    CUresult (*cuGraphExecDestroy)(void *);
    CUresult (*cuGraphGetNodes)(void *, void **, size_t *);
    CUresult (*cuDeviceGetDefaultMemPool)(void **, CUdevice);
    CUresult (*cuMemPoolTrimTo)(void *, size_t);
    CUresult (*cuDeviceGraphMemTrim)(CUdevice);
    CUresult (*cuStreamWaitEvent)(PcStream, PcEvent, unsigned);
    CUresult (*cuEventCreate)(PcEvent *, unsigned);
    CUresult (*cuEventDestroy)(PcEvent);
    CUresult (*cuEventRecord)(PcEvent, PcStream);
    CUresult (*cuEventSynchronize)(PcEvent);
    CUresult (*cuEventElapsedTime)(float *, PcEvent, PcEvent);
    CUresult (*cuLaunchKernel)(PcKernel, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, PcStream, void **, void **);
    CUresult (*cuLaunchKernelEx)(const PcLaunchConfig *, PcKernel, void **, void **);
    CUresult (*cuFuncSetAttribute)(PcKernel, int, int);
    CUresult (*cuStreamSetAttribute)(PcStream, int, const PcAttrValue *);
    void     *cuGraphConditionalHandleCreate_fn;
    CUresult (*cuLaunchCooperativeKernel)(PcKernel, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, PcStream, void **);
    CUresult (*cuOccupancyMaxActiveBlocksPerMultiprocessor)(int *, PcKernel, int, size_t);
    CUresult (*cuCtxSetLimit)(int, size_t);
    CUresult (*cuGetErrorString)(CUresult, const char **);
    int (*nvrtcCreateProgram)(void **, const char *, const char *, int, const char *const *, const char *const *);
    int (*nvrtcCompileProgram)(void *, int, const char *const *);
    int (*nvrtcGetPTXSize)(void *, size_t *);
    int (*nvrtcGetPTX)(void *, char *);
    int (*nvrtcGetProgramLogSize)(void *, size_t *);
    int (*nvrtcGetProgramLog)(void *, char *);
    int (*nvrtcDestroyProgram)(void **);
    int (*nvrtcVersion)(int *, int *);
} g;

static void note(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g.log, sizeof g.log, fmt, ap);
    va_end(ap);
}
const char *pc_log(void) { return g.log; }

static PcStatus check(CUresult r, const char *what) {
    if (r == 0) return PC_OK;
    const char *text = "unknown";
    if (g.cuGetErrorString) g.cuGetErrorString(r, &text);
    note("%s failed: CUDA error %d (%s)", what, r, text ? text : "unknown");
    return PC_DRIVER;
}

#define LOAD(lib, sym, name)                                         \
    do {                                                             \
        *(void **)&g.sym = pc_lib_symbol(lib, name);                        \
        if (!g.sym) { note("missing symbol %s", name); return 0; }   \
    } while (0)

static int load_cuda(void) {
#ifdef _WIN32
    const char *wanted = "nvcuda.dll";
    const char *paths[] = {"nvcuda.dll"};
#else
    const char *wanted = "libcuda.so.1";
    const char *paths[] = {"libcuda.so.1", "/run/opengl-driver/lib/libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"};
#endif
    const char *override = getenv("PSIONIC_LIBCUDA");
    if (override && *override) {
        g.cuda = pc_lib_open(override);
        if (!g.cuda) { note("no CUDA driver library (%s)", override); return 0; }
    } else {
        for (size_t i = 0; i < sizeof paths / sizeof *paths && !g.cuda; i++)
            if (paths[i] && *paths[i]) g.cuda = pc_lib_open(paths[i]);
        if (!g.cuda) { note("no CUDA driver library (%s)", wanted); return 0; }
    }
    LOAD(g.cuda, cuInit, "cuInit");
    LOAD(g.cuda, cuDriverGetVersion, "cuDriverGetVersion");
    LOAD(g.cuda, cuDeviceGetCount, "cuDeviceGetCount");
    LOAD(g.cuda, cuDeviceGet, "cuDeviceGet");
    LOAD(g.cuda, cuDeviceGetName, "cuDeviceGetName");
    LOAD(g.cuda, cuDeviceGetAttribute, "cuDeviceGetAttribute");
    LOAD(g.cuda, cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    *(void **)&g.cuDevicePrimaryCtxRelease = pc_lib_symbol(g.cuda, "cuDevicePrimaryCtxRelease_v2");
    if (!g.cuDevicePrimaryCtxRelease) *(void **)&g.cuDevicePrimaryCtxRelease = pc_lib_symbol(g.cuda, "cuDevicePrimaryCtxRelease");
    *(void **)&g.cuDevicePrimaryCtxReset = pc_lib_symbol(g.cuda, "cuDevicePrimaryCtxReset_v2");
    if (!g.cuDevicePrimaryCtxReset) *(void **)&g.cuDevicePrimaryCtxReset = pc_lib_symbol(g.cuda, "cuDevicePrimaryCtxReset");
    LOAD(g.cuda, cuCtxSetCurrent, "cuCtxSetCurrent");
    LOAD(g.cuda, cuCtxSynchronize, "cuCtxSynchronize");
    LOAD(g.cuda, cuMemGetInfo, "cuMemGetInfo_v2");
    LOAD(g.cuda, cuModuleLoadDataEx, "cuModuleLoadDataEx");
    LOAD(g.cuda, cuModuleUnload, "cuModuleUnload");
    LOAD(g.cuda, cuModuleGetFunction, "cuModuleGetFunction");
    LOAD(g.cuda, cuMemAlloc, "cuMemAlloc_v2");
    LOAD(g.cuda, cuMemFree, "cuMemFree_v2");
    LOAD(g.cuda, cuMemAllocHost, "cuMemAllocHost_v2");
    LOAD(g.cuda, cuMemFreeHost, "cuMemFreeHost");
    LOAD(g.cuda, cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2");
    LOAD(g.cuda, cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2");
    LOAD(g.cuda, cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2");
    LOAD(g.cuda, cuMemsetD32Async, "cuMemsetD32Async");
    LOAD(g.cuda, cuStreamCreate, "cuStreamCreate");
    LOAD(g.cuda, cuStreamSynchronize, "cuStreamSynchronize");
    LOAD(g.cuda, cuStreamDestroy, "cuStreamDestroy_v2");
    LOAD(g.cuda, cuStreamBeginCapture, "cuStreamBeginCapture_v2");
    LOAD(g.cuda, cuStreamEndCapture, "cuStreamEndCapture");
    LOAD(g.cuda, cuGraphInstantiate, "cuGraphInstantiateWithFlags");
    LOAD(g.cuda, cuGraphCreate, "cuGraphCreate");
    LOAD(g.cuda, cuGraphAddKernelNode, "cuGraphAddKernelNode");
    LOAD(g.cuda, cuGraphExecKernelNodeSetParams, "cuGraphExecKernelNodeSetParams");
    LOAD(g.cuda, cuGraphLaunch, "cuGraphLaunch");
    LOAD(g.cuda, cuGraphDestroy, "cuGraphDestroy");
    LOAD(g.cuda, cuGraphExecDestroy, "cuGraphExecDestroy");
    LOAD(g.cuda, cuEventDestroy, "cuEventDestroy_v2");
    LOAD(g.cuda, cuStreamWaitEvent, "cuStreamWaitEvent");
    LOAD(g.cuda, cuEventCreate, "cuEventCreate");
    LOAD(g.cuda, cuEventRecord, "cuEventRecord");
    *(void **)&g.cuEventSynchronize = pc_lib_symbol(g.cuda, "cuEventSynchronize");
    LOAD(g.cuda, cuEventElapsedTime, "cuEventElapsedTime_v2");
    LOAD(g.cuda, cuLaunchKernel, "cuLaunchKernel");
    LOAD(g.cuda, cuGetErrorString, "cuGetErrorString");
    *(void **)&g.cuLinkCreate   = pc_lib_symbol(g.cuda, "cuLinkCreate_v2");
    if (!g.cuLinkCreate) *(void **)&g.cuLinkCreate = pc_lib_symbol(g.cuda, "cuLinkCreate");
    *(void **)&g.cuLinkAddData  = pc_lib_symbol(g.cuda, "cuLinkAddData_v2");
    if (!g.cuLinkAddData) *(void **)&g.cuLinkAddData = pc_lib_symbol(g.cuda, "cuLinkAddData");
    *(void **)&g.cuLinkComplete = pc_lib_symbol(g.cuda, "cuLinkComplete");
    *(void **)&g.cuLinkDestroy  = pc_lib_symbol(g.cuda, "cuLinkDestroy");
    *(void **)&g.cuLaunchCooperativeKernel = pc_lib_symbol(g.cuda, "cuLaunchCooperativeKernel");
    *(void **)&g.cuOccupancyMaxActiveBlocksPerMultiprocessor = pc_lib_symbol(g.cuda, "cuOccupancyMaxActiveBlocksPerMultiprocessor");
    *(void **)&g.cuCtxSetLimit = pc_lib_symbol(g.cuda, "cuCtxSetLimit");
    *(void **)&g.cuLaunchKernelEx = pc_lib_symbol(g.cuda, "cuLaunchKernelEx");
    *(void **)&g.cuFuncSetAttribute = pc_lib_symbol(g.cuda, "cuFuncSetAttribute");
    *(void **)&g.cuStreamSetAttribute = pc_lib_symbol(g.cuda, "cuStreamSetAttribute");
    g.cuGraphConditionalHandleCreate_fn = pc_lib_symbol(g.cuda, "cuGraphConditionalHandleCreate");
    if (!g.cuGraphConditionalHandleCreate_fn) {
        g.cuGraphConditionalHandleCreate_fn = pc_lib_symbol(g.cuda, "cuGraphConditionalHandleCreate_v2");
    }
    *(void **)&g.cuGraphGetNodes = pc_lib_symbol(g.cuda, "cuGraphGetNodes");
    *(void **)&g.cuDeviceGetDefaultMemPool = pc_lib_symbol(g.cuda, "cuDeviceGetDefaultMemPool");
    *(void **)&g.cuMemPoolTrimTo = pc_lib_symbol(g.cuda, "cuMemPoolTrimTo");
    *(void **)&g.cuDeviceGraphMemTrim = pc_lib_symbol(g.cuda, "cuDeviceGraphMemTrim");
    return 1;
}

static int load_nvrtc(void) {
    if (g.nvrtc) return 1;
    const char *override = getenv("PSIONIC_NVRTC");
    if (override && *override) {
        g.nvrtc = pc_lib_open(override);
        if (!g.nvrtc) { note("no NVRTC library (%s)", override); return 0; }
    } else {
        char home[4096] = "", cuda_home[4096] = "", cuda_path[4096] = "", cuda_path12[4096] = "";
#ifdef _WIN32
        /* CUDA 13 and 12 name the NVRTC DLL by major version; CUDA_PATH is the
           toolkit's install directory when one is installed. Both bin\x64 and
           bin are tried, for toolkits that keep the DLLs in either place. */
        char cuda_path_x64[4096] = "", cuda_path12_x64[4096] = "";
        const char *c = getenv("CUDA_PATH");
        if (c) {
            snprintf(cuda_path_x64, sizeof cuda_path_x64, "%s\\bin\\x64\\nvrtc64_130_0.dll", c);
            snprintf(cuda_path, sizeof cuda_path, "%s\\bin\\nvrtc64_130_0.dll", c);
            snprintf(cuda_path12_x64, sizeof cuda_path12_x64, "%s\\bin\\x64\\nvrtc64_120_0.dll", c);
            snprintf(cuda_path12, sizeof cuda_path12, "%s\\bin\\nvrtc64_120_0.dll", c);
        }
        const char *paths[] = {cuda_path_x64, cuda_path, cuda_path12_x64, cuda_path12, cuda_home, home, "nvrtc64_130_0.dll", "nvrtc64_120_0.dll"};
#else
        const char *h = getenv("HOME"), *c = getenv("CUDA_HOME");
        if (h) snprintf(home, sizeof home, "%s/cuda-13.2/lib/libnvrtc.so.13", h);
        if (c) snprintf(cuda_home, sizeof cuda_home, "%s/lib/libnvrtc.so.13", c);
        const char *paths[] = {cuda_home, home, cuda_path, cuda_path12, "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"};
#endif
        for (size_t i = 0; i < sizeof paths / sizeof *paths && !g.nvrtc; i++)
            if (paths[i] && *paths[i]) g.nvrtc = pc_lib_open(paths[i]);
#ifdef _WIN32
        if (!g.nvrtc) { note("no NVRTC library: set PSIONIC_NVRTC or CUDA_PATH"); return 0; }
#else
        if (!g.nvrtc) { note("no NVRTC library: set PSIONIC_NVRTC or CUDA_HOME"); return 0; }
#endif
    }
    LOAD(g.nvrtc, nvrtcCreateProgram, "nvrtcCreateProgram");
    LOAD(g.nvrtc, nvrtcCompileProgram, "nvrtcCompileProgram");
    LOAD(g.nvrtc, nvrtcGetPTXSize, "nvrtcGetPTXSize");
    LOAD(g.nvrtc, nvrtcGetPTX, "nvrtcGetPTX");
    LOAD(g.nvrtc, nvrtcGetProgramLogSize, "nvrtcGetProgramLogSize");
    LOAD(g.nvrtc, nvrtcGetProgramLog, "nvrtcGetProgramLog");
    LOAD(g.nvrtc, nvrtcDestroyProgram, "nvrtcDestroyProgram");
    *(void **)&g.nvrtcVersion = pc_lib_symbol(g.nvrtc, "nvrtcVersion");
    return 1;
}

#ifdef _MSC_VER
static __declspec(thread) CUcontext pc_tls_ctx;
#else
static __thread CUcontext pc_tls_ctx;
#endif
static void pc_ensure_ctx(void) {
    if (g.ready && g.context && pc_tls_ctx != g.context) {
        if (g.cuCtxSetCurrent(g.context) == 0) pc_tls_ctx = g.context;
    }
}

/* ---- Confidential Computing (CC / Protected PCIe) auto-detection & pageable tracking ---- */
#ifdef _MSC_VER
static volatile long g_cc_spin = 0;
static void pc_cc_lock(void) { while (InterlockedExchange(&g_cc_spin, 1L) != 0L) Sleep(0); }
static void pc_cc_unlock(void) { InterlockedExchange(&g_cc_spin, 0L); }
#else
static volatile int g_cc_spin = 0;
static void pc_cc_lock(void) {
    while (__atomic_exchange_n(&g_cc_spin, 1, __ATOMIC_ACQUIRE) != 0) {
#ifdef _WIN32
        Sleep(0);
#else
        struct timespec ts = {0, 100000};
        nanosleep(&ts, NULL);
#endif
    }
}
static void pc_cc_unlock(void) { __atomic_store_n(&g_cc_spin, 0, __ATOMIC_RELEASE); }
#endif

static int g_cc_inited = 0;
static int g_cc_cached = 0;
static void **g_pageable_ptrs = NULL;
static size_t g_pageable_cnt  = 0;
static size_t g_pageable_cap  = 0;

static int pc_ascii_ieq(const char *a, const char *b) {
    if (!a || !b) return 0;
    while (*a && *b) {
        unsigned char ca = (unsigned char)*a++;
        unsigned char cb = (unsigned char)*b++;
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb + ('a' - 'A'));
        if (ca != cb) return 0;
    }
    return *a == '\0' && *b == '\0';
}

int pc_parse_cc_override(const char *value, int *out_enabled) {
    if (out_enabled) *out_enabled = 0;
    if (!value || *value == '\0') return 0;
    if (pc_ascii_ieq(value, "1") || pc_ascii_ieq(value, "true") ||
        pc_ascii_ieq(value, "yes") || pc_ascii_ieq(value, "y")) {
        if (out_enabled) *out_enabled = 1;
        return 1;
    }
    if (pc_ascii_ieq(value, "0") || pc_ascii_ieq(value, "false") ||
        pc_ascii_ieq(value, "no") || pc_ascii_ieq(value, "n")) {
        if (out_enabled) *out_enabled = 0;
        return 1;
    }
    return -1;
}

typedef struct {
    unsigned int version;
    unsigned int environment;
    unsigned int ccFeature;
    unsigned int devToolsMode;
    unsigned int multiGpuMode;
} PcNvmlConfComputeSettingsV1;

typedef struct {
    unsigned int environment;
    unsigned int ccFeature;
    unsigned int devToolsMode;
} PcNvmlConfComputeState;

#define PC_NVML_SUCCESS                      0
#define PC_NVML_ERROR_NOT_SUPPORTED          3
#define PC_NVML_CC_SYSTEM_FEATURE_ENABLED    1u
#define PC_NVML_CC_MULTIGPU_PROTECTED_PCIE   1u
#define PC_NVML_CC_SETTINGS_V1               ((unsigned int)(sizeof(PcNvmlConfComputeSettingsV1) | (1u << 24)))

static int pc_detect_cc_nvml(void) {
    void *lib = NULL;
    const char *override = getenv("PSIONIC_LIBNVML");
    if (override && *override) {
        lib = pc_lib_open(override);
    } else {
#ifdef _WIN32
        const char *paths[] = {"nvml.dll"};
#else
        const char *paths[] = {
            "libnvidia-ml.so.1",
            "/run/opengl-driver/lib/libnvidia-ml.so.1",
            "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
            "/usr/lib64/libnvidia-ml.so.1"
        };
#endif
        for (size_t i = 0; i < sizeof paths / sizeof *paths && !lib; i++) {
            lib = pc_lib_open(paths[i]);
        }
    }
    if (!lib) return 0;

    typedef int (*NvmlInitFn)(void);
    typedef int (*NvmlShutdownFn)(void);
    typedef int (*NvmlGetSettingsFn)(PcNvmlConfComputeSettingsV1 *);
    typedef int (*NvmlGetStateFn)(PcNvmlConfComputeState *);

    NvmlInitFn fn_init = NULL;
    NvmlShutdownFn fn_shutdown = NULL;
    NvmlGetSettingsFn fn_settings = NULL;
    NvmlGetStateFn fn_state = NULL;
    void *s_init = pc_lib_symbol(lib, "nvmlInit_v2");
    void *s_shut = pc_lib_symbol(lib, "nvmlShutdown");
    void *s_set  = pc_lib_symbol(lib, "nvmlSystemGetConfComputeSettings");
    void *s_st   = pc_lib_symbol(lib, "nvmlSystemGetConfComputeState");
    memcpy(&fn_init, &s_init, sizeof fn_init);
    memcpy(&fn_shutdown, &s_shut, sizeof fn_shutdown);
    memcpy(&fn_settings, &s_set, sizeof fn_settings);
    memcpy(&fn_state, &s_st, sizeof fn_state);

    int enabled = 0;
    if (fn_init && fn_shutdown && fn_init() == PC_NVML_SUCCESS) {
        int status = PC_NVML_ERROR_NOT_SUPPORTED;
        if (fn_settings) {
            PcNvmlConfComputeSettingsV1 settings;
            memset(&settings, 0, sizeof settings);
            settings.version = PC_NVML_CC_SETTINGS_V1;
            status = fn_settings(&settings);
            if (status == PC_NVML_SUCCESS) {
                enabled = (settings.ccFeature == PC_NVML_CC_SYSTEM_FEATURE_ENABLED ||
                           settings.multiGpuMode == PC_NVML_CC_MULTIGPU_PROTECTED_PCIE) ? 1 : 0;
            }
        }
        if (status == PC_NVML_ERROR_NOT_SUPPORTED && fn_state) {
            PcNvmlConfComputeState st;
            memset(&st, 0, sizeof st);
            status = fn_state(&st);
            if (status == PC_NVML_SUCCESS) {
                enabled = (st.ccFeature == PC_NVML_CC_SYSTEM_FEATURE_ENABLED) ? 1 : 0;
            }
        }
        (void)fn_shutdown();
    }
    pc_lib_close(lib);
    return enabled;
}

int pc_is_confidential_compute(void) {
    pc_cc_lock();
    if (!g_cc_inited) {
        int forced = 0;
        const char *env = getenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE");
        int rc = pc_parse_cc_override(env, &forced);
        if (rc == 1) {
            g_cc_cached = forced;
        } else if (rc < 0) {
            /* Invalid override: fail closed (pc_open also rejects with PC_ARGUMENT). */
            g_cc_cached = 1;
        } else {
            g_cc_cached = pc_detect_cc_nvml();
        }
        g_cc_inited = 1;
    }
    int res = g_cc_cached;
    pc_cc_unlock();
    return res;
}

void pc_cc_reset_for_test(void) {
    pc_cc_lock();
    g_cc_inited = 0;
    g_cc_cached = 0;
    pc_cc_unlock();
}

static int pc_ptx_jit_disabled(void) {
    int dis = 0;
    const char *env = getenv("CUDA_DISABLE_PTX_JIT");
    if (pc_parse_cc_override(env, &dis) == 1) return dis;
    return (env && *env && strcmp(env, "0") != 0) ? 1 : 0;
}

PcStatus pc_open(PcDeviceInfo *info) {
    {
        int forced_cc = 0;
        const char *cc_env = getenv("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE");
        if (pc_parse_cc_override(cc_env, &forced_cc) < 0) {
            note("PSIONIC_FORCE_CONFIDENTIAL_COMPUTE: \"%s\" is not a valid boolean value", cc_env ? cc_env : "");
            return PC_ARGUMENT;
        }
    }
    if (!g.ready) {
        if (!load_cuda()) return PC_ABSENT;
        if (check(g.cuInit(0), "cuInit")) return PC_ABSENT;
        int count = 0;
        if (check(g.cuDeviceGetCount(&count), "cuDeviceGetCount") || count < 1) { note("no CUDA device"); return PC_ABSENT; }
        if (check(g.cuDeviceGet(&g.device, 0), "cuDeviceGet")) return PC_DRIVER;
        if (check(g.cuDevicePrimaryCtxRetain(&g.context, g.device), "cuDevicePrimaryCtxRetain")) return PC_DRIVER;
        if (check(g.cuCtxSetCurrent(g.context), "cuCtxSetCurrent")) return PC_DRIVER;
        pc_tls_ctx = g.context;
        /* 75 and 76: compute capability major and minor. */
        if (check(g.cuDeviceGetAttribute(&g.major, PC_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g.device), "cuDeviceGetAttribute")) return PC_DRIVER;
        if (check(g.cuDeviceGetAttribute(&g.minor, PC_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g.device), "cuDeviceGetAttribute")) return PC_DRIVER;
        g.sms = 0;
        g.coop_launch = 0;
        g.integrated = 0;
        g.max_shared_optin = 0;
        g.cuDeviceGetAttribute(&g.sms, PC_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, g.device);
        g.cuDeviceGetAttribute(&g.coop_launch, PC_CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, g.device);
        g.cuDeviceGetAttribute(&g.integrated, PC_CU_DEVICE_ATTRIBUTE_INTEGRATED, g.device);
        g.cuDeviceGetAttribute(&g.max_shared_optin, PC_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_OPTIN, g.device);
        g.last_compiled_arch = g.major * 100 + g.minor * 10;
        if (g.cuCtxSetLimit) {
            int l2_b = 0, max_persist_b = 0;
            g.cuDeviceGetAttribute(&l2_b, PC_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, g.device);
            g.cuDeviceGetAttribute(&max_persist_b, 108, g.device);
            const char *l2_env = getenv("QWEN4_L2_PERSIST_MB");
            if (l2_env && atoi(l2_env) >= 0) {
                size_t req = (size_t)atoi(l2_env) * 1024ULL * 1024ULL;
                if (max_persist_b > 0 && req > (size_t)max_persist_b) req = (size_t)max_persist_b;
                (void)g.cuCtxSetLimit(6, req); /* CU_LIMIT_PERSISTING_L2_CACHE_SIZE */
            } else if (l2_b >= 48 * 1024 * 1024 && max_persist_b > 0) {
                /* Reserve up to 75% of L2 (capped at 80 MiB or max_persist_b) for L2::evict_last
                   46.25 MiB Q4_S4 dvocab + 22.4 MiB Q8S MoE routers on discrete Ada/Hopper/Blackwell
                   (skipped on 24 MiB L2 GB10 sm_121 so GEMM tile streaming retains the full L2!). */
                size_t want = ((size_t)l2_b * 3ULL) / 4ULL;
                if (want > 80ULL * 1024ULL * 1024ULL) want = 80ULL * 1024ULL * 1024ULL;
                if (want > (size_t)max_persist_b) want = (size_t)max_persist_b;
                (void)g.cuCtxSetLimit(6, want);
            }
        }
        g.driver_version = 0;
        g.cuDriverGetVersion(&g.driver_version);
        const char *penv = getenv("PC_PASS_PROF");
        g.prof_mode = (penv && penv[0] && strcmp(penv, "0") != 0) ? atoi(penv) : 0;
        const char *senv = getenv("PC_PASS_PROF_STEP");
        g.prof_target_step = (senv && senv[0]) ? atoi(senv) : 10;
        g.prof_seq = 1;
        g.ready = 1;
    } else if (check(g.cuCtxSetCurrent(g.context), "cuCtxSetCurrent")) return PC_DRIVER;
    else pc_tls_ctx = g.context;
    if (info) {
        memset(info, 0, sizeof *info);
        info->major = g.major;
        info->minor = g.minor;
        g.cuDeviceGetAttribute(&info->sms, PC_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, g.device);
        g.cuDeviceGetAttribute(&info->max_threads, PC_CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, g.device);
        g.cuDeviceGetAttribute(&info->max_shared, PC_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, g.device);
        g.cuDeviceGetAttribute(&info->l2_bytes, PC_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, g.device);
        g.cuDeviceGetAttribute(&info->mem_clock_khz, PC_CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, g.device);
        g.cuDeviceGetAttribute(&info->mem_bus_bits, PC_CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, g.device);
        info->coop_launch = (g.coop_launch && g.cuLaunchCooperativeKernel && g.cuOccupancyMaxActiveBlocksPerMultiprocessor) ? 1 : 0;
        info->integrated = g.integrated ? 1 : 0;
        info->max_shared_optin = (g.max_shared_optin > info->max_shared) ? g.max_shared_optin : info->max_shared;
        g.cuDeviceGetName(info->name, (int)sizeof info->name, g.device);
        g.cuDriverGetVersion(&info->driver_version);
        if (check(g.cuMemGetInfo(&info->free_bytes, &info->total_bytes), "cuMemGetInfo")) return PC_DRIVER;
    }
    return PC_OK;
}

PcStatus pc_memory(size_t *free_bytes, size_t *total_bytes) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return check(g.cuMemGetInfo(free_bytes, total_bytes), "cuMemGetInfo");
}

PcStatus pc_reset_context(void) {
    if (!g.ready) return PC_OK;
    pc_ensure_ctx();
    if (g.cuCtxSynchronize) (void)g.cuCtxSynchronize();
    if (g.prof_gt_dev) { (void)g.cuMemFree(g.prof_gt_dev); g.prof_gt_dev = 0; }
    free(g.prof_gt_host); g.prof_gt_host = NULL; g.prof_gt_cap = 0;
    for (int i = 0; i < g.prof_cap; i++) {
        if (g.prof_recs[i].ev_start) (void)g.cuEventDestroy(g.prof_recs[i].ev_start);
        if (g.prof_recs[i].ev_stop)  (void)g.cuEventDestroy(g.prof_recs[i].ev_stop);
    }
    free(g.prof_recs); g.prof_recs = NULL; g.prof_cap = 0; g.prof_count = 0;
    if (g.gt_mod) { (void)g.cuModuleUnload(g.gt_mod); g.gt_mod = NULL; g.gt_kernel = NULL; }
    g.ptx_jit_fallbacks = 0;
    g.native_cubin_loads = 0;
    if (g.cuDevicePrimaryCtxReset) {
        (void)g.cuDevicePrimaryCtxReset(g.device);
    } else if (g.cuDevicePrimaryCtxRelease) {
        (void)g.cuDevicePrimaryCtxRelease(g.device);
    }
    g.context = NULL;
    pc_tls_ctx = NULL;
    g.ready = 0;
    return PC_OK;
}

int pc_has_nvrtc(void) {
    return load_nvrtc();
}

/* ---- SYB-07 (`psionic#1286`): PSKCACH1 Authenticated Binary Cache & Low-RAM Compile Guard ---- */

#define PC_KC_HDR_PLAIN   104u
#define PC_KC_HDR_TOTAL   136u
#define PC_KC_BACKEND_CU  1
#define PC_KC_KIND_PTX    1
#define PC_KC_KIND_CUBIN  2
#define PC_KC_MAX_PAYLOAD (536870912ULL)
#define PC_MB_LOW_RAM_BYTES  (8589934592LL)
#define PC_MB_MAX_HOST_BYTES (17592186044416LL)

static int      pc_g_last_cache_hit = 0;
static double   pc_g_last_compile_ms = 0.0;
static int      pc_g_last_compile_workers = 1;
static unsigned pc_g_kcache_tmp_seq = 0;
static int      pc_g_cache_timeout_fallbacks = 0;
static PcSpillSummary pc_g_last_spill_summary;
#ifndef _WIN32
static pthread_mutex_t pc_compile_serial_mu = PTHREAD_MUTEX_INITIALIZER;
#endif

int pc_cache_timeout_fallbacks(void) {
#ifdef _WIN32
    pc_cc_lock();
    int v = pc_g_cache_timeout_fallbacks;
    pc_cc_unlock();
    return v;
#else
    return __atomic_load_n(&pc_g_cache_timeout_fallbacks, __ATOMIC_RELAXED);
#endif
}

void pc_get_spill_summary(PcSpillSummary *out) {
    if (!out) return;
    pc_cc_lock();
    *out = pc_g_last_spill_summary;
    pc_cc_unlock();
}

static void pc_store_spill_summary(const PcSpillSummary *s) {
    if (!s) return;
    pc_cc_lock();
    pc_g_last_spill_summary = *s;
    pc_cc_unlock();
}

int pc_last_kernel_cache_hit(void) {
    pc_cc_lock();
    int v = pc_g_last_cache_hit;
    pc_cc_unlock();
    return v;
}

double pc_last_compile_ms(void) {
    pc_cc_lock();
    double v = pc_g_last_compile_ms;
    pc_cc_unlock();
    return v;
}

int pc_last_compile_workers(void) {
    pc_cc_lock();
    int v = pc_g_last_compile_workers;
    pc_cc_unlock();
    return v;
}

static void pc_record_compile_telemetry(int hit, double compile_ms, int workers) {
    pc_cc_lock();
    pc_g_last_cache_hit = hit ? 1 : 0;
    pc_g_last_compile_ms = compile_ms >= 0.0 ? compile_ms : 0.0;
    pc_g_last_compile_workers = workers >= 1 ? workers : 1;
    pc_cc_unlock();
}

static void pc_compile_serial_enter(int workers) {
#ifndef _WIN32
    if (workers <= 1) pthread_mutex_lock(&pc_compile_serial_mu);
#else
    (void)workers;
#endif
}

static void pc_compile_serial_leave(int workers) {
#ifndef _WIN32
    if (workers <= 1) pthread_mutex_unlock(&pc_compile_serial_mu);
#else
    (void)workers;
#endif
}

static void pc_purge_compiler_arenas(void) {
#if defined(__GLIBC__)
    (void)malloc_trim(0);
#elif defined(__APPLE__)
    (void)malloc_zone_pressure_relief(NULL, 0);
#endif
}

static int64_t pc_parse_env_i64(const char *name, int64_t fallback) {
    const char *v = getenv(name);
    if (!v || !v[0]) return fallback;
    char *end = NULL;
    long long parsed = strtoll(v, &end, 10);
    return (end == v) ? fallback : (int64_t)parsed;
}

static int64_t pc_query_host_avail_ram(void) {
    const char *ov = getenv("PSIONIC_HOST_HEADROOM_BYTES");
    if (ov && ov[0]) return pc_parse_env_i64("PSIONIC_HOST_HEADROOM_BYTES", -1);
#if defined(__linux__)
    int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        char buf[1024];
        ssize_t n = read(fd, buf, sizeof buf - 1);
        close(fd);
        if (n > 0) {
            buf[n] = '\0';
            const char *p = strstr(buf, "MemAvailable:");
            if (p) {
                p += 13;
                while (*p == ' ' || *p == '\t') p++;
                long long kib = strtoll(p, NULL, 10);
                if (kib >= 0) return (int64_t)kib * 1024LL;
            }
        }
    }
#elif defined(__APPLE__)
    uint64_t mem = 0;
    size_t len = sizeof mem;
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0 && mem > 0) {
        return (int64_t)(mem / 2u);
    }
#endif
    return 16LL * 1073741824LL;
}

static int pc_kc_compute_workers(int *out_purge_arenas) {
    int64_t avail_host = pc_query_host_avail_ram();
    int64_t planned_dev = 0;
    int is_uma = g.integrated ? 1 : 0;
    const char *ov = getenv("PSIONIC_HOST_HEADROOM_BYTES");
    if ((!ov || !ov[0]) && is_uma && g.ready && g.cuMemGetInfo) {
        size_t free_b = 0, total_b = 0;
        if (g.cuMemGetInfo(&free_b, &total_b) == 0 && total_b >= free_b) {
            planned_dev = (int64_t)(total_b - free_b);
        }
    }
    int req_w = (int)pc_parse_env_i64("PSIONIC_COMPILE_WORKERS", 0);
    int base_w = (req_w <= 0) ? 4 : (req_w > 16 ? 16 : req_w);
    if (avail_host < 0 || avail_host > PC_MB_MAX_HOST_BYTES ||
        planned_dev < 0 || planned_dev > PC_MB_MAX_HOST_BYTES) {
        if (out_purge_arenas) *out_purge_arenas = 1;
        return 1;
    }
    int64_t committed = is_uma ? planned_dev : 0;
    int64_t headroom = (avail_host > committed) ? (avail_host - committed) : 0;
    if (headroom < PC_MB_LOW_RAM_BYTES) {
        if (out_purge_arenas) *out_purge_arenas = 1;
        return 1;
    }
    if (out_purge_arenas) *out_purge_arenas = (base_w == 1) ? 1 : 0;
    return base_w;
}

#define PC_KC_DEFAULT_TIMEOUT_MS 120000LL
#define PC_KC_MAX_TIMEOUT_MS     600000LL
#define PC_KC_MAX_BACKOFF_SHIFT  6
#define PC_KC_LOCK_ACQUIRED      0
#define PC_KC_LOCK_RETRY         1
#define PC_KC_LOCK_FAIL_OPEN     2
#define PC_KC_ERR_NONE           0
#define PC_KC_ERR_WOULDBLOCK     1
#define PC_KC_ERR_INTR           2
#define PC_KC_ERR_IO_OR_SPACE    3

static int64_t pc_kc_clamp_timeout_ms(int64_t requested_ms) {
    if (requested_ms <= 0) return PC_KC_DEFAULT_TIMEOUT_MS;
    if (requested_ms < PC_KC_MAX_TIMEOUT_MS) return requested_ms;
    return PC_KC_MAX_TIMEOUT_MS;
}

static int pc_kc_lock_step(int err_kind, int64_t elapsed_ms, int64_t req_timeout_ms,
                           int attempt, int64_t *out_sleep_ms) {
    if (!out_sleep_ms) return PC_KC_LOCK_FAIL_OPEN;
    *out_sleep_ms = 0;
    if (elapsed_ms < 0 || attempt < 0) return PC_KC_LOCK_FAIL_OPEN;
    if (err_kind == PC_KC_ERR_NONE) return PC_KC_LOCK_ACQUIRED;
    if (err_kind != PC_KC_ERR_WOULDBLOCK && err_kind != PC_KC_ERR_INTR) return PC_KC_LOCK_FAIL_OPEN;
    int64_t limit_ms = pc_kc_clamp_timeout_ms(req_timeout_ms);
    if (elapsed_ms >= limit_ms) return PC_KC_LOCK_FAIL_OPEN;
    if (err_kind == PC_KC_ERR_INTR) return PC_KC_LOCK_RETRY;
    int shift = attempt < PC_KC_MAX_BACKOFF_SHIFT ? attempt : PC_KC_MAX_BACKOFF_SHIFT;
    int64_t backed_ms = (int64_t)(1u << (unsigned)shift);
    int64_t rem_ms = limit_ms - elapsed_ms;
    *out_sleep_ms = backed_ms < rem_ms ? backed_ms : rem_ms;
    return PC_KC_LOCK_RETRY;
}

#ifndef _WIN32
static int pc_kc_is_io_err(int err_no) {
    return err_no == EIO || err_no == EROFS || err_no == ENOSPC ||
           err_no == EDQUOT || err_no == EACCES || err_no == EPERM;
}
#endif

static void pc_kc_record_fallback(const char *reason, int err_no, int64_t timeout_ms, const char *path) {
#ifdef _WIN32
    pc_cc_lock();
    int total = ++pc_g_cache_timeout_fallbacks;
    pc_cc_unlock();
#else
    int total = __atomic_add_fetch(&pc_g_cache_timeout_fallbacks, 1, __ATOMIC_RELAXED);
#endif
    fprintf(stderr,
            "[psionic-kcache] WARN backend=cuda event=cache_fail_open reason=%s errno=%d timeout_ms=%lld fallbacks=%d path=%s\n",
            reason ? reason : "unknown", err_no, (long long)timeout_ms, total, (path && path[0]) ? path : "-");
}

static int pc_kc_lock_manifest(const char *cache_path, int exclusive, int *out_bypass) {
    if (out_bypass) *out_bypass = 0;
#ifdef _WIN32
    (void)cache_path;
    (void)exclusive;
    return 0;
#else
    if (!cache_path || !cache_path[0]) return -1;
    const char *slash = strrchr(cache_path, '/');
    if (!slash || slash == cache_path) return -1;
    size_t dlen = (size_t)(slash - cache_path);
    char lock_path[1024];
    if (dlen + 16u >= sizeof lock_path) return -1;
    memcpy(lock_path, cache_path, dlen);
    snprintf(lock_path + dlen, sizeof lock_path - dlen, "/manifest.lock");

    int64_t req_ms = pc_parse_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0);
    int64_t limit_ms = pc_kc_clamp_timeout_ms(req_ms);
    int lfd = open(lock_path, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (lfd < 0) {
        int e = errno;
        if (pc_kc_is_io_err(e)) {
            pc_kc_record_fallback("io_error", e, limit_ms, lock_path);
            if (out_bypass) *out_bypass = 1;
        }
        return -1;
    }
    int64_t t0_ms = (int64_t)(pc_now() * 1000.0);
    int attempt = 0;
    for (;;) {
        int op = (exclusive ? LOCK_EX : LOCK_SH) | LOCK_NB;
        int rc = flock(lfd, op);
        int e = (rc == 0) ? 0 : errno;
        int kind = PC_KC_ERR_IO_OR_SPACE;
        if (rc == 0) kind = PC_KC_ERR_NONE;
        else if (e == EWOULDBLOCK || e == EAGAIN) kind = PC_KC_ERR_WOULDBLOCK;
        else if (e == EINTR) kind = PC_KC_ERR_INTR;

        int64_t elapsed_ms = (int64_t)(pc_now() * 1000.0) - t0_ms;
        if (elapsed_ms < 0) elapsed_ms = 0;
        int64_t sleep_ms = 0;
        int act = pc_kc_lock_step(kind, elapsed_ms, req_ms, attempt, &sleep_ms);
        if (act == PC_KC_LOCK_ACQUIRED) return lfd;
        if (act == PC_KC_LOCK_FAIL_OPEN) {
            close(lfd);
            pc_kc_record_fallback(kind == PC_KC_ERR_WOULDBLOCK || kind == PC_KC_ERR_INTR ? "lock_timeout" : "io_error",
                                  e, limit_ms, lock_path);
            if (out_bypass) *out_bypass = 1;
            return -1;
        }
        if (sleep_ms > 0) {
            struct timespec req;
            req.tv_sec = (time_t)(sleep_ms / 1000LL);
            req.tv_nsec = (long)((sleep_ms % 1000LL) * 1000000LL);
            (void)nanosleep(&req, NULL);
        }
        if (kind == PC_KC_ERR_WOULDBLOCK) attempt++;
    }
#endif
}

static void pc_kc_unlock_manifest(int lfd) {
#ifdef _WIN32
    (void)lfd;
#else
    if (lfd >= 0) {
        (void)flock(lfd, LOCK_UN);
        close(lfd);
    }
#endif
}

static int pc_mkdir_one(const char *dir) {
#ifdef _WIN32
    return CreateDirectoryA(dir, NULL) || GetLastError() == ERROR_ALREADY_EXISTS;
#else
    if (mkdir(dir, 0700) == 0) {
        (void)chmod(dir, 0700);
        return 1;
    }
    struct stat st;
    return (stat(dir, &st) == 0 && S_ISDIR(st.st_mode)) ? 1 : 0;
#endif
}

static int pc_kc_is_disabled(void) {
    const char *kc = getenv("PSIONIC_KERNEL_CACHE");
    if (kc && *kc) {
        if (strcmp(kc, "0") == 0 || pc_ascii_ieq(kc, "false") ||
            pc_ascii_ieq(kc, "no") || pc_ascii_ieq(kc, "off")) {
            return 1;
        }
        return 0;
    }
    const char *off = getenv("PSIONIC_NO_PTX_CACHE");
    return (off && *off && strcmp(off, "0") != 0) ? 1 : 0;
}

static int pc_cache_dir(char *dir, size_t cap) {
    if (pc_kc_is_disabled()) return 0;
    const char *override = getenv("PSIONIC_KERNEL_CACHE_DIR");
    if (!override || !*override) override = getenv("PSIONIC_PTX_CACHE");
    if (override && *override) {
        int n = snprintf(dir, cap, "%s", override);
        if (n <= 0 || (size_t)n >= cap) return 0;
#ifndef _WIN32
        for (char *p = dir + 1; *p; p++) {
            if (*p == '/') { *p = '\0'; (void)mkdir(dir, 0700); *p = '/'; }
        }
        if (!pc_mkdir_one(dir)) {
            int e = errno;
            if (pc_kc_is_io_err(e)) {
                pc_kc_record_fallback("io_error", e, pc_kc_clamp_timeout_ms(pc_parse_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0)), dir);
            }
            return 0;
        }
        return 1;
#else
        return pc_mkdir_one(dir);
#endif
    }
#ifdef _WIN32
    const char *home = getenv("USERPROFILE");
    const char sep = '\\';
    if (!home || !*home) home = getenv("LOCALAPPDATA");
    if (!home || !*home) return 0;
#else
    const char *home = getenv("HOME");
    const char sep = '/';
    if (!home || !*home) return 0;
#endif
    snprintf(dir, cap, "%s%c.openagents", home, sep); pc_mkdir_one(dir);
    snprintf(dir, cap, "%s%c.openagents%ccache", home, sep, sep); pc_mkdir_one(dir);
    int n = snprintf(dir, cap, "%s%c.openagents%ccache%cpsionic-kernels", home, sep, sep, sep);
    if (n <= 0 || (size_t)n >= cap) return 0;
    return pc_mkdir_one(dir);
}

static uint16_t pc_rd_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static uint32_t pc_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t pc_rd_u64_le(const uint8_t *p) {
    return (uint64_t)pc_rd_u32_le(p) | ((uint64_t)pc_rd_u32_le(p + 4) << 32);
}
static void pc_wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu); p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu); p[3] = (uint8_t)((v >> 24) & 0xffu);
}
static void pc_wr_u64_le(uint8_t *p, uint64_t v) {
    pc_wr_u32_le(p, (uint32_t)(v & 0xffffffffULL));
    pc_wr_u32_le(p + 4, (uint32_t)(v >> 32));
}

static uint32_t pc_rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

static void pc_sha256_block(uint32_t st[8], const uint8_t blk[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4] << 24) | ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8) | (uint32_t)blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = pc_rotr32(w[i - 15], 7) ^ pc_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = pc_rotr32(w[i - 2], 17) ^ pc_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], gv = st[6], hv = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = pc_rotr32(e, 6) ^ pc_rotr32(e, 11) ^ pc_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & gv);
        uint32_t t1 = hv + S1 + ch + k[i] + w[i];
        uint32_t S0 = pc_rotr32(a, 2) ^ pc_rotr32(a, 13) ^ pc_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        hv = gv; gv = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += gv; st[7] += hv;
}

typedef struct {
    uint32_t h[8];
    uint8_t  buf[64];
    uint64_t total;
    size_t   used;
} PcSha256Ctx;

static void pc_sha256_init(PcSha256Ctx *ctx) {
    ctx->h[0] = 0x6a09e667u; ctx->h[1] = 0xbb67ae85u; ctx->h[2] = 0x3c6ef372u; ctx->h[3] = 0xa54ff53au;
    ctx->h[4] = 0x510e527fu; ctx->h[5] = 0x9b05688cu; ctx->h[6] = 0x1f83d9abu; ctx->h[7] = 0x5be0cd19u;
    ctx->total = 0;
    ctx->used = 0;
}

static void pc_sha256_update(PcSha256Ctx *ctx, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    ctx->total += (uint64_t)len;
    if (ctx->used > 0) {
        size_t take = 64u - ctx->used;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->used, p, take);
        ctx->used += take;
        p += take;
        len -= take;
        if (ctx->used == 64u) {
            pc_sha256_block(ctx->h, ctx->buf);
            ctx->used = 0;
        }
    }
    while (len >= 64u) {
        pc_sha256_block(ctx->h, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0) {
        memcpy(ctx->buf, p, len);
        ctx->used = len;
    }
}

static void pc_sha256_final(PcSha256Ctx *ctx, uint8_t out[32]) {
    uint8_t tail[128];
    memset(tail, 0, sizeof tail);
    if (ctx->used) memcpy(tail, ctx->buf, ctx->used);
    tail[ctx->used] = 0x80u;
    size_t blocks = (ctx->used + 1u + 8u <= 64u) ? 1u : 2u;
    uint64_t bits = ctx->total * 8ULL;
    size_t len_pos = blocks * 64u - 8u;
    for (int i = 0; i < 8; i++) tail[len_pos + (size_t)i] = (uint8_t)(bits >> (56 - i * 8));
    pc_sha256_block(ctx->h, tail);
    if (blocks == 2u) pc_sha256_block(ctx->h, tail + 64u);
    for (int i = 0; i < 8; i++) {
        out[i * 4 + 0] = (uint8_t)(ctx->h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(ctx->h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(ctx->h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)ctx->h[i];
    }
}

static void pc_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
    PcSha256Ctx c;
    pc_sha256_init(&c);
    if (len > 0) pc_sha256_update(&c, data, len);
    pc_sha256_final(&c, out);
}

static void pc_hmac_sha256(const uint8_t *key, size_t key_len, const void *msg, size_t msg_len, uint8_t out[32]) {
    uint8_t k0[64], pad[64], inner[32];
    memset(k0, 0, sizeof k0);
    if (key_len > 64u) pc_sha256(key, key_len, k0);
    else if (key_len > 0) memcpy(k0, key, key_len);
    for (int i = 0; i < 64; i++) pad[i] = k0[i] ^ 0x36u;
    PcSha256Ctx c;
    pc_sha256_init(&c);
    pc_sha256_update(&c, pad, 64u);
    if (msg_len > 0) pc_sha256_update(&c, msg, msg_len);
    pc_sha256_final(&c, inner);
    for (int i = 0; i < 64; i++) pad[i] = k0[i] ^ 0x5cu;
    pc_sha256_init(&c);
    pc_sha256_update(&c, pad, 64u);
    pc_sha256_update(&c, inner, 32u);
    pc_sha256_final(&c, out);
}

static void pc_sha256_feed_lp(PcSha256Ctx *ctx, const void *data, size_t len) {
    uint8_t lp[4];
    pc_wr_u32_le(lp, (uint32_t)len);
    pc_sha256_update(ctx, lp, 4u);
    if (len > 0) pc_sha256_update(ctx, data, len);
}

static void pc_kc_derive_key(const char *compiler_id, const uint8_t src_sha[32],
                             const char *sm_arch, const char *drv_ver,
                             const char *nvrtc_ver, const char *compile_flags,
                             uint8_t out_key32[32], char out_hex64[65]) {
    uint8_t dom[23];
    memcpy(dom, "psionic.kcache.key.v1", 21u);
    dom[21] = 0;
    dom[22] = (uint8_t)PC_KC_BACKEND_CU;
    PcSha256Ctx ctx;
    pc_sha256_init(&ctx);
    pc_sha256_update(&ctx, dom, 23u);
    pc_sha256_feed_lp(&ctx, compiler_id, strlen(compiler_id));
    pc_sha256_update(&ctx, src_sha, 32u);
    pc_sha256_feed_lp(&ctx, sm_arch, strlen(sm_arch));
    pc_sha256_feed_lp(&ctx, drv_ver, strlen(drv_ver));
    pc_sha256_feed_lp(&ctx, nvrtc_ver, strlen(nvrtc_ver));
    pc_sha256_feed_lp(&ctx, compile_flags, strlen(compile_flags));
    pc_sha256_final(&ctx, out_key32);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out_hex64[i * 2]     = hex[out_key32[i] >> 4];
        out_hex64[i * 2 + 1] = hex[out_key32[i] & 15u];
    }
    out_hex64[64] = '\0';
}

static void pc_kc_header_mac(const uint8_t key32[32], const uint8_t hdr104[PC_KC_HDR_PLAIN], uint8_t out_mac32[32]) {
    uint8_t msg[22u + PC_KC_HDR_PLAIN];
    memcpy(msg, "psionic.kcache.hdr.v1", 21u);
    msg[21] = 0;
    memcpy(msg + 22u, hdr104, PC_KC_HDR_PLAIN);
    pc_hmac_sha256(key32, 32u, msg, sizeof msg, out_mac32);
}

static void pc_kc_seal_header(uint32_t kind, uint32_t arch_code, uint64_t driver_stamp, uint64_t payload_bytes,
                              const uint8_t key32[32], const uint8_t payload_sha[32],
                              uint8_t out_hdr136[PC_KC_HDR_TOTAL]) {
    memset(out_hdr136, 0, PC_KC_HDR_PLAIN);
    memcpy(out_hdr136, "PSKCACH1", 8u);
    pc_wr_u32_le(out_hdr136 + 8,  1u);
    pc_wr_u32_le(out_hdr136 + 12, (uint32_t)PC_KC_BACKEND_CU);
    pc_wr_u32_le(out_hdr136 + 16, kind);
    pc_wr_u32_le(out_hdr136 + 20, arch_code);
    pc_wr_u64_le(out_hdr136 + 24, driver_stamp);
    pc_wr_u64_le(out_hdr136 + 32, payload_bytes);
    memcpy(out_hdr136 + 40, key32, 32u);
    memcpy(out_hdr136 + 72, payload_sha, 32u);
    pc_kc_header_mac(key32, out_hdr136, out_hdr136 + PC_KC_HDR_PLAIN);
}

static int pc_kc_verify_entry(uint32_t expected_kind, uint32_t expected_arch, uint64_t expected_driver,
                              const uint8_t expected_key32[32], const uint8_t hdr136[PC_KC_HDR_TOTAL],
                              uint64_t actual_bytes, const uint8_t actual_sha[32]) {
    if ((expected_kind != PC_KC_KIND_PTX && expected_kind != PC_KC_KIND_CUBIN) ||
        expected_arch == 0 || expected_driver == 0) {
        return 0;
    }
    if (memcmp(hdr136, "PSKCACH1", 8u) != 0) return 0;
    if (pc_rd_u32_le(hdr136 + 8)  != 1u ||
        pc_rd_u32_le(hdr136 + 12) != (uint32_t)PC_KC_BACKEND_CU ||
        pc_rd_u32_le(hdr136 + 16) != expected_kind ||
        pc_rd_u32_le(hdr136 + 20) != expected_arch ||
        pc_rd_u64_le(hdr136 + 24) != expected_driver) {
        return 0;
    }
    uint64_t pbytes = pc_rd_u64_le(hdr136 + 32);
    if (pbytes == 0 || pbytes > PC_KC_MAX_PAYLOAD || pbytes != actual_bytes) return 0;
    uint8_t want_mac[32];
    pc_kc_header_mac(expected_key32, hdr136, want_mac);
    uint8_t diff = 0;
    for (int i = 0; i < 32; i++) {
        diff |= hdr136[40 + i] ^ expected_key32[i];
        diff |= hdr136[72 + i] ^ actual_sha[i];
        diff |= hdr136[104 + i] ^ want_mac[i];
    }
    return diff == 0 ? 1 : 0;
}

static uint8_t *pc_kc_read_verified(const char *path, uint32_t expected_kind, uint32_t expected_arch,
                                    uint64_t expected_driver, const uint8_t expected_key32[32],
                                    size_t *out_len, int *out_bypass) {
    if (out_len) *out_len = 0;
    if (out_bypass) *out_bypass = 0;
    int bypass = 0;
    int lfd = pc_kc_lock_manifest(path, 0, &bypass);
    if (lfd < 0) {
        if (out_bypass) *out_bypass = bypass;
        return NULL;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
#ifndef _WIN32
        if (pc_kc_is_io_err(errno)) {
            pc_kc_record_fallback("io_error", errno, pc_kc_clamp_timeout_ms(pc_parse_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0)), path);
            if (out_bypass) *out_bypass = 1;
        }
#endif
        pc_kc_unlock_manifest(lfd);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); pc_kc_unlock_manifest(lfd); return NULL; }
    long total = ftell(f);
    if (total <= (long)PC_KC_HDR_TOTAL || (uint64_t)(total - (long)PC_KC_HDR_TOTAL) > PC_KC_MAX_PAYLOAD ||
        fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        pc_kc_unlock_manifest(lfd);
        return NULL;
    }
    uint8_t hdr[PC_KC_HDR_TOTAL];
    if (fread(hdr, 1, PC_KC_HDR_TOTAL, f) != PC_KC_HDR_TOTAL) { fclose(f); pc_kc_unlock_manifest(lfd); return NULL; }
    size_t plen = (size_t)(total - (long)PC_KC_HDR_TOTAL);
    uint8_t *payload = (uint8_t *)malloc(plen + 1u);
    if (!payload) { fclose(f); pc_kc_unlock_manifest(lfd); return NULL; }
    if (fread(payload, 1, plen, f) != plen) {
#ifndef _WIN32
        if (pc_kc_is_io_err(errno)) {
            pc_kc_record_fallback("io_error", errno, pc_kc_clamp_timeout_ms(pc_parse_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0)), path);
            if (out_bypass) *out_bypass = 1;
        }
#endif
        free(payload);
        fclose(f);
        pc_kc_unlock_manifest(lfd);
        return NULL;
    }
    fclose(f);
    pc_kc_unlock_manifest(lfd);
    payload[plen] = 0;
    uint8_t psha[32];
    pc_sha256(payload, plen, psha);
    if (!pc_kc_verify_entry(expected_kind, expected_arch, expected_driver, expected_key32, hdr, (uint64_t)plen, psha)) {
        free(payload);
        return NULL;
    }
    if (out_len) *out_len = plen;
    return payload;
}

static void pc_kc_write_atomic(const char *path, uint32_t kind, uint32_t arch_code, uint64_t driver_stamp,
                               const uint8_t key32[32], const void *payload, size_t plen) {
    if (!path || !path[0] || !payload || plen == 0 || (uint64_t)plen > PC_KC_MAX_PAYLOAD) return;
    int bypass = 0;
    int lfd = pc_kc_lock_manifest(path, 1, &bypass);
    if (lfd < 0) return;

    uint8_t psha[32], hdr[PC_KC_HDR_TOTAL];
    pc_sha256((const uint8_t *)payload, plen, psha);
    pc_kc_seal_header(kind, arch_code, driver_stamp, (uint64_t)plen, key32, psha, hdr);

    char tmp[1024];
#ifdef _WIN32
    unsigned long pid = (unsigned long)GetCurrentProcessId();
    unsigned seq = (unsigned)InterlockedIncrement((volatile LONG *)&pc_g_kcache_tmp_seq);
    int n = snprintf(tmp, sizeof tmp, "%s.tmp.%lu.%u", path, pid, seq);
    if (n <= 0 || (size_t)n >= sizeof tmp) { pc_kc_unlock_manifest(lfd); return; }
    FILE *f = fopen(tmp, "wb");
    if (!f) { pc_kc_unlock_manifest(lfd); return; }
    int ok = (fwrite(hdr, 1, PC_KC_HDR_TOTAL, f) == PC_KC_HDR_TOTAL) &&
             (fwrite(payload, 1, plen, f) == plen) &&
             (fflush(f) == 0);
    if (fclose(f) != 0) ok = 0;
    if (!ok || !MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING)) remove(tmp);
    pc_kc_unlock_manifest(lfd);
#else
    int64_t limit_ms = pc_kc_clamp_timeout_ms(pc_parse_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0));
    unsigned long pid = (unsigned long)getpid();
    unsigned seq = __atomic_add_fetch(&pc_g_kcache_tmp_seq, 1u, __ATOMIC_RELAXED);
    int n = snprintf(tmp, sizeof tmp, "%s.tmp.%lu.%u", path, pid, seq);
    if (n <= 0 || (size_t)n >= sizeof tmp) { pc_kc_unlock_manifest(lfd); return; }
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) {
        if (pc_kc_is_io_err(errno)) pc_kc_record_fallback("io_error", errno, limit_ms, tmp);
        pc_kc_unlock_manifest(lfd);
        return;
    }
    int ok = 1;
    int io_err = 0;
    size_t hw = 0;
    while (hw < PC_KC_HDR_TOTAL) {
        ssize_t w = write(fd, hdr + hw, PC_KC_HDR_TOTAL - hw);
        if (w < 0) { if (errno == EINTR) continue; io_err = errno; ok = 0; break; }
        hw += (size_t)w;
    }
    const uint8_t *p = (const uint8_t *)payload;
    size_t pw = 0;
    while (ok && pw < plen) {
        ssize_t w = write(fd, p + pw, plen - pw);
        if (w < 0) { if (errno == EINTR) continue; io_err = errno; ok = 0; break; }
        pw += (size_t)w;
    }
    if (ok && fsync(fd) != 0) { io_err = errno; ok = 0; }
    if (close(fd) != 0) { if (!io_err) io_err = errno; ok = 0; }
    if (!ok || rename(tmp, path) != 0) {
        if (!io_err) io_err = errno;
        if (pc_kc_is_io_err(io_err)) pc_kc_record_fallback("io_error", io_err, limit_ms, path);
        unlink(tmp);
    }
    pc_kc_unlock_manifest(lfd);
#endif
}

/* ---- PBD-07 (`psionic#1291`): CUDA ptxas -v / CU_JIT_LOG_VERBOSE Zero-Spill Verifier ----
   Mirrors #authority psionic/lib/kernel-spill-policy.coax (KSP_POLICY_VERSION = 1). */
typedef struct {
    const char *kernel;
    int         max_bytes;
    const char *reason;
} PcSpillWaiver;

static const PcSpillWaiver pc_k_spill_waivers[] = {
    { "gl_attn_trunk_flash_m5",   80,   "glimmer M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "gl_dflash_attn_block",     48,   "glimmer M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "gl_mm_i4b_128x64",         384,  "glimmer M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "gl_mm_i4b_64x64",          336,  "glimmer M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "ink_dspark_kv_absorb",     32,   "CUDA Hopper/Blackwell MLA KV-absorb local-index ABI frame (0 spill)" },
    { "ink_flash_attn_m4",        336,  "inkling M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "ink_moe_down_iq4",         32,   "inkling router histogram/local wrapper frame (86 regs, 0 GPR spill)" },
    { "ink_moe_down_iq4s",        32,   "inkling router histogram/local wrapper frame (90 regs, 0 GPR spill)" },
    { "ink_moe_down_q4s",         32,   "inkling router histogram/local wrapper frame (95 regs, 0 GPR spill)" },
    { "ink_moe_down_q8s",         48,   "inkling router histogram/local wrapper frame (57 regs, 0 GPR spill)" },
    { "ink_moe_gu_iq4_m4",        96,   "inkling prefill/non-planar fallback kernel scratchpad bound" },
    { "ink_moe_plan_nb",          4112, "inkling router histogram/local wrapper frame (30 regs, 0 GPR spill)" },
    { "ink_proj_mma",             64,   "CUDA Hopper/Blackwell fused QKV Tensor Core ABI frame (0 spill)" },
    { "ink_q8_mma",               32,   "CUDA Hopper/Blackwell Q8_0 Tensor Core GEMM ABI frame (0 spill)" },
    { "nc_mm_bf16_64x128",        32,   "nemochonk M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4_df_ctx_kv_write",       32,   "CUDA qwen4 DFlash context KV write local ABI frame (0 GPR spill)" },
    { "q4_df_qk_norm_rope",       32,   "CUDA qwen4 DFlash QK-norm/RoPE local ABI frame (0 GPR spill)" },
    { "q4_hc_gdn_coop_1",         256,  "CUDA sm_100a cooperative GDN mega-kernel scratchpad bound" },
    { "q4_hc_moe_coop_1",         6144, "CUDA sm_100a cooperative MoE mega-kernel scratchpad bound" },
    { "q4_hc_qsa_prep_coop_1",    912,  "CUDA sm_100a cooperative QSA prep mega-kernel scratchpad bound" },
    { "q4_moe_dn_combine_iq3_xxs",16,   "CUDA sm_90a non-planar IQ3_XXS MoE fallback scratchpad bound" },
    { "q4_moe_dn_q4_dp4a",        32,   "CUDA qwen4 Q4 dp4a MoE down local ABI frame (0 GPR spill)" },
    { "q4_moe_gu_iq2_s_dp4a",     80,   "CUDA sm_86..90a non-planar IQ2_S MoE fallback scratchpad bound" },
    { "q4_moe_gu_iq2_xs_dp4a",    16,   "CUDA sm_90a non-planar IQ2_XS MoE fallback scratchpad bound" },
    { "q4_moe_gu_q4_dp4a",        32,   "CUDA qwen4 Q4 dp4a MoE gate/up local ABI frame (0 GPR spill)" },
    { "q4_moe_route_batch",       32,   "CUDA qwen4 batch router local ABI frame (0 GPR spill)" },
    { "q4_sm120_nvfp4_gemm_16",   432,  "CUDA sm_100a fallback compilation of sm_120 NVFP4 tile" },
    { "q4_sm120_nvfp4_gemm_64",   272,  "CUDA sm_100a fallback compilation of sm_120 NVFP4 tile" },
    { "q4_sm120_nvfp4_moe_dn",    944,  "CUDA sm_100a fallback compilation of sm_120 NVFP4 MoE tile" },
    { "q4_sm120_nvfp4_moe_gu",    2160, "CUDA sm_100a fallback compilation of sm_120 NVFP4 MoE tile" },
    { "q4k_df_embed_block",       448,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_embed_hc_init",        624,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_fa_multislot_mma",     240,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_gdn_conv_l2",          16,   "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_gdn_step_fused",       224,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_gdn_wy_prep64_f16_mma",128,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_gdn_wy_prep64_m5",     32,   "qwen4 M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4k_gdn_wy_prep64_mma",    112,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_gdn_wy_scan64_f16_mma",96,   "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_gdn_wy_scan64_m5",     128,  "qwen4 M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4k_gdn_wy_scan64_mma",    160,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_hc_combine_norm_gate", 288,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_hc_up_mix_m5_64",      192,  "qwen4 M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4k_hc_up_mix_q8s",        48,   "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_hc_up_mix_q8s_v2",     288,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_m5_post_moe_hc_1",     80,   "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_m5_post_pre_moe_1",    432,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_matvec_any_nb",        752,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_mm_i4b_128x64",        32,   "qwen4 M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4k_mm_i4b_64x64",         32,   "qwen4 M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4k_mm_q8s_m5_128x64",     16,   "qwen4 M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4k_mm_q8s_m5_64x64",      16,   "qwen4 M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4k_mma_fewrow",           112,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_moe_dn_q4k_nb",        256,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_moe_dn_q6k_nb",        544,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_moe_dn_q6s4_nb",       64,   "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_moe_down_16r",         912,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_moe_down_decode",      784,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_moe_gu_16r",           592,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_moe_gu_decode",        880,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_moe_gu_q4k_nb",        320,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_moe_mm_i4b_dn_128",    160,  "qwen4 M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4k_moe_mm_i4b_dn_64",     128,  "qwen4 M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4k_moe_mm_i4b_gu_128",    304,  "qwen4 M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4k_moe_mm_i4b_gu_16",     16,   "qwen4 M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4k_moe_mm_i4b_gu_64",     224,  "qwen4 M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4k_moe_mm_q8s_dn_128",    64,   "qwen4 M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4k_moe_mm_q8s_dn_64",     32,   "qwen4 M5 cooperative_tensor/simdgroup_matrix prefill tile" },
    { "q4k_proj16_bf16_v2",       288,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_proj16_q4k",           128,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_proj16_q4k_u32",       288,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_proj16_q6k",           112,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_proj16_q6k_v2",        496,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_proj16_q6s4",          32,   "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_proj32_q6s4_hc",       80,   "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_qsa_dense_f16_mma",    272,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_qsa_dense_gqa_q4",     128,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_qsa_dense_mma",        224,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_qsa_score_blocks",     48,   "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_qsa_score_blocks_mma", 16,   "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_qsa_sparse8_mask_mma", 240,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_qsa_sparse8_mma",      160,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_qsa_sparse_mma",       128,  "qwen4 prefill/non-planar fallback kernel scratchpad bound" },
    { "q4k_router_top8_bf16_nb",  48,   "qwen4 prefill/non-planar fallback kernel scratchpad bound" }
};

static int pc_env_truthy(const char *name) {
    const char *v = getenv(name);
    if (!v || !v[0]) return 0;
    return (strcmp(v, "1") == 0 || pc_ascii_ieq(v, "true") ||
            pc_ascii_ieq(v, "yes") || pc_ascii_ieq(v, "on")) ? 1 : 0;
}

static int pc_strict_spill_gate_enabled(void) {
    return pc_env_truthy("PSIONIC_STRICT_SPILL_GATE") || pc_env_truthy("PSIONIC_ASSERT_ZERO_SPILL");
}

static int pc_spill_audit_enabled(void) {
    return pc_strict_spill_gate_enabled() || (getenv("PC_VERBOSE") != NULL);
}

static int pc_ksp_lookup_waiver(const char *kname, size_t klen) {
    size_t n = sizeof(pc_k_spill_waivers) / sizeof(pc_k_spill_waivers[0]);
    for (size_t i = 0; i < n; i++) {
        const char *w = pc_k_spill_waivers[i].kernel;
        if (pc_k_spill_waivers[i].reason && pc_k_spill_waivers[i].reason[0] &&
            pc_k_spill_waivers[i].max_bytes > 0 &&
            strlen(w) == klen && memcmp(w, kname, klen) == 0) {
            return pc_k_spill_waivers[i].max_bytes;
        }
    }
    return 0;
}

static int pc_is_ident_char(unsigned char b) {
    return (b >= '0' && b <= '9') || (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || b == '_';
}

static int pc_sat_add_i32(int a, int b) {
    uint64_t ua = a > 0 ? (uint64_t)a : 0ULL;
    uint64_t ub = b > 0 ? (uint64_t)b : 0ULL;
    uint64_t s = ua + ub;
    return s > 0x7fffffffULL ? 0x7fffffff : (int)s;
}

static int pc_sum_uint_before(const char *line, size_t len, const char *suffix) {
    size_t slen = strlen(suffix);
    if (len <= slen) return 0;
    int sum = 0;
    for (size_t i = 1; i + slen <= len; i++) {
        if (memcmp(line + i, suffix, slen) == 0) {
            size_t start = i;
            while (start > 0 && line[start - 1] >= '0' && line[start - 1] <= '9') start--;
            int b_ok = (start == 0) || !pc_is_ident_char((unsigned char)line[start - 1]);
            if (i > start && b_ok) {
                uint64_t v = 0ULL;
                for (size_t k = start; k < i; k++) {
                    v = v * 10ULL + (uint64_t)(unsigned char)(line[k] - '0');
                    if (v > 0x7fffffffULL) v = 0x7fffffffULL;
                }
                sum = pc_sat_add_i32(sum, (int)v);
            }
        }
    }
    return sum;
}

static void pc_flush_ptxas_entry(const char *kname, size_t klen, int regs, int smem, int cmem,
                                 int stack_b, int stores_b, int loads_b, PcSpillSummary *sum) {
    sum->total_kernels++;
    if (regs > sum->max_regs) sum->max_regs = regs;
    if (smem > sum->max_smem_bytes) sum->max_smem_bytes = smem;
    if (cmem > sum->max_cmem_bytes) sum->max_cmem_bytes = cmem;
    sum->total_spill_stores_bytes = pc_sat_add_i32(sum->total_spill_stores_bytes, stores_b);
    sum->total_spill_loads_bytes  = pc_sat_add_i32(sum->total_spill_loads_bytes,  loads_b);
    sum->total_stack_frame_bytes  = pc_sat_add_i32(sum->total_stack_frame_bytes,  stack_b);

    int eff = stores_b > loads_b ? stores_b : loads_b;
    if (stack_b > eff) eff = stack_b;
    if (eff > 0) {
        sum->spilling_kernels++;
        int wmax = pc_ksp_lookup_waiver(kname, klen);
        if (wmax > 0 && eff <= wmax) {
            sum->waived_kernels++;
        } else {
            if (sum->unwaived_spilling_kernels == 0) {
                sum->first_bad_regs         = regs;
                sum->first_bad_spill_stores = stores_b;
                sum->first_bad_spill_loads  = loads_b;
                sum->first_bad_stack_frame  = stack_b;
                size_t cp = klen < sizeof(sum->first_bad_kernel) - 1u ? klen : sizeof(sum->first_bad_kernel) - 1u;
                memcpy(sum->first_bad_kernel, kname, cp);
                sum->first_bad_kernel[cp] = '\0';
            }
            sum->unwaived_spilling_kernels++;
        }
    }
}

PcStatus pc_verify_ptxas_log_zero_spill(const char *log_text, size_t log_len,
                                        int strict_gate, PcSpillSummary *out_summary) {
    PcSpillSummary sum;
    memset(&sum, 0, sizeof sum);
    if (out_summary) memset(out_summary, 0, sizeof *out_summary);
    if (!log_text || log_len == 0) {
        note("pc_verify_ptxas_log_zero_spill: empty ptxas log");
        return PC_ARGUMENT;
    }

    static const char k_hdr[] = "Compiling entry function '";
    const size_t hdr_len = sizeof(k_hdr) - 1u;
    char cur_name[128];
    size_t cur_len = 0;
    int have_cur = 0;
    int cur_regs = 0, cur_smem = 0, cur_cmem = 0, cur_stack = 0, cur_stores = 0, cur_loads = 0;

    size_t pos = 0;
    while (pos < log_len) {
        size_t line_end = pos;
        while (line_end < log_len && log_text[line_end] != '\n') line_end++;
        const char *line = log_text + pos;
        size_t len = line_end - pos;

        const char *hit = NULL;
        if (len >= hdr_len) {
            for (size_t i = 0; i + hdr_len <= len; i++) {
                if (memcmp(line + i, k_hdr, hdr_len) == 0) { hit = line + i + hdr_len; break; }
            }
        }
        if (hit) {
            if (have_cur) {
                pc_flush_ptxas_entry(cur_name, cur_len, cur_regs, cur_smem, cur_cmem,
                                     cur_stack, cur_stores, cur_loads, &sum);
            }
            size_t rem = (size_t)((line + len) - hit);
            const char *q = (const char *)memchr(hit, '\'', rem);
            size_t nlen = q ? (size_t)(q - hit) : 0;
            if (!q || nlen < 1u || nlen > 128u) {
                note("pc_verify_ptxas_log_zero_spill: malformed entry function header");
                return PC_ARGUMENT;
            }
            memcpy(cur_name, hit, nlen);
            cur_len = nlen;
            have_cur = 1;
            cur_regs = 0; cur_smem = 0; cur_cmem = 0; cur_stack = 0; cur_stores = 0; cur_loads = 0;
        } else if (have_cur) {
            cur_stack  = pc_sat_add_i32(cur_stack,  pc_sum_uint_before(line, len, " bytes stack frame"));
            cur_stores = pc_sat_add_i32(cur_stores, pc_sum_uint_before(line, len, " bytes spill stores"));
            cur_loads  = pc_sat_add_i32(cur_loads,  pc_sum_uint_before(line, len, " bytes spill loads"));
            cur_regs   = pc_sat_add_i32(cur_regs,   pc_sum_uint_before(line, len, " registers"));
            cur_smem   = pc_sat_add_i32(cur_smem,   pc_sum_uint_before(line, len, " bytes smem"));
            cur_cmem   = pc_sat_add_i32(cur_cmem,   pc_sum_uint_before(line, len, " bytes cmem"));
            int lmem   = pc_sum_uint_before(line, len, " bytes lmem");
            if (cur_stack == 0 && lmem > 0) cur_stack = lmem;
        }
        pos = line_end + 1u;
    }
    if (have_cur) {
        pc_flush_ptxas_entry(cur_name, cur_len, cur_regs, cur_smem, cur_cmem,
                             cur_stack, cur_stores, cur_loads, &sum);
    }
    if (sum.total_kernels == 0) {
        note("pc_verify_ptxas_log_zero_spill: 0 kernel entries found in ptxas log");
        return PC_ARGUMENT;
    }
    if (out_summary) *out_summary = sum;
    pc_store_spill_summary(&sum);
    if (strict_gate && sum.unwaived_spilling_kernels > 0) {
        note("zero-spill gate failed (kernel=%s, regs=%d, spill_stores=%d, spill_loads=%d, stack_frame=%d)",
             sum.first_bad_kernel, sum.first_bad_regs,
             sum.first_bad_spill_stores, sum.first_bad_spill_loads, sum.first_bad_stack_frame);
        fprintf(stderr,
                "[psionic-spill-gate] ERROR backend=cuda kernel=%s regs=%d spill_stores=%d spill_loads=%d stack_frame=%d unwaived=%d\n",
                sum.first_bad_kernel, sum.first_bad_regs,
                sum.first_bad_spill_stores, sum.first_bad_spill_loads,
                sum.first_bad_stack_frame, sum.unwaived_spilling_kernels);
        return PC_COMPILE;
    }
    return PC_OK;
}

static PcStatus pc_module_load_ptx_checked(const void *ptx_nul, PcModule *module, const char *what) {
    if (!pc_spill_audit_enabled()) {
        return check(g.cuModuleLoadDataEx(module, ptx_nul, 0, NULL, NULL), what);
    }
    const size_t log_cap = 262144u;
    char *info_log = (char *)calloc(1, log_cap);
    if (!info_log) return PC_MEMORY;
    /* CU_JIT_INFO_LOG_BUFFER = 3, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4, CU_JIT_LOG_VERBOSE = 12 */
    int opts[3] = { 3, 4, 12 };
    void *vals[3] = { info_log, (void *)(uintptr_t)(log_cap - 1u), (void *)(uintptr_t)1u };
    CUresult cr = g.cuModuleLoadDataEx(module, ptx_nul, 3u, opts, vals);
    PcStatus st = check(cr, what);
    if (st == PC_OK && info_log[0] && strstr(info_log, "Compiling entry function '") != NULL) {
        PcStatus vst = pc_verify_ptxas_log_zero_spill(info_log, strlen(info_log),
                                                      pc_strict_spill_gate_enabled(), NULL);
        if (vst != PC_OK) {
            if (*module && g.cuModuleUnload) (void)g.cuModuleUnload(*module);
            *module = NULL;
            st = vst;
        }
    }
    free(info_log);
    return st;
}

static int pc_is_raw_ptx(const uint8_t *bytes, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t c = bytes[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v') {
            i++;
        } else if (c == '/' && i + 1 < len && bytes[i + 1] == '/') {
            i += 2;
            while (i < len && bytes[i] != '\n') i++;
        } else if (c == '/' && i + 1 < len && bytes[i + 1] == '*') {
            i += 2;
            while (i + 1 < len && !(bytes[i] == '*' && bytes[i + 1] == '/')) i++;
            if (i + 1 >= len) return 0;
            i += 2;
        } else {
            break;
        }
    }
    return (len - i >= 9u && memcmp(bytes + i, ".version", 8) == 0 &&
            (bytes[i + 8] == ' ' || bytes[i + 8] == '\t'));
}

static int pc_jit_cubin_cache_spec(const uint8_t *ptx_bytes, size_t ptx_len,
                                   char *out_path, size_t cap, uint8_t out_key32[32],
                                   uint32_t *out_arch, uint64_t *out_drv) {
    char dir[768];
    if (!pc_cache_dir(dir, sizeof dir)) return 0;
    const char *cid = getenv("PSIONIC_COAX_COMPILER_ID");
    if (!cid || !cid[0]) cid = "coax0-0.53.0";
    uint8_t ptx_sha[32];
    pc_sha256(ptx_bytes, ptx_len, ptx_sha);
    int sm = g.major * 10 + g.minor;
    uint32_t arch_code = sm > 0 ? (uint32_t)sm : 1u;
    uint64_t drv_stamp = ((uint64_t)(uint32_t)g.driver_version << 16) | 1ULL;
    char sm_str[32], drv_str[48], hex64[65];
    snprintf(sm_str, sizeof sm_str, "sm_%d%d", g.major, g.minor);
    snprintf(drv_str, sizeof drv_str, "drv_%d", g.driver_version);
    pc_kc_derive_key(cid, ptx_sha, sm_str, drv_str, "driver_ptx_link", "cuLinkAddData:ptx", out_key32, hex64);
    *out_arch = arch_code;
    *out_drv = drv_stamp;
#ifdef _WIN32
    const char sep = '\\';
#else
    const char sep = '/';
#endif
    int n = snprintf(out_path, cap, "%s%ccuda-jit-%s.pskc", dir, sep, hex64);
    return n > 0 && (size_t)n < cap;
}

/* Loads PTX via persistent authenticated PSKCACH1 CUBIN cache (`cuda-jit-<sha256>.pskc`)
   using driver `cuLinkCreate` -> `cuLinkAddData(PTX)` -> `cuLinkComplete`. */
static PcStatus pc_load_ptx_with_cubin_cache(const uint8_t *ptx_bytes, size_t ptx_len, int nul_terminated,
                                             PcModule *module, int *out_cache_hit) {
    if (out_cache_hit) *out_cache_hit = 0;
    char cubin_file[960];
    uint8_t key32[32];
    uint32_t arch_code = 0;
    uint64_t drv_stamp = 0;
    int has_cubin_cache = pc_jit_cubin_cache_spec(ptx_bytes, ptx_len, cubin_file, sizeof cubin_file,
                                                  key32, &arch_code, &drv_stamp);
    if (has_cubin_cache) {
        size_t clen = 0;
        int bypass = 0;
        uint8_t *cached = pc_kc_read_verified(cubin_file, PC_KC_KIND_CUBIN, arch_code, drv_stamp, key32, &clen, &bypass);
        if (bypass) {
            has_cubin_cache = 0;
        } else if (cached) {
            if (clen >= 4 && memcmp(cached, "\x7f" "ELF", 4) == 0 &&
                !pc_strict_spill_gate_enabled() &&
                g.cuModuleLoadDataEx(module, cached, 0, NULL, NULL) == 0) {
                free(cached);
                g.native_cubin_loads++;
                if (out_cache_hit) *out_cache_hit = 1;
                return PC_OK;
            }
            free(cached);
        }
    }

    if (pc_ptx_jit_disabled()) {
        note("CUDA_DISABLE_PTX_JIT=1: refusing runtime PTX JIT compilation for sm_%d%d", g.major, g.minor);
        return PC_COMPILE;
    }
    g.ptx_jit_fallbacks++;

    char *copy = NULL;
    const uint8_t *ptx_nul = ptx_bytes;
    if (!nul_terminated) {
        copy = (char *)malloc(ptx_len + 1);
        if (!copy) return PC_MEMORY;
        memcpy(copy, ptx_bytes, ptx_len);
        copy[ptx_len] = '\0';
        ptx_nul = (const uint8_t *)copy;
    }

    if (has_cubin_cache && g.cuLinkCreate && g.cuLinkAddData && g.cuLinkComplete && g.cuLinkDestroy) {
        void *lstate = NULL;
        int audit = pc_spill_audit_enabled();
        const size_t log_cap = audit ? 262144u : 0u;
        char *info_log = audit ? (char *)calloc(1, log_cap) : NULL;
        int opts[3] = { 3, 4, 12 };
        void *vals[3] = { info_log, (void *)(uintptr_t)(log_cap > 0 ? log_cap - 1u : 0u), (void *)(uintptr_t)1u };
        unsigned nopts = info_log ? 3u : 0u;
        if (g.cuLinkCreate(nopts, info_log ? opts : NULL, info_log ? vals : NULL, &lstate) == 0 && lstate) {
            /* CU_JIT_INPUT_PTX == 1 */
            if (g.cuLinkAddData(lstate, 1, (void *)ptx_nul, ptx_len + 1, "module.ptx", 0, NULL, NULL) == 0) {
                void *cubin_out = NULL;
                size_t cubin_sz = 0;
                if (g.cuLinkComplete(lstate, &cubin_out, &cubin_sz) == 0 && cubin_out && cubin_sz > 0) {
                    if (info_log && info_log[0] && strstr(info_log, "Compiling entry function '") != NULL) {
                        PcStatus vst = pc_verify_ptxas_log_zero_spill(info_log, strlen(info_log),
                                                                      pc_strict_spill_gate_enabled(), NULL);
                        if (vst != PC_OK) {
                            g.cuLinkDestroy(lstate);
                            free(info_log);
                            free(copy);
                            return vst;
                        }
                    }
                    if (g.cuModuleLoadDataEx(module, cubin_out, 0, NULL, NULL) == 0) {
                        pc_kc_write_atomic(cubin_file, PC_KC_KIND_CUBIN, arch_code, drv_stamp, key32, cubin_out, cubin_sz);
                        g.cuLinkDestroy(lstate);
                        free(info_log);
                        free(copy);
                        return PC_OK;
                    }
                }
            }
            g.cuLinkDestroy(lstate);
        }
        free(info_log);
    }

    PcStatus s = pc_module_load_ptx_checked((const void *)ptx_nul, module, "cuModuleLoadDataEx (.ptx)");
    free(copy);
    return s;
}

static PcStatus pc_load_ptxb_ex(const uint8_t *bytes, size_t length, PcModule *module, double began, double *seconds, int is_internal) {
    if (length < PC_PTXB_HEADER_LEN) {
        note("invalid .ptxb bundle: truncated header (%zu bytes)", length);
        return PC_ARGUMENT;
    }
    uint16_t version = pc_rd_u16_le(bytes + 6);
    uint32_t count = pc_rd_u32_le(bytes + 8);
    uint32_t reserved = pc_rd_u32_le(bytes + 12);
    if (version != PC_PTXB_VERSION) {
        note("unsupported .ptxb bundle version %u (expected %u)", (unsigned)version, PC_PTXB_VERSION);
        return PC_ARGUMENT;
    }
    if (reserved != 0) {
        note("invalid .ptxb bundle: non-zero reserved field %u", (unsigned)reserved);
        return PC_ARGUMENT;
    }
    if (count == 0 || count > PC_PTXB_MAX_COUNT) {
        note("invalid .ptxb bundle: bad entry count %u", (unsigned)count);
        return PC_ARGUMENT;
    }
    size_t table_end = (size_t)PC_PTXB_HEADER_LEN + (size_t)count * (size_t)PC_PTXB_ENTRY_LEN;
    if (table_end > length) {
        note("invalid .ptxb bundle: truncated entry table (%u entries, %zu bytes)", (unsigned)count, length);
        return PC_ARGUMENT;
    }

    int sm_signed = g.major * 10 + g.minor;
    uint32_t device_sm = sm_signed > 0 ? (uint32_t)sm_signed : 0u;
    int found_cubin = 0;
    uint64_t cubin_off = 0, cubin_len = 0;
    const uint8_t *cubin_sha = NULL;
    int found_ptx = 0;
    uint32_t best_ptx_sm = 0;
    uint64_t ptx_off = 0, ptx_len = 0;
    const uint8_t *ptx_sha = NULL;
    char avail[512] = "";
    size_t avail_pos = 0;

    for (uint32_t i = 0; i < count; i++) {
        const uint8_t *e = bytes + PC_PTXB_HEADER_LEN + (size_t)i * PC_PTXB_ENTRY_LEN;
        uint32_t sm_arch = pc_rd_u32_le(e + 0);
        uint32_t flags = pc_rd_u32_le(e + 4);
        uint64_t offset = pc_rd_u64_le(e + 8);
        uint64_t byte_len = pc_rd_u64_le(e + 16);
        const uint8_t *sha = e + 24;
        if (sm_arch == 0) {
            note("invalid .ptxb entry %u: sm_arch=0", (unsigned)i);
            return PC_ARGUMENT;
        }
        if (flags != PC_PTXB_FLAG_PTX && flags != PC_PTXB_FLAG_CUBIN) {
            note("invalid .ptxb entry %u (sm_%u): unsupported flags 0x%x", (unsigned)i, (unsigned)sm_arch, (unsigned)flags);
            return PC_ARGUMENT;
        }
        if (offset < (uint64_t)table_end || offset >= (uint64_t)length) {
            note("invalid .ptxb entry %u (sm_%u): offset %llu out of bounds (%zu)",
                 (unsigned)i, (unsigned)sm_arch, (unsigned long long)offset, length);
            return PC_ARGUMENT;
        }
        if (flags == PC_PTXB_FLAG_PTX) {
            if (byte_len == 0 || byte_len >= (uint64_t)length - offset) {
                note("invalid .ptxb entry %u (sm_%u): length %llu out of bounds at offset %llu (%zu)",
                     (unsigned)i, (unsigned)sm_arch, (unsigned long long)byte_len, (unsigned long long)offset, length);
                return PC_ARGUMENT;
            }
            if (bytes[offset + byte_len] != 0) {
                note("invalid .ptxb entry %u (sm_%u): PTX payload is not NUL-terminated", (unsigned)i, (unsigned)sm_arch);
                return PC_ARGUMENT;
            }
        } else {
            if (byte_len < 4 || byte_len > (uint64_t)length - offset ||
                memcmp(bytes + offset, "\x7f" "ELF", 4) != 0) {
                note("invalid .ptxb entry %u (sm_%u): malformed CUBIN ELF payload", (unsigned)i, (unsigned)sm_arch);
                return PC_ARGUMENT;
            }
        }
        if (avail_pos < sizeof avail - 1) {
            int n = snprintf(avail + avail_pos, sizeof avail - avail_pos, "%s%s_%u",
                             avail_pos ? ", " : "",
                             flags == PC_PTXB_FLAG_CUBIN ? "cubin:sm" : "ptx:sm",
                             (unsigned)sm_arch);
            if (n > 0) avail_pos += (size_t)n < sizeof avail - avail_pos ? (size_t)n : sizeof avail - avail_pos - 1;
        }
        if (flags == PC_PTXB_FLAG_CUBIN) {
            if (sm_arch == device_sm && !found_cubin) {
                found_cubin = 1;
                cubin_off = offset;
                cubin_len = byte_len;
                cubin_sha = sha;
            }
        } else {
            if (sm_arch <= device_sm && (!found_ptx || sm_arch > best_ptx_sm)) {
                found_ptx = 1;
                best_ptx_sm = sm_arch;
                ptx_off = offset;
                ptx_len = byte_len;
                ptx_sha = sha;
            }
        }
    }

    /* Fast path: exact native sm_XX CUBIN slice (< 50 ms load, zero driver PTX JIT). */
    if (found_cubin) {
        int has_sha = 0;
        for (int i = 0; i < 32; i++) if (cubin_sha[i] != 0) { has_sha = 1; break; }
        if (has_sha) {
            uint8_t digest[32];
            pc_sha256(bytes + cubin_off, (size_t)cubin_len, digest);
            if (memcmp(digest, cubin_sha, 32) != 0) {
                note(".ptxb bundle SHA-256 mismatch for cubin sm_%u entry", (unsigned)device_sm);
                return PC_COMPILE;
            }
        }
        const void *img = (const void *)(bytes + cubin_off);
        void *aligned_copy = NULL;
        if (((uintptr_t)img & 7u) != 0) {
            aligned_copy = malloc((size_t)cubin_len);
            if (!aligned_copy) return PC_MEMORY;
            memcpy(aligned_copy, img, (size_t)cubin_len);
            img = aligned_copy;
        }
        CUresult cr = g.cuModuleLoadDataEx(module, img, 0, NULL, NULL);
        free(aligned_copy);
        if (cr == 0) {
            double elapsed_s = pc_now() - began;
            if (!is_internal) {
                g.native_cubin_loads++;
                g.last_compiled_arch = (int)(device_sm * 10u);
                pc_record_compile_telemetry(1, elapsed_s * 1000.0, 1);
            }
            if (seconds) *seconds = elapsed_s;
            return PC_OK;
        }
        if (!found_ptx || pc_ptx_jit_disabled()) {
            PcStatus st = check(cr, "cuModuleLoadDataEx (.ptxb cubin)");
            if (seconds) *seconds = pc_now() - began;
            return st;
        }
    }

    if (pc_ptx_jit_disabled()) {
        note("CUDA_DISABLE_PTX_JIT=1: refusing PTX JIT fallback in .ptxb bundle for device sm_%u (available: %s)",
             (unsigned)device_sm, avail[0] ? avail : "none");
        return PC_COMPILE;
    }

    if (!found_ptx) {
        note("no compatible CUBIN or PTX in .ptxb bundle for device sm_%u (available: %s)",
             (unsigned)device_sm, avail[0] ? avail : "none");
        return PC_COMPILE;
    }

    int has_sha = 0;
    for (int i = 0; i < 32; i++) if (ptx_sha[i] != 0) { has_sha = 1; break; }
    if (has_sha) {
        uint8_t digest[32];
        pc_sha256(bytes + ptx_off, (size_t)ptx_len, digest);
        if (memcmp(digest, ptx_sha, 32) != 0) {
            note(".ptxb bundle SHA-256 mismatch for sm_%u entry", (unsigned)best_ptx_sm);
            return PC_COMPILE;
        }
    }

    int jit_hit = 0;
    PcStatus s = pc_load_ptx_with_cubin_cache(bytes + ptx_off, (size_t)ptx_len, 1, module, &jit_hit);
    double elapsed_s = pc_now() - began;
    if (s == PC_OK && !is_internal) {
        g.last_compiled_arch = (int)(best_ptx_sm * 10u);
        pc_record_compile_telemetry(jit_hit, elapsed_s * 1000.0, 1);
    }
    if (seconds) *seconds = elapsed_s;
    return s;
}

static PcStatus pc_load_ptxb(const uint8_t *bytes, size_t length, PcModule *module, double began, double *seconds) {
    return pc_load_ptxb_ex(bytes, length, module, began, seconds, 0);
}

static int pc_parse_ptx_target_arch(const uint8_t *bytes, size_t len) {
    const char *s = (const char *)bytes;
    size_t lim = len < 4096u ? len : 4096u;
    for (size_t i = 0; i + 11u < lim; i++) {
        if (memcmp(s + i, ".target", 7) == 0 && (s[i + 7] == ' ' || s[i + 7] == '\t')) {
            size_t j = i + 8u;
            while (j < lim && (s[j] == ' ' || s[j] == '\t')) j++;
            if (j + 4u <= lim && memcmp(s + j, "sm_", 3) == 0) {
                int v = 0;
                j += 3u;
                while (j < lim && s[j] >= '0' && s[j] <= '9') {
                    v = v * 10 + (s[j] - '0');
                    j++;
                }
                if (v >= 50) return v * 10;
            }
        }
    }
    return 0;
}

static PcStatus pc_load_raw_ptx(const uint8_t *bytes, size_t length, PcModule *module, double began, double *seconds) {
    int purge_arenas = 0;
    int workers = pc_kc_compute_workers(&purge_arenas);
    int nul_term = (length > 0 && bytes[length - 1] == 0) ? 1 : 0;
    size_t plen = nul_term ? (length - 1) : length;
    int jit_hit = 0;
    pc_compile_serial_enter(workers);
    PcStatus s = pc_load_ptx_with_cubin_cache(bytes, plen, nul_term, module, &jit_hit);
    pc_compile_serial_leave(workers);
    if (s == PC_OK && !jit_hit && purge_arenas) pc_purge_compiler_arenas();
    double elapsed_s = pc_now() - began;
    if (s == PC_OK) {
        int targ = pc_parse_ptx_target_arch(bytes, plen);
        g.last_compiled_arch = targ > 0 ? targ : (g.major * 100 + g.minor * 10);
        pc_record_compile_telemetry(jit_hit, elapsed_s * 1000.0, workers);
    }
    if (seconds) *seconds = elapsed_s;
    return s;
}

PcStatus pc_compile_bytes(const void *data, size_t length, const char *name, PcModule *module, double *seconds) {
    if (!g.ready) return PC_ABSENT;
    if (!data || length == 0 || !module) return PC_ARGUMENT;
    pc_ensure_ctx();
    double began = pc_now();
    const uint8_t *bytes = (const uint8_t *)data;

    /* 1. Multi-architecture precompiled PTX bundle (.ptxb) — zero NVRTC. */
    if (length >= PC_PTXB_MAGIC_LEN && memcmp(bytes, PC_PTXB_MAGIC, PC_PTXB_MAGIC_LEN) == 0) {
        return pc_load_ptxb(bytes, length, module, began, seconds);
    }

    /* 2. Raw PTX assembly text — zero NVRTC. */
    if (pc_is_raw_ptx(bytes, length)) {
        return pc_load_raw_ptx(bytes, length, module, began, seconds);
    }

    /* 2.5 Raw ELF CUBIN image — zero PTX JIT. */
    if (length >= 4 && memcmp(bytes, "\x7f" "ELF", 4) == 0) {
        PcStatus cs = check(g.cuModuleLoadDataEx(module, bytes, 0, NULL, NULL), "cuModuleLoadDataEx (.cubin)");
        double elapsed_s = pc_now() - began;
        if (cs == PC_OK) {
            g.native_cubin_loads++;
            g.last_compiled_arch = g.major * 100 + g.minor * 10;
            pc_record_compile_telemetry(1, elapsed_s * 1000.0, 1);
        }
        if (seconds) *seconds = elapsed_s;
        return cs;
    }

    /* 3. Raw CUDA C source (.cu) — PSKCACH1 CUBIN/PTX disk cache + NVRTC fallback. */
    int purge_arenas = 0;
    int workers = pc_kc_compute_workers(&purge_arenas);
    const char *source = (const char *)data;
    const char *prog_name = (name && *name) ? name : "module.cu";
    if (!pc_ptx_jit_disabled()) (void)load_nvrtc();
    int nv_maj = 0, nv_min = 0;
    if (g.nvrtc && g.nvrtcVersion) (void)g.nvrtcVersion(&nv_maj, &nv_min);

    char arch[64], flags_str[192], sm_str[32], drv_str[48], nvrtc_str[48];
    snprintf(arch, sizeof arch, "--gpu-architecture=compute_%d%d", g.major, g.minor);
    snprintf(flags_str, sizeof flags_str, "%s --fmad=false --prec-div=true --prec-sqrt=true --ftz=false --std=c++17", arch);
    snprintf(sm_str, sizeof sm_str, "sm_%d%d", g.major, g.minor);
    snprintf(drv_str, sizeof drv_str, "drv_%d", g.driver_version);
    snprintf(nvrtc_str, sizeof nvrtc_str, "nvrtc_%d_%d", nv_maj, nv_min);

    int sm_val = g.major * 10 + g.minor;
    uint32_t arch_code = sm_val > 0 ? (uint32_t)sm_val : 1u;
    uint64_t drv_stamp = ((uint64_t)(uint32_t)g.driver_version << 32) |
                         ((uint64_t)(uint16_t)nv_maj << 16) |
                         ((uint64_t)(uint16_t)nv_min) | 1ULL;

    char dir[768], cubin_cache[960], ptx_cache[960];
    uint8_t key32[32];
    int has_cache = 0;
    if (pc_cache_dir(dir, sizeof dir)) {
        const char *cid = getenv("PSIONIC_COAX_COMPILER_ID");
        if (!cid || !cid[0]) cid = "coax0-0.53.0";
        uint8_t src_sha[32];
        pc_sha256((const uint8_t *)source, length, src_sha);
        char hex64[65];
        pc_kc_derive_key(cid, src_sha, sm_str, drv_str, nvrtc_str, flags_str, key32, hex64);
#ifdef _WIN32
        const char sep = '\\';
#else
        const char sep = '/';
#endif
        int nc = snprintf(cubin_cache, sizeof cubin_cache, "%s%ccuda-cubin-%s.pskc", dir, sep, hex64);
        int np = snprintf(ptx_cache, sizeof ptx_cache, "%s%ccuda-ptx-%s.pskc", dir, sep, hex64);
        has_cache = (nc > 0 && (size_t)nc < sizeof cubin_cache && np > 0 && (size_t)np < sizeof ptx_cache);
    }

    if (has_cache) {
        size_t cb_len = 0;
        int bypass = 0;
        uint8_t *cb_bytes = pc_kc_read_verified(cubin_cache, PC_KC_KIND_CUBIN, arch_code, drv_stamp, key32, &cb_len, &bypass);
        if (bypass) {
            has_cache = 0;
        } else if (cb_bytes) {
            if (cb_len >= 4 && memcmp(cb_bytes, "\x7f" "ELF", 4) == 0 &&
                !pc_strict_spill_gate_enabled() &&
                g.cuModuleLoadDataEx(module, cb_bytes, 0, NULL, NULL) == 0) {
                free(cb_bytes);
                g.native_cubin_loads++;
                g.last_compiled_arch = g.major * 100 + g.minor * 10;
                double elapsed_s = pc_now() - began;
                pc_record_compile_telemetry(1, elapsed_s * 1000.0, workers);
                if (seconds) *seconds = elapsed_s;
                return PC_OK;
            }
            free(cb_bytes);
        }
        if (has_cache) {
            size_t ptx_clen = 0;
            uint8_t *ptx_cached = pc_kc_read_verified(ptx_cache, PC_KC_KIND_PTX, arch_code, drv_stamp, key32, &ptx_clen, &bypass);
            if (bypass) {
                has_cache = 0;
            } else if (ptx_cached) {
                int jit_hit = 0;
                if (pc_load_ptx_with_cubin_cache(ptx_cached, ptx_clen, 1, module, &jit_hit) == PC_OK) {
                    free(ptx_cached);
                    g.last_compiled_arch = g.major * 100 + g.minor * 10;
                    double elapsed_s = pc_now() - began;
                    pc_record_compile_telemetry(1, elapsed_s * 1000.0, workers);
                    if (seconds) *seconds = elapsed_s;
                    return PC_OK;
                }
                free(ptx_cached);
            }
        }
    }

    if (pc_ptx_jit_disabled()) {
        note("CUDA_DISABLE_PTX_JIT=1: refusing NVRTC runtime compilation for %s; precompiled .ptxb required", prog_name);
        return PC_COMPILE;
    }
    if (!load_nvrtc()) return PC_NO_NVRTC;

    pc_compile_serial_enter(workers);
    char *text = malloc(length + 1);
    if (!text) { pc_compile_serial_leave(workers); return PC_MEMORY; }
    memcpy(text, source, length);
    text[length] = 0;
    void *program = NULL;
    int r = g.nvrtcCreateProgram(&program, text, prog_name, 0, NULL, NULL);
    free(text);
    if (r) { pc_compile_serial_leave(workers); note("nvrtcCreateProgram failed: %d", r); return PC_COMPILE; }
    /* Preserve bit-exact IEEE-754 multiply/add rounding (--fmad=false per psionic/INVARIANTS.md). */
    const char *options[] = {arch, "--fmad=false", "--prec-div=true", "--prec-sqrt=true", "--ftz=false", "--std=c++17"};
    r = g.nvrtcCompileProgram(program, (int)(sizeof options / sizeof *options), options);
    size_t log_size = 0;
    g.nvrtcGetProgramLogSize(program, &log_size);
    g.log[0] = 0;
    if (log_size > 1) {
        char *log = malloc(log_size + 1);
        if (log) { g.nvrtcGetProgramLog(program, log); log[log_size] = 0; snprintf(g.log, sizeof g.log, "%s", log); free(log); }
    }
    if (r) { g.nvrtcDestroyProgram(&program); pc_compile_serial_leave(workers); return PC_COMPILE; }
    size_t ptx_size = 0;
    g.nvrtcGetPTXSize(program, &ptx_size);
    char *ptx = malloc(ptx_size + 1);
    if (!ptx) { g.nvrtcDestroyProgram(&program); pc_compile_serial_leave(workers); return PC_MEMORY; }
    g.nvrtcGetPTX(program, ptx);
    ptx[ptx_size] = '\0';
    g.nvrtcDestroyProgram(&program);
    size_t raw_ptx_len = (ptx_size > 0 && ptx[ptx_size - 1] == '\0') ? (ptx_size - 1) : ptx_size;

    PcStatus s = PC_COMPILE;
    int linked_cubin = 0;
    if (has_cache && g.cuLinkCreate && g.cuLinkAddData && g.cuLinkComplete && g.cuLinkDestroy) {
        void *lstate = NULL;
        int audit = pc_spill_audit_enabled();
        const size_t log_cap = audit ? 262144u : 0u;
        char *info_log = audit ? (char *)calloc(1, log_cap) : NULL;
        int opts[3] = { 3, 4, 12 };
        void *vals[3] = { info_log, (void *)(uintptr_t)(log_cap > 0 ? log_cap - 1u : 0u), (void *)(uintptr_t)1u };
        unsigned nopts = info_log ? 3u : 0u;
        if (g.cuLinkCreate(nopts, info_log ? opts : NULL, info_log ? vals : NULL, &lstate) == 0 && lstate) {
            if (g.cuLinkAddData(lstate, 1, (void *)ptx, raw_ptx_len + 1, "module.ptx", 0, NULL, NULL) == 0) {
                void *cubin_out = NULL;
                size_t cubin_sz = 0;
                if (g.cuLinkComplete(lstate, &cubin_out, &cubin_sz) == 0 && cubin_out && cubin_sz > 0) {
                    PcStatus vst = PC_OK;
                    if (info_log && info_log[0] && strstr(info_log, "Compiling entry function '") != NULL) {
                        vst = pc_verify_ptxas_log_zero_spill(info_log, strlen(info_log),
                                                             pc_strict_spill_gate_enabled(), NULL);
                    }
                    if (vst != PC_OK) {
                        g.cuLinkDestroy(lstate);
                        free(info_log);
                        free(ptx);
                        pc_compile_serial_leave(workers);
                        return vst;
                    }
                    if (g.cuModuleLoadDataEx(module, cubin_out, 0, NULL, NULL) == 0) {
                        pc_kc_write_atomic(cubin_cache, PC_KC_KIND_CUBIN, arch_code, drv_stamp, key32, cubin_out, cubin_sz);
                        linked_cubin = 1;
                        s = PC_OK;
                    }
                }
            }
            g.cuLinkDestroy(lstate);
        }
        free(info_log);
    }
    if (!linked_cubin) {
        int jit_hit = 0;
        s = pc_load_ptx_with_cubin_cache((const uint8_t *)ptx, raw_ptx_len, 1, module, &jit_hit);
    }
    if (s == PC_OK) {
        g.last_compiled_arch = g.major * 100 + g.minor * 10;
        if (has_cache && raw_ptx_len > 0) {
            pc_kc_write_atomic(ptx_cache, PC_KC_KIND_PTX, arch_code, drv_stamp, key32, ptx, raw_ptx_len);
        }
    }
    free(ptx);
    pc_compile_serial_leave(workers);
    if (purge_arenas) pc_purge_compiler_arenas();
    double elapsed_s = pc_now() - began;
    if (s == PC_OK) pc_record_compile_telemetry(0, elapsed_s * 1000.0, workers);
    if (seconds) *seconds = elapsed_s;
    return s;
}

PcStatus pc_compile(const char *source, size_t length, const char *name, PcModule *module, double *seconds) {
    return pc_compile_bytes(source, length, name, module, seconds);
}

static const char *pc_lookup_kname(PcKernel kernel) {
    for (int i = 0; i < g.n_knames; i++) {
        if (g.knames[i].func == kernel) return g.knames[i].name;
    }
    return "(kernel)";
}

PcStatus pc_kernel(PcModule module, const char *name, PcKernel *kernel) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    PcStatus st = check(g.cuModuleGetFunction(kernel, module, name), name);
    if (st == PC_OK && kernel && *kernel && name) {
        int slot = -1;
        for (int i = 0; i < g.n_knames; i++) {
            if (g.knames[i].func == *kernel) { slot = i; break; }
        }
        if (slot < 0 && g.n_knames < 512) slot = g.n_knames++;
        if (slot >= 0) {
            g.knames[slot].func = *kernel;
            snprintf(g.knames[slot].name, sizeof g.knames[slot].name, "%s", name);
        }
    }
    return st;
}
PcStatus pc_unload(PcModule module) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return check(g.cuModuleUnload(module), "cuModuleUnload");
}

PcStatus pc_alloc(size_t bytes, PcBuffer *buffer) {
    if (!g.ready) return PC_ABSENT;
    if (!bytes || !buffer) return PC_ARGUMENT;
    pc_ensure_ctx();
    return check(g.cuMemAlloc(buffer, bytes), "cuMemAlloc") ? PC_MEMORY : PC_OK;
}
PcStatus pc_free(PcBuffer buffer) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return check(g.cuMemFree(buffer), "cuMemFree");
}
static int pc_pageable_record(void *ptr) {
    pc_cc_lock();
    if (g_pageable_cnt >= g_pageable_cap) {
        size_t ncap = g_pageable_cap ? (g_pageable_cap * 2u) : 64u;
        void **np = (void **)realloc(g_pageable_ptrs, ncap * sizeof(void *));
        if (!np) {
            pc_cc_unlock();
            return 0;
        }
        g_pageable_ptrs = np;
        g_pageable_cap = ncap;
    }
    g_pageable_ptrs[g_pageable_cnt++] = ptr;
    pc_cc_unlock();
    return 1;
}

static int pc_pageable_take(void *ptr) {
    int found = 0;
    pc_cc_lock();
    for (size_t i = 0; i < g_pageable_cnt; i++) {
        if (g_pageable_ptrs[i] == ptr) {
            g_pageable_ptrs[i] = g_pageable_ptrs[--g_pageable_cnt];
            found = 1;
            break;
        }
    }
    if (g_pageable_cnt == 0 && g_pageable_ptrs) {
        free(g_pageable_ptrs);
        g_pageable_ptrs = NULL;
        g_pageable_cap  = 0;
    }
    pc_cc_unlock();
    return found;
}

int pc_host_is_pageable(const void *ptr) {
    if (!ptr) return 0;
    int found = 0;
    pc_cc_lock();
    for (size_t i = 0; i < g_pageable_cnt; i++) {
        if (g_pageable_ptrs[i] == ptr) { found = 1; break; }
    }
    pc_cc_unlock();
    return found;
}

PcStatus pc_host_alloc(size_t bytes, void **pinned) {
    if (!g.ready) return PC_ABSENT;
    if (!pinned) return PC_ARGUMENT;
    *pinned = NULL;
    if (pc_is_confidential_compute()) {
        /* Under NVIDIA Confidential Computing, pinned allocations consume scarce
           unencrypted SWIOTLB bounce pages while D2H transfers still bounce-copy.
           Allocate 64-byte-aligned pageable host memory instead. */
        size_t sz = (bytes > 0 ? bytes : 64u);
        sz = (sz + 63u) & ~(size_t)63u;
        void *p = NULL;
#ifdef _WIN32
        p = _aligned_malloc(sz, 64u);
        if (p) memset(p, 0, sz);
#else
        if (posix_memalign(&p, 64u, sz) != 0) p = NULL;
        if (p) memset(p, 0, sz);
#endif
        if (!p) return PC_MEMORY;
        if (!pc_pageable_record(p)) {
#ifdef _WIN32
            _aligned_free(p);
#else
            free(p);
#endif
            return PC_MEMORY;
        }
        *pinned = p;
        return PC_OK;
    }
    pc_ensure_ctx();
    return check(g.cuMemAllocHost(pinned, bytes), "cuMemAllocHost") ? PC_MEMORY : PC_OK;
}
PcStatus pc_host_free(void *pinned) {
    if (!pinned) return PC_OK;
    if (pc_pageable_take(pinned)) {
#ifdef _WIN32
        _aligned_free(pinned);
#else
        free(pinned);
#endif
        return PC_OK;
    }
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return check(g.cuMemFreeHost(pinned), "cuMemFreeHost");
}
PcStatus pc_event_sync_raw(PcEvent event) {
    if (!g.ready) return PC_ABSENT;
    if (!event) return PC_ARGUMENT;
    pc_ensure_ctx();
    if (!g.cuEventSynchronize) return PC_OK;
    return g.cuEventSynchronize(event) == 0 ? PC_OK : PC_DRIVER;
}
PcStatus pc_stream_sync_raw(PcStream stream) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return g.cuStreamSynchronize(stream) == 0 ? PC_OK : PC_DRIVER;
}
PcStatus pc_download_raw(void *dst, PcBuffer src, size_t bytes, PcStream stream) {
    if (!g.ready) return PC_ABSENT;
    if (bytes == 0) return PC_OK;
    if (!dst || !src) return PC_ARGUMENT;
    pc_ensure_ctx();
    return g.cuMemcpyDtoHAsync(dst, src, bytes, stream) == 0 ? PC_OK : PC_DRIVER;
}
int pc_in_capture(void) {
    return g.in_capture;
}
PcStatus pc_upload(PcBuffer dst, const void *src, size_t bytes, PcStream stream) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return check(g.cuMemcpyHtoDAsync(dst, src, bytes, stream), "cuMemcpyHtoDAsync");
}
PcStatus pc_download(void *dst, PcBuffer src, size_t bytes, PcStream stream) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return check(g.cuMemcpyDtoHAsync(dst, src, bytes, stream), "cuMemcpyDtoHAsync");
}
PcStatus pc_copy_d2d(PcBuffer dst, PcBuffer src, size_t bytes, PcStream stream) {
    if (!g.ready) return PC_ABSENT;
    if (bytes == 0) return PC_OK;
    pc_ensure_ctx();
    return check(g.cuMemcpyDtoDAsync(dst, src, bytes, stream), "cuMemcpyDtoDAsync");
}
PcStatus pc_fill(PcBuffer dst, uint32_t value, size_t words, PcStream stream) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return check(g.cuMemsetD32Async(dst, value, words, stream), "cuMemsetD32Async");
}
PcStatus pc_stream(PcStream *stream) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return check(g.cuStreamCreate(stream, 1), "cuStreamCreate");
}
PcStatus pc_event(PcEvent *event) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return check(g.cuEventCreate(event, 0), "cuEventCreate");
}
PcStatus pc_record(PcEvent event, PcStream stream) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return check(g.cuEventRecord(event, stream), "cuEventRecord");
}
PcStatus pc_wait(PcStream stream, PcEvent event) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return check(g.cuStreamWaitEvent(stream, event, 0), "cuStreamWaitEvent");
}
PcStatus pc_event_seconds(PcEvent start, PcEvent end, double *seconds) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    float ms = 0;
    PcStatus s = check(g.cuEventElapsedTime(&ms, start, end), "cuEventElapsedTime");
    if (seconds) *seconds = ms / 1000.0;
    return s;
}
/* Precompiled PSPTX1 multi-arch bundle (CUBIN sm_75/80/86/89/90/100/103/120 + PTX sm_75)
   for 1-thread `pc_globaltimer_write(u64 dst_addr)` (`mov.u64 %rd2, %globaltimer; st.global.u64 [%rd1], %rd2;`),
   so Confidential Computing %globaltimer spans load with zero PTX JIT even under CUDA_DISABLE_PTX_JIT=1. */
#define PC_GT_PTXB_RAW_LEN 30344u
static const uint8_t pc_gt_ptxb_lz[3735] = {
    0x09,0x50,0x53,0x50,0x54,0x58,0x31,0x01,0x00,0x09,0x00,0x82,0x01,0x00,0x09,0x4b,0x00,0x00,0x00,0x01,0x00,0x00,0x00,0x08,0x02,0x82,0x10,0x00,0x01,0x28,0x0a,0x82,
    0x08,0x00,0x1f,0x1f,0xe4,0x01,0x7e,0x8a,0xa4,0x7c,0x3c,0xe5,0xf1,0xf8,0x5b,0x2c,0x05,0x94,0x1b,0xe7,0xeb,0x67,0x91,0xcf,0x4c,0x67,0x9b,0x18,0xcd,0x08,0x8e,0x9d,
    0xb3,0x68,0xb8,0x80,0x38,0x00,0x80,0x01,0x00,0x01,0x30,0x0c,0x82,0x08,0x00,0x00,0xf6,0x83,0x10,0x00,0x20,0xcf,0x23,0xbe,0xa6,0xe9,0x8c,0x09,0x2e,0xab,0x4e,0x50,
    0xd3,0xd7,0xf0,0x00,0xc0,0x5a,0x42,0xa2,0x19,0x06,0x76,0x99,0xe7,0x14,0xf8,0x91,0x7a,0xf4,0x85,0x26,0x34,0x50,0x83,0x70,0x00,0x01,0x28,0x0d,0x82,0x30,0x00,0x00,
    0xa8,0x83,0x70,0x00,0x20,0x2f,0xc1,0xe4,0x08,0x3d,0x36,0x8b,0xee,0xdf,0xc3,0x06,0x57,0x36,0x70,0xec,0x19,0x67,0xcc,0x43,0xe9,0x85,0x94,0x9b,0x50,0x8b,0xec,0x82,
    0xe4,0x6e,0xd8,0xf4,0xc6,0x56,0x83,0x38,0x00,0x01,0xd0,0x17,0x8a,0x38,0x00,0x20,0x99,0x77,0x17,0x6b,0xf1,0xe8,0xae,0x60,0x93,0xdb,0x62,0xa8,0x73,0x3c,0x47,0x6b,
    0x5c,0x82,0x84,0x28,0xa5,0xb8,0x72,0x27,0x52,0x40,0xfc,0xf8,0xf5,0xfc,0x7a,0x03,0x59,0x83,0x38,0x00,0x01,0x78,0x22,0x8a,0x38,0x00,0x20,0x84,0xd7,0x6b,0x3b,0x3c,
    0xeb,0xff,0x41,0x1f,0xdb,0x7d,0x74,0x5a,0x71,0xd8,0x08,0x83,0x0e,0x7d,0x84,0xcb,0x65,0x04,0x0d,0x34,0x88,0x77,0x15,0x9d,0x36,0x44,0xe0,0x5a,0x83,0x38,0x00,0x01,
    0x20,0x2d,0x8a,0xe8,0x00,0x20,0x98,0x08,0x7c,0x29,0x81,0x25,0xae,0xf4,0x06,0x2b,0x75,0x58,0x95,0xc1,0x7d,0x0e,0x57,0x39,0x29,0x7a,0x92,0x89,0x3b,0x1f,0x0d,0x4c,
    0x0f,0xf3,0x07,0xc7,0x29,0x58,0x64,0x83,0x38,0x00,0x01,0x50,0x39,0x82,0x30,0x00,0x01,0x68,0x14,0x82,0x08,0x00,0x20,0x0e,0x12,0x3e,0xe2,0xd3,0x33,0xb7,0xfd,0x73,
    0x74,0xf3,0x16,0xd0,0x40,0xa6,0xc0,0x64,0xaf,0x3e,0x46,0x77,0x76,0xb0,0xe9,0xaa,0xc0,0x07,0xd1,0x96,0xec,0xe4,0xaf,0x67,0x83,0x38,0x00,0x01,0xb8,0x4d,0x8a,0x38,
    0x00,0x20,0x23,0x5f,0x47,0xca,0xaf,0x60,0x60,0xc7,0x4e,0xe5,0xc0,0x05,0x0a,0x4d,0x3d,0xbc,0xe2,0xf8,0x00,0x4b,0x50,0xf9,0xb5,0x7d,0x69,0xd6,0x33,0x53,0x39,0x7d,
    0x13,0x69,0x78,0x84,0xa8,0x00,0x00,0x62,0x8a,0x38,0x00,0x28,0x1b,0x9a,0x72,0x34,0x53,0xb1,0xf9,0x32,0xd0,0xf8,0x47,0x29,0xe7,0x02,0x2b,0x0a,0xfd,0xeb,0xd2,0x21,
    0xe4,0x80,0xe5,0x59,0x96,0x84,0xe4,0xfb,0xde,0x98,0xab,0xb4,0x7f,0x45,0x4c,0x46,0x02,0x01,0x01,0x33,0x07,0x83,0xb8,0x01,0x04,0x02,0x00,0xbe,0x00,0x81,0x83,0x0c,
    0x00,0x80,0x01,0x00,0x00,0x80,0x83,0x21,0x02,0x01,0x80,0x06,0x83,0x28,0x02,0x0b,0x05,0x4b,0x00,0x40,0x00,0x38,0x00,0x03,0x00,0x40,0x00,0x0c,0x80,0x72,0x00,0x0a,
    0x2e,0x73,0x68,0x73,0x74,0x72,0x74,0x61,0x62,0x00,0x2e,0x85,0x08,0x00,0x01,0x79,0x6d,0x87,0x08,0x00,0x29,0x5f,0x73,0x68,0x6e,0x64,0x78,0x00,0x2e,0x6e,0x76,0x2e,
    0x69,0x6e,0x66,0x6f,0x00,0x2e,0x74,0x65,0x78,0x74,0x2e,0x70,0x63,0x5f,0x67,0x6c,0x6f,0x62,0x61,0x6c,0x74,0x69,0x6d,0x65,0x72,0x5f,0x77,0x72,0x69,0x74,0x65,0x85,
    0x24,0x00,0x96,0x1e,0x00,0x05,0x73,0x68,0x61,0x72,0x65,0x64,0x96,0x20,0x00,0x08,0x63,0x6f,0x6e,0x73,0x74,0x61,0x6e,0x74,0x30,0x93,0x23,0x00,0x02,0x72,0x65,0x6c,
    0xa0,0x27,0x00,0x09,0x64,0x65,0x62,0x75,0x67,0x5f,0x66,0x72,0x61,0x6d,0x83,0x34,0x00,0x8c,0x11,0x00,0x00,0x61,0x8a,0x12,0x00,0x80,0x53,0x00,0x07,0x61,0x6c,0x6c,
    0x67,0x72,0x61,0x70,0x68,0x81,0x0e,0x00,0x07,0x70,0x72,0x6f,0x74,0x6f,0x74,0x79,0x70,0x82,0x1c,0x00,0x80,0x42,0x00,0x05,0x61,0x63,0x74,0x69,0x6f,0x6e,0xff,0x30,
    0x01,0xad,0x0d,0x01,0xf9,0x30,0x01,0x91,0x70,0x00,0x97,0x01,0x00,0x06,0x32,0x00,0x00,0x00,0x03,0x00,0x0b,0x8d,0x18,0x00,0x00,0xb2,0x81,0x18,0x00,0x83,0xf5,0x03,
    0x87,0x01,0x00,0x00,0xd5,0x81,0x18,0x00,0x00,0x04,0x8d,0x18,0x00,0x01,0x05,0x01,0x80,0x18,0x00,0x84,0x16,0x03,0x86,0x01,0x00,0x00,0x21,0x81,0x18,0x00,0x00,0x08,
    0x8d,0x18,0x00,0x05,0x30,0x01,0x00,0x00,0x12,0x10,0x86,0x78,0x00,0x00,0x80,0x83,0x08,0x00,0x04,0xff,0xff,0xff,0xff,0x24,0x87,0x0c,0x00,0x80,0x01,0x00,0x03,0x03,
    0x00,0x04,0x7c,0x80,0x08,0x00,0x0c,0x0f,0x0c,0x81,0x80,0x80,0x28,0x00,0x08,0xff,0x81,0x80,0x28,0x08,0x81,0x0b,0x00,0x82,0x24,0x00,0x00,0x34,0x93,0xdc,0x00,0x84,
    0x54,0x00,0x00,0x04,0x80,0xaf,0x00,0x81,0x05,0x00,0x82,0x41,0x00,0x00,0x04,0x87,0x8f,0x00,0x03,0x04,0x2f,0x08,0x00,0x80,0xab,0x03,0x80,0x04,0x00,0x01,0x04,0x11,
    0x82,0x0c,0x00,0x81,0x18,0x00,0x00,0x12,0x87,0x0c,0x00,0x01,0x36,0x04,0x81,0x2c,0x04,0x02,0x04,0x37,0x04,0x81,0xec,0x03,0x03,0x04,0x0a,0x08,0x00,0x80,0xf7,0x05,
    0x09,0x60,0x01,0x08,0x00,0x03,0x19,0x08,0x00,0x04,0x17,0x83,0xe5,0x04,0x80,0x01,0x00,0x0b,0xf0,0x21,0x00,0x03,0x1b,0xff,0x00,0x04,0x1c,0x04,0x00,0x40,0x87,0xc8,
    0x00,0x80,0x08,0x00,0x00,0xfe,0x83,0x08,0x00,0x00,0xfd,0x83,0x08,0x00,0x04,0xfc,0xff,0xff,0xff,0x73,0x86,0x3a,0x00,0x05,0x11,0x25,0x00,0x05,0x36,0x44,0x85,0x58,
    0x04,0x82,0x94,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0x84,0x98,0x01,0x02,0x7a,0x01,0x00,0x81,0x17,0x03,0x08,0x0f,0x00,0x00,0x00,0xe4,0x0f,0x00,0x05,
    0x78,0x83,0x01,0x08,0x0d,0x52,0x01,0x00,0x00,0xcc,0x0f,0x00,0xb9,0x7a,0x04,0x00,0x00,0x58,0x00,0x82,0x24,0x00,0x06,0xe4,0x0f,0x00,0x86,0x79,0x00,0xff,0x80,0x22,
    0x00,0x09,0x04,0xeb,0x10,0x0c,0x00,0xe2,0x0f,0x00,0x4d,0x79,0x85,0x9e,0x02,0x09,0x03,0x00,0xea,0x0f,0x00,0x47,0x79,0x00,0x00,0xf0,0x81,0xe6,0x02,0x06,0x83,0x03,
    0x00,0xc0,0x0f,0x00,0x18,0x85,0x20,0x00,0x01,0x00,0x00,0x90,0x10,0x00,0xbc,0x01,0x00,0x80,0xc8,0x02,0x00,0x03,0x8f,0x18,0x00,0x84,0xac,0x02,0x80,0x98,0x03,0x8c,
    0x30,0x00,0x88,0x01,0x00,0x80,0xb2,0x03,0x90,0x40,0x00,0x00,0x70,0x83,0x29,0x00,0x00,0x45,0x9b,0x40,0x00,0x00,0x13,0x83,0xdc,0x02,0x8c,0x01,0x00,0x00,0xb8,0x83,
    0x15,0x00,0x00,0xa8,0x8b,0x00,0x03,0x84,0xab,0x03,0x00,0x18,0x87,0x80,0x04,0x8c,0x54,0x00,0x80,0x01,0x00,0x00,0x60,0x83,0x95,0x00,0x00,0x70,0x8f,0xf0,0x00,0x88,
    0x01,0x00,0x00,0x29,0x92,0x27,0x00,0x01,0x00,0xd0,0x83,0x40,0x00,0x84,0x7c,0x04,0x84,0xe4,0x00,0x8c,0xea,0x04,0x83,0x67,0x08,0x00,0x70,0x84,0x30,0x01,0x84,0x01,
    0x00,0x00,0xf4,0x83,0x31,0x00,0x00,0x3c,0x87,0x40,0x00,0x80,0x2c,0x01,0x8c,0x40,0x00,0x80,0x28,0x05,0x00,0x01,0x8f,0x80,0x00,0x00,0x30,0x83,0x29,0x00,0x00,0x20,
    0x93,0x80,0x00,0x84,0x08,0x01,0x80,0x50,0x05,0x00,0x0b,0x8f,0x40,0x00,0x00,0x50,0x83,0x29,0x00,0x00,0x10,0x8b,0x18,0x00,0x84,0x38,0x00,0x84,0x08,0x00,0x02,0xe2,
    0x00,0x00,0x81,0xc4,0x0a,0x8c,0xc0,0x00,0x00,0x60,0x8b,0x40,0x00,0x80,0x80,0x00,0x80,0x13,0x00,0x84,0x38,0x00,0x84,0x18,0x00,0x00,0x8b,0x83,0x54,0x01,0x00,0x42,
    0x8c,0x00,0x02,0x83,0x40,0x00,0x00,0x68,0x87,0x71,0x01,0x90,0x00,0x01,0x80,0x70,0x06,0x80,0x23,0x00,0x8d,0xdc,0x04,0x83,0x11,0x00,0x84,0xb4,0x05,0x80,0x80,0x00,
    0x03,0x06,0x00,0x00,0x06,0x84,0x10,0x00,0x88,0x27,0x00,0x00,0x05,0x87,0x68,0x09,0x8c,0x01,0x00,0x84,0x40,0x02,0x84,0x08,0x00,0x84,0xc0,0x00,0x80,0x74,0x00,0x80,
    0x38,0x00,0x84,0xa8,0x00,0x8c,0x01,0x00,0x00,0x10,0x83,0x80,0x02,0x84,0x08,0x00,0x8c,0x38,0x00,0xac,0x70,0x00,0x3c,0x2e,0x76,0x65,0x72,0x73,0x69,0x6f,0x6e,0x20,
    0x37,0x2e,0x30,0x0a,0x2e,0x74,0x61,0x72,0x67,0x65,0x74,0x20,0x73,0x6d,0x5f,0x37,0x35,0x0a,0x2e,0x61,0x64,0x64,0x72,0x65,0x73,0x73,0x5f,0x73,0x69,0x7a,0x65,0x20,
    0x36,0x34,0x0a,0x0a,0x2e,0x76,0x69,0x73,0x69,0x62,0x6c,0x65,0x20,0x2e,0x65,0x6e,0x74,0x72,0x79,0x20,0x90,0xc5,0x07,0x10,0x28,0x0a,0x20,0x20,0x20,0x20,0x2e,0x70,
    0x61,0x72,0x61,0x6d,0x20,0x2e,0x75,0x36,0x34,0x81,0x26,0x00,0x08,0x74,0x5f,0x64,0x73,0x74,0x0a,0x29,0x0a,0x7b,0x82,0x1e,0x00,0x02,0x72,0x65,0x67,0x82,0x1c,0x00,
    0x06,0x25,0x72,0x64,0x3c,0x33,0x3e,0x3b,0x81,0x16,0x00,0x01,0x6c,0x64,0x82,0x36,0x00,0x84,0x19,0x00,0x03,0x31,0x2c,0x20,0x5b,0x85,0x3c,0x00,0x00,0x5d,0x82,0x24,
    0x00,0x02,0x6d,0x6f,0x76,0x84,0x1f,0x00,0x03,0x32,0x2c,0x20,0x25,0x87,0x7e,0x00,0x82,0x20,0x00,0x02,0x73,0x74,0x2e,0x82,0x14,0x00,0x81,0x26,0x00,0x00,0x5b,0x80,
    0x46,0x00,0x01,0x5d,0x2c,0x81,0x2e,0x00,0x82,0x20,0x00,0x08,0x72,0x65,0x74,0x3b,0x0a,0x7d,0x0a,0x00,0x00,0x9c,0x20,0x0b,0x85,0x53,0x08,0x83,0x21,0x00,0x02,0x50,
    0x05,0x50,0xff,0x20,0x0b,0xff,0x20,0x0b,0xff,0x20,0x0b,0xff,0x20,0x0b,0xff,0x20,0x0b,0xff,0x20,0x0b,0x8f,0x20,0x0b,0x84,0xc9,0x06,0xc8,0x20,0x0b,0x84,0x54,0x00,
    0x8d,0x20,0x0b,0x87,0x45,0x06,0x84,0x20,0x0b,0x80,0xa2,0x00,0x95,0x20,0x0b,0x83,0x18,0x0b,0x01,0x01,0x35,0xa6,0x1c,0x0b,0x00,0x60,0x9f,0x1c,0x0b,0x80,0x08,0x00,
    0xff,0x20,0x0b,0xff,0x01,0x00,0xff,0x01,0x00,0xb3,0x20,0x0b,0x81,0x10,0x0b,0x00,0x46,0x83,0xf8,0x05,0x00,0xca,0x80,0x30,0x0b,0x83,0x1c,0x03,0x80,0x30,0x0b,0x05,
    0xe4,0x0f,0x00,0x02,0x7a,0x02,0x82,0x30,0x0b,0x83,0x30,0x00,0x04,0x02,0x7a,0x03,0x00,0x00,0x80,0x7d,0x12,0x80,0x10,0x00,0x00,0xca,0x81,0x40,0x0b,0x00,0x02,0x81,
    0x9f,0x02,0x00,0x1b,0xc2,0x40,0x0b,0xdc,0x10,0x00,0xff,0xa0,0x0b,0xff,0xa0,0x0b,0xff,0xa0,0x0b,0x93,0xa0,0x0b,0x00,0x38,0xb3,0xa0,0x0b,0x00,0x2c,0xff,0xa0,0x0b,
    0xff,0xa0,0x0b,0x85,0xb1,0x01,0x83,0xa0,0x0b,0x00,0x08,0x94,0xa0,0x0b,0x8f,0x1b,0x07,0xb9,0xa0,0x0b,0x00,0x90,0x83,0x80,0x02,0x84,0x08,0x00,0x8c,0x38,0x00,0xac,
    0x70,0x00,0xac,0xa8,0x0a,0x02,0x56,0x05,0x56,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,
    0x0a,0xff,0xa8,0x0a,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,
    0xa8,0x0a,0xff,0xa8,0x0a,0xe5,0xa8,0x0a,0x02,0x59,0x05,0x59,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,
    0x0a,0xb0,0xa8,0x0a,0xc8,0xa4,0x0a,0xff,0xa0,0x0a,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xff,0xa8,0x0a,0xbc,
    0xa8,0x0a,0x84,0x0c,0x05,0xac,0xa8,0x0a,0x00,0x28,0xbb,0xa8,0x0a,0x00,0x48,0xbb,0xa8,0x0a,0x00,0x58,0xbb,0xa8,0x0a,0x00,0x68,0xff,0xa8,0x0a,0xa0,0xa8,0x0a,0x84,
    0xa8,0x00,0x8c,0x01,0x00,0x00,0x98,0x83,0x80,0x02,0x84,0x08,0x00,0xdc,0xa8,0x0a,0x00,0x18,0x83,0x7b,0x07,0x00,0x18,0x83,0x31,0x00,0x02,0x5a,0x05,0x5a,0x81,0xa8,
    0x0a,0x00,0x05,0xff,0xa8,0x0a,0x96,0x20,0x00,0x09,0x72,0x65,0x73,0x65,0x72,0x76,0x65,0x64,0x2e,0x30,0xcd,0x44,0x09,0x9b,0xb3,0x09,0xb1,0x01,0x00,0xff,0x44,0x01,
    0x87,0x20,0x00,0x84,0x3d,0x01,0x0b,0x53,0x6d,0x65,0x6d,0x2e,0x6f,0x66,0x66,0x73,0x65,0x74,0x30,0x93,0x5d,0x01,0x04,0x5f,0x5f,0x6e,0x76,0x5f,0x85,0x30,0x00,0x03,
    0x4d,0x45,0x4d,0x5f,0x82,0x30,0x00,0x07,0x5f,0x30,0x5f,0x61,0x6c,0x69,0x61,0x73,0xc9,0x7e,0x01,0xb4,0x46,0x0b,0x99,0x01,0x00,0x82,0xd8,0x0a,0x8e,0x25,0x24,0x80,
    0x40,0x04,0x00,0x21,0x87,0x10,0x00,0x84,0x8f,0x03,0x00,0xba,0x80,0xfc,0x04,0x00,0xa0,0x8e,0x65,0x03,0x00,0xdb,0x93,0xf0,0x0a,0x00,0x0b,0x93,0xf0,0x0a,0x00,0x27,
    0x81,0xd8,0x0a,0x87,0x78,0x00,0x83,0x50,0x04,0x00,0x3c,0x81,0x30,0x00,0x8e,0x68,0x0b,0xb0,0xf0,0x0a,0x00,0x2c,0x9c,0xf0,0x0a,0x80,0xd4,0x03,0x83,0xeb,0x0a,0x84,
    0xa2,0x0a,0xa9,0xe8,0x0a,0x8c,0xd8,0x0a,0x01,0x50,0x00,0x85,0xdc,0x0a,0x80,0xf8,0x30,0x81,0xfc,0x0a,0x01,0x0a,0x08,0x81,0xfe,0x00,0x02,0x10,0x02,0x08,0x81,0x90,
    0x2b,0x84,0x78,0x04,0x9c,0x98,0x15,0xe4,0xe8,0x0a,0x03,0x82,0x7b,0x01,0xff,0x81,0x34,0x05,0x80,0x99,0x00,0x00,0xe2,0x83,0xa8,0x09,0x00,0x82,0x83,0x48,0x05,0x00,
    0xe2,0x8b,0xa8,0x09,0x08,0xcc,0x0f,0x00,0x82,0x7b,0x02,0xff,0x00,0x84,0x83,0x20,0x00,0x01,0x24,0x0e,0x8b,0x98,0x09,0x00,0x1f,0x8f,0x98,0x09,0x00,0xfc,0x81,0xd4,
    0x00,0xff,0x98,0x09,0xd1,0xa8,0x09,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0xa8,0xc0,0x0b,0x00,0x10,0xb3,0xc0,0x0b,0x00,0x84,0x83,0x29,0x00,
    0x00,0x5f,0xb3,0xc0,0x0b,0x00,0xe8,0x83,0x15,0x00,0x00,0xc0,0x9b,0xc0,0x0b,0x00,0xa1,0x93,0xc0,0x0b,0x00,0xa8,0x83,0x95,0x00,0x00,0x68,0xb3,0xc0,0x0b,0x00,0x10,
    0x83,0x4f,0x04,0xb4,0xc0,0x0b,0x00,0x34,0x83,0x29,0x00,0x84,0x18,0x00,0x80,0x40,0x00,0x80,0x46,0x06,0x8c,0x40,0x00,0x00,0xd1,0x82,0x94,0x00,0x8d,0x80,0x00,0x00,
    0x74,0xa3,0xc0,0x0b,0x00,0xbf,0x83,0x14,0x00,0x8c,0x80,0x00,0x00,0x98,0x83,0x29,0x00,0x84,0x28,0x01,0x8c,0x80,0x0b,0x84,0x18,0x00,0x95,0x40,0x0b,0x81,0xa5,0x0a,
    0x8d,0x40,0x0b,0x85,0x40,0x2c,0x88,0x80,0x07,0x80,0x54,0x00,0x8d,0x04,0x02,0x93,0x0d,0x06,0x8c,0x80,0x01,0x00,0xed,0x93,0x00,0x0c,0x84,0x40,0x00,0x00,0x18,0x87,
    0x1d,0x02,0x90,0x40,0x01,0x81,0x58,0x32,0x87,0x00,0x0b,0x8c,0x01,0x00,0x00,0x18,0x83,0x71,0x00,0x84,0x08,0x00,0x88,0x88,0x0b,0xb4,0x38,0x00,0x81,0x1b,0x01,0x84,
    0x20,0x01,0x94,0xe1,0x00,0x8f,0x38,0x00,0x81,0xd3,0x00,0xa3,0x25,0x07,0x8c,0xa8,0x00,0x94,0x38,0x00,0x84,0x20,0x01,0x84,0x08,0x00,0x8b,0x30,0x0c,0x00,0x41,0x84,
    0x10,0x00,0x80,0x30,0x0c,0x88,0x7c,0x01,0x00,0x50,0x80,0x79,0x03,0x80,0xa8,0x0e,0x83,0xf0,0x38,0x03,0x02,0x64,0x00,0x06,0x84,0x30,0x0c,0x00,0x16,0xaa,0x30,0x0c,
    0x02,0x6f,0x74,0x65,0x80,0xde,0x09,0x01,0x74,0x6b,0x82,0xf3,0x0a,0x84,0x10,0x00,0x04,0x63,0x75,0x76,0x65,0x72,0xf6,0x4f,0x0c,0x81,0x70,0x0a,0x03,0x6d,0x70,0x61,
    0x74,0xec,0x5a,0x0c,0x82,0x3f,0x00,0x04,0x70,0x6d,0x65,0x72,0x63,0x9b,0xf4,0x00,0x81,0x23,0x00,0x8c,0x7a,0x00,0x81,0x15,0x00,0x85,0x35,0x01,0x8b,0x11,0x00,0x9b,
    0x4c,0x00,0x91,0xcb,0x00,0x84,0x40,0x00,0x92,0x24,0x01,0x81,0x1e,0x00,0x83,0xd9,0x01,0xcb,0x04,0x0d,0xff,0x18,0x02,0xc9,0x23,0x0d,0xd2,0x52,0x02,0xd1,0x2e,0x0d,
    0x02,0x00,0x00,0x51,0x81,0x94,0x05,0x87,0xf8,0x0b,0x83,0x01,0x00,0x00,0xaa,0x83,0x30,0x0d,0x84,0x30,0x06,0x84,0x50,0x05,0x00,0xd9,0x81,0x30,0x0d,0x00,0x0d,0x8d,
    0x48,0x06,0x82,0x08,0x18,0x8e,0x30,0x0d,0x00,0x35,0x81,0x18,0x00,0x8e,0x60,0x0d,0x00,0x51,0x81,0x30,0x0d,0x87,0x78,0x00,0x83,0x75,0x04,0x00,0x66,0x81,0x30,0x00,
    0x00,0x0e,0xe2,0x30,0x0d,0x80,0x7f,0x00,0x8b,0x30,0x0d,0x80,0x08,0x00,0x00,0x88,0x80,0xf0,0x04,0x0d,0x07,0x00,0x00,0x4e,0x56,0x49,0x44,0x49,0x41,0x20,0x43,0x6f,
    0x72,0x70,0x85,0x44,0x11,0x80,0x3b,0x00,0x80,0x00,0x0d,0x00,0x36,0x80,0xfc,0x13,0x81,0xd2,0x07,0x09,0x74,0x78,0x61,0x73,0x00,0x43,0x75,0x64,0x61,0x20,0x80,0xf6,
    0x01,0x02,0x69,0x6c,0x61,0x80,0x90,0x19,0x16,0x20,0x74,0x6f,0x6f,0x6c,0x73,0x2c,0x20,0x72,0x65,0x6c,0x65,0x61,0x73,0x65,0x20,0x31,0x32,0x2e,0x39,0x2c,0x20,0x56,
    0x80,0x07,0x00,0x0e,0x2e,0x38,0x36,0x00,0x42,0x75,0x69,0x6c,0x64,0x20,0x63,0x75,0x64,0x61,0x5f,0x81,0x13,0x00,0x00,0x72,0x80,0x06,0x00,0x00,0x2f,0x82,0x40,0x00,
    0x12,0x65,0x72,0x2e,0x33,0x36,0x30,0x33,0x37,0x38,0x35,0x33,0x5f,0x30,0x00,0x2d,0x61,0x72,0x63,0x68,0x80,0xb1,0x32,0x02,0x31,0x30,0x30,0x80,0xe4,0x07,0x81,0xb3,
    0x00,0x80,0xf8,0x08,0x00,0x03,0x8a,0xa0,0x00,0x02,0x01,0x00,0x64,0x81,0x9c,0x00,0x81,0x08,0x06,0xbf,0xf4,0x0d,0x02,0x02,0x4a,0x00,0x85,0xd4,0x18,0x88,0xf8,0x0d,
    0x01,0x80,0x03,0x86,0xf8,0x0d,0x0d,0x02,0x02,0x01,0x00,0x02,0x05,0x05,0x00,0x02,0x03,0x00,0x00,0x02,0x06,0x82,0x55,0x01,0xff,0x08,0x0e,0xae,0x30,0x0e,0x00,0xdf,
    0x86,0x30,0x0e,0x05,0xac,0x77,0x04,0xff,0x00,0x6b,0x81,0x10,0x0e,0x03,0x08,0x00,0x22,0x0e,0x8a,0x60,0x0d,0x8c,0x40,0x0e,0x00,0xca,0x83,0x40,0x0e,0x00,0xe0,0xff,
    0x40,0x0e,0xff,0x30,0x0e,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0xae,0x01,0x00,0x80,0x8e,0x05,0x03,0x01,0x00,
    0x00,0xc0,0x80,0x8f,0x04,0x80,0x2c,0x05,0x04,0x01,0x0b,0x04,0x0a,0xf8,0x81,0x58,0x07,0x00,0x41,0x81,0x85,0x07,0x04,0x01,0x0b,0x0e,0x0a,0xfa,0x81,0x55,0x0c,0x02,
    0x03,0x01,0x39,0x81,0x10,0x00,0x02,0x0c,0x0a,0xf8,0x83,0x10,0x00,0x10,0x21,0x02,0x00,0x00,0x02,0x22,0x0e,0x06,0xf8,0x00,0x52,0x00,0x00,0x00,0x83,0x00,0x40,0x8f,
    0x32,0x0f,0x07,0x02,0x38,0x0e,0x32,0xf8,0x00,0x50,0x11,0x81,0xfc,0x04,0x80,0xb5,0x04,0x02,0x02,0x01,0x02,0x88,0xf0,0x0b,0x01,0xd0,0x04,0x92,0x6a,0x07,0x00,0x01,
    0xb1,0x8a,0x1f,0x00,0x90,0x84,0x6e,0x06,0x80,0xc7,0x19,0x00,0x04,0x81,0xc0,0x06,0x82,0x6f,0x07,0x80,0x4f,0x14,0xb2,0x8c,0x1f,0x33,0x5a,0x34,0x00,0x8a,0x9d,0x22,
    0xa4,0xb1,0x9d,0x14,0x6d,0x00,0xb4,0x2a,0xf3,0xf7,0x58,0x03,0x8e,0x0c,0x07,0x0a,0x1b,0xe2,0xde,0x8a,0xd7,0x52,0x63,0x87,0x0c,0xd7,0x2b,0x07,0x00,0xcd,0x2b,0x8a,
    0x12,0x4e,0x4c,0x16,0x24,0xba,0x19,0xf5,0xf0,0x27,0x94,0x6a,0x02,0x1a,0x9f,0xe8,0x06,0x84,0xb0,0x0e,0x84,0xa0,0x06,0x02,0x3d,0x00,0x01,0xa1,0xa0,0x06,0x82,0x40,
    0x09,0x8e,0x48,0x05,0x84,0x40,0x09,0x8c,0x70,0x16,0x82,0x40,0x09,0x83,0xe5,0x44,0x8d,0x40,0x09,0x8c,0x46,0x1b,0x9c,0x40,0x09,0x86,0x78,0x00,0x84,0x6a,0x01,0xdc,
    0xe8,0x11,0x00,0xf4,0xb3,0xe8,0x11,0x00,0x58,0x83,0x8b,0x02,0x00,0x89,0xb4,0xe8,0x11,0x83,0x55,0x00,0x9c,0xe8,0x11,0x00,0xcb,0x94,0xe8,0x11,0x84,0x28,0x1c,0x9f,
    0xe8,0x11,0x83,0xde,0x17,0x89,0x87,0x00,0x00,0x10,0x83,0xc8,0x0f,0x00,0xa0,0x8b,0x30,0x00,0x8c,0xf2,0x0a,0x80,0x37,0x47,0x80,0x40,0x00,0x00,0x40,0x8b,0x5b,0x00,
    0x00,0xb0,0x83,0x40,0x00,0x84,0x5a,0x03,0x80,0x0f,0x00,0x90,0xa8,0x10,0x00,0x48,0x93,0x68,0x12,0x00,0xd4,0x8b,0x40,0x00,0x94,0x68,0x12,0x00,0x6c,0x93,0x68,0x12,
    0x00,0xf8,0x83,0x40,0x00,0x84,0xe0,0x02,0x80,0x40,0x00,0x80,0x12,0x03,0x8c,0x40,0x00,0x80,0x60,0x01,0x00,0x86,0x8f,0x80,0x00,0x00,0x3c,0x83,0x0d,0x03,0x8c,0xa2,
    0x02,0x8c,0x40,0x00,0x00,0xfb,0x93,0xa8,0x12,0x00,0x4c,0x83,0x40,0x00,0x9c,0xa8,0x12,0x00,0xe9,0x93,0xa8,0x12,0x00,0x70,0x84,0xe8,0x11,0x9b,0xa8,0x12,0x80,0x90,
    0x03,0x91,0xa8,0x12,0x84,0xb3,0x19,0x9b,0xa8,0x12,0x80,0xb8,0x03,0x91,0xa8,0x12,0x83,0x69,0x00,0x8c,0x98,0x00,0x8c,0x40,0x02,0x00,0x17,0x82,0x68,0x1f,0x8e,0xa8,
    0x12,0x83,0x40,0x00,0x00,0x88,0x87,0x59,0x00,0x90,0x80,0x01,0x04,0x3a,0x01,0x00,0x00,0x16,0x82,0x40,0x01,0x89,0x6b,0x01,0x00,0x90,0x83,0x80,0x12,0x80,0xcb,0x18,
    0x80,0x01,0x00,0x00,0x15,0x83,0xc0,0x00,0x8c,0x90,0x01,0x00,0x60,0x83,0x80,0x00,0x8c,0x1b,0x00,0x00,0x12,0x83,0xff,0x04,0x9c,0xa8,0x20,0x01,0x75,0x01,0x80,0x3a,
    0x06,0x8e,0x80,0x00,0x00,0x84,0x83,0x40,0x00,0x84,0x80,0x02,0x80,0x80,0x00,0x90,0x00,0x02,0x00,0x86,0x83,0x40,0x00,0x00,0x40,0x8b,0x40,0x00,0x00,0xa8,0x83,0x40,
    0x00,0x80,0x60,0x4a,0x84,0x40,0x00,0x80,0xbe,0x04,0x8c,0x40,0x00,0x01,0xac,0x01,0x81,0xe4,0x00,0x8d,0x40,0x00,0x00,0x10,0x83,0x80,0x12,0x84,0xe8,0x01,0x80,0x40,
    0x00,0x80,0x21,0x00,0x8c,0x00,0x02,0x01,0xc6,0x01,0x81,0x1c,0x00,0x01,0x70,0x03,0x8b,0x40,0x00,0x84,0xb0,0x4b,0x9c,0x68,0x14,0x04,0xe4,0x01,0x00,0x00,0x85,0x8f,
    0x00,0x01,0x85,0xf0,0x4b,0x9b,0x80,0x04,0x84,0x68,0x14,0x84,0x38,0x13,0xac,0x68,0x14,0xb0,0x38,0x00,0x81,0xdb,0x03,0x8e,0x93,0x1c,0xa2,0x68,0x14,0x8e,0xa3,0x27,
    0x91,0xf8,0x05,0x8d,0x68,0x14,0x93,0x38,0x00,0x84,0xe0,0x02,0x84,0x08,0x00,0xb5,0x68,0x14,0x00,0x67,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,
    0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xd7,0x68,0x14,0x00,0x33,0x9a,0x68,0x14,0x00,0x67,0xff,0x68,0x14,0xff,
    0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x68,0x14,
    0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,
    0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xf6,0x68,0x14,0x00,0x78,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,
    0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xd6,0x68,0x14,0x00,0x32,0x9b,0xd0,0x28,0x00,0x78,0xe9,0x68,0x14,
    0x81,0x0c,0x06,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,0x00,0xff,0x01,
    0x00,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,
    0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xff,0x68,0x14,0xd6,0x68,0x14,
};

static PcStatus pc_ensure_globaltimer_kernel(void) {
    if (g.gt_kernel) return PC_OK;
    uint8_t *raw = (uint8_t *)malloc(PC_GT_PTXB_RAW_LEN);
    if (!raw) return PC_MEMORY;
    size_t sp = 0, dp = 0;
    while (sp < sizeof pc_gt_ptxb_lz) {
        uint8_t tag = pc_gt_ptxb_lz[sp++];
        if (tag < 0x80u) {
            size_t cnt = (size_t)tag + 1u;
            if (sp + cnt > sizeof pc_gt_ptxb_lz || dp + cnt > PC_GT_PTXB_RAW_LEN) { free(raw); return PC_ARGUMENT; }
            memcpy(raw + dp, pc_gt_ptxb_lz + sp, cnt);
            sp += cnt;
            dp += cnt;
        } else {
            size_t ml = (size_t)(tag - 0x80u) + 4u;
            if (sp + 2u > sizeof pc_gt_ptxb_lz) { free(raw); return PC_ARGUMENT; }
            size_t dist = (size_t)pc_gt_ptxb_lz[sp] | ((size_t)pc_gt_ptxb_lz[sp + 1u] << 8);
            sp += 2u;
            if (dist == 0 || dist > dp || dp + ml > PC_GT_PTXB_RAW_LEN) { free(raw); return PC_ARGUMENT; }
            for (size_t m = 0; m < ml; m++) {
                raw[dp] = raw[dp - dist];
                dp++;
            }
        }
    }
    if (dp != PC_GT_PTXB_RAW_LEN) { free(raw); return PC_ARGUMENT; }
    PcStatus st = pc_load_ptxb_ex(raw, dp, &g.gt_mod, pc_now(), NULL, 1);
    free(raw);
    if (st != PC_OK) return st;
    st = check(g.cuModuleGetFunction(&g.gt_kernel, g.gt_mod, "pc_globaltimer_write"), "pc_globaltimer_write");
    if (st != PC_OK) {
        (void)g.cuModuleUnload(g.gt_mod);
        g.gt_mod = NULL;
        g.gt_kernel = NULL;
    }
    return st;
}

PcStatus pc_record_globaltimer(PcBuffer dst_u64, int slot, PcStream stream) {
    if (!g.ready) return PC_ABSENT;
    if (!dst_u64 || slot < 0) return PC_ARGUMENT;
    pc_ensure_ctx();
    PcStatus st = pc_ensure_globaltimer_kernel();
    if (st != PC_OK) return st;
    uint64_t addr = dst_u64 + (uint64_t)slot * sizeof(uint64_t);
    void *params[1] = { &addr };
    return check(g.cuLaunchKernel(g.gt_kernel, 1u, 1u, 1u, 1u, 1u, 1u, 0u, stream, params, NULL), "pc_record_globaltimer");
}

static int pc_ensure_prof_globaltimer(int want_recs) {
    int want_slots = want_recs * 2;
    if (g.prof_gt_cap >= want_slots && g.prof_gt_dev && g.prof_gt_host) return 1;
    size_t bytes = (size_t)want_slots * sizeof(uint64_t);
    uint64_t *nh = (uint64_t *)realloc(g.prof_gt_host, bytes);
    if (!nh) return 0;
    memset(nh, 0, bytes);
    g.prof_gt_host = nh;
    PcBuffer nd = 0;
    if (g.cuMemAlloc(&nd, bytes) != 0 || !nd) return 0;
    if (g.prof_gt_dev) (void)g.cuMemFree(g.prof_gt_dev);
    g.prof_gt_dev = nd;
    g.prof_gt_cap = want_slots;
    return 1;
}

int pc_prof_active(void) {
    if (!g.ready || g.prof_mode <= 0 || g.in_capture) return 0;
    return (g.prof_target_step <= 0 || g.prof_seq == g.prof_target_step) ? 1 : 0;
}

static void pc_prof_flush(PcStream synced_stream) {
    if (g.prof_mode <= 0) return;
    if (g.prof_count > 0) {
        typedef struct {
            const char *name;
            int calls;
            double ms;
            int64_t items_sum;
            int block;
        } PcProfAgg;
        PcProfAgg aggs[256];
        int n_agg = 0;
        double sum_ms = 0.0;
        double span_ms = 0.0;
        int use_gt = g.prof_recs[0].used_gt;
        if (use_gt) {
            size_t gt_bytes = (size_t)g.prof_count * 2u * sizeof(uint64_t);
            if (g.prof_gt_dev && g.prof_gt_host &&
                g.cuMemcpyDtoHAsync(g.prof_gt_host, g.prof_gt_dev, gt_bytes, synced_stream) == 0 &&
                g.cuStreamSynchronize(synced_stream) == 0) {
                uint64_t t_first = g.prof_gt_host[g.prof_recs[0].gt_slot_start];
                uint64_t t_last  = g.prof_gt_host[g.prof_recs[g.prof_count - 1].gt_slot_stop];
                span_ms = (t_last > t_first) ? ((double)(t_last - t_first) * 1e-6) : 0.0;
            }
        } else {
            float span_f = 0.0f;
            if (g.cuEventElapsedTime(&span_f, g.prof_recs[0].ev_start, g.prof_recs[g.prof_count - 1].ev_stop) != 0) {
                span_f = 0.0f;
            }
            span_ms = (double)span_f;
        }

        for (int i = 0; i < g.prof_count; i++) {
            double dt_ms = 0.0;
            if (g.prof_recs[i].used_gt) {
                uint64_t t0 = g.prof_gt_host[g.prof_recs[i].gt_slot_start];
                uint64_t t1 = g.prof_gt_host[g.prof_recs[i].gt_slot_stop];
                dt_ms = (t1 >= t0) ? ((double)(t1 - t0) * 1e-6) : 0.0;
            } else {
                float dt_f = 0.0f;
                if (g.cuEventElapsedTime(&dt_f, g.prof_recs[i].ev_start, g.prof_recs[i].ev_stop) != 0 || dt_f < 0.0f) {
                    continue;
                }
                dt_ms = (double)dt_f;
            }
            sum_ms += dt_ms;
            const char *nm = g.prof_recs[i].name ? g.prof_recs[i].name : "(kernel)";
            int k = 0;
            for (; k < n_agg; k++) {
                if (strcmp(aggs[k].name, nm) == 0) break;
            }
            if (k == n_agg && n_agg < 256) {
                aggs[n_agg].name = nm;
                aggs[n_agg].calls = 0;
                aggs[n_agg].ms = 0.0;
                aggs[n_agg].items_sum = 0;
                aggs[n_agg].block = g.prof_recs[i].block;
                n_agg++;
            }
            if (k < 256) {
                aggs[k].calls++;
                aggs[k].ms += dt_ms;
                aggs[k].items_sum += g.prof_recs[i].items;
            }
        }
        for (int i = 0; i < n_agg; i++) {
            for (int j = i + 1; j < n_agg; j++) {
                if (aggs[j].ms > aggs[i].ms) {
                    PcProfAgg tmp = aggs[i];
                    aggs[i] = aggs[j];
                    aggs[j] = tmp;
                }
            }
        }
        double gap_ms = (span_ms > sum_ms) ? (span_ms - sum_ms) : 0.0;
        fprintf(stderr, "\n[PC_PASS_PROF step=%d launches=%d total_span=%.3f ms sum_kernels=%.3f ms gaps=%.3f ms]\n",
                g.prof_seq, g.prof_count, span_ms, sum_ms, gap_ms);
        fprintf(stderr, "  %-28s %6s %10s %10s %8s %10s %6s\n",
                "kernel_name", "calls", "total_ms", "avg_us", "%_step", "avg_items", "block");
        for (int i = 0; i < n_agg; i++) {
            fprintf(stderr, "  %-28s %6d %10.3f %10.2f %7.1f%% %10.1f %6d\n",
                    aggs[i].name, aggs[i].calls, aggs[i].ms,
                    (aggs[i].ms * 1000.0) / aggs[i].calls,
                    100.0 * aggs[i].ms / (sum_ms > 0.0 ? sum_ms : 1.0),
                    (double)aggs[i].items_sum / aggs[i].calls,
                    aggs[i].block);
        }
        fflush(stderr);
        g.prof_count = 0;
        g.prof_unprofiled_launches = 0;
        g.prof_seq++;
    } else if (g.prof_unprofiled_launches > 0) {
        g.prof_unprofiled_launches = 0;
        g.prof_seq++;
    }
}

/* Chapter 99 counts every host wait on the device: these two calls are the
   only ones in this file that block the host until device work completes. */
static uint64_t host_waits;
uint64_t pc_waits(void) { return host_waits; }
PcStatus pc_sync_stream(PcStream stream) {
    host_waits++;
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    PcStatus st = check(g.cuStreamSynchronize(stream), "cuStreamSynchronize");
    if (st == PC_OK && g.prof_mode > 0) pc_prof_flush(stream);
    return st;
}
PcStatus pc_sync(void) {
    host_waits++;
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    PcStatus st = check(g.cuCtxSynchronize(), "cuCtxSynchronize");
    if (st == PC_OK && g.prof_mode > 0) pc_prof_flush(NULL);
    return st;
}

static PcStatus pack(int64_t items,const PcArg *args,int count,PcSlot *slot,void **pointers){
    slot[0].i = items;
    pointers[0] = &slot[0].i;
    for (int k = 0; k < count; k++) {
        const PcArg *a = &args[k];
        switch (a->kind) {
            case PC_ARG_INT: slot[k + 1].i = a->i; pointers[k + 1] = &slot[k + 1].i; break;
            case PC_ARG_U32: if (a->i < 0 || a->i > 4294967295LL) return PC_ARGUMENT; slot[k + 1].u = (uint32_t)a->i; pointers[k + 1] = &slot[k + 1].u; break;
            case PC_ARG_F32: slot[k + 1].f = (float)a->f; pointers[k + 1] = &slot[k + 1].f; break;
            case PC_ARG_F64: slot[k + 1].d = a->f; pointers[k + 1] = &slot[k + 1].d; break;
            case PC_ARG_VIEW: if (a->count < 0) return PC_ARGUMENT; slot[k + 1].v.data = a->data; slot[k + 1].v.count = a->count; pointers[k + 1] = &slot[k + 1].v; break;
            default: return PC_ARGUMENT;
        }
    }
    return PC_OK;
}

static CUresult pc_raw_launch(PcKernel kernel, unsigned blocks, unsigned block, unsigned smem_bytes, PcStream stream, void **pointers) {
    if (g.pdl_enabled && g.cuLaunchKernelEx && g.major >= 9) {
        PcLaunchAttribute attr;
        memset(&attr, 0, sizeof(attr));
        attr.id = 6; /* CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION */
        attr.value.programmaticStreamSerializationAllowed = 1;
        PcLaunchConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.gridDimX = blocks; cfg.gridDimY = 1; cfg.gridDimZ = 1;
        cfg.blockDimX = block; cfg.blockDimY = 1; cfg.blockDimZ = 1;
        cfg.sharedMemBytes = smem_bytes;
        cfg.hStream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        return g.cuLaunchKernelEx(&cfg, kernel, pointers, NULL);
    }
    return g.cuLaunchKernel(kernel, blocks, 1, 1, block, 1, 1, smem_bytes, stream, pointers, NULL);
}

static PcStatus launch_smem(PcKernel kernel, int64_t items, int64_t threads, int block, unsigned smem_bytes, const PcArg *args, int count, PcStream stream) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    if (!kernel || threads < 0 || block < 1 || block > 1024 || count < 0 || count > 79 || (count && !args)) return PC_ARGUMENT;
    if (items == 0 || threads == 0) return PC_OK;
    if (smem_bytes > 49152u && !g.in_capture && g.cuFuncSetAttribute) {
        /* 8 == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES */
        (void)g.cuFuncSetAttribute(kernel, 8, (int)smem_bytes);
    }
    int64_t blocks = (threads + block - 1) / block;
    if (blocks > 2147483647) return PC_ARGUMENT;
    PcSlot slot[80];void *pointers[80];
    PcStatus packed=pack(items,args,count,slot,pointers);if(packed)return packed;
    if (g.prof_mode > 0 && !g.in_capture) {
        if (pc_prof_active()) {
            if (g.prof_count >= g.prof_cap) {
                int new_cap = g.prof_cap ? (g.prof_cap * 2) : 2048;
                if (new_cap <= 16384) {
                    PcProfRec *nr = (PcProfRec *)realloc(g.prof_recs, (size_t)new_cap * sizeof(PcProfRec));
                    if (nr) {
                        memset(nr + g.prof_cap, 0, (size_t)(new_cap - g.prof_cap) * sizeof(PcProfRec));
                        g.prof_recs = nr;
                        g.prof_cap = new_cap;
                    }
                }
            }
            if (g.prof_count < g.prof_cap) {
                PcProfRec *rec = &g.prof_recs[g.prof_count];
                if (pc_is_confidential_compute() && pc_ensure_prof_globaltimer(g.prof_cap)) {
                    rec->name  = pc_lookup_kname(kernel);
                    rec->items = items;
                    rec->block = block;
                    rec->gt_slot_start = g.prof_count * 2;
                    rec->gt_slot_stop  = g.prof_count * 2 + 1;
                    rec->used_gt       = 1;
                    if (pc_record_globaltimer(g.prof_gt_dev, rec->gt_slot_start, stream) == PC_OK) {
                        PcStatus ls = check(pc_raw_launch(kernel, (unsigned)blocks, (unsigned)block, smem_bytes, stream, pointers), "cuLaunchKernel");
                        (void)pc_record_globaltimer(g.prof_gt_dev, rec->gt_slot_stop, stream);
                        if (ls == PC_OK) g.prof_count++;
                        return ls;
                    }
                    rec->used_gt = 0;
                }
                if (!rec->ev_start) g.cuEventCreate(&rec->ev_start, 0);
                if (!rec->ev_stop)  g.cuEventCreate(&rec->ev_stop, 0);
                if (rec->ev_start && rec->ev_stop) {
                    rec->name    = pc_lookup_kname(kernel);
                    rec->items   = items;
                    rec->block   = block;
                    rec->used_gt = 0;
                    g.cuEventRecord(rec->ev_start, stream);
                    PcStatus ls = check(pc_raw_launch(kernel, (unsigned)blocks, (unsigned)block, smem_bytes, stream, pointers), "cuLaunchKernel");
                    g.cuEventRecord(rec->ev_stop, stream);
                    if (ls == PC_OK) g.prof_count++;
                    return ls;
                }
            }
        } else {
            g.prof_unprofiled_launches++;
        }
    }
    return check(pc_raw_launch(kernel, (unsigned)blocks, (unsigned)block, smem_bytes, stream, pointers), "cuLaunchKernel");
}
static PcStatus launch(PcKernel kernel, int64_t items, int64_t threads, int block, const PcArg *args, int count, PcStream stream) {
    return launch_smem(kernel, items, threads, block, 0u, args, count, stream);
}
PcStatus pc_launch(PcKernel kernel, int64_t items, int block, const PcArg *args, int count, PcStream stream) {
    if (items < 0) return PC_ARGUMENT;
    return launch(kernel, items, items, block, args, count, stream);
}
PcStatus pc_launch_warps(PcKernel kernel, int64_t warps, int block, const PcArg *args, int count, PcStream stream) {
    if (warps < 0 || block % 32 != 0 || warps > INT64_MAX / 32) return PC_ARGUMENT;
    return launch(kernel, warps, warps * 32, block, args, count, stream);
}
PcStatus pc_launch_groups_smem(PcKernel kernel, int64_t groups, int threads, unsigned int smem_bytes, const PcArg *args, int count, PcStream stream) {
    if (threads < 32 || threads > 1024 || threads % 32 != 0) return PC_ARGUMENT;
    if (groups < 0) {
        int64_t max_tiles = -groups;
        int per_sm = 2;
        if (g.cuOccupancyMaxActiveBlocksPerMultiprocessor) {
            int occ = 0;
            if (g.cuOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, threads, (size_t)smem_bytes) == 0 && occ > 0) {
                per_sm = occ;
            }
        }
        int64_t persist_ctas = (g.sms > 0) ? ((int64_t)g.sms * per_sm) : 256;
        if (persist_ctas > max_tiles) persist_ctas = max_tiles;
        if (persist_ctas > INT64_MAX / threads) return PC_ARGUMENT;
        return launch_smem(kernel, groups, persist_ctas * threads, threads, smem_bytes, args, count, stream);
    }
    if (groups > INT64_MAX / threads) return PC_ARGUMENT;
    return launch_smem(kernel, groups, groups * threads, threads, smem_bytes, args, count, stream);
}
PcStatus pc_launch_groups(PcKernel kernel, int64_t groups, int threads, const PcArg *args, int count, PcStream stream) {
    return pc_launch_groups_smem(kernel, groups, threads, 0u, args, count, stream);
}
PcStatus pc_set_kernel_max_smem(PcKernel kernel, unsigned int smem_bytes) {
    if (!g.ready) return PC_ABSENT;
    if (!kernel) return PC_ARGUMENT;
    if (smem_bytes <= 49152u) return PC_OK;
    pc_ensure_ctx();
    if (!g.cuFuncSetAttribute) return PC_DRIVER;
    return check(g.cuFuncSetAttribute(kernel, 8 /* CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES */, (int)smem_bytes), "cuFuncSetAttribute");
}
int pc_highest_compiled_arch(void) {
    if (!g.ready) return 0;
    return g.last_compiled_arch > 0 ? g.last_compiled_arch : (g.major * 100 + g.minor * 10);
}
int pc_max_coop_groups(PcKernel kernel, int threads) {
    if (!g.ready || !g.coop_launch || !g.cuLaunchCooperativeKernel || !g.cuOccupancyMaxActiveBlocksPerMultiprocessor) return 0;
    if (!kernel || threads < 32 || threads > 1024 || (threads % 32) != 0 || g.sms <= 0) return 0;
    pc_ensure_ctx();
    int per_sm = 0;
    if (g.cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, threads, 0) != 0 || per_sm <= 0) return 0;
    return g.sms * per_sm;
}
PcStatus pc_launch_coop_groups(PcKernel kernel, int64_t groups, int threads, const PcArg *args, int count, PcStream stream) {
    if (!g.ready) return PC_ABSENT;
    if (!g.coop_launch || !g.cuLaunchCooperativeKernel) return PC_DRIVER;
    pc_ensure_ctx();
    if (!kernel || groups < 0 || groups > 2147483647LL || threads < 32 || threads > 1024 || (threads % 32) != 0 ||
        count < 0 || count > 79 || (count && !args)) return PC_ARGUMENT;
    if (groups == 0) return PC_OK;
    PcSlot slot[80]; void *pointers[80];
    PcStatus packed = pack(groups, args, count, slot, pointers);
    if (packed) return packed;
    if (g.prof_mode > 0 && !g.in_capture) {
        if (pc_prof_active()) {
            if (g.prof_count >= g.prof_cap) {
                int new_cap = g.prof_cap ? (g.prof_cap * 2) : 2048;
                if (new_cap <= 16384) {
                    PcProfRec *nr = (PcProfRec *)realloc(g.prof_recs, (size_t)new_cap * sizeof(PcProfRec));
                    if (nr) {
                        memset(nr + g.prof_cap, 0, (size_t)(new_cap - g.prof_cap) * sizeof(PcProfRec));
                        g.prof_recs = nr;
                        g.prof_cap = new_cap;
                    }
                }
            }
            if (g.prof_count < g.prof_cap) {
                PcProfRec *rec = &g.prof_recs[g.prof_count];
                if (pc_is_confidential_compute() && pc_ensure_prof_globaltimer(g.prof_cap)) {
                    rec->name  = pc_lookup_kname(kernel);
                    rec->items = groups;
                    rec->block = threads;
                    rec->gt_slot_start = g.prof_count * 2;
                    rec->gt_slot_stop  = g.prof_count * 2 + 1;
                    rec->used_gt       = 1;
                    if (pc_record_globaltimer(g.prof_gt_dev, rec->gt_slot_start, stream) == PC_OK) {
                        PcStatus ls = check(g.cuLaunchCooperativeKernel(kernel, (unsigned)groups, 1, 1, (unsigned)threads, 1, 1, 0, stream, pointers), "cuLaunchCooperativeKernel");
                        (void)pc_record_globaltimer(g.prof_gt_dev, rec->gt_slot_stop, stream);
                        if (ls == PC_OK) g.prof_count++;
                        return ls;
                    }
                    rec->used_gt = 0;
                }
                if (!rec->ev_start) g.cuEventCreate(&rec->ev_start, 0);
                if (!rec->ev_stop)  g.cuEventCreate(&rec->ev_stop, 0);
                if (rec->ev_start && rec->ev_stop) {
                    rec->name    = pc_lookup_kname(kernel);
                    rec->items   = groups;
                    rec->block   = threads;
                    rec->used_gt = 0;
                    g.cuEventRecord(rec->ev_start, stream);
                    PcStatus ls = check(g.cuLaunchCooperativeKernel(kernel, (unsigned)groups, 1, 1, (unsigned)threads, 1, 1, 0, stream, pointers), "cuLaunchCooperativeKernel");
                    g.cuEventRecord(rec->ev_stop, stream);
                    if (ls == PC_OK) g.prof_count++;
                    return ls;
                }
            }
        } else {
            g.prof_unprofiled_launches++;
        }
    }
    return check(g.cuLaunchCooperativeKernel(kernel, (unsigned)groups, 1, 1, (unsigned)threads, 1, 1, 0, stream, pointers), "cuLaunchCooperativeKernel");
}
double pc_seconds(void) { return pc_now(); }

/* Parameter values are copied by the driver before these calls return. */
PcStatus pc_program_create(size_t capacity,PcProgram *out){
    if(!g.ready)return PC_ABSENT;
    pc_ensure_ctx();
    if(!out || !capacity || capacity>SIZE_MAX/sizeof(void*))return PC_ARGUMENT;
    *out=NULL;
    PcProgramData *p=calloc(1,sizeof *p);if(!p)return PC_MEMORY;
    p->nodes=calloc(capacity,sizeof *p->nodes);if(!p->nodes){free(p);return PC_MEMORY;}p->capacity=capacity;
    PcStatus code=check(g.cuGraphCreate(&p->graph,0),"cuGraphCreate");if(code){free(p->nodes);free(p);return code;}*out=p;return PC_OK;
}
static PcStatus program_node(PcProgram graph,size_t node,PcKernel kernel,int64_t items,int block,const PcArg *args,int count,int add){
    if(!g.ready)return PC_ABSENT;
    pc_ensure_ctx();
    PcProgramData *p=graph;
    if(!p || !kernel || items<1 || block<1 || block>1024 || count<0 || count>79 || (count && !args) || items>INT64_MAX-block)return PC_ARGUMENT;
    int64_t blocks=(items+block-1)/block;if(blocks>2147483647)return PC_ARGUMENT;
    if(add ? (p->exec || p->count>=p->capacity) : (!p->exec || node>=p->count))return PC_ARGUMENT;
    PcSlot slot[80];void *pointers[80];PcStatus code=pack(items,args,count,slot,pointers);if(code)return code;
    PcNodeParams params={kernel,(unsigned)blocks,1,1,(unsigned)block,1,1,0,pointers,NULL};
    if(!add)return check(g.cuGraphExecKernelNodeSetParams(p->exec,p->nodes[node],&params),"cuGraphExecKernelNodeSetParams");
    code=check(g.cuGraphAddKernelNode(&p->nodes[p->count],p->graph,p->count?(const void *const *)&p->nodes[p->count-1]:NULL,p->count?1:0,&params),"cuGraphAddKernelNode");
    if(!code)p->count++;
    return code;
}
PcStatus pc_program_add(PcProgram p,PcKernel k,int64_t items,int block,const PcArg *args,int count){return program_node(p,0,k,items,block,args,count,1);}
PcStatus pc_program_set(PcProgram p,size_t node,PcKernel k,int64_t items,int block,const PcArg *args,int count){return program_node(p,node,k,items,block,args,count,0);}
PcStatus pc_program_ready(PcProgram graph){
    if(!g.ready)return PC_ABSENT;
    pc_ensure_ctx();
    PcProgramData *p=graph;if(!p || p->exec || !p->count)return PC_ARGUMENT;
    return check(g.cuGraphInstantiate(&p->exec,p->graph,0),"cuGraphInstantiate");
}
PcStatus pc_program_replay(PcProgram graph,PcStream stream){
    if(!g.ready)return PC_ABSENT;
    pc_ensure_ctx();
    PcProgramData *p=graph;if(!p || !p->exec)return PC_ARGUMENT;
    return check(g.cuGraphLaunch(p->exec,stream),"cuGraphLaunch");
}
PcStatus pc_program_free(PcProgram graph){
    if(!g.ready)return PC_ABSENT;
    pc_ensure_ctx();
    PcProgramData *p=graph;if(!p)return PC_OK;PcStatus code=PC_OK;
    if(p->exec)code=check(g.cuGraphExecDestroy(p->exec),"cuGraphExecDestroy");
    PcStatus last=check(g.cuGraphDestroy(p->graph),"cuGraphDestroy");free(p->nodes);free(p);return code?code:last;
}


PcStatus pc_destroy_stream(PcStream stream) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return check(g.cuStreamDestroy(stream), "cuStreamDestroy");
}
PcStatus pc_destroy_event(PcEvent event) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return check(g.cuEventDestroy(event), "cuEventDestroy");
}

/* Record the work issued to `stream` (and to streams that join it through
   events) without running it, then replay the recording as one launch. */
PcStatus pc_capture_begin(PcStream stream) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    g.in_capture = 1;
    /* 2: CU_STREAM_CAPTURE_MODE_RELAXED */
    PcStatus s = check(g.cuStreamBeginCapture(stream, 2), "cuStreamBeginCapture");
    if (s) g.in_capture = 0;
    return s;
}
PcStatus pc_capture_end_ex(PcStream stream, uint64_t instantiate_flags, PcGraph *graph, size_t *out_num_nodes) {
    if (out_num_nodes) *out_num_nodes = 0;
    if (graph) *graph = NULL;
    if (!g.ready) return PC_ABSENT;
    if (!stream || !graph) return PC_ARGUMENT;
    pc_ensure_ctx();
    g.in_capture = 0;
    void *recorded = NULL;
    PcStatus s = check(g.cuStreamEndCapture(stream, &recorded), "cuStreamEndCapture");
    if (s) return s;
    if (!recorded) {
        note("cuStreamEndCapture returned NULL graph");
        return PC_DRIVER;
    }
    size_t n_nodes = 1;
    int have_nodes = 0;
    if (g.cuGraphGetNodes && g.cuGraphGetNodes(recorded, NULL, &n_nodes) == 0) {
        have_nodes = 1;
        if (out_num_nodes) *out_num_nodes = n_nodes;
    }
    if (have_nodes && n_nodes == 0 && (instantiate_flags & PC_GRAPH_SKIP_EMPTY) != 0) {
        g.cuGraphDestroy(recorded);
        *graph = NULL;
        return PC_OK;
    }
    unsigned long long drv_flags = (unsigned long long)(instantiate_flags & ~PC_GRAPH_SKIP_EMPTY);
    CUresult ir = g.cuGraphInstantiate(graph, recorded, drv_flags);
    if (ir != 0 && drv_flags != 0) {
        ir = g.cuGraphInstantiate(graph, recorded, 0);
    }
    s = check(ir, "cuGraphInstantiate");
    g.cuGraphDestroy(recorded);
    return s;
}
PcStatus pc_capture_end(PcStream stream, PcGraph *graph) {
    return pc_capture_end_ex(stream, 0, graph, NULL);
}
PcStatus pc_capture_abort(PcStream stream) {
    if (!g.ready) {
        g.in_capture = 0;
        return PC_ABSENT;
    }
    pc_ensure_ctx();
    char saved_log[sizeof(g.log)];
    memcpy(saved_log, g.log, sizeof(saved_log));
    g.in_capture = 0;
    if (stream && g.cuStreamEndCapture) {
        void *recorded = NULL;
        if (g.cuStreamEndCapture(stream, &recorded) == 0 && recorded && g.cuGraphDestroy) {
            (void)g.cuGraphDestroy(recorded);
        }
    }
    memcpy(g.log, saved_log, sizeof(g.log));
    return PC_OK;
}
int pc_device_ordinal(void) {
    return g.ready ? (int)g.device : -1;
}
PcStatus pc_empty_cache(void) {
    if (!g.ready) return PC_ABSENT;
    if (g.in_capture) return PC_OK;
    pc_ensure_ctx();
    if (g.cuDeviceGetDefaultMemPool && g.cuMemPoolTrimTo) {
        void *pool = NULL;
        if (g.cuDeviceGetDefaultMemPool(&pool, g.device) == 0 && pool) {
            (void)g.cuMemPoolTrimTo(pool, 0);
        }
    }
    return PC_OK;
}
PcStatus pc_trim_graph_mem(void) {
    if (!g.ready) return PC_ABSENT;
    if (g.in_capture) return PC_OK;
    pc_ensure_ctx();
    if (g.cuDeviceGraphMemTrim) {
        (void)g.cuDeviceGraphMemTrim(g.device);
    }
    return PC_OK;
}
PcStatus pc_replay(PcGraph graph, PcStream stream) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    if (g.prof_mode > 0) g.prof_unprofiled_launches++;
    return check(g.cuGraphLaunch(graph, stream), "cuGraphLaunch");
}
PcStatus pc_graph_free(PcGraph graph) {
    if (!g.ready) return PC_ABSENT;
    pc_ensure_ctx();
    return check(g.cuGraphExecDestroy(graph), "cuGraphExecDestroy");
}

void pc_set_pdl(int enabled) {
    const char *env = getenv("QWEN4_NO_PDL");
    if (env && env[0] && strcmp(env, "0") != 0) {
        g.pdl_enabled = 0;
        return;
    }
    g.pdl_enabled = (enabled && g.cuLaunchKernelEx && g.major >= 9) ? 1 : 0;
}

int pc_pdl_enabled(void) {
    return g.pdl_enabled;
}

PcStatus pc_stream_pin_l2(PcStream stream, PcBuffer base, size_t bytes, float hit_ratio) {
    if (!g.ready) return PC_ABSENT;
    if (!g.cuStreamSetAttribute) return PC_OK;
    pc_ensure_ctx();
    int max_win = 0;
    g.cuDeviceGetAttribute(&max_win, 109, g.device); /* CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_BYTES */
    if (max_win > 0 && bytes > (size_t)max_win) bytes = (size_t)max_win;
    PcAttrValue val;
    memset(&val, 0, sizeof(val));
    val.accessPolicyWindow.base_ptr  = (void *)(uintptr_t)base;
    val.accessPolicyWindow.num_bytes = bytes;
    val.accessPolicyWindow.hitRatio  = (bytes > 0) ? (hit_ratio > 1.0f ? 1.0f : (hit_ratio < 0.0f ? 0.0f : hit_ratio)) : 0.0f;
    val.accessPolicyWindow.hitProp   = (bytes > 0) ? 2 : 0; /* CU_ACCESS_PROPERTY_PERSISTING = 2 */
    val.accessPolicyWindow.missProp  = 1;                   /* CU_ACCESS_PROPERTY_STREAMING = 1 */
    /* Ignore non-fatal unsupported attribute errors on virtualized/MIG slices */
    (void)g.cuStreamSetAttribute(stream, 1 /* CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW */, &val);
    return PC_OK;
}

int pc_has_conditional_graph(void) {
    return (g.ready && g.driver_version >= 12040 && g.cuGraphConditionalHandleCreate_fn != NULL) ? 1 : 0;
}

PcStatus pc_verify_no_ptx_jit(void) {
    if (!g.ready) return PC_ABSENT;
    if (!pc_ptx_jit_disabled()) return PC_OK;
    if (g.ptx_jit_fallbacks > 0) {
        note("CUDA_DISABLE_PTX_JIT=1 violated: %d PTX JIT fallback(s) occurred", g.ptx_jit_fallbacks);
        return PC_COMPILE;
    }
    if (g.native_cubin_loads <= 0) {
        note("CUDA_DISABLE_PTX_JIT=1: no native CUBIN module loaded for device sm_%d%d", g.major, g.minor);
        return PC_COMPILE;
    }
    return PC_OK;
}

int pc_ptx_jit_fallback_count(void) {
    return g.ptx_jit_fallbacks;
}

int pc_native_cubin_load_count(void) {
    return g.native_cubin_loads;
}

/* Zero-NVRTC, zero-cuBLAS raw PTX Tensor Core (sm_80+ mma.sync.m16n8k16.f32.f16.f16.f32)
   64x64x16 4-warp FP16->FP32 GEMM kernel loaded directly by libcuda cuModuleLoadDataEx. */
static const char PC_ROOFLINE_PTX_SM80[] =
".version 7.0\n"
".target sm_80\n"
".address_size 64\n"
"\n"
".visible .entry pc_roofline_gemm_f16(\n"
"    .param .u64 p_items,\n"
"    .param .u64 p_n,\n"
"    .param .u64 p_a,\n"
"    .param .u64 p_b,\n"
"    .param .u64 p_c\n"
")\n"
"{\n"
"    .shared .align 16 .b8 smem[4096];\n"
"    .reg .pred %p<3>;\n"
"    .reg .b32 %r<48>;\n"
"    .reg .b64 %rd<24>;\n"
"    .reg .f32 %f<33>;\n"
"\n"
"    ld.param.u64 %rd1, [p_items];\n"
"    mov.u32 %r1, %ctaid.x;\n"
"    cvt.u64.u32 %rd2, %r1;\n"
"    setp.ge.u64 %p1, %rd2, %rd1;\n"
"    @%p1 bra DONE;\n"
"\n"
"    ld.param.u64 %rd3, [p_n];\n"
"    ld.param.u64 %rd4, [p_a];\n"
"    ld.param.u64 %rd5, [p_b];\n"
"    ld.param.u64 %rd6, [p_c];\n"
"\n"
"    cvt.u32.u64 %r2, %rd3;\n"
"    shr.u32 %r3, %r2, 6;\n"
"    div.u32 %r4, %r1, %r3;\n"
"    rem.u32 %r5, %r1, %r3;\n"
"    shl.b32 %r4, %r4, 6;\n"
"    shl.b32 %r5, %r5, 6;\n"
"\n"
"    mov.u32 %r6, %tid.x;\n"
"    shr.u32 %r7, %r6, 5;\n"
"    and.b32 %r8, %r6, 31;\n"
"    shr.u32 %r9, %r7, 1;\n"
"    shl.b32 %r9, %r9, 5;\n"
"    and.b32 %r10, %r7, 1;\n"
"    shl.b32 %r10, %r10, 5;\n"
"    shr.u32 %r11, %r8, 2;\n"
"    and.b32 %r12, %r8, 3;\n"
"\n"
"    shr.u32 %r13, %r6, 1;\n"
"    and.b32 %r14, %r6, 1;\n"
"    shl.b32 %r14, %r14, 4;\n"
"    add.u32 %r15, %r4, %r13;\n"
"    add.u32 %r16, %r5, %r13;\n"
"    shl.b64 %rd7, %rd3, 1;\n"
"    cvt.u64.u32 %rd8, %r15;\n"
"    cvt.u64.u32 %rd9, %r16;\n"
"    cvt.u64.u32 %rd10, %r14;\n"
"    mad.lo.u64 %rd11, %rd8, %rd7, %rd4;\n"
"    add.u64 %rd11, %rd11, %rd10;\n"
"    mad.lo.u64 %rd12, %rd9, %rd7, %rd5;\n"
"    add.u64 %rd12, %rd12, %rd10;\n"
"\n"
"    mov.u32 %r17, smem;\n"
"    shl.b32 %r18, %r6, 4;\n"
"    add.u32 %r19, %r17, %r18;\n"
"\n"
"    add.u32 %r20, %r9, %r11;\n"
"    shl.b32 %r20, %r20, 5;\n"
"    shl.b32 %r21, %r12, 2;\n"
"    add.u32 %r20, %r20, %r21;\n"
"    add.u32 %r20, %r17, %r20;\n"
"\n"
"    add.u32 %r22, %r10, %r11;\n"
"    shl.b32 %r22, %r22, 5;\n"
"    add.u32 %r22, %r22, %r21;\n"
"    add.u32 %r22, %r17, %r22;\n"
"    add.u32 %r22, %r22, 2048;\n"
"\n"
"    mov.f32 %f1,  0f00000000; mov.f32 %f2,  0f00000000; mov.f32 %f3,  0f00000000; mov.f32 %f4,  0f00000000;\n"
"    mov.f32 %f5,  0f00000000; mov.f32 %f6,  0f00000000; mov.f32 %f7,  0f00000000; mov.f32 %f8,  0f00000000;\n"
"    mov.f32 %f9,  0f00000000; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000; mov.f32 %f12, 0f00000000;\n"
"    mov.f32 %f13, 0f00000000; mov.f32 %f14, 0f00000000; mov.f32 %f15, 0f00000000; mov.f32 %f16, 0f00000000;\n"
"    mov.f32 %f17, 0f00000000; mov.f32 %f18, 0f00000000; mov.f32 %f19, 0f00000000; mov.f32 %f20, 0f00000000;\n"
"    mov.f32 %f21, 0f00000000; mov.f32 %f22, 0f00000000; mov.f32 %f23, 0f00000000; mov.f32 %f24, 0f00000000;\n"
"    mov.f32 %f25, 0f00000000; mov.f32 %f26, 0f00000000; mov.f32 %f27, 0f00000000; mov.f32 %f28, 0f00000000;\n"
"    mov.f32 %f29, 0f00000000; mov.f32 %f30, 0f00000000; mov.f32 %f31, 0f00000000; mov.f32 %f32, 0f00000000;\n"
"\n"
"    mov.u32 %r23, 0;\n"
"K_LOOP:\n"
"    ld.global.cs.v4.u32 {%r24, %r25, %r26, %r27}, [%rd11];\n"
"    ld.global.cs.v4.u32 {%r28, %r29, %r30, %r31}, [%rd12];\n"
"    st.shared.v4.u32 [%r19], {%r24, %r25, %r26, %r27};\n"
"    st.shared.v4.u32 [%r19 + 2048], {%r28, %r29, %r30, %r31};\n"
"    bar.sync 0;\n"
"\n"
"    ld.shared.u32 %r32, [%r20 + 0];\n"
"    ld.shared.u32 %r33, [%r20 + 256];\n"
"    ld.shared.u32 %r34, [%r20 + 16];\n"
"    ld.shared.u32 %r35, [%r20 + 272];\n"
"    ld.shared.u32 %r36, [%r20 + 512];\n"
"    ld.shared.u32 %r37, [%r20 + 768];\n"
"    ld.shared.u32 %r38, [%r20 + 528];\n"
"    ld.shared.u32 %r39, [%r20 + 784];\n"
"\n"
"    ld.shared.u32 %r40, [%r22 + 0];\n"
"    ld.shared.u32 %r41, [%r22 + 16];\n"
"    ld.shared.u32 %r42, [%r22 + 256];\n"
"    ld.shared.u32 %r43, [%r22 + 272];\n"
"    ld.shared.u32 %r44, [%r22 + 512];\n"
"    ld.shared.u32 %r45, [%r22 + 528];\n"
"    ld.shared.u32 %r46, [%r22 + 768];\n"
"    ld.shared.u32 %r47, [%r22 + 784];\n"
"\n"
"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f1, %f2, %f3, %f4},     {%r32, %r33, %r34, %r35}, {%r40, %r41}, {%f1, %f2, %f3, %f4};\n"
"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f5, %f6, %f7, %f8},     {%r32, %r33, %r34, %r35}, {%r42, %r43}, {%f5, %f6, %f7, %f8};\n"
"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f9, %f10, %f11, %f12},  {%r32, %r33, %r34, %r35}, {%r44, %r45}, {%f9, %f10, %f11, %f12};\n"
"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f13, %f14, %f15, %f16}, {%r32, %r33, %r34, %r35}, {%r46, %r47}, {%f13, %f14, %f15, %f16};\n"
"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f17, %f18, %f19, %f20}, {%r36, %r37, %r38, %r39}, {%r40, %r41}, {%f17, %f18, %f19, %f20};\n"
"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f21, %f22, %f23, %f24}, {%r36, %r37, %r38, %r39}, {%r42, %r43}, {%f21, %f22, %f23, %f24};\n"
"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f25, %f26, %f27, %f28}, {%r36, %r37, %r38, %r39}, {%r44, %r45}, {%f25, %f26, %f27, %f28};\n"
"    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f29, %f30, %f31, %f32}, {%r36, %r37, %r38, %r39}, {%r46, %r47}, {%f29, %f30, %f31, %f32};\n"
"\n"
"    bar.sync 0;\n"
"    add.u64 %rd11, %rd11, 32;\n"
"    add.u64 %rd12, %rd12, 32;\n"
"    add.u32 %r23, %r23, 16;\n"
"    setp.lt.u32 %p2, %r23, %r2;\n"
"    @%p2 bra K_LOOP;\n"
"\n"
"    add.u32 %r24, %r4, %r9;\n"
"    add.u32 %r24, %r24, %r11;\n"
"    add.u32 %r25, %r5, %r10;\n"
"    shl.b32 %r26, %r12, 1;\n"
"    add.u32 %r25, %r25, %r26;\n"
"    shl.b64 %rd13, %rd3, 2;\n"
"    shl.b64 %rd14, %rd13, 3;\n"
"    shl.b64 %rd15, %rd13, 4;\n"
"    cvt.u64.u32 %rd16, %r24;\n"
"    cvt.u64.u32 %rd17, %r25;\n"
"    shl.b64 %rd17, %rd17, 2;\n"
"    mad.lo.u64 %rd18, %rd16, %rd13, %rd6;\n"
"    add.u64 %rd18, %rd18, %rd17;\n"
"    add.u64 %rd19, %rd18, %rd14;\n"
"    add.u64 %rd20, %rd18, %rd15;\n"
"    add.u64 %rd21, %rd20, %rd14;\n"
"\n"
"    st.global.v2.f32 [%rd18 + 0],  {%f1, %f2};   st.global.v2.f32 [%rd19 + 0],  {%f3, %f4};\n"
"    st.global.v2.f32 [%rd18 + 32], {%f5, %f6};   st.global.v2.f32 [%rd19 + 32], {%f7, %f8};\n"
"    st.global.v2.f32 [%rd18 + 64], {%f9, %f10};  st.global.v2.f32 [%rd19 + 64], {%f11, %f12};\n"
"    st.global.v2.f32 [%rd18 + 96], {%f13, %f14}; st.global.v2.f32 [%rd19 + 96], {%f15, %f16};\n"
"    st.global.v2.f32 [%rd20 + 0],  {%f17, %f18}; st.global.v2.f32 [%rd21 + 0],  {%f19, %f20};\n"
"    st.global.v2.f32 [%rd20 + 32], {%f21, %f22}; st.global.v2.f32 [%rd21 + 32], {%f23, %f24};\n"
"    st.global.v2.f32 [%rd20 + 64], {%f25, %f26}; st.global.v2.f32 [%rd21 + 64], {%f27, %f28};\n"
"    st.global.v2.f32 [%rd20 + 96], {%f29, %f30}; st.global.v2.f32 [%rd21 + 96], {%f31, %f32};\n"
"DONE:\n"
"    ret;\n"
"}\n";

static double pc_median5(const double v[5]) {
    double a[5] = { v[0], v[1], v[2], v[3], v[4] };
    for (int i = 0; i < 5; i++) {
        for (int j = i + 1; j < 5; j++) {
            if (a[j] < a[i]) { double t = a[i]; a[i] = a[j]; a[j] = t; }
        }
    }
    return a[2];
}

static void *pc_open_cublas_lib(void) {
    const char *ov = getenv("PSIONIC_LIBCUBLAS");
    if (ov && *ov) return pc_lib_open(ov);
#ifdef _WIN32
    static const char *const paths[] = { "cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll" };
#else
    static const char *const paths[] = {
        "libcublas.so.13",
        "libcublas.so.12",
        "libcublas.so",
        "/usr/local/cuda/lib64/libcublas.so",
        "/run/opengl-driver/lib/libcublas.so",
        "/usr/lib/x86_64-linux-gnu/libcublas.so.12"
    };
#endif
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); i++) {
        void *h = pc_lib_open(paths[i]);
        if (h) return h;
    }
    return NULL;
}

PcStatus pc_probe_roofline(PcRooflineProbe *out) {
    if (!out) return PC_ARGUMENT;
    memset(out, 0, sizeof(*out));
    const double t0 = pc_now();

    PcDeviceInfo dinfo;
    memset(&dinfo, 0, sizeof(dinfo));
    PcStatus ost = pc_open(&dinfo);
    if (ost != PC_OK) {
        snprintf(out->error, sizeof(out->error), "%.255s", pc_log());
        return ost;
    }
    snprintf(out->device_name, sizeof(out->device_name), "%s", dinfo.name);
    size_t free_b = dinfo.free_bytes, total_b = dinfo.total_bytes;
    (void)pc_memory(&free_b, &total_b);
    out->usable_gpu_bytes = (int64_t)(free_b > 0 ? free_b : total_b);

    PcStream stream = NULL;
    PcEvent ev0 = NULL, ev1 = NULL;
    if (pc_stream(&stream) != PC_OK) {
        snprintf(out->error, sizeof(out->error), "%.255s", pc_log());
        return PC_DRIVER;
    }
    const int is_cc = pc_is_confidential_compute();
    if (!is_cc) {
        (void)pc_event(&ev0);
        (void)pc_event(&ev1);
    }

    PcStatus ret_st = PC_OK;
    size_t copy_bytes = (free_b >= 3221225472ULL) ? (size_t)1073741824ULL : (size_t)268435456ULL;
    out->copy_bytes = (int64_t)copy_bytes;
    PcBuffer d_src = 0, d_dst = 0;
    if (pc_alloc(copy_bytes, &d_src) != PC_OK || pc_alloc(copy_bytes, &d_dst) != PC_OK) {
        if (d_src) pc_free(d_src);
        if (d_dst) pc_free(d_dst);
        snprintf(out->error, sizeof(out->error), "%.255s", pc_log());
        ret_st = PC_MEMORY;
    } else {
        (void)pc_fill(d_src, 0x38383838u, copy_bytes / 4u, stream);
        (void)pc_fill(d_dst, 0u, copy_bytes / 4u, stream);
        (void)pc_sync_stream(stream);
        double copy_dt[5] = {0, 0, 0, 0, 0};
        for (int it = -1; it < 5 && ret_st == PC_OK; it++) {
            const double w0 = pc_now();
            if (ev0 && ev1) (void)pc_record(ev0, stream);
            if (pc_copy_d2d(d_dst, d_src, copy_bytes, stream) != PC_OK) {
                snprintf(out->error, sizeof(out->error), "%.255s", pc_log());
                ret_st = PC_DRIVER;
                break;
            }
            if (ev0 && ev1) (void)pc_record(ev1, stream);
            if (pc_sync_stream(stream) != PC_OK) {
                snprintf(out->error, sizeof(out->error), "%.255s", pc_log());
                ret_st = PC_DRIVER;
                break;
            }
            if (it >= 0) {
                double dt = 0.0;
                if (!ev0 || !ev1 || pc_event_seconds(ev0, ev1, &dt) != PC_OK || !(dt > 1e-6)) {
                    dt = pc_now() - w0;
                }
                copy_dt[it] = dt;
            }
        }
        pc_free(d_src);
        pc_free(d_dst);
        if (ret_st == PC_OK) {
            double med = pc_median5(copy_dt);
            out->bandwidth_gbs = (med > 1e-9) ? ((2.0 * (double)copy_bytes) / (med * 1e9)) : 0.0;
        }
    }

    if (ret_st == PC_OK) {
        const size_t ab_bytes = 8192ULL * 8192ULL * sizeof(uint16_t);
        const size_t c_bytes  = 8192ULL * 8192ULL * sizeof(float);
        PcBuffer dA = 0, dB = 0, dC = 0;
        if (pc_alloc(ab_bytes, &dA) != PC_OK || pc_alloc(ab_bytes, &dB) != PC_OK || pc_alloc(c_bytes, &dC) != PC_OK) {
            if (dA) pc_free(dA);
            if (dB) pc_free(dB);
            if (dC) pc_free(dC);
            snprintf(out->error, sizeof(out->error), "%.255s", pc_log());
            ret_st = PC_MEMORY;
        } else {
            (void)pc_fill(dA, 0x38383838u, ab_bytes / 4u, stream);
            (void)pc_fill(dB, 0x38383838u, ab_bytes / 4u, stream);
            (void)pc_fill(dC, 0u, c_bytes / 4u, stream);
            (void)pc_sync_stream(stream);

            typedef int (*CublasCreateFn)(void **);
            typedef int (*CublasDestroyFn)(void *);
            typedef int (*CublasSetStreamFn)(void *, void *);
            typedef int (*CublasGemmExFn)(void *, int, int, int, int, int,
                                          const void *, const void *, int, int,
                                          const void *, int, int,
                                          const void *, void *, int, int,
                                          int, int);
            void *cb_lib = pc_open_cublas_lib();
            void *cb_handle = NULL;
            CublasDestroyFn fn_destroy = NULL;
            CublasGemmExFn fn_gemm = NULL;
            int cb_compute_type = 68; /* CUBLAS_COMPUTE_32F */
            if (cb_lib) {
                CublasCreateFn fn_create = NULL;
                CublasSetStreamFn fn_stream = NULL;
                void *sc = pc_lib_symbol(cb_lib, "cublasCreate_v2");
                void *sd = pc_lib_symbol(cb_lib, "cublasDestroy_v2");
                void *ss = pc_lib_symbol(cb_lib, "cublasSetStream_v2");
                void *sg = pc_lib_symbol(cb_lib, "cublasGemmEx");
                memcpy(&fn_create, &sc, sizeof(fn_create));
                memcpy(&fn_destroy, &sd, sizeof(fn_destroy));
                memcpy(&fn_stream, &ss, sizeof(fn_stream));
                memcpy(&fn_gemm, &sg, sizeof(fn_gemm));
                if (fn_create && fn_destroy && fn_stream && fn_gemm && fn_create(&cb_handle) == 0 && cb_handle) {
                    (void)fn_stream(cb_handle, stream);
                    float alpha = 1.0f, beta = 0.0f;
                    int probe_rc = fn_gemm(cb_handle, 1 /* OP_T */, 0 /* OP_N */, 64, 64, 64,
                                           &alpha, (const void *)(uintptr_t)dB, 2 /* CUDA_R_16F */, 64,
                                           (const void *)(uintptr_t)dA, 2 /* CUDA_R_16F */, 64,
                                           &beta, (void *)(uintptr_t)dC, 0 /* CUDA_R_32F */, 64,
                                           cb_compute_type, 99 /* DEFAULT_TENSOR_OP */);
                    if (probe_rc != 0) {
                        cb_compute_type = 0; /* legacy CUDA_R_32F */
                        probe_rc = fn_gemm(cb_handle, 1, 0, 64, 64, 64,
                                           &alpha, (const void *)(uintptr_t)dB, 2, 64,
                                           (const void *)(uintptr_t)dA, 2, 64,
                                           &beta, (void *)(uintptr_t)dC, 0, 64,
                                           cb_compute_type, 99);
                    }
                    if (probe_rc != 0) {
                        fn_destroy(cb_handle);
                        cb_handle = NULL;
                    }
                    (void)pc_sync_stream(stream);
                }
            }

            PcModule fb_mod = NULL;
            PcKernel fb_kern = NULL;
            if (cb_handle) {
                snprintf(out->gemm_source, sizeof(out->gemm_source), "cublas_f16");
            } else {
                double csec = 0.0;
                PcStatus cst = pc_compile_bytes(PC_ROOFLINE_PTX_SM80, sizeof(PC_ROOFLINE_PTX_SM80),
                                                "pc_roofline_gemm.ptx", &fb_mod, &csec);
                if (cst != PC_OK || pc_kernel(fb_mod, "pc_roofline_gemm_f16", &fb_kern) != PC_OK) {
                    if (fb_mod) pc_unload(fb_mod);
                    snprintf(out->error, sizeof(out->error), "%.255s", pc_log());
                    ret_st = (cst != PC_OK) ? cst : PC_DRIVER;
                } else {
                    snprintf(out->gemm_source, sizeof(out->gemm_source), "mma_ptx_f16");
                }
            }

            const int dims[2] = { 4096, 8192 };
            double tflops_out[2] = { 0.0, 0.0 };
            for (int di = 0; di < 2 && ret_st == PC_OK; di++) {
                const int N = dims[di];
                double g_dt[5] = {0, 0, 0, 0, 0};
                for (int it = -1; it < 5; it++) {
                    const double w0 = pc_now();
                    if (ev0 && ev1) (void)pc_record(ev0, stream);
                    if (cb_handle) {
                        float alpha = 1.0f, beta = 0.0f;
                        int grc = fn_gemm(cb_handle, 1, 0, N, N, N,
                                          &alpha, (const void *)(uintptr_t)dB, 2, N,
                                          (const void *)(uintptr_t)dA, 2, N,
                                          &beta, (void *)(uintptr_t)dC, 0, N,
                                          cb_compute_type, 99);
                        if (grc != 0) {
                            note("pc_probe_roofline: cublasGemmEx(%d) failed (%d)", N, grc);
                            snprintf(out->error, sizeof(out->error), "%.255s", pc_log());
                            ret_st = PC_DRIVER;
                            break;
                        }
                    } else {
                        int64_t groups = (int64_t)(N / 64) * (int64_t)(N / 64);
                        PcArg args[4];
                        memset(args, 0, sizeof(args));
                        args[0].kind = PC_ARG_INT; args[0].i = (int64_t)N;
                        args[1].kind = PC_ARG_INT; args[1].i = (int64_t)dA;
                        args[2].kind = PC_ARG_INT; args[2].i = (int64_t)dB;
                        args[3].kind = PC_ARG_INT; args[3].i = (int64_t)dC;
                        if (pc_launch_groups(fb_kern, groups, 128, args, 4, stream) != PC_OK) {
                            snprintf(out->error, sizeof(out->error), "%.255s", pc_log());
                            ret_st = PC_DRIVER;
                            break;
                        }
                    }
                    if (ev0 && ev1) (void)pc_record(ev1, stream);
                    if (pc_sync_stream(stream) != PC_OK) {
                        snprintf(out->error, sizeof(out->error), "%.255s", pc_log());
                        ret_st = PC_DRIVER;
                        break;
                    }
                    if (it >= 0) {
                        double dt = 0.0;
                        if (!ev0 || !ev1 || pc_event_seconds(ev0, ev1, &dt) != PC_OK || !(dt > 1e-6)) {
                            dt = pc_now() - w0;
                        }
                        g_dt[it] = dt;
                    }
                }
                if (ret_st == PC_OK) {
                    double med = pc_median5(g_dt);
                    double flops = 2.0 * (double)N * (double)N * (double)N;
                    tflops_out[di] = (med > 1e-9) ? (flops / (med * 1e12)) : 0.0;
                }
            }

            if (cb_handle && fn_destroy) fn_destroy(cb_handle);
            if (cb_lib) pc_lib_close(cb_lib);
            if (fb_mod) pc_unload(fb_mod);
            pc_free(dA);
            pc_free(dB);
            pc_free(dC);
            out->peak_tflops_4k      = tflops_out[0];
            out->sustained_tflops_8k = tflops_out[1];
        }
    }

    if (ev0) pc_destroy_event(ev0);
    if (ev1) pc_destroy_event(ev1);
    pc_destroy_stream(stream);
    out->probe_ms = (pc_now() - t0) * 1e3;
    out->ok = (ret_st == PC_OK && out->bandwidth_gbs > 0.0 && out->sustained_tflops_8k > 0.0) ? 1 : 0;
    return ret_st;
}

_Static_assert(PC_GETTER_STACK_BOUND_BYTES <= PC_QUERY_STACK_BOUND_BYTES &&
               PC_QUERY_STACK_BOUND_BYTES <= PC_DRIVER_STACK_BOUND_BYTES &&
               PC_DRIVER_STACK_BOUND_BYTES <= PC_LAUNCH_STACK_BOUND_BYTES &&
               PC_LAUNCH_STACK_BOUND_BYTES <= PC_SYNC_STACK_BOUND_BYTES &&
               PC_SYNC_STACK_BOUND_BYTES <= PC_COMPILE_STACK_BOUND_BYTES,
               "CUDA host stack-bound tiers must be monotonic");
_Static_assert(PC_HOST_MAX_SELF_STACK_BYTES <= PC_SYNC_STACK_BOUND_BYTES,
               "PC_SYNC_STACK_BOUND_BYTES must cover PC_HOST_MAX_SELF_STACK_BYTES");
