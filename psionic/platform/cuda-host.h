/* Device effects for Coax-generated CUDA kernels: load the driver, load
   precompiled PTX / .ptxb multi-arch bundles directly or compile generated
   CUDA C with NVRTC, move bytes, launch, wait. No arithmetic or scheduling
   decisions live here; Coax makes them. Both libraries are opened at run time
   (dlopen on Linux, LoadLibraryA on Windows), so a build needs no CUDA headers
   and a machine without an NVIDIA driver reports PC_ABSENT. */
#ifndef PSIONIC_CUDA_HOST_H
#define PSIONIC_CUDA_HOST_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Multi-architecture precompiled PTX bundle (.ptxb) little-endian format:
   Header (16 bytes):
     [0..5]   magic[6]   = "PSPTX1" (0x50 0x53 0x50 0x54 0x58 0x31)
     [6..7]   version    = uint16_t (1)
     [8..11]  count      = uint32_t (number of architecture entries, 1..1024)
     [12..15] reserved   = uint32_t (0)
   Entry headers (count * 56 bytes, immediately following header):
     [0..3]   sm_arch    = uint32_t (compute arch, e.g. 75, 80, 86, 89, 90, 100, 120)
     [4..7]   flags      = uint32_t (0 = PTX virtual slice, 1 = native ELF CUBIN slice)
     [8..15]  offset     = uint64_t (byte offset from bundle start to payload, 8-byte aligned)
     [16..23] byte_len   = uint64_t (payload byte length, excluding trailing NUL for PTX)
     [24..55] sha256[32] = SHA-256 digest of data[offset .. offset + byte_len)
   Payloads:
     PTX entries (flags == 0) are followed by a NUL byte at data[offset + byte_len] == 0x00.
     CUBIN entries (flags == 1) hold native ELF SASS images loaded directly via cuModuleLoadDataEx
     in < 50 ms with zero PTX JIT when sm_arch == device_sm. */
#define PC_PTXB_MAGIC      "PSPTX1"
#define PC_PTXB_MAGIC_LEN  6u
#define PC_PTXB_VERSION    1u
#define PC_PTXB_HEADER_LEN 16u
#define PC_PTXB_ENTRY_LEN  56u
#define PC_PTXB_MAX_COUNT  1024u
#define PC_PTXB_FLAG_PTX   0u
#define PC_PTXB_FLAG_CUBIN 1u

typedef enum {
    PC_OK = 0,
    PC_ABSENT = 1,    /* no driver library or no device */
    PC_NO_NVRTC = 2,  /* the driver is present but NVRTC is not */
    PC_COMPILE = 3,   /* NVRTC refused the source; see pc_log */
    PC_DRIVER = 4,    /* a driver call failed; see pc_log */
    PC_ARGUMENT = 5,  /* the host was asked for something malformed */
    PC_MEMORY = 6     /* an allocation failed */
} PcStatus;

typedef uint64_t PcBuffer; /* a device address */
typedef void *PcModule;
typedef void *PcKernel;
typedef void *PcStream;
typedef void *PcEvent;

/* CUDA Driver API CUdevice_attribute ordinals queried via cuDeviceGetAttribute (cuda.h ABI). */
#define PC_CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK       1
#define PC_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK 8
#define PC_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT        16
#define PC_CU_DEVICE_ATTRIBUTE_INTEGRATED                  18
#define PC_CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE           36
#define PC_CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH     37
#define PC_CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE               38
#define PC_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR    75
#define PC_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR    76
#define PC_CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH          95
#define PC_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_OPTIN     97

typedef struct {
    int major, minor, sms;
    char name[128];
    size_t free_bytes, total_bytes;
    int driver_version;
    int max_threads;      /* attribute 1: threads per block */
    int max_shared;       /* attribute 8: shared bytes per block */
    int l2_bytes;         /* attribute 38 (CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE): L2 cache size in bytes */
    int mem_clock_khz;    /* attribute 36: peak memory clock in kHz (0 if unavailable) */
    int mem_bus_bits;     /* attribute 37: memory bus width in bits */
    int coop_launch;      /* attribute 95: 1 if cuLaunchCooperativeKernel supported */
    int integrated;       /* attribute 18 (CU_DEVICE_ATTRIBUTE_INTEGRATED): 1 on unified-RAM iGPU/SoC (e.g. GB10) */
    int max_shared_optin; /* attribute 97: max opt-in dynamic shared bytes per block */
} PcDeviceInfo;

/* Kernel arguments, in parameter order after the work-item count. */
typedef enum { PC_ARG_INT = 0, PC_ARG_U32 = 1, PC_ARG_F32 = 2, PC_ARG_F64 = 3, PC_ARG_VIEW = 4 } PcArgKind;
typedef struct {
    PcArgKind kind;
    int64_t i;      /* INT, U32 */
    double f;       /* F32, F64 */
    PcBuffer data;  /* VIEW: device address of element 0 */
    int64_t count;  /* VIEW: elements */
} PcArg;

PcStatus pc_open(PcDeviceInfo *info);
/* Reset primary CUDA context (and Confidential Computing SPDM session keys) when idle. */
PcStatus pc_reset_context(void);
const char *pc_log(void); /* the last error or compiler log */
PcStatus pc_memory(size_t *free_bytes, size_t *total_bytes);
int pc_has_nvrtc(void); /* 1 if NVRTC runtime library is loadable, 0 otherwise */

/* Load a precompiled .ptxb multi-arch PTX bundle, raw .ptx text (zero NVRTC),
   or compile generated CUDA C (coax cuda output) via PTX cache + NVRTC.
   Use pc_compile_bytes() for binary buffers (such as .ptxb containing NULs);
   pc_compile() delegates directly to pc_compile_bytes(). */
PcStatus pc_compile_bytes(const void *data, size_t length, const char *name, PcModule *module, double *seconds);
PcStatus pc_compile(const char *source, size_t length, const char *name, PcModule *module, double *seconds);
PcStatus pc_kernel(PcModule module, const char *name, PcKernel *kernel);
PcStatus pc_unload(PcModule module);

PcStatus pc_alloc(size_t bytes, PcBuffer *buffer);
PcStatus pc_free(PcBuffer buffer);
PcStatus pc_host_alloc(size_t bytes, void **pinned);
PcStatus pc_host_free(void *pinned);
PcStatus pc_upload(PcBuffer dst, const void *src, size_t bytes, PcStream stream);
PcStatus pc_download(void *dst, PcBuffer src, size_t bytes, PcStream stream);
PcStatus pc_copy_d2d(PcBuffer dst, PcBuffer src, size_t bytes, PcStream stream);
PcStatus pc_fill(PcBuffer dst, uint32_t value, size_t words, PcStream stream);

PcStatus pc_stream(PcStream *stream);
PcStatus pc_event(PcEvent *event);
PcStatus pc_destroy_stream(PcStream stream);
PcStatus pc_destroy_event(PcEvent event);
/* Explicit linear graph: node indices are insertion order. Calls require
   exclusive host access; caller waits before replacing or freeing a program. */
typedef void *PcProgram;
PcStatus pc_program_create(size_t capacity,PcProgram *program);
PcStatus pc_program_add(PcProgram p,PcKernel kernel,int64_t items,int block,const PcArg *args,int count);
PcStatus pc_program_ready(PcProgram p);
PcStatus pc_program_set(PcProgram p,size_t node,PcKernel kernel,int64_t items,int block,const PcArg *args,int count);
PcStatus pc_program_replay(PcProgram p,PcStream stream);
PcStatus pc_program_free(PcProgram p);
typedef void *PcGraph;
/* Recorded launch replay: everything issued to `stream` between begin and end
   (and to streams joined to it by events) becomes one replayable graph. */
#define PC_GRAPH_INSTANTIATE_AUTO_FREE_ON_LAUNCH 0x01ULL
#define PC_GRAPH_SKIP_EMPTY                      (1ULL << 62)
PcStatus pc_capture_begin(PcStream stream);
PcStatus pc_capture_end(PcStream stream, PcGraph *graph);
PcStatus pc_capture_end_ex(PcStream stream, uint64_t instantiate_flags, PcGraph *graph, size_t *out_num_nodes);
PcStatus pc_capture_abort(PcStream stream);
PcStatus pc_replay(PcGraph graph, PcStream stream);
PcStatus pc_graph_free(PcGraph graph);
int      pc_device_ordinal(void);
/* Trims unused stream-ordered default mempool memory before cuGraphInstantiate (no-op during active capture). */
PcStatus pc_empty_cache(void);
/* Trims unused reserved CUDA graph memory back to the OS/driver when idle. */
PcStatus pc_trim_graph_mem(void);
PcStatus pc_record(PcEvent event, PcStream stream);
PcStatus pc_wait(PcStream stream, PcEvent event);
PcStatus pc_event_seconds(PcEvent start, PcEvent end, double *seconds);
PcStatus pc_sync_stream(PcStream stream);
PcStatus pc_sync(void);
/* Chapter 99: how many times pc_sync_stream and pc_sync have blocked the host. */
uint64_t pc_waits(void);

/* items work items in blocks of block threads (1..1024). */
PcStatus pc_launch(PcKernel kernel, int64_t items, int block, const PcArg *args, int count, PcStream stream);
/* A warp kernel: `warps` work items of 32 lanes each; block is a multiple of 32. */
PcStatus pc_launch_warps(PcKernel kernel, int64_t warps, int block, const PcArg *args, int count, PcStream stream);
/* A group kernel (`for thread: 0..<T` loops): `groups` work items, each one
   block of `threads` = T threads (a multiple of 32 from 32 to 1024). */
PcStatus pc_launch_groups(PcKernel kernel, int64_t groups, int threads, const PcArg *args, int count, PcStream stream);
PcStatus pc_launch_groups_smem(PcKernel kernel, int64_t groups, int threads, unsigned int smem_bytes, const PcArg *args, int count, PcStream stream);
/* Opt in a kernel to >48 KiB dynamic shared memory (CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES). */
PcStatus pc_set_kernel_max_smem(PcKernel kernel, unsigned int smem_bytes);
/* Highest compiled CUDA arch (major*100 + minor*10, e.g. 900, 1200, 1210) of the most recently loaded user PcModule. */
int      pc_highest_compiled_arch(void);
/* Maximum resident cooperative CTA count (`sms * active_blocks_per_sm`), or 0 if unsupported. */
int pc_max_coop_groups(PcKernel kernel, int threads);
/* Launches `groups` cooperative CTAs of `threads` threads via cuLaunchCooperativeKernel. */
PcStatus pc_launch_coop_groups(PcKernel kernel, int64_t groups, int threads, const PcArg *args, int count, PcStream stream);
/* A monotonic clock in seconds, for timing host waits on either system. */
double pc_seconds(void);
/* Returns 1 when PC_PASS_PROF=1 is capturing CUevent kernel timings on the current pass. */
int pc_prof_active(void);
/* RC-04: Programmatic Dependent Launch (PDL) via cuLaunchKernelEx (sm_90a / sm_120a, CUDA 12+). */
void pc_set_pdl(int enabled);
int  pc_pdl_enabled(void);
/* RC-02: Pin [base, base + bytes) in persisting L2 window on stream (CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW). */
PcStatus pc_stream_pin_l2(PcStream stream, PcBuffer base, size_t bytes, float hit_ratio);
/* RC-04: Returns 1 when driver exports CUDA 12.4+/12.8+ conditional graph handles (cuGraphConditionalHandleCreate). */
int  pc_has_conditional_graph(void);

/* NVIDIA Confidential Computing (CC / Protected PCIe) runtime hygiene (#1267):
   100% self-contained in cuda-host.c so standalone cuda-host.c builds need no extra objects. */
int      pc_parse_cc_override(const char *value, int *out_enabled);
int      pc_is_confidential_compute(void);
void     pc_cc_reset_for_test(void);
int      pc_host_is_pageable(const void *ptr);
PcStatus pc_event_sync_raw(PcEvent event);
PcStatus pc_stream_sync_raw(PcStream stream);
PcStatus pc_download_raw(void *dst, PcBuffer src, size_t bytes, PcStream stream);
int      pc_in_capture(void);
PcStatus pc_record_globaltimer(PcBuffer dst_u64, int slot, PcStream stream);
PcStatus pc_verify_no_ptx_jit(void);
int      pc_ptx_jit_fallback_count(void);
int      pc_native_cubin_load_count(void);

/* ---- SYB-01 (`psionic#1282`): Hardware Copy-Bandwidth & Sustained GEMM Roofline Microprobe ---- */
typedef struct {
    int     ok;
    char    device_name[128];
    char    gemm_source[32];    /* "cublas_f16" or "mma_ptx_f16" */
    int64_t copy_bytes;         /* Per-buffer D2D copy bytes (1 GiB default; 2x traffic/iter) */
    int64_t usable_gpu_bytes;   /* Usable CUDA VRAM budget in bytes */
    double  bandwidth_gbs;      /* Median 5-iter D2D copy bandwidth in GB/s (10^9 B/s) */
    double  peak_tflops_4k;     /* Median 5-iter 4096^3 FP16->FP32 GEMM in TFLOP/s (10^12 FLOP/s) */
    double  sustained_tflops_8k;/* Median 5-iter 8192^3 FP16->FP32 GEMM in TFLOP/s (10^12 FLOP/s) */
    double  probe_ms;           /* End-to-end probe wall time in milliseconds */
    char    error[256];
} PcRooflineProbe;

PcStatus pc_probe_roofline(PcRooflineProbe *out);

/* ---- SYB-07 (`psionic#1286`): Identity-Keyed Persistent Binary Cache & Low-RAM Compile Throttle ---- */
int    pc_last_kernel_cache_hit(void);
double pc_last_compile_ms(void);
int    pc_last_compile_workers(void);

/* ---- PBD-07 (`psionic#1291`): Zero-Register-Spill Gate & Bounded 120s Cache Lock ---- */
typedef struct {
    int  total_kernels;
    int  spilling_kernels;
    int  waived_kernels;
    int  unwaived_spilling_kernels;
    int  max_regs;
    int  max_smem_bytes;
    int  max_cmem_bytes;
    int  total_spill_stores_bytes;
    int  total_spill_loads_bytes;
    int  total_stack_frame_bytes;
    int  first_bad_regs;
    int  first_bad_spill_stores;
    int  first_bad_spill_loads;
    int  first_bad_stack_frame;
    char first_bad_kernel[128];
} PcSpillSummary;

int      pc_cache_timeout_fallbacks(void);
void     pc_get_spill_summary(PcSpillSummary *out);
PcStatus pc_verify_ptxas_log_zero_spill(const char *log_text, size_t log_len,
                                        int strict_gate, PcSpillSummary *out_summary);

/* Static stack-frame upper bounds (bytes, verified via -fstack-usage with zero
   VLAs/alloca; mirrored in psionic/lib/device/host-shims-stack.coax).
   Largest self-frames in cuda-host.c: load_nvrtc (~16.6 KiB), pc_capture_abort
   (~16.5 KiB), pc_prof_flush (~10.7 KiB), pc_compile_bytes (~8.2 KiB). */
#define PC_HOST_MAX_SELF_STACK_BYTES   20480u
#define PC_GETTER_STACK_BOUND_BYTES     1024u
#define PC_QUERY_STACK_BOUND_BYTES      4096u
#define PC_DRIVER_STACK_BOUND_BYTES     8192u
#define PC_LAUNCH_STACK_BOUND_BYTES    16384u
#define PC_SYNC_STACK_BOUND_BYTES      32768u
#define PC_COMPILE_STACK_BOUND_BYTES   65536u

#ifdef __cplusplus
}
#endif

#endif
