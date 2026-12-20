/* Device effects for Coax-generated Metal compute kernels (see metal-host.h).
   Build with -fobjc-arc -framework Metal -framework Foundation. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <crt_externs.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include "metal-host.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "metal-guard.generated.c"

static char log_text[8192];
static void note(const char *fmt, ...) { va_list ap; va_start(ap, fmt); vsnprintf(log_text, sizeof log_text, fmt, ap); va_end(ap); }
const char *pm_log(void) { return log_text; }

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLFence> m3_queue_fence;
static int m3_fence_armed = 0;
/* Every live buffer: a kernel reaches buffers by address, so each encoder
   makes all of them resident. */
static NSMutableArray<id<MTLBuffer>> *live;
static NSMutableArray<id<MTLBuffer>> *live_ro;
static id<MTLBuffer> shared_errors;
static __unsafe_unretained id<MTLResource> *live_cache;
static NSUInteger live_cache_cap;
static __unsafe_unretained id<MTLResource> *live_ro_cache;
static NSUInteger live_ro_cache_cap;
static int live_dirty = 1;

typedef void (*ImpSetPSO)(id, SEL, id<MTLComputePipelineState>);
typedef void (*ImpSetBytes)(id, SEL, const void *, NSUInteger, NSUInteger);
typedef void (*ImpDispatchTG)(id, SEL, MTLSize, MTLSize);
typedef void (*ImpBarrier)(id, SEL, MTLBarrierScope);

/* Metal 4 fast path (macOS 26+): persistent residency set, double-buffered zero-copy
   argument rings and command allocators/buffers/argument tables (bypassed if PM_METAL3=1 or PM_PASS_PROF). */
static int m4_enabled = 0;
#if defined(__MAC_26_0)
API_AVAILABLE(macos(26.0)) static id<MTL4CommandQueue> m4_queue;
API_AVAILABLE(macos(26.0)) static id<MTL4CommandAllocator> m4_alloc[2];
API_AVAILABLE(macos(26.0)) static id<MTL4CommandBuffer> m4_cb[2];
API_AVAILABLE(macos(26.0)) static id<MTL4ArgumentTable> m4_at[2];
API_AVAILABLE(macos(26.0)) static MTL4CommitOptions *m4_commit_opts[2];
API_AVAILABLE(macos(15.0)) static id<MTLResidencySet> m4_res;
static id<MTLBuffer> m4_arg_ring[2];
static id<MTLBuffer> m4_errors[2];
static uint8_t *m4_arg_ptr[2];
static uint64_t m4_arg_gpu[2];
static size_t m4_arg_cap;
static size_t m4_arg_off[2];
static double m4_t_submit[2];
static double m4_t_last_done = 0.0;
static id<MTLSharedEvent> m4_ev;
static uint64_t m4_ev_val = 0;
static uint64_t m4_recovered_ev_floor = 0;
static uint64_t m4_slot_injected_ticket[2] = {0, 0};
static int m4_slot_has_err[2] = {0, 0};
static char m4_slot_err_msg[2][256];
static int m4_res_dirty = 1;
typedef void (*ImpM4SetAddr)(id, SEL, MTLGPUAddress, NSUInteger);
typedef void (*ImpM4Barrier)(id, SEL, uint64_t, uint64_t, uint64_t);
static ImpM4SetAddr m4_fn_set_addr;
static ImpSetPSO m4_fn_set_pso;
static ImpDispatchTG m4_fn_dispatch_tg;
static ImpDispatchTG m4_fn_dispatch_threads;
static ImpM4Barrier m4_fn_barrier;
#endif

/* AC-09 (`psionic#1280`): Queue/residency recovery state, fault injection & self-queue event guard */
enum {
    PM_QUEUE_KIND_NONE = 0,
    PM_QUEUE_KIND_M3   = 1, /* `queue` (MTLCommandQueue) */
    PM_QUEUE_KIND_M4   = 2  /* `m4_queue` (MTL4CommandQueue) */
};
static uint64_t pm_queue_gen = 1;
static uint64_t pm_recover_cnt = 0;
static int      pm_queue_poisoned = 0;
static int      pm_inject_fault_pending = 0;
static int      pm_env_fault_latched = 0;
static int      pm_env_fault_countdown = 0;
static uint64_t pm_user_alloc_cnt = 0;
static uint64_t pm_self_waits_encoded = 0;
static uint64_t pm_self_waits_elided = 0;
static pthread_mutex_t pm_guard_mu = PTHREAD_MUTEX_INITIALIZER;

static int pm_consume_injected_fault_once(void) {
    const char *ev = getenv("PSIONIC_METAL_INJECT_CB_FAULT_ONCE");
    if (!ev || ev[0] == '\0' || ev[0] == '0') {
        __atomic_store_n(&pm_env_fault_latched, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&pm_env_fault_countdown, 0, __ATOMIC_RELEASE);
    } else {
        int want = atoi(ev);
        if (want > 0) {
            if (__atomic_exchange_n(&pm_env_fault_latched, 1, __ATOMIC_SEQ_CST) == 0) {
                __atomic_store_n(&pm_env_fault_countdown, want, __ATOMIC_SEQ_CST);
            }
            if (__atomic_load_n(&pm_env_fault_countdown, __ATOMIC_SEQ_CST) > 0) {
                if (__atomic_sub_fetch(&pm_env_fault_countdown, 1, __ATOMIC_SEQ_CST) == 0) {
                    return 1;
                }
            }
        }
    }
    return __atomic_exchange_n(&pm_inject_fault_pending, 0, __ATOMIC_SEQ_CST);
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

static PmStatus pm_rebuild_queues_locked(int is_recovery);

PmStatus pm_memory(PmDeviceInfo *info) {
    if (!device) return PM_ABSENT;
    info->working_set_bytes = (size_t)device.recommendedMaxWorkingSetSize;
    info->max_buffer_bytes = (size_t)device.maxBufferLength;
    info->allocated_bytes = (size_t)device.currentAllocatedSize;
    return PM_OK;
}

PmStatus pm_open(PmDeviceInfo *info) {
    @autoreleasepool {
        pthread_mutex_lock(&pm_guard_mu);
        if (!device) {
            device = MTLCreateSystemDefaultDevice();
            if (!device) {
                pthread_mutex_unlock(&pm_guard_mu);
                note("no Metal device");
                return PM_ABSENT;
            }
            live = [NSMutableArray array];
            live_ro = [NSMutableArray array];
            PmStatus qst = pm_rebuild_queues_locked(0);
            if (qst != PM_OK) {
                pthread_mutex_unlock(&pm_guard_mu);
                return qst;
            }
        }
        pthread_mutex_unlock(&pm_guard_mu);
        memset(info, 0, sizeof *info);
        snprintf(info->name, sizeof info->name, "%s", device.name.UTF8String);
        info->unified_memory = device.hasUnifiedMemory ? 1 : 0;
        for (int n = 10; n >= 1; n--) {
            if ([device supportsFamily:(MTLGPUFamily)(MTLGPUFamilyApple1 + n - 1)]) { info->apple_family = n; break; }
        }
        return pm_memory(info);
    }
}

typedef struct {
    void *lib;                 /* __bridge_retained id<MTLLibrary> */
    void *archive;             /* __bridge_retained id<MTLBinaryArchive> (optional) */
    char cache_path[640];
    uint8_t identity_key32[32];
    uint32_t arch_code;
    uint64_t driver_stamp;
    double lib_compile_ms;
    int lib_ms_pending;
    int archive_from_disk;
    int is_internal;
} PmModuleImpl;

static void pm_query_host_metrics(int64_t *out_ram, int64_t *out_wired, int64_t *out_comp, int64_t *out_disk_free);
static int64_t pm_env_i64(const char *name, int64_t fallback);
static int64_t pm_proc_allocated_bytes;

/* ---- SYB-07 (`psionic#1286`): PSKCACH1 Authenticated Binary Cache & Low-RAM Compile Guard ----
   Bit-for-bit implementation of #authority psionic/lib/cache-security.coax (cs_kcache_*) and
   #authority psionic/lib/memory-budget.coax (mb_plan_compile_workers) with static linkage so
   standalone metal-host.m builds have zero external object dependencies or symbol collisions. */

#define PM_KC_HDR_PLAIN   104u
#define PM_KC_HDR_TOTAL   136u
#define PM_KC_BACKEND_MTL 2
#define PM_KC_KIND_ARCH   3
#define PM_KC_MAX_PAYLOAD (536870912ULL)
#define PM_MB_LOW_RAM_BYTES (8589934592LL)
#define PM_MB_MAX_HOST_BYTES (17592186044416LL)

static pthread_mutex_t pm_kcache_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t pm_compile_serial_mu = PTHREAD_MUTEX_INITIALIZER;
static int      pm_g_last_cache_hit = 0;
static double   pm_g_last_compile_ms = 0.0;
static int      pm_g_last_compile_workers = 1;
static uint32_t pm_g_kcache_tmp_seq = 0;
static int      pm_g_cache_timeout_fallbacks = 0;
static PmSpillSummary pm_g_last_spill_summary;

int pm_cache_timeout_fallbacks(void) {
    return __atomic_load_n(&pm_g_cache_timeout_fallbacks, __ATOMIC_RELAXED);
}

void pm_get_spill_summary(PmSpillSummary *out) {
    if (!out) return;
    pthread_mutex_lock(&pm_kcache_mu);
    *out = pm_g_last_spill_summary;
    pthread_mutex_unlock(&pm_kcache_mu);
}

static void pm_store_spill_summary(const PmSpillSummary *s) {
    if (!s) return;
    pthread_mutex_lock(&pm_kcache_mu);
    pm_g_last_spill_summary = *s;
    pthread_mutex_unlock(&pm_kcache_mu);
}

#define PM_KC_DEFAULT_TIMEOUT_MS 120000LL
#define PM_KC_MAX_TIMEOUT_MS     600000LL
#define PM_KC_MAX_BACKOFF_SHIFT  6
#define PM_KC_LOCK_ACQUIRED      0
#define PM_KC_LOCK_RETRY         1
#define PM_KC_LOCK_FAIL_OPEN     2
#define PM_KC_ERR_NONE           0
#define PM_KC_ERR_WOULDBLOCK     1
#define PM_KC_ERR_INTR           2
#define PM_KC_ERR_IO_OR_SPACE    3

static int64_t pm_kc_clamp_timeout_ms(int64_t requested_ms) {
    if (requested_ms <= 0) return PM_KC_DEFAULT_TIMEOUT_MS;
    if (requested_ms < PM_KC_MAX_TIMEOUT_MS) return requested_ms;
    return PM_KC_MAX_TIMEOUT_MS;
}

static int pm_kc_lock_step(int err_kind, int64_t elapsed_ms, int64_t req_timeout_ms,
                           int attempt, int64_t *out_sleep_ms) {
    if (!out_sleep_ms) return PM_KC_LOCK_FAIL_OPEN;
    *out_sleep_ms = 0;
    if (elapsed_ms < 0 || attempt < 0) return PM_KC_LOCK_FAIL_OPEN;
    if (err_kind == PM_KC_ERR_NONE) return PM_KC_LOCK_ACQUIRED;
    if (err_kind != PM_KC_ERR_WOULDBLOCK && err_kind != PM_KC_ERR_INTR) return PM_KC_LOCK_FAIL_OPEN;
    int64_t limit_ms = pm_kc_clamp_timeout_ms(req_timeout_ms);
    if (elapsed_ms >= limit_ms) return PM_KC_LOCK_FAIL_OPEN;
    if (err_kind == PM_KC_ERR_INTR) return PM_KC_LOCK_RETRY;
    int shift = attempt < PM_KC_MAX_BACKOFF_SHIFT ? attempt : PM_KC_MAX_BACKOFF_SHIFT;
    int64_t backed_ms = (int64_t)(1u << (unsigned)shift);
    int64_t rem_ms = limit_ms - elapsed_ms;
    *out_sleep_ms = backed_ms < rem_ms ? backed_ms : rem_ms;
    return PM_KC_LOCK_RETRY;
}

static int64_t pm_kc_mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000L);
}

static int pm_kc_is_io_err(int err_no) {
    return err_no == EIO || err_no == EROFS || err_no == ENOSPC ||
           err_no == EDQUOT || err_no == EACCES || err_no == EPERM;
}

static void pm_kc_record_fallback(const char *reason, int err_no, int64_t timeout_ms, const char *path) {
    int total = __atomic_add_fetch(&pm_g_cache_timeout_fallbacks, 1, __ATOMIC_RELAXED);
    fprintf(stderr,
            "[psionic-kcache] WARN backend=metal event=cache_fail_open reason=%s errno=%d timeout_ms=%lld fallbacks=%d path=%s\n",
            reason ? reason : "unknown", err_no, (long long)timeout_ms, total, (path && path[0]) ? path : "-");
}

static int pm_kc_lock_manifest(const char *cache_path, int exclusive, int *out_bypass) {
    if (out_bypass) *out_bypass = 0;
    if (!cache_path || !cache_path[0]) return -1;
    const char *slash = strrchr(cache_path, '/');
    if (!slash || slash == cache_path) return -1;
    size_t dlen = (size_t)(slash - cache_path);
    char lock_path[704];
    if (dlen + 16u >= sizeof lock_path) return -1;
    memcpy(lock_path, cache_path, dlen);
    snprintf(lock_path + dlen, sizeof lock_path - dlen, "/manifest.lock");

    int64_t req_ms = pm_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0);
    int64_t limit_ms = pm_kc_clamp_timeout_ms(req_ms);
    int lfd = open(lock_path, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (lfd < 0) {
        int e = errno;
        if (pm_kc_is_io_err(e)) {
            pm_kc_record_fallback("io_error", e, limit_ms, lock_path);
            if (out_bypass) *out_bypass = 1;
        }
        return -1;
    }
    int64_t t0_ms = pm_kc_mono_ms();
    int attempt = 0;
    for (;;) {
        int op = (exclusive ? LOCK_EX : LOCK_SH) | LOCK_NB;
        int rc = flock(lfd, op);
        int e = (rc == 0) ? 0 : errno;
        int kind = PM_KC_ERR_IO_OR_SPACE;
        if (rc == 0) kind = PM_KC_ERR_NONE;
        else if (e == EWOULDBLOCK || e == EAGAIN) kind = PM_KC_ERR_WOULDBLOCK;
        else if (e == EINTR) kind = PM_KC_ERR_INTR;

        int64_t elapsed_ms = pm_kc_mono_ms() - t0_ms;
        if (elapsed_ms < 0) elapsed_ms = 0;
        int64_t sleep_ms = 0;
        int act = pm_kc_lock_step(kind, elapsed_ms, req_ms, attempt, &sleep_ms);
        if (act == PM_KC_LOCK_ACQUIRED) return lfd;
        if (act == PM_KC_LOCK_FAIL_OPEN) {
            close(lfd);
            pm_kc_record_fallback(kind == PM_KC_ERR_WOULDBLOCK || kind == PM_KC_ERR_INTR ? "lock_timeout" : "io_error",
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
        if (kind == PM_KC_ERR_WOULDBLOCK) attempt++;
    }
}

static void pm_kc_unlock_manifest(int lfd) {
    if (lfd >= 0) {
        (void)flock(lfd, LOCK_UN);
        close(lfd);
    }
}

/* ---- PBD-07 (`psionic#1291`): Metal 4 AGX Binary Archive Zero-Spill Verifier ----
   Mirrors #authority psionic/lib/kernel-spill-policy.coax (KSP_POLICY_VERSION = 1). */
typedef struct {
    const char *kernel;
    int         max_bytes;
    const char *reason;
} PmSpillWaiver;

static const PmSpillWaiver pm_k_spill_waivers[] = {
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

static int pm_env_truthy(const char *name) {
    const char *v = getenv(name);
    if (!v || !v[0]) return 0;
    return (strcmp(v, "1") == 0 || strcasecmp(v, "true") == 0 ||
            strcasecmp(v, "yes") == 0 || strcasecmp(v, "on") == 0) ? 1 : 0;
}

static int pm_strict_spill_gate_enabled(void) {
    return pm_env_truthy("PSIONIC_STRICT_SPILL_GATE") || pm_env_truthy("PSIONIC_ASSERT_ZERO_SPILL");
}

static int pm_spill_audit_enabled(void) {
    return pm_strict_spill_gate_enabled() || (getenv("PM_VERBOSE") != NULL);
}

static int pm_ksp_lookup_waiver(const char *kernel_name) {
    size_t n = sizeof(pm_k_spill_waivers) / sizeof(pm_k_spill_waivers[0]);
    for (size_t i = 0; i < n; i++) {
        if (pm_k_spill_waivers[i].reason && pm_k_spill_waivers[i].reason[0] &&
            pm_k_spill_waivers[i].max_bytes > 0 &&
            strcmp(kernel_name, pm_k_spill_waivers[i].kernel) == 0) {
            return pm_k_spill_waivers[i].max_bytes;
        }
    }
    return 0;
}

static uint16_t pm_rd_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static int32_t pm_rd_i32_le(const uint8_t *p) {
    uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return (int32_t)u;
}
static uint32_t pm_rd_u32_be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}
static uint64_t pm_rd_u64_be(const uint8_t *p) {
    return ((uint64_t)pm_rd_u32_be(p) << 32) | (uint64_t)pm_rd_u32_be(p + 4);
}

int pm_last_kernel_cache_hit(void) {
    pthread_mutex_lock(&pm_kcache_mu);
    int v = pm_g_last_cache_hit;
    pthread_mutex_unlock(&pm_kcache_mu);
    return v;
}

double pm_last_compile_ms(void) {
    pthread_mutex_lock(&pm_kcache_mu);
    double v = pm_g_last_compile_ms;
    pthread_mutex_unlock(&pm_kcache_mu);
    return v;
}

int pm_last_compile_workers(void) {
    pthread_mutex_lock(&pm_kcache_mu);
    int v = pm_g_last_compile_workers;
    pthread_mutex_unlock(&pm_kcache_mu);
    return v;
}

static void pm_record_compile_telemetry(int hit, double compile_ms, int workers) {
    pthread_mutex_lock(&pm_kcache_mu);
    pm_g_last_cache_hit = hit ? 1 : 0;
    pm_g_last_compile_ms = compile_ms >= 0.0 ? compile_ms : 0.0;
    pm_g_last_compile_workers = workers >= 1 ? workers : 1;
    pthread_mutex_unlock(&pm_kcache_mu);
}

typedef struct {
    uint32_t h[8];
    uint8_t  buf[64];
    uint64_t total;
    size_t   used;
} PmSha256Ctx;

static uint32_t pm_rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

static void pm_sha256_compress(uint32_t st[8], const uint8_t blk[64]) {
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
        uint32_t s0 = pm_rotr32(w[i - 15], 7) ^ pm_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = pm_rotr32(w[i - 2], 17) ^ pm_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], gv = st[6], hv = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = pm_rotr32(e, 6) ^ pm_rotr32(e, 11) ^ pm_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & gv);
        uint32_t t1 = hv + S1 + ch + k[i] + w[i];
        uint32_t S0 = pm_rotr32(a, 2) ^ pm_rotr32(a, 13) ^ pm_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        hv = gv; gv = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += gv; st[7] += hv;
}

static void pm_sha256_init(PmSha256Ctx *ctx) {
    ctx->h[0] = 0x6a09e667u; ctx->h[1] = 0xbb67ae85u; ctx->h[2] = 0x3c6ef372u; ctx->h[3] = 0xa54ff53au;
    ctx->h[4] = 0x510e527fu; ctx->h[5] = 0x9b05688cu; ctx->h[6] = 0x1f83d9abu; ctx->h[7] = 0x5be0cd19u;
    ctx->total = 0;
    ctx->used = 0;
}

static void pm_sha256_update(PmSha256Ctx *ctx, const void *data, size_t len) {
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
            pm_sha256_compress(ctx->h, ctx->buf);
            ctx->used = 0;
        }
    }
    while (len >= 64u) {
        pm_sha256_compress(ctx->h, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0) {
        memcpy(ctx->buf, p, len);
        ctx->used = len;
    }
}

static void pm_sha256_final(PmSha256Ctx *ctx, uint8_t out[32]) {
    uint8_t pad[128];
    memset(pad, 0, sizeof pad);
    if (ctx->used > 0) memcpy(pad, ctx->buf, ctx->used);
    pad[ctx->used] = 0x80u;
    size_t blocks = (ctx->used + 1u + 8u <= 64u) ? 1u : 2u;
    uint64_t bits = ctx->total * 8ULL;
    size_t lpos = blocks * 64u - 8u;
    for (int i = 0; i < 8; i++) pad[lpos + (size_t)i] = (uint8_t)(bits >> (56 - i * 8));
    pm_sha256_compress(ctx->h, pad);
    if (blocks == 2u) pm_sha256_compress(ctx->h, pad + 64u);
    for (int i = 0; i < 8; i++) {
        out[i * 4 + 0] = (uint8_t)(ctx->h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(ctx->h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(ctx->h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)ctx->h[i];
    }
}

static void pm_sha256_oneshot(const void *data, size_t len, uint8_t out[32]) {
    PmSha256Ctx c;
    pm_sha256_init(&c);
    if (len > 0) pm_sha256_update(&c, data, len);
    pm_sha256_final(&c, out);
}

static void pm_hmac_sha256(const uint8_t *key, size_t key_len, const void *msg, size_t msg_len, uint8_t out[32]) {
    uint8_t k0[64], pad[64], inner[32];
    memset(k0, 0, sizeof k0);
    if (key_len > 64u) pm_sha256_oneshot(key, key_len, k0);
    else if (key_len > 0) memcpy(k0, key, key_len);
    for (int i = 0; i < 64; i++) pad[i] = k0[i] ^ 0x36u;
    PmSha256Ctx c;
    pm_sha256_init(&c);
    pm_sha256_update(&c, pad, 64u);
    if (msg_len > 0) pm_sha256_update(&c, msg, msg_len);
    pm_sha256_final(&c, inner);
    for (int i = 0; i < 64; i++) pad[i] = k0[i] ^ 0x5cu;
    pm_sha256_init(&c);
    pm_sha256_update(&c, pad, 64u);
    pm_sha256_update(&c, inner, 32u);
    pm_sha256_final(&c, out);
}

static void pm_wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu); p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu); p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void pm_wr_u64_le(uint8_t *p, uint64_t v) {
    pm_wr_u32_le(p, (uint32_t)(v & 0xffffffffULL));
    pm_wr_u32_le(p + 4, (uint32_t)(v >> 32));
}

static uint32_t pm_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t pm_rd_u64_le(const uint8_t *p) {
    return (uint64_t)pm_rd_u32_le(p) | ((uint64_t)pm_rd_u32_le(p + 4) << 32);
}

static void pm_sha256_feed_lp(PmSha256Ctx *ctx, const void *data, size_t len) {
    uint8_t lp[4];
    pm_wr_u32_le(lp, (uint32_t)len);
    pm_sha256_update(ctx, lp, 4u);
    if (len > 0) pm_sha256_update(ctx, data, len);
}

static void pm_kc_derive_key(const char *compiler_id, const uint8_t src_sha[32],
                             const char *target_arch, const char *driver_build,
                             const char *toolkit_abi, const char *compile_opts,
                             uint8_t out_key32[32], char out_hex64[65]) {
    uint8_t dom[23];
    memcpy(dom, "psionic.kcache.key.v1", 21u);
    dom[21] = 0;
    dom[22] = (uint8_t)PM_KC_BACKEND_MTL;
    PmSha256Ctx ctx;
    pm_sha256_init(&ctx);
    pm_sha256_update(&ctx, dom, 23u);
    pm_sha256_feed_lp(&ctx, compiler_id, strlen(compiler_id));
    pm_sha256_update(&ctx, src_sha, 32u);
    pm_sha256_feed_lp(&ctx, target_arch, strlen(target_arch));
    pm_sha256_feed_lp(&ctx, driver_build, strlen(driver_build));
    pm_sha256_feed_lp(&ctx, toolkit_abi, strlen(toolkit_abi));
    pm_sha256_feed_lp(&ctx, compile_opts, strlen(compile_opts));
    pm_sha256_final(&ctx, out_key32);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out_hex64[i * 2]     = hex[out_key32[i] >> 4];
        out_hex64[i * 2 + 1] = hex[out_key32[i] & 15u];
    }
    out_hex64[64] = '\0';
}

static void pm_kc_header_mac(const uint8_t key32[32], const uint8_t hdr104[PM_KC_HDR_PLAIN], uint8_t out_mac32[32]) {
    uint8_t msg[22u + PM_KC_HDR_PLAIN];
    memcpy(msg, "psionic.kcache.hdr.v1", 21u);
    msg[21] = 0;
    memcpy(msg + 22u, hdr104, PM_KC_HDR_PLAIN);
    pm_hmac_sha256(key32, 32u, msg, sizeof msg, out_mac32);
}

static void pm_kc_seal_header(uint32_t arch_code, uint64_t driver_stamp, uint64_t payload_bytes,
                              const uint8_t key32[32], const uint8_t payload_sha[32],
                              uint8_t out_hdr136[PM_KC_HDR_TOTAL]) {
    memset(out_hdr136, 0, PM_KC_HDR_PLAIN);
    memcpy(out_hdr136, "PSKCACH1", 8u);
    pm_wr_u32_le(out_hdr136 + 8,  1u);
    pm_wr_u32_le(out_hdr136 + 12, (uint32_t)PM_KC_BACKEND_MTL);
    pm_wr_u32_le(out_hdr136 + 16, (uint32_t)PM_KC_KIND_ARCH);
    pm_wr_u32_le(out_hdr136 + 20, arch_code);
    pm_wr_u64_le(out_hdr136 + 24, driver_stamp);
    pm_wr_u64_le(out_hdr136 + 32, payload_bytes);
    memcpy(out_hdr136 + 40, key32, 32u);
    memcpy(out_hdr136 + 72, payload_sha, 32u);
    pm_kc_header_mac(key32, out_hdr136, out_hdr136 + PM_KC_HDR_PLAIN);
}

static int pm_kc_verify_entry(uint32_t expected_arch, uint64_t expected_driver, const uint8_t expected_key32[32],
                              const uint8_t hdr136[PM_KC_HDR_TOTAL], uint64_t actual_bytes,
                              const uint8_t actual_sha[32]) {
    if (expected_arch == 0 || expected_driver == 0) return 0;
    if (memcmp(hdr136, "PSKCACH1", 8u) != 0) return 0;
    if (pm_rd_u32_le(hdr136 + 8)  != 1u ||
        pm_rd_u32_le(hdr136 + 12) != (uint32_t)PM_KC_BACKEND_MTL ||
        pm_rd_u32_le(hdr136 + 16) != (uint32_t)PM_KC_KIND_ARCH ||
        pm_rd_u32_le(hdr136 + 20) != expected_arch ||
        pm_rd_u64_le(hdr136 + 24) != expected_driver) {
        return 0;
    }
    uint64_t pbytes = pm_rd_u64_le(hdr136 + 32);
    if (pbytes == 0 || pbytes > PM_KC_MAX_PAYLOAD || pbytes != actual_bytes) return 0;
    uint8_t want_mac[32];
    pm_kc_header_mac(expected_key32, hdr136, want_mac);
    uint8_t diff = 0;
    for (int i = 0; i < 32; i++) {
        diff |= hdr136[40 + i] ^ expected_key32[i];
        diff |= hdr136[72 + i] ^ actual_sha[i];
        diff |= hdr136[104 + i] ^ want_mac[i];
    }
    return diff == 0 ? 1 : 0;
}

static int pm_kc_mkdir_p_0700(const char *dir) {
    if (!dir || !dir[0]) return 0;
    char tmp[576];
    int n = snprintf(tmp, sizeof tmp, "%s", dir);
    if (n <= 0 || (size_t)n >= sizeof tmp) return 0;
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, 0700);
            *p = '/';
        }
    }
    if (mkdir(tmp, 0700) == 0) {
        (void)chmod(tmp, 0700);
        return 1;
    }
    struct stat st;
    return (stat(tmp, &st) == 0 && S_ISDIR(st.st_mode)) ? 1 : 0;
}

static int pm_kc_is_disabled(void) {
    const char *kc = getenv("PSIONIC_KERNEL_CACHE");
    if (kc && kc[0]) {
        if (strcmp(kc, "0") == 0 || strcasecmp(kc, "false") == 0 ||
            strcasecmp(kc, "no") == 0 || strcasecmp(kc, "off") == 0) {
            return 1;
        }
        return 0;
    }
    const char *legacy = getenv("PSIONIC_NO_SHADER_CACHE");
    return (legacy && legacy[0] && strcmp(legacy, "0") != 0) ? 1 : 0;
}

static int pm_kc_compute_workers(int *out_purge_arenas) {
    int64_t avail_host = 0, planned_host = 0, planned_dev = 0;
    int is_uma = (device && device.hasUnifiedMemory) ? 1 : 0;
    const char *hr_env = getenv("PSIONIC_HOST_HEADROOM_BYTES");
    if (hr_env && hr_env[0]) {
        avail_host = pm_env_i64("PSIONIC_HOST_HEADROOM_BYTES", -1);
    } else {
        int64_t host_ram = 0, host_wired = 0, host_comp = 0, disk_free = 0;
        pm_query_host_metrics(&host_ram, &host_wired, &host_comp, &disk_free);
        avail_host = host_ram - host_wired - host_comp;
        if (avail_host < 0) avail_host = 0;
        planned_dev = pm_proc_allocated_bytes >= 0 ? pm_proc_allocated_bytes : 0;
    }
    int req_w = (int)pm_env_i64("PSIONIC_COMPILE_WORKERS", 0);
    int base_w = (req_w <= 0) ? 4 : (req_w > 16 ? 16 : req_w);
    if (avail_host < 0 || avail_host > PM_MB_MAX_HOST_BYTES ||
        planned_host < 0 || planned_dev < 0 || planned_dev > PM_MB_MAX_HOST_BYTES) {
        if (out_purge_arenas) *out_purge_arenas = 1;
        return 1;
    }
    int64_t committed = planned_host + (is_uma ? planned_dev : 0);
    int64_t headroom = (avail_host > committed) ? (avail_host - committed) : 0;
    if (headroom < PM_MB_LOW_RAM_BYTES) {
        if (out_purge_arenas) *out_purge_arenas = 1;
        return 1;
    }
    if (out_purge_arenas) *out_purge_arenas = (base_w == 1) ? 1 : 0;
    return base_w;
}

static uint64_t pm_fnv1a64(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static void pm_kc_prepare_module_cache(PmModuleImpl *m, const char *source, size_t length, int fast_math, int lang_ver) {
    m->cache_path[0] = '\0';
    m->archive_from_disk = 0;
    if (pm_kc_is_disabled()) return;

    const char *dir = getenv("PSIONIC_KERNEL_CACHE_DIR");
    if (!dir || !dir[0]) dir = getenv("PSIONIC_METAL_CACHE_DIR");
    char dir_buf[512];
    if (!dir || !dir[0]) {
        const char *home = getenv("HOME");
        if (!home || !home[0]) return;
        int dn = snprintf(dir_buf, sizeof dir_buf, "%s/.openagents/cache/psionic-kernels", home);
        if (dn <= 0 || (size_t)dn >= sizeof dir_buf) return;
        dir = dir_buf;
    }
    if (!pm_kc_mkdir_p_0700(dir)) {
        int e = errno;
        if (pm_kc_is_io_err(e)) {
            pm_kc_record_fallback("io_error", e, pm_kc_clamp_timeout_ms(pm_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0)), dir);
        }
        MTLBinaryArchiveDescriptor *bad = [MTLBinaryArchiveDescriptor new];
        NSError *aerr = nil;
        id<MTLBinaryArchive> fallback_arch = [device newBinaryArchiveWithDescriptor:bad error:&aerr];
        if (fallback_arch) m->archive = (__bridge_retained void *)fallback_arch;
        return;
    }

    int apple_fam = 1;
    for (int n = 10; n >= 1; n--) {
        if ([device supportsFamily:(MTLGPUFamily)(MTLGPUFamilyApple1 + n - 1)]) { apple_fam = n; break; }
    }
    m->arch_code = (uint32_t)apple_fam;

    char osbuild[64] = "";
    size_t oslen = sizeof osbuild - 1;
    if (sysctlbyname("kern.osversion", osbuild, &oslen, NULL, 0) != 0 || !osbuild[0]) {
        snprintf(osbuild, sizeof osbuild, "macos");
    }
    NSString *osver = [NSProcessInfo processInfo].operatingSystemVersionString;
    const char *osstr = (osver && osver.UTF8String) ? osver.UTF8String : "";
    char drv_str[192];
    snprintf(drv_str, sizeof drv_str, "%s;%s", osbuild, osstr);
    m->driver_stamp = pm_fnv1a64(drv_str);

    const char *cid = getenv("PSIONIC_COAX_COMPILER_ID");
    if (!cid || !cid[0]) cid = "coax0-0.53.0";
    const char *dname = (device.name && device.name.UTF8String) ? device.name.UTF8String : "metal";
    char arch_str[192], tk_str[48], opt_str[96];
    snprintf(arch_str, sizeof arch_str, "apple_family_%d:%s", apple_fam, dname);
    snprintf(tk_str, sizeof tk_str, "metal_lang_%d", lang_ver);
    snprintf(opt_str, sizeof opt_str, "fast_math=%d;lang=%d;math_mode=safe", fast_math ? 1 : 0, lang_ver);

    uint8_t src_sha[32];
    pm_sha256_oneshot(source, length, src_sha);
    char hex64[65];
    pm_kc_derive_key(cid, src_sha, arch_str, drv_str, tk_str, opt_str, m->identity_key32, hex64);
    int pn = snprintf(m->cache_path, sizeof m->cache_path, "%s/metal-%s.pskc", dir, hex64);
    if (pn <= 0 || (size_t)pn >= sizeof m->cache_path) {
        m->cache_path[0] = '\0';
        return;
    }

    /* Try loading and authenticating existing PSKCACH1 archive from disk under bounded manifest.lock. */
    id<MTLBinaryArchive> arch = nil;
    int lock_bypass = 0;
    int lfd = pm_kc_lock_manifest(m->cache_path, 0, &lock_bypass);
    if (lock_bypass) {
        m->cache_path[0] = '\0';
    } else if (lfd >= 0) {
        int fd = open(m->cache_path, O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            struct stat st;
            if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
                st.st_size > (off_t)PM_KC_HDR_TOTAL &&
                (uint64_t)(st.st_size - (off_t)PM_KC_HDR_TOTAL) <= PM_KC_MAX_PAYLOAD) {
                size_t total = (size_t)st.st_size;
                uint8_t *blob = (uint8_t *)malloc(total);
                if (blob) {
                    size_t got = 0;
                    int rd_err = 0;
                    while (got < total) {
                        ssize_t r = read(fd, blob + got, total - got);
                        if (r < 0) { if (errno == EINTR) continue; rd_err = errno; break; }
                        if (r == 0) break;
                        got += (size_t)r;
                    }
                    if (rd_err && pm_kc_is_io_err(rd_err)) {
                        pm_kc_record_fallback("io_error", rd_err, pm_kc_clamp_timeout_ms(pm_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0)), m->cache_path);
                        m->cache_path[0] = '\0';
                    } else if (got == total) {
                        const uint8_t *payload = blob + PM_KC_HDR_TOTAL;
                        size_t plen = total - PM_KC_HDR_TOTAL;
                        uint8_t psha[32];
                        pm_sha256_oneshot(payload, plen, psha);
                        if (pm_kc_verify_entry(m->arch_code, m->driver_stamp, m->identity_key32, blob, (uint64_t)plen, psha)) {
                            uint32_t seq = __atomic_add_fetch(&pm_g_kcache_tmp_seq, 1u, __ATOMIC_RELAXED);
                            char open_tmp[704];
                            int tn = snprintf(open_tmp, sizeof open_tmp, "%s.open.%d.%u.binarchive",
                                              m->cache_path, (int)getpid(), seq);
                            if (tn > 0 && (size_t)tn < sizeof open_tmp) {
                                int tfd = open(open_tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
                                if (tfd >= 0) {
                                    size_t wr = 0;
                                    while (wr < plen) {
                                        ssize_t w = write(tfd, payload + wr, plen - wr);
                                        if (w < 0) { if (errno == EINTR) continue; break; }
                                        wr += (size_t)w;
                                    }
                                    close(tfd);
                                    if (wr == plen) {
                                        MTLBinaryArchiveDescriptor *bad = [MTLBinaryArchiveDescriptor new];
                                        bad.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:open_tmp]];
                                        NSError *aerr = nil;
                                        arch = [device newBinaryArchiveWithDescriptor:bad error:&aerr];
                                        if (arch) {
                                            m->archive_from_disk = 1;
                                            if (!m->is_internal && !pm_strict_spill_gate_enabled()) {
                                                (void)pm_verify_archive_zero_spill(payload, plen, 0, NULL);
                                            }
                                        }
                                    }
                                    unlink(open_tmp);
                                }
                            }
                        }
                    }
                    free(blob);
                }
            }
            close(fd);
        } else if (pm_kc_is_io_err(errno)) {
            pm_kc_record_fallback("io_error", errno, pm_kc_clamp_timeout_ms(pm_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0)), m->cache_path);
            m->cache_path[0] = '\0';
        }
        pm_kc_unlock_manifest(lfd);
    }
    if (!arch) {
        MTLBinaryArchiveDescriptor *bad = [MTLBinaryArchiveDescriptor new];
        NSError *aerr = nil;
        arch = [device newBinaryArchiveWithDescriptor:bad error:&aerr];
    }
    if (arch) m->archive = (__bridge_retained void *)arch;
}

static void pm_kc_save_archive_atomic(PmModuleImpl *m, id<MTLBinaryArchive> arch) {
    if (!m || !arch || !m->cache_path[0]) return;
    int64_t limit_ms = pm_kc_clamp_timeout_ms(pm_env_i64("PSIONIC_KERNEL_CACHE_TIMEOUT_MS", 0));
    uint32_t seq = __atomic_add_fetch(&pm_g_kcache_tmp_seq, 1u, __ATOMIC_RELAXED);
    char raw_tmp[704], pskc_tmp[704];
    int rn = snprintf(raw_tmp, sizeof raw_tmp, "%s.raw.%d.%u", m->cache_path, (int)getpid(), seq);
    int pn = snprintf(pskc_tmp, sizeof pskc_tmp, "%s.tmp.%d.%u", m->cache_path, (int)getpid(), seq);
    if (rn <= 0 || (size_t)rn >= sizeof raw_tmp || pn <= 0 || (size_t)pn >= sizeof pskc_tmp) return;

    int lock_bypass = 0;
    int lfd = pm_kc_lock_manifest(m->cache_path, 1, &lock_bypass);
    if (lfd < 0) {
        if (lock_bypass) m->cache_path[0] = '\0';
        return;
    }

    NSURL *rawUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:raw_tmp]];
    NSError *serr = nil;
    if (![arch serializeToURL:rawUrl error:&serr]) {
        int se = (serr && [serr.domain isEqualToString:NSPOSIXErrorDomain]) ? (int)serr.code : errno;
        if (pm_kc_is_io_err(se)) {
            pm_kc_record_fallback("io_error", se, limit_ms, m->cache_path);
            m->cache_path[0] = '\0';
        }
        unlink(raw_tmp);
        pm_kc_unlock_manifest(lfd);
        return;
    }

    int rfd = open(raw_tmp, O_RDONLY | O_CLOEXEC);
    if (rfd < 0) {
        if (pm_kc_is_io_err(errno)) pm_kc_record_fallback("io_error", errno, limit_ms, raw_tmp);
        unlink(raw_tmp);
        pm_kc_unlock_manifest(lfd);
        return;
    }
    struct stat st;
    if (fstat(rfd, &st) != 0 || st.st_size <= 0 || (uint64_t)st.st_size > PM_KC_MAX_PAYLOAD) {
        close(rfd);
        unlink(raw_tmp);
        pm_kc_unlock_manifest(lfd);
        return;
    }
    size_t plen = (size_t)st.st_size;
    uint8_t *payload = (uint8_t *)malloc(plen);
    if (!payload) {
        close(rfd);
        unlink(raw_tmp);
        pm_kc_unlock_manifest(lfd);
        return;
    }
    size_t got = 0;
    int rd_err = 0;
    while (got < plen) {
        ssize_t r = read(rfd, payload + got, plen - got);
        if (r < 0) { if (errno == EINTR) continue; rd_err = errno; break; }
        if (r == 0) break;
        got += (size_t)r;
    }
    close(rfd);
    unlink(raw_tmp);
    if (got != plen) {
        if (rd_err && pm_kc_is_io_err(rd_err)) pm_kc_record_fallback("io_error", rd_err, limit_ms, m->cache_path);
        free(payload);
        pm_kc_unlock_manifest(lfd);
        return;
    }

    if (!m->is_internal && !pm_strict_spill_gate_enabled()) {
        (void)pm_verify_archive_zero_spill(payload, plen, 0, NULL);
    }
    uint8_t psha[32], hdr[PM_KC_HDR_TOTAL];
    pm_sha256_oneshot(payload, plen, psha);
    pm_kc_seal_header(m->arch_code, m->driver_stamp, (uint64_t)plen, m->identity_key32, psha, hdr);

    int wfd = open(pskc_tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (wfd < 0) {
        if (pm_kc_is_io_err(errno)) {
            pm_kc_record_fallback("io_error", errno, limit_ms, pskc_tmp);
            m->cache_path[0] = '\0';
        }
        free(payload);
        pm_kc_unlock_manifest(lfd);
        return;
    }
    int ok = 1;
    int io_err = 0;
    size_t hw = 0;
    while (hw < PM_KC_HDR_TOTAL) {
        ssize_t w = write(wfd, hdr + hw, PM_KC_HDR_TOTAL - hw);
        if (w < 0) { if (errno == EINTR) continue; io_err = errno; ok = 0; break; }
        hw += (size_t)w;
    }
    size_t pw = 0;
    while (ok && pw < plen) {
        ssize_t w = write(wfd, payload + pw, plen - pw);
        if (w < 0) { if (errno == EINTR) continue; io_err = errno; ok = 0; break; }
        pw += (size_t)w;
    }
    free(payload);
    if (ok && fsync(wfd) != 0) { io_err = errno; ok = 0; }
    if (close(wfd) != 0) { if (!io_err) io_err = errno; ok = 0; }
    if (!ok || rename(pskc_tmp, m->cache_path) != 0) {
        if (!io_err) io_err = errno;
        if (pm_kc_is_io_err(io_err)) {
            pm_kc_record_fallback("io_error", io_err, limit_ms, m->cache_path);
            m->cache_path[0] = '\0';
        }
        unlink(pskc_tmp);
    } else {
        m->archive_from_disk = 1;
    }
    pm_kc_unlock_manifest(lfd);
}

static int pm_extract_ident(const uint8_t *buf, size_t len, char *out, size_t cap) {
    if (!out || cap == 0) return 0;
    out[0] = '\0';
    /* __GPU_LD_MD stores FlatBuffer strings as 4-byte aligned [u32_le slen][chars...]['\0']. */
    for (size_t off = 0; off + 6u <= len; off += 4u) {
        uint32_t slen = pm_rd_u32_le(buf + off);
        if (slen < 1u || slen >= cap || off + 4u + (size_t)slen >= len) continue;
        const uint8_t *s = buf + off + 4u;
        if (s[slen] != '\0') continue;
        uint8_t c0 = s[0];
        if (!((c0 >= 'A' && c0 <= 'Z') || (c0 >= 'a' && c0 <= 'z') || c0 == '_')) continue;
        int valid = 1;
        for (uint32_t k = 1; k < slen; k++) {
            uint8_t d = s[k];
            if (!((d >= 'A' && d <= 'Z') || (d >= 'a' && d <= 'z') ||
                  (d >= '0' && d <= '9') || d == '_')) {
                valid = 0;
                break;
            }
        }
        if (!valid) continue;
        if (slen == 7u && memcmp(s, "compute", 7u) == 0) continue;
        memcpy(out, s, slen);
        out[slen] = '\0';
        return (int)slen;
    }
    return 0;
}

static uint32_t pm_fb_read_field(const uint8_t *md, size_t md_len, size_t t0, size_t t0_vt,
                                 uint16_t t0_vt_len, unsigned slot, unsigned width) {
    size_t vo = 4u + (size_t)slot * 2u;
    if (vo + 2u > (size_t)t0_vt_len || t0_vt + vo + 2u > md_len) return 0;
    uint16_t fo = pm_rd_u16_le(md + t0_vt + vo);
    if (fo == 0 || t0 + (size_t)fo + (size_t)width > md_len) return 0;
    const uint8_t *p = md + t0 + (size_t)fo;
    if (width == 1u) return (uint32_t)p[0];
    if (width == 2u) return (uint32_t)pm_rd_u16_le(p);
    return pm_rd_u32_le(p);
}

static int pm_sat_add_i32(int a, int b) {
    uint64_t ua = a > 0 ? (uint64_t)a : 0ULL;
    uint64_t ub = b > 0 ? (uint64_t)b : 0ULL;
    uint64_t s = ua + ub;
    return s > 0x7fffffffULL ? 0x7fffffff : (int)s;
}

PmStatus pm_verify_archive_zero_spill(const void *archive_bytes, size_t archive_len,
                                      int strict_gate, PmSpillSummary *out_summary) {
    PmSpillSummary sum;
    memset(&sum, 0, sizeof sum);
    if (out_summary) memset(out_summary, 0, sizeof *out_summary);
    if (!archive_bytes || archive_len < 32u) {
        note("pm_verify_archive_zero_spill: empty or truncated Metal binary archive");
        return PM_ARGUMENT;
    }
    const uint8_t *data = (const uint8_t *)archive_bytes;
    const uint8_t *agx = NULL;
    size_t agx_len = 0;

    uint32_t magic_be = pm_rd_u32_be(data);
    uint32_t magic_le = pm_rd_u32_le(data);
    if (magic_be == 0xcafebabeu || magic_be == 0xcbfebabeu ||
        magic_be == 0xcafebabfu || magic_be == 0xcbfebabfu) {
        uint32_t nfat = pm_rd_u32_be(data + 4);
        int is64 = (magic_be & 1u) != 0;
        size_t stride = is64 ? 32u : 20u;
        if (nfat > 64u || 8u + (size_t)nfat * stride > archive_len) {
            note("pm_verify_archive_zero_spill: malformed fat header");
            return PM_ARGUMENT;
        }
        for (uint32_t i = 0; i < nfat; i++) {
            const uint8_t *ent = data + 8u + (size_t)i * stride;
            uint32_t cputype = pm_rd_u32_be(ent);
            uint64_t foff = is64 ? pm_rd_u64_be(ent + 8) : (uint64_t)pm_rd_u32_be(ent + 8);
            uint64_t fsz  = is64 ? pm_rd_u64_be(ent + 16) : (uint64_t)pm_rd_u32_be(ent + 12);
            if (foff <= archive_len && fsz <= archive_len - (size_t)foff && cputype == 0x01000013u) {
                agx = data + (size_t)foff;
                agx_len = (size_t)fsz;
                break;
            }
        }
    } else if (magic_le == 0xfeedfacfu && pm_rd_u32_le(data + 4) == 0x01000013u) {
        agx = data;
        agx_len = archive_len;
    }

    if (!agx || agx_len < 32u || pm_rd_u32_le(agx) != 0xfeedfacfu) {
        note("pm_verify_archive_zero_spill: missing CPU_TYPE_APPLEGPU (0x01000013) slice");
        return PM_ARGUMENT;
    }

    /* Locate outer __TEXT,__compute blob inside the Apple GPU Mach-O slice. */
    uint32_t outer_ncmds = pm_rd_u32_le(agx + 16);
    uint32_t outer_szcmds = pm_rd_u32_le(agx + 20);
    if (outer_ncmds > 4096u || 32u + (size_t)outer_szcmds > agx_len) {
        note("pm_verify_archive_zero_spill: malformed outer AppleGPU Mach-O");
        return PM_ARGUMENT;
    }
    const uint8_t *comp = NULL;
    size_t comp_len = 0;
    size_t co = 32u;
    for (uint32_t c = 0; c < outer_ncmds && co + 8u <= agx_len; c++) {
        uint32_t cmd = pm_rd_u32_le(agx + co);
        uint32_t cmdsz = pm_rd_u32_le(agx + co + 4);
        if (cmdsz < 8u || co + (size_t)cmdsz > agx_len) break;
        if (cmd == 0x19u && cmdsz >= 72u) { /* LC_SEGMENT_64 */
            uint32_t nsects = pm_rd_u32_le(agx + co + 64);
            size_t so = co + 72u;
            for (uint32_t s = 0; s < nsects && so + 80u <= co + (size_t)cmdsz; s++, so += 80u) {
                if (strncmp((const char *)(agx + so), "__compute", 16) == 0 &&
                    strncmp((const char *)(agx + so + 16), "__TEXT", 16) == 0) {
                    uint64_t ssz = pm_rd_u64_le(agx + so + 40);
                    uint32_t soff = pm_rd_u32_le(agx + so + 48);
                    if ((size_t)soff <= agx_len && ssz <= agx_len - (size_t)soff) {
                        comp = agx + (size_t)soff;
                        comp_len = (size_t)ssz;
                    }
                }
            }
        }
        co += (size_t)cmdsz;
    }
    if (!comp || comp_len < 32u) {
        note("pm_verify_archive_zero_spill: missing __TEXT,__compute section");
        return PM_ARGUMENT;
    }

    /* Scan inner MH_OBJECT (0xfeedfacf, cputype == 0x01000013, filetype == 1) per compiled kernel. */
    for (size_t idx = 0; idx + 32u <= comp_len; idx += 4u) {
        if (pm_rd_u32_le(comp + idx) != 0xfeedfacfu ||
            pm_rd_u32_le(comp + idx + 4) != 0x01000013u ||
            pm_rd_u32_le(comp + idx + 12) != 1u) {
            continue;
        }
        uint32_t ncmds = pm_rd_u32_le(comp + idx + 16);
        uint32_t szcmds = pm_rd_u32_le(comp + idx + 20);
        if (ncmds > 256u || idx + 32u + (size_t)szcmds > comp_len) continue;

        const uint8_t *ld_md = NULL, *gpu_md = NULL;
        size_t ld_len = 0, md_len = 0;
        size_t ic = idx + 32u;
        for (uint32_t c = 0; c < ncmds && ic + 8u <= comp_len; c++) {
            uint32_t cmd = pm_rd_u32_le(comp + ic);
            uint32_t cmdsz = pm_rd_u32_le(comp + ic + 4);
            if (cmdsz < 8u || ic + (size_t)cmdsz > comp_len) break;
            if (cmd == 0x19u && cmdsz >= 72u) {
                uint32_t nsects = pm_rd_u32_le(comp + ic + 64);
                size_t so = ic + 72u;
                for (uint32_t s = 0; s < nsects && so + 80u <= ic + (size_t)cmdsz; s++, so += 80u) {
                    uint64_t ssz = pm_rd_u64_le(comp + so + 40);
                    uint32_t soff = pm_rd_u32_le(comp + so + 48);
                    if (idx + (size_t)soff <= comp_len && ssz <= comp_len - (idx + (size_t)soff)) {
                        if (strncmp((const char *)(comp + so + 16), "__GPU_LD_MD", 16) == 0 &&
                            strncmp((const char *)(comp + so), "__compute", 16) == 0) {
                            ld_md = comp + idx + (size_t)soff;
                            ld_len = (size_t)ssz;
                        } else if (strncmp((const char *)(comp + so + 16), "__GPU_METADATA", 16) == 0 &&
                                   strncmp((const char *)(comp + so), "__compute", 16) == 0) {
                            gpu_md = comp + idx + (size_t)soff;
                            md_len = (size_t)ssz;
                        }
                    }
                }
            }
            ic += (size_t)cmdsz;
        }
        if (!ld_md || !gpu_md || md_len < 16u) continue;

        char kname[128];
        if (!pm_extract_ident(ld_md, ld_len, kname, sizeof kname)) continue;

        uint32_t root = pm_rd_u32_le(gpu_md);
        if ((size_t)root + 4u > md_len) continue;
        int32_t vt_rel = pm_rd_i32_le(gpu_md + root);
        int64_t vt_s = (int64_t)root - (int64_t)vt_rel;
        if (vt_s < 0 || (size_t)vt_s + 6u > md_len) continue;
        size_t vt = (size_t)vt_s;
        uint16_t vt_len = pm_rd_u16_le(gpu_md + vt);
        if (vt_len < 6u || vt + (size_t)vt_len > md_len) continue;
        uint16_t f0_off = pm_rd_u16_le(gpu_md + vt + 4u);
        if (f0_off == 0 || (size_t)root + (size_t)f0_off + 4u > md_len) continue;
        size_t t0_ptr = (size_t)root + (size_t)f0_off;
        size_t t0 = t0_ptr + (size_t)pm_rd_u32_le(gpu_md + t0_ptr);
        if (t0 + 4u > md_len) continue;
        int32_t t0_vt_rel = pm_rd_i32_le(gpu_md + t0);
        int64_t t0_vt_s = (int64_t)t0 - (int64_t)t0_vt_rel;
        if (t0_vt_s < 0 || (size_t)t0_vt_s + 4u > md_len) continue;
        size_t t0_vt = (size_t)t0_vt_s;
        uint16_t t0_vt_len = pm_rd_u16_le(gpu_md + t0_vt);
        if (t0_vt_len < 4u || t0_vt + (size_t)t0_vt_len > md_len) continue;

        int regs    = (int)pm_fb_read_field(gpu_md, md_len, t0, t0_vt, t0_vt_len, 0u,  2u);
        int scratch = (int)pm_fb_read_field(gpu_md, md_len, t0, t0_vt, t0_vt_len, 41u, 4u);
        int tensor  = (int)pm_fb_read_field(gpu_md, md_len, t0, t0_vt, t0_vt_len, 44u, 1u);

        int spill_stores = 0, spill_loads = 0, stack_frame = 0;
        if (regs >= 126 || (regs >= 124 && scratch > 16)) {
            spill_stores = scratch;
            spill_loads  = scratch;
            stack_frame  = scratch;
        } else if (tensor == 0 && scratch > 16) {
            stack_frame = scratch;
        }

        sum.total_kernels++;
        if (regs > sum.max_regs) sum.max_regs = regs;
        sum.total_spill_stores_bytes = pm_sat_add_i32(sum.total_spill_stores_bytes, spill_stores);
        sum.total_spill_loads_bytes  = pm_sat_add_i32(sum.total_spill_loads_bytes,  spill_loads);
        sum.total_stack_frame_bytes  = pm_sat_add_i32(sum.total_stack_frame_bytes,  stack_frame);

        int eff = spill_stores > spill_loads ? spill_stores : spill_loads;
        if (stack_frame > eff) eff = stack_frame;
        if (eff > 0) {
            sum.spilling_kernels++;
            int wmax = pm_ksp_lookup_waiver(kname);
            if (wmax > 0 && eff <= wmax) {
                sum.waived_kernels++;
            } else {
                if (sum.unwaived_spilling_kernels == 0) {
                    sum.first_bad_regs         = regs;
                    sum.first_bad_spill_stores = spill_stores;
                    sum.first_bad_spill_loads  = spill_loads;
                    sum.first_bad_stack_frame  = stack_frame;
                    snprintf(sum.first_bad_kernel, sizeof sum.first_bad_kernel, "%s", kname);
                }
                sum.unwaived_spilling_kernels++;
            }
        }
    }

    if (sum.total_kernels == 0) {
        note("pm_verify_archive_zero_spill: 0 AppleGPU kernel entries in binary archive");
        return PM_ARGUMENT;
    }
    if (out_summary) *out_summary = sum;
    pm_store_spill_summary(&sum);
    if (strict_gate && sum.unwaived_spilling_kernels > 0) {
        note("zero-spill gate failed (kernel=%s, regs=%d, spill_stores=%d, spill_loads=%d, stack_frame=%d)",
             sum.first_bad_kernel, sum.first_bad_regs,
             sum.first_bad_spill_stores, sum.first_bad_spill_loads, sum.first_bad_stack_frame);
        fprintf(stderr,
                "[psionic-spill-gate] ERROR backend=metal kernel=%s regs=%d spill_stores=%d spill_loads=%d stack_frame=%d unwaived=%d\n",
                sum.first_bad_kernel, sum.first_bad_regs,
                sum.first_bad_spill_stores, sum.first_bad_spill_loads,
                sum.first_bad_stack_frame, sum.unwaived_spilling_kernels);
        return PM_COMPILE;
    }
    return PM_OK;
}

static PmStatus compile_impl(const char *source, size_t length, const char *name, int fast_math, int is_internal, PmModule *module, double *seconds) {
    @autoreleasepool {
        if (!device) return PM_ABSENT;
        int purge_arenas = 0;
        int workers = pm_kc_compute_workers(&purge_arenas);
        double t0 = now();
        NSString *raw_text = [[NSString alloc] initWithBytes:source length:length encoding:NSUTF8StringEncoding];
        if (!raw_text) { note("%s: not UTF-8", name); return PM_ARGUMENT; }
        NSString *text = (fast_math && ![raw_text hasPrefix:@"#pragma METAL fp contract(fast)"])
            ? [@"#pragma METAL fp contract(fast)\n" stringByAppendingString:raw_text]
            : raw_text;
        MTLCompileOptions *options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            if (fast_math) {
                /* Safe IEEE arithmetic preserves bit-exact parity & Q4S precision; Fast FP functions accelerate exp/tanh/rsqrt. */
                options.mathMode = MTLMathModeSafe;
                options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
                options.preprocessorMacros = @{ @"COAX_METAL_FAST_MATH": @1 };
            } else {
                /* IEEE arithmetic, one rounding per operation, precise math functions. */
                options.mathMode = MTLMathModeSafe;
                options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            }
        }
        /* Metal 4 (macOS 26) for the tensor ops of am_matmul_bf16; 3.1 otherwise. */
        int lang_ver = 31;
        if (@available(macOS 26.0, *)) { options.languageVersion = MTLLanguageVersion4_0; lang_ver = 40; }
        else options.languageVersion = MTLLanguageVersion3_1;
        NSError *error = nil;
        if (workers <= 1) pthread_mutex_lock(&pm_compile_serial_mu);
        id<MTLLibrary> library = [device newLibraryWithSource:text options:options error:&error];
        if (workers <= 1) pthread_mutex_unlock(&pm_compile_serial_mu);
        if (!library) {
            const char *desc = error.localizedDescription.UTF8String;
            if (!desc) desc = "unknown Metal compile error";
            const char *err_hit = strstr(desc, "error:");
            if (err_hit) {
                const char *line_start = err_hit;
                while (line_start > desc && line_start[-1] != '\n') line_start--;
                desc = line_start;
            }
            note("%s: %s", name, desc);
            return PM_COMPILE;
        }
        PmModuleImpl *m = (PmModuleImpl *)calloc(1, sizeof *m);
        if (!m) return PM_MEMORY;
        m->lib = (__bridge_retained void *)library;
        m->is_internal = is_internal ? 1 : 0;
        pm_kc_prepare_module_cache(m, source, length, fast_math, lang_ver);
        double elapsed_s = now() - t0;
        m->lib_compile_ms = elapsed_s * 1000.0;
        m->lib_ms_pending = 1;
        if (purge_arenas && !m->archive_from_disk) {
            (void)malloc_zone_pressure_relief(NULL, 0);
        }
        if (!m->is_internal) {
            pm_record_compile_telemetry(m->archive_from_disk, m->lib_compile_ms, workers);
        }
        *module = m;
        if (seconds) *seconds = elapsed_s;
        return PM_OK;
    }
}

PmStatus pm_compile(const char *source, size_t length, const char *name, PmModule *module, double *seconds) {
    return compile_impl(source, length, name, 0, 0, module, seconds);
}

PmStatus pm_compile_fast(const char *source, size_t length, const char *name, PmModule *module, double *seconds) {
    return compile_impl(source, length, name, 1, 0, module, seconds);
}

typedef struct {
    void *buf; /* __bridge_retained id<MTLBuffer> */
    uint64_t gpu_addr;
    NSUInteger length;
    void *contents;
    int pinned_m4;
    int is_ro;
} PmBufImpl;

typedef struct {
    void *ev; /* __bridge_retained id<MTLSharedEvent> */
    pthread_mutex_t mu;
    uint64_t next_val;
    uint64_t last_recorded_val;
    uint64_t last_signal_queue_gen;
    int last_signal_queue_kind;
} PmEventImpl;

typedef struct {
    void *pso; /* __bridge_retained id<MTLComputePipelineState> */
    NSUInteger max_threads;
    NSUInteger static_tg_mem;
    char name[64];
} PmKernelImpl;

typedef struct {
    const char *name;
    int64_t items;
    int lanes;
} PmProfRec;

typedef struct {
    void *commands; /* __bridge_retained id<MTLCommandBuffer> */
    void *encoder;  /* __bridge_retained id<MTLComputeCommandEncoder> */
    void *errors;   /* __bridge id<MTLBuffer> (shared_errors) */
    void *last_pipeline;
    ImpSetPSO fn_set_pso;
    ImpSetBytes fn_set_bytes;
    ImpDispatchTG fn_dispatch_tg;
    ImpDispatchTG fn_dispatch_threads;
    ImpBarrier fn_barrier;
    /* Optional hardware timestamp counter profiling (PM_PASS_PROF=1: per-kernel, 2: per-wave). */
    int prof_mode;
    int prof_count;
    int prof_cap;
    void *prof_csb;   /* __bridge_retained id<MTLCounterSampleBuffer> */
    void *prof_fence; /* __bridge_retained id<MTLFence> */
    PmProfRec *prof_recs;
    MTLDispatchType dtype;
    int is_m4;
    int m4_slot;
    void *m4_wait_ev; /* __bridge id<MTLSharedEvent> (cross-queue only) */
    uint64_t m4_wait_val;
#if defined(__MAC_26_0)
    ImpM4Barrier fn_m4_barrier;
#endif
} PmBatchImpl;

static PmBatchImpl m4_batch_slots[2];

static PmStatus build_one_kernel(PmModuleImpl *m, const char *name, int allow_archive, PmKernel *kernel,
                                 MTLComputePipelineDescriptor *__autoreleasing *out_desc, int *out_hit) {
    if (out_hit) *out_hit = 0;
    id<MTLLibrary> library = (__bridge id<MTLLibrary>)m->lib;
    id<MTLFunction> function = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!function) { note("no kernel %s", name); return PM_ARGUMENT; }
    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = function;
    id<MTLComputePipelineState> pipeline = nil;
    NSError *error = nil;
    if (allow_archive && m->archive && m->archive_from_disk) {
        id<MTLBinaryArchive> arch = (__bridge id<MTLBinaryArchive>)m->archive;
        desc.binaryArchives = @[ arch ];
        pipeline = [device newComputePipelineStateWithDescriptor:desc
                                                         options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                      reflection:nil
                                                           error:&error];
        if (pipeline && out_hit) *out_hit = 1;
        if (!pipeline) desc.binaryArchives = nil;
    }
    if (!pipeline) {
        error = nil;
        pipeline = [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&error];
    }
    if (!pipeline) { note("%s: %s", name, error.localizedDescription.UTF8String); return PM_COMPILE; }
    if (getenv("PM_VERBOSE")) fprintf(stderr, "kernel %s: %lu threads per group, simd width %lu\n", name, (unsigned long)pipeline.maxTotalThreadsPerThreadgroup, (unsigned long)pipeline.threadExecutionWidth);
    PmKernelImpl *k = (PmKernelImpl *)malloc(sizeof *k);
    if (!k) return PM_MEMORY;
    k->max_threads = pipeline.maxTotalThreadsPerThreadgroup;
    k->static_tg_mem = pipeline.staticThreadgroupMemoryLength;
    k->pso = (__bridge_retained void *)pipeline;
    snprintf(k->name, sizeof k->name, "%s", name);
    *kernel = k;
    if (out_desc) *out_desc = desc;
    return PM_OK;
}

static PmStatus pm_audit_descriptors_spill(NSArray *descs, PmKernel *kernels, int count, int force_advisory) {
    int strict = pm_strict_spill_gate_enabled();
    if (!strict && !force_advisory && !pm_spill_audit_enabled()) return PM_OK;
    MTLBinaryArchiveDescriptor *bad = [MTLBinaryArchiveDescriptor new];
    NSError *err = nil;
    id<MTLBinaryArchive> audit_arch = [device newBinaryArchiveWithDescriptor:bad error:&err];
    if (!audit_arch) {
        if (strict) { note("pm_audit_descriptors_spill: failed to create MTLBinaryArchive"); return PM_COMPILE; }
        return PM_OK;
    }
    int added = 0;
    for (id item in descs) {
        if ([item isKindOfClass:[MTLComputePipelineDescriptor class]]) {
            if ([audit_arch addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)item error:&err]) {
                added++;
            }
        }
    }
    if (added == 0) return PM_OK;
    const char *tdir = getenv("TMPDIR");
    if (!tdir || !tdir[0]) tdir = "/tmp";
    uint32_t seq = __atomic_add_fetch(&pm_g_kcache_tmp_seq, 1u, __ATOMIC_RELAXED);
    char tmp_path[512];
    int n = snprintf(tmp_path, sizeof tmp_path, "%s/psionic-spill-%d-%u.binarch", tdir, (int)getpid(), seq);
    if (n <= 0 || (size_t)n >= sizeof tmp_path) return PM_OK;
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp_path]];
    if (![audit_arch serializeToURL:url error:&err]) {
        unlink(tmp_path);
        if (strict) { note("pm_audit_descriptors_spill: serializeToURL failed"); return PM_COMPILE; }
        return PM_OK;
    }
    NSData *blob = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:tmp_path]];
    unlink(tmp_path);
    if (!blob || blob.length == 0) {
        if (strict) { note("pm_audit_descriptors_spill: empty serialized archive"); return PM_COMPILE; }
        return PM_OK;
    }
    PmSpillSummary sum;
    PmStatus vst = pm_verify_archive_zero_spill(blob.bytes, blob.length, strict, &sum);
    int max_tg_mem = 0;
    int min_max_tpg = 0;
    for (int i = 0; i < count; i++) {
        if (kernels && kernels[i]) {
            PmKernelImpl *ki = (PmKernelImpl *)kernels[i];
            if ((int)ki->static_tg_mem > max_tg_mem) max_tg_mem = (int)ki->static_tg_mem;
            if (min_max_tpg == 0 || (int)ki->max_threads < min_max_tpg) min_max_tpg = (int)ki->max_threads;
        }
    }
    sum.max_threadgroup_mem_bytes = max_tg_mem;
    sum.min_max_threads_per_tg    = min_max_tpg;
    pm_store_spill_summary(&sum);
    return vst;
}

PmStatus pm_kernel(PmModule module, const char *name, PmKernel *kernel) {
    @autoreleasepool {
        if (!module || !name || !kernel) return PM_ARGUMENT;
        PmModuleImpl *m = (PmModuleImpl *)module;
        int purge_arenas = 0;
        int workers = pm_kc_compute_workers(&purge_arenas);
        double t0 = now();
        MTLComputePipelineDescriptor *desc = nil;
        int hit = 0;
        if (workers <= 1) pthread_mutex_lock(&pm_compile_serial_mu);
        PmStatus st = build_one_kernel(m, name, 1, kernel, &desc, &hit);
        if (workers <= 1) pthread_mutex_unlock(&pm_compile_serial_mu);
        if (st == PM_OK && desc && !m->is_internal && pm_spill_audit_enabled()) {
            PmStatus gst = pm_audit_descriptors_spill(@[ desc ], kernel, 1, 0);
            if (gst != PM_OK) {
                pm_kernel_free(*kernel);
                *kernel = NULL;
                return gst;
            }
        }
        if (st == PM_OK && !hit && m->archive && m->cache_path[0] && desc) {
            id<MTLBinaryArchive> arch = (__bridge id<MTLBinaryArchive>)m->archive;
            NSError *aerr = nil;
            if ([arch addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
                pm_kc_save_archive_atomic(m, arch);
            }
            if (purge_arenas) (void)malloc_zone_pressure_relief(NULL, 0);
        }
        double k_ms = (now() - t0) * 1000.0;
        double base_ms = m->lib_ms_pending ? m->lib_compile_ms : 0.0;
        m->lib_ms_pending = 0;
        if (st == PM_OK && !m->is_internal) pm_record_compile_telemetry(hit, base_ms + k_ms, workers);
        return st;
    }
}

PmStatus pm_kernels_batch(PmModule module, const char *const *names, int count, PmKernel *out_kernels) {
    @autoreleasepool {
        if (!module || !names || !out_kernels || count < 0) return PM_ARGUMENT;
        if (count == 0) return PM_OK;
        PmModuleImpl *m = (PmModuleImpl *)module;
        memset(out_kernels, 0, (size_t)count * sizeof(PmKernel));
        int purge_arenas = 0;
        int workers = pm_kc_compute_workers(&purge_arenas);
        double t0 = now();

        id<MTLBinaryArchive> arch = m->archive ? (__bridge id<MTLBinaryArchive>)m->archive : nil;
        int audit_spills = pm_spill_audit_enabled();
        int can_save = (arch != nil && m->cache_path[0] != '\0') ? 1 : 0;
        int keep_descs = (can_save || audit_spills) ? 1 : 0;
        NSMutableArray *descs = keep_descs ? [NSMutableArray arrayWithCapacity:(NSUInteger)count] : nil;
        if (descs) {
            for (int i = 0; i < count; i++) [descs addObject:[NSNull null]];
        }
        __block int hit_count = 0;
        PmStatus first_err = PM_OK;
        int first_idx = -1;

        if (workers <= 1) {
            /* Low-RAM (< 8 GiB headroom) or explicit 1-worker cap: strictly sequential single-worker build. */
            pthread_mutex_lock(&pm_compile_serial_mu);
            for (int i = 0; i < count; i++) {
                @autoreleasepool {
                    MTLComputePipelineDescriptor *d = nil;
                    PmKernel k = NULL;
                    int hit = 0;
                    PmStatus st = build_one_kernel(m, names[i], 1, &k, keep_descs ? &d : NULL, &hit);
                    if (st == PM_OK) {
                        out_kernels[i] = k;
                        if (hit) hit_count++;
                        if (keep_descs && d && (!hit || audit_spills)) descs[i] = d;
                    } else if (first_err == PM_OK) {
                        first_err = st;
                        first_idx = i;
                    }
                }
            }
            pthread_mutex_unlock(&pm_compile_serial_mu);
        } else {
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_semaphore_t sem = m->archive_from_disk ? nil : dispatch_semaphore_create(workers);
            dispatch_apply((size_t)count, q, ^(size_t idx) {
                if (sem) dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                @autoreleasepool {
                    MTLComputePipelineDescriptor *d = nil;
                    PmKernel k = NULL;
                    int hit = 0;
                    PmStatus st = build_one_kernel(m, names[idx], 1, &k, keep_descs ? &d : NULL, &hit);
                    if (st == PM_OK) {
                        out_kernels[idx] = k;
                        if (hit) {
                            __atomic_add_fetch(&hit_count, 1, __ATOMIC_RELAXED);
                        }
                        if (keep_descs && d && (!hit || audit_spills)) {
                            @synchronized(descs) {
                                descs[idx] = d;
                            }
                        }
                    }
                }
                if (sem) dispatch_semaphore_signal(sem);
            });
            /* Retry any transient XPC compiler failures sequentially (falling back off archive). */
            for (int i = 0; i < count; i++) {
                if (!out_kernels[i]) {
                    MTLComputePipelineDescriptor *d = nil;
                    PmKernel k = NULL;
                    int hit = 0;
                    PmStatus st = build_one_kernel(m, names[i], 0, &k, keep_descs ? &d : NULL, &hit);
                    if (st == PM_OK) {
                        out_kernels[i] = k;
                        if (keep_descs && d) descs[i] = d;
                    } else if (first_err == PM_OK) {
                        first_err = st;
                        first_idx = i;
                    }
                }
            }
        }
        if (first_err != PM_OK) {
            char prev_err[384];
            snprintf(prev_err, sizeof prev_err, "%s", pm_log());
            for (int i = 0; i < count; i++) { pm_kernel_free(out_kernels[i]); out_kernels[i] = NULL; }
            if (first_idx >= 0) note("pm_kernels_batch failed at %s: %s", names[first_idx], prev_err);
            return first_err;
        }
        if (!m->is_internal && audit_spills && descs) {
            PmStatus gst = pm_audit_descriptors_spill(descs, out_kernels, count, 0);
            if (gst != PM_OK) {
                for (int i = 0; i < count; i++) { pm_kernel_free(out_kernels[i]); out_kernels[i] = NULL; }
                return gst;
            }
        }
        int all_hit = (hit_count == count) ? 1 : 0;
        if (!all_hit && can_save) {
            int added = 0;
            for (int i = 0; i < count; i++) {
                id item = descs[i];
                if ([item isKindOfClass:[MTLComputePipelineDescriptor class]]) {
                    NSError *aerr = nil;
                    if ([arch addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)item error:&aerr]) {
                        added++;
                    }
                }
            }
            if (added > 0) {
                pm_kc_save_archive_atomic(m, arch);
            }
        }
        if (!all_hit && purge_arenas) {
            (void)malloc_zone_pressure_relief(NULL, 0);
        }
        double pso_ms = (now() - t0) * 1000.0;
        double base_ms = m->lib_ms_pending ? m->lib_compile_ms : 0.0;
        m->lib_ms_pending = 0;
        if (!m->is_internal) {
            pm_record_compile_telemetry(all_hit, base_ms + pso_ms, workers);
        }
        return PM_OK;
    }
}

PmStatus pm_kernel_free(PmKernel kernel) {
    if (!kernel) return PM_OK;
    PmKernelImpl *k = (PmKernelImpl *)kernel;
    id<MTLComputePipelineState> object = (__bridge_transfer id<MTLComputePipelineState>)k->pso;
    (void)object;
    free(k);
    return PM_OK;
}
PmStatus pm_unload(PmModule module) {
    if (!module) return PM_OK;
    PmModuleImpl *m = (PmModuleImpl *)module;
    id<MTLLibrary> lib = (__bridge_transfer id<MTLLibrary>)m->lib;
    id<MTLBinaryArchive> arch = m->archive ? (__bridge_transfer id<MTLBinaryArchive>)m->archive : nil;
    (void)lib; (void)arch;
    free(m);
    return PM_OK;
}

static PmBufImpl **pm_buf_list = NULL;
static size_t pm_buf_count = 0;
static size_t pm_buf_cap = 0;
static int64_t pm_proc_allocated_bytes = 0;
static int64_t pm_proc_pinned_bytes = 0;
static int64_t pm_cached_host_ram_bytes = 0;
static int pm_heavy_master_fd = -1;
static int pm_heavy_slot_fd = -1;
static int pm_heavy_locked_slots = 0;

static int64_t pm_env_i64(const char *name, int64_t fallback) {
    const char *v = getenv(name);
    if (!v || !v[0]) return fallback;
    char *end = NULL;
    long long parsed = strtoll(v, &end, 10);
    if (end == v) return fallback;
    return (int64_t)parsed;
}

static void pm_lock_dir(char *out, size_t cap) {
    const char *d = getenv("PSIONIC_METAL_LOCK_DIR");
    if (!d || !d[0]) d = "/tmp";
    snprintf(out, cap, "%s", d);
}

static void pm_read_lock_holder(const char *path, char *out, size_t cap) {
    out[0] = '\0';
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    ssize_t n = read(fd, out, cap - 1);
    close(fd);
    if (n <= 0) { out[0] = '\0'; return; }
    out[n] = '\0';
    for (ssize_t i = 0; i < n; i++) {
        if (out[i] == '\n' || out[i] == '\r') { out[i] = '\0'; break; }
    }
}

static void pm_write_lock_holder(int fd, int64_t req_bytes, int slots, int slot_idx) {
    if (fd < 0) return;
    const char *prog = "psionic-metal";
    char ***argvp = _NSGetArgv();
    if (argvp && *argvp && (*argvp)[0]) prog = (*argvp)[0];
    char buf[512];
    int len = snprintf(buf, sizeof buf, "pid=%d slots=%d slot=%d proc_mb=%lld req_mb=%lld cmd=%s\n",
                       (int)getpid(), slots, slot_idx,
                       (long long)(pm_proc_allocated_bytes / (1024LL * 1024LL)),
                       (long long)(req_bytes / (1024LL * 1024LL)),
                       prog);
    if (len > 0) {
        (void)ftruncate(fd, 0);
        (void)lseek(fd, 0, SEEK_SET);
        (void)write(fd, buf, (size_t)len);
    }
}

static void pm_release_heavy_locks_locked(void) {
    if (pm_heavy_slot_fd >= 0) { close(pm_heavy_slot_fd); pm_heavy_slot_fd = -1; }
    if (pm_heavy_master_fd >= 0) { close(pm_heavy_master_fd); pm_heavy_master_fd = -1; }
    pm_heavy_locked_slots = 0;
}

static int pm_ensure_heavy_lock_locked(int64_t req_bytes, int64_t eff_slots, char *holder, size_t holder_cap) {
    holder[0] = '\0';
    if (!mg_needs_heavy_lock(pm_proc_allocated_bytes, req_bytes)) return 1;
    if (pm_heavy_master_fd >= 0 && pm_heavy_locked_slots == (int)eff_slots) return 1;
    /* Upgrading/changing slot mode requires re-acquiring cleanly. */
    pm_release_heavy_locks_locked();

    char dir[384], master_path[448];
    pm_lock_dir(dir, sizeof dir);
    snprintf(master_path, sizeof master_path, "%s/psionic-metal-heavy.lock", dir);

    int mfd = open(master_path, O_CREAT | O_RDWR | O_CLOEXEC, 0666);
    if (mfd < 0) {
        snprintf(holder, holder_cap, "open(%s) errno=%d", master_path, errno);
        return 0;
    }
    (void)fchmod(mfd, 0666);
    int m_op = (eff_slots <= 1) ? (LOCK_EX | LOCK_NB) : (LOCK_SH | LOCK_NB);
    if (flock(mfd, m_op) != 0) {
        close(mfd);
        pm_read_lock_holder(master_path, holder, holder_cap);
        if (!holder[0]) snprintf(holder, holder_cap, "%s contended", master_path);
        return 0;
    }

    if (eff_slots <= 1) {
        pm_write_lock_holder(mfd, req_bytes, 1, 0);
        pm_heavy_master_fd = mfd;
        pm_heavy_locked_slots = 1;
        return 1;
    }

    for (int i = 0; i < (int)eff_slots; i++) {
        char spath[464];
        snprintf(spath, sizeof spath, "%s/psionic-metal-heavy-slot-%d.lock", dir, i);
        int sfd = open(spath, O_CREAT | O_RDWR | O_CLOEXEC, 0666);
        if (sfd < 0) continue;
        (void)fchmod(sfd, 0666);
        if (flock(sfd, LOCK_EX | LOCK_NB) == 0) {
            pm_write_lock_holder(sfd, req_bytes, (int)eff_slots, i);
            pm_heavy_master_fd = mfd;
            pm_heavy_slot_fd = sfd;
            pm_heavy_locked_slots = (int)eff_slots;
            return 1;
        }
        if (!holder[0]) pm_read_lock_holder(spath, holder, holder_cap);
        close(sfd);
    }
    close(mfd);
    if (!holder[0]) snprintf(holder, holder_cap, "all %lld stage slots busy in %s", (long long)eff_slots, dir);
    return 0;
}

static void pm_query_host_metrics(int64_t *out_ram, int64_t *out_wired, int64_t *out_comp, int64_t *out_disk_free) {
    if (pm_cached_host_ram_bytes <= 0) {
        uint64_t mem = 0;
        size_t len = sizeof mem;
        if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0 && mem > 0) {
            pm_cached_host_ram_bytes = (int64_t)mem;
        }
    }
    *out_ram = pm_cached_host_ram_bytes;
    *out_wired = 0;
    *out_comp = 0;
    mach_port_t hp = mach_host_self();
    if (hp != MACH_PORT_NULL) {
        vm_statistics64_data_t vms;
        mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
        if (host_statistics64(hp, HOST_VM_INFO64, (host_info64_t)&vms, &cnt) == KERN_SUCCESS) {
            int64_t psz = (int64_t)vm_kernel_page_size;
            if (psz <= 0) psz = (int64_t)getpagesize();
            *out_wired = (int64_t)vms.wire_count * psz;
            *out_comp = (int64_t)vms.compressor_page_count * psz;
        }
        mach_port_deallocate(mach_task_self(), hp);
    }
    struct statvfs vfs;
    if (statvfs("/System/Volumes/Data", &vfs) == 0 || statvfs("/", &vfs) == 0) {
        *out_disk_free = (int64_t)vfs.f_bavail * (int64_t)vfs.f_frsize;
    } else {
        *out_disk_free = 0;
    }
}

static PmStatus pm_check_admission_locked(size_t req_size) {
    int64_t req = (int64_t)(req_size == 0 ? 16 : req_size);
    int64_t ram_pct = pm_env_i64("PSIONIC_METAL_MAX_RAM_PCT", 0);
    int64_t min_swap_gb = pm_env_i64("PSIONIC_METAL_MIN_SWAP_GB", 0);
    int64_t min_swap_bytes = (min_swap_gb > 0) ? (min_swap_gb * 1073741824LL) : 0;
    int64_t req_slots = pm_env_i64("PSIONIC_METAL_STAGE_SLOTS", 1);
    int64_t eff_slots = mg_clamp_stage_slots(req_slots);

    char holder[512];
    _Bool holds_lock = pm_ensure_heavy_lock_locked(req, eff_slots, holder, sizeof holder) ? 1 : 0;

    int64_t host_ram = 0, host_wired = 0, host_comp = 0, disk_free = 0;
    pm_query_host_metrics(&host_ram, &host_wired, &host_comp, &disk_free);

    int64_t verdict = mg_admit_alloc(host_ram, host_wired, host_comp, disk_free,
                                     pm_proc_allocated_bytes, req,
                                     ram_pct, min_swap_bytes, eff_slots, holds_lock);
    if (verdict == 0) return PM_OK;

    if (pm_proc_allocated_bytes < 4294967296LL) {
        pm_release_heavy_locks_locked();
    }
    double gib = 1073741824.0;
    if (verdict == 2) {
        note("Metal admission refused (%0.2f GiB req, %0.2f GiB proc): heavy Metal lock busy (%s); "
             "only 1 >=4 GiB local Metal model may run at once (or set PSIONIC_METAL_STAGE_SLOTS=2 for Mode S2 splits)",
             (double)req / gib, (double)pm_proc_allocated_bytes / gib, holder[0] ? holder : "contended");
    } else if (verdict == 3) {
        int64_t req_floor = mg_clamp_min_swap_bytes(min_swap_bytes);
        note("Metal admission refused (%0.2f GiB req): swap disk low on /System/Volumes/Data "
             "(%0.2f GiB free < %0.2f GiB safety floor)",
             (double)req / gib, (double)disk_free / gib, (double)req_floor / gib);
    } else if (verdict == 4) {
        int64_t eff_pct = mg_clamp_ram_pct(ram_pct);
        note("Metal admission refused (%0.2f GiB req): Unified RAM watermark exceeded "
             "(wired=%0.2f GiB + compressed=%0.2f GiB + req=%0.2f GiB > %lld%% of %0.0f GiB)",
             (double)req / gib, (double)host_wired / gib, (double)host_comp / gib,
             (double)req / gib, (long long)eff_pct, (double)host_ram / gib);
    } else if (verdict == 5) {
        int64_t eff_pct = mg_clamp_ram_pct(ram_pct);
        double stage_cap_gib = ((double)((host_ram * eff_pct) / 100) / (double)eff_slots) / gib;
        note("Metal admission refused (%0.2f GiB req, %0.2f GiB proc): exceeds stage share cap %0.2f GiB (slots=%lld)",
             (double)req / gib, (double)pm_proc_allocated_bytes / gib, stage_cap_gib, (long long)eff_slots);
    } else {
        note("Metal admission refused (verdict=%lld, req=%zu)", (long long)verdict, req_size);
    }
    return PM_MEMORY;
}

static PmStatus wrap_buf_impl_locked(id<MTLBuffer> b, int ro, PmBuffer *buffer) {
    PmBufImpl *bi = (PmBufImpl *)malloc(sizeof *bi);
    if (!bi) return PM_MEMORY;
    if (pm_buf_count >= pm_buf_cap) {
        size_t ncap = pm_buf_cap ? (pm_buf_cap * 2u) : 64u;
        PmBufImpl **nlist = (PmBufImpl **)realloc(pm_buf_list, ncap * sizeof(PmBufImpl *));
        if (!nlist) {
            free(bi);
            return PM_MEMORY;
        }
        pm_buf_list = nlist;
        pm_buf_cap = ncap;
    }
    bi->gpu_addr = b.gpuAddress;
    bi->length = b.length;
    bi->contents = b.contents;
    bi->pinned_m4 = 0;
    bi->is_ro = ro ? 1 : 0;
    if (ro) [live_ro addObject:b];
    else [live addObject:b];
    live_dirty = 1;
    int64_t b_len = (int64_t)b.length;
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
        if (m4_enabled) {
            int64_t ws = (int64_t)device.recommendedMaxWorkingSetSize;
            int64_t dev_cur = (int64_t)device.currentAllocatedSize;
            int64_t dev_prior = (dev_cur >= b_len) ? (dev_cur - b_len) : 0;
            if (mg_should_pin_residency(pm_proc_pinned_bytes, dev_prior, b_len, ws)) {
                [m4_res addAllocation:b];
                m4_res_dirty = 1;
                bi->pinned_m4 = 1;
                pm_proc_pinned_bytes += b_len;
            } else {
                /* Exceeded 60% working-set pin cap: detach persistent m4_res so Metal 3
                   per-batch useResources keeps buffers pageable instead of wiring RAM. */
                [m4_queue removeResidencySet:m4_res];
                [queue removeResidencySet:m4_res];
                m4_enabled = 0;
            }
        }
    }
#endif
    pm_proc_allocated_bytes += b_len;
    bi->buf = (__bridge_retained void *)b;
    pm_buf_list[pm_buf_count++] = bi;
    __atomic_add_fetch(&pm_user_alloc_cnt, 1, __ATOMIC_RELAXED);
    *buffer = bi;
    return PM_OK;
}

static PmStatus alloc_buffer(size_t bytes, PmBuffer *buffer, int zero) {
    @autoreleasepool {
        if (!device) return PM_ABSENT;
        if (bytes == 0) bytes = 16;
        pthread_mutex_lock(&pm_guard_mu);
        PmStatus adm = pm_check_admission_locked(bytes);
        if (adm != PM_OK) {
            pthread_mutex_unlock(&pm_guard_mu);
            return adm;
        }
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!b) {
            if (pm_proc_allocated_bytes < 4294967296LL) pm_release_heavy_locks_locked();
            pthread_mutex_unlock(&pm_guard_mu);
            note("cannot allocate %zu bytes", bytes);
            return PM_MEMORY;
        }
        if (zero) memset(b.contents, 0, bytes);
        PmStatus ws = wrap_buf_impl_locked(b, 0, buffer);
        pthread_mutex_unlock(&pm_guard_mu);
        return ws;
    }
}
PmStatus pm_alloc(size_t bytes, PmBuffer *buffer) { return alloc_buffer(bytes, buffer, 1); }
PmStatus pm_wrap(void *bytes, size_t length, PmBuffer *buffer) {
    @autoreleasepool {
        if (!device) return PM_ABSENT;
        size_t page = (size_t)getpagesize();
        if (!bytes || length == 0 || (uintptr_t)bytes % page || length % page) { note("pm_wrap needs page-aligned memory"); return PM_ARGUMENT; }
        pthread_mutex_lock(&pm_guard_mu);
        PmStatus adm = pm_check_admission_locked(length);
        if (adm != PM_OK) {
            pthread_mutex_unlock(&pm_guard_mu);
            return adm;
        }
        id<MTLBuffer> b = [device newBufferWithBytesNoCopy:bytes length:length options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked deallocator:nil];
        if (!b) {
            if (pm_proc_allocated_bytes < 4294967296LL) pm_release_heavy_locks_locked();
            pthread_mutex_unlock(&pm_guard_mu);
            note("cannot wrap %zu bytes", length);
            return PM_MEMORY;
        }
        PmStatus ws = wrap_buf_impl_locked(b, 1, buffer);
        pthread_mutex_unlock(&pm_guard_mu);
        return ws;
    }
}
PmStatus pm_alloc_unset(size_t bytes, PmBuffer *buffer) { return alloc_buffer(bytes, buffer, 0); }

void pm_mark_readonly(PmBuffer buffer) {
    if (!buffer) return;
    pthread_mutex_lock(&pm_guard_mu);
    PmBufImpl *bi = (PmBufImpl *)buffer;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)bi->buf;
    bi->is_ro = 1;
    if ([live containsObject:b]) {
        [live removeObjectIdenticalTo:b];
        [live_ro addObject:b];
        live_dirty = 1;
    }
    pthread_mutex_unlock(&pm_guard_mu);
}

PmStatus pm_zero_buffer(PmBuffer buffer, size_t offset, size_t bytes) {
    if (!buffer) return PM_ARGUMENT;
    PmBufImpl *bi = (PmBufImpl *)buffer;
    if (offset > (size_t)bi->length) return PM_ARGUMENT;
    size_t max_len = (size_t)bi->length - offset;
    size_t len = (bytes == 0 || bytes > max_len) ? max_len : bytes;
    if (len == 0) return PM_OK;
    @autoreleasepool {
        if (queue && bi->buf) {
            id<MTLBuffer> b = (__bridge id<MTLBuffer>)bi->buf;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (cb) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                if (blit) {
                    if (m3_fence_armed && m3_queue_fence) [blit waitForFence:m3_queue_fence];
                    [blit fillBuffer:b range:NSMakeRange((NSUInteger)offset, (NSUInteger)len) value:0];
                    if (m3_queue_fence) { [blit updateFence:m3_queue_fence]; m3_fence_armed = 1; }
                    [blit endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status == MTLCommandBufferStatusCompleted) {
                        return PM_OK;
                    }
                }
            }
        }
    }
    if (bi->contents) {
        volatile uint8_t *vp = (volatile uint8_t *)bi->contents + offset;
        for (size_t i = 0; i < len; i++) vp[i] = 0u;
        return PM_OK;
    }
    return PM_DEVICE;
}

PmStatus pm_free(PmBuffer buffer) {
    if (!buffer) return PM_OK;
    pthread_mutex_lock(&pm_guard_mu);
    PmBufImpl *bi = (PmBufImpl *)buffer;
    for (size_t i = 0; i < pm_buf_count; i++) {
        if (pm_buf_list[i] == bi) {
            pm_buf_list[i] = pm_buf_list[--pm_buf_count];
            break;
        }
    }
    int64_t b_len = (int64_t)bi->length;
    id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)bi->buf;
    [live removeObjectIdenticalTo:b];
    [live_ro removeObjectIdenticalTo:b];
    live_dirty = 1;
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
        if (bi->pinned_m4 && m4_res) {
            [m4_res removeAllocation:b];
            m4_res_dirty = 1;
            if (pm_proc_pinned_bytes >= b_len) pm_proc_pinned_bytes -= b_len;
            else pm_proc_pinned_bytes = 0;
        }
    }
#endif
    if (pm_proc_allocated_bytes >= b_len) pm_proc_allocated_bytes -= b_len;
    else pm_proc_allocated_bytes = 0;
    if (pm_proc_allocated_bytes < 4294967296LL) {
        pm_release_heavy_locks_locked();
    }
    free(bi);
    pthread_mutex_unlock(&pm_guard_mu);
    return PM_OK;
}

void *pm_contents(PmBuffer buffer) { return buffer ? ((PmBufImpl *)buffer)->contents : NULL; }
uint64_t pm_user_buffer_alloc_count(void) { return __atomic_load_n(&pm_user_alloc_cnt, __ATOMIC_RELAXED); }
uint64_t pm_buffer_gpu_address(PmBuffer buffer) { return buffer ? ((PmBufImpl *)buffer)->gpu_addr : 0ULL; }
uint64_t pm_recover_count(void) { return __atomic_load_n(&pm_recover_cnt, __ATOMIC_ACQUIRE); }
int pm_is_queue_poisoned(void) { return __atomic_load_n(&pm_queue_poisoned, __ATOMIC_ACQUIRE); }
void pm_inject_cb_fault_once(void) { __atomic_store_n(&pm_inject_fault_pending, 1, __ATOMIC_SEQ_CST); }
uint64_t pm_self_queue_event_waits_encoded(void) { return __atomic_load_n(&pm_self_waits_encoded, __ATOMIC_RELAXED); }
uint64_t pm_self_queue_event_waits_elided(void) { return __atomic_load_n(&pm_self_waits_elided, __ATOMIC_RELAXED); }

/* Tear down (when `is_recovery != 0`) and rebuild Metal 3 `queue` + Metal 4 `m4_queue`,
   `m4_alloc[2]`, `m4_cb[2]`, `m4_at[2]`, `m4_arg_ring[2]`, `m4_errors[2]`, `m4_ev`, and
   `MTLResidencySet` (`m4_res`), re-binding all existing `pm_buf_list` (`live` + `live_ro`)
   `MTLBuffer` allocations without freeing or reallocating any resident model weight `MTLBuffer`s.
   Caller MUST hold `pm_guard_mu`. */
static PmStatus pm_rebuild_queues_locked(int is_recovery) {
    @autoreleasepool {
        if (!device) return PM_ABSENT;
        uint64_t new_gen = is_recovery
            ? __atomic_add_fetch(&pm_queue_gen, 1, __ATOMIC_SEQ_CST)
            : __atomic_load_n(&pm_queue_gen, __ATOMIC_ACQUIRE);

#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            for (int s = 0; s < 2; s++) {
                if (m4_batch_slots[s].encoder) {
                    id<MTL4ComputeCommandEncoder> enc4 = (__bridge_transfer id<MTL4ComputeCommandEncoder>)m4_batch_slots[s].encoder;
                    m4_batch_slots[s].encoder = NULL;
                    [enc4 endEncoding];
                    if (m4_cb[s]) [m4_cb[s] endCommandBuffer];
                }
                memset(&m4_batch_slots[s], 0, sizeof(m4_batch_slots[s]));
                m4_arg_off[s] = 0;
                m4_arg_ptr[s] = NULL;
                m4_arg_gpu[s] = 0;
                m4_t_submit[s] = 0.0;
                m4_slot_injected_ticket[s] = 0;
                __atomic_store_n(&m4_slot_has_err[s], 0, __ATOMIC_RELEASE);
                m4_slot_err_msg[s][0] = '\0';
            }
            if (m4_res) {
                if (m4_enabled && m4_queue) [m4_queue removeResidencySet:m4_res];
                if (m4_enabled && queue) [queue removeResidencySet:m4_res];
                [m4_res endResidency];
            }
            for (int s = 0; s < 2; s++) {
                m4_commit_opts[s] = nil;
                m4_cb[s] = nil;
                m4_alloc[s] = nil;
                m4_at[s] = nil;
                m4_arg_ring[s] = nil;
                m4_errors[s] = nil;
            }
            m4_ev = nil;
            m4_res = nil;
            m4_queue = nil;
            m4_enabled = 0;
            m4_res_dirty = 0;
        }
#endif
        shared_errors = nil;
        m3_queue_fence = nil;
        m3_fence_armed = 0;
        queue = nil;
        pm_proc_pinned_bytes = 0;
        for (size_t i = 0; i < pm_buf_count; i++) {
            pm_buf_list[i]->pinned_m4 = 0;
        }
        live_dirty = 1;

        queue = [device newCommandQueueWithMaxCommandBufferCount:64];
        m3_queue_fence = [device newFence];
        shared_errors = [device newBufferWithLength:8 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!queue || !m3_queue_fence || !shared_errors) {
            note("failed to create Metal command queue, fence, or shared error buffer");
            return PM_MEMORY;
        }
        memset(shared_errors.contents, 0, 8);

#if defined(__MAC_26_0)
        const char *m3 = getenv("PM_METAL3");
        if (@available(macOS 26.0, *)) {
            if (!m3 || m3[0] == '0') {
                NSError *err = nil;
                m4_queue = [device newMTL4CommandQueue];
                MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
                atd.maxBufferBindCount = 4;
                MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
                NSUInteger need_cap = (NSUInteger)(pm_buf_count + 16u);
                rsd.initialCapacity = (need_cap > 512u) ? need_cap : 512u;
                m4_res = m4_queue ? [device newResidencySetWithDescriptor:rsd error:&err] : nil;
                m4_arg_cap = 8 * 1024 * 1024;
                m4_ev = m4_res ? [device newSharedEvent] : nil;
                int ok = (m4_ev != nil);
                if (ok && is_recovery) {
                    m4_ev_val += 4ULL;
                    m4_recovered_ev_floor = m4_ev_val;
                    m4_ev.signaledValue = m4_ev_val;
                }
                for (int s = 0; s < 2 && ok; s++) {
                    m4_alloc[s] = [device newCommandAllocator];
                    m4_cb[s] = [device newCommandBuffer];
                    m4_at[s] = [device newArgumentTableWithDescriptor:atd error:&err];
                    m4_arg_ring[s] = [device newBufferWithLength:m4_arg_cap options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                    m4_errors[s] = [device newBufferWithLength:8 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
                    m4_commit_opts[s] = [MTL4CommitOptions new];
                    if (!m4_alloc[s] || !m4_cb[s] || !m4_at[s] || !m4_arg_ring[s] || !m4_errors[s] || !m4_commit_opts[s]) {
                        ok = 0;
                    } else {
                        int sl_cap = s;
                        uint64_t gen_cap = new_gen;
                        [m4_commit_opts[s] addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                            if (!fb || !fb.error) return;
                            if (__atomic_load_n(&pm_queue_gen, __ATOMIC_ACQUIRE) != gen_cap) return;
                            const char *d = fb.error.localizedDescription ? fb.error.localizedDescription.UTF8String : "MTL4CommandQueueError";
                            snprintf(m4_slot_err_msg[sl_cap], sizeof(m4_slot_err_msg[sl_cap]), "%s (code=%ld)",
                                     d ? d : "MTL4CommandQueueError", (long)fb.error.code);
                            __atomic_store_n(&m4_slot_has_err[sl_cap], 1, __ATOMIC_RELEASE);
                        }];
                    }
                }
                if (ok) {
                    int pin_all_ok = 1;
                    int64_t ws = (int64_t)device.recommendedMaxWorkingSetSize;
                    int64_t running_pinned = 0;
                    for (size_t i = 0; i < pm_buf_count; i++) {
                        PmBufImpl *bi = pm_buf_list[i];
                        int64_t b_len = (int64_t)bi->length;
                        if (mg_should_pin_residency(running_pinned, running_pinned, b_len, ws)) {
                            running_pinned += b_len;
                        } else {
                            pin_all_ok = 0;
                            break;
                        }
                    }
                    if (pin_all_ok) {
                        [m4_res addAllocation:shared_errors];
                        for (int s = 0; s < 2; s++) {
                            m4_arg_ptr[s] = (uint8_t *)m4_arg_ring[s].contents;
                            m4_arg_gpu[s] = m4_arg_ring[s].gpuAddress;
                            memset(m4_errors[s].contents, 0, 8);
                            [m4_res addAllocation:m4_arg_ring[s]];
                            [m4_res addAllocation:m4_errors[s]];
                        }
                        for (size_t i = 0; i < pm_buf_count; i++) {
                            PmBufImpl *bi = pm_buf_list[i];
                            id<MTLBuffer> mb = (__bridge id<MTLBuffer>)bi->buf;
                            [m4_res addAllocation:mb];
                            bi->pinned_m4 = 1;
                        }
                        pm_proc_pinned_bytes = running_pinned;
                        [m4_res commit];
                        [m4_queue addResidencySet:m4_res];
                        [queue addResidencySet:m4_res];
                        m4_res_dirty = 0;
                        m4_fn_set_addr = (ImpM4SetAddr)[(NSObject *)m4_at[0] methodForSelector:@selector(setAddress:atIndex:)];
                        m4_enabled = 1;
                    } else {
                        /* Exceeded 60% working-set pin cap: keep Metal 3 per-batch useResources active. */
                        for (int s = 0; s < 2; s++) {
                            m4_arg_ptr[s] = (uint8_t *)m4_arg_ring[s].contents;
                            m4_arg_gpu[s] = m4_arg_ring[s].gpuAddress;
                            memset(m4_errors[s].contents, 0, 8);
                        }
                        m4_res = nil;
                        m4_enabled = 0;
                    }
                }
            }
        }
#endif
        __atomic_store_n(&pm_queue_poisoned, 0, __ATOMIC_SEQ_CST);
        if (is_recovery) {
            __atomic_add_fetch(&pm_recover_cnt, 1, __ATOMIC_SEQ_CST);
        }
        return PM_OK;
    }
}

PmStatus pm_recover_queue(void) {
    pthread_mutex_lock(&pm_guard_mu);
    if (!device) {
        pthread_mutex_unlock(&pm_guard_mu);
        note("pm_recover_queue: no Metal device open");
        return PM_ABSENT;
    }
    PmStatus st = pm_rebuild_queues_locked(1);
    pthread_mutex_unlock(&pm_guard_mu);
    return st;
}

static int prof_batch_seq = 0;

static id<MTLComputeCommandEncoder> prof_open_pass(PmBatchImpl *b, id<MTLCommandBuffer> cmds, int idx) {
    MTLComputePassDescriptor *desc = [MTLComputePassDescriptor computePassDescriptor];
    desc.dispatchType = b->dtype;
    if (b->prof_csb && idx < b->prof_cap) {
        desc.sampleBufferAttachments[0].sampleBuffer = (__bridge id<MTLCounterSampleBuffer>)b->prof_csb;
        desc.sampleBufferAttachments[0].startOfEncoderSampleIndex = (NSUInteger)(idx * 2);
        desc.sampleBufferAttachments[0].endOfEncoderSampleIndex = (NSUInteger)(idx * 2 + 1);
    }
    id<MTLComputeCommandEncoder> enc = [cmds computeCommandEncoderWithDescriptor:desc];
    if (idx > 0 && b->prof_fence) {
        [enc waitForFence:(__bridge id<MTLFence>)b->prof_fence];
    }
    NSUInteger n = live.count;
    NSUInteger n_ro = live_ro.count;
    if (n) [enc useResources:live_cache count:n usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    if (n_ro) [enc useResources:live_ro_cache count:n_ro usage:MTLResourceUsageRead];
    [enc setBuffer:shared_errors offset:0 atIndex:1];
    b->last_pipeline = NULL;
    NSObject *enc_obj = (NSObject *)enc;
    b->fn_set_pso = (ImpSetPSO)[enc_obj methodForSelector:@selector(setComputePipelineState:)];
    b->fn_set_bytes = (ImpSetBytes)[enc_obj methodForSelector:@selector(setBytes:length:atIndex:)];
    b->fn_dispatch_tg = (ImpDispatchTG)[enc_obj methodForSelector:@selector(dispatchThreadgroups:threadsPerThreadgroup:)];
    b->fn_dispatch_threads = (ImpDispatchTG)[enc_obj methodForSelector:@selector(dispatchThreads:threadsPerThreadgroup:)];
    b->fn_barrier = (ImpBarrier)[enc_obj methodForSelector:@selector(memoryBarrierWithScope:)];
    return enc;
}

static void prof_close_pass(PmBatchImpl *b) {
    if (!b->encoder) return;
    id<MTLComputeCommandEncoder> old_enc = (__bridge_transfer id<MTLComputeCommandEncoder>)b->encoder;
    if (b->prof_fence) {
        [old_enc updateFence:(__bridge id<MTLFence>)b->prof_fence];
    }
    [old_enc endEncoding];
    b->encoder = NULL;
}

void pm_commit_residency(void) {
#if defined(__MAC_26_0)
    @autoreleasepool {
        if (m4_enabled && m4_res_dirty) {
            if (@available(macOS 26.0, *)) {
                [m4_res commit];
                m4_res_dirty = 0;
            }
        }
    }
#endif
}

static PmStatus begin_impl(PmBatch *batch, MTLDispatchType dtype, int slot) {
    @autoreleasepool {
        if (!device) return PM_ABSENT;
        if (__atomic_load_n(&pm_queue_poisoned, __ATOMIC_ACQUIRE) != 0) {
            PmStatus rst = pm_recover_queue();
            if (rst != PM_OK) return rst;
        }
        int pmode = 0;
        const char *penv = getenv("PM_PASS_PROF");
        if (penv && penv[0] != '0') {
            int seq = ++prof_batch_seq;
            int target = getenv("PM_PASS_PROF_STEP") ? atoi(getenv("PM_PASS_PROF_STEP")) : 10;
            if ((target < 0 && seq >= -target) || seq == target) pmode = atoi(penv);
        }
        if (!shared_errors) {
            shared_errors = [device newBufferWithLength:8 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        }
#if defined(__MAC_26_0)
        if (m4_enabled && !pmode && dtype == MTLDispatchTypeConcurrent) {
            if (@available(macOS 26.0, *)) {
                int sl = slot & 1;
                PmBatchImpl *b = &m4_batch_slots[sl];
                memset(b, 0, sizeof *b);
                b->dtype = dtype;
                b->m4_slot = sl;
                memset(m4_errors[sl].contents, 0, 8);
                if (m4_res_dirty) {
                    [m4_res commit];
                    m4_res_dirty = 0;
                }
                m4_arg_off[sl] = 0;
                [m4_alloc[sl] reset];
                [m4_cb[sl] beginCommandBufferWithAllocator:m4_alloc[sl]];
                id<MTL4ComputeCommandEncoder> enc4 = [m4_cb[sl] computeCommandEncoder];
                if (m4_ev_val > m4_recovered_ev_floor) {
                    /* Native Metal 4 intra-queue consumer barrier orders pipelined `m4_cb[0..1]`
                       dispatches without encoding a self-queue `MTLSharedEvent` wait! */
                    [enc4 barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                                     beforeStages:MTLStageDispatch
                                visibilityOptions:MTL4VisibilityOptionDevice];
                }
                m4_fn_set_addr(m4_at[sl], @selector(setAddress:atIndex:), m4_errors[sl].gpuAddress, 1);
                [enc4 setArgumentTable:m4_at[sl]];
                if (!m4_fn_set_pso) {
                    NSObject *enc_obj = (NSObject *)enc4;
                    m4_fn_set_pso = (ImpSetPSO)[enc_obj methodForSelector:@selector(setComputePipelineState:)];
                    m4_fn_dispatch_tg = (ImpDispatchTG)[enc_obj methodForSelector:@selector(dispatchThreadgroups:threadsPerThreadgroup:)];
                    m4_fn_dispatch_threads = (ImpDispatchTG)[enc_obj methodForSelector:@selector(dispatchThreads:threadsPerThreadgroup:)];
                    m4_fn_barrier = (ImpM4Barrier)[enc_obj methodForSelector:@selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:)];
                }
                b->fn_set_pso = m4_fn_set_pso;
                b->fn_dispatch_tg = m4_fn_dispatch_tg;
                b->fn_dispatch_threads = m4_fn_dispatch_threads;
                b->fn_m4_barrier = m4_fn_barrier;
                b->is_m4 = 1;
                b->encoder = (__bridge_retained void *)enc4;
                b->errors = (__bridge void *)m4_errors[sl];
                *batch = b;
                return PM_OK;
            }
        }
#endif
        PmBatchImpl *b = (PmBatchImpl *)calloc(1, sizeof *b);
        if (!b) return PM_MEMORY;
        b->dtype = dtype;
        b->m4_slot = (slot & 1);
        memset(shared_errors.contents, 0, 8);
        id<MTLCommandBuffer> cmds = [queue commandBufferWithUnretainedReferences];
        NSUInteger n = live.count;
        NSUInteger n_ro = live_ro.count;
        if (live_dirty) {
            if (n > live_cache_cap) {
                free(live_cache);
                live_cache_cap = n * 2;
                live_cache = (__unsafe_unretained id<MTLResource> *)malloc(live_cache_cap * sizeof(id<MTLResource>));
            }
            for (NSUInteger i = 0; i < n; i++) live_cache[i] = live[i];
            if (n_ro > live_ro_cache_cap) {
                free(live_ro_cache);
                live_ro_cache_cap = n_ro * 2;
                live_ro_cache = (__unsafe_unretained id<MTLResource> *)malloc(live_ro_cache_cap * sizeof(id<MTLResource>));
            }
            for (NSUInteger i = 0; i < n_ro; i++) live_ro_cache[i] = live_ro[i];
            live_dirty = 0;
        }
        id<MTLComputeCommandEncoder> enc = nil;
        if (pmode) {
            b->prof_mode = pmode;
            b->prof_cap = 2048;
            b->prof_recs = (PmProfRec *)calloc((size_t)b->prof_cap, sizeof(PmProfRec));
            id<MTLFence> fence = [device newFence];
            if (fence) b->prof_fence = (__bridge_retained void *)fence;
            id<MTLCounterSet> tsSet = nil;
            for (id<MTLCounterSet> cs in device.counterSets) {
                if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) { tsSet = cs; break; }
            }
            if (tsSet) {
                MTLCounterSampleBufferDescriptor *cd = [MTLCounterSampleBufferDescriptor new];
                cd.counterSet = tsSet;
                cd.sampleCount = (NSUInteger)(b->prof_cap * 2);
                cd.storageMode = MTLStorageModeShared;
                NSError *cerr = nil;
                id<MTLCounterSampleBuffer> csb = [device newCounterSampleBufferWithDescriptor:cd error:&cerr];
                if (csb) b->prof_csb = (__bridge_retained void *)csb;
            }
            if (pmode == 2) {
                enc = prof_open_pass(b, cmds, 0);
                b->prof_recs[0].name = "wave_0";
                b->prof_count = 1;
            }
        }
        if (!pmode) {
            enc = [cmds computeCommandEncoderWithDispatchType:dtype];
            if (m3_fence_armed && m3_queue_fence) {
                [enc waitForFence:m3_queue_fence];
            }
            if (n) {
                [enc useResources:live_cache count:n usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            }
            if (n_ro) {
                [enc useResources:live_ro_cache count:n_ro usage:MTLResourceUsageRead];
            }
            [enc setBuffer:shared_errors offset:0 atIndex:1];
            NSObject *enc_obj = (NSObject *)enc;
            b->fn_set_pso = (ImpSetPSO)[enc_obj methodForSelector:@selector(setComputePipelineState:)];
            b->fn_set_bytes = (ImpSetBytes)[enc_obj methodForSelector:@selector(setBytes:length:atIndex:)];
            b->fn_dispatch_tg = (ImpDispatchTG)[enc_obj methodForSelector:@selector(dispatchThreadgroups:threadsPerThreadgroup:)];
            b->fn_dispatch_threads = (ImpDispatchTG)[enc_obj methodForSelector:@selector(dispatchThreads:threadsPerThreadgroup:)];
            b->fn_barrier = (ImpBarrier)[enc_obj methodForSelector:@selector(memoryBarrierWithScope:)];
        }
        b->commands = (__bridge_retained void *)cmds;
        b->encoder = enc ? (__bridge_retained void *)enc : NULL;
        b->errors = (__bridge void *)shared_errors;
        *batch = b;
        return PM_OK;
    }
}

PmStatus pm_begin(PmBatch *batch) { return begin_impl(batch, MTLDispatchTypeSerial, 0); }
PmStatus pm_begin_concurrent(PmBatch *batch) { return begin_impl(batch, MTLDispatchTypeConcurrent, 0); }
int pm_is_m4(void) { return m4_enabled; }
PmStatus pm_begin_concurrent_slot(PmBatch *batch, int slot) { return begin_impl(batch, MTLDispatchTypeConcurrent, slot); }
void pm_patch_first_arg_int(PmBatch batch, int64_t value) {
    PmBatchImpl *b = (PmBatchImpl *)batch;
#if defined(__MAC_26_0)
    if (b && b->is_m4) {
        memcpy(m4_arg_ptr[b->m4_slot] + 8, &value, 8);
    }
#else
    (void)b; (void)value;
#endif
}
void pm_abort(PmBatch batch) {
    if (!batch) return;
    @autoreleasepool {
        PmBatchImpl *b = (PmBatchImpl *)batch;
#if defined(__MAC_26_0)
        if (b->is_m4) {
            if (@available(macOS 26.0, *)) {
                int sl = b->m4_slot;
                id<MTL4ComputeCommandEncoder> enc4 = (__bridge_transfer id<MTL4ComputeCommandEncoder>)b->encoder;
                b->encoder = NULL;
                [enc4 endEncoding];
                [m4_cb[sl] endCommandBuffer];
                /* Detach uncommitted command buffer from m4_alloc[sl] before next begin_impl resets the allocator. */
                m4_cb[sl] = [device newCommandBuffer];
                return;
            }
        }
#endif
        id<MTLComputeCommandEncoder> enc = b->encoder ? (__bridge_transfer id<MTLComputeCommandEncoder>)b->encoder : nil;
        id<MTLCommandBuffer> cmds = (__bridge_transfer id<MTLCommandBuffer>)b->commands;
        id<MTLCounterSampleBuffer> prof_csb = b->prof_csb ? (__bridge_transfer id<MTLCounterSampleBuffer>)b->prof_csb : nil;
        id<MTLFence> prof_fence = b->prof_fence ? (__bridge_transfer id<MTLFence>)b->prof_fence : nil;
        if (enc) [enc endEncoding];
        (void)cmds; (void)prof_csb; (void)prof_fence;
        free(b->prof_recs);
        free(b);
    }
}
void pm_barrier(PmBatch batch) {
    PmBatchImpl *b = (PmBatchImpl *)batch;
#if defined(__MAC_26_0)
    if (b->is_m4) {
        if (@available(macOS 26.0, *)) {
            b->fn_m4_barrier((__bridge id)b->encoder, @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:),
                             MTLStageDispatch, MTLStageDispatch, MTL4VisibilityOptionDevice);
        }
        return;
    }
#endif
    if (b->prof_mode == 1 && b->prof_count < b->prof_cap) return;
    if (b->prof_mode == 2 && b->prof_count < b->prof_cap) {
        prof_close_pass(b);
        id<MTLCommandBuffer> cmds = (__bridge id<MTLCommandBuffer>)b->commands;
        int idx = b->prof_count++;
        id<MTLComputeCommandEncoder> new_enc = prof_open_pass(b, cmds, idx);
        b->encoder = (__bridge_retained void *)new_enc;
        return;
    }
    b->fn_barrier((__bridge id)b->encoder, @selector(memoryBarrierWithScope:), MTLBarrierScopeBuffers);
}

PmStatus pm_launch(PmBatch batch, PmKernel kernel, int64_t items, int lanes, int block, const PmArg *args, int count) {
    PmBatchImpl *b = (PmBatchImpl *)batch;
    PmKernelImpl *k = (PmKernelImpl *)kernel;
    if (items < 0 || (lanes != 1 && (lanes % 32 != 0 || lanes > 1024)) || count < 0 || count > 32) { note("malformed launch"); return PM_ARGUMENT; }
    if (items == 0) return PM_OK;
    uint8_t stack_bytes[8 + 32 * 16];
    uint8_t *dst = stack_bytes;
#if defined(__MAC_26_0)
    size_t ring_off = 0;
    if (b->is_m4) {
        int sl = b->m4_slot;
        ring_off = (m4_arg_off[sl] + 15) & ~(size_t)15;
        if (ring_off + sizeof(stack_bytes) > m4_arg_cap) { note("Metal 4 argument ring overflow"); return PM_MEMORY; }
        dst = m4_arg_ptr[sl] + ring_off;
    }
#endif
    size_t at = 8;
    memcpy(dst, &items, 8);
    for (int i = 0; i < count; i++) {
        const PmArg *a = &args[i];
        switch (a->kind) {
            case PM_ARG_INT:
                memcpy(dst + at, &a->i, 8);
                at += 8;
                break;
            case PM_ARG_U32: {
                uint64_t v = (uint32_t)a->i;
                memcpy(dst + at, &v, 8);
                at += 8;
                break;
            }
            case PM_ARG_F32: {
                float v = (float)a->f;
                uint64_t z = 0;
                memcpy(&z, &v, 4);
                memcpy(dst + at, &z, 8);
                at += 8;
                break;
            }
            case PM_ARG_F64: {
                float hi = (float)a->f, lo = (float)(a->f - (double)hi);
                memcpy(dst + at, &hi, 4);
                memcpy(dst + at + 4, &lo, 4);
                at += 8;
                break;
            }
            case PM_ARG_VIEW: {
                PmBufImpl *bi = (PmBufImpl *)a->buffer;
                if (!bi) { note("argument %d: a view without a buffer", i); return PM_ARGUMENT; }
                if (a->offset < 0 || a->count < 0 || (NSUInteger)a->offset > bi->length ||
                    (NSUInteger)a->count > bi->length - (NSUInteger)a->offset) {
                    note("argument %d: a view outside its buffer", i); return PM_ARGUMENT;
                }
                uint64_t address = bi->gpu_addr + (uint64_t)a->offset;
                memcpy(dst + at, &address, 8);
                memcpy(dst + at + 8, &a->count, 8);
                at += 16;
                break;
            }
            default: note("argument %d: unknown kind", i); return PM_ARGUMENT;
        }
    }
    if (b->prof_mode == 1 && b->prof_count < b->prof_cap) {
        prof_close_pass(b);
        id<MTLCommandBuffer> cmds = (__bridge id<MTLCommandBuffer>)b->commands;
        int idx = b->prof_count++;
        b->prof_recs[idx].name = k->name;
        b->prof_recs[idx].items = items;
        b->prof_recs[idx].lanes = lanes;
        id<MTLComputeCommandEncoder> new_enc = prof_open_pass(b, cmds, idx);
        b->encoder = (__bridge_retained void *)new_enc;
    } else if (b->prof_mode == 2 && b->prof_count > 0 && b->prof_count <= b->prof_cap) {
        if (!b->prof_recs[b->prof_count - 1].name) {
            b->prof_recs[b->prof_count - 1].name = k->name;
            b->prof_recs[b->prof_count - 1].items = items;
            b->prof_recs[b->prof_count - 1].lanes = lanes;
        }
    }
    id enc = (__bridge id)b->encoder;
    if (b->last_pipeline != kernel) {
        b->fn_set_pso(enc, @selector(setComputePipelineState:), (__bridge id<MTLComputePipelineState>)k->pso);
        b->last_pipeline = kernel;
    }
#if defined(__MAC_26_0)
    if (b->is_m4) {
        if (@available(macOS 26.0, *)) {
            int sl = b->m4_slot;
            m4_arg_off[sl] = ring_off + at;
            m4_fn_set_addr(m4_at[sl], @selector(setAddress:atIndex:), m4_arg_gpu[sl] + (uint64_t)ring_off, 0);
        }
    } else
#endif
    {
        b->fn_set_bytes(enc, @selector(setBytes:length:atIndex:), dst, at, 0);
    }
    if (lanes > 32) {
        b->fn_dispatch_tg(enc, @selector(dispatchThreadgroups:threadsPerThreadgroup:),
                          MTLSizeMake((NSUInteger)items, 1, 1), MTLSizeMake((NSUInteger)lanes, 1, 1));
        return PM_OK;
    }
    NSUInteger threads = (NSUInteger)items * (NSUInteger)lanes;
    NSUInteger limit = k->max_threads;
    NSUInteger group = block > 0 ? (NSUInteger)block : 128;
    if (threads < group) group = ((threads + 31) / 32) * 32;
    if (group > limit) group = limit;
    group = group / 32 * 32;
    if (group == 0) { note("pipeline allows fewer than 32 threads per group"); return PM_ARGUMENT; }
    b->fn_dispatch_threads(enc, @selector(dispatchThreads:threadsPerThreadgroup:),
                           MTLSizeMake(threads, 1, 1), MTLSizeMake(group, 1, 1));
    return PM_OK;
}

PmStatus pm_launch_indirect_block(PmBatch batch, PmKernel kernel, int64_t max_items,
                                  PmBuffer indirect_buf, int64_t indirect_offset, int lanes, int block,
                                  const PmArg *args, int count) {
    PmBatchImpl *b = (PmBatchImpl *)batch;
    PmKernelImpl *k = (PmKernelImpl *)kernel;
    PmBufImpl *ibi = (PmBufImpl *)indirect_buf;
    int tptg = (lanes > 32) ? lanes : (block > 0 ? block : 128);
    if (!ibi || max_items < 0 || !(lanes == 1 || lanes == 32 || (lanes > 32 && lanes % 32 == 0)) ||
        tptg < 32 || tptg % 32 != 0 || tptg > 1024 || count < 0 || count > 32) {
        note("malformed indirect launch");
        return PM_ARGUMENT;
    }
    if ((NSUInteger)tptg > k->max_threads) {
        tptg = (int)(k->max_threads / 32 * 32);
        if (tptg < 32 || lanes > 32) { note("indirect threadgroup exceeds pipeline limit"); return PM_ARGUMENT; }
    }
    if (max_items == 0) return PM_OK;
    uint8_t stack_bytes[8 + 32 * 16];
    uint8_t *dst = stack_bytes;
#if defined(__MAC_26_0)
    size_t ring_off = 0;
    if (b->is_m4) {
        int sl = b->m4_slot;
        ring_off = (m4_arg_off[sl] + 15) & ~(size_t)15;
        if (ring_off + sizeof(stack_bytes) > m4_arg_cap) { note("Metal 4 argument ring overflow"); return PM_MEMORY; }
        dst = m4_arg_ptr[sl] + ring_off;
    }
#endif
    size_t at = 8;
    memcpy(dst, &max_items, 8);
    for (int i = 0; i < count; i++) {
        const PmArg *a = &args[i];
        switch (a->kind) {
            case PM_ARG_INT: memcpy(dst + at, &a->i, 8); at += 8; break;
            case PM_ARG_U32: { uint64_t v = (uint32_t)a->i; memcpy(dst + at, &v, 8); at += 8; break; }
            case PM_ARG_F32: { float v = (float)a->f; uint64_t z = 0; memcpy(&z, &v, 4); memcpy(dst + at, &z, 8); at += 8; break; }
            case PM_ARG_F64: { float hi = (float)a->f, lo = (float)(a->f - (double)hi); memcpy(dst + at, &hi, 4); memcpy(dst + at + 4, &lo, 4); at += 8; break; }
            case PM_ARG_VIEW: {
                PmBufImpl *bi = (PmBufImpl *)a->buffer;
                if (!bi) { note("argument %d: a view without a buffer", i); return PM_ARGUMENT; }
                if (a->offset < 0 || a->count < 0 || (NSUInteger)a->offset > bi->length ||
                    (NSUInteger)a->count > bi->length - (NSUInteger)a->offset) {
                    note("argument %d: a view outside its buffer", i); return PM_ARGUMENT;
                }
                uint64_t address = bi->gpu_addr + (uint64_t)a->offset;
                memcpy(dst + at, &address, 8);
                memcpy(dst + at + 8, &a->count, 8);
                at += 16;
                break;
            }
            default: note("argument %d: unknown kind", i); return PM_ARGUMENT;
        }
    }
    if (b->prof_mode == 1 && b->prof_count < b->prof_cap) {
        prof_close_pass(b);
        id<MTLCommandBuffer> cmds = (__bridge id<MTLCommandBuffer>)b->commands;
        int idx = b->prof_count++;
        b->prof_recs[idx].name = k->name;
        b->prof_recs[idx].items = max_items;
        b->prof_recs[idx].lanes = lanes;
        id<MTLComputeCommandEncoder> new_enc = prof_open_pass(b, cmds, idx);
        b->encoder = (__bridge_retained void *)new_enc;
    } else if (b->prof_mode == 2 && b->prof_count > 0 && b->prof_count <= b->prof_cap) {
        if (!b->prof_recs[b->prof_count - 1].name) {
            b->prof_recs[b->prof_count - 1].name = k->name;
            b->prof_recs[b->prof_count - 1].items = max_items;
            b->prof_recs[b->prof_count - 1].lanes = lanes;
        }
    }
    id enc = (__bridge id)b->encoder;
    if (b->last_pipeline != kernel) {
        b->fn_set_pso(enc, @selector(setComputePipelineState:), (__bridge id<MTLComputePipelineState>)k->pso);
        b->last_pipeline = kernel;
    }
#if defined(__MAC_26_0)
    if (b->is_m4) {
        if (@available(macOS 26.0, *)) {
            int sl = b->m4_slot;
            m4_arg_off[sl] = ring_off + at;
            m4_fn_set_addr(m4_at[sl], @selector(setAddress:atIndex:), m4_arg_gpu[sl] + (uint64_t)ring_off, 0);
            id<MTL4ComputeCommandEncoder> enc4 = (id<MTL4ComputeCommandEncoder>)enc;
            [enc4 dispatchThreadgroupsWithIndirectBuffer:(ibi->gpu_addr + (uint64_t)indirect_offset)
                                   threadsPerThreadgroup:MTLSizeMake((NSUInteger)tptg, 1, 1)];
        }
        return PM_OK;
    }
#endif
    b->fn_set_bytes(enc, @selector(setBytes:length:atIndex:), dst, at, 0);
    id<MTLBuffer> ibuf = (__bridge id<MTLBuffer>)ibi->buf;
    [(id<MTLComputeCommandEncoder>)enc dispatchThreadgroupsWithIndirectBuffer:ibuf
                                                         indirectBufferOffset:(NSUInteger)indirect_offset
                                                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tptg, 1, 1)];
    return PM_OK;
}

PmStatus pm_launch_indirect(PmBatch batch, PmKernel kernel, int64_t max_items,
                            PmBuffer indirect_buf, int64_t indirect_offset, int lanes,
                            const PmArg *args, int count) {
    if (lanes <= 32) { note("malformed indirect launch"); return PM_ARGUMENT; }
    return pm_launch_indirect_block(batch, kernel, max_items, indirect_buf, indirect_offset, lanes, lanes, args, count);
}

PmStatus pm_submit_async_after(PmBatch batch, uint64_t wait_ticket, uint64_t *ticket, int *slot_out) {
    @autoreleasepool {
        PmBatchImpl *b = (PmBatchImpl *)batch;
#if defined(__MAC_26_0)
        if (b && b->is_m4) {
            if (@available(macOS 26.0, *)) {
                int sl = b->m4_slot;
                id<MTL4ComputeCommandEncoder> enc4 = (__bridge_transfer id<MTL4ComputeCommandEncoder>)b->encoder;
                b->encoder = NULL;
                [enc4 endEncoding];
                [m4_cb[sl] endCommandBuffer];
                /* Self-queue MTLSharedEvent deadlock guard:
                   `m4_ev` is signaled exclusively on `m4_queue`. Waiting on `m4_queue` for an uncommitted
                   future `wait_ticket > m4_ev_val` would deadlock, and waiting on `m4_queue` for a prior
                   `wait_ticket <= m4_ev_val` already committed on `m4_queue` adds zero FIFO ordering while
                   exposing the command buffer to ~5s IOGPU event-wait watchdog aborts. */
                if (wait_ticket > m4_ev_val) {
                    __atomic_add_fetch(&pm_self_waits_elided, 1, __ATOMIC_RELAXED);
                    m4_cb[sl] = [device newCommandBuffer];
                    note("refused uncommitted self-queue MTLSharedEvent wait (ticket=%llu > current=%llu)",
                         (unsigned long long)wait_ticket, (unsigned long long)m4_ev_val);
                    return PM_ARGUMENT;
                }
                if (wait_ticket > 0) {
                    __atomic_add_fetch(&pm_self_waits_elided, 1, __ATOMIC_RELAXED);
                }
                if (b->m4_wait_ev && b->m4_wait_val > 0) {
                    id<MTLSharedEvent> xev = (__bridge id<MTLSharedEvent>)b->m4_wait_ev;
                    [m4_queue waitForEvent:xev value:b->m4_wait_val];
                    b->m4_wait_ev = NULL;
                    b->m4_wait_val = 0;
                }
                m4_t_submit[sl] = now();
                __atomic_store_n(&m4_slot_has_err[sl], 0, __ATOMIC_RELEASE);
                id<MTL4CommandBuffer> cba = m4_cb[sl];
                uint64_t sig = ++m4_ev_val;
                if (pm_consume_injected_fault_once()) {
                    m4_slot_injected_ticket[sl] = sig;
                }
                if (m4_commit_opts[sl]) {
                    [m4_queue commit:&cba count:1 options:m4_commit_opts[sl]];
                } else {
                    [m4_queue commit:&cba count:1];
                }
                [m4_queue signalEvent:m4_ev value:sig];
                if (ticket) *ticket = sig;
                if (slot_out) *slot_out = sl;
                return PM_OK;
            }
        }
#endif
        if (wait_ticket > 0) {
            __atomic_add_fetch(&pm_self_waits_elided, 1, __ATOMIC_RELAXED);
        }
        if (ticket) *ticket = 0;
        if (slot_out) *slot_out = 0;
        return pm_wait(batch, NULL);
    }
}

PmStatus pm_submit_async(PmBatch batch, uint64_t *ticket, int *slot_out) {
    return pm_submit_async_after(batch, 0, ticket, slot_out);
}

PmStatus pm_wait_ticket(uint64_t ticket, int slot, double *gpu_seconds) {
    @autoreleasepool {
#if defined(__MAC_26_0)
        if (m4_enabled) {
            if (@available(macOS 26.0, *)) {
                if (ticket == 0 || ticket <= m4_recovered_ev_floor) {
                    if (gpu_seconds) *gpu_seconds = 0.0;
                    return PM_OK;
                }
                int sl = slot & 1;
                if (![m4_ev waitUntilSignaledValue:ticket timeoutMS:60000]) {
                    __atomic_store_n(&pm_queue_poisoned, 1, __ATOMIC_SEQ_CST);
                    note("Metal 4 command buffer timed out (MTLCommandBufferStatusError)");
                    return PM_ERR;
                }
                double t1 = now();
                double t0 = m4_t_submit[sl];
                if (m4_t_last_done > t0) t0 = m4_t_last_done;
                m4_t_last_done = t1;
                if (gpu_seconds) *gpu_seconds = (t1 > t0) ? (t1 - t0) : 0.0;
                int injected = (m4_slot_injected_ticket[sl] == ticket) ? 1 : 0;
                if (injected) m4_slot_injected_ticket[sl] = 0;
                int hw_err = __atomic_exchange_n(&m4_slot_has_err[sl], 0, __ATOMIC_ACQUIRE);
                if (injected || hw_err) {
                    __atomic_store_n(&pm_queue_poisoned, 1, __ATOMIC_SEQ_CST);
                    note("Metal 4 command buffer failed (MTLCommandBufferStatusError): %s",
                         injected ? "injected fault" : (m4_slot_err_msg[sl][0] ? m4_slot_err_msg[sl] : "GPU command buffer error"));
                    return PM_ERR;
                }
                const uint32_t *words = m4_errors[sl].contents;
                if (words[0]) { note("%u Coax checks failed inside the launches (largest source line %u)", words[0], words[1]); return PM_CHECK; }
                return PM_OK;
            }
        }
#endif
        (void)ticket; (void)slot;
        if (gpu_seconds) *gpu_seconds = 0.0;
        return PM_OK;
    }
}

PmStatus pm_wait(PmBatch batch, double *gpu_seconds) {
    @autoreleasepool {
        PmBatchImpl *b = (PmBatchImpl *)batch;
#if defined(__MAC_26_0)
        if (b->is_m4) {
            if (@available(macOS 26.0, *)) {
                uint64_t ticket = 0;
                int sl = 0;
                PmStatus st = pm_submit_async(batch, &ticket, &sl);
                if (st != PM_OK) return st;
                return pm_wait_ticket(ticket, sl, gpu_seconds);
            }
        }
#endif
        id<MTLComputeCommandEncoder> enc = b->encoder ? (__bridge_transfer id<MTLComputeCommandEncoder>)b->encoder : nil;
        id<MTLCommandBuffer> cmds = (__bridge_transfer id<MTLCommandBuffer>)b->commands;
        id<MTLBuffer> errs = (__bridge id<MTLBuffer>)b->errors;
        int prof_mode = b->prof_mode;
        int prof_count = b->prof_count;
        id<MTLCounterSampleBuffer> prof_csb = b->prof_csb ? (__bridge_transfer id<MTLCounterSampleBuffer>)b->prof_csb : nil;
        id<MTLFence> prof_fence = b->prof_fence ? (__bridge_transfer id<MTLFence>)b->prof_fence : nil;
        PmProfRec *prof_recs = b->prof_recs;
        free(b);
        if (enc) {
            if (!prof_mode && m3_queue_fence) {
                [enc updateFence:m3_queue_fence];
                m3_fence_armed = 1;
            }
            [enc endEncoding];
        }
        (void)prof_fence;
        int injected = pm_consume_injected_fault_once();
        [cmds commit];
        [cmds waitUntilCompleted];
        double total_gpu = cmds.GPUEndTime - cmds.GPUStartTime;
        if (gpu_seconds) *gpu_seconds = total_gpu;
        if (prof_mode && prof_csb && prof_count > 0) {
            NSData *data = [prof_csb resolveCounterRange:NSMakeRange(0, (NSUInteger)(prof_count * 2))];
            const MTLCounterResultTimestamp *ts = (const MTLCounterResultTimestamp *)data.bytes;
            typedef struct { const char *name; int cnt; double ns; int64_t items_sum; int lanes; } Agg;
            Agg aggs[128];
            int n_agg = 0;
            double sum_ns = 0, gap_ns = 0;
            uint64_t prev_end = 0;
            for (int i = 0; i < prof_count; i++) {
                uint64_t t0 = ts[i * 2].timestamp, t1 = ts[i * 2 + 1].timestamp;
                if (t0 == MTLCounterErrorValue || t1 == MTLCounterErrorValue || t1 < t0) continue;
                double dt = (double)(t1 - t0);
                sum_ns += dt;
                if (prev_end && t0 > prev_end) gap_ns += (double)(t0 - prev_end);
                prev_end = t1;
                const char *nm = prof_recs[i].name ? prof_recs[i].name : "(empty)";
                int k = 0;
                for (; k < n_agg; k++) if (strcmp(aggs[k].name, nm) == 0) break;
                if (k == n_agg && n_agg < 128) { aggs[n_agg].name = nm; aggs[n_agg].cnt = 0; aggs[n_agg].ns = 0; aggs[n_agg].items_sum = 0; aggs[n_agg].lanes = prof_recs[i].lanes; n_agg++; }
                if (k < 128) { aggs[k].cnt++; aggs[k].ns += dt; aggs[k].items_sum += prof_recs[i].items; }
            }
            for (int i = 0; i < n_agg; i++)
                for (int j = i + 1; j < n_agg; j++)
                    if (aggs[j].ns > aggs[i].ns) { Agg tmp = aggs[i]; aggs[i] = aggs[j]; aggs[j] = tmp; }
            fprintf(stderr, "\n[PM_PASS_PROF mode=%d passes=%d total_cmd_gpu=%.3f ms sum_pass=%.3f ms gaps=%.3f ms]\n",
                    prof_mode, prof_count, total_gpu * 1e3, sum_ns * 1e-6, gap_ns * 1e-6);
            for (int i = 0; i < n_agg; i++) {
                double ms = aggs[i].ns * 1e-6;
                fprintf(stderr, "  %-28s cnt=%4d  total=%7.3f ms (%5.1f%%)  avg=%6.2f us  avg_items=%6.1f  lanes=%d\n",
                        aggs[i].name, aggs[i].cnt, ms, 100.0 * aggs[i].ns / (sum_ns > 0 ? sum_ns : 1.0),
                        (aggs[i].ns * 1e-3) / aggs[i].cnt, (double)aggs[i].items_sum / aggs[i].cnt, aggs[i].lanes);
            }
        }
        free(prof_recs);
        MTLCommandBufferStatus cb_st = injected ? MTLCommandBufferStatusError : cmds.status;
        if (cb_st != MTLCommandBufferStatusCompleted) {
            __atomic_store_n(&pm_queue_poisoned, 1, __ATOMIC_SEQ_CST);
            note("command buffer failed (MTLCommandBufferStatusError): %s",
                 injected ? "injected fault" : (cmds.error ? cmds.error.localizedDescription.UTF8String : "unknown error"));
            return PM_ERR;
        }
        const uint32_t *words = errs.contents;
        if (words[0]) { note("%u Coax checks failed inside the launches (largest source line %u)", words[0], words[1]); return PM_CHECK; }
        return PM_OK;
    }
}

/* ---- AC-09 (`psionic#1280`): Cross-Queue `MTLSharedEvent` & Async Blit Helpers with Self-Queue Guard ---- */

PmStatus pm_event_create(PmEvent *out_event) {
    if (!out_event) return PM_ARGUMENT;
    *out_event = NULL;
    @autoreleasepool {
        if (!device) return PM_ABSENT;
        id<MTLSharedEvent> ev = [device newSharedEvent];
        if (!ev) {
            note("pm_event_create: newSharedEvent failed");
            return PM_MEMORY;
        }
        PmEventImpl *e = (PmEventImpl *)calloc(1, sizeof(*e));
        if (!e) return PM_MEMORY;
        pthread_mutex_init(&e->mu, NULL);
        e->ev = (__bridge_retained void *)ev;
        e->next_val = 0;
        e->last_recorded_val = 0;
        e->last_signal_queue_gen = 0;
        e->last_signal_queue_kind = PM_QUEUE_KIND_NONE;
        *out_event = e;
        return PM_OK;
    }
}

PmStatus pm_event_destroy(PmEvent event) {
    if (!event) return PM_OK;
    @autoreleasepool {
        PmEventImpl *e = (PmEventImpl *)event;
        id<MTLSharedEvent> ev = (__bridge_transfer id<MTLSharedEvent>)e->ev;
        (void)ev;
        pthread_mutex_destroy(&e->mu);
        free(e);
        return PM_OK;
    }
}

PmStatus pm_event_record_blit(PmEvent event, uint64_t *out_value) {
    if (!event) return PM_ARGUMENT;
    @autoreleasepool {
        if (!device || !queue) return PM_ABSENT;
        if (__atomic_load_n(&pm_queue_poisoned, __ATOMIC_ACQUIRE) != 0) {
            PmStatus rst = pm_recover_queue();
            if (rst != PM_OK) return rst;
        }
        PmEventImpl *e = (PmEventImpl *)event;
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)e->ev;
        pthread_mutex_lock(&e->mu);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!cb) {
            pthread_mutex_unlock(&e->mu);
            note("pm_event_record_blit: commandBuffer failed");
            return PM_DEVICE;
        }
        uint64_t val = ++e->next_val;
        [cb encodeSignalEvent:ev value:val];
        [cb commit];
        e->last_recorded_val = val;
        e->last_signal_queue_gen = __atomic_load_n(&pm_queue_gen, __ATOMIC_ACQUIRE);
        e->last_signal_queue_kind = PM_QUEUE_KIND_M3;
        pthread_mutex_unlock(&e->mu);
        if (out_value) *out_value = val;
        return PM_OK;
    }
}

PmStatus pm_event_record_m4(PmEvent event, uint64_t *out_value) {
    if (!event) return PM_ARGUMENT;
    @autoreleasepool {
        if (!device) return PM_ABSENT;
        if (__atomic_load_n(&pm_queue_poisoned, __ATOMIC_ACQUIRE) != 0) {
            PmStatus rst = pm_recover_queue();
            if (rst != PM_OK) return rst;
        }
#if defined(__MAC_26_0)
        if (m4_enabled) {
            if (@available(macOS 26.0, *)) {
                if (m4_queue) {
                    PmEventImpl *e = (PmEventImpl *)event;
                    id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)e->ev;
                    pthread_mutex_lock(&e->mu);
                    uint64_t val = ++e->next_val;
                    [m4_queue signalEvent:ev value:val];
                    e->last_recorded_val = val;
                    e->last_signal_queue_gen = __atomic_load_n(&pm_queue_gen, __ATOMIC_ACQUIRE);
                    e->last_signal_queue_kind = PM_QUEUE_KIND_M4;
                    pthread_mutex_unlock(&e->mu);
                    if (out_value) *out_value = val;
                    return PM_OK;
                }
            }
        }
#endif
        return pm_event_record_blit(event, out_value);
    }
}

PmStatus pm_event_wait_batch(PmBatch batch, PmEvent event, uint64_t value) {
    if (!batch || !event) return PM_ARGUMENT;
    if (value == 0) return PM_OK;
    @autoreleasepool {
        PmBatchImpl *b = (PmBatchImpl *)batch;
        PmEventImpl *e = (PmEventImpl *)event;
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)e->ev;
        int target_kind = b->is_m4 ? PM_QUEUE_KIND_M4 : PM_QUEUE_KIND_M3;
        uint64_t cur_gen = __atomic_load_n(&pm_queue_gen, __ATOMIC_ACQUIRE);

        pthread_mutex_lock(&e->mu);
        uint64_t rec_val = e->last_recorded_val;
        int sig_kind = e->last_signal_queue_kind;
        uint64_t sig_gen = e->last_signal_queue_gen;
        pthread_mutex_unlock(&e->mu);

        /* Guard 1: Never encode a wait for an uncommitted / unrecorded event value! */
        if (value > rec_val) {
            __atomic_add_fetch(&pm_self_waits_elided, 1, __ATOMIC_RELAXED);
            note("refused wait on uncommitted PmEvent value (%llu > recorded %llu)",
                 (unsigned long long)value, (unsigned long long)rec_val);
            return PM_ARGUMENT;
        }
        /* Guard 2: If already signaled on CPU/GPU, or from an older recovered queue gen, no GPU wait needed. */
        if (ev.signaledValue >= value || (sig_gen != 0 && sig_gen < cur_gen)) {
            return PM_OK;
        }
        /* Guard 3 (Self-queue deadlock guard): If `event` was recorded on the SAME serial queue as `batch`,
           commit order already guarantees FIFO serialization; encoding `encodeWaitForEvent` on the same
           queue adds zero ordering and triggers ~5s IOGPU driver timeouts behind long compute batches. */
        if (sig_kind == target_kind && sig_gen == cur_gen) {
            __atomic_add_fetch(&pm_self_waits_elided, 1, __ATOMIC_RELAXED);
            return PM_OK;
        }

        /* Cross-queue wait (`queue` <-> `m4_queue`): safe because producer already committed `value` on the other queue. */
        if (b->is_m4) {
            b->m4_wait_ev = (__bridge void *)ev;
            b->m4_wait_val = value;
            return PM_OK;
        }
        if (!b->prof_mode) {
            id<MTLComputeCommandEncoder> old_enc = b->encoder ? (__bridge_transfer id<MTLComputeCommandEncoder>)b->encoder : nil;
            b->encoder = NULL;
            if (old_enc) [old_enc endEncoding];
            id<MTLCommandBuffer> cmds = (__bridge id<MTLCommandBuffer>)b->commands;
            [cmds encodeWaitForEvent:ev value:value];
            id<MTLComputeCommandEncoder> enc = [cmds computeCommandEncoderWithDispatchType:b->dtype];
            if (m3_fence_armed && m3_queue_fence) [enc waitForFence:m3_queue_fence];
            NSUInteger n = live.count;
            NSUInteger n_ro = live_ro.count;
            if (n) [enc useResources:live_cache count:n usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            if (n_ro) [enc useResources:live_ro_cache count:n_ro usage:MTLResourceUsageRead];
            [enc setBuffer:shared_errors offset:0 atIndex:1];
            b->last_pipeline = NULL;
            NSObject *enc_obj = (NSObject *)enc;
            b->fn_set_pso = (ImpSetPSO)[enc_obj methodForSelector:@selector(setComputePipelineState:)];
            b->fn_set_bytes = (ImpSetBytes)[enc_obj methodForSelector:@selector(setBytes:length:atIndex:)];
            b->fn_dispatch_tg = (ImpDispatchTG)[enc_obj methodForSelector:@selector(dispatchThreadgroups:threadsPerThreadgroup:)];
            b->fn_dispatch_threads = (ImpDispatchTG)[enc_obj methodForSelector:@selector(dispatchThreads:threadsPerThreadgroup:)];
            b->fn_barrier = (ImpBarrier)[enc_obj methodForSelector:@selector(memoryBarrierWithScope:)];
            b->encoder = (__bridge_retained void *)enc;
        }
        return PM_OK;
    }
}

PmStatus pm_event_wait_cpu(PmEvent event, uint64_t value, uint64_t timeout_ms) {
    if (!event) return PM_ARGUMENT;
    if (value == 0) return PM_OK;
    @autoreleasepool {
        PmEventImpl *e = (PmEventImpl *)event;
        id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)e->ev;
        if (ev.signaledValue >= value) return PM_OK;
        uint64_t tms = (timeout_ms == 0) ? 60000ULL : timeout_ms;
        if (![ev waitUntilSignaledValue:value timeoutMS:tms]) {
            note("pm_event_wait_cpu timed out waiting for value %llu", (unsigned long long)value);
            return PM_ERR;
        }
        return PM_OK;
    }
}

static PmStatus pm_encode_cross_m4_wait_on_blit_cb(id<MTLCommandBuffer> cb, uint64_t wait_m4_ticket) {
    if (wait_m4_ticket == 0) return PM_OK;
#if defined(__MAC_26_0)
    if (m4_enabled && m4_ev) {
        if (@available(macOS 26.0, *)) {
            if (wait_m4_ticket > m4_ev_val) {
                __atomic_add_fetch(&pm_self_waits_elided, 1, __ATOMIC_RELAXED);
                note("refused blit wait on uncommitted m4 ticket (%llu > %llu)",
                     (unsigned long long)wait_m4_ticket, (unsigned long long)m4_ev_val);
                return PM_ARGUMENT;
            }
            if (wait_m4_ticket > m4_recovered_ev_floor && m4_ev.signaledValue < wait_m4_ticket) {
                /* `cb` is on Metal 3 `queue`, while `m4_ev` was committed on `m4_queue` (cross-queue!). */
                [cb encodeWaitForEvent:m4_ev value:wait_m4_ticket];
            }
            return PM_OK;
        }
    }
#endif
    /* When `m4_enabled == 0`, compute & blit share the single serial `queue`: elide self-queue wait! */
    __atomic_add_fetch(&pm_self_waits_elided, 1, __ATOMIC_RELAXED);
    return PM_OK;
}

PmStatus pm_copy_async(PmBuffer dst, size_t dst_offset, PmBuffer src, size_t src_offset, size_t bytes,
                       uint64_t wait_m4_ticket, PmEvent signal_event, uint64_t *out_event_val) {
    if (out_event_val) *out_event_val = 0;
    if (!dst || !src) return PM_ARGUMENT;
    PmBufImpl *dbi = (PmBufImpl *)dst;
    PmBufImpl *sbi = (PmBufImpl *)src;
    if (dst_offset > (size_t)dbi->length || bytes > (size_t)dbi->length - dst_offset) return PM_ARGUMENT;
    if (src_offset > (size_t)sbi->length || bytes > (size_t)sbi->length - src_offset) return PM_ARGUMENT;
    @autoreleasepool {
        if (!device || !queue) return PM_ABSENT;
        if (__atomic_load_n(&pm_queue_poisoned, __ATOMIC_ACQUIRE) != 0) {
            PmStatus rst = pm_recover_queue();
            if (rst != PM_OK) return rst;
        }
        if (bytes == 0) {
            return signal_event ? pm_event_record_blit(signal_event, out_event_val) : PM_OK;
        }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!cb) return PM_ERR;
        PmStatus wst = pm_encode_cross_m4_wait_on_blit_cb(cb, wait_m4_ticket);
        if (wst != PM_OK) return wst;

        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) return PM_ERR;
        if (m3_fence_armed && m3_queue_fence) [blit waitForFence:m3_queue_fence];
        [blit copyFromBuffer:(__bridge id<MTLBuffer>)sbi->buf
                sourceOffset:(NSUInteger)src_offset
                    toBuffer:(__bridge id<MTLBuffer>)dbi->buf
           destinationOffset:(NSUInteger)dst_offset
                        size:(NSUInteger)bytes];
        if (m3_queue_fence) { [blit updateFence:m3_queue_fence]; m3_fence_armed = 1; }
        [blit endEncoding];

        if (signal_event) {
            PmEventImpl *e = (PmEventImpl *)signal_event;
            id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)e->ev;
            pthread_mutex_lock(&e->mu);
            uint64_t val = ++e->next_val;
            [cb encodeSignalEvent:ev value:val];
            [cb commit];
            e->last_recorded_val = val;
            e->last_signal_queue_gen = __atomic_load_n(&pm_queue_gen, __ATOMIC_ACQUIRE);
            e->last_signal_queue_kind = PM_QUEUE_KIND_M3;
            pthread_mutex_unlock(&e->mu);
            if (out_event_val) *out_event_val = val;
            return PM_OK;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            __atomic_store_n(&pm_queue_poisoned, 1, __ATOMIC_SEQ_CST);
            note("pm_copy_async blit failed");
            return PM_ERR;
        }
        return PM_OK;
    }
}

PmStatus pm_copy_h2d_async(PmBuffer dst, size_t dst_offset, const void *src_host, size_t bytes,
                           uint64_t wait_m4_ticket, PmEvent signal_event, uint64_t *out_event_val) {
    if (out_event_val) *out_event_val = 0;
    if (!dst || (bytes > 0 && !src_host)) return PM_ARGUMENT;
    PmBufImpl *dbi = (PmBufImpl *)dst;
    if (dst_offset > (size_t)dbi->length || bytes > (size_t)dbi->length - dst_offset) return PM_ARGUMENT;
    @autoreleasepool {
        if (!device || !queue) return PM_ABSENT;
        if (__atomic_load_n(&pm_queue_poisoned, __ATOMIC_ACQUIRE) != 0) {
            PmStatus rst = pm_recover_queue();
            if (rst != PM_OK) return rst;
        }
        if (bytes == 0) {
            return signal_event ? pm_event_record_blit(signal_event, out_event_val) : PM_OK;
        }
        id<MTLBuffer> stage = [device newBufferWithBytes:src_host
                                                  length:(NSUInteger)bytes
                                                 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!stage) return PM_MEMORY;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!cb) return PM_ERR;
        PmStatus wst = pm_encode_cross_m4_wait_on_blit_cb(cb, wait_m4_ticket);
        if (wst != PM_OK) return wst;

        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) return PM_ERR;
        if (m3_fence_armed && m3_queue_fence) [blit waitForFence:m3_queue_fence];
        [blit copyFromBuffer:stage
                sourceOffset:0
                    toBuffer:(__bridge id<MTLBuffer>)dbi->buf
           destinationOffset:(NSUInteger)dst_offset
                        size:(NSUInteger)bytes];
        if (m3_queue_fence) { [blit updateFence:m3_queue_fence]; m3_fence_armed = 1; }
        [blit endEncoding];

        if (signal_event) {
            PmEventImpl *e = (PmEventImpl *)signal_event;
            id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)e->ev;
            pthread_mutex_lock(&e->mu);
            uint64_t val = ++e->next_val;
            [cb encodeSignalEvent:ev value:val];
            [cb commit];
            e->last_recorded_val = val;
            e->last_signal_queue_gen = __atomic_load_n(&pm_queue_gen, __ATOMIC_ACQUIRE);
            e->last_signal_queue_kind = PM_QUEUE_KIND_M3;
            pthread_mutex_unlock(&e->mu);
            if (out_event_val) *out_event_val = val;
            return PM_OK;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            __atomic_store_n(&pm_queue_poisoned, 1, __ATOMIC_SEQ_CST);
            note("pm_copy_h2d_async blit failed");
            return PM_ERR;
        }
        return PM_OK;
    }
}

PmStatus pm_copy_d2h_async(void *dst_host, PmBuffer src, size_t src_offset, size_t bytes,
                           uint64_t wait_m4_ticket, PmEvent signal_event, uint64_t *out_event_val) {
    if (out_event_val) *out_event_val = 0;
    if (!src || (bytes > 0 && !dst_host)) return PM_ARGUMENT;
    PmBufImpl *sbi = (PmBufImpl *)src;
    if (src_offset > (size_t)sbi->length || bytes > (size_t)sbi->length - src_offset) return PM_ARGUMENT;
    @autoreleasepool {
        if (!device || !queue) return PM_ABSENT;
        if (__atomic_load_n(&pm_queue_poisoned, __ATOMIC_ACQUIRE) != 0) {
            PmStatus rst = pm_recover_queue();
            if (rst != PM_OK) return rst;
        }
        if (bytes == 0) {
            return signal_event ? pm_event_record_blit(signal_event, out_event_val) : PM_OK;
        }
        id<MTLBuffer> stage = [device newBufferWithLength:(NSUInteger)bytes
                                                  options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!stage) return PM_MEMORY;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        if (!cb) return PM_ERR;
        PmStatus wst = pm_encode_cross_m4_wait_on_blit_cb(cb, wait_m4_ticket);
        if (wst != PM_OK) return wst;

        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) return PM_ERR;
        if (m3_fence_armed && m3_queue_fence) [blit waitForFence:m3_queue_fence];
        [blit copyFromBuffer:(__bridge id<MTLBuffer>)sbi->buf
                sourceOffset:(NSUInteger)src_offset
                    toBuffer:stage
           destinationOffset:0
                        size:(NSUInteger)bytes];
        if (m3_queue_fence) { [blit updateFence:m3_queue_fence]; m3_fence_armed = 1; }
        [blit endEncoding];

        if (signal_event) {
            PmEventImpl *e = (PmEventImpl *)signal_event;
            id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)e->ev;
            pthread_mutex_lock(&e->mu);
            uint64_t val = ++e->next_val;
            e->last_recorded_val = val;
            e->last_signal_queue_gen = __atomic_load_n(&pm_queue_gen, __ATOMIC_ACQUIRE);
            e->last_signal_queue_kind = PM_QUEUE_KIND_M3;
            pthread_mutex_unlock(&e->mu);
            void *dst_cap = dst_host;
            size_t n_cap = bytes;
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done_cb) {
                if (done_cb.status == MTLCommandBufferStatusCompleted) {
                    memcpy(dst_cap, stage.contents, n_cap);
                } else {
                    __atomic_store_n(&pm_queue_poisoned, 1, __ATOMIC_SEQ_CST);
                }
                ev.signaledValue = val;
            }];
            [cb commit];
            if (out_event_val) *out_event_val = val;
            return PM_OK;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            __atomic_store_n(&pm_queue_poisoned, 1, __ATOMIC_SEQ_CST);
            note("pm_copy_d2h_async blit failed");
            return PM_ERR;
        }
        memcpy(dst_host, stage.contents, bytes);
        return PM_OK;
    }
}

PmStatus pm_sync_queues(void) {
    @autoreleasepool {
        if (!device) return PM_ABSENT;
#if defined(__MAC_26_0)
        if (m4_enabled && m4_ev) {
            if (@available(macOS 26.0, *)) {
                uint64_t tgt = m4_ev_val;
                if (tgt > m4_recovered_ev_floor && ![m4_ev waitUntilSignaledValue:tgt timeoutMS:60000]) {
                    __atomic_store_n(&pm_queue_poisoned, 1, __ATOMIC_SEQ_CST);
                    note("pm_sync_queues: m4_queue wait timed out");
                    return PM_ERR;
                }
            }
        }
#endif
        if (queue) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (cb) {
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    __atomic_store_n(&pm_queue_poisoned, 1, __ATOMIC_SEQ_CST);
                    note("pm_sync_queues: queue drain failed");
                    return PM_ERR;
                }
            }
        }
        return PM_OK;
    }
}

/* ---- AC-01 (`psionic#1275`): M5+ TensorOps Startup Self-Test & Bit-Exact `tf32 -> f16` `matmul2d` ---- */

enum {
    PM_M5_K_PROBE = 0,
    PM_M5_K_CVT   = 1,
    /* 8 weight kinds x 4 NB tile sizes {16, 32, 64, 128} = 32 kernels */
    PM_M5_K_MM_BASE = 2,
    /* 5 f32-reference kernels (NB=32 for BF16, Q8S, Q4_K, Q6_K, Q4S4) used by on-device self-test */
    PM_M5_K_REF_BASE = 34,
    PM_M5_K_I8_I4_8X64 = 39,
    PM_M5_K_I8_I4_16X64 = 40,
    PM_M5_K_I8_I4_16X64_FAST = 41,
    PM_M5_K_I8_I4_32X64 = 42,
    PM_M5_K_POSTNORM_I8 = 43,
    PM_M5_K_SWIGLU_I8 = 44,
    PM_M5_K_GEMV_I8_I4_TM64 = 45,
    PM_M5_K_I8_I4_8X32_TM64 = 46,
    PM_M5_K_I8_I4_16X32_TM64 = 47,
    PM_M5_K_I8_I4_16X64_TM64 = 48,
    PM_M5_K_I8_I4_32X64_TM64 = 49,
    PM_M5_K_I8_I4_64X64_TM64 = 50,
    PM_M5_K_CVT_F32_BF16 = 51,
    PM_M5_K_BF16_16X32_TM32 = 52,
    PM_M5_K_ATTN_TRUNK_FA2 = 53,
    PM_M5_K_DFLASH_ATTN_FA2 = 54,
    PM_M5_K_DFLASH_ATTN_REDUCE = 55,
    PM_M5_K_ATTN_TRUNK_REDUCE = 56,
    PM_M5_K_LOGITS_TOPK = 57,
    PM_M5_K_COUNT = 58
};

static const char *const PM_M5_KERNEL_NAMES[PM_M5_K_COUNT] = {
    "pm_m5_selftest_probe",
    "pm_m5_cvt_tf32_f16",
    "pm_m5_mm_bf16_16",  "pm_m5_mm_bf16_32",  "pm_m5_mm_bf16_64",  "pm_m5_mm_bf16_128",
    "pm_m5_mm_q8s_16",   "pm_m5_mm_q8s_32",   "pm_m5_mm_q8s_64",   "pm_m5_mm_q8s_128",
    "pm_m5_mm_iq4s_16",  "pm_m5_mm_iq4s_32",  "pm_m5_mm_iq4s_64",  "pm_m5_mm_iq4s_128",
    "pm_m5_mm_q4k_16",   "pm_m5_mm_q4k_32",   "pm_m5_mm_q4k_64",   "pm_m5_mm_q4k_128",
    "pm_m5_mm_q6k_16",   "pm_m5_mm_q6k_32",   "pm_m5_mm_q6k_64",   "pm_m5_mm_q6k_128",
    "pm_m5_mm_q4s4_16",  "pm_m5_mm_q4s4_32",  "pm_m5_mm_q4s4_64",  "pm_m5_mm_q4s4_128",
    "pm_m5_mm_q6s4_16",  "pm_m5_mm_q6s4_32",  "pm_m5_mm_q6s4_64",  "pm_m5_mm_q6s4_128",
    "pm_m5_mm_i4b_16",   "pm_m5_mm_i4b_32",   "pm_m5_mm_i4b_64",   "pm_m5_mm_i4b_128",
    "pm_m5_ref_bf16_32", "pm_m5_ref_q8s_32",  "pm_m5_ref_q4k_32",  "pm_m5_ref_q6k_32",  "pm_m5_ref_q4s4_32",
    "pm_m5_mm_i8_i4_8x64", "pm_m5_mm_i8_i4_16x64", "pm_m5_mm_i8_i4_16x64_fast",
    "pm_m5_mm_i8_i4_32x64", "pm_m5_postnorm_res_prenorm_i8", "pm_m5_swiglu_f32_i8",
    "pm_m5_gemv_i8_i4_tm64", "pm_m5_mm_i8_i4_8x32_tm64", "pm_m5_mm_i8_i4_16x32_tm64",
    "pm_m5_mm_i8_i4_16x64_tm64", "pm_m5_mm_i8_i4_32x64_tm64", "pm_m5_mm_i8_i4_64x64_tm64",
    "pm_m5_cvt_f32_bf16", "pm_m5_mm_bf16_16x32_tm32",
    "pm_m5_attn_trunk_fa2", "pm_m5_dflash_attn_fa2", "pm_m5_dflash_attn_reduce",
    "pm_m5_attn_trunk_reduce", "pm_m5_logits_softcap_topk"
};

static const char PM_M5_MSL_SOURCE[] =
"#include <metal_stdlib>\n"
"#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
"using namespace metal;\n"
"#if __METAL_VERSION__ >= 400\n"
"using namespace mpp::tensor_ops;\n"
"\n"
"static constant float pm_m5_iq4_lut[16] = {\n"
"    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,\n"
"       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f\n"
"};\n"
"\n"
"struct PmM5ProbeArgs {\n"
"    int64_t items;\n"
"    device uint32_t      *status_ptr; int64_t status_cnt;\n"
"    device const int8_t  *xq_ptr;     int64_t xq_cnt;\n"
"    device const ushort  *xd_ptr;     int64_t xd_cnt;\n"
"    device const float   *xs_ptr;     int64_t xs_cnt;\n"
"    device const int8_t  *wq8_ptr;    int64_t wq8_cnt;\n"
"    device const uchar   *wq4_ptr;    int64_t wq4_cnt;\n"
"    device const ushort  *wd_ptr;     int64_t wd_cnt;\n"
"    device const ushort  *wm_ptr;     int64_t wm_cnt;\n"
"    device float         *out8_ptr;   int64_t out8_cnt;\n"
"    device float         *out4_ptr;   int64_t out4_cnt;\n"
"};\n"
"\n"
"kernel void pm_m5_selftest_probe(\n"
"        constant PmM5ProbeArgs &args [[buffer(0)]],\n"
"        device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]]) {\n"
"    (void)coax_errors;\n"
"    threadgroup atomic_uint bad_mask;\n"
"    threadgroup atomic_uint cov_cnt[4];\n"
"    if (tid == 0) {\n"
"        atomic_store_explicit(&bad_mask, 0u, memory_order_relaxed);\n"
"        for (int i = 0; i < 4; i++) atomic_store_explicit(&cov_cnt[i], 0u, memory_order_relaxed);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    uint sg = tid >> 5u, lane = tid & 31u;\n"
"    int dr_base = int(((lane & 1u) | ((lane >> 2u) & 2u)) << 2u);\n"
"    int dt_base = int(((lane >> 1u) & 3u) | ((lane >> 4u) << 2u));\n"
"    uint lbad = 0u;\n"
"\n"
"    using TX8 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;\n"
"    using TW4 = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>;\n"
"    using TW8 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;\n"
"    using TBH = tensor<device half, dextents<int32_t, 2>, tensor_inline>;\n"
"    using TAH = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;\n"
"\n"
"    // 1. Verify M5 int8 x int4b_format & int8 x int8 cooperative-tensor capacity & exact lane-to-(row,col) map.\n"
"    {\n"
"        matmul2d<matmul2d_descriptor(8, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> op8;\n"
"        auto c8 = op8.get_destination_cooperative_tensor<TX8, TW4, int32_t>();\n"
"        if (c8.get_capacity() < 4) lbad |= 1u;\n"
"        else {\n"
"            for (uint16_t c = 0; c < 4; c++) {\n"
"                if (!c8.is_valid_element(c)) { lbad |= 1u; continue; }\n"
"                auto ix = c8.get_multidimensional_index(c);\n"
"                if ((int)ix[0] != int(sg * 16u) + dr_base + (int)c || (int)ix[1] != dt_base) lbad |= 1u;\n"
"            }\n"
"        }\n"
"\n"
"        matmul2d<matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> op16;\n"
"        auto c16_4 = op16.get_destination_cooperative_tensor<TX8, TW4, int32_t>();\n"
"        auto c16_8 = op16.get_destination_cooperative_tensor<TX8, TW8, int32_t>();\n"
"        if (c16_4.get_capacity() != 8 || c16_8.get_capacity() != 8) lbad |= 2u;\n"
"        for (uint16_t b = 0; b < 2; b++) {\n"
"            for (uint16_t c = 0; c < 4; c++) {\n"
"                uint16_t idx = b * 4 + c;\n"
"                if (!c16_4.is_valid_element(idx) || !c16_8.is_valid_element(idx)) { lbad |= 2u; continue; }\n"
"                auto ix4 = c16_4.get_multidimensional_index(idx);\n"
"                auto ix8 = c16_8.get_multidimensional_index(idx);\n"
"                int want_r = int(sg * 16u) + dr_base + (int)c;\n"
"                int want_t = dt_base + (int)b * 8;\n"
"                if ((int)ix4[0] != want_r || (int)ix4[1] != want_t || (int)ix8[0] != want_r || (int)ix8[1] != want_t) lbad |= 2u;\n"
"            }\n"
"        }\n"
"\n"
"        matmul2d<matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> op64;\n"
"        auto c64 = op64.get_destination_cooperative_tensor<TX8, TW4, int32_t>();\n"
"        if (c64.get_capacity() != 32) lbad |= 4u;\n"
"        for (uint16_t b = 0; b < 8; b++) {\n"
"            for (uint16_t c = 0; c < 4; c++) {\n"
"                uint16_t idx = b * 4 + c;\n"
"                if (!c64.is_valid_element(idx)) { lbad |= 4u; continue; }\n"
"                auto ix = c64.get_multidimensional_index(idx);\n"
"                int want_r = int((sg & 1u) * 16u) + dr_base + int(((b >> 1u) & 1u) * 32u) + (int)c;\n"
"                int want_t = int((sg >> 1u) * 16u) + dt_base + int((b & 1u) * 8u) + int((b >> 2u) * 32u);\n"
"                if ((int)ix[0] != want_r || (int)ix[1] != want_t) lbad |= 4u;\n"
"            }\n"
"        }\n"
"    }\n"
"\n"
"    // 2. Verify f16 cooperative-tensor capacities & full bijective tile coverage for NB = {16, 32, 64, 128} x 64.\n"
"    {\n"
"        matmul2d<matmul2d_descriptor(16, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> m16;\n"
"        matmul2d<matmul2d_descriptor(32, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> m32;\n"
"        matmul2d<matmul2d_descriptor(64, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> m64;\n"
"        matmul2d<matmul2d_descriptor(128, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> m128;\n"
"        auto h16 = m16.get_destination_cooperative_tensor<TBH, TAH, float>();\n"
"        auto h32 = m32.get_destination_cooperative_tensor<TBH, TAH, float>();\n"
"        auto h64 = m64.get_destination_cooperative_tensor<TBH, TAH, float>();\n"
"        auto h128 = m128.get_destination_cooperative_tensor<TBH, TAH, float>();\n"
"        if (h16.get_capacity() != 8 || h32.get_capacity() != 16 || h64.get_capacity() != 32 || h128.get_capacity() != 64) lbad |= 8u;\n"
"        uint v16 = 0, v32 = 0, v64 = 0, v128 = 0;\n"
"        for (uint16_t i = 0; i < 8; i++)   if (i < h16.get_capacity()  && h16.is_valid_element(i))  { auto ix = h16.get_multidimensional_index(i);  if ((uint)ix[0] < 64u && (uint)ix[1] < 16u)  v16++;  else lbad |= 8u; }\n"
"        for (uint16_t i = 0; i < 16; i++)  if (i < h32.get_capacity()  && h32.is_valid_element(i))  { auto ix = h32.get_multidimensional_index(i);  if ((uint)ix[0] < 64u && (uint)ix[1] < 32u)  v32++;  else lbad |= 8u; }\n"
"        for (uint16_t i = 0; i < 32; i++)  if (i < h64.get_capacity()  && h64.is_valid_element(i))  { auto ix = h64.get_multidimensional_index(i);  if ((uint)ix[0] < 64u && (uint)ix[1] < 64u)  v64++;  else lbad |= 8u; }\n"
"        for (uint16_t i = 0; i < 64; i++)  if (i < h128.get_capacity() && h128.is_valid_element(i)) { auto ix = h128.get_multidimensional_index(i); if ((uint)ix[0] < 64u && (uint)ix[1] < 128u) v128++; else lbad |= 8u; }\n"
"        atomic_fetch_add_explicit(&cov_cnt[0], v16, memory_order_relaxed);\n"
"        atomic_fetch_add_explicit(&cov_cnt[1], v32, memory_order_relaxed);\n"
"        atomic_fetch_add_explicit(&cov_cnt[2], v64, memory_order_relaxed);\n"
"        atomic_fetch_add_explicit(&cov_cnt[3], v128, memory_order_relaxed);\n"
"    }\n"
"    if (lbad) atomic_fetch_or_explicit(&bad_mask, lbad, memory_order_relaxed);\n"
"\n"
"    // 3. Execute live on-device M=16, N=64, K=64 (2x GK=32) int8*int8 and int8*int4b_format GEMMs.\n"
"    {\n"
"        matmul2d<matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> op;\n"
"        auto ct8 = op.get_destination_cooperative_tensor<TX8, TW8, int32_t>();\n"
"        auto ct4 = op.get_destination_cooperative_tensor<TX8, TW4, int32_t>();\n"
"        auto f8  = op.get_destination_cooperative_tensor<TX8, TW8, float>();\n"
"        auto f4  = op.get_destination_cooperative_tensor<TX8, TW4, float>();\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < 8; i++) { f8[i] = 0.0f; f4[i] = 0.0f; }\n"
"        int dr0 = int(sg * 16u) + dr_base;\n"
"        for (int g = 0; g < 2; g++) {\n"
"            int k0 = g * 32;\n"
"            TX8 Xk((device int8_t *)(args.xq_ptr + k0), dextents<int32_t, 2>(32, 16), array<int32_t, 2>({1, 64}));\n"
"            TW8 W8((device int8_t *)(args.wq8_ptr + k0), dextents<int32_t, 2>(32, 64), array<int32_t, 2>({1, 64}));\n"
"            TW4 W4((device uchar *)(args.wq4_ptr + (k0 >> 1)), dextents<int32_t, 2>(32, 64), array<int32_t, 2>({1, 64}));\n"
"            op.run(Xk, W8, ct8);\n"
"            op.run(Xk, W4, ct4);\n"
"            #pragma clang loop unroll(full)\n"
"            for (int b = 0; b < 2; b++) {\n"
"                int dt = dt_base + b * 8;\n"
"                float dx = float(as_type<half>(args.xd_ptr[dt * 2 + g]));\n"
"                float xsum = args.xs_ptr[dt * 2 + g];\n"
"                #pragma clang loop unroll(full)\n"
"                for (int c = 0; c < 4; c++) {\n"
"                    int r = dr0 + c;\n"
"                    float dw = float(as_type<half>(args.wd_ptr[r * 2 + g]));\n"
"                    float wm = float(as_type<half>(args.wm_ptr[r * 2 + g]));\n"
"                    f8[b * 4 + c] = fma(float(ct8[b * 4 + c]), dx * dw, f8[b * 4 + c]);\n"
"                    f4[b * 4 + c] = fma(-xsum, wm, fma(float(ct4[b * 4 + c]), dx * dw, f4[b * 4 + c]));\n"
"                }\n"
"            }\n"
"        }\n"
"        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC8(args.out8_ptr, dextents<int32_t, 2>(64, 16), array<int32_t, 2>({1, 64}));\n"
"        tensor<device float, dextents<int32_t, 2>, tensor_inline> tC4(args.out4_ptr, dextents<int32_t, 2>(64, 16), array<int32_t, 2>({1, 64}));\n"
"        f8.store(tC8);\n"
"        f4.store(tC4);\n"
"    }\n"
"\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0) {\n"
"        uint bm = atomic_load_explicit(&bad_mask, memory_order_relaxed);\n"
"        uint c0 = atomic_load_explicit(&cov_cnt[0], memory_order_relaxed);\n"
"        uint c1 = atomic_load_explicit(&cov_cnt[1], memory_order_relaxed);\n"
"        uint c2 = atomic_load_explicit(&cov_cnt[2], memory_order_relaxed);\n"
"        uint c3 = atomic_load_explicit(&cov_cnt[3], memory_order_relaxed);\n"
"        if (c0 != 64u * 16u || c1 != 64u * 32u || c2 != 64u * 64u || c3 != 64u * 128u) bm |= 16u;\n"
"        args.status_ptr[0] = bm;\n"
"        args.status_ptr[1] = c0;\n"
"        args.status_ptr[2] = c1;\n"
"        args.status_ptr[3] = c2;\n"
"        args.status_ptr[4] = c3;\n"
"    }\n"
"}\n"
"\n"
"struct PmM5CvtArgs {\n"
"    int64_t items;\n"
"    int64_t n_tok;\n"
"    int64_t cols;\n"
"    device const float *x_ptr;  int64_t x_cnt;\n"
"    device half        *xh_ptr; int64_t xh_cnt;\n"
"    device uint2       *sf_ptr; int64_t sf_cnt;\n"
"};\n"
"\n"
"static inline int pm_m5_frexp_exp_bits(float amax) {\n"
"    uint u = as_type<uint>(amax) & 0x7FFFFFFFu;\n"
"    uint re = u >> 23u;\n"
"    if (re == 0u) {\n"
"        uint m = u & 0x7FFFFFu;\n"
"        if (m == 0u) return 0;\n"
"        int hb = 31 - (int)clz(m);\n"
"        return hb - 148;\n"
"    }\n"
"    if (re == 255u) return 0;\n"
"    return (int)re - 126;\n"
"}\n"
"\n"
"static inline bool pm_m5_cvt_elem(float v, float p1, float p2, float undo, thread half &h_out) {\n"
"    uint vb = as_type<uint>(v);\n"
"    if ((vb & 0x7F800000u) == 0x7F800000u) {\n"
"        h_out = as_type<half>((ushort)0x7E00u);\n"
"        return true;\n"
"    }\n"
"    uint ub = vb & 0xFFFFE000u;\n"
"    float t = as_type<float>(ub);\n"
"    float ts = (t * p1) * p2;\n"
"    half h = half(ts);\n"
"    h_out = h;\n"
"    if ((vb & 0x7FFFFFFFu) == 0u) return false;\n"
"    ushort hb = as_type<ushort>(h);\n"
"    ushort hexp = hb & 0x7C00u;\n"
"    bool tiny = (ub & 0x7FFFFFFFu) < 0x0D800000u;\n"
"    bool norm_h = (hexp != 0u) && (hexp != 0x7C00u);\n"
"    uint rtb = as_type<uint>(float(h) * undo);\n"
"    return tiny || !norm_h || (rtb != ub);\n"
"}\n"
"\n"
"// Single-pass register-resident float4 row-scaler for cols <= 8192 (with streaming fallback for cols > 8192).\n"
"kernel void pm_m5_cvt_tf32_f16(\n"
"        constant PmM5CvtArgs &args [[buffer(0)]],\n"
"        device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tgpig [[threadgroup_position_in_grid]],\n"
"        ushort tid [[thread_index_in_threadgroup]],\n"
"        ushort sg [[simdgroup_index_in_threadgroup]],\n"
"        ushort lane [[thread_index_in_simdgroup]]) {\n"
"    (void)coax_errors;\n"
"    threadgroup float sh_max[4];\n"
"    threadgroup uint  sh_bad[4];\n"
"    const int m = (int)tgpig;\n"
"    const int cols = (int)args.cols;\n"
"    if (m >= (int)args.n_tok || cols <= 0) return;\n"
"\n"
"    device const float *row_x = args.x_ptr + (uint64_t)m * (uint64_t)cols;\n"
"    device half *row_h = args.xh_ptr + (uint64_t)m * (uint64_t)cols;\n"
"    const int k4 = cols >> 2;\n"
"    const bool reg_fast = ((cols & 3) == 0 && k4 <= 128 * 16);\n"
"\n"
"    float4 r[16];\n"
"    float amax = 0.0f;\n"
"    bool nonfin = false;\n"
"    if (reg_fast) {\n"
"        device const float4 *x4 = (device const float4 *)row_x;\n"
"        #pragma clang loop unroll(full)\n"
"        for (int j = 0; j < 16; j++) {\n"
"            int c = (int)tid + j * 128;\n"
"            float4 v = (c < k4) ? x4[c] : float4(0.0f);\n"
"            r[j] = v;\n"
"            if (c < k4) {\n"
"                uint4 ub = as_type<uint4>(v);\n"
"                if (any((ub & 0x7F800000u) == 0x7F800000u)) nonfin = true;\n"
"                float4 av = fabs(v);\n"
"                amax = max(amax, max(max(av.x, av.y), max(av.z, av.w)));\n"
"            }\n"
"        }\n"
"    } else {\n"
"        for (int c = (int)tid; c < cols; c += 128) {\n"
"            float v = row_x[c];\n"
"            uint vb = as_type<uint>(v);\n"
"            if ((vb & 0x7F800000u) == 0x7F800000u) nonfin = true;\n"
"            else amax = max(amax, fabs(v));\n"
"        }\n"
"    }\n"
"    amax = simd_max(amax);\n"
"    bool sg_nf = simd_any(nonfin);\n"
"    if (lane == 0) {\n"
"        sh_max[sg] = amax;\n"
"        sh_bad[sg] = sg_nf ? 1u : 0u;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    amax = max(max(sh_max[0], sh_max[1]), max(sh_max[2], sh_max[3]));\n"
"    bool row_nf = (sh_bad[0] | sh_bad[1] | sh_bad[2] | sh_bad[3]) != 0u;\n"
"    int e = (!row_nf && amax > 0.0f) ? pm_m5_frexp_exp_bits(amax) : 0;\n"
"    int s = clamp(16 - e, -100, 100);\n"
"    int s1 = s / 2, s2 = s - s1;\n"
"    float p1 = as_type<float>((uint)(127 + s1) << 23u);\n"
"    float p2 = as_type<float>((uint)(127 + s2) << 23u);\n"
"    float undo = as_type<float>((uint)(127 - s) << 23u);\n"
"    bool bad = row_nf || (e > 40);\n"
"\n"
"    if (reg_fast) {\n"
"        device half4 *h4 = (device half4 *)row_h;\n"
"        #pragma clang loop unroll(full)\n"
"        for (int j = 0; j < 16; j++) {\n"
"            int c = (int)tid + j * 128;\n"
"            if (c < k4) {\n"
"                half h0, h1, h2, h3;\n"
"                if (pm_m5_cvt_elem(r[j].x, p1, p2, undo, h0)) bad = true;\n"
"                if (pm_m5_cvt_elem(r[j].y, p1, p2, undo, h1)) bad = true;\n"
"                if (pm_m5_cvt_elem(r[j].z, p1, p2, undo, h2)) bad = true;\n"
"                if (pm_m5_cvt_elem(r[j].w, p1, p2, undo, h3)) bad = true;\n"
"                h4[c] = half4(h0, h1, h2, h3);\n"
"            }\n"
"        }\n"
"    } else {\n"
"        for (int c = (int)tid; c < cols; c += 128) {\n"
"            half hv;\n"
"            if (pm_m5_cvt_elem(row_x[c], p1, p2, undo, hv)) bad = true;\n"
"            row_h[c] = hv;\n"
"        }\n"
"    }\n"
"    bad = simd_any(bad);\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (lane == 0) sh_bad[sg] = bad ? 1u : 0u;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0) {\n"
"        uint any_bad = (sh_bad[0] | sh_bad[1] | sh_bad[2] | sh_bad[3]) ? 1u : 0u;\n"
"        args.sf_ptr[m] = uint2(as_type<uint>(undo), any_bad);\n"
"    }\n"
"}\n"
"\n"
"struct PmM5MmArgs {\n"
"    int64_t items;\n"
"    int64_t rows;\n"
"    int64_t cols;\n"
"    int64_t n_tok;\n"
"    int64_t r_tiles;\n"
"    device const uchar *w1_ptr; int64_t w1_cnt;\n"
"    device const half  *w2_ptr; int64_t w2_cnt;\n"
"    device const float *x_ptr;  int64_t x_cnt;\n"
"    device const half  *xh_ptr; int64_t xh_cnt;\n"
"    device const uint2 *sf_ptr; int64_t sf_cnt;\n"
"    device float       *y_ptr;  int64_t y_cnt;\n"
"};\n"
"\n"
"template <int WT>\n"
"static inline void pm_m5_load_w32(\n"
"        device const uchar *w1_raw, device const half *w2_f16, int64_t w2_mn_stride,\n"
"        int rows, int cols, int ra, int s, ushort tid,\n"
"        threadgroup uchar *stage_bytes) {\n"
"    if constexpr (WT != 7) (void)w2_mn_stride;\n"
"    if constexpr (WT == 0) {\n"
"        // PM_M5_WT_BF16: packed bfloat2 words [rows, cols/2]\n"
"        threadgroup bfloat *sa = (threadgroup bfloat *)stage_bytes;\n"
"        device const uint32_t *w_u32 = (device const uint32_t *)w1_raw;\n"
"        int row_u32 = cols >> 1;\n"
"        int k_u32 = s * 16;\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint u = tid; u < 256u; u += 128u) {\n"
"            int r = (int)(u >> 2u);\n"
"            int g = (int)(u & 3u);\n"
"            int gr = ra + r;\n"
"            uint4 pk = (gr < rows) ? *(device const uint4 *)(w_u32 + (uint64_t)gr * row_u32 + k_u32 + g * 4) : uint4(0u);\n"
"            *(threadgroup uint4 *)(sa + r * 32 + g * 8) = pk;\n"
"        }\n"
"    } else {\n"
"        threadgroup half *sa = (threadgroup half *)stage_bytes;\n"
"        int r = (int)(tid >> 1u);\n"
"        int kc = (int)(tid & 1u);\n"
"        int gr = ra + r;\n"
"        threadgroup half4 *d4 = (threadgroup half4 *)(sa + r * 32 + kc * 16);\n"
"        if (gr >= rows) {\n"
"            d4[0] = half4(0.0h); d4[1] = half4(0.0h); d4[2] = half4(0.0h); d4[3] = half4(0.0h);\n"
"            return;\n"
"        }\n"
"        if constexpr (WT == 1) {\n"
"            // PM_M5_WT_Q8S: int8 blocks of 32 + half scale\n"
"            int64_t blk = (int64_t)gr * (cols >> 5) + s;\n"
"            float sc = float(w2_f16[blk]);\n"
"            device const char4 *qp = (device const char4 *)((device const uint32_t *)w1_raw + blk * 8 + kc * 4);\n"
"            #pragma clang loop unroll(full)\n"
"            for (int i = 0; i < 4; i++) d4[i] = half4(float4(qp[i]) * sc);\n"
"        } else if constexpr (WT == 2) {\n"
"            // PM_M5_WT_IQ4S: split-nibble IQ4_NL blocks of 32 + half scale\n"
"            int64_t blk = (int64_t)gr * (cols >> 5) + s;\n"
"            float sc = float(w2_f16[blk]);\n"
"            uint4 q4 = *(device const uint4 *)((device const uint32_t *)w1_raw + blk * 4);\n"
"            uint32_t ws[4] = { q4.x, q4.y, q4.z, q4.w };\n"
"            uint32_t sh = (uint32_t)(kc * 4);\n"
"            #pragma clang loop unroll(full)\n"
"            for (int i = 0; i < 4; i++) {\n"
"                uint32_t v = ws[i] >> sh;\n"
"                float4 lv = float4(pm_m5_iq4_lut[v & 15u], pm_m5_iq4_lut[(v >> 8u) & 15u],\n"
"                                   pm_m5_iq4_lut[(v >> 16u) & 15u], pm_m5_iq4_lut[(v >> 24u) & 15u]);\n"
"                d4[i] = half4(lv * sc);\n"
"            }\n"
"        } else if constexpr (WT == 3) {\n"
"            // PM_M5_WT_Q4_K: GGUF 144-byte (72-u16) superblocks\n"
"            int sb = s >> 3, j = s & 7, sub64 = j >> 1, hi = j & 1;\n"
"            device const uint16_t *wu16 = (device const uint16_t *)w1_raw + ((int64_t)gr * (cols >> 8) + sb) * 72;\n"
"            device const uint8_t *wb = (device const uint8_t *)wu16;\n"
"            float df = float(as_type<half>(wu16[0]));\n"
"            float dmf = float(as_type<half>(wu16[1]));\n"
"            uint32_t sc = (j < 4) ? (wb[4 + j] & 63u) : ((wb[8 + j] & 15u) | ((wb[j] >> 6u) << 4u));\n"
"            uint32_t mn = (j < 4) ? (wb[8 + j] & 63u) : ((wb[8 + j] >> 4u) | ((wb[4 + j] >> 6u) << 4u));\n"
"            float s_val = df * float(sc), m_val = dmf * float(mn);\n"
"            uint32_t sh = (uint32_t)(hi * 4);\n"
"            device const uint16_t *qp = wu16 + 8 + sub64 * 16 + kc * 8;\n"
"            #pragma clang loop unroll(full)\n"
"            for (int i = 0; i < 4; i++) {\n"
"                uint32_t w0 = qp[2 * i], w1 = qp[2 * i + 1];\n"
"                float4 qv = float4(float((w0 >> sh) & 15u), float(((w0 >> 8u) >> sh) & 15u),\n"
"                                   float((w1 >> sh) & 15u), float(((w1 >> 8u) >> sh) & 15u));\n"
"                d4[i] = half4(qv * s_val - m_val);\n"
"            }\n"
"        } else if constexpr (WT == 4) {\n"
"            // PM_M5_WT_Q6_K: GGUF 210-byte (105-u16) superblocks\n"
"            int sb = s >> 3, j = s & 7, half_idx = j >> 2, qtr = j & 3;\n"
"            device const uint16_t *wu16 = (device const uint16_t *)w1_raw + ((int64_t)gr * (cols >> 8) + sb) * 105;\n"
"            device const uint8_t *wb = (device const uint8_t *)wu16;\n"
"            float df = float(as_type<half>(wu16[104]));\n"
"            int8_t sc_i8 = ((device const int8_t *)(wb + 192))[half_idx * 8 + qtr * 2 + kc];\n"
"            float dsc = df * float(sc_i8);\n"
"            device const uint8_t *qlp = wb + half_idx * 64 + (qtr & 1) * 32 + kc * 16;\n"
"            device const uint8_t *qhp = wb + 128 + half_idx * 32 + kc * 16;\n"
"            uint32_t ql_sh = (uint32_t)((qtr >> 1) * 4);\n"
"            uint32_t qh_sh = (uint32_t)(qtr * 2);\n"
"            #pragma clang loop unroll(full)\n"
"            for (int i = 0; i < 4; i++) {\n"
"                int o = i * 4;\n"
"                float q0 = float(((uint32_t(qlp[o + 0]) >> ql_sh) & 15u) | (((uint32_t(qhp[o + 0]) >> qh_sh) & 3u) << 4u)) - 32.0f;\n"
"                float q1 = float(((uint32_t(qlp[o + 1]) >> ql_sh) & 15u) | (((uint32_t(qhp[o + 1]) >> qh_sh) & 3u) << 4u)) - 32.0f;\n"
"                float q2 = float(((uint32_t(qlp[o + 2]) >> ql_sh) & 15u) | (((uint32_t(qhp[o + 2]) >> qh_sh) & 3u) << 4u)) - 32.0f;\n"
"                float q3 = float(((uint32_t(qlp[o + 3]) >> ql_sh) & 15u) | (((uint32_t(qhp[o + 3]) >> qh_sh) & 3u) << 4u)) - 32.0f;\n"
"                d4[i] = half4(float4(q0, q1, q2, q3) * dsc);\n"
"            }\n"
"        } else if constexpr (WT == 5) {\n"
"            // PM_M5_WT_Q4S4: planar 4x256 (148-u32) tiles\n"
"            int sb = s >> 3, j = s & 7;\n"
"            int64_t rg4 = gr >> 2; int dr = gr & 3;\n"
"            device const uint32_t *tp = (device const uint32_t *)w1_raw + (rg4 * (cols >> 8) + sb) * 148;\n"
"            uint32_t rsh = (uint32_t)(dr * 8);\n"
"            half2 dmp = as_type<half2>(tp[144 + dr]);\n"
"            float df = float(dmp.x), dmf = float(dmp.y);\n"
"            uint32_t sc = (tp[128 + j] >> rsh) & 255u;\n"
"            uint32_t mn = (tp[136 + j] >> rsh) & 255u;\n"
"            float s_val = df * float(sc), m_val = dmf * float(mn);\n"
"            #pragma clang loop unroll(full)\n"
"            for (int g = 0; g < 2; g++) {\n"
"                int lane8 = j * 4 + kc * 2 + g;\n"
"                uint32_t qw = tp[lane8 * 4 + dr];\n"
"                float4 q03 = float4(float(qw & 15u), float((qw >> 8u) & 15u), float((qw >> 16u) & 15u), float((qw >> 24u) & 15u));\n"
"                float4 q47 = float4(float((qw >> 4u) & 15u), float((qw >> 12u) & 15u), float((qw >> 20u) & 15u), float(qw >> 28u));\n"
"                d4[g * 2 + 0] = half4(q03 * s_val - m_val);\n"
"                d4[g * 2 + 1] = half4(q47 * s_val - m_val);\n"
"            }\n"
"        } else if constexpr (WT == 6) {\n"
"            // PM_M5_WT_Q6S4: planar 4x256 (212-u32) tiles\n"
"            int sb = s >> 3, j = s & 7;\n"
"            int64_t rg4 = gr >> 2; int dr = gr & 3;\n"
"            device const uint32_t *tp = (device const uint32_t *)w1_raw + (rg4 * (cols >> 8) + sb) * 212;\n"
"            uint32_t rsh = (uint32_t)(dr * 8);\n"
"            float df = as_type<float>(tp[208 + dr]);\n"
"            #pragma clang loop unroll(full)\n"
"            for (int g = 0; g < 2; g++) {\n"
"                int lane8 = j * 4 + kc * 2 + g;\n"
"                int8_t sc_i8 = (int8_t)((tp[192 + (lane8 >> 1)] >> rsh) & 255u);\n"
"                float dsc = df * float(sc_i8);\n"
"                uint32_t ql = tp[lane8 * 4 + dr];\n"
"                uint32_t hp = tp[128 + lane8 * 2 + (dr >> 1)];\n"
"                uint32_t qh = ((dr & 1) != 0) ? (hp >> 16u) : (hp & 0xffffu);\n"
"                float4 q03 = float4(\n"
"                    float((ql & 15u) | ((qh & 3u) << 4u)) - 32.0f,\n"
"                    float(((ql >> 4u) & 15u) | (((qh >> 2u) & 3u) << 4u)) - 32.0f,\n"
"                    float(((ql >> 8u) & 15u) | (((qh >> 4u) & 3u) << 4u)) - 32.0f,\n"
"                    float(((ql >> 12u) & 15u) | (((qh >> 6u) & 3u) << 4u)) - 32.0f);\n"
"                float4 q47 = float4(\n"
"                    float(((ql >> 16u) & 15u) | (((qh >> 8u) & 3u) << 4u)) - 32.0f,\n"
"                    float(((ql >> 20u) & 15u) | (((qh >> 10u) & 3u) << 4u)) - 32.0f,\n"
"                    float(((ql >> 24u) & 15u) | (((qh >> 12u) & 3u) << 4u)) - 32.0f,\n"
"                    float(((ql >> 28u) & 15u) | (((qh >> 14u) & 3u) << 4u)) - 32.0f);\n"
"                d4[g * 2 + 0] = half4(q03 * dsc);\n"
"                d4[g * 2 + 1] = half4(q47 * dsc);\n"
"            }\n"
"        } else {\n"
"            // PM_M5_WT_I4B: M5 int4b_format nibbles [rows, cols/2], GK=128 w_ds/w_mn at w2_f16 / w2_f16 + w2_mn_stride\n"
"            int64_t blk = (int64_t)gr * (cols >> 7) + (s >> 2);\n"
"            float dv = float(w2_f16[blk]);\n"
"            float mv = (w2_mn_stride > 1) ? float(w2_f16[w2_mn_stride + blk]) : 0.0f;\n"
"            uint2 pk = *(device const uint2 *)(w1_raw + (int64_t)gr * (cols >> 1) + s * 16 + kc * 8);\n"
"            int4 b0 = int4(as_type<char4>(pk.x));\n"
"            int4 l0 = (b0 << 28) >> 28, h0 = b0 >> 4;\n"
"            d4[0] = half4(fma(float(l0.x), dv, -mv), fma(float(h0.x), dv, -mv), fma(float(l0.y), dv, -mv), fma(float(h0.y), dv, -mv));\n"
"            d4[1] = half4(fma(float(l0.z), dv, -mv), fma(float(h0.z), dv, -mv), fma(float(l0.w), dv, -mv), fma(float(h0.w), dv, -mv));\n"
"            int4 b1 = int4(as_type<char4>(pk.y));\n"
"            int4 l1 = (b1 << 28) >> 28, h1 = b1 >> 4;\n"
"            d4[2] = half4(fma(float(l1.x), dv, -mv), fma(float(h1.x), dv, -mv), fma(float(l1.y), dv, -mv), fma(float(h1.y), dv, -mv));\n"
"            d4[3] = half4(fma(float(l1.z), dv, -mv), fma(float(h1.z), dv, -mv), fma(float(l1.w), dv, -mv), fma(float(h1.w), dv, -mv));\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"template <int WT, typename T> struct PmM5WStageElem { using type = half; };\n"
"template <typename T> struct PmM5WStageElem<0, T> { using type = bfloat; };\n"
"\n"
"template <int WT, int NB, bool FORCE_F32>\n"
"static inline void pm_m5_mm_impl(\n"
"        constant PmM5MmArgs &args,\n"
"        uint tgpig, ushort tid, ushort sg,\n"
"        threadgroup typename PmM5WStageElem<WT, void>::type *stage0,\n"
"        threadgroup typename PmM5WStageElem<WT, void>::type *stage1,\n"
"        threadgroup uint *sflag) {\n"
"    constexpr int NRA = 64;\n"
"    constexpr int CAP = (NRA * NB) / 128;\n"
"    using WElem = typename PmM5WStageElem<WT, void>::type;\n"
"    using TA = tensor<threadgroup WElem, dextents<int32_t, 2>, tensor_inline>;\n"
"    using TBH = tensor<device half, dextents<int32_t, 2>, tensor_inline>;\n"
"    using TBF = tensor<device float, dextents<int32_t, 2>, tensor_inline>;\n"
"\n"
"    const int rows = (int)args.rows;\n"
"    const int cols = (int)args.cols;\n"
"    const int M    = (int)args.n_tok;\n"
"    const int rt   = (int)args.r_tiles;\n"
"    const int rb   = (int)(tgpig / (uint)rt) * NB;\n"
"    const int ra   = (int)(tgpig % (uint)rt) * NRA;\n"
"    if (rb >= M || ra >= rows) return;\n"
"\n"
"    bool f = FORCE_F32;\n"
"    if constexpr (!FORCE_F32) {\n"
"        int m_chk = min(rb + min((int)tid, NB - 1), M - 1);\n"
"        f = simd_any(args.sf_ptr[m_chk].y != 0u);\n"
"    }\n"
"    if ((tid & 31u) == 0u) sflag[sg] = f ? 1u : 0u;\n"
"\n"
"    pm_m5_load_w32<WT>(args.w1_ptr, args.w2_ptr, args.w2_cnt, rows, cols, ra, 0, tid, (threadgroup uchar *)stage0);\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    bool use_f32 = FORCE_F32 || ((sflag[0] | sflag[1] | sflag[2] | sflag[3]) != 0u);\n"
"    const int S = cols >> 5;\n"
"    const int nr = min(NRA, rows - ra);\n"
"    const int nt = min(NB, M - rb);\n"
"    matmul2d<matmul2d_descriptor(NB, NRA, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),\n"
"             execution_simdgroups<4>> mm;\n"
"    tensor<device float, dextents<int32_t, 2>, tensor_inline> tD(\n"
"        args.y_ptr + (uint64_t)rb * (uint64_t)rows + ra,\n"
"        dextents<int32_t, 2>(nr, nt), array<int32_t, 2>({1, rows}));\n"
"\n"
"    if (!use_f32) {\n"
"        auto cT = mm.template get_destination_cooperative_tensor<TBH, TA, float>();\n"
"        const int cap = cT.get_capacity();\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < CAP; i++) {\n"
"            if (i < cap) cT[i] = 0.0f;\n"
"        }\n"
"        for (int s = 0; s < S; s++) {\n"
"            threadgroup WElem *cur_s = ((s & 1) == 0) ? stage0 : stage1;\n"
"            threadgroup WElem *nxt_s = ((s & 1) == 0) ? stage1 : stage0;\n"
"            if (s + 1 < S) {\n"
"                pm_m5_load_w32<WT>(args.w1_ptr, args.w2_ptr, args.w2_cnt, rows, cols, ra, s + 1, tid, (threadgroup uchar *)nxt_s);\n"
"            }\n"
"            TA  tA(cur_s, dextents<int32_t, 2>(32, NRA), array<int32_t, 2>({1, 32}));\n"
"            TBH tB((device half *)(args.xh_ptr + (uint64_t)rb * (uint64_t)cols + s * 32),\n"
"                   dextents<int32_t, 2>(32, nt), array<int32_t, 2>({1, cols}));\n"
"            mm.run(tB, tA, cT);\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < CAP; i++) {\n"
"            if (i < cap && cT.is_valid_element(i)) {\n"
"                auto ix = cT.get_multidimensional_index(i);\n"
"                int m_idx = min(rb + (int)ix[1], M - 1);\n"
"                cT[i] *= as_type<float>(args.sf_ptr[m_idx].x);\n"
"            }\n"
"        }\n"
"        cT.store(tD);\n"
"    } else {\n"
"        auto cT = mm.template get_destination_cooperative_tensor<TBF, TA, float>();\n"
"        const int cap = cT.get_capacity();\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < CAP; i++) {\n"
"            if (i < cap) cT[i] = 0.0f;\n"
"        }\n"
"        for (int s = 0; s < S; s++) {\n"
"            threadgroup WElem *cur_s = ((s & 1) == 0) ? stage0 : stage1;\n"
"            threadgroup WElem *nxt_s = ((s & 1) == 0) ? stage1 : stage0;\n"
"            if (s + 1 < S) {\n"
"                pm_m5_load_w32<WT>(args.w1_ptr, args.w2_ptr, args.w2_cnt, rows, cols, ra, s + 1, tid, (threadgroup uchar *)nxt_s);\n"
"            }\n"
"            TA  tA(cur_s, dextents<int32_t, 2>(32, NRA), array<int32_t, 2>({1, 32}));\n"
"            TBF tB((device float *)(args.x_ptr + (uint64_t)rb * (uint64_t)cols + s * 32),\n"
"                   dextents<int32_t, 2>(32, nt), array<int32_t, 2>({1, cols}));\n"
"            mm.run(tB, tA, cT);\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"        cT.store(tD);\n"
"    }\n"
"}\n"
"\n"
"#define PM_M5_DEF_MM(NAME, WT, NB, FF) \\\n"
"kernel void NAME(constant PmM5MmArgs &args [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]], \\\n"
"                 uint tgpig [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], \\\n"
"                 ushort sg [[simdgroup_index_in_threadgroup]]) { \\\n"
"    (void)coax_errors; \\\n"
"    threadgroup typename PmM5WStageElem<WT, void>::type stage0[64 * 32]; \\\n"
"    threadgroup typename PmM5WStageElem<WT, void>::type stage1[64 * 32]; \\\n"
"    threadgroup uint sflag[4]; \\\n"
"    pm_m5_mm_impl<WT, NB, FF>(args, tgpig, tid, sg, stage0, stage1, sflag); \\\n"
"}\n"
"\n"
"PM_M5_DEF_MM(pm_m5_mm_bf16_16,  0,  16, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_bf16_32,  0,  32, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_bf16_64,  0,  64, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_bf16_128, 0, 128, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q8s_16,   1,  16, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q8s_32,   1,  32, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q8s_64,   1,  64, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q8s_128,  1, 128, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_iq4s_16,  2,  16, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_iq4s_32,  2,  32, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_iq4s_64,  2,  64, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_iq4s_128, 2, 128, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q4k_16,   3,  16, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q4k_32,   3,  32, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q4k_64,   3,  64, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q4k_128,  3, 128, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q6k_16,   4,  16, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q6k_32,   4,  32, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q6k_64,   4,  64, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q6k_128,  4, 128, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q4s4_16,  5,  16, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q4s4_32,  5,  32, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q4s4_64,  5,  64, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q4s4_128, 5, 128, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q6s4_16,  6,  16, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q6s4_32,  6,  32, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q6s4_64,  6,  64, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_q6s4_128, 6, 128, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_i4b_16,   7,  16, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_i4b_32,   7,  32, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_i4b_64,   7,  64, false)\n"
"PM_M5_DEF_MM(pm_m5_mm_i4b_128,  7, 128, false)\n"
"\n"
"PM_M5_DEF_MM(pm_m5_ref_bf16_32, 0,  32, true)\n"
"PM_M5_DEF_MM(pm_m5_ref_q8s_32,  1,  32, true)\n"
"PM_M5_DEF_MM(pm_m5_ref_q4k_32,  3,  32, true)\n"
"PM_M5_DEF_MM(pm_m5_ref_q6k_32,  4,  32, true)\n"
"PM_M5_DEF_MM(pm_m5_ref_q4s4_32, 5,  32, true)\n"
"\n"
"struct PmM5I8I4Args {\n"
"    int64_t items;\n"
"    int64_t rows;\n"
"    int64_t cols;\n"
"    int64_t n_tok;\n"
"    device const uchar *wq; int64_t wq_cnt;\n"
"    device const half  *wd; int64_t wd_cnt;\n"
"    device const half  *wm; int64_t wm_cnt;\n"
"    device const char  *xq; int64_t xq_cnt;\n"
"    device const half  *xd; int64_t xd_cnt;\n"
"    device const float *xs; int64_t xs_cnt;\n"
"    device float       *out; int64_t out_cnt;\n"
"};\n"
"\n"
"template <int SUB_M>\n"
"static inline void pm_m5_i8_i4_gk128_impl(constant PmM5I8I4Args &a, uint tid, uint tgid) {\n"
"    const int rows = (int)a.rows, cols = (int)a.cols, n_tok = (int)a.n_tok;\n"
"    const int r_tiles = (rows + 63) >> 6;\n"
"    const int t0 = int(tgid / (uint)r_tiles) * SUB_M;\n"
"    const int r0 = int(tgid % (uint)r_tiles) * 64;\n"
"    if (t0 >= n_tok || r0 >= rows) return;\n"
"    const int nt = min(SUB_M, n_tok - t0);\n"
"    const int nr = min(64, rows - r0);\n"
"    const int n_grp = cols >> 7, rb = cols >> 1;\n"
"    constexpr auto desc0 = matmul2d_descriptor(SUB_M, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);\n"
"    constexpr auto desca = matmul2d_descriptor(SUB_M, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
"    matmul2d<desc0, execution_simdgroups<4>> op0;\n"
"    matmul2d<desca, execution_simdgroups<4>> opa;\n"
"    if (nr == 64 && nt == SUB_M) {\n"
"        using TX = tensor<device int8_t, extents<int32_t, 32, SUB_M>, tensor_inline>;\n"
"        using TW = tensor<device int4b_format, extents<int32_t, 32, 64>, tensor_inline>;\n"
"        auto ct = opa.template get_destination_cooperative_tensor<TX, TW, int32_t>();\n"
"        auto fsum = opa.template get_destination_cooperative_tensor<TX, TW, float>();\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < fsum.get_capacity(); ++i) fsum[i] = 0.0f;\n"
"        uint sg = tid >> 5u, lane = tid & 31u;\n"
"        int dr0 = int(sg * 16u) + int(((lane & 1u) | ((lane >> 2u) & 2u)) << 2u);\n"
"        int dt_base = int(((lane >> 1u) & 3u) | ((lane >> 4u) << 2u));\n"
"        for (int g = 0; g < n_grp; ++g) {\n"
"            int k0 = g * 128;\n"
"            const device int8_t *xb = (const device int8_t *)(a.xq + (int64_t)t0 * cols + k0);\n"
"            const device uchar  *wb = a.wq + (int64_t)r0 * rb + (k0 >> 1);\n"
"            TX X0((device int8_t *)xb,        extents<int32_t, 32, SUB_M>(), array<int32_t, 2>({1, cols}));\n"
"            TW W0((device uchar *)wb,         extents<int32_t, 32, 64>(),    array<int32_t, 2>({1, cols}));\n"
"            TX X1((device int8_t *)(xb + 32), extents<int32_t, 32, SUB_M>(), array<int32_t, 2>({1, cols}));\n"
"            TW W1((device uchar *)(wb + 16),  extents<int32_t, 32, 64>(),    array<int32_t, 2>({1, cols}));\n"
"            TX X2((device int8_t *)(xb + 64), extents<int32_t, 32, SUB_M>(), array<int32_t, 2>({1, cols}));\n"
"            TW W2((device uchar *)(wb + 32),  extents<int32_t, 32, 64>(),    array<int32_t, 2>({1, cols}));\n"
"            TX X3((device int8_t *)(xb + 96), extents<int32_t, 32, SUB_M>(), array<int32_t, 2>({1, cols}));\n"
"            TW W3((device uchar *)(wb + 48),  extents<int32_t, 32, 64>(),    array<int32_t, 2>({1, cols}));\n"
"            op0.run(X0, W0, ct); opa.run(X1, W1, ct); opa.run(X2, W2, ct); opa.run(X3, W3, ct);\n"
"            float dw[4], wm[4];\n"
"            #pragma clang loop unroll(full)\n"
"            for (int col = 0; col < 4; ++col) {\n"
"                int rcl = dr0 + col;\n"
"                dw[col] = float(a.wd[(int64_t)(r0 + rcl) * n_grp + g]);\n"
"                wm[col] = float(a.wm[(int64_t)(r0 + rcl) * n_grp + g]);\n"
"            }\n"
"            constexpr int NB = (SUB_M == 16) ? 2 : 1;\n"
"            #pragma clang loop unroll(full)\n"
"            for (int b = 0; b < NB; ++b) {\n"
"                int dtc = dt_base + b * 8;\n"
"                float dx = float(a.xd[(int64_t)(t0 + dtc) * n_grp + g]);\n"
"                float xs = a.xs[(int64_t)(t0 + dtc) * n_grp + g];\n"
"                #pragma clang loop unroll(full)\n"
"                for (int col = 0; col < 4; ++col) {\n"
"                    float s = fma(float(ct[b * 4 + col]), dx * dw[col], fsum[b * 4 + col]);\n"
"                    fsum[b * 4 + col] = fma(-xs, wm[col], s);\n"
"                }\n"
"            }\n"
"        }\n"
"        tensor<device float, extents<int32_t, 64, SUB_M>, tensor_inline> tC(a.out + (int64_t)t0 * rows + r0, extents<int32_t, 64, SUB_M>(), array<int32_t, 2>({1, rows}));\n"
"        fsum.store(tC);\n"
"        return;\n"
"    }\n"
"    if (nr == 64) {\n"
"        using TXD = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;\n"
"        using TW = tensor<device int4b_format, extents<int32_t, 32, 64>, tensor_inline>;\n"
"        auto ct = opa.template get_destination_cooperative_tensor<TXD, TW, int32_t>();\n"
"        auto fsum = opa.template get_destination_cooperative_tensor<TXD, TW, float>();\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < fsum.get_capacity(); ++i) fsum[i] = 0.0f;\n"
"        uint sg = tid >> 5u, lane = tid & 31u;\n"
"        int dr0 = int(sg * 16u) + int(((lane & 1u) | ((lane >> 2u) & 2u)) << 2u);\n"
"        int dt_base = int(((lane >> 1u) & 3u) | ((lane >> 4u) << 2u));\n"
"        for (int g = 0; g < n_grp; ++g) {\n"
"            int k0 = g * 128;\n"
"            const device int8_t *xb = (const device int8_t *)(a.xq + (int64_t)t0 * cols + k0);\n"
"            const device uchar  *wb = a.wq + (int64_t)r0 * rb + (k0 >> 1);\n"
"            TXD X0((device int8_t *)xb,        dextents<int32_t, 2>(32, nt), array<int32_t, 2>({1, cols}));\n"
"            TW  W0((device uchar *)wb,         extents<int32_t, 32, 64>(),   array<int32_t, 2>({1, cols}));\n"
"            TXD X1((device int8_t *)(xb + 32), dextents<int32_t, 2>(32, nt), array<int32_t, 2>({1, cols}));\n"
"            TW  W1((device uchar *)(wb + 16),  extents<int32_t, 32, 64>(),   array<int32_t, 2>({1, cols}));\n"
"            TXD X2((device int8_t *)(xb + 64), dextents<int32_t, 2>(32, nt), array<int32_t, 2>({1, cols}));\n"
"            TW  W2((device uchar *)(wb + 32),  extents<int32_t, 32, 64>(),   array<int32_t, 2>({1, cols}));\n"
"            TXD X3((device int8_t *)(xb + 96), dextents<int32_t, 2>(32, nt), array<int32_t, 2>({1, cols}));\n"
"            TW  W3((device uchar *)(wb + 48),  extents<int32_t, 32, 64>(),   array<int32_t, 2>({1, cols}));\n"
"            op0.run(X0, W0, ct); opa.run(X1, W1, ct); opa.run(X2, W2, ct); opa.run(X3, W3, ct);\n"
"            float dw[4], wm[4];\n"
"            #pragma clang loop unroll(full)\n"
"            for (int col = 0; col < 4; ++col) {\n"
"                int rcl = dr0 + col;\n"
"                dw[col] = float(a.wd[(int64_t)(r0 + rcl) * n_grp + g]);\n"
"                wm[col] = float(a.wm[(int64_t)(r0 + rcl) * n_grp + g]);\n"
"            }\n"
"            constexpr int NB = (SUB_M == 16) ? 2 : 1;\n"
"            #pragma clang loop unroll(full)\n"
"            for (int b = 0; b < NB; ++b) {\n"
"                int dtc = min(dt_base + b * 8, nt - 1);\n"
"                float dx = float(a.xd[(int64_t)(t0 + dtc) * n_grp + g]);\n"
"                float xs = a.xs[(int64_t)(t0 + dtc) * n_grp + g];\n"
"                #pragma clang loop unroll(full)\n"
"                for (int col = 0; col < 4; ++col) {\n"
"                    float s = fma(float(ct[b * 4 + col]), dx * dw[col], fsum[b * 4 + col]);\n"
"                    fsum[b * 4 + col] = fma(-xs, wm[col], s);\n"
"                }\n"
"            }\n"
"        }\n"
"        constexpr int NB = (SUB_M == 16) ? 2 : 1;\n"
"        for (int b = 0; b < NB; ++b) {\n"
"            int dt = dt_base + b * 8;\n"
"            if (dt < nt) {\n"
"                #pragma clang loop unroll(full)\n"
"                for (int col = 0; col < 4; ++col) a.out[(int64_t)(t0 + dt) * rows + r0 + dr0 + col] = fsum[b * 4 + col];\n"
"            }\n"
"        }\n"
"        return;\n"
"    }\n"
"    using TXG = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;\n"
"    using TWG = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>;\n"
"    auto ct = opa.template get_destination_cooperative_tensor<TXG, TWG, int32_t>();\n"
"    auto fsum = opa.template get_destination_cooperative_tensor<TXG, TWG, float>();\n"
"    #pragma clang loop unroll(full)\n"
"    for (uint16_t i = 0; i < fsum.get_capacity(); ++i) fsum[i] = 0.0f;\n"
"    for (int g = 0; g < n_grp; ++g) {\n"
"        int k0 = g * 128;\n"
"        TXG X0((device int8_t *)(a.xq + (int64_t)t0 * cols + k0),      dextents<int32_t, 2>(32, nt), array<int32_t, 2>({1, cols}));\n"
"        TWG W0((device uchar *)(a.wq + (int64_t)r0 * rb + (k0 >> 1)),  dextents<int32_t, 2>(32, nr), array<int32_t, 2>({1, cols}));\n"
"        TXG X1((device int8_t *)(a.xq + (int64_t)t0 * cols + k0 + 32), dextents<int32_t, 2>(32, nt), array<int32_t, 2>({1, cols}));\n"
"        TWG W1((device uchar *)(a.wq + (int64_t)r0 * rb + (k0 >> 1) + 16), dextents<int32_t, 2>(32, nr), array<int32_t, 2>({1, cols}));\n"
"        TXG X2((device int8_t *)(a.xq + (int64_t)t0 * cols + k0 + 64), dextents<int32_t, 2>(32, nt), array<int32_t, 2>({1, cols}));\n"
"        TWG W2((device uchar *)(a.wq + (int64_t)r0 * rb + (k0 >> 1) + 32), dextents<int32_t, 2>(32, nr), array<int32_t, 2>({1, cols}));\n"
"        TXG X3((device int8_t *)(a.xq + (int64_t)t0 * cols + k0 + 96), dextents<int32_t, 2>(32, nt), array<int32_t, 2>({1, cols}));\n"
"        TWG W3((device uchar *)(a.wq + (int64_t)r0 * rb + (k0 >> 1) + 48), dextents<int32_t, 2>(32, nr), array<int32_t, 2>({1, cols}));\n"
"        op0.run(X0, W0, ct); opa.run(X1, W1, ct); opa.run(X2, W2, ct); opa.run(X3, W3, ct);\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < ct.get_capacity(); ++i) {\n"
"            if (ct.is_valid_element(i)) {\n"
"                auto idx = ct.get_multidimensional_index(i);\n"
"                if (idx[0] < nr && idx[1] < nt) {\n"
"                    float dx = float(a.xd[(int64_t)(t0 + idx[1]) * n_grp + g]);\n"
"                    float dw = float(a.wd[(int64_t)(r0 + idx[0]) * n_grp + g]);\n"
"                    float p = fma(float(ct[i]), dx * dw, fsum[i]);\n"
"                    fsum[i] = fma(-a.xs[(int64_t)(t0 + idx[1]) * n_grp + g], float(a.wm[(int64_t)(r0 + idx[0]) * n_grp + g]), p);\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(a.out + (int64_t)t0 * rows + r0, dextents<int32_t, 2>(nr, nt), array<int32_t, 2>({1, rows}));\n"
"    fsum.store(C);\n"
"}\n"
"\n"
"kernel void pm_m5_mm_i8_i4_8x64(constant PmM5I8I4Args &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    if ((int64_t)tgid >= a.items) return;\n"
"    const int rows = (int)a.rows, cols = (int)a.cols, n_tok = (int)a.n_tok;\n"
"    if ((rows & 63) == 0 && n_tok <= 8) {\n"
"        int r0 = int(tgid) * 64;\n"
"        if (r0 >= rows) return;\n"
"        const int n_grp = cols >> 7, rb = cols >> 1;\n"
"        constexpr auto desc0 = matmul2d_descriptor(8, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);\n"
"        constexpr auto desca = matmul2d_descriptor(8, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
"        matmul2d<desc0, execution_simdgroups<4>> op0;\n"
"        matmul2d<desca, execution_simdgroups<4>> opa;\n"
"        using TX8 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;\n"
"        using TW8 = tensor<device int4b_format, extents<int32_t, 32, 64>, tensor_inline>;\n"
"        auto fsum = op0.template get_destination_cooperative_tensor<TX8, TW8, float>();\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < 4; ++i) fsum[i] = 0.0f;\n"
"        uint sg = tid >> 5u, lane = tid & 31u;\n"
"        int dr0 = int(sg * 16u) + int(((lane & 1u) | ((lane >> 2u) & 2u)) << 2u);\n"
"        int dt_raw = int(((lane >> 1u) & 3u) | ((lane >> 4u) << 2u));\n"
"        int dtc = min(dt_raw, n_tok - 1);\n"
"        const device int8_t *xq = (const device int8_t *)a.xq;\n"
"        const device uchar  *wq_row = a.wq + (int64_t)r0 * rb;\n"
"        const device half   *wd = a.wd + (int64_t)(r0 + dr0) * n_grp;\n"
"        const device half   *wm = a.wm + (int64_t)(r0 + dr0) * n_grp;\n"
"        const device half   *xd0 = a.xd + (int64_t)dtc * n_grp;\n"
"        const device float  *xs0 = a.xs + (int64_t)dtc * n_grp;\n"
"        for (int g = 0; g < n_grp; ++g) {\n"
"            auto ct = op0.template get_destination_cooperative_tensor<TX8, TW8, int32_t>();\n"
"            int k0 = g * 128;\n"
"            const device int8_t *xb = xq + k0;\n"
"            const device uchar  *wb = wq_row + (k0 >> 1);\n"
"            TX8 X0((device int8_t *)xb,        dextents<int32_t, 2>(32, n_tok), array<int32_t, 2>({1, cols}));\n"
"            TW8 W0((device uchar *)wb,         extents<int32_t, 32, 64>(),      array<int32_t, 2>({1, cols}));\n"
"            TX8 X1((device int8_t *)(xb + 32), dextents<int32_t, 2>(32, n_tok), array<int32_t, 2>({1, cols}));\n"
"            TW8 W1((device uchar *)(wb + 16),  extents<int32_t, 32, 64>(),      array<int32_t, 2>({1, cols}));\n"
"            TX8 X2((device int8_t *)(xb + 64), dextents<int32_t, 2>(32, n_tok), array<int32_t, 2>({1, cols}));\n"
"            TW8 W2((device uchar *)(wb + 32),  extents<int32_t, 32, 64>(),      array<int32_t, 2>({1, cols}));\n"
"            TX8 X3((device int8_t *)(xb + 96), dextents<int32_t, 2>(32, n_tok), array<int32_t, 2>({1, cols}));\n"
"            TW8 W3((device uchar *)(wb + 48),  extents<int32_t, 32, 64>(),      array<int32_t, 2>({1, cols}));\n"
"            op0.run(X0, W0, ct); opa.run(X1, W1, ct); opa.run(X2, W2, ct); opa.run(X3, W3, ct);\n"
"            float dw0 = float(wd[0 * n_grp + g]), dw1 = float(wd[1 * n_grp + g]), dw2 = float(wd[2 * n_grp + g]), dw3 = float(wd[3 * n_grp + g]);\n"
"            float wm0 = float(wm[0 * n_grp + g]), wm1 = float(wm[1 * n_grp + g]), wm2 = float(wm[2 * n_grp + g]), wm3 = float(wm[3 * n_grp + g]);\n"
"            float dx_a = float(xd0[g]), xs_a = xs0[g];\n"
"            fsum[0] = fma(-xs_a, wm0, fma(float(ct[0]), dx_a * dw0, fsum[0]));\n"
"            fsum[1] = fma(-xs_a, wm1, fma(float(ct[1]), dx_a * dw1, fsum[1]));\n"
"            fsum[2] = fma(-xs_a, wm2, fma(float(ct[2]), dx_a * dw2, fsum[2]));\n"
"            fsum[3] = fma(-xs_a, wm3, fma(float(ct[3]), dx_a * dw3, fsum[3]));\n"
"        }\n"
"        if (dt_raw < n_tok) {\n"
"            device float *dst = a.out + (int64_t)dt_raw * rows + r0 + dr0;\n"
"            dst[0] = fsum[0]; dst[1] = fsum[1]; dst[2] = fsum[2]; dst[3] = fsum[3];\n"
"        }\n"
"        return;\n"
"    }\n"
"    pm_m5_i8_i4_gk128_impl<8>(a, tid, tgid);\n"
"}\n"
"kernel void pm_m5_mm_i8_i4_16x64(constant PmM5I8I4Args &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    if ((int64_t)tgid < a.items) pm_m5_i8_i4_gk128_impl<16>(a, tid, tgid);\n"
"}\n"
"kernel void pm_m5_mm_i8_i4_16x64_fast(constant PmM5I8I4Args &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    int r0 = int(tgid) * 64;\n"
"    int rows = (int)a.rows, cols = (int)a.cols, n_tok = (int)a.n_tok;\n"
"    if (r0 >= rows) return;\n"
"    const int n_grp = cols >> 7, rb = cols >> 1;\n"
"    constexpr auto desc0 = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);\n"
"    constexpr auto desca = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
"    matmul2d<desc0, execution_simdgroups<4>> op0;\n"
"    matmul2d<desca, execution_simdgroups<4>> opa;\n"
"    uint sg = tid >> 5u, lane = tid & 31u;\n"
"    int dr0 = int(sg * 16u) + int(((lane & 1u) | ((lane >> 2u) & 2u)) << 2u);\n"
"    int dt_base = int(((lane >> 1u) & 3u) | ((lane >> 4u) << 2u));\n"
"    if (n_tok == 16) {\n"
"        using TX = tensor<device int8_t, extents<int32_t, 32, 16>, tensor_inline>;\n"
"        using TW = tensor<device int4b_format, extents<int32_t, 32, 64>, tensor_inline>;\n"
"        auto fsum = op0.template get_destination_cooperative_tensor<TX, TW, float>();\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < 8; ++i) fsum[i] = 0.0f;\n"
"        const device int8_t *xq = (const device int8_t *)a.xq;\n"
"        const device uchar  *wq_row = a.wq + (int64_t)r0 * rb;\n"
"        const device half   *wd = a.wd + (int64_t)(r0 + dr0) * n_grp;\n"
"        const device half   *wm = a.wm + (int64_t)(r0 + dr0) * n_grp;\n"
"        const device half   *xd0 = a.xd + (int64_t)dt_base * n_grp, *xd1 = xd0 + 8 * n_grp;\n"
"        const device float  *xs0 = a.xs + (int64_t)dt_base * n_grp, *xs1 = xs0 + 8 * n_grp;\n"
"        for (int g = 0; g < n_grp; ++g) {\n"
"            auto ct = op0.template get_destination_cooperative_tensor<TX, TW, int32_t>();\n"
"            int k0 = g * 128;\n"
"            const device int8_t *xb = xq + k0;\n"
"            const device uchar  *wb = wq_row + (k0 >> 1);\n"
"            TX X0((device int8_t *)xb,        extents<int32_t, 32, 16>(), array<int32_t, 2>({1, cols}));\n"
"            TW W0((device uchar *)wb,         extents<int32_t, 32, 64>(), array<int32_t, 2>({1, cols}));\n"
"            TX X1((device int8_t *)(xb + 32), extents<int32_t, 32, 16>(), array<int32_t, 2>({1, cols}));\n"
"            TW W1((device uchar *)(wb + 16),  extents<int32_t, 32, 64>(), array<int32_t, 2>({1, cols}));\n"
"            TX X2((device int8_t *)(xb + 64), extents<int32_t, 32, 16>(), array<int32_t, 2>({1, cols}));\n"
"            TW W2((device uchar *)(wb + 32),  extents<int32_t, 32, 64>(), array<int32_t, 2>({1, cols}));\n"
"            TX X3((device int8_t *)(xb + 96), extents<int32_t, 32, 16>(), array<int32_t, 2>({1, cols}));\n"
"            TW W3((device uchar *)(wb + 48),  extents<int32_t, 32, 64>(), array<int32_t, 2>({1, cols}));\n"
"            op0.run(X0, W0, ct); opa.run(X1, W1, ct); opa.run(X2, W2, ct); opa.run(X3, W3, ct);\n"
"            float dw0 = float(wd[0 * n_grp + g]), dw1 = float(wd[1 * n_grp + g]), dw2 = float(wd[2 * n_grp + g]), dw3 = float(wd[3 * n_grp + g]);\n"
"            float wm0 = float(wm[0 * n_grp + g]), wm1 = float(wm[1 * n_grp + g]), wm2 = float(wm[2 * n_grp + g]), wm3 = float(wm[3 * n_grp + g]);\n"
"            float dx_a = float(xd0[g]), xs_a = xs0[g], dx_b = float(xd1[g]), xs_b = xs1[g];\n"
"            fsum[0] = fma(-xs_a, wm0, fma(float(ct[0]), dx_a * dw0, fsum[0]));\n"
"            fsum[1] = fma(-xs_a, wm1, fma(float(ct[1]), dx_a * dw1, fsum[1]));\n"
"            fsum[2] = fma(-xs_a, wm2, fma(float(ct[2]), dx_a * dw2, fsum[2]));\n"
"            fsum[3] = fma(-xs_a, wm3, fma(float(ct[3]), dx_a * dw3, fsum[3]));\n"
"            fsum[4] = fma(-xs_b, wm0, fma(float(ct[4]), dx_b * dw0, fsum[4]));\n"
"            fsum[5] = fma(-xs_b, wm1, fma(float(ct[5]), dx_b * dw1, fsum[5]));\n"
"            fsum[6] = fma(-xs_b, wm2, fma(float(ct[6]), dx_b * dw2, fsum[6]));\n"
"            fsum[7] = fma(-xs_b, wm3, fma(float(ct[7]), dx_b * dw3, fsum[7]));\n"
"        }\n"
"        tensor<device float, extents<int32_t, 64, 16>, tensor_inline> tC(a.out + r0, extents<int32_t, 64, 16>(), array<int32_t, 2>({1, rows}));\n"
"        fsum.store(tC);\n"
"        return;\n"
"    }\n"
"    using TXD = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;\n"
"    using TW = tensor<device int4b_format, extents<int32_t, 32, 64>, tensor_inline>;\n"
"    auto fsum = op0.template get_destination_cooperative_tensor<TXD, TW, float>();\n"
"    #pragma clang loop unroll(full)\n"
"    for (uint16_t i = 0; i < 8; ++i) fsum[i] = 0.0f;\n"
"    int dtc1 = min(dt_base + 8, n_tok - 1);\n"
"    const device int8_t *xq = (const device int8_t *)a.xq;\n"
"    const device uchar  *wq_row = a.wq + (int64_t)r0 * rb;\n"
"    const device half   *wd = a.wd + (int64_t)(r0 + dr0) * n_grp;\n"
"    const device half   *wm = a.wm + (int64_t)(r0 + dr0) * n_grp;\n"
"    const device half   *xd0 = a.xd + (int64_t)dt_base * n_grp, *xd1 = a.xd + (int64_t)dtc1 * n_grp;\n"
"    const device float  *xs0 = a.xs + (int64_t)dt_base * n_grp, *xs1 = a.xs + (int64_t)dtc1 * n_grp;\n"
"    for (int g = 0; g < n_grp; ++g) {\n"
"        auto ct = op0.template get_destination_cooperative_tensor<TXD, TW, int32_t>();\n"
"        int k0 = g * 128;\n"
"        const device int8_t *xb = xq + k0;\n"
"        const device uchar  *wb = wq_row + (k0 >> 1);\n"
"        TXD X0((device int8_t *)xb,        dextents<int32_t, 2>(32, n_tok), array<int32_t, 2>({1, cols}));\n"
"        TW  W0((device uchar *)wb,         extents<int32_t, 32, 64>(),      array<int32_t, 2>({1, cols}));\n"
"        TXD X1((device int8_t *)(xb + 32), dextents<int32_t, 2>(32, n_tok), array<int32_t, 2>({1, cols}));\n"
"        TW  W1((device uchar *)(wb + 16),  extents<int32_t, 32, 64>(),      array<int32_t, 2>({1, cols}));\n"
"        TXD X2((device int8_t *)(xb + 64), dextents<int32_t, 2>(32, n_tok), array<int32_t, 2>({1, cols}));\n"
"        TW  W2((device uchar *)(wb + 32),  extents<int32_t, 32, 64>(),      array<int32_t, 2>({1, cols}));\n"
"        TXD X3((device int8_t *)(xb + 96), dextents<int32_t, 2>(32, n_tok), array<int32_t, 2>({1, cols}));\n"
"        TW  W3((device uchar *)(wb + 48),  extents<int32_t, 32, 64>(),      array<int32_t, 2>({1, cols}));\n"
"        op0.run(X0, W0, ct); opa.run(X1, W1, ct); opa.run(X2, W2, ct); opa.run(X3, W3, ct);\n"
"        float dw0 = float(wd[0 * n_grp + g]), dw1 = float(wd[1 * n_grp + g]), dw2 = float(wd[2 * n_grp + g]), dw3 = float(wd[3 * n_grp + g]);\n"
"        float wm0 = float(wm[0 * n_grp + g]), wm1 = float(wm[1 * n_grp + g]), wm2 = float(wm[2 * n_grp + g]), wm3 = float(wm[3 * n_grp + g]);\n"
"        float dx_a = float(xd0[g]), xs_a = xs0[g], dx_b = float(xd1[g]), xs_b = xs1[g];\n"
"        fsum[0] = fma(-xs_a, wm0, fma(float(ct[0]), dx_a * dw0, fsum[0]));\n"
"        fsum[1] = fma(-xs_a, wm1, fma(float(ct[1]), dx_a * dw1, fsum[1]));\n"
"        fsum[2] = fma(-xs_a, wm2, fma(float(ct[2]), dx_a * dw2, fsum[2]));\n"
"        fsum[3] = fma(-xs_a, wm3, fma(float(ct[3]), dx_a * dw3, fsum[3]));\n"
"        fsum[4] = fma(-xs_b, wm0, fma(float(ct[4]), dx_b * dw0, fsum[4]));\n"
"        fsum[5] = fma(-xs_b, wm1, fma(float(ct[5]), dx_b * dw1, fsum[5]));\n"
"        fsum[6] = fma(-xs_b, wm2, fma(float(ct[6]), dx_b * dw2, fsum[6]));\n"
"        fsum[7] = fma(-xs_b, wm3, fma(float(ct[7]), dx_b * dw3, fsum[7]));\n"
"    }\n"
"    if (dt_base < n_tok) {\n"
"        device float *d0 = a.out + (int64_t)dt_base * rows + r0 + dr0;\n"
"        d0[0] = fsum[0]; d0[1] = fsum[1]; d0[2] = fsum[2]; d0[3] = fsum[3];\n"
"    }\n"
"    if (dt_base + 8 < n_tok) {\n"
"        device float *d1 = a.out + (int64_t)(dt_base + 8) * rows + r0 + dr0;\n"
"        d1[0] = fsum[4]; d1[1] = fsum[5]; d1[2] = fsum[6]; d1[3] = fsum[7];\n"
"    }\n"
"}\n"
"kernel void pm_m5_mm_i8_i4_32x64(constant PmM5I8I4Args &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors; (void)tid;\n"
"    if ((int64_t)tgid >= a.items) return;\n"
"    const int rows = (int)a.rows, cols = (int)a.cols, n_tok = (int)a.n_tok;\n"
"    const int r_tiles = (rows + 63) >> 6;\n"
"    const int t0 = int(tgid / (uint)r_tiles) * 32;\n"
"    const int r0 = int(tgid % (uint)r_tiles) * 64;\n"
"    if (t0 >= n_tok || r0 >= rows) return;\n"
"    const int nt = min(32, n_tok - t0), nr = min(64, rows - r0);\n"
"    const int n_grp = cols >> 7, rb = cols >> 1;\n"
"    constexpr auto desc0 = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);\n"
"    constexpr auto desca = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
"    matmul2d<desc0, execution_simdgroups<4>> op0;\n"
"    matmul2d<desca, execution_simdgroups<4>> opa;\n"
"    if (nr == 64 && nt == 32) {\n"
"        using TX = tensor<device int8_t, extents<int32_t, 32, 32>, tensor_inline>;\n"
"        using TW = tensor<device int4b_format, extents<int32_t, 32, 64>, tensor_inline>;\n"
"        auto ct = opa.template get_destination_cooperative_tensor<TX, TW, int32_t>();\n"
"        auto fsum = opa.template get_destination_cooperative_tensor<TX, TW, float>();\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < fsum.get_capacity(); ++i) fsum[i] = 0.0f;\n"
"        for (int g = 0; g < n_grp; ++g) {\n"
"            int k0 = g * 128;\n"
"            const device int8_t *xb = (const device int8_t *)(a.xq + (int64_t)t0 * cols + k0);\n"
"            const device uchar  *wb = a.wq + (int64_t)r0 * rb + (k0 >> 1);\n"
"            TX X0((device int8_t *)xb,        extents<int32_t, 32, 32>(), array<int32_t, 2>({1, cols}));\n"
"            TW W0((device uchar *)wb,         extents<int32_t, 32, 64>(), array<int32_t, 2>({1, cols}));\n"
"            TX X1((device int8_t *)(xb + 32), extents<int32_t, 32, 32>(), array<int32_t, 2>({1, cols}));\n"
"            TW W1((device uchar *)(wb + 16),  extents<int32_t, 32, 64>(), array<int32_t, 2>({1, cols}));\n"
"            TX X2((device int8_t *)(xb + 64), extents<int32_t, 32, 32>(), array<int32_t, 2>({1, cols}));\n"
"            TW W2((device uchar *)(wb + 32),  extents<int32_t, 32, 64>(), array<int32_t, 2>({1, cols}));\n"
"            TX X3((device int8_t *)(xb + 96), extents<int32_t, 32, 32>(), array<int32_t, 2>({1, cols}));\n"
"            TW W3((device uchar *)(wb + 48),  extents<int32_t, 32, 64>(), array<int32_t, 2>({1, cols}));\n"
"            op0.run(X0, W0, ct); opa.run(X1, W1, ct); opa.run(X2, W2, ct); opa.run(X3, W3, ct);\n"
"            #pragma clang loop unroll(full)\n"
"            for (uint16_t i = 0; i < fsum.get_capacity(); ++i) {\n"
"                auto idx = fsum.get_multidimensional_index(i);\n"
"                float dx = float(a.xd[(int64_t)(t0 + idx[1]) * n_grp + g]);\n"
"                float dw = float(a.wd[(int64_t)(r0 + idx[0]) * n_grp + g]);\n"
"                float xs = a.xs[(int64_t)(t0 + idx[1]) * n_grp + g];\n"
"                float wm = float(a.wm[(int64_t)(r0 + idx[0]) * n_grp + g]);\n"
"                fsum[i] = fma(-xs, wm, fma(float(ct[i]), dx * dw, fsum[i]));\n"
"            }\n"
"        }\n"
"        tensor<device float, extents<int32_t, 64, 32>, tensor_inline> tC(a.out + (int64_t)t0 * rows + r0, extents<int32_t, 64, 32>(), array<int32_t, 2>({1, rows}));\n"
"        fsum.store(tC);\n"
"        return;\n"
"    }\n"
"    using TXG = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;\n"
"    using TWG = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>;\n"
"    auto ct = opa.template get_destination_cooperative_tensor<TXG, TWG, int32_t>();\n"
"    auto fsum = opa.template get_destination_cooperative_tensor<TXG, TWG, float>();\n"
"    #pragma clang loop unroll(full)\n"
"    for (uint16_t i = 0; i < fsum.get_capacity(); ++i) fsum[i] = 0.0f;\n"
"    for (int g = 0; g < n_grp; ++g) {\n"
"        int k0 = g * 128;\n"
"        TXG X0((device int8_t *)(a.xq + (int64_t)t0 * cols + k0),      dextents<int32_t, 2>(32, nt), array<int32_t, 2>({1, cols}));\n"
"        TWG W0((device uchar *)(a.wq + (int64_t)r0 * rb + (k0 >> 1)),  dextents<int32_t, 2>(32, nr), array<int32_t, 2>({1, cols}));\n"
"        TXG X1((device int8_t *)(a.xq + (int64_t)t0 * cols + k0 + 32), dextents<int32_t, 2>(32, nt), array<int32_t, 2>({1, cols}));\n"
"        TWG W1((device uchar *)(a.wq + (int64_t)r0 * rb + (k0 >> 1) + 16), dextents<int32_t, 2>(32, nr), array<int32_t, 2>({1, cols}));\n"
"        TXG X2((device int8_t *)(a.xq + (int64_t)t0 * cols + k0 + 64), dextents<int32_t, 2>(32, nt), array<int32_t, 2>({1, cols}));\n"
"        TWG W2((device uchar *)(a.wq + (int64_t)r0 * rb + (k0 >> 1) + 32), dextents<int32_t, 2>(32, nr), array<int32_t, 2>({1, cols}));\n"
"        TXG X3((device int8_t *)(a.xq + (int64_t)t0 * cols + k0 + 96), dextents<int32_t, 2>(32, nt), array<int32_t, 2>({1, cols}));\n"
"        TWG W3((device uchar *)(a.wq + (int64_t)r0 * rb + (k0 >> 1) + 48), dextents<int32_t, 2>(32, nr), array<int32_t, 2>({1, cols}));\n"
"        op0.run(X0, W0, ct); opa.run(X1, W1, ct); opa.run(X2, W2, ct); opa.run(X3, W3, ct);\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < fsum.get_capacity(); ++i) {\n"
"            if (fsum.is_valid_element(i)) {\n"
"                auto idx = fsum.get_multidimensional_index(i);\n"
"                if (idx[0] < nr && idx[1] < nt) {\n"
"                    float dx = float(a.xd[(int64_t)(t0 + idx[1]) * n_grp + g]);\n"
"                    float dw = float(a.wd[(int64_t)(r0 + idx[0]) * n_grp + g]);\n"
"                    float xs = a.xs[(int64_t)(t0 + idx[1]) * n_grp + g];\n"
"                    float wm = float(a.wm[(int64_t)(r0 + idx[0]) * n_grp + g]);\n"
"                    fsum[i] = fma(-xs, wm, fma(float(ct[i]), dx * dw, fsum[i]));\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(a.out + (int64_t)t0 * rows + r0, dextents<int32_t, 2>(nr, nt), array<int32_t, 2>({1, rows}));\n"
"    fsum.store(tC);\n"
"}\n"
"struct PmM5PostnormArgs {\n"
"    int64_t items;\n"
"    int64_t dim;\n"
"    int64_t tap_slot;\n"
"    int64_t do_prenorm;\n"
"    float   post_eps; uint32_t _p0;\n"
"    float   pre_eps;  uint32_t _p1;\n"
"    device const float *x_in;     int64_t x_in_cnt;\n"
"    device const float *post_w;   int64_t post_w_cnt;\n"
"    device const float *res_in;   int64_t res_in_cnt;\n"
"    device float       *res_out;  int64_t res_out_cnt;\n"
"    device float       *taps_f32; int64_t taps_cnt;\n"
"    device const float *pre_w;    int64_t pre_w_cnt;\n"
"    device char        *x_qs;     int64_t x_qs_cnt;\n"
"    device ushort      *x_ds;     int64_t x_ds_cnt;\n"
"    device float       *x_sum;    int64_t x_sum_cnt;\n"
"};\n"
"kernel void pm_m5_postnorm_res_prenorm_i8(constant PmM5PostnormArgs &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    if ((int64_t)tgid >= a.items) return;\n"
"    threadgroup float wsum[8];\n"
"    const int dim = (int)a.dim, base = int(tgid) * dim, bpr = dim >> 7;\n"
"    const uint sg = tid >> 5u, lane = tid & 31u;\n"
"    float ss = 0.0f;\n"
"    for (int c4 = int(tid) * 4; c4 < dim; c4 += 1024) {\n"
"        float4 v = *(const device float4 *)(a.x_in + base + c4);\n"
"        ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));\n"
"    }\n"
"    ss = simd_sum(ss);\n"
"    if (lane == 0u) wsum[sg] = ss;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float inv_post = rsqrt((wsum[0]+wsum[1]+wsum[2]+wsum[3]+wsum[4]+wsum[5]+wsum[6]+wsum[7]) / float(dim) + a.post_eps);\n"
"    const int tap_slot = (int)a.tap_slot, enc_base = int(tgid) * (5 * dim) + tap_slot * dim;\n"
"    float ss_pre = 0.0f;\n"
"    for (int c4 = int(tid) * 4; c4 < dim; c4 += 1024) {\n"
"        float4 xi = *(const device float4 *)(a.x_in + base + c4);\n"
"        float4 pw = *(const device float4 *)(a.post_w + c4);\n"
"        float4 ri = *(const device float4 *)(a.res_in + base + c4);\n"
"        float4 r  = fma(xi * inv_post, pw, ri);\n"
"        *(device float4 *)(a.res_out + base + c4) = r;\n"
"        if (tap_slot >= 0) *(device float4 *)(a.taps_f32 + enc_base + c4) = r;\n"
"        ss_pre = fma(r.x, r.x, fma(r.y, r.y, fma(r.z, r.z, fma(r.w, r.w, ss_pre))));\n"
"    }\n"
"    if (a.do_prenorm == 0) return;\n"
"    ss_pre = simd_sum(ss_pre);\n"
"    if (lane == 0u) wsum[sg] = ss_pre;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float inv_pre = rsqrt((wsum[0]+wsum[1]+wsum[2]+wsum[3]+wsum[4]+wsum[5]+wsum[6]+wsum[7]) / float(dim) + a.pre_eps);\n"
"    const int blk_base = int(tgid) * bpr;\n"
"    for (int b0 = int(sg); b0 < bpr; b0 += 8) {\n"
"        int c4 = b0 * 128 + int(lane) * 4;\n"
"        float4 r4 = *(const device float4 *)(a.res_out + base + c4);\n"
"        float4 w4 = *(const device float4 *)(a.pre_w + c4);\n"
"        float4 y4 = r4 * inv_pre * w4;\n"
"        float lmax = fmax(fmax(fabs(y4.x), fabs(y4.y)), fmax(fabs(y4.z), fabs(y4.w)));\n"
"        float amax = simd_max(lmax);\n"
"        half sc_h = half(amax * (1.0f / 127.0f));\n"
"        float sc = float(sc_h);\n"
"        float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;\n"
"        float4 z4 = y4 * inv_s;\n"
"        int4 qi = clamp(int4(select(z4 - 0.5f, z4 + 0.5f, z4 >= 0.0f)), -127, 127);\n"
"        *(device char4 *)(a.x_qs + base + c4) = char4(qi);\n"
"        float sq = simd_sum(float(qi.x + qi.y + qi.z + qi.w));\n"
"        if (lane == 0u) {\n"
"            int gb = blk_base + b0;\n"
"            a.x_ds[gb] = as_type<ushort>(sc_h);\n"
"            a.x_sum[gb] = sc * sq;\n"
"        }\n"
"    }\n"
"}\n"
"struct PmM5SwigluArgs {\n"
"    int64_t items;\n"
"    int64_t n_blocks;\n"
"    int64_t interleaved_h;\n"
"    device const float *gate_in; int64_t gate_cnt;\n"
"    device char        *x_qs;    int64_t x_qs_cnt;\n"
"    device ushort      *x_ds;    int64_t x_ds_cnt;\n"
"    device float       *x_sum;   int64_t x_sum_cnt;\n"
"};\n"
"kernel void pm_m5_swiglu_f32_i8(constant PmM5SwigluArgs &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    if ((int64_t)tgid >= a.items) return;\n"
"    int gb = int(tgid) * 4 + int(tid >> 5u);\n"
"    if (gb >= (int)a.n_blocks) return;\n"
"    uint lane = tid & 31u;\n"
"    int gi = gb * 128 + int(lane) * 4;\n"
"    int h = (int)a.interleaved_h;\n"
"    int ti = gi / h, ri = gi - ti * h;\n"
"    int ib = ti * (2 * h) + ri;\n"
"    float4 g4 = *(const device float4 *)(a.gate_in + ib);\n"
"    float4 u4 = *(const device float4 *)(a.gate_in + ib + h);\n"
"    float4 sig = select(exp(g4) / (1.0f + exp(g4)), 1.0f / (1.0f + exp(-g4)), g4 >= 0.0f);\n"
"    float4 y4 = (g4 * sig) * u4;\n"
"    float lmax = fmax(fmax(fabs(y4.x), fabs(y4.y)), fmax(fabs(y4.z), fabs(y4.w)));\n"
"    float amax = simd_max(lmax);\n"
"    half sc_h = half(amax * (1.0f / 127.0f));\n"
"    float sc = float(sc_h);\n"
"    float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;\n"
"    float4 z4 = y4 * inv_s;\n"
"    int4 qi = clamp(int4(select(z4 - 0.5f, z4 + 0.5f, z4 >= 0.0f)), -127, 127);\n"
"    *(device char4 *)(a.x_qs + gi) = char4(qi);\n"
"    float sq = simd_sum(float(qi.x + qi.y + qi.z + qi.w));\n"
"    if (lane == 0u) {\n"
"        a.x_ds[gb] = as_type<ushort>(sc_h);\n"
"        a.x_sum[gb] = sc * sq;\n"
"    }\n"
"}\n"
"struct PmM5I8I4TmArgs {\n"
"    int64_t items;\n"
"    int64_t rows;\n"
"    int64_t cols;\n"
"    int64_t n_tok;\n"
"    device const uchar *wq;  int64_t wq_cnt;\n"
"    device const half2 *wdm; int64_t wdm_cnt;\n"
"    device const char  *xq;  int64_t xq_cnt;\n"
"    device const half  *xd;  int64_t xd_cnt;\n"
"    device const float *xs;  int64_t xs_cnt;\n"
"    device float       *out; int64_t out_cnt;\n"
"};\n"
"kernel void pm_m5_gemv_i8_i4_tm64(constant PmM5I8I4TmArgs &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    if ((int64_t)tgid >= a.items) return;\n"
"    const int rows = (int)a.rows, cols = (int)a.cols;\n"
"    const int r = int(tgid) * 8 + int(tid >> 4u);\n"
"    if (r >= rows) return;\n"
"    const int kp = int(tid & 15u), rt64 = r >> 6, r_in = r & 63, n_grp = cols >> 7;\n"
"    const device uchar *wq_row = a.wq + (int64_t)rt64 * n_grp * 4096 + r_in * 16 + kp;\n"
"    const device half2 *wdm_row = a.wdm + (int64_t)rt64 * n_grp * 64 + r_in;\n"
"    float acc = 0.0f;\n"
"    for (int g = 0; g < n_grp; ++g) {\n"
"        const device uchar *wb = wq_row + g * 4096;\n"
"        const device char2 *xp = (const device char2 *)(a.xq + g * 128 + kp * 2);\n"
"        uchar b0 = wb[0], b1 = wb[1024], b2 = wb[2048], b3 = wb[3072];\n"
"        char2 x0 = xp[0], x1 = xp[16], x2 = xp[32], x3 = xp[48];\n"
"        int lo0 = int(as_type<char>(uchar(b0 << 4u))) >> 4, hi0 = int(as_type<char>(b0)) >> 4;\n"
"        int lo1 = int(as_type<char>(uchar(b1 << 4u))) >> 4, hi1 = int(as_type<char>(b1)) >> 4;\n"
"        int lo2 = int(as_type<char>(uchar(b2 << 4u))) >> 4, hi2 = int(as_type<char>(b2)) >> 4;\n"
"        int lo3 = int(as_type<char>(uchar(b3 << 4u))) >> 4, hi3 = int(as_type<char>(b3)) >> 4;\n"
"        int isum = int(x0.x)*lo0 + int(x0.y)*hi0 + int(x1.x)*lo1 + int(x1.y)*hi1 +\n"
"                   int(x2.x)*lo2 + int(x2.y)*hi2 + int(x3.x)*lo3 + int(x3.y)*hi3;\n"
"        isum += simd_shuffle_xor(isum, 1u);\n"
"        isum += simd_shuffle_xor(isum, 2u);\n"
"        isum += simd_shuffle_xor(isum, 4u);\n"
"        isum += simd_shuffle_xor(isum, 8u);\n"
"        half2 dm = wdm_row[g * 64];\n"
"        acc = fma(-a.xs[g], float(dm.y), fma(float(isum), float(a.xd[g]) * float(dm.x), acc));\n"
"    }\n"
"    if (kp == 0) a.out[r] = acc;\n"
"}\n"
"kernel void pm_m5_mm_i8_i4_8x32_tm64(constant PmM5I8I4TmArgs &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors; (void)tid;\n"
"    if ((int64_t)tgid >= a.items) return;\n"
"    const int rows = (int)a.rows, cols = (int)a.cols, n_tok = (int)a.n_tok;\n"
"    const int rt64 = int(tgid >> 1u), half_r = int(tgid & 1u), r0 = rt64 * 64 + half_r * 32;\n"
"    if (r0 >= rows) return;\n"
"    const int n_grp = cols >> 7;\n"
"    constexpr auto d0 = matmul2d_descriptor(8, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);\n"
"    constexpr auto da = matmul2d_descriptor(8, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
"    matmul2d<d0, execution_simdgroups<2>> op0;\n"
"    matmul2d<da, execution_simdgroups<2>> opa;\n"
"    using TX = tensor<device int8_t, extents<int32_t, 32, 8>, tensor_inline>;\n"
"    using TW = tensor<device int4b_format, extents<int32_t, 32, 32>, tensor_inline>;\n"
"    auto fsum = op0.template get_destination_cooperative_tensor<TX, TW, float>();\n"
"    #pragma clang loop unroll(full)\n"
"    for (uint16_t i = 0; i < 4; ++i) fsum[i] = 0.0f;\n"
"    int dr0 = fsum.get_multidimensional_index(uint16_t(0))[0];\n"
"    int dt0 = fsum.get_multidimensional_index(uint16_t(0))[1];\n"
"    int dtc = min(dt0, n_tok - 1);\n"
"    const device int8_t *xq = (const device int8_t *)a.xq;\n"
"    const device uchar  *wq_tile = a.wq + (int64_t)rt64 * n_grp * 4096 + half_r * 512;\n"
"    const device half2  *wdm_tile = a.wdm + (int64_t)rt64 * n_grp * 64 + half_r * 32 + dr0;\n"
"    const device half   *xd0 = a.xd + (int64_t)dtc * n_grp;\n"
"    const device float  *xs0 = a.xs + (int64_t)dtc * n_grp;\n"
"    for (int g = 0; g < n_grp; ++g) {\n"
"        auto ct = op0.template get_destination_cooperative_tensor<TX, TW, int32_t>();\n"
"        const device int8_t *xb = xq + g * 128;\n"
"        const device uchar  *wb = wq_tile + g * 4096;\n"
"        TX X0((device int8_t *)xb,        extents<int32_t, 32, 8>(),  array<int32_t, 2>({1, cols}));\n"
"        TW W0((device uchar *)wb,         extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 32}));\n"
"        TX X1((device int8_t *)(xb + 32), extents<int32_t, 32, 8>(),  array<int32_t, 2>({1, cols}));\n"
"        TW W1((device uchar *)(wb + 1024),extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 32}));\n"
"        TX X2((device int8_t *)(xb + 64), extents<int32_t, 32, 8>(),  array<int32_t, 2>({1, cols}));\n"
"        TW W2((device uchar *)(wb + 2048),extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 32}));\n"
"        TX X3((device int8_t *)(xb + 96), extents<int32_t, 32, 8>(),  array<int32_t, 2>({1, cols}));\n"
"        TW W3((device uchar *)(wb + 3072),extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 32}));\n"
"        op0.run(X0, W0, ct); opa.run(X1, W1, ct); opa.run(X2, W2, ct); opa.run(X3, W3, ct);\n"
"        const device half2 *mp = wdm_tile + g * 64;\n"
"        float dx = float(xd0[g]), xsv = xs0[g];\n"
"        fsum[0] = fma(-xsv, float(mp[0].y), fma(float(ct[0]), dx * float(mp[0].x), fsum[0]));\n"
"        fsum[1] = fma(-xsv, float(mp[1].y), fma(float(ct[1]), dx * float(mp[1].x), fsum[1]));\n"
"        fsum[2] = fma(-xsv, float(mp[2].y), fma(float(ct[2]), dx * float(mp[2].x), fsum[2]));\n"
"        fsum[3] = fma(-xsv, float(mp[3].y), fma(float(ct[3]), dx * float(mp[3].x), fsum[3]));\n"
"    }\n"
"    if (n_tok == 8) {\n"
"        tensor<device float, extents<int32_t, 32, 8>, tensor_inline> tC(a.out + r0, extents<int32_t, 32, 8>(), array<int32_t, 2>({1, rows}));\n"
"        fsum.store(tC);\n"
"    } else if (dt0 < n_tok) {\n"
"        device float *dp = a.out + (int64_t)dt0 * rows + r0 + dr0;\n"
"        dp[0] = fsum[0]; dp[1] = fsum[1]; dp[2] = fsum[2]; dp[3] = fsum[3];\n"
"    }\n"
"}\n"
"kernel void pm_m5_mm_i8_i4_16x32_tm64(constant PmM5I8I4TmArgs &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors; (void)tid;\n"
"    if ((int64_t)tgid >= a.items) return;\n"
"    const int rows = (int)a.rows, cols = (int)a.cols, n_tok = (int)a.n_tok;\n"
"    const int rt64 = int(tgid >> 1u), half_r = int(tgid & 1u), r0 = rt64 * 64 + half_r * 32;\n"
"    if (r0 >= rows) return;\n"
"    const int n_grp = cols >> 7;\n"
"    constexpr auto d0 = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);\n"
"    constexpr auto da = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
"    matmul2d<d0, execution_simdgroups<2>> op0;\n"
"    matmul2d<da, execution_simdgroups<2>> opa;\n"
"    using TX = tensor<device int8_t, extents<int32_t, 32, 16>, tensor_inline>;\n"
"    using TW = tensor<device int4b_format, extents<int32_t, 32, 32>, tensor_inline>;\n"
"    auto fsum = op0.template get_destination_cooperative_tensor<TX, TW, float>();\n"
"    #pragma clang loop unroll(full)\n"
"    for (uint16_t i = 0; i < 8; ++i) fsum[i] = 0.0f;\n"
"    int dr0 = fsum.get_multidimensional_index(uint16_t(0))[0];\n"
"    int dt0 = fsum.get_multidimensional_index(uint16_t(0))[1];\n"
"    int dt1 = fsum.get_multidimensional_index(uint16_t(4))[1];\n"
"    int dtc0 = min(dt0, n_tok - 1), dtc1 = min(dt1, n_tok - 1);\n"
"    const device int8_t *xq = (const device int8_t *)a.xq;\n"
"    const device uchar  *wq_tile = a.wq + (int64_t)rt64 * n_grp * 4096 + half_r * 512;\n"
"    const device half2  *wdm_tile = a.wdm + (int64_t)rt64 * n_grp * 64 + half_r * 32 + dr0;\n"
"    const device half   *xd0 = a.xd + (int64_t)dtc0 * n_grp, *xd1 = a.xd + (int64_t)dtc1 * n_grp;\n"
"    const device float  *xs0 = a.xs + (int64_t)dtc0 * n_grp, *xs1 = a.xs + (int64_t)dtc1 * n_grp;\n"
"        for (int g = 0; g < n_grp; ++g) {\n"
"            auto ct = op0.template get_destination_cooperative_tensor<TX, TW, int32_t>();\n"
"            const device int8_t *xb = xq + g * 128;\n"
"            const device uchar  *wb = wq_tile + g * 4096;\n"
"            TX X0((device int8_t *)xb,        extents<int32_t, 32, 16>(), array<int32_t, 2>({1, cols}));\n"
"            TW W0((device uchar *)wb,         extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 32}));\n"
"            TX X1((device int8_t *)(xb + 32), extents<int32_t, 32, 16>(), array<int32_t, 2>({1, cols}));\n"
"            TW W1((device uchar *)(wb + 1024),extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 32}));\n"
"            TX X2((device int8_t *)(xb + 64), extents<int32_t, 32, 16>(), array<int32_t, 2>({1, cols}));\n"
"            TW W2((device uchar *)(wb + 2048),extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 32}));\n"
"            TX X3((device int8_t *)(xb + 96), extents<int32_t, 32, 16>(), array<int32_t, 2>({1, cols}));\n"
"            TW W3((device uchar *)(wb + 3072),extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 32}));\n"
"            op0.run(X0, W0, ct); opa.run(X1, W1, ct); opa.run(X2, W2, ct); opa.run(X3, W3, ct);\n"
"            const device half2 *mp = wdm_tile + g * 64;\n"
"            float dw0 = float(mp[0].x), dw1 = float(mp[1].x), dw2 = float(mp[2].x), dw3 = float(mp[3].x);\n"
"            float wm0 = float(mp[0].y), wm1 = float(mp[1].y), wm2 = float(mp[2].y), wm3 = float(mp[3].y);\n"
"            float dxa = float(xd0[g]), xsa = xs0[g], dxb = float(xd1[g]), xsb = xs1[g];\n"
"            fsum[0] = fma(-xsa, wm0, fma(float(ct[0]), dxa * dw0, fsum[0]));\n"
"            fsum[1] = fma(-xsa, wm1, fma(float(ct[1]), dxa * dw1, fsum[1]));\n"
"            fsum[2] = fma(-xsa, wm2, fma(float(ct[2]), dxa * dw2, fsum[2]));\n"
"            fsum[3] = fma(-xsa, wm3, fma(float(ct[3]), dxa * dw3, fsum[3]));\n"
"            fsum[4] = fma(-xsb, wm0, fma(float(ct[4]), dxb * dw0, fsum[4]));\n"
"            fsum[5] = fma(-xsb, wm1, fma(float(ct[5]), dxb * dw1, fsum[5]));\n"
"            fsum[6] = fma(-xsb, wm2, fma(float(ct[6]), dxb * dw2, fsum[6]));\n"
"            fsum[7] = fma(-xsb, wm3, fma(float(ct[7]), dxb * dw3, fsum[7]));\n"
"        }\n"
"    if (n_tok == 16) {\n"
"        tensor<device float, extents<int32_t, 32, 16>, tensor_inline> tC(a.out + r0, extents<int32_t, 32, 16>(), array<int32_t, 2>({1, rows}));\n"
"        fsum.store(tC);\n"
"    } else {\n"
"        if (dt0 < n_tok) { device float *d0p = a.out + (int64_t)dt0 * rows + r0 + dr0; d0p[0]=fsum[0]; d0p[1]=fsum[1]; d0p[2]=fsum[2]; d0p[3]=fsum[3]; }\n"
"        if (dt1 < n_tok) { device float *d1p = a.out + (int64_t)dt1 * rows + r0 + dr0; d1p[0]=fsum[4]; d1p[1]=fsum[5]; d1p[2]=fsum[6]; d1p[3]=fsum[7]; }\n"
"    }\n"
"}\n"
"kernel void pm_m5_mm_i8_i4_16x64_tm64(constant PmM5I8I4TmArgs &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors; (void)tid;\n"
"    if ((int64_t)tgid >= a.items) return;\n"
"    const int rows = (int)a.rows, cols = (int)a.cols, n_tok = (int)a.n_tok;\n"
"    const int rt64 = int(tgid), r0 = rt64 * 64;\n"
"    if (r0 >= rows) return;\n"
"    const int n_grp = cols >> 7;\n"
"    constexpr auto d0 = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);\n"
"    constexpr auto da = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
"    matmul2d<d0, execution_simdgroups<4>> op0;\n"
"    matmul2d<da, execution_simdgroups<4>> opa;\n"
"    using TX = tensor<device int8_t, extents<int32_t, 32, 16>, tensor_inline>;\n"
"    using TW = tensor<device int4b_format, extents<int32_t, 32, 64>, tensor_inline>;\n"
"    auto fsum = op0.template get_destination_cooperative_tensor<TX, TW, float>();\n"
"    #pragma clang loop unroll(full)\n"
"    for (uint16_t i = 0; i < 8; ++i) fsum[i] = 0.0f;\n"
"    int dr0 = fsum.get_multidimensional_index(uint16_t(0))[0];\n"
"    int dt0 = fsum.get_multidimensional_index(uint16_t(0))[1];\n"
"    int dt1 = fsum.get_multidimensional_index(uint16_t(4))[1];\n"
"    int dtc0 = min(dt0, n_tok - 1), dtc1 = min(dt1, n_tok - 1);\n"
"    const device int8_t *xq = (const device int8_t *)a.xq;\n"
"    const device uchar  *wq_tile = a.wq + (int64_t)rt64 * n_grp * 4096;\n"
"    const device half2  *wdm_tile = a.wdm + (int64_t)rt64 * n_grp * 64 + dr0;\n"
"    const device half   *xd0 = a.xd + (int64_t)dtc0 * n_grp, *xd1 = a.xd + (int64_t)dtc1 * n_grp;\n"
"    const device float  *xs0 = a.xs + (int64_t)dtc0 * n_grp, *xs1 = a.xs + (int64_t)dtc1 * n_grp;\n"
"    for (int g = 0; g < n_grp; ++g) {\n"
"        auto ct = op0.template get_destination_cooperative_tensor<TX, TW, int32_t>();\n"
"        const device int8_t *xb = xq + g * 128;\n"
"        const device uchar  *wb = wq_tile + g * 4096;\n"
"        TX X0((device int8_t *)xb,        extents<int32_t, 32, 16>(), array<int32_t, 2>({1, cols}));\n"
"        TW W0((device uchar *)wb,         extents<int32_t, 32, 64>(), array<int32_t, 2>({1, 32}));\n"
"        TX X1((device int8_t *)(xb + 32), extents<int32_t, 32, 16>(), array<int32_t, 2>({1, cols}));\n"
"        TW W1((device uchar *)(wb + 1024),extents<int32_t, 32, 64>(), array<int32_t, 2>({1, 32}));\n"
"        TX X2((device int8_t *)(xb + 64), extents<int32_t, 32, 16>(), array<int32_t, 2>({1, cols}));\n"
"        TW W2((device uchar *)(wb + 2048),extents<int32_t, 32, 64>(), array<int32_t, 2>({1, 32}));\n"
"        TX X3((device int8_t *)(xb + 96), extents<int32_t, 32, 16>(), array<int32_t, 2>({1, cols}));\n"
"        TW W3((device uchar *)(wb + 3072),extents<int32_t, 32, 64>(), array<int32_t, 2>({1, 32}));\n"
"        op0.run(X0, W0, ct); opa.run(X1, W1, ct); opa.run(X2, W2, ct); opa.run(X3, W3, ct);\n"
"        const device half2 *mp = wdm_tile + g * 64;\n"
"        float dw0 = float(mp[0].x), dw1 = float(mp[1].x), dw2 = float(mp[2].x), dw3 = float(mp[3].x);\n"
"        float wm0 = float(mp[0].y), wm1 = float(mp[1].y), wm2 = float(mp[2].y), wm3 = float(mp[3].y);\n"
"        float dxa = float(xd0[g]), xsa = xs0[g], dxb = float(xd1[g]), xsb = xs1[g];\n"
"        fsum[0] = fma(-xsa, wm0, fma(float(ct[0]), dxa * dw0, fsum[0]));\n"
"        fsum[1] = fma(-xsa, wm1, fma(float(ct[1]), dxa * dw1, fsum[1]));\n"
"        fsum[2] = fma(-xsa, wm2, fma(float(ct[2]), dxa * dw2, fsum[2]));\n"
"        fsum[3] = fma(-xsa, wm3, fma(float(ct[3]), dxa * dw3, fsum[3]));\n"
"        fsum[4] = fma(-xsb, wm0, fma(float(ct[4]), dxb * dw0, fsum[4]));\n"
"        fsum[5] = fma(-xsb, wm1, fma(float(ct[5]), dxb * dw1, fsum[5]));\n"
"        fsum[6] = fma(-xsb, wm2, fma(float(ct[6]), dxb * dw2, fsum[6]));\n"
"        fsum[7] = fma(-xsb, wm3, fma(float(ct[7]), dxb * dw3, fsum[7]));\n"
"    }\n"
"    if (n_tok == 16) {\n"
"        tensor<device float, extents<int32_t, 64, 16>, tensor_inline> tC(a.out + r0, extents<int32_t, 64, 16>(), array<int32_t, 2>({1, rows}));\n"
"        fsum.store(tC);\n"
"    } else {\n"
"        if (dt0 < n_tok) { device float *d0p = a.out + (int64_t)dt0 * rows + r0 + dr0; d0p[0]=fsum[0]; d0p[1]=fsum[1]; d0p[2]=fsum[2]; d0p[3]=fsum[3]; }\n"
"        if (dt1 < n_tok) { device float *d1p = a.out + (int64_t)dt1 * rows + r0 + dr0; d1p[0]=fsum[4]; d1p[1]=fsum[5]; d1p[2]=fsum[6]; d1p[3]=fsum[7]; }\n"
"    }\n"
"}\n"
"template <int SUB_M>\n"
"static inline void pm_m5_mm_i8_i4_pf_tm64_impl(constant PmM5I8I4TmArgs &a, uint tgid) {\n"
"    const int rows = (int)a.rows, cols = (int)a.cols, n_tok = (int)a.n_tok;\n"
"    const int t_tiles = (n_tok + SUB_M - 1) / SUB_M;\n"
"    const int rt = int(tgid / (uint)t_tiles), r0 = rt * 64;\n"
"    const int t0 = int(tgid % (uint)t_tiles) * SUB_M;\n"
"    if (t0 >= n_tok || r0 >= rows) return;\n"
"    const int nt = min(SUB_M, n_tok - t0), n_grp = cols >> 7;\n"
"    constexpr int NB = SUB_M >> 3;\n"
"    constexpr auto d0 = matmul2d_descriptor(SUB_M, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);\n"
"    constexpr auto da = matmul2d_descriptor(SUB_M, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
"    matmul2d<d0, execution_simdgroups<4>> op0;\n"
"    matmul2d<da, execution_simdgroups<4>> opa;\n"
"    using TX = tensor<device int8_t, extents<int32_t, 32, SUB_M>, tensor_inline>;\n"
"    using TW = tensor<device int4b_format, extents<int32_t, 32, 64>, tensor_inline>;\n"
"    auto fsum = op0.template get_destination_cooperative_tensor<TX, TW, float>();\n"
"    #pragma clang loop unroll(full)\n"
"    for (uint16_t i = 0; i < uint16_t(NB * 4); ++i) fsum[i] = 0.0f;\n"
"    int rb[NB], tb[NB], dtc[NB];\n"
"    #pragma clang loop unroll(full)\n"
"    for (int b = 0; b < NB; ++b) {\n"
"        auto ix = fsum.get_multidimensional_index(uint16_t(b * 4));\n"
"        rb[b] = ix[0]; tb[b] = ix[1]; dtc[b] = min(ix[1], nt - 1);\n"
"    }\n"
"    const device uchar *wq_tile = a.wq + (int64_t)rt * n_grp * 4096;\n"
"    const device half2 *wdm_base = a.wdm + (int64_t)rt * n_grp * 64;\n"
"    for (int g = 0; g < n_grp; ++g) {\n"
"        auto ct = op0.template get_destination_cooperative_tensor<TX, TW, int32_t>();\n"
"        const device int8_t *xb = (const device int8_t *)(a.xq + (int64_t)t0 * cols + g * 128);\n"
"        const device uchar  *wb = wq_tile + g * 4096;\n"
"        TX X0((device int8_t *)xb,        extents<int32_t, 32, SUB_M>(), array<int32_t, 2>({1, cols}));\n"
"        TW W0((device uchar *)wb,         extents<int32_t, 32, 64>(),    array<int32_t, 2>({1, 32}));\n"
"        TX X1((device int8_t *)(xb + 32), extents<int32_t, 32, SUB_M>(), array<int32_t, 2>({1, cols}));\n"
"        TW W1((device uchar *)(wb + 1024),extents<int32_t, 32, 64>(),    array<int32_t, 2>({1, 32}));\n"
"        TX X2((device int8_t *)(xb + 64), extents<int32_t, 32, SUB_M>(), array<int32_t, 2>({1, cols}));\n"
"        TW W2((device uchar *)(wb + 2048),extents<int32_t, 32, 64>(),    array<int32_t, 2>({1, 32}));\n"
"        TX X3((device int8_t *)(xb + 96), extents<int32_t, 32, SUB_M>(), array<int32_t, 2>({1, cols}));\n"
"        TW W3((device uchar *)(wb + 3072),extents<int32_t, 32, 64>(),    array<int32_t, 2>({1, 32}));\n"
"        op0.run(X0, W0, ct); opa.run(X1, W1, ct); opa.run(X2, W2, ct); opa.run(X3, W3, ct);\n"
"        const device half2 *mp_g = wdm_base + g * 64;\n"
"        #pragma clang loop unroll(full)\n"
"        for (int b = 0; b < NB; ++b) {\n"
"            const device half2 *mp = mp_g + rb[b];\n"
"            int64_t xo = (int64_t)(t0 + dtc[b]) * n_grp + g;\n"
"            float dx = float(a.xd[xo]), xsv = a.xs[xo];\n"
"            fsum[b*4+0] = fma(-xsv, float(mp[0].y), fma(float(ct[b*4+0]), dx * float(mp[0].x), fsum[b*4+0]));\n"
"            fsum[b*4+1] = fma(-xsv, float(mp[1].y), fma(float(ct[b*4+1]), dx * float(mp[1].x), fsum[b*4+1]));\n"
"            fsum[b*4+2] = fma(-xsv, float(mp[2].y), fma(float(ct[b*4+2]), dx * float(mp[2].x), fsum[b*4+2]));\n"
"            fsum[b*4+3] = fma(-xsv, float(mp[3].y), fma(float(ct[b*4+3]), dx * float(mp[3].x), fsum[b*4+3]));\n"
"        }\n"
"    }\n"
"    if (nt == SUB_M) {\n"
"        tensor<device float, extents<int32_t, 64, SUB_M>, tensor_inline> tC(a.out + (int64_t)t0 * rows + r0, extents<int32_t, 64, SUB_M>(), array<int32_t, 2>({1, rows}));\n"
"        fsum.store(tC);\n"
"    } else {\n"
"        #pragma clang loop unroll(full)\n"
"        for (int b = 0; b < NB; ++b) {\n"
"            if (tb[b] < nt) {\n"
"                device float *dp = a.out + (int64_t)(t0 + tb[b]) * rows + r0 + rb[b];\n"
"                dp[0] = fsum[b*4+0]; dp[1] = fsum[b*4+1]; dp[2] = fsum[b*4+2]; dp[3] = fsum[b*4+3];\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"kernel void pm_m5_mm_i8_i4_32x64_tm64(constant PmM5I8I4TmArgs &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors; (void)tid;\n"
"    if ((int64_t)tgid < a.items) pm_m5_mm_i8_i4_pf_tm64_impl<32>(a, tgid);\n"
"}\n"
"kernel void pm_m5_mm_i8_i4_64x64_tm64(constant PmM5I8I4TmArgs &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors; (void)tid;\n"
"    if ((int64_t)tgid < a.items) pm_m5_mm_i8_i4_pf_tm64_impl<64>(a, tgid);\n"
"}\n"
"struct PmM5CvtBf16Args {\n"
"    int64_t items;\n"
"    int64_t count4;\n"
"    device const float4 *src; int64_t src_cnt;\n"
"    device bfloat       *dst; int64_t dst_cnt;\n"
"};\n"
"kernel void pm_m5_cvt_f32_bf16(constant PmM5CvtBf16Args &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    int64_t idx = (int64_t)tgid * 128 + (int64_t)tid;\n"
"    if (idx < a.count4) {\n"
"        float4 v = a.src[idx];\n"
"        device bfloat *d = a.dst + idx * 4;\n"
"        d[0] = bfloat(v.x); d[1] = bfloat(v.y); d[2] = bfloat(v.z); d[3] = bfloat(v.w);\n"
"    }\n"
"}\n"
"struct PmM5Bf16TmArgs {\n"
"    int64_t items;\n"
"    int64_t rows;\n"
"    int64_t cols;\n"
"    int64_t n_tok;\n"
"    device const bfloat *w;   int64_t w_cnt;\n"
"    device const bfloat *xb;  int64_t xb_cnt;\n"
"    device float        *out; int64_t out_cnt;\n"
"};\n"
"kernel void pm_m5_mm_bf16_16x32_tm32(constant PmM5Bf16TmArgs &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors; (void)tid;\n"
"    if ((int64_t)tgid >= a.items) return;\n"
"    const int rows = (int)a.rows, cols = (int)a.cols, n_tok = (int)a.n_tok;\n"
"    const int r_tiles = rows >> 5;\n"
"    const int t0 = int(tgid / (uint)r_tiles) * 16, rt32 = int(tgid % (uint)r_tiles), r0 = rt32 * 32;\n"
"    if (t0 >= n_tok || r0 >= rows) return;\n"
"    const int nt = min(16, n_tok - t0), k_tiles = cols >> 5;\n"
"    constexpr auto d0 = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);\n"
"    constexpr auto da = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
"    matmul2d<d0, execution_simdgroups<2>> op0;\n"
"    matmul2d<da, execution_simdgroups<2>> opa;\n"
"    using TX = tensor<device bfloat, extents<int32_t, 32, 16>, tensor_inline>;\n"
"    using TW = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>;\n"
"    auto cT = op0.template get_destination_cooperative_tensor<TX, TW, float>();\n"
"    const device bfloat *x_base = a.xb + (int64_t)t0 * cols;\n"
"    const device bfloat *w_tile = a.w + (int64_t)rt32 * k_tiles * 1024;\n"
"    { TX X0((device bfloat *)x_base, extents<int32_t, 32, 16>(), array<int32_t, 2>({1, cols}));\n"
"      TW W0((device bfloat *)w_tile, extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 32}));\n"
"      op0.run(X0, W0, cT); }\n"
"    for (int s = 1; s < k_tiles; ++s) {\n"
"        TX Xs((device bfloat *)(x_base + s * 32), extents<int32_t, 32, 16>(), array<int32_t, 2>({1, cols}));\n"
"        TW Ws((device bfloat *)(w_tile + s * 1024), extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 32}));\n"
"        opa.run(Xs, Ws, cT);\n"
"    }\n"
"    if (nt == 16) {\n"
"        tensor<device float, extents<int32_t, 32, 16>, tensor_inline> tC(a.out + (int64_t)t0 * rows + r0, extents<int32_t, 32, 16>(), array<int32_t, 2>({1, rows}));\n"
"        cT.store(tC);\n"
"    } else {\n"
"        int dr0 = cT.get_multidimensional_index(uint16_t(0))[0];\n"
"        int dt0 = cT.get_multidimensional_index(uint16_t(0))[1];\n"
"        int dt1 = cT.get_multidimensional_index(uint16_t(4))[1];\n"
"        if (dt0 < nt) { device float *d0p = a.out + (int64_t)(t0 + dt0) * rows + r0 + dr0; d0p[0]=cT[0]; d0p[1]=cT[1]; d0p[2]=cT[2]; d0p[3]=cT[3]; }\n"
"        if (dt1 < nt) { device float *d1p = a.out + (int64_t)(t0 + dt1) * rows + r0 + dr0; d1p[0]=cT[4]; d1p[1]=cT[5]; d1p[2]=cT[6]; d1p[3]=cT[7]; }\n"
"    }\n"
"}\n"
"static inline float4 pm_m5_sig4(float4 x) {\n"
"    return select(exp(x) / (1.0f + exp(x)), 1.0f / (1.0f + exp(-x)), x >= 0.0f);\n"
"}\n"
"static inline int4 pm_m5_round_s8_4(float4 z) {\n"
"    return clamp(int4(select(z - 0.5f, z + 0.5f, z >= 0.0f)), -127, 127);\n"
"}\n"
"static inline float pm_m5_amax16(float4 a, float4 b, float4 c, float4 d) {\n"
"    float4 m = fmax(fmax(fabs(a), fabs(b)), fmax(fabs(c), fabs(d)));\n"
"    return fmax(fmax(m.x, m.y), fmax(m.z, m.w));\n"
"}\n"
"struct PmM5AttnTrunkArgs {\n"
"    int64_t items;\n"
"    int64_t n_tok, n_splits, qkv_stride, gate_off, pos0, is_swa, swa_win, kv_cap, emit_i8;\n"
"    device const half  *q_f16;    int64_t q_cnt;\n"
"    device const half  *k_cache;  int64_t k_cnt;\n"
"    device const half  *v_cache;  int64_t v_cnt;\n"
"    device const float *gate_in;  int64_t gate_cnt;\n"
"    device float       *part_out; int64_t po_cnt;\n"
"    device float       *part_ml;  int64_t pm_cnt;\n"
"    device float       *out_f32;  int64_t out_cnt;\n"
"    device char        *x_qs;     int64_t xq_cnt;\n"
"    device ushort      *x_ds;     int64_t xd_cnt;\n"
"    device float       *x_sum;    int64_t xs_cnt;\n"
"};\n"
"kernel void pm_m5_attn_trunk_fa2(constant PmM5AttnTrunkArgs &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    if ((int64_t)tgid >= a.items) return;\n"
"    const int n_tok = (int)a.n_tok, n_splits = (int)a.n_splits, pos0 = (int)a.pos0;\n"
"    const int is_swa = (int)a.is_swa, swa_win = (int)a.swa_win, kv_cap = (int)a.kv_cap;\n"
"    const int kv_splits = 2 * n_splits;\n"
"    const int pair = int(tgid) / kv_splits, rem = int(tgid) - pair * kv_splits;\n"
"    const int kv_h = rem / n_splits, sp = rem - kv_h * n_splits;\n"
"    const int tq0 = pair * 2;\n"
"    if (tq0 >= n_tok) return;\n"
"    const int has_t1 = (tq0 + 1 < n_tok) ? 1 : 0;\n"
"    const int m_rows = has_t1 ? 32 : 16;\n"
"    const int pos_q0 = pos0 + tq0, pos_q1 = pos_q0 + has_t1;\n"
"    const int kp_lo0 = (is_swa != 0 && pos_q0 >= swa_win) ? (pos_q0 - swa_win + 1) : 0;\n"
"    const int kp_lo1 = (is_swa != 0 && pos_q1 >= swa_win) ? (pos_q1 - swa_win + 1) : 0;\n"
"    const int kt_first = kp_lo0 >> 5, kt_end = (pos_q1 >> 5) + 1;\n"
"    const int n_kt = kt_end - kt_first, kt_per = (n_kt + n_splits - 1) / n_splits;\n"
"    const int kt_lo = kt_first + sp * kt_per, kt_hi = min(kt_lo + kt_per, kt_end);\n"
"    threadgroup half  q_tg[32 * 128];\n"
"    threadgroup half  p_tg[32 * 32];\n"
"    threadgroup float row_max_p[64], row_sum_p[64], m_row[32], l_row[32], al_row[32];\n"
"    const device half4 *q_src = (const device half4 *)(a.q_f16 + ((int64_t)(kv_h * n_tok + tq0) * 16) * 128);\n"
"    threadgroup half4 *q_dst = (threadgroup half4 *)q_tg;\n"
"    for (uint u = tid; u < 1024u; u += 128u) q_dst[u] = (has_t1 != 0 || u < 512u) ? q_src[u] : half4(0.0h);\n"
"    if (tid < 32u) { m_row[tid] = -3.0e38f; l_row[tid] = 0.0f; al_row[tid] = 0.0f; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    constexpr auto d_qk0 = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);\n"
"    constexpr auto d_qka = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
"    constexpr auto d_pv  = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
"    matmul2d<d_qk0, execution_simdgroups<4>> qk0;\n"
"    matmul2d<d_qka, execution_simdgroups<4>> qka;\n"
"    matmul2d<d_pv,  execution_simdgroups<4>> pv;\n"
"    using TQ = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;\n"
"    using TK = tensor<device half, extents<int32_t, 32, 32>, tensor_inline>;\n"
"    using TP = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;\n"
"    using TV = tensor<device half, extents<int32_t, 64, 32>, tensor_inline>;\n"
"    auto cO0 = pv.template get_destination_cooperative_tensor<TP, TV, float>();\n"
"    auto cO1 = pv.template get_destination_cooperative_tensor<TP, TV, float>();\n"
"    #pragma clang loop unroll(full)\n"
"    for (uint16_t i = 0; i < 16; ++i) { cO0[i] = 0.0f; cO1[i] = 0.0f; }\n"
"    TQ Q0(q_tg + 0,  extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 128}));\n"
"    TQ Q1(q_tg + 32, extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 128}));\n"
"    TQ Q2(q_tg + 64, extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 128}));\n"
"    TQ Q3(q_tg + 96, extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 128}));\n"
"    TP P0(p_tg,      extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 32}));\n"
"    const uint sg = tid >> 5u, lane = tid & 31u;\n"
"    const int r0 = cO0.get_multidimensional_index(uint16_t(0))[1];\n"
"    const int r1 = cO0.get_multidimensional_index(uint16_t(4))[1];\n"
"    const int c0_b = cO0.get_multidimensional_index(uint16_t(0))[0];\n"
"    const int pq0 = (r0 < 16) ? pos_q0 : pos_q1, kl0 = (r0 < 16) ? kp_lo0 : kp_lo1;\n"
"    const int pq1 = (r1 < 16) ? pos_q0 : pos_q1, kl1 = (r1 < 16) ? kp_lo0 : kp_lo1;\n"
"    for (int kt = kt_lo; kt < kt_hi; ++kt) {\n"
"        int k_base = kt * 32;\n"
"        int slot0 = (is_swa != 0) ? (k_base % kv_cap) : k_base;\n"
"        const device half *kp = a.k_cache + (int64_t)slot0 * 256 + kv_h * 128;\n"
"        auto cS = qk0.template get_destination_cooperative_tensor<TQ, TK, float>();\n"
"        TK K0((device half *)(kp + 0),  extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 256}));\n"
"        TK K1((device half *)(kp + 32), extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 256}));\n"
"        TK K2((device half *)(kp + 64), extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 256}));\n"
"        TK K3((device half *)(kp + 96), extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 256}));\n"
"        qk0.run(Q0, K0, cS); qka.run(Q1, K1, cS); qka.run(Q2, K2, cS); qka.run(Q3, K3, cS);\n"
"        float m0 = -3.0e38f, m1 = -3.0e38f;\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < 4; ++i) {\n"
"            int gk0 = k_base + cS.get_multidimensional_index(i)[0];\n"
"            float v0 = (r0 < m_rows && gk0 >= kl0 && gk0 <= pq0) ? cS[i] : -3.0e38f;\n"
"            cS[i] = v0; m0 = fmax(m0, v0);\n"
"            int gk1 = k_base + cS.get_multidimensional_index(uint16_t(i + 4u))[0];\n"
"            float v1 = (r1 < m_rows && gk1 >= kl1 && gk1 <= pq1) ? cS[i + 4] : -3.0e38f;\n"
"            cS[i + 4] = v1; m1 = fmax(m1, v1);\n"
"        }\n"
"        m0 = fmax(m0, simd_shuffle_xor(m0, 1u)); m0 = fmax(m0, simd_shuffle_xor(m0, 8u));\n"
"        m1 = fmax(m1, simd_shuffle_xor(m1, 1u)); m1 = fmax(m1, simd_shuffle_xor(m1, 8u));\n"
"        if ((lane & 9u) == 0u) { row_max_p[r0 * 2 + int(sg & 1u)] = m0; row_max_p[r1 * 2 + int(sg & 1u)] = m1; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (tid < 32u) {\n"
"            float mx = fmax(row_max_p[tid * 2], row_max_p[tid * 2 + 1]);\n"
"            float mo = m_row[tid], lo = l_row[tid];\n"
"            float mn = fmax(mx, mo);\n"
"            float al = (lo == 0.0f) ? 0.0f : ((mn > mo) ? exp(mo - mn) : 1.0f);\n"
"            m_row[tid] = mn; al_row[tid] = al;\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        float mn0 = m_row[r0], mn1 = m_row[r1], s0 = 0.0f, s1 = 0.0f;\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < 4; ++i) {\n"
"            int c0i = cS.get_multidimensional_index(i)[0];\n"
"            float w0 = (cS[i] > -1.0e37f) ? exp(cS[i] - mn0) : 0.0f;\n"
"            p_tg[r0 * 32 + c0i] = half(w0); s0 += w0;\n"
"            int c1i = cS.get_multidimensional_index(uint16_t(i + 4u))[0];\n"
"            float w1 = (cS[i + 4] > -1.0e37f) ? exp(cS[i + 4] - mn1) : 0.0f;\n"
"            p_tg[r1 * 32 + c1i] = half(w1); s1 += w1;\n"
"        }\n"
"        s0 += simd_shuffle_xor(s0, 1u); s0 += simd_shuffle_xor(s0, 8u);\n"
"        s1 += simd_shuffle_xor(s1, 1u); s1 += simd_shuffle_xor(s1, 8u);\n"
"        if ((lane & 9u) == 0u) { row_sum_p[r0 * 2 + int(sg & 1u)] = s0; row_sum_p[r1 * 2 + int(sg & 1u)] = s1; }\n"
"        if (kt > kt_lo) {\n"
"            float al0 = al_row[r0], al1 = al_row[r1];\n"
"            if (al0 != 1.0f) { for (uint16_t c=0; c<4; ++c) { cO0[c]*=al0; cO0[8+c]*=al0; cO1[c]*=al0; cO1[8+c]*=al0; } }\n"
"            if (al1 != 1.0f) { for (uint16_t c=0; c<4; ++c) { cO0[4+c]*=al1; cO0[12+c]*=al1; cO1[4+c]*=al1; cO1[12+c]*=al1; } }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (tid < 32u) l_row[tid] = l_row[tid] * al_row[tid] + row_sum_p[tid * 2] + row_sum_p[tid * 2 + 1];\n"
"        const device half *vp = a.v_cache + (int64_t)slot0 * 256 + kv_h * 128;\n"
"        TV V0((device half *)(vp + 0),  extents<int32_t, 64, 32>(), array<int32_t, 2>({1, 256}));\n"
"        TV V1((device half *)(vp + 64), extents<int32_t, 64, 32>(), array<int32_t, 2>({1, 256}));\n"
"        pv.run(P0, V0, cO0); pv.run(P0, V1, cO1);\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (n_splits > 1) {\n"
"        if (r0 < m_rows) {\n"
"            int tq = tq0 + (r0 >> 4), hq = kv_h * 16 + (r0 & 15), hi = tq * 32 + hq;\n"
"            device float *po = a.part_out + ((int64_t)hi * n_splits + sp) * 128;\n"
"            float z = (kt_lo < kt_hi) ? 1.0f : 0.0f;\n"
"            *(device float4 *)(po + c0_b)      = float4(cO0[0], cO0[1], cO0[2], cO0[3]) * z;\n"
"            *(device float4 *)(po + 32 + c0_b) = float4(cO0[8], cO0[9], cO0[10], cO0[11]) * z;\n"
"            *(device float4 *)(po + 64 + c0_b) = float4(cO1[0], cO1[1], cO1[2], cO1[3]) * z;\n"
"            *(device float4 *)(po + 96 + c0_b) = float4(cO1[8], cO1[9], cO1[10], cO1[11]) * z;\n"
"        }\n"
"        if (r1 < m_rows) {\n"
"            int tq = tq0 + (r1 >> 4), hq = kv_h * 16 + (r1 & 15), hi = tq * 32 + hq;\n"
"            device float *po = a.part_out + ((int64_t)hi * n_splits + sp) * 128;\n"
"            float z = (kt_lo < kt_hi) ? 1.0f : 0.0f;\n"
"            *(device float4 *)(po + c0_b)      = float4(cO0[4], cO0[5], cO0[6], cO0[7]) * z;\n"
"            *(device float4 *)(po + 32 + c0_b) = float4(cO0[12], cO0[13], cO0[14], cO0[15]) * z;\n"
"            *(device float4 *)(po + 64 + c0_b) = float4(cO1[4], cO1[5], cO1[6], cO1[7]) * z;\n"
"            *(device float4 *)(po + 96 + c0_b) = float4(cO1[12], cO1[13], cO1[14], cO1[15]) * z;\n"
"        }\n"
"        if (tid < uint(m_rows)) {\n"
"            int tq = tq0 + int(tid >> 4u), hq = kv_h * 16 + int(tid & 15u), hi = tq * 32 + hq;\n"
"            int64_t mlb = ((int64_t)hi * n_splits + sp) * 2;\n"
"            a.part_ml[mlb + 0] = (kt_lo < kt_hi) ? m_row[tid] : -3.0e38f;\n"
"            a.part_ml[mlb + 1] = (kt_lo < kt_hi) ? l_row[tid] : 0.0f;\n"
"        }\n"
"        return;\n"
"    }\n"
"    const int qkv_stride = (int)a.qkv_stride, gate_off = (int)a.gate_off;\n"
"    float4 y0a = float4(0.0f), y0b = float4(0.0f), y0c = float4(0.0f), y0d = float4(0.0f);\n"
"    float4 y1a = float4(0.0f), y1b = float4(0.0f), y1c = float4(0.0f), y1d = float4(0.0f);\n"
"    int hi0 = 0, hi1 = 0;\n"
"    if (r0 < m_rows) {\n"
"        int tq = tq0 + (r0 >> 4), hq = kv_h * 16 + (r0 & 15); hi0 = tq * 32 + hq;\n"
"        float inv = (kt_lo < kt_hi && l_row[r0] > 0.0f) ? (1.0f / l_row[r0]) : 0.0f;\n"
"        const device float *gp = a.gate_in + (int64_t)tq * qkv_stride + gate_off + hq * 128;\n"
"        y0a = float4(cO0[0], cO0[1], cO0[2], cO0[3])     * inv * pm_m5_sig4(*(const device float4 *)(gp + c0_b));\n"
"        y0b = float4(cO0[8], cO0[9], cO0[10], cO0[11])   * inv * pm_m5_sig4(*(const device float4 *)(gp + 32 + c0_b));\n"
"        y0c = float4(cO1[0], cO1[1], cO1[2], cO1[3])     * inv * pm_m5_sig4(*(const device float4 *)(gp + 64 + c0_b));\n"
"        y0d = float4(cO1[8], cO1[9], cO1[10], cO1[11])   * inv * pm_m5_sig4(*(const device float4 *)(gp + 96 + c0_b));\n"
"    }\n"
"    if (r1 < m_rows) {\n"
"        int tq = tq0 + (r1 >> 4), hq = kv_h * 16 + (r1 & 15); hi1 = tq * 32 + hq;\n"
"        float inv = (kt_lo < kt_hi && l_row[r1] > 0.0f) ? (1.0f / l_row[r1]) : 0.0f;\n"
"        const device float *gp = a.gate_in + (int64_t)tq * qkv_stride + gate_off + hq * 128;\n"
"        y1a = float4(cO0[4], cO0[5], cO0[6], cO0[7])     * inv * pm_m5_sig4(*(const device float4 *)(gp + c0_b));\n"
"        y1b = float4(cO0[12], cO0[13], cO0[14], cO0[15]) * inv * pm_m5_sig4(*(const device float4 *)(gp + 32 + c0_b));\n"
"        y1c = float4(cO1[4], cO1[5], cO1[6], cO1[7])     * inv * pm_m5_sig4(*(const device float4 *)(gp + 64 + c0_b));\n"
"        y1d = float4(cO1[12], cO1[13], cO1[14], cO1[15]) * inv * pm_m5_sig4(*(const device float4 *)(gp + 96 + c0_b));\n"
"    }\n"
"    if (a.emit_i8 == 0) {\n"
"        if (r0 < m_rows) {\n"
"            device float *op = a.out_f32 + (int64_t)hi0 * 128;\n"
"            *(device float4 *)(op + c0_b) = y0a; *(device float4 *)(op + 32 + c0_b) = y0b;\n"
"            *(device float4 *)(op + 64 + c0_b) = y0c; *(device float4 *)(op + 96 + c0_b) = y0d;\n"
"        }\n"
"        if (r1 < m_rows) {\n"
"            device float *op = a.out_f32 + (int64_t)hi1 * 128;\n"
"            *(device float4 *)(op + c0_b) = y1a; *(device float4 *)(op + 32 + c0_b) = y1b;\n"
"            *(device float4 *)(op + 64 + c0_b) = y1c; *(device float4 *)(op + 96 + c0_b) = y1d;\n"
"        }\n"
"        return;\n"
"    }\n"
"    float am0 = pm_m5_amax16(y0a, y0b, y0c, y0d), am1 = pm_m5_amax16(y1a, y1b, y1c, y1d);\n"
"    am0 = fmax(am0, simd_shuffle_xor(am0, 1u)); am0 = fmax(am0, simd_shuffle_xor(am0, 8u));\n"
"    am1 = fmax(am1, simd_shuffle_xor(am1, 1u)); am1 = fmax(am1, simd_shuffle_xor(am1, 8u));\n"
"    if ((lane & 9u) == 0u) { row_max_p[r0 * 2 + int(sg & 1u)] = am0; row_max_p[r1 * 2 + int(sg & 1u)] = am1; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid < uint(m_rows)) {\n"
"        float amax = fmax(row_max_p[tid * 2], row_max_p[tid * 2 + 1]);\n"
"        half sc_h = half(amax * (1.0f / 127.0f));\n"
"        al_row[tid] = float(sc_h);\n"
"        int tq = tq0 + int(tid >> 4u), hq = kv_h * 16 + int(tid & 15u);\n"
"        a.x_ds[tq * 32 + hq] = as_type<ushort>(sc_h);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float isc0 = (r0 < m_rows && al_row[r0] > 0.0f) ? (1.0f / al_row[r0]) : 0.0f;\n"
"    float isc1 = (r1 < m_rows && al_row[r1] > 0.0f) ? (1.0f / al_row[r1]) : 0.0f;\n"
"    int4 q0a = pm_m5_round_s8_4(y0a * isc0), q0b = pm_m5_round_s8_4(y0b * isc0), q0c = pm_m5_round_s8_4(y0c * isc0), q0d = pm_m5_round_s8_4(y0d * isc0);\n"
"    int4 q1a = pm_m5_round_s8_4(y1a * isc1), q1b = pm_m5_round_s8_4(y1b * isc1), q1c = pm_m5_round_s8_4(y1c * isc1), q1d = pm_m5_round_s8_4(y1d * isc1);\n"
"    if (r0 < m_rows) {\n"
"        device char *qp = a.x_qs + (int64_t)hi0 * 128;\n"
"        *(device char4 *)(qp + c0_b) = char4(q0a); *(device char4 *)(qp + 32 + c0_b) = char4(q0b);\n"
"        *(device char4 *)(qp + 64 + c0_b) = char4(q0c); *(device char4 *)(qp + 96 + c0_b) = char4(q0d);\n"
"    }\n"
"    if (r1 < m_rows) {\n"
"        device char *qp = a.x_qs + (int64_t)hi1 * 128;\n"
"        *(device char4 *)(qp + c0_b) = char4(q1a); *(device char4 *)(qp + 32 + c0_b) = char4(q1b);\n"
"        *(device char4 *)(qp + 64 + c0_b) = char4(q1c); *(device char4 *)(qp + 96 + c0_b) = char4(q1d);\n"
"    }\n"
"    int4 s0v = q0a + q0b + q0c + q0d, s1v = q1a + q1b + q1c + q1d;\n"
"    float sq0 = float(s0v.x + s0v.y + s0v.z + s0v.w), sq1 = float(s1v.x + s1v.y + s1v.z + s1v.w);\n"
"    sq0 += simd_shuffle_xor(sq0, 1u); sq0 += simd_shuffle_xor(sq0, 8u);\n"
"    sq1 += simd_shuffle_xor(sq1, 1u); sq1 += simd_shuffle_xor(sq1, 8u);\n"
"    if ((lane & 9u) == 0u) { row_sum_p[r0 * 2 + int(sg & 1u)] = sq0; row_sum_p[r1 * 2 + int(sg & 1u)] = sq1; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid < uint(m_rows)) {\n"
"        int tq = tq0 + int(tid >> 4u), hq = kv_h * 16 + int(tid & 15u);\n"
"        a.x_sum[tq * 32 + hq] = al_row[tid] * (row_sum_p[tid * 2] + row_sum_p[tid * 2 + 1]);\n"
"    }\n"
"}\n"
"struct PmM5DFlashAttnArgs {\n"
"    int64_t items;\n"
"    int64_t n_tok, n_splits, pos0, swa_win, kv_cap, emit_i8;\n"
"    device const half *q_f16;    int64_t q_cnt;\n"
"    device const half *k_blk;    int64_t kb_cnt;\n"
"    device const half *v_blk;    int64_t vb_cnt;\n"
"    device const half *k_cache;  int64_t kc_cnt;\n"
"    device const half *v_cache;  int64_t vc_cnt;\n"
"    device float      *part_out; int64_t po_cnt;\n"
"    device float      *part_ml;  int64_t pm_cnt;\n"
"    device float      *out_f32;  int64_t out_cnt;\n"
"    device char       *x_qs;     int64_t xq_cnt;\n"
"    device ushort     *x_ds;     int64_t xd_cnt;\n"
"    device float      *x_sum;    int64_t xs_cnt;\n"
"};\n"
"kernel void pm_m5_dflash_attn_fa2(constant PmM5DFlashAttnArgs &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    if ((int64_t)tgid >= a.items) return;\n"
"    const int n_tok = (int)a.n_tok, n_splits = (int)a.n_splits, pos0 = (int)a.pos0;\n"
"    const int swa_win = (int)a.swa_win, kv_cap = (int)a.kv_cap;\n"
"    const int kv_splits = 8 * n_splits;\n"
"    const int half_idx = int(tgid) / kv_splits, rem = int(tgid) - half_idx * kv_splits;\n"
"    const int kv_h = rem / n_splits, sp = rem - kv_h * n_splits;\n"
"    const int t0 = half_idx * 8;\n"
"    if (t0 >= n_tok) return;\n"
"    const int m_toks = min(8, n_tok - t0), m_rows = m_toks * 4;\n"
"    const int kp_lo0 = (pos0 + t0 >= swa_win) ? (pos0 + t0 - swa_win + 1) : 0;\n"
"    const int kt_first = kp_lo0 >> 5, kt_end = (kp_lo0 < pos0) ? ((pos0 + 31) >> 5) : kt_first;\n"
"    const int n_kt = kt_end - kt_first, kt_per = (n_kt + n_splits - 1) / n_splits;\n"
"    const int kt_lo = kt_first + sp * kt_per, kt_hi = min(kt_lo + kt_per, kt_end);\n"
"    threadgroup half  q_tg[32 * 128];\n"
"    threadgroup half  p_tg[32 * 32];\n"
"    threadgroup float row_max_p[64], row_sum_p[64], m_row[32], l_row[32], al_row[32];\n"
"    const device half4 *q_src = (const device half4 *)(a.q_f16 + ((int64_t)(kv_h * n_tok + t0) * 4) * 128);\n"
"    threadgroup half4 *q_dst = (threadgroup half4 *)q_tg;\n"
"    for (uint u = tid; u < 1024u; u += 128u) q_dst[u] = (int(u) < m_rows * 32) ? q_src[u] : half4(0.0h);\n"
"    if (tid < 32u) { m_row[tid] = -3.0e38f; l_row[tid] = 0.0f; al_row[tid] = 0.0f; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    constexpr auto d_qk0 = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);\n"
"    constexpr auto d_qka = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
"    constexpr auto d_pv  = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
"    matmul2d<d_qk0, execution_simdgroups<4>> qk0;\n"
"    matmul2d<d_qka, execution_simdgroups<4>> qka;\n"
"    matmul2d<d_pv,  execution_simdgroups<4>> pv;\n"
"    using TQ = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;\n"
"    using TK = tensor<device half, extents<int32_t, 32, 32>, tensor_inline>;\n"
"    using TP = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>;\n"
"    using TV = tensor<device half, extents<int32_t, 64, 32>, tensor_inline>;\n"
"    auto cO0 = pv.template get_destination_cooperative_tensor<TP, TV, float>();\n"
"    auto cO1 = pv.template get_destination_cooperative_tensor<TP, TV, float>();\n"
"    #pragma clang loop unroll(full)\n"
"    for (uint16_t i = 0; i < 16; ++i) { cO0[i] = 0.0f; cO1[i] = 0.0f; }\n"
"    TQ Q0(q_tg + 0,  extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 128}));\n"
"    TQ Q1(q_tg + 32, extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 128}));\n"
"    TQ Q2(q_tg + 64, extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 128}));\n"
"    TQ Q3(q_tg + 96, extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 128}));\n"
"    TP P0(p_tg,      extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 32}));\n"
"    const uint sg = tid >> 5u, lane = tid & 31u;\n"
"    const int r0 = cO0.get_multidimensional_index(uint16_t(0))[1];\n"
"    const int r1 = cO0.get_multidimensional_index(uint16_t(4))[1];\n"
"    const int c0_b = cO0.get_multidimensional_index(uint16_t(0))[0];\n"
"    const int pq0 = pos0 + t0 + (r0 >> 2), kl0 = (pq0 >= swa_win) ? (pq0 - swa_win + 1) : 0;\n"
"    const int pq1 = pos0 + t0 + (r1 >> 2), kl1 = (pq1 >= swa_win) ? (pq1 - swa_win + 1) : 0;\n"
"    bool has_acc = false;\n"
"    for (int kt = kt_lo; kt < kt_hi; ++kt) {\n"
"        int k_base = kt * 32, slot0 = k_base % kv_cap;\n"
"        const device half *kp = a.k_cache + (int64_t)slot0 * 1024 + kv_h * 128;\n"
"        auto cS = qk0.template get_destination_cooperative_tensor<TQ, TK, float>();\n"
"        TK K0((device half *)(kp + 0),  extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 1024}));\n"
"        TK K1((device half *)(kp + 32), extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 1024}));\n"
"        TK K2((device half *)(kp + 64), extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 1024}));\n"
"        TK K3((device half *)(kp + 96), extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 1024}));\n"
"        qk0.run(Q0, K0, cS); qka.run(Q1, K1, cS); qka.run(Q2, K2, cS); qka.run(Q3, K3, cS);\n"
"        float m0 = -3.0e38f, m1 = -3.0e38f;\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < 4; ++i) {\n"
"            int gk0 = k_base + cS.get_multidimensional_index(i)[0];\n"
"            float v0 = (r0 < m_rows && gk0 >= kl0 && gk0 < pos0) ? cS[i] : -3.0e38f;\n"
"            cS[i] = v0; m0 = fmax(m0, v0);\n"
"            int gk1 = k_base + cS.get_multidimensional_index(uint16_t(i + 4u))[0];\n"
"            float v1 = (r1 < m_rows && gk1 >= kl1 && gk1 < pos0) ? cS[i + 4] : -3.0e38f;\n"
"            cS[i + 4] = v1; m1 = fmax(m1, v1);\n"
"        }\n"
"        m0 = fmax(m0, simd_shuffle_xor(m0, 1u)); m0 = fmax(m0, simd_shuffle_xor(m0, 8u));\n"
"        m1 = fmax(m1, simd_shuffle_xor(m1, 1u)); m1 = fmax(m1, simd_shuffle_xor(m1, 8u));\n"
"        if ((lane & 9u) == 0u) { row_max_p[r0 * 2 + int(sg & 1u)] = m0; row_max_p[r1 * 2 + int(sg & 1u)] = m1; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (tid < 32u) {\n"
"            float mx = fmax(row_max_p[tid * 2], row_max_p[tid * 2 + 1]);\n"
"            float mo = m_row[tid], lo = l_row[tid], mn = fmax(mx, mo);\n"
"            m_row[tid] = mn; al_row[tid] = (lo == 0.0f) ? 0.0f : ((mn > mo) ? exp(mo - mn) : 1.0f);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        float mn0 = m_row[r0], mn1 = m_row[r1], s0 = 0.0f, s1 = 0.0f;\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < 4; ++i) {\n"
"            int c0i = cS.get_multidimensional_index(i)[0];\n"
"            float w0 = (cS[i] > -1.0e37f) ? exp(cS[i] - mn0) : 0.0f;\n"
"            p_tg[r0 * 32 + c0i] = half(w0); s0 += w0;\n"
"            int c1i = cS.get_multidimensional_index(uint16_t(i + 4u))[0];\n"
"            float w1 = (cS[i + 4] > -1.0e37f) ? exp(cS[i + 4] - mn1) : 0.0f;\n"
"            p_tg[r1 * 32 + c1i] = half(w1); s1 += w1;\n"
"        }\n"
"        s0 += simd_shuffle_xor(s0, 1u); s0 += simd_shuffle_xor(s0, 8u);\n"
"        s1 += simd_shuffle_xor(s1, 1u); s1 += simd_shuffle_xor(s1, 8u);\n"
"        if ((lane & 9u) == 0u) { row_sum_p[r0 * 2 + int(sg & 1u)] = s0; row_sum_p[r1 * 2 + int(sg & 1u)] = s1; }\n"
"        if (has_acc) {\n"
"            float al0 = al_row[r0], al1 = al_row[r1];\n"
"            if (al0 != 1.0f) { for (uint16_t c=0; c<4; ++c) { cO0[c]*=al0; cO0[8+c]*=al0; cO1[c]*=al0; cO1[8+c]*=al0; } }\n"
"            if (al1 != 1.0f) { for (uint16_t c=0; c<4; ++c) { cO0[4+c]*=al1; cO0[12+c]*=al1; cO1[4+c]*=al1; cO1[12+c]*=al1; } }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (tid < 32u) l_row[tid] = l_row[tid] * al_row[tid] + row_sum_p[tid * 2] + row_sum_p[tid * 2 + 1];\n"
"        const device half *vp = a.v_cache + (int64_t)slot0 * 1024 + kv_h * 128;\n"
"        TV V0((device half *)(vp + 0),  extents<int32_t, 64, 32>(), array<int32_t, 2>({1, 1024}));\n"
"        TV V1((device half *)(vp + 64), extents<int32_t, 64, 32>(), array<int32_t, 2>({1, 1024}));\n"
"        pv.run(P0, V0, cO0); pv.run(P0, V1, cO1);\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        has_acc = true;\n"
"    }\n"
"    if (sp == n_splits - 1) {\n"
"        const device half *kp = a.k_blk + kv_h * 128;\n"
"        auto cS = qk0.template get_destination_cooperative_tensor<TQ, TK, float>();\n"
"        TK K0((device half *)(kp + 0),  extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 1024}));\n"
"        TK K1((device half *)(kp + 32), extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 1024}));\n"
"        TK K2((device half *)(kp + 64), extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 1024}));\n"
"        TK K3((device half *)(kp + 96), extents<int32_t, 32, 32>(), array<int32_t, 2>({1, 1024}));\n"
"        qk0.run(Q0, K0, cS); qka.run(Q1, K1, cS); qka.run(Q2, K2, cS); qka.run(Q3, K3, cS);\n"
"        float m0 = -3.0e38f, m1 = -3.0e38f;\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < 4; ++i) {\n"
"            int bt0 = cS.get_multidimensional_index(i)[0];\n"
"            float v0 = (r0 < m_rows && bt0 < n_tok && (pos0 + bt0) >= kl0) ? cS[i] : -3.0e38f;\n"
"            cS[i] = v0; m0 = fmax(m0, v0);\n"
"            int bt1 = cS.get_multidimensional_index(uint16_t(i + 4u))[0];\n"
"            float v1 = (r1 < m_rows && bt1 < n_tok && (pos0 + bt1) >= kl1) ? cS[i + 4] : -3.0e38f;\n"
"            cS[i + 4] = v1; m1 = fmax(m1, v1);\n"
"        }\n"
"        m0 = fmax(m0, simd_shuffle_xor(m0, 1u)); m0 = fmax(m0, simd_shuffle_xor(m0, 8u));\n"
"        m1 = fmax(m1, simd_shuffle_xor(m1, 1u)); m1 = fmax(m1, simd_shuffle_xor(m1, 8u));\n"
"        if ((lane & 9u) == 0u) { row_max_p[r0 * 2 + int(sg & 1u)] = m0; row_max_p[r1 * 2 + int(sg & 1u)] = m1; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (tid < 32u) {\n"
"            float mx = fmax(row_max_p[tid * 2], row_max_p[tid * 2 + 1]);\n"
"            float mo = m_row[tid], lo = l_row[tid], mn = fmax(mx, mo);\n"
"            m_row[tid] = mn; al_row[tid] = (lo == 0.0f) ? 0.0f : ((mn > mo) ? exp(mo - mn) : 1.0f);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        float mn0 = m_row[r0], mn1 = m_row[r1], s0 = 0.0f, s1 = 0.0f;\n"
"        #pragma clang loop unroll(full)\n"
"        for (uint16_t i = 0; i < 4; ++i) {\n"
"            int c0i = cS.get_multidimensional_index(i)[0];\n"
"            float w0 = (cS[i] > -1.0e37f) ? exp(cS[i] - mn0) : 0.0f;\n"
"            p_tg[r0 * 32 + c0i] = half(w0); s0 += w0;\n"
"            int c1i = cS.get_multidimensional_index(uint16_t(i + 4u))[0];\n"
"            float w1 = (cS[i + 4] > -1.0e37f) ? exp(cS[i + 4] - mn1) : 0.0f;\n"
"            p_tg[r1 * 32 + c1i] = half(w1); s1 += w1;\n"
"        }\n"
"        s0 += simd_shuffle_xor(s0, 1u); s0 += simd_shuffle_xor(s0, 8u);\n"
"        s1 += simd_shuffle_xor(s1, 1u); s1 += simd_shuffle_xor(s1, 8u);\n"
"        if ((lane & 9u) == 0u) { row_sum_p[r0 * 2 + int(sg & 1u)] = s0; row_sum_p[r1 * 2 + int(sg & 1u)] = s1; }\n"
"        if (has_acc) {\n"
"            float al0 = al_row[r0], al1 = al_row[r1];\n"
"            if (al0 != 1.0f) { for (uint16_t c=0; c<4; ++c) { cO0[c]*=al0; cO0[8+c]*=al0; cO1[c]*=al0; cO1[8+c]*=al0; } }\n"
"            if (al1 != 1.0f) { for (uint16_t c=0; c<4; ++c) { cO0[4+c]*=al1; cO0[12+c]*=al1; cO1[4+c]*=al1; cO1[12+c]*=al1; } }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (tid < 32u) l_row[tid] = l_row[tid] * al_row[tid] + row_sum_p[tid * 2] + row_sum_p[tid * 2 + 1];\n"
"        const device half *vp = a.v_blk + kv_h * 128;\n"
"        TV V0((device half *)(vp + 0),  extents<int32_t, 64, 32>(), array<int32_t, 2>({1, 1024}));\n"
"        TV V1((device half *)(vp + 64), extents<int32_t, 64, 32>(), array<int32_t, 2>({1, 1024}));\n"
"        pv.run(P0, V0, cO0); pv.run(P0, V1, cO1);\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        has_acc = true;\n"
"    }\n"
"    if (n_splits > 1) {\n"
"        if (r0 < m_rows) {\n"
"            int tq = t0 + (r0 >> 2), hq = kv_h * 4 + (r0 & 3), hi = tq * 32 + hq;\n"
"            device float *po = a.part_out + ((int64_t)hi * n_splits + sp) * 128;\n"
"            float z = has_acc ? 1.0f : 0.0f;\n"
"            *(device float4 *)(po + c0_b)      = float4(cO0[0], cO0[1], cO0[2], cO0[3]) * z;\n"
"            *(device float4 *)(po + 32 + c0_b) = float4(cO0[8], cO0[9], cO0[10], cO0[11]) * z;\n"
"            *(device float4 *)(po + 64 + c0_b) = float4(cO1[0], cO1[1], cO1[2], cO1[3]) * z;\n"
"            *(device float4 *)(po + 96 + c0_b) = float4(cO1[8], cO1[9], cO1[10], cO1[11]) * z;\n"
"        }\n"
"        if (r1 < m_rows) {\n"
"            int tq = t0 + (r1 >> 2), hq = kv_h * 4 + (r1 & 3), hi = tq * 32 + hq;\n"
"            device float *po = a.part_out + ((int64_t)hi * n_splits + sp) * 128;\n"
"            float z = has_acc ? 1.0f : 0.0f;\n"
"            *(device float4 *)(po + c0_b)      = float4(cO0[4], cO0[5], cO0[6], cO0[7]) * z;\n"
"            *(device float4 *)(po + 32 + c0_b) = float4(cO0[12], cO0[13], cO0[14], cO0[15]) * z;\n"
"            *(device float4 *)(po + 64 + c0_b) = float4(cO1[4], cO1[5], cO1[6], cO1[7]) * z;\n"
"            *(device float4 *)(po + 96 + c0_b) = float4(cO1[12], cO1[13], cO1[14], cO1[15]) * z;\n"
"        }\n"
"        if (tid < uint(m_rows)) {\n"
"            int tq = t0 + int(tid >> 2u), hq = kv_h * 4 + int(tid & 3u), hi = tq * 32 + hq;\n"
"            int64_t mlb = ((int64_t)hi * n_splits + sp) * 2;\n"
"            a.part_ml[mlb + 0] = has_acc ? m_row[tid] : -3.0e38f;\n"
"            a.part_ml[mlb + 1] = has_acc ? l_row[tid] : 0.0f;\n"
"        }\n"
"        return;\n"
"    }\n"
"    float inv0 = (r0 < m_rows && has_acc && l_row[r0] > 0.0f) ? (1.0f / l_row[r0]) : 0.0f;\n"
"    float inv1 = (r1 < m_rows && has_acc && l_row[r1] > 0.0f) ? (1.0f / l_row[r1]) : 0.0f;\n"
"    float4 y0a = float4(cO0[0], cO0[1], cO0[2], cO0[3]) * inv0, y0b = float4(cO0[8], cO0[9], cO0[10], cO0[11]) * inv0;\n"
"    float4 y0c = float4(cO1[0], cO1[1], cO1[2], cO1[3]) * inv0, y0d = float4(cO1[8], cO1[9], cO1[10], cO1[11]) * inv0;\n"
"    float4 y1a = float4(cO0[4], cO0[5], cO0[6], cO0[7]) * inv1, y1b = float4(cO0[12], cO0[13], cO0[14], cO0[15]) * inv1;\n"
"    float4 y1c = float4(cO1[4], cO1[5], cO1[6], cO1[7]) * inv1, y1d = float4(cO1[12], cO1[13], cO1[14], cO1[15]) * inv1;\n"
"    int hi0 = (t0 + (r0 >> 2)) * 32 + kv_h * 4 + (r0 & 3);\n"
"    int hi1 = (t0 + (r1 >> 2)) * 32 + kv_h * 4 + (r1 & 3);\n"
"    if (a.emit_i8 == 0) {\n"
"        if (r0 < m_rows) {\n"
"            device float *op = a.out_f32 + (int64_t)hi0 * 128;\n"
"            *(device float4 *)(op + c0_b) = y0a; *(device float4 *)(op + 32 + c0_b) = y0b;\n"
"            *(device float4 *)(op + 64 + c0_b) = y0c; *(device float4 *)(op + 96 + c0_b) = y0d;\n"
"        }\n"
"        if (r1 < m_rows) {\n"
"            device float *op = a.out_f32 + (int64_t)hi1 * 128;\n"
"            *(device float4 *)(op + c0_b) = y1a; *(device float4 *)(op + 32 + c0_b) = y1b;\n"
"            *(device float4 *)(op + 64 + c0_b) = y1c; *(device float4 *)(op + 96 + c0_b) = y1d;\n"
"        }\n"
"        return;\n"
"    }\n"
"    float am0 = pm_m5_amax16(y0a, y0b, y0c, y0d), am1 = pm_m5_amax16(y1a, y1b, y1c, y1d);\n"
"    am0 = fmax(am0, simd_shuffle_xor(am0, 1u)); am0 = fmax(am0, simd_shuffle_xor(am0, 8u));\n"
"    am1 = fmax(am1, simd_shuffle_xor(am1, 1u)); am1 = fmax(am1, simd_shuffle_xor(am1, 8u));\n"
"    if ((lane & 9u) == 0u) { row_max_p[r0 * 2 + int(sg & 1u)] = am0; row_max_p[r1 * 2 + int(sg & 1u)] = am1; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid < uint(m_rows)) {\n"
"        float amax = fmax(row_max_p[tid * 2], row_max_p[tid * 2 + 1]);\n"
"        half sc_h = half(amax * (1.0f / 127.0f));\n"
"        al_row[tid] = float(sc_h);\n"
"        int tq = t0 + int(tid >> 2u), hq = kv_h * 4 + int(tid & 3u);\n"
"        a.x_ds[tq * 32 + hq] = as_type<ushort>(sc_h);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    float isc0 = (r0 < m_rows && al_row[r0] > 0.0f) ? (1.0f / al_row[r0]) : 0.0f;\n"
"    float isc1 = (r1 < m_rows && al_row[r1] > 0.0f) ? (1.0f / al_row[r1]) : 0.0f;\n"
"    int4 q0a = pm_m5_round_s8_4(y0a * isc0), q0b = pm_m5_round_s8_4(y0b * isc0), q0c = pm_m5_round_s8_4(y0c * isc0), q0d = pm_m5_round_s8_4(y0d * isc0);\n"
"    int4 q1a = pm_m5_round_s8_4(y1a * isc1), q1b = pm_m5_round_s8_4(y1b * isc1), q1c = pm_m5_round_s8_4(y1c * isc1), q1d = pm_m5_round_s8_4(y1d * isc1);\n"
"    if (r0 < m_rows) {\n"
"        device char *qp = a.x_qs + (int64_t)hi0 * 128;\n"
"        *(device char4 *)(qp + c0_b) = char4(q0a); *(device char4 *)(qp + 32 + c0_b) = char4(q0b);\n"
"        *(device char4 *)(qp + 64 + c0_b) = char4(q0c); *(device char4 *)(qp + 96 + c0_b) = char4(q0d);\n"
"    }\n"
"    if (r1 < m_rows) {\n"
"        device char *qp = a.x_qs + (int64_t)hi1 * 128;\n"
"        *(device char4 *)(qp + c0_b) = char4(q1a); *(device char4 *)(qp + 32 + c0_b) = char4(q1b);\n"
"        *(device char4 *)(qp + 64 + c0_b) = char4(q1c); *(device char4 *)(qp + 96 + c0_b) = char4(q1d);\n"
"    }\n"
"    int4 s0v = q0a + q0b + q0c + q0d, s1v = q1a + q1b + q1c + q1d;\n"
"    float sq0 = float(s0v.x + s0v.y + s0v.z + s0v.w), sq1 = float(s1v.x + s1v.y + s1v.z + s1v.w);\n"
"    sq0 += simd_shuffle_xor(sq0, 1u); sq0 += simd_shuffle_xor(sq0, 8u);\n"
"    sq1 += simd_shuffle_xor(sq1, 1u); sq1 += simd_shuffle_xor(sq1, 8u);\n"
"    if ((lane & 9u) == 0u) { row_sum_p[r0 * 2 + int(sg & 1u)] = sq0; row_sum_p[r1 * 2 + int(sg & 1u)] = sq1; }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid < uint(m_rows)) {\n"
"        int tq = t0 + int(tid >> 2u), hq = kv_h * 4 + int(tid & 3u);\n"
"        a.x_sum[tq * 32 + hq] = al_row[tid] * (row_sum_p[tid * 2] + row_sum_p[tid * 2 + 1]);\n"
"    }\n"
"}\n"
"struct PmM5DFlashReduceArgs {\n"
"    int64_t items;\n"
"    int64_t tot_h, n_splits, emit_i8;\n"
"    device const float *part_out; int64_t po_cnt;\n"
"    device const float *part_ml;  int64_t pm_cnt;\n"
"    device float       *out_f32;  int64_t out_cnt;\n"
"    device char        *x_qs;     int64_t xq_cnt;\n"
"    device ushort      *x_ds;     int64_t xd_cnt;\n"
"    device float       *x_sum;    int64_t xs_cnt;\n"
"};\n"
"kernel void pm_m5_dflash_attn_reduce(constant PmM5DFlashReduceArgs &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    int item = int(tgid * 4u + (tid >> 5u));\n"
"    if ((int64_t)item >= a.tot_h) return;\n"
"    const int n_splits = (int)a.n_splits;\n"
"    const uint lane = tid & 31u;\n"
"    const int d0 = int(lane) * 4;\n"
"    float m = -3.0e38f;\n"
"    for (int sp = 0; sp < n_splits; ++sp) m = fmax(m, a.part_ml[(item * n_splits + sp) * 2]);\n"
"    float l = 0.0f;\n"
"    float4 acc = float4(0.0f);\n"
"    for (int sp = 0; sp < n_splits; ++sp) {\n"
"        int idx = item * n_splits + sp;\n"
"        float ls = a.part_ml[idx * 2 + 1];\n"
"        if (ls > 0.0f) {\n"
"            float al = exp(a.part_ml[idx * 2] - m);\n"
"            l += ls * al;\n"
"            acc = fma(*(const device float4 *)(a.part_out + (int64_t)idx * 128 + d0), al, acc);\n"
"        }\n"
"    }\n"
"    float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;\n"
"    float4 y = acc * inv;\n"
"    if (a.emit_i8 == 0) {\n"
"        *(device float4 *)(a.out_f32 + (int64_t)item * 128 + d0) = y;\n"
"        return;\n"
"    }\n"
"    float lmax = fmax(fmax(fabs(y.x), fabs(y.y)), fmax(fabs(y.z), fabs(y.w)));\n"
"    float amax = simd_max(lmax);\n"
"    half sc_h = half(amax * (1.0f / 127.0f));\n"
"    float sc = float(sc_h), inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;\n"
"    int4 qi = pm_m5_round_s8_4(y * inv_s);\n"
"    *(device char4 *)(a.x_qs + (int64_t)item * 128 + d0) = char4(qi);\n"
"    float sq = simd_sum(float(qi.x + qi.y + qi.z + qi.w));\n"
"    if (lane == 0u) { a.x_ds[item] = as_type<ushort>(sc_h); a.x_sum[item] = sc * sq; }\n"
"}\n"
"struct PmM5TrunkReduceArgs {\n"
"    int64_t items;\n"
"    int64_t tot_h, n_splits, qkv_stride, gate_off, emit_i8;\n"
"    device const float *part_out; int64_t po_cnt;\n"
"    device const float *part_ml;  int64_t pm_cnt;\n"
"    device const float *gate_in;  int64_t gate_cnt;\n"
"    device float       *out_f32;  int64_t out_cnt;\n"
"    device char        *x_qs;     int64_t xq_cnt;\n"
"    device ushort      *x_ds;     int64_t xd_cnt;\n"
"    device float       *x_sum;    int64_t xs_cnt;\n"
"};\n"
"kernel void pm_m5_attn_trunk_reduce(constant PmM5TrunkReduceArgs &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    int item = int(tgid * 4u + (tid >> 5u));\n"
"    if ((int64_t)item >= a.tot_h) return;\n"
"    const int n_splits = (int)a.n_splits, qkv_stride = (int)a.qkv_stride, gate_off = (int)a.gate_off;\n"
"    const int tq = item >> 5, hq = item & 31;\n"
"    const uint lane = tid & 31u;\n"
"    const int d0 = int(lane) * 4;\n"
"    float m = -3.0e38f;\n"
"    for (int sp = 0; sp < n_splits; ++sp) m = fmax(m, a.part_ml[(item * n_splits + sp) * 2]);\n"
"    float l = 0.0f;\n"
"    float4 acc = float4(0.0f);\n"
"    for (int sp = 0; sp < n_splits; ++sp) {\n"
"        int idx = item * n_splits + sp;\n"
"        float ls = a.part_ml[idx * 2 + 1];\n"
"        if (ls > 0.0f) {\n"
"            float al = exp(a.part_ml[idx * 2] - m);\n"
"            l += ls * al;\n"
"            acc = fma(*(const device float4 *)(a.part_out + (int64_t)idx * 128 + d0), al, acc);\n"
"        }\n"
"    }\n"
"    float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;\n"
"    float4 g = pm_m5_sig4(*(const device float4 *)(a.gate_in + (int64_t)tq * qkv_stride + gate_off + hq * 128 + d0));\n"
"    float4 y = acc * inv * g;\n"
"    if (a.emit_i8 == 0) {\n"
"        *(device float4 *)(a.out_f32 + (int64_t)item * 128 + d0) = y;\n"
"        return;\n"
"    }\n"
"    float lmax = fmax(fmax(fabs(y.x), fabs(y.y)), fmax(fabs(y.z), fabs(y.w)));\n"
"    float amax = simd_max(lmax);\n"
"    half sc_h = half(amax * (1.0f / 127.0f));\n"
"    float sc = float(sc_h), inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;\n"
"    int4 qi = pm_m5_round_s8_4(y * inv_s);\n"
"    *(device char4 *)(a.x_qs + (int64_t)item * 128 + d0) = char4(qi);\n"
"    float sq = simd_sum(float(qi.x + qi.y + qi.z + qi.w));\n"
"    if (lane == 0u) { a.x_ds[item] = as_type<ushort>(sc_h); a.x_sum[item] = sc * sq; }\n"
"}\n"
"static inline float pm_m5_softcap1(float x, float scale, float softcap, float inv_cap) {\n"
"    float z = x * scale;\n"
"    if (softcap <= 0.0f) return z;\n"
"    float a = z * inv_cap;\n"
"    float e2 = exp(-2.0f * fabs(a));\n"
"    float t = (1.0f - e2) / (1.0f + e2);\n"
"    return softcap * ((a >= 0.0f) ? t : -t);\n"
"}\n"
"static inline void pm_m5_ins_top4(float v, uint id, thread float &bv0, thread uint &bi0,\n"
"        thread float &bv1, thread uint &bi1, thread float &bv2, thread uint &bi2, thread float &bv3, thread uint &bi3) {\n"
"    if (v > bv0) { bv3=bv2; bi3=bi2; bv2=bv1; bi2=bi1; bv1=bv0; bi1=bi0; bv0=v; bi0=id; }\n"
"    else if (v > bv1) { bv3=bv2; bi3=bi2; bv2=bv1; bi2=bi1; bv1=v; bi1=id; }\n"
"    else if (v > bv2) { bv3=bv2; bi3=bi2; bv2=v; bi2=id; }\n"
"    else if (v > bv3) { bv3=v; bi3=id; }\n"
"}\n"
"struct PmM5LogitsTopKArgs {\n"
"    int64_t items;\n"
"    int64_t vocab_size, top_k, write_logits;\n"
"    float   logit_scale; uint _p0;\n"
"    float   softcap;     uint _p1;\n"
"    device float *logits;   int64_t lg_cnt;\n"
"    device uint  *top_ids;  int64_t ti_cnt;\n"
"    device float *top_vals; int64_t tv_cnt;\n"
"};\n"
"kernel void pm_m5_logits_softcap_topk(constant PmM5LogitsTopKArgs &a [[buffer(0)]], device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    if ((int64_t)tgid >= a.items) return;\n"
"    const int vs = (int)a.vocab_size, vs4 = vs >> 2;\n"
"    const int k_lim = clamp((int)a.top_k, 1, 16);\n"
"    const float scale = a.logit_scale, softcap = a.softcap;\n"
"    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;\n"
"    device float *row = a.logits + (int64_t)tgid * vs;\n"
"    device float4 *row4 = (device float4 *)row;\n"
"    const uint sg = tid >> 5u, lane = tid & 31u;\n"
"    threadgroup float grp_v[16];\n"
"    threadgroup uint  grp_i[16];\n"
"    threadgroup int   grp_t[16];\n"
"    if (a.write_logits == 0 && k_lim == 1) {\n"
"        float bv = -3.0e38f; uint bi = 0u;\n"
"        for (int i = int(tid); i < vs4; i += 256) {\n"
"            float4 v = row4[i];\n"
"            float mx = fmax(fmax(v.x, v.y), fmax(v.z, v.w));\n"
"            if (mx > bv) {\n"
"                uint b = uint(i * 4);\n"
"                if (v.x > bv) { bv = v.x; bi = b; }\n"
"                if (v.y > bv) { bv = v.y; bi = b + 1u; }\n"
"                if (v.z > bv) { bv = v.z; bi = b + 2u; }\n"
"                if (v.w > bv) { bv = v.w; bi = b + 3u; }\n"
"            }\n"
"        }\n"
"        for (int c = (vs4 * 4) + int(tid); c < vs; c += 256) {\n"
"            float v = row[c]; if (v > bv) { bv = v; bi = uint(c); }\n"
"        }\n"
"        for (uint off = 16u; off > 0u; off >>= 1u) {\n"
"            float ov = simd_shuffle_xor(bv, off); uint oi = simd_shuffle_xor(bi, off);\n"
"            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }\n"
"        }\n"
"        if (lane == 0u) { grp_v[sg] = bv; grp_i[sg] = bi; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (tid == 0u) {\n"
"            float wv = grp_v[0]; uint wi = grp_i[0];\n"
"            for (int w = 1; w < 8; ++w) {\n"
"                if (grp_v[w] > wv || (grp_v[w] == wv && grp_i[w] < wi)) { wv = grp_v[w]; wi = grp_i[w]; }\n"
"            }\n"
"            a.top_ids[tgid * 16u] = wi;\n"
"            a.top_vals[tgid * 16u] = pm_m5_softcap1(wv, scale, softcap, inv_cap);\n"
"        }\n"
"        return;\n"
"    }\n"
"    float bv0 = -3.0e38f, bv1 = -3.0e38f, bv2 = -3.0e38f, bv3 = -3.0e38f;\n"
"    uint  bi0 = 0u,       bi1 = 0u,       bi2 = 0u,       bi3 = 0u;\n"
"    if (a.write_logits == 0) {\n"
"        for (int i = int(tid); i < vs4; i += 256) {\n"
"            float4 v = row4[i];\n"
"            if (fmax(fmax(v.x, v.y), fmax(v.z, v.w)) <= bv3) continue;\n"
"            uint b = uint(i * 4);\n"
"            pm_m5_ins_top4(v.x, b,      bv0, bi0, bv1, bi1, bv2, bi2, bv3, bi3);\n"
"            pm_m5_ins_top4(v.y, b + 1u, bv0, bi0, bv1, bi1, bv2, bi2, bv3, bi3);\n"
"            pm_m5_ins_top4(v.z, b + 2u, bv0, bi0, bv1, bi1, bv2, bi2, bv3, bi3);\n"
"            pm_m5_ins_top4(v.w, b + 3u, bv0, bi0, bv1, bi1, bv2, bi2, bv3, bi3);\n"
"        }\n"
"        for (int c = (vs4 * 4) + int(tid); c < vs; c += 256) {\n"
"            pm_m5_ins_top4(row[c], uint(c), bv0, bi0, bv1, bi1, bv2, bi2, bv3, bi3);\n"
"        }\n"
"        if (bv0 > -1.0e37f) bv0 = pm_m5_softcap1(bv0, scale, softcap, inv_cap);\n"
"        if (bv1 > -1.0e37f) bv1 = pm_m5_softcap1(bv1, scale, softcap, inv_cap);\n"
"        if (bv2 > -1.0e37f) bv2 = pm_m5_softcap1(bv2, scale, softcap, inv_cap);\n"
"        if (bv3 > -1.0e37f) bv3 = pm_m5_softcap1(bv3, scale, softcap, inv_cap);\n"
"    } else {\n"
"        for (int i = int(tid); i < vs4; i += 256) {\n"
"            float4 v = row4[i];\n"
"            float4 y = float4(pm_m5_softcap1(v.x, scale, softcap, inv_cap),\n"
"                              pm_m5_softcap1(v.y, scale, softcap, inv_cap),\n"
"                              pm_m5_softcap1(v.z, scale, softcap, inv_cap),\n"
"                              pm_m5_softcap1(v.w, scale, softcap, inv_cap));\n"
"            row4[i] = y;\n"
"            if (fmax(fmax(y.x, y.y), fmax(y.z, y.w)) <= bv3) continue;\n"
"            uint b = uint(i * 4);\n"
"            pm_m5_ins_top4(y.x, b,      bv0, bi0, bv1, bi1, bv2, bi2, bv3, bi3);\n"
"            pm_m5_ins_top4(y.y, b + 1u, bv0, bi0, bv1, bi1, bv2, bi2, bv3, bi3);\n"
"            pm_m5_ins_top4(y.z, b + 2u, bv0, bi0, bv1, bi1, bv2, bi2, bv3, bi3);\n"
"            pm_m5_ins_top4(y.w, b + 3u, bv0, bi0, bv1, bi1, bv2, bi2, bv3, bi3);\n"
"        }\n"
"        for (int c = (vs4 * 4) + int(tid); c < vs; c += 256) {\n"
"            float y = pm_m5_softcap1(row[c], scale, softcap, inv_cap);\n"
"            row[c] = y;\n"
"            pm_m5_ins_top4(y, uint(c), bv0, bi0, bv1, bi1, bv2, bi2, bv3, bi3);\n"
"        }\n"
"    }\n"
"    int p = 0;\n"
"    for (int rk = 0; rk < k_lim; ++rk) {\n"
"        float cv = (p == 0) ? bv0 : ((p == 1) ? bv1 : ((p == 2) ? bv2 : ((p == 3) ? bv3 : -3.0e38f)));\n"
"        uint  ci = (p == 0) ? bi0 : ((p == 1) ? bi1 : ((p == 2) ? bi2 : bi3));\n"
"        int   ct_id = int(tid);\n"
"        for (uint off = 16u; off > 0u; off >>= 1u) {\n"
"            float ov = simd_shuffle_xor(cv, off);\n"
"            uint  oi = simd_shuffle_xor(ci, off);\n"
"            int   ot = simd_shuffle_xor(ct_id, off);\n"
"            if (ov > cv || (ov == cv && oi < ci)) { cv = ov; ci = oi; ct_id = ot; }\n"
"        }\n"
"        int bank = (rk & 1) * 8;\n"
"        if (lane == 0u) { grp_v[bank + int(sg)] = cv; grp_i[bank + int(sg)] = ci; grp_t[bank + int(sg)] = ct_id; }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        float wv = grp_v[bank]; uint wi = grp_i[bank]; int wt = grp_t[bank];\n"
"        for (int w = 1; w < 8; ++w) {\n"
"            float v = grp_v[bank + w]; uint id = grp_i[bank + w];\n"
"            if (v > wv || (v == wv && id < wi)) { wv = v; wi = id; wt = grp_t[bank + w]; }\n"
"        }\n"
"        if (tid == 0u) { a.top_ids[tgid * 16u + uint(rk)] = wi; a.top_vals[tgid * 16u + uint(rk)] = wv; }\n"
"        if (int(tid) == wt) ++p;\n"
"    }\n"
"}\n"
"#endif\n";

static pthread_mutex_t pm_m5_mu = PTHREAD_MUTEX_INITIALIZER;
static PmModule pm_m5_module = NULL;
static PmKernel pm_m5_kernels[PM_M5_K_COUNT];
static int pm_m5_selftest_ready = 0;
static int pm_m5_selftest_done = 0;
static int pm_m5_last_force_fail = 0;
static PmM5SelfTestReport pm_m5_cached_report;

static uint16_t pm_m5_host_f32_to_f16(float x) {
    uint32_t b = 0;
    memcpy(&b, &x, 4);
    uint32_t sign = (b >> 16u) & 0x8000u;
    int fexp = (int)((b >> 23u) & 255u);
    uint32_t fmant = b & 0x7FFFFFu;
    if (fexp == 255) {
        if (fmant != 0u) return (uint16_t)(sign | 0x7E00u | (fmant >> 13u));
        return (uint16_t)(sign | 0x7C00u);
    }
    int hexp = fexp - 112;
    if (hexp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (hexp <= 0) {
        if (hexp < -10) return (uint16_t)sign;
        uint32_t full = 0x800000u | fmant;
        uint32_t sh = (uint32_t)(14 - hexp);
        uint32_t q = full >> sh;
        uint32_t rem = full & ((1u << sh) - 1u);
        uint32_t hw = 1u << (sh - 1u);
        uint32_t inc = (rem > hw || (rem == hw && (q & 1u) != 0u)) ? 1u : 0u;
        return (uint16_t)(sign | (q + inc));
    }
    uint32_t hm = fmant >> 13u;
    uint32_t rem = fmant & 0x1FFFu;
    uint32_t inc = (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0u)) ? 1u : 0u;
    return (uint16_t)(sign | (((uint32_t)hexp << 10u) + hm + inc));
}

static float pm_m5_host_f16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h;
    uint32_t sign = (u & 0x8000u) << 16u;
    uint32_t hexp = (u >> 10u) & 31u;
    uint32_t hmant = u & 0x3FFu;
    uint32_t fb = 0;
    if (hexp == 0u) {
        if (hmant == 0u) fb = sign;
        else {
            int hb = 31 - __builtin_clz(hmant);
            uint32_t sh = (uint32_t)(10 - hb);
            fb = sign | ((uint32_t)(103 + hb) << 23u) | (((hmant << sh) & 0x3FFu) << 13u);
        }
    } else if (hexp == 31u) {
        fb = sign | (hmant ? (0x7FC00000u | (hmant << 13u)) : 0x7F800000u);
    } else {
        fb = sign | ((hexp + 112u) << 23u) | (hmant << 13u);
    }
    float out = 0.0f;
    memcpy(&out, &fb, 4);
    return out;
}

static float pm_m5_u32_as_f32(uint32_t u) {
    float v = 0.0f;
    memcpy(&v, &u, 4);
    return v;
}

static uint32_t pm_m5_f32_as_u32(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    return u;
}

static PmStatus pm_m5_get_kernel_locked(int idx, PmKernel *out_k) {
    if (idx < 0 || idx >= PM_M5_K_COUNT) return PM_ARGUMENT;
    if (pm_m5_kernels[idx]) {
        *out_k = pm_m5_kernels[idx];
        return PM_OK;
    }
    if (!pm_m5_module) {
        double csec = 0.0;
        PmStatus cst = compile_impl(PM_M5_MSL_SOURCE, sizeof(PM_M5_MSL_SOURCE) - 1,
                                    "pm_m5_tensorops", 0, 1, &pm_m5_module, &csec);
        if (cst != PM_OK) return cst;
    }
    PmKernel k = NULL;
    PmStatus kst = pm_kernel(pm_m5_module, PM_M5_KERNEL_NAMES[idx], &k);
    if (kst != PM_OK) return kst;
    pm_m5_kernels[idx] = k;
    *out_k = k;
    return PM_OK;
}

static PmStatus pm_m5_ensure_selftest_kernels_locked(double *compile_ms_out) {
    if (pm_m5_selftest_ready) {
        if (compile_ms_out) *compile_ms_out = 0.0;
        return PM_OK;
    }
    double t0 = now();
    if (!pm_m5_module) {
        double csec = 0.0;
        PmStatus st = compile_impl(PM_M5_MSL_SOURCE, sizeof(PM_M5_MSL_SOURCE) - 1,
                                   "pm_m5_tensorops", 0, 1, &pm_m5_module, &csec);
        if (st != PM_OK) return st;
    }
    static const int st_idxs[6] = {
        PM_M5_K_PROBE, PM_M5_K_CVT,
        PM_M5_K_MM_BASE + 1 * 4 + 1, PM_M5_K_MM_BASE + 3 * 4 + 1,
        PM_M5_K_REF_BASE + 1,        PM_M5_K_REF_BASE + 2
    };
    const char *st_names[6];
    PmKernel st_out[6];
    for (int i = 0; i < 6; i++) st_names[i] = PM_M5_KERNEL_NAMES[st_idxs[i]];
    PmStatus bst = pm_kernels_batch(pm_m5_module, st_names, 6, st_out);
    if (bst != PM_OK) {
        pm_unload(pm_m5_module);
        pm_m5_module = NULL;
        return bst;
    }
    for (int i = 0; i < 6; i++) pm_m5_kernels[st_idxs[i]] = st_out[i];
    pm_m5_selftest_ready = 1;
    if (compile_ms_out) *compile_ms_out = (now() - t0) * 1e3;
    return PM_OK;
}

int pm_m5_can_mm_tf32_f16(PmM5WeightKind wkind, int rows, int cols, int n_tok) {
    if (!pm_m5_tensorops_verified()) return 0;
    if (rows <= 0 || cols < 32 || n_tok <= 0) return 0;
    if ((int)wkind < PM_M5_WT_BF16 || (int)wkind > PM_M5_WT_I4B) return 0;
    int align_mask = (wkind >= PM_M5_WT_Q4_K && wkind <= PM_M5_WT_Q6S4) ? 255 : ((wkind == PM_M5_WT_I4B) ? 127 : 31);
    return ((cols & align_mask) == 0) ? 1 : 0;
}

PmStatus pm_m5_prewarm_wkind(PmM5WeightKind wkind) {
    if ((int)wkind < PM_M5_WT_BF16 || (int)wkind > PM_M5_WT_I4B) return PM_ARGUMENT;
    if (!pm_m5_tensorops_verified()) return PM_OK;
    pthread_mutex_lock(&pm_m5_mu);
    int base = PM_M5_K_MM_BASE + (int)wkind * 4;
    int need = 0;
    const char *names[4];
    int slots[4];
    PmKernel outs[4];
    for (int i = 0; i < 4; i++) {
        if (!pm_m5_kernels[base + i]) {
            names[need] = PM_M5_KERNEL_NAMES[base + i];
            slots[need] = base + i;
            need++;
        }
    }
    PmStatus st = PM_OK;
    if (need > 0 && pm_m5_module) {
        st = pm_kernels_batch(pm_m5_module, names, need, outs);
        if (st == PM_OK) {
            for (int i = 0; i < need; i++) pm_m5_kernels[slots[i]] = outs[i];
        }
    }
    pthread_mutex_unlock(&pm_m5_mu);
    return st;
}

PmStatus pm_m5_encode_cvt_tf32_f16(PmBatch batch, int n_tok, int cols,
                                   PmBuffer x_f32_buf, int64_t x_off_bytes,
                                   PmBuffer xh_buf, int64_t xh_off_bytes,
                                   PmBuffer sf_buf, int64_t sf_off_bytes) {
    if (!batch || !x_f32_buf || !xh_buf || !sf_buf || n_tok <= 0 || cols <= 0) {
        note("pm_m5_encode_cvt_tf32_f16: malformed arguments");
        return PM_ARGUMENT;
    }
    PmKernel kern = pm_m5_kernels[PM_M5_K_CVT];
    if (!kern) {
        pthread_mutex_lock(&pm_m5_mu);
        PmStatus kst = pm_m5_get_kernel_locked(PM_M5_K_CVT, &kern);
        pthread_mutex_unlock(&pm_m5_mu);
        if (kst != PM_OK) return kst;
    }
    int64_t x_cnt = (int64_t)n_tok * (int64_t)cols;
    PmArg args[5] = {
        { PM_ARG_INT,  n_tok, 0.0, NULL, 0, 0 },
        { PM_ARG_INT,  cols,  0.0, NULL, 0, 0 },
        { PM_ARG_VIEW, 0,     0.0, x_f32_buf, x_off_bytes,  x_cnt },
        { PM_ARG_VIEW, 0,     0.0, xh_buf,    xh_off_bytes, x_cnt },
        { PM_ARG_VIEW, 0,     0.0, sf_buf,    sf_off_bytes, n_tok }
    };
    return pm_launch(batch, kern, n_tok, 128, 128, args, 5);
}

static PmStatus pm_m5_encode_mm_raw(PmBatch batch, PmKernel kern, int nb,
                                    int rows, int cols, int n_tok,
                                    PmBuffer w1_buf, int64_t w1_off_bytes, int64_t w1_elems,
                                    PmBuffer w2_buf, int64_t w2_off_bytes, int64_t w2_elems,
                                    PmBuffer x_f32_buf, int64_t x_off_bytes,
                                    PmBuffer xh_buf, int64_t xh_off_bytes,
                                    PmBuffer sf_buf, int64_t sf_off_bytes,
                                    PmBuffer y_f32_buf, int64_t y_off_bytes) {
    int r_tiles = (rows + 63) / 64;
    int t_tiles = (n_tok + nb - 1) / nb;
    int64_t items = (int64_t)t_tiles * (int64_t)r_tiles;
    int64_t x_cnt = (int64_t)n_tok * (int64_t)cols;
    int64_t y_cnt = (int64_t)n_tok * (int64_t)rows;
    PmBuffer w2_eff = w2_buf ? w2_buf : w1_buf;
    int64_t w2_off_eff = w2_buf ? w2_off_bytes : w1_off_bytes;
    int64_t w2_cnt_eff = (w2_buf && w2_elems > 0) ? w2_elems : 1;
    PmArg args[10] = {
        { PM_ARG_INT,  rows,    0.0, NULL,      0,            0 },
        { PM_ARG_INT,  cols,    0.0, NULL,      0,            0 },
        { PM_ARG_INT,  n_tok,   0.0, NULL,      0,            0 },
        { PM_ARG_INT,  r_tiles, 0.0, NULL,      0,            0 },
        { PM_ARG_VIEW, 0,       0.0, w1_buf,    w1_off_bytes, w1_elems > 0 ? w1_elems : 1 },
        { PM_ARG_VIEW, 0,       0.0, w2_eff,    w2_off_eff,   w2_cnt_eff },
        { PM_ARG_VIEW, 0,       0.0, x_f32_buf, x_off_bytes,  x_cnt },
        { PM_ARG_VIEW, 0,       0.0, xh_buf,    xh_off_bytes, x_cnt },
        { PM_ARG_VIEW, 0,       0.0, sf_buf,    sf_off_bytes, n_tok },
        { PM_ARG_VIEW, 0,       0.0, y_f32_buf, y_off_bytes,  y_cnt }
    };
    return pm_launch(batch, kern, items, 128, 128, args, 10);
}

PmStatus pm_m5_encode_mm_tf32_f16(PmBatch batch, PmM5WeightKind wkind,
                                  int rows, int cols, int n_tok,
                                  PmBuffer w1_buf, int64_t w1_off_bytes, int64_t w1_elems,
                                  PmBuffer w2_buf, int64_t w2_off_bytes, int64_t w2_elems,
                                  PmBuffer x_f32_buf, int64_t x_off_bytes,
                                  PmBuffer xh_buf, int64_t xh_off_bytes,
                                  PmBuffer sf_buf, int64_t sf_off_bytes,
                                  PmBuffer y_f32_buf, int64_t y_off_bytes) {
    if (!batch || !w1_buf || !x_f32_buf || !xh_buf || !sf_buf || !y_f32_buf ||
        rows <= 0 || cols < 32 || n_tok <= 0 || (int)wkind < 0 || (int)wkind > PM_M5_WT_I4B) {
        note("pm_m5_encode_mm_tf32_f16: malformed arguments");
        return PM_ARGUMENT;
    }
    int align_mask = (wkind >= PM_M5_WT_Q4_K && wkind <= PM_M5_WT_Q6S4) ? 255 : ((wkind == PM_M5_WT_I4B) ? 127 : 31);
    if ((cols & align_mask) != 0) {
        note("pm_m5_encode_mm_tf32_f16: unaligned cols=%d for wkind=%d", cols, (int)wkind);
        return PM_ARGUMENT;
    }
    int nb_idx = (n_tok >= 128 && rows >= 512) ? 3 : ((n_tok > 32) ? 2 : ((n_tok > 16) ? 1 : 0));
    int nb = (nb_idx == 3) ? 128 : ((nb_idx == 2) ? 64 : ((nb_idx == 1) ? 32 : 16));
    int kidx = PM_M5_K_MM_BASE + (int)wkind * 4 + nb_idx;
    PmKernel kern = pm_m5_kernels[kidx];
    if (!kern) {
        pthread_mutex_lock(&pm_m5_mu);
        PmStatus kst = pm_m5_get_kernel_locked(kidx, &kern);
        pthread_mutex_unlock(&pm_m5_mu);
        if (kst != PM_OK) return kst;
    }
    return pm_m5_encode_mm_raw(batch, kern, nb, rows, cols, n_tok,
                               w1_buf, w1_off_bytes, w1_elems,
                               w2_buf, w2_off_bytes, w2_elems,
                               x_f32_buf, x_off_bytes,
                               xh_buf, xh_off_bytes,
                               sf_buf, sf_off_bytes,
                               y_f32_buf, y_off_bytes);
}

PmStatus pm_m5_encode_mm_i8_i4_gk128(PmBatch batch, int rows, int cols, int n_tok,
                                     PmBuffer w_buf, int64_t wq_off, int64_t wd_off, int64_t wm_off,
                                     PmBuffer xq_buf, PmBuffer xd_buf, PmBuffer xs_buf,
                                     PmBuffer out_f32_buf) {
    if (!batch || !w_buf || !xq_buf || !xd_buf || !xs_buf || !out_f32_buf ||
        rows <= 0 || cols < 128 || (cols & 127) != 0 || n_tok <= 0) {
        note("pm_m5_encode_mm_i8_i4_gk128: malformed arguments");
        return PM_ARGUMENT;
    }
    int sub_m = (n_tok > 16) ? 32 : ((n_tok <= 8) ? 8 : 16);
    int kidx = (sub_m == 32)
        ? PM_M5_K_I8_I4_32X64
        : ((sub_m == 16 && n_tok <= 16 && (rows & 63) == 0)
            ? PM_M5_K_I8_I4_16X64_FAST
            : ((sub_m == 8) ? PM_M5_K_I8_I4_8X64 : PM_M5_K_I8_I4_16X64));
    PmKernel kern = pm_m5_kernels[kidx];
    if (!kern) {
        pthread_mutex_lock(&pm_m5_mu);
        PmStatus kst = pm_m5_get_kernel_locked(kidx, &kern);
        pthread_mutex_unlock(&pm_m5_mu);
        if (kst != PM_OK) return kst;
    }
    int r_tiles = (rows + 63) / 64;
    int t_tiles = (n_tok + sub_m - 1) / sub_m;
    int64_t items = (int64_t)t_tiles * (int64_t)r_tiles;
    int bpr128 = cols >> 7;
    PmArg args[10] = {
        { PM_ARG_INT,  rows,  0.0, NULL,        0,      0 },
        { PM_ARG_INT,  cols,  0.0, NULL,        0,      0 },
        { PM_ARG_INT,  n_tok, 0.0, NULL,        0,      0 },
        { PM_ARG_VIEW, 0,     0.0, w_buf,       wq_off, (int64_t)rows * (cols >> 1) },
        { PM_ARG_VIEW, 0,     0.0, w_buf,       wd_off, (int64_t)rows * bpr128 },
        { PM_ARG_VIEW, 0,     0.0, w_buf,       wm_off, (int64_t)rows * bpr128 },
        { PM_ARG_VIEW, 0,     0.0, xq_buf,      0,      (int64_t)n_tok * cols },
        { PM_ARG_VIEW, 0,     0.0, xd_buf,      0,      (int64_t)n_tok * bpr128 },
        { PM_ARG_VIEW, 0,     0.0, xs_buf,      0,      (int64_t)n_tok * bpr128 },
        { PM_ARG_VIEW, 0,     0.0, out_f32_buf, 0,      (int64_t)n_tok * rows }
    };
    return pm_launch(batch, kern, items, 128, 128, args, 10);
}

PmStatus pm_m5_prewarm_glimmer_tm64(void) {
    if (!pm_m5_tensorops_verified()) return PM_DEVICE;
    pthread_mutex_lock(&pm_m5_mu);
    static const int slots[15] = {
        PM_M5_K_POSTNORM_I8, PM_M5_K_SWIGLU_I8,
        PM_M5_K_GEMV_I8_I4_TM64, PM_M5_K_I8_I4_8X32_TM64,
        PM_M5_K_I8_I4_16X32_TM64, PM_M5_K_I8_I4_16X64_TM64,
        PM_M5_K_I8_I4_32X64_TM64, PM_M5_K_I8_I4_64X64_TM64,
        PM_M5_K_CVT_F32_BF16, PM_M5_K_BF16_16X32_TM32,
        PM_M5_K_ATTN_TRUNK_FA2, PM_M5_K_DFLASH_ATTN_FA2,
        PM_M5_K_DFLASH_ATTN_REDUCE, PM_M5_K_ATTN_TRUNK_REDUCE,
        PM_M5_K_LOGITS_TOPK
    };
    const char *names[15];
    int need_slots[15];
    PmKernel outs[15];
    int need = 0;
    for (int i = 0; i < 15; i++) {
        int sl = slots[i];
        if (!pm_m5_kernels[sl]) {
            names[need] = PM_M5_KERNEL_NAMES[sl];
            need_slots[need] = sl;
            need++;
        }
    }
    PmStatus st = PM_OK;
    if (need > 0 && pm_m5_module) {
        st = pm_kernels_batch(pm_m5_module, names, need, outs);
        if (st == PM_OK) {
            for (int i = 0; i < need; i++) pm_m5_kernels[need_slots[i]] = outs[i];
        }
    }
    pthread_mutex_unlock(&pm_m5_mu);
    return st;
}

PmStatus pm_m5_encode_attn_trunk_fa2(PmBatch batch, int n_tok, int n_splits,
                                     int qkv_stride, int gate_off,
                                     int pos0, int is_swa, int swa_win, int kv_cap, int emit_i8,
                                     PmBuffer q_f16_buf,
                                     PmBuffer k_cbuf, int64_t kv_byte_off, int64_t kv_f16_elems,
                                     PmBuffer v_cbuf,
                                     PmBuffer gate_f32_buf,
                                     PmBuffer part_out_buf, PmBuffer part_ml_buf,
                                     PmBuffer out_f32_buf,
                                     PmBuffer xq_buf, PmBuffer xd_buf, PmBuffer xs_buf) {
    PmKernel kern = pm_m5_kernels[PM_M5_K_ATTN_TRUNK_FA2];
    PmKernel k_rd = pm_m5_kernels[PM_M5_K_ATTN_TRUNK_REDUCE];
    if (!kern || (n_splits > 1 && !k_rd)) {
        pthread_mutex_lock(&pm_m5_mu);
        PmStatus s1 = kern ? PM_OK : pm_m5_get_kernel_locked(PM_M5_K_ATTN_TRUNK_FA2, &kern);
        PmStatus s2 = (s1 == PM_OK && n_splits > 1 && !k_rd) ? pm_m5_get_kernel_locked(PM_M5_K_ATTN_TRUNK_REDUCE, &k_rd) : s1;
        pthread_mutex_unlock(&pm_m5_mu);
        if (s2 != PM_OK) return s2;
    }
    int n_pairs = (n_tok + 1) >> 1;
    int64_t items = (int64_t)n_pairs * 2 * n_splits;
    int q_dim = 32 * 128;
    int q_blocks = n_tok * 32;
    int fuse_i8 = (n_splits == 1 && emit_i8) ? 1 : 0;
    PmArg args[19] = {
        { PM_ARG_INT,  n_tok,      0.0, NULL,         0,           0 },
        { PM_ARG_INT,  n_splits,   0.0, NULL,         0,           0 },
        { PM_ARG_INT,  qkv_stride, 0.0, NULL,         0,           0 },
        { PM_ARG_INT,  gate_off,   0.0, NULL,         0,           0 },
        { PM_ARG_INT,  pos0,       0.0, NULL,         0,           0 },
        { PM_ARG_INT,  is_swa,     0.0, NULL,         0,           0 },
        { PM_ARG_INT,  swa_win,    0.0, NULL,         0,           0 },
        { PM_ARG_INT,  kv_cap,     0.0, NULL,         0,           0 },
        { PM_ARG_INT,  fuse_i8,    0.0, NULL,         0,           0 },
        { PM_ARG_VIEW, 0,          0.0, q_f16_buf,    0,           (int64_t)n_tok * q_dim },
        { PM_ARG_VIEW, 0,          0.0, k_cbuf,       kv_byte_off, kv_f16_elems },
        { PM_ARG_VIEW, 0,          0.0, v_cbuf,       kv_byte_off, kv_f16_elems },
        { PM_ARG_VIEW, 0,          0.0, gate_f32_buf, 0,           (int64_t)n_tok * qkv_stride },
        { PM_ARG_VIEW, 0,          0.0, part_out_buf, 0,           n_splits > 1 ? (int64_t)n_tok * 32 * n_splits * 128 : 1 },
        { PM_ARG_VIEW, 0,          0.0, part_ml_buf,  0,           n_splits > 1 ? (int64_t)n_tok * 32 * n_splits * 2 : 1 },
        { PM_ARG_VIEW, 0,          0.0, out_f32_buf,  0,           (n_splits == 1 && !fuse_i8) ? (int64_t)n_tok * q_dim : 1 },
        { PM_ARG_VIEW, 0,          0.0, xq_buf,       0,           fuse_i8 ? (int64_t)n_tok * q_dim : 1 },
        { PM_ARG_VIEW, 0,          0.0, xd_buf,       0,           fuse_i8 ? q_blocks : 1 },
        { PM_ARG_VIEW, 0,          0.0, xs_buf,       0,           fuse_i8 ? q_blocks : 1 }
    };
    PmStatus st = pm_launch(batch, kern, items, 128, 128, args, 19);
    if (st != PM_OK || n_splits <= 1) return st;

    pm_barrier(batch);
    int tot_h = n_tok * 32;
    PmArg rargs[12] = {
        { PM_ARG_INT,  tot_h,      0.0, NULL,         0, 0 },
        { PM_ARG_INT,  n_splits,   0.0, NULL,         0, 0 },
        { PM_ARG_INT,  qkv_stride, 0.0, NULL,         0, 0 },
        { PM_ARG_INT,  gate_off,   0.0, NULL,         0, 0 },
        { PM_ARG_INT,  emit_i8,    0.0, NULL,         0, 0 },
        { PM_ARG_VIEW, 0,          0.0, part_out_buf, 0, (int64_t)tot_h * n_splits * 128 },
        { PM_ARG_VIEW, 0,          0.0, part_ml_buf,  0, (int64_t)tot_h * n_splits * 2 },
        { PM_ARG_VIEW, 0,          0.0, gate_f32_buf, 0, (int64_t)n_tok * qkv_stride },
        { PM_ARG_VIEW, 0,          0.0, out_f32_buf,  0, emit_i8 ? 1 : (int64_t)n_tok * q_dim },
        { PM_ARG_VIEW, 0,          0.0, xq_buf,       0, emit_i8 ? (int64_t)n_tok * q_dim : 1 },
        { PM_ARG_VIEW, 0,          0.0, xd_buf,       0, emit_i8 ? q_blocks : 1 },
        { PM_ARG_VIEW, 0,          0.0, xs_buf,       0, emit_i8 ? q_blocks : 1 }
    };
    return pm_launch(batch, k_rd, (tot_h + 3) >> 2, 128, 128, rargs, 12);
}

PmStatus pm_m5_encode_dflash_attn_fa2(PmBatch batch, int n_tok, int n_splits,
                                      int pos0, int swa_win, int kv_cap, int emit_i8,
                                      PmBuffer q_f16_buf, PmBuffer k_blk_buf, PmBuffer v_blk_buf,
                                      PmBuffer k_df_buf, int64_t df_kv_byte_off, int64_t df_kv_f16_elems,
                                      PmBuffer v_df_buf,
                                      PmBuffer part_out_buf, PmBuffer part_ml_buf,
                                      PmBuffer out_f32_buf,
                                      PmBuffer xq_buf, PmBuffer xd_buf, PmBuffer xs_buf) {
    PmKernel k_fa = pm_m5_kernels[PM_M5_K_DFLASH_ATTN_FA2];
    PmKernel k_rd = pm_m5_kernels[PM_M5_K_DFLASH_ATTN_REDUCE];
    if (!k_fa || (n_splits > 1 && !k_rd)) {
        pthread_mutex_lock(&pm_m5_mu);
        PmStatus s1 = k_fa ? PM_OK : pm_m5_get_kernel_locked(PM_M5_K_DFLASH_ATTN_FA2, &k_fa);
        PmStatus s2 = (s1 == PM_OK && n_splits > 1 && !k_rd) ? pm_m5_get_kernel_locked(PM_M5_K_DFLASH_ATTN_REDUCE, &k_rd) : s1;
        pthread_mutex_unlock(&pm_m5_mu);
        if (s2 != PM_OK) return s2;
    }
    int n_halves = (n_tok + 7) >> 3;
    int64_t items = (int64_t)n_halves * 8 * n_splits;
    int q_dim = 32 * 128, df_kv_dim = 8 * 128, q_blocks = n_tok * 32;
    int fuse_i8 = (n_splits == 1 && emit_i8) ? 1 : 0;
    PmArg args[17] = {
        { PM_ARG_INT,  n_tok,    0.0, NULL,         0,              0 },
        { PM_ARG_INT,  n_splits, 0.0, NULL,         0,              0 },
        { PM_ARG_INT,  pos0,     0.0, NULL,         0,              0 },
        { PM_ARG_INT,  swa_win,  0.0, NULL,         0,              0 },
        { PM_ARG_INT,  kv_cap,   0.0, NULL,         0,              0 },
        { PM_ARG_INT,  fuse_i8,  0.0, NULL,         0,              0 },
        { PM_ARG_VIEW, 0,        0.0, q_f16_buf,    0,              (int64_t)n_tok * q_dim },
        { PM_ARG_VIEW, 0,        0.0, k_blk_buf,    0,              (int64_t)32 * df_kv_dim },
        { PM_ARG_VIEW, 0,        0.0, v_blk_buf,    0,              (int64_t)32 * df_kv_dim },
        { PM_ARG_VIEW, 0,        0.0, k_df_buf,     df_kv_byte_off, df_kv_f16_elems },
        { PM_ARG_VIEW, 0,        0.0, v_df_buf,     df_kv_byte_off, df_kv_f16_elems },
        { PM_ARG_VIEW, 0,        0.0, part_out_buf, 0,              n_splits > 1 ? (int64_t)n_tok * 32 * n_splits * 128 : 1 },
        { PM_ARG_VIEW, 0,        0.0, part_ml_buf,  0,              n_splits > 1 ? (int64_t)n_tok * 32 * n_splits * 2 : 1 },
        { PM_ARG_VIEW, 0,        0.0, out_f32_buf,  0,              (n_splits == 1 && !fuse_i8) ? (int64_t)n_tok * q_dim : 1 },
        { PM_ARG_VIEW, 0,        0.0, xq_buf,       0,              fuse_i8 ? (int64_t)n_tok * q_dim : 1 },
        { PM_ARG_VIEW, 0,        0.0, xd_buf,       0,              fuse_i8 ? q_blocks : 1 },
        { PM_ARG_VIEW, 0,        0.0, xs_buf,       0,              fuse_i8 ? q_blocks : 1 }
    };
    PmStatus st = pm_launch(batch, k_fa, items, 128, 128, args, 17);
    if (st != PM_OK || n_splits <= 1) return st;

    pm_barrier(batch);
    int tot_h = n_tok * 32;
    PmArg rargs[9] = {
        { PM_ARG_INT,  tot_h,    0.0, NULL,         0, 0 },
        { PM_ARG_INT,  n_splits, 0.0, NULL,         0, 0 },
        { PM_ARG_INT,  emit_i8,  0.0, NULL,         0, 0 },
        { PM_ARG_VIEW, 0,        0.0, part_out_buf, 0, (int64_t)tot_h * n_splits * 128 },
        { PM_ARG_VIEW, 0,        0.0, part_ml_buf,  0, (int64_t)tot_h * n_splits * 2 },
        { PM_ARG_VIEW, 0,        0.0, out_f32_buf,  0, emit_i8 ? 1 : (int64_t)n_tok * q_dim },
        { PM_ARG_VIEW, 0,        0.0, xq_buf,       0, emit_i8 ? (int64_t)n_tok * q_dim : 1 },
        { PM_ARG_VIEW, 0,        0.0, xd_buf,       0, emit_i8 ? q_blocks : 1 },
        { PM_ARG_VIEW, 0,        0.0, xs_buf,       0, emit_i8 ? q_blocks : 1 }
    };
    return pm_launch(batch, k_rd, (tot_h + 3) >> 2, 128, 128, rargs, 9);
}

PmStatus pm_m5_encode_mm_i8_i4_tm64_off(PmBatch batch, int rows, int cols, int n_tok,
                                        PmBuffer w_buf, int64_t wq_off, int64_t wdm_off,
                                        PmBuffer xq_buf, PmBuffer xd_buf, PmBuffer xs_buf,
                                        PmBuffer out_f32_buf, int64_t out_byte_off) {
    if (!batch || !w_buf || !xq_buf || !xd_buf || !xs_buf || !out_f32_buf ||
        rows <= 0 || (rows & 63) != 0 || cols < 128 || (cols & 127) != 0 || n_tok <= 0) {
        note("pm_m5_encode_mm_i8_i4_tm64: malformed arguments (rows=%d cols=%d n_tok=%d)", rows, cols, n_tok);
        return PM_ARGUMENT;
    }
    int kidx = 0, lanes = 128, sub_m = 64;
    int64_t items = 0;
    if (n_tok <= 8) {
        kidx = PM_M5_K_I8_I4_8X32_TM64;
        lanes = 64; sub_m = 8;
        items = rows >> 5;
    } else if (n_tok <= 16 && rows <= 16384) {
        kidx = PM_M5_K_I8_I4_16X32_TM64;
        lanes = 64; sub_m = 16;
        items = rows >> 5;
    } else if (n_tok <= 16) {
        kidx = PM_M5_K_I8_I4_16X64_TM64;
        lanes = 128; sub_m = 16;
        items = rows >> 6;
    } else if (n_tok <= 32) {
        kidx = PM_M5_K_I8_I4_32X64_TM64;
        lanes = 128; sub_m = 32;
        items = (int64_t)((n_tok + 31) >> 5) * (int64_t)(rows >> 6);
    } else {
        kidx = PM_M5_K_I8_I4_64X64_TM64;
        lanes = 128; sub_m = 64;
        items = (int64_t)((n_tok + 63) >> 6) * (int64_t)(rows >> 6);
    }
    PmKernel kern = pm_m5_kernels[kidx];
    if (!kern) {
        pthread_mutex_lock(&pm_m5_mu);
        PmStatus kst = pm_m5_get_kernel_locked(kidx, &kern);
        pthread_mutex_unlock(&pm_m5_mu);
        if (kst != PM_OK) return kst;
    }
    int bpr128 = cols >> 7;
    int pad_m = ((n_tok + sub_m - 1) / sub_m) * sub_m;
    PmArg args[9] = {
        { PM_ARG_INT,  rows,  0.0, NULL,        0,            0 },
        { PM_ARG_INT,  cols,  0.0, NULL,        0,            0 },
        { PM_ARG_INT,  n_tok, 0.0, NULL,        0,            0 },
        { PM_ARG_VIEW, 0,     0.0, w_buf,       wq_off,       (int64_t)rows * (cols >> 1) },
        { PM_ARG_VIEW, 0,     0.0, w_buf,       wdm_off,      (int64_t)rows * bpr128 },
        { PM_ARG_VIEW, 0,     0.0, xq_buf,      0,            (int64_t)pad_m * cols },
        { PM_ARG_VIEW, 0,     0.0, xd_buf,      0,            (int64_t)n_tok * bpr128 },
        { PM_ARG_VIEW, 0,     0.0, xs_buf,      0,            (int64_t)n_tok * bpr128 },
        { PM_ARG_VIEW, 0,     0.0, out_f32_buf, out_byte_off, (int64_t)n_tok * rows }
    };
    return pm_launch(batch, kern, items, lanes, lanes, args, 9);
}

PmStatus pm_m5_encode_mm_i8_i4_tm64(PmBatch batch, int rows, int cols, int n_tok,
                                    PmBuffer w_buf, int64_t wq_off, int64_t wdm_off,
                                    PmBuffer xq_buf, PmBuffer xd_buf, PmBuffer xs_buf,
                                    PmBuffer out_f32_buf) {
    return pm_m5_encode_mm_i8_i4_tm64_off(batch, rows, cols, n_tok, w_buf, wq_off, wdm_off,
                                          xq_buf, xd_buf, xs_buf, out_f32_buf, 0);
}

PmStatus pm_m5_encode_cvt_f32_bf16(PmBatch batch, int n_tok, int cols, PmBuffer x_f32_buf, PmBuffer xb_tmp_buf) {
    if (!batch || !x_f32_buf || !xb_tmp_buf || cols < 32 || (cols & 31) != 0 || n_tok <= 0) return PM_ARGUMENT;
    PmKernel k_cvt = pm_m5_kernels[PM_M5_K_CVT_F32_BF16];
    if (!k_cvt) {
        pthread_mutex_lock(&pm_m5_mu);
        PmStatus st = pm_m5_get_kernel_locked(PM_M5_K_CVT_F32_BF16, &k_cvt);
        pthread_mutex_unlock(&pm_m5_mu);
        if (st != PM_OK) return st;
    }
    int64_t tot = (int64_t)n_tok * cols;
    int64_t count4 = tot >> 2;
    PmArg cargs[3] = {
        { PM_ARG_INT,  count4, 0.0, NULL,       0, 0 },
        { PM_ARG_VIEW, 0,      0.0, x_f32_buf,  0, count4 },
        { PM_ARG_VIEW, 0,      0.0, xb_tmp_buf, 0, tot }
    };
    return pm_launch(batch, k_cvt, (count4 + 127) >> 7, 128, 128, cargs, 3);
}

PmStatus pm_m5_encode_mm_bf16_tm32_raw(PmBatch batch, int rows, int cols, int n_tok,
                                       PmBuffer w_buf, int64_t w_off,
                                       PmBuffer xb_tmp_buf, PmBuffer out_f32_buf) {
    if (!batch || !w_buf || !xb_tmp_buf || !out_f32_buf ||
        rows <= 0 || (rows & 31) != 0 || cols < 32 || (cols & 31) != 0 || n_tok <= 0) return PM_ARGUMENT;
    PmKernel k_mm = pm_m5_kernels[PM_M5_K_BF16_16X32_TM32];
    if (!k_mm) {
        pthread_mutex_lock(&pm_m5_mu);
        PmStatus st = pm_m5_get_kernel_locked(PM_M5_K_BF16_16X32_TM32, &k_mm);
        pthread_mutex_unlock(&pm_m5_mu);
        if (st != PM_OK) return st;
    }
    int pad_m = ((n_tok + 15) >> 4) << 4;
    int64_t items = (int64_t)((n_tok + 15) >> 4) * (int64_t)(rows >> 5);
    PmArg args[6] = {
        { PM_ARG_INT,  rows,  0.0, NULL,        0,     0 },
        { PM_ARG_INT,  cols,  0.0, NULL,        0,     0 },
        { PM_ARG_INT,  n_tok, 0.0, NULL,        0,     0 },
        { PM_ARG_VIEW, 0,     0.0, w_buf,       w_off, (int64_t)rows * cols },
        { PM_ARG_VIEW, 0,     0.0, xb_tmp_buf,  0,     (int64_t)pad_m * cols },
        { PM_ARG_VIEW, 0,     0.0, out_f32_buf, 0,     (int64_t)n_tok * rows }
    };
    return pm_launch(batch, k_mm, items, 64, 64, args, 6);
}

PmStatus pm_m5_encode_mm_bf16_tm32(PmBatch batch, int rows, int cols, int n_tok,
                                   PmBuffer w_buf, int64_t w_off,
                                   PmBuffer x_f32_buf, PmBuffer xb_tmp_buf, PmBuffer out_f32_buf) {
    if (!batch || !w_buf || !x_f32_buf || !xb_tmp_buf || !out_f32_buf ||
        rows <= 0 || (rows & 31) != 0 || cols < 32 || (cols & 31) != 0 || n_tok <= 0) {
        note("pm_m5_encode_mm_bf16_tm32: malformed arguments");
        return PM_ARGUMENT;
    }
    PmStatus cst = pm_m5_encode_cvt_f32_bf16(batch, n_tok, cols, x_f32_buf, xb_tmp_buf);
    if (cst != PM_OK) return cst;
    pm_barrier(batch);
    return pm_m5_encode_mm_bf16_tm32_raw(batch, rows, cols, n_tok, w_buf, w_off, xb_tmp_buf, out_f32_buf);
}

PmStatus pm_m5_encode_logits_softcap_topk(PmBatch batch, int n_tok, int vocab_size, int top_k, int write_logits,
                                          float logit_scale, float softcap,
                                          PmBuffer logits_buf, PmBuffer top_ids_buf, PmBuffer top_vals_buf) {
    if (!batch || !logits_buf || !top_ids_buf || !top_vals_buf || n_tok <= 0 || vocab_size <= 0) return PM_ARGUMENT;
    PmKernel kern = pm_m5_kernels[PM_M5_K_LOGITS_TOPK];
    if (!kern) {
        pthread_mutex_lock(&pm_m5_mu);
        PmStatus st = pm_m5_get_kernel_locked(PM_M5_K_LOGITS_TOPK, &kern);
        pthread_mutex_unlock(&pm_m5_mu);
        if (st != PM_OK) return st;
    }
    PmArg args[8] = {
        { PM_ARG_INT,  vocab_size,          0.0,                 NULL,         0, 0 },
        { PM_ARG_INT,  top_k,               0.0,                 NULL,         0, 0 },
        { PM_ARG_INT,  write_logits,        0.0,                 NULL,         0, 0 },
        { PM_ARG_F32,  0,                   (double)logit_scale, NULL,         0, 0 },
        { PM_ARG_F32,  0,                   (double)softcap,     NULL,         0, 0 },
        { PM_ARG_VIEW, 0,                   0.0,                 logits_buf,   0, (int64_t)n_tok * vocab_size },
        { PM_ARG_VIEW, 0,                   0.0,                 top_ids_buf,  0, (int64_t)n_tok * 16 },
        { PM_ARG_VIEW, 0,                   0.0,                 top_vals_buf, 0, (int64_t)n_tok * 16 }
    };
    return pm_launch(batch, kern, n_tok, 256, 256, args, 8);
}

PmStatus pm_m5_encode_postnorm_res_prenorm_i8(PmBatch batch, int n_tok, int dim, int tap_slot, int do_prenorm,
                                              float post_eps, float pre_eps,
                                              PmBuffer x_in, PmBuffer w_buf, int64_t post_w_off, int64_t pre_w_off,
                                              PmBuffer res_in, PmBuffer res_out, PmBuffer taps_b, int64_t taps_off, int64_t taps_cnt,
                                              PmBuffer xq_buf, PmBuffer xd_buf, PmBuffer xs_buf) {
    PmKernel kern = pm_m5_kernels[PM_M5_K_POSTNORM_I8];
    if (!kern) {
        pthread_mutex_lock(&pm_m5_mu);
        PmStatus kst = pm_m5_get_kernel_locked(PM_M5_K_POSTNORM_I8, &kern);
        pthread_mutex_unlock(&pm_m5_mu);
        if (kst != PM_OK) return kst;
    }
    int bpr = dim >> 7;
    PmArg args[14] = {
        { PM_ARG_INT,  dim,        0.0,            NULL,    0,          0 },
        { PM_ARG_INT,  tap_slot,   0.0,            NULL,    0,          0 },
        { PM_ARG_INT,  do_prenorm, 0.0,            NULL,    0,          0 },
        { PM_ARG_F32,  0,          (double)post_eps, NULL,  0,          0 },
        { PM_ARG_F32,  0,          (double)pre_eps,  NULL,  0,          0 },
        { PM_ARG_VIEW, 0,          0.0,            x_in,    0,          (int64_t)n_tok * dim },
        { PM_ARG_VIEW, 0,          0.0,            w_buf,   post_w_off, dim },
        { PM_ARG_VIEW, 0,          0.0,            res_in,  0,          (int64_t)n_tok * dim },
        { PM_ARG_VIEW, 0,          0.0,            res_out, 0,          (int64_t)n_tok * dim },
        { PM_ARG_VIEW, 0,          0.0,            taps_b,  taps_off,   taps_cnt },
        { PM_ARG_VIEW, 0,          0.0,            w_buf,   pre_w_off,  dim },
        { PM_ARG_VIEW, 0,          0.0,            xq_buf,  0,          do_prenorm ? (int64_t)n_tok * dim : 1 },
        { PM_ARG_VIEW, 0,          0.0,            xd_buf,  0,          do_prenorm ? (int64_t)n_tok * bpr : 1 },
        { PM_ARG_VIEW, 0,          0.0,            xs_buf,  0,          do_prenorm ? (int64_t)n_tok * bpr : 1 }
    };
    return pm_launch(batch, kern, n_tok, 256, 256, args, 14);
}

PmStatus pm_m5_encode_swiglu_f32_i8(PmBatch batch, int ff_blocks, int interleaved_h,
                                    PmBuffer w13_buf, PmBuffer xq_buf, PmBuffer xd_buf, PmBuffer xs_buf) {
    PmKernel kern = pm_m5_kernels[PM_M5_K_SWIGLU_I8];
    if (!kern) {
        pthread_mutex_lock(&pm_m5_mu);
        PmStatus kst = pm_m5_get_kernel_locked(PM_M5_K_SWIGLU_I8, &kern);
        pthread_mutex_unlock(&pm_m5_mu);
        if (kst != PM_OK) return kst;
    }
    int n_tok = ff_blocks / (interleaved_h >> 7);
    PmArg args[6] = {
        { PM_ARG_INT,  ff_blocks,     0.0, NULL,    0, 0 },
        { PM_ARG_INT,  interleaved_h, 0.0, NULL,    0, 0 },
        { PM_ARG_VIEW, 0,             0.0, w13_buf, 0, (int64_t)n_tok * (2 * interleaved_h) },
        { PM_ARG_VIEW, 0,             0.0, xq_buf,  0, (int64_t)ff_blocks * 128 },
        { PM_ARG_VIEW, 0,             0.0, xd_buf,  0, ff_blocks },
        { PM_ARG_VIEW, 0,             0.0, xs_buf,  0, ff_blocks }
    };
    return pm_launch(batch, kern, (ff_blocks + 3) / 4, 128, 128, args, 6);
}

PmStatus pm_m5_tensorops_selftest(PmM5SelfTestReport *report, int force_rerun) {
    PmDeviceInfo dinfo;
    PmStatus ost = pm_open(&dinfo);
    if (ost != PM_OK) {
        if (report) memset(report, 0, sizeof *report);
        return ost;
    }

    const char *ff_env = getenv("PSIONIC_METAL_SELFTEST_FORCE_FAIL");
    int cur_ff = (ff_env && atoi(ff_env) != 0) ? 1 : 0;

    pthread_mutex_lock(&pm_m5_mu);
    if (pm_m5_selftest_done && !force_rerun && cur_ff == pm_m5_last_force_fail) {
        if (report) *report = pm_m5_cached_report;
        pthread_mutex_unlock(&pm_m5_mu);
        return PM_OK;
    }

    PmM5SelfTestReport rep;
    memset(&rep, 0, sizeof rep);
    pm_m5_last_force_fail = cur_ff;

    int has_m4_os = 0;
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) has_m4_os = 1;
#endif
    if (dinfo.apple_family < 10 || !has_m4_os) {
        rep.supported = 0;
        rep.skipped = 1;
        rep.verified = 0;
        snprintf(rep.detail, sizeof rep.detail, "skipped (apple_family=%d, metal4=%d)", dinfo.apple_family, has_m4_os);
        pm_m5_cached_report = rep;
        pm_m5_selftest_done = 1;
        if (report) *report = rep;
        pthread_mutex_unlock(&pm_m5_mu);
        return PM_OK;
    }

    rep.supported = 1;
    double comp_ms = 0.0;
    PmStatus kst = pm_m5_ensure_selftest_kernels_locked(&comp_ms);
    rep.compile_ms = comp_ms;
    if (kst != PM_OK) {
        rep.verified = 0;
        snprintf(rep.detail, sizeof rep.detail, "M5 TensorOps compile failed: %s", pm_log());
        note("M5 TensorOps startup self-test FAILED during pipeline build (%s): disabling M5 matmul2d tensor ops; falling back to simdgroup kernels",
             rep.detail);
        pm_m5_cached_report = rep;
        pm_m5_selftest_done = 1;
        if (report) *report = rep;
        pthread_mutex_unlock(&pm_m5_mu);
        return PM_OK;
    }

    /* Measure on-device self-test execution (encode + GPU run + CPU parity verification) separately from host VM alloc/free. */
    const size_t scr_bytes = 320u * 1024u;
    rep.scratch_bytes = scr_bytes;
    PmBuffer scr = NULL;
    PmStatus ast = pm_alloc(scr_bytes, &scr);
    if (ast != PM_OK) {
        rep.exec_ms = 0.0;
        rep.verified = 0;
        snprintf(rep.detail, sizeof rep.detail, "M5 TensorOps scratch alloc refused: %s", pm_log());
        note("M5 TensorOps startup self-test FAILED (%s): disabling M5 matmul2d tensor ops; falling back to simdgroup kernels",
             rep.detail);
        pm_m5_cached_report = rep;
        pm_m5_selftest_done = 1;
        if (report) *report = rep;
        pthread_mutex_unlock(&pm_m5_mu);
        return PM_OK;
    }

    uint8_t *base = (uint8_t *)pm_contents(scr);
    const int64_t off_status = 0;            /* 64 B */
    const int64_t off_i8_xq  = 256;          /* 16 * 64 = 1024 B */
    const int64_t off_i8_xd  = 1280;         /* 32 * 2 = 64 B */
    const int64_t off_i8_xs  = 1536;         /* 32 * 4 = 128 B */
    const int64_t off_i8_wq  = 1792;         /* 64 * 64 = 4096 B */
    const int64_t off_i4_wq  = 5888;         /* 64 * 32 = 2048 B */
    const int64_t off_i_wd   = 7936;         /* 128 * 2 = 256 B */
    const int64_t off_i_wm   = 8192;         /* 128 * 2 = 256 B */
    const int64_t off_out_i8 = 8448;         /* 16 * 64 * 4 = 4096 B */
    const int64_t off_out_i4 = 12544;        /* 16 * 64 * 4 = 4096 B */

    const int M = 40, N = 72, K = 256;
    const int64_t off_x_f32  = 16640;        /* 40 * 256 * 4 = 40960 B */
    const int64_t off_xh     = 57600;        /* 40 * 256 * 2 = 20480 B */
    const int64_t off_sf     = 78080;        /* 40 * 8 = 320 B */
    const int64_t off_w_bf16 = 78592;        /* 72 * 256 * 2 = 36864 B */
    const int64_t off_w_q8q  = 115456;       /* 72 * 256 = 18432 B */
    const int64_t off_w_q8d  = 133888;       /* 72 * 8 * 2 = 1152 B */
    const int64_t off_w_q4k  = 135168;       /* 72 * 144 = 10368 B */
    const int64_t off_w_q6k  = 145664;       /* 72 * 210 = 15120 B */
    const int64_t off_w_q4s4 = 161024;       /* 18 * 148 * 4 = 10656 B */
    const int64_t off_y_base = 172032;       /* 10 * (40 * 72 * 4 = 11520 B) = 115200 B (end = 287232 < 327680) */
    const int64_t y_stride   = (int64_t)M * N * 4;

    /* Populate int8 / int4b test inputs (power-of-two scales -> 100% bit-exact float fma). */
    int8_t   *i8_xq = (int8_t *)(base + off_i8_xq);
    uint16_t *i8_xd = (uint16_t *)(base + off_i8_xd);
    float    *i8_xs = (float *)(base + off_i8_xs);
    int8_t   *i8_wq = (int8_t *)(base + off_i8_wq);
    uint8_t  *i4_wq = (uint8_t *)(base + off_i4_wq);
    uint16_t *i_wd  = (uint16_t *)(base + off_i_wd);
    uint16_t *i_wm  = (uint16_t *)(base + off_i_wm);
    for (int t = 0; t < 16; t++) {
        for (int g = 0; g < 2; g++) {
            int ssum = 0;
            for (int l = 0; l < 32; l++) {
                int v = ((t * 13 + g * 7 + l * 5) % 31) - 15;
                i8_xq[t * 64 + g * 32 + l] = (int8_t)v;
                ssum += v;
            }
            float dx = (g == 0) ? 0.25f : 0.125f;
            i8_xd[t * 2 + g] = pm_m5_host_f32_to_f16(dx);
            i8_xs[t * 2 + g] = (float)ssum * dx;
        }
    }
    for (int r = 0; r < 64; r++) {
        for (int g = 0; g < 2; g++) {
            i_wd[r * 2 + g] = pm_m5_host_f32_to_f16((r & 1) ? 0.5f : 0.25f);
            i_wm[r * 2 + g] = pm_m5_host_f32_to_f16(0.125f);
            for (int l = 0; l < 32; l++) {
                i8_wq[r * 64 + g * 32 + l] = (int8_t)(((r * 11 + g * 3 + l * 7) % 29) - 14);
            }
            for (int p = 0; p < 16; p++) {
                int n0 = ((r * 5 + g * 9 + p * 3) % 15) - 7;
                int n1 = ((r * 7 + g * 5 + p * 11) % 15) - 7;
                i4_wq[r * 32 + g * 16 + p] = (uint8_t)(((uint32_t)n0 & 15u) | (((uint32_t)n1 & 15u) << 4u));
            }
        }
    }

    /* Populate adversarial dynamic-range activation matrix X [40, 256]:
       - Rows 0..31 (Tile 0): all unflagged exact rows (0.0/-0.0, +-2^39, uniform 2^-35, 1.0+2^-29, normal random)
       - Rows 32..39 (Tile 1): outlier fallback rows (+2^41, -2^41, mixed 1.0+2^-35, 2^-101, subnormal 0x00001000) + normal companions */
    float *x_f32 = (float *)(base + off_x_f32);
    for (int m = 0; m < M; m++) {
        float *xr = x_f32 + m * K;
        if (m == 0) {
            for (int c = 0; c < K; c++) xr[c] = (c & 1) ? pm_m5_u32_as_f32(0x80000000u) : 0.0f;
        } else if (m == 1) {
            float p39 = pm_m5_u32_as_f32(166u << 23u);
            for (int c = 0; c < K; c++) {
                float v = ((c % 5) == 0) ? p39 : (((c % 5) == 1) ? -p39 : ((float)((c % 9) - 4) * (p39 * 0.125f)));
                uint32_t vb = pm_m5_f32_as_u32(v);
                xr[c] = ((vb & 0x7FFFFFFFu) == 0u) ? v : pm_m5_u32_as_f32(vb | 0x1555u);
            }
        } else if (m == 2) {
            float m35 = pm_m5_u32_as_f32((127u - 35u) << 23u);
            for (int c = 0; c < K; c++) xr[c] = (float)(((c * 7) % 15) - 7) * m35;
        } else if (m == 3) {
            float m29 = pm_m5_u32_as_f32((127u - 29u) << 23u);
            for (int c = 0; c < K; c++) xr[c] = (c == 0) ? 1.0f : ((c == 255) ? -m29 : 0.0f);
        } else if (m == 32) {
            float p41 = pm_m5_u32_as_f32((127u + 41u) << 23u);
            for (int c = 0; c < K; c++) xr[c] = (c == 7) ? p41 : ((float)((c % 7) - 3) * 0.25f);
        } else if (m == 33) {
            float p41 = pm_m5_u32_as_f32(0x80000000u | ((127u + 41u) << 23u));
            for (int c = 0; c < K; c++) xr[c] = (c == 200) ? p41 : ((float)((c % 5) - 2) * 0.5f);
        } else if (m == 34) {
            float m35 = pm_m5_u32_as_f32((127u - 35u) << 23u);
            for (int c = 0; c < K; c++) xr[c] = (c == 0) ? 1.0f : ((c == 253) ? m35 : 0.0f);
        } else if (m == 35) {
            float m101 = pm_m5_u32_as_f32((127u - 101u) << 23u);
            for (int c = 0; c < K; c++) xr[c] = (c == 3) ? m101 : 0.0f;
        } else if (m == 36) {
            for (int c = 0; c < K; c++) xr[c] = (c == 0) ? 1.0f : ((c == 9) ? pm_m5_u32_as_f32(0x00001000u) : 0.0f);
        } else {
            for (int c = 0; c < K; c++) {
                float v = (float)(((m * 17 + c * 13 + 5) % 37) - 18) * 0.125f;
                uint32_t vb = pm_m5_f32_as_u32(v);
                xr[c] = ((vb & 0x7FFFFFFFu) == 0u) ? v : pm_m5_u32_as_f32(vb | (uint32_t)((m * 31 + c) & 0x1FFFu));
            }
        }
    }

    /* Populate synthetic Q8S and Q4_K weights [72, 256]. */
    int8_t   *w_q8q  = (int8_t *)(base + off_w_q8q);
    uint16_t *w_q8d  = (uint16_t *)(base + off_w_q8d);
    uint16_t *w_q4k  = (uint16_t *)(base + off_w_q4k);

    for (int r = 0; r < N; r++) {
        for (int c = 0; c < K; c++) {
            w_q8q[r * K + c] = (int8_t)(((r * 13 + c * 5 + 1) % 31) - 15);
        }
        for (int b = 0; b < 8; b++) w_q8d[r * 8 + b] = pm_m5_host_f32_to_f16(0.0625f * (float)((b & 3) + 1));

        uint16_t *sb4 = w_q4k + r * 72;
        uint8_t *b4 = (uint8_t *)sb4;
        sb4[0] = pm_m5_host_f32_to_f16(0.125f);
        sb4[1] = pm_m5_host_f32_to_f16(0.0625f);
        for (int i = 0; i < 12; i++) b4[4 + i] = (uint8_t)((r + i * 3 + 1) & 15);
        for (int i = 0; i < 128; i++) b4[16 + i] = (uint8_t)(((r * 7 + i * 5) & 15) | ((((r * 3 + i * 11) & 15)) << 4));
    }
    (void)off_w_bf16; (void)off_w_q6k; (void)off_w_q4s4;

    pm_commit_residency();
    const double t_wall0 = now();
    PmBatch batch = NULL;
    PmStatus bst = pm_begin(&batch);
    if (bst != PM_OK) {
        pm_free(scr);
        rep.exec_ms = (now() - t_wall0) * 1e3;
        rep.verified = 0;
        snprintf(rep.detail, sizeof rep.detail, "pm_begin failed: %s", pm_log());
        note("M5 TensorOps startup self-test FAILED (%s): disabling M5 matmul2d tensor ops; falling back to simdgroup kernels", rep.detail);
        pm_m5_cached_report = rep;
        pm_m5_selftest_done = 1;
        if (report) *report = rep;
        pthread_mutex_unlock(&pm_m5_mu);
        return PM_OK;
    }

    PmArg pargs[10] = {
        { PM_ARG_VIEW, 0, 0.0, scr, off_status, 8 },
        { PM_ARG_VIEW, 0, 0.0, scr, off_i8_xq,  16 * 64 },
        { PM_ARG_VIEW, 0, 0.0, scr, off_i8_xd,  32 },
        { PM_ARG_VIEW, 0, 0.0, scr, off_i8_xs,  32 },
        { PM_ARG_VIEW, 0, 0.0, scr, off_i8_wq,  64 * 64 },
        { PM_ARG_VIEW, 0, 0.0, scr, off_i4_wq,  64 * 32 },
        { PM_ARG_VIEW, 0, 0.0, scr, off_i_wd,   128 },
        { PM_ARG_VIEW, 0, 0.0, scr, off_i_wm,   128 },
        { PM_ARG_VIEW, 0, 0.0, scr, off_out_i8, 16 * 64 },
        { PM_ARG_VIEW, 0, 0.0, scr, off_out_i4, 16 * 64 }
    };
    bst = pm_launch(batch, pm_m5_kernels[PM_M5_K_PROBE], 1, 128, 128, pargs, 10);
    if (bst == PM_OK) bst = pm_m5_encode_cvt_tf32_f16(batch, M, K, scr, off_x_f32, scr, off_xh, scr, off_sf);
    if (bst == PM_OK) pm_barrier(batch);

    const PmM5WeightKind kinds[2] = { PM_M5_WT_Q8S, PM_M5_WT_Q4_K };
    const int64_t w1_offs[2] = { off_w_q8q, off_w_q4k };
    const int64_t w1_cnts[2] = { (N * K) / 4, N * 72 };
    const int ref_slots[2]   = { 1, 2 };
    for (int ki = 0; ki < 2 && bst == PM_OK; ki++) {
        PmBuffer w2b = (kinds[ki] == PM_M5_WT_Q8S) ? scr : NULL;
        int64_t  w2o = (kinds[ki] == PM_M5_WT_Q8S) ? off_w_q8d : 0;
        int64_t  w2c = (kinds[ki] == PM_M5_WT_Q8S) ? (N * 8) : 0;
        PmKernel k_fast = pm_m5_kernels[PM_M5_K_MM_BASE + (int)kinds[ki] * 4 + 1]; /* NB=32 */
        PmKernel k_ref  = pm_m5_kernels[PM_M5_K_REF_BASE + ref_slots[ki]];          /* NB=32 FORCE_F32 */
        bst = pm_m5_encode_mm_raw(batch, k_fast, 32, N, K, M, scr, w1_offs[ki], w1_cnts[ki], w2b, w2o, w2c,
                                  scr, off_x_f32, scr, off_xh, scr, off_sf, scr, off_y_base + (ki * 2 + 0) * y_stride);
        if (bst == PM_OK) {
            bst = pm_m5_encode_mm_raw(batch, k_ref, 32, N, K, M, scr, w1_offs[ki], w1_cnts[ki], w2b, w2o, w2c,
                                      scr, off_x_f32, scr, off_xh, scr, off_sf, scr, off_y_base + (ki * 2 + 1) * y_stride);
        }
    }

    const double encode_ms = (now() - t_wall0) * 1e3;
    double gpu_sec = 0.0;
    if (bst == PM_OK) bst = pm_wait(batch, &gpu_sec);
    else pm_abort(batch);
    rep.gpu_ms = gpu_sec * 1e3;
    const double t_ver0 = now();

    int fail_code = 0;
    char fail_msg[192] = {0};
    if (bst != PM_OK) {
        fail_code = 1;
        snprintf(fail_msg, sizeof fail_msg, "command buffer error: %s", pm_log());
    } else {
        const uint32_t *st_words = (const uint32_t *)(base + off_status);
        if (st_words[0] != 0u) {
            fail_code = 2;
            snprintf(fail_msg, sizeof fail_msg, "cooperative-tensor layout probe mask=0x%x (cov=%u/%u/%u/%u)",
                     st_words[0], st_words[1], st_words[2], st_words[3], st_words[4]);
        }
        /* Verify int8*int8 and int8*int4b_format bit-exact parity against scalar integer reference. */
        const float *out_i8 = (const float *)(base + off_out_i8);
        const float *out_i4 = (const float *)(base + off_out_i4);
        for (int t = 0; t < 16 && !fail_code; t++) {
            for (int r = 0; r < 64 && !fail_code; r++) {
                float ref8 = 0.0f, ref4 = 0.0f;
                for (int g = 0; g < 2; g++) {
                    int32_t acc8 = 0, acc4 = 0;
                    for (int l = 0; l < 32; l++) {
                        int xv = (int)i8_xq[t * 64 + g * 32 + l];
                        acc8 += xv * (int)i8_wq[r * 64 + g * 32 + l];
                        uint8_t wb = i4_wq[r * 32 + g * 16 + (l >> 1)];
                        int nib = (l & 1) ? ((int)(wb >> 4u) & 15) : ((int)wb & 15);
                        if (nib >= 8) nib -= 16;
                        acc4 += xv * nib;
                    }
                    float dx = pm_m5_host_f16_to_f32(i8_xd[t * 2 + g]);
                    float dw = pm_m5_host_f16_to_f32(i_wd[r * 2 + g]);
                    float wm = pm_m5_host_f16_to_f32(i_wm[r * 2 + g]);
                    ref8 += (float)acc8 * (dx * dw);
                    ref4 += (float)acc4 * (dx * dw) - i8_xs[t * 2 + g] * wm;
                }
                if (pm_m5_f32_as_u32(out_i8[t * 64 + r]) != pm_m5_f32_as_u32(ref8) ||
                    pm_m5_f32_as_u32(out_i4[t * 64 + r]) != pm_m5_f32_as_u32(ref4)) {
                    fail_code = 3;
                    snprintf(fail_msg, sizeof fail_msg, "int8/int4b matmul2d mismatch at (%d,%d)", t, r);
                }
            }
        }

        /* Verify row outlier flags xf[0..31] == 0 and xf[32..36] == 1. */
        const uint32_t *sf_u32 = (const uint32_t *)(base + off_sf);
        for (int m = 0; m < M && !fail_code; m++) {
            uint32_t want_xf = (m >= 32 && m <= 36) ? 1u : 0u;
            if (sf_u32[m * 2 + 1] != want_xf) {
                fail_code = 4;
                snprintf(fail_msg, sizeof fail_msg, "cvt_tf32_f16 outlier flag xf[%d]=%u (expected %u)",
                         m, sf_u32[m * 2 + 1], want_xf);
            }
        }

        /* Inject synthetic mismatch when PSIONIC_METAL_SELFTEST_FORCE_FAIL=1 is active. */
        if (cur_ff) {
            uint32_t *y0 = (uint32_t *)(base + off_y_base);
            y0[0] ^= 0x00400000u;
            rep.fault_injected = 1;
        }

        /* Verify 100% bitwise equality (0 ULP) between tf32->f16 + outlier fallback and f32 matmul2d across all 5 weight formats,
           plus scalar reference agreement on Q8S. */
        for (int ki = 0; ki < 2 && !fail_code; ki++) {
            const uint32_t *yf = (const uint32_t *)(base + off_y_base + (ki * 2 + 0) * y_stride);
            const uint32_t *yr = (const uint32_t *)(base + off_y_base + (ki * 2 + 1) * y_stride);
            for (int i = 0; i < M * N; i++) {
                if (yf[i] != yr[i]) {
                    fail_code = 5 + ki;
                    snprintf(fail_msg, sizeof fail_msg, "tf32->f16 bitwise mismatch on wkind=%d idx=%d (got=0x%08x ref=0x%08x%s)",
                             (int)kinds[ki], i, yf[i], yr[i], cur_ff ? ", fault_injected=1" : "");
                    break;
                }
            }
        }
        if (!fail_code) {
            const float *yq8 = (const float *)(base + off_y_base + (0 * 2 + 0) * y_stride);
            for (int m = 0; m < 8 && !fail_code; m++) {
                for (int r = 0; r < N && !fail_code; r++) {
                    double ref = 0.0;
                    for (int c = 0; c < K; c++) {
                        uint32_t xb = pm_m5_f32_as_u32(x_f32[m * K + c]) & 0xFFFFE000u;
                        float xt = pm_m5_u32_as_f32(xb);
                        float sc = pm_m5_host_f16_to_f32(w_q8d[r * 8 + (c >> 5)]);
                        float wv = pm_m5_host_f16_to_f32(pm_m5_host_f32_to_f16((float)w_q8q[r * K + c] * sc));
                        ref += (double)xt * (double)wv;
                    }
                    double got = (double)yq8[m * N + r];
                    double tol = 1e-5 * (fabs(ref) + 1.0);
                    if (!(fabs(got - ref) <= tol)) {
                        fail_code = 12;
                        snprintf(fail_msg, sizeof fail_msg, "Q8S scalar oracle drift at (%d,%d): got=%g ref=%g", m, r, got, ref);
                    }
                }
            }
        }
    }

    const double verify_ms = (now() - t_ver0) * 1e3;
    const double wall_ms = (now() - t_wall0) * 1e3;
    rep.exec_ms = encode_ms + rep.gpu_ms + verify_ms;
    pm_free(scr);

    if (fail_code != 0) {
        rep.verified = 0;
        snprintf(rep.detail, sizeof rep.detail, "%s", fail_msg);
        note("M5 TensorOps startup self-test FAILED (code=%d, exec=%.3f ms, gpu=%.3f ms, wall=%.3f ms: %s): "
             "disabling M5 matmul2d tensor ops; falling back to simdgroup kernels",
             fail_code, rep.exec_ms, rep.gpu_ms, wall_ms, fail_msg);
    } else {
        rep.verified = 1;
        snprintf(rep.detail, sizeof rep.detail,
                 "verified bit-exact on %s (exec=%.3f ms, gpu=%.3f ms, wall=%.3f ms, compile=%.3f ms, scratch=%zu KiB)",
                 dinfo.name, rep.exec_ms, rep.gpu_ms, wall_ms, rep.compile_ms, rep.scratch_bytes / 1024u);
    }

    pm_m5_cached_report = rep;
    pm_m5_selftest_done = 1;
    if (report) *report = rep;
    pthread_mutex_unlock(&pm_m5_mu);
    return PM_OK;
}

int pm_m5_tensorops_verified(void) {
    PmM5SelfTestReport rep;
    if (pm_m5_tensorops_selftest(&rep, 0) != PM_OK) return 0;
    return rep.verified;
}

static const char PM_ROOFLINE_MSL_SOURCE[] =
"#include <metal_stdlib>\n"
"#if __METAL_VERSION__ >= 400\n"
"#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
"#endif\n"
"using namespace metal;\n"
"\n"
"kernel void pm_roofline_gemm_sg(\n"
"        device const half *A [[buffer(0)]],\n"
"        device const half *B [[buffer(1)]],\n"
"        device float      *C [[buffer(2)]],\n"
"        constant uint32_t &N [[buffer(3)]],\n"
"        uint2 tgid [[threadgroup_position_in_grid]],\n"
"        uint  tid  [[thread_index_in_threadgroup]],\n"
"        uint  sg   [[simdgroup_index_in_threadgroup]]) {\n"
"    const uint rb = tgid.y * 64u;\n"
"    const uint ra = tgid.x * 64u;\n"
"    if (rb >= N || ra >= N) return;\n"
"    threadgroup half tg_a[64 * 32];\n"
"    threadgroup half tg_b[64 * 32];\n"
"    const uint sgr = (sg >> 1u) * 32u;\n"
"    const uint sgc = (sg & 1u) * 32u;\n"
"    simdgroup_matrix<float, 8, 8> acc[4][4];\n"
"    for (int i = 0; i < 4; i++) {\n"
"        for (int j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    }\n"
"    for (uint k0 = 0u; k0 < N; k0 += 32u) {\n"
"        for (uint u = tid; u < 512u; u += 128u) {\n"
"            uint r = u >> 3u, c4 = (u & 7u) * 4u;\n"
"            *(threadgroup half4 *)(tg_a + r * 32u + c4) = *(device const half4 *)(A + (uint64_t)(rb + r) * N + k0 + c4);\n"
"            *(threadgroup half4 *)(tg_b + r * 32u + c4) = *(device const half4 *)(B + (uint64_t)(ra + r) * N + k0 + c4);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
"            simdgroup_matrix<half, 8, 8> mA[4], mB[4];\n"
"            for (int i = 0; i < 4; i++) {\n"
"                simdgroup_load(mA[i], tg_a + (sgr + (uint)(i * 8)) * 32u + kk, 32u, ulong2(0, 0), false);\n"
"                simdgroup_load(mB[i], tg_b + (sgc + (uint)(i * 8)) * 32u + kk, 32u, ulong2(0, 0), true);\n"
"            }\n"
"            for (int i = 0; i < 4; i++) {\n"
"                for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    for (int i = 0; i < 4; i++) {\n"
"        for (int j = 0; j < 4; j++) {\n"
"            uint gr = rb + sgr + (uint)(i * 8);\n"
"            uint gc = ra + sgc + (uint)(j * 8);\n"
"            simdgroup_store(acc[i][j], C + (uint64_t)gr * N + gc, N, ulong2(0, 0), false);\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"#if __METAL_VERSION__ >= 400\n"
"kernel void pm_roofline_gemm_m5(\n"
"        device const half *A [[buffer(0)]],\n"
"        device const half *B [[buffer(1)]],\n"
"        device float      *C [[buffer(2)]],\n"
"        constant uint32_t &N [[buffer(3)]],\n"
"        uint2 tgid [[threadgroup_position_in_grid]]) {\n"
"    using namespace mpp::tensor_ops;\n"
"    const int n = (int)N;\n"
"    const int rb = (int)(tgid.y * 64u);\n"
"    const int ra = (int)(tgid.x * 64u);\n"
"    if (rb >= n || ra >= n) return;\n"
"    using TH = tensor<device half, dextents<int32_t, 2>, tensor_inline>;\n"
"    matmul2d<matmul2d_descriptor(64, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate),\n"
"             execution_simdgroups<4>> mm;\n"
"    auto cT = mm.get_destination_cooperative_tensor<TH, TH, float>();\n"
"    #pragma clang loop unroll(full)\n"
"    for (uint16_t i = 0; i < 32; i++) if (i < cT.get_capacity()) cT[i] = 0.0f;\n"
"    for (int k = 0; k < n; k += 32) {\n"
"        TH tB((device half *)(A + (uint64_t)rb * (uint64_t)n + k), dextents<int32_t, 2>(32, 64), array<int32_t, 2>({1, n}));\n"
"        TH tA((device half *)(B + (uint64_t)ra * (uint64_t)n + k), dextents<int32_t, 2>(32, 64), array<int32_t, 2>({1, n}));\n"
"        mm.run(tB, tA, cT);\n"
"    }\n"
"    tensor<device float, dextents<int32_t, 2>, tensor_inline> tD(\n"
"        C + (uint64_t)rb * (uint64_t)n + ra, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, n}));\n"
"    cT.store(tD);\n"
"}\n"
"#endif\n";

static double pm_median5(const double v[5]) {
    double a[5] = { v[0], v[1], v[2], v[3], v[4] };
    for (int i = 0; i < 5; i++) {
        for (int j = i + 1; j < 5; j++) {
            if (a[j] < a[i]) { double t = a[i]; a[i] = a[j]; a[j] = t; }
        }
    }
    return a[2];
}

PmStatus pm_probe_roofline(PmRooflineProbe *out) {
    if (!out) return PM_ARGUMENT;
    memset(out, 0, sizeof(*out));
    const double t0 = now();
    PmDeviceInfo dinfo;
    memset(&dinfo, 0, sizeof(dinfo));
    PmStatus ost = pm_open(&dinfo);
    if (ost != PM_OK) {
        snprintf(out->error, sizeof(out->error), "%s", pm_log());
        return ost;
    }
    (void)pm_memory(&dinfo);
    snprintf(out->device_name, sizeof(out->device_name), "%s", dinfo.name);

    int64_t host_ram = 0, host_wired = 0, host_comp = 0, disk_free = 0;
    pm_query_host_metrics(&host_ram, &host_wired, &host_comp, &disk_free);
    int64_t ws_bytes = (int64_t)dinfo.working_set_bytes;
    int64_t ram_cap = (host_ram > 0) ? ((host_ram * 85LL) / 100LL) : ws_bytes;
    out->usable_gpu_bytes = (ws_bytes > 0 && (ram_cap <= 0 || ws_bytes < ram_cap)) ? ws_bytes : ram_cap;
    if (out->usable_gpu_bytes <= 0) out->usable_gpu_bytes = 8589934592LL;

    int acquired_temp_lock = 0;
    pthread_mutex_lock(&pm_guard_mu);
    if (pm_heavy_master_fd < 0) {
        char holder[256];
        if (!pm_ensure_heavy_lock_locked(4294967296LL, 1, holder, sizeof(holder))) {
            pthread_mutex_unlock(&pm_guard_mu);
            note("pm_probe_roofline refused: heavy Metal lock busy (%s)", holder[0] ? holder : "contended");
            snprintf(out->error, sizeof(out->error), "%s", pm_log());
            return PM_MEMORY;
        }
        acquired_temp_lock = 1;
    }
    pthread_mutex_unlock(&pm_guard_mu);

    const int use_m5 = (dinfo.apple_family >= 10 && pm_m5_tensorops_verified() != 0) ? 1 : 0;
    PmStatus ret_st = PM_OK;

    @autoreleasepool {
        size_t copy_bytes = (out->usable_gpu_bytes >= 3221225472LL) ? (size_t)1073741824ULL : (size_t)268435456ULL;
        out->copy_bytes = (int64_t)copy_bytes;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> b_src = [device newBufferWithLength:copy_bytes options:opts];
        id<MTLBuffer> b_dst = b_src ? [device newBufferWithLength:copy_bytes options:opts] : nil;
        if (!b_src || !b_dst) {
            b_src = nil; b_dst = nil;
            note("pm_probe_roofline: failed to allocate %zu MiB copy buffers", copy_bytes >> 20);
            snprintf(out->error, sizeof(out->error), "%s", pm_log());
            ret_st = PM_MEMORY;
        } else {
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl fillBuffer:b_src range:NSMakeRange(0, copy_bytes) value:0x5Au];
                [bl fillBuffer:b_dst range:NSMakeRange(0, copy_bytes) value:0x00u];
                [bl endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            double copy_dt[5] = {0, 0, 0, 0, 0};
            for (int it = -1; it < 5 && ret_st == PM_OK; it++) {
                const double w0 = now();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                [bl copyFromBuffer:b_src sourceOffset:0 toBuffer:b_dst destinationOffset:0 size:copy_bytes];
                [bl endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    note("pm_probe_roofline: blit copy command buffer failed");
                    snprintf(out->error, sizeof(out->error), "%s", pm_log());
                    ret_st = PM_DEVICE;
                    break;
                }
                if (it >= 0) {
                    double dt = cb.GPUEndTime - cb.GPUStartTime;
                    if (!(dt > 1e-6)) dt = now() - w0;
                    copy_dt[it] = dt;
                }
            }
            b_src = nil;
            b_dst = nil;
            if (ret_st == PM_OK) {
                double med = pm_median5(copy_dt);
                out->bandwidth_gbs = (med > 1e-9) ? ((2.0 * (double)copy_bytes) / (med * 1e9)) : 0.0;
            }
        }

        if (ret_st == PM_OK) {
            NSError *err = nil;
            MTLCompileOptions *copts = [MTLCompileOptions new];
#if defined(__MAC_26_0)
            if (@available(macOS 26.0, *)) {
                if (use_m5) copts.languageVersion = MTLLanguageVersion4_0;
            }
#endif
            NSString *src_ns = [NSString stringWithUTF8String:PM_ROOFLINE_MSL_SOURCE];
            id<MTLLibrary> lib = [device newLibraryWithSource:src_ns options:copts error:&err];
            NSString *fn_name = use_m5 ? @"pm_roofline_gemm_m5" : @"pm_roofline_gemm_sg";
            id<MTLFunction> fn = lib ? [lib newFunctionWithName:fn_name] : nil;
            if (!fn && use_m5 && lib) {
                fn = [lib newFunctionWithName:@"pm_roofline_gemm_sg"];
            }
            id<MTLComputePipelineState> pso = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (!pso) {
                const char *em = (err && err.localizedDescription) ? err.localizedDescription.UTF8String : "pipeline compile failed";
                note("pm_probe_roofline: %s", em ? em : "pipeline compile failed");
                snprintf(out->error, sizeof(out->error), "%s", pm_log());
                ret_st = PM_COMPILE;
            } else {
                const bool using_m5_fn = [fn.name isEqualToString:@"pm_roofline_gemm_m5"];
                snprintf(out->gemm_source, sizeof(out->gemm_source), "%s", using_m5_fn ? "m5_matmul2d_f16" : "simdgroup_f16");
                MTLComputePipelineDescriptor *rdesc = [MTLComputePipelineDescriptor new];
                rdesc.computeFunction = fn;
                PmKernelImpl rk = { (__bridge void *)pso, pso.maxTotalThreadsPerThreadgroup, pso.staticThreadgroupMemoryLength, "" };
                PmKernel rkp = &rk;
                (void)pm_audit_descriptors_spill(@[ rdesc ], &rkp, 1, 1);
                const size_t ab_bytes = 8192ULL * 8192ULL * sizeof(uint16_t);
                const size_t c_bytes  = 8192ULL * 8192ULL * sizeof(float);
                id<MTLBuffer> bA = [device newBufferWithLength:ab_bytes options:opts];
                id<MTLBuffer> bB = bA ? [device newBufferWithLength:ab_bytes options:opts] : nil;
                id<MTLBuffer> bC = bB ? [device newBufferWithLength:c_bytes options:opts]  : nil;
                if (!bA || !bB || !bC) {
                    bA = nil; bB = nil; bC = nil;
                    note("pm_probe_roofline: failed to allocate 512 MiB GEMM buffers");
                    snprintf(out->error, sizeof(out->error), "%s", pm_log());
                    ret_st = PM_MEMORY;
                } else {
                    {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                        [bl fillBuffer:bA range:NSMakeRange(0, ab_bytes) value:0x38u];
                        [bl fillBuffer:bB range:NSMakeRange(0, ab_bytes) value:0x38u];
                        [bl fillBuffer:bC range:NSMakeRange(0, c_bytes)  value:0x00u];
                        [bl endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                    const uint32_t dims[2] = { 4096u, 8192u };
                    double tflops_out[2] = { 0.0, 0.0 };
                    for (int di = 0; di < 2 && ret_st == PM_OK; di++) {
                        uint32_t N = dims[di];
                        double g_dt[5] = {0, 0, 0, 0, 0};
                        MTLSize grid = MTLSizeMake((NSUInteger)(N / 64u), (NSUInteger)(N / 64u), 1u);
                        MTLSize tgs  = MTLSizeMake(128u, 1u, 1u);
                        for (int it = -1; it < 5; it++) {
                            const double w0 = now();
                            id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:pso];
                            [enc setBuffer:bA offset:0 atIndex:0];
                            [enc setBuffer:bB offset:0 atIndex:1];
                            [enc setBuffer:bC offset:0 atIndex:2];
                            [enc setBytes:&N length:sizeof(N) atIndex:3];
                            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            if (cb.status != MTLCommandBufferStatusCompleted) {
                                note("pm_probe_roofline: %u^3 GEMM command buffer failed", N);
                                snprintf(out->error, sizeof(out->error), "%s", pm_log());
                                ret_st = PM_DEVICE;
                                break;
                            }
                            if (it >= 0) {
                                double dt = cb.GPUEndTime - cb.GPUStartTime;
                                if (!(dt > 1e-6)) dt = now() - w0;
                                g_dt[it] = dt;
                            }
                        }
                        if (ret_st == PM_OK) {
                            double med = pm_median5(g_dt);
                            double flops = 2.0 * (double)N * (double)N * (double)N;
                            tflops_out[di] = (med > 1e-9) ? (flops / (med * 1e12)) : 0.0;
                        }
                    }
                    bA = nil; bB = nil; bC = nil;
                    out->peak_tflops_4k      = tflops_out[0];
                    out->sustained_tflops_8k = tflops_out[1];
                }
            }
        }
    }

    if (acquired_temp_lock) {
        pthread_mutex_lock(&pm_guard_mu);
        if (pm_proc_allocated_bytes < 4294967296LL) {
            pm_release_heavy_locks_locked();
        }
        pthread_mutex_unlock(&pm_guard_mu);
    }

    out->probe_ms = (now() - t0) * 1e3;
    out->ok = (ret_st == PM_OK && out->bandwidth_gbs > 0.0 && out->sustained_tflops_8k > 0.0) ? 1 : 0;
    return ret_st;
}

_Static_assert(PM_GETTER_STACK_BOUND_BYTES <= PM_BARRIER_STACK_BOUND_BYTES &&
               PM_BARRIER_STACK_BOUND_BYTES <= PM_DISPATCH_STACK_BOUND_BYTES &&
               PM_DISPATCH_STACK_BOUND_BYTES <= PM_COMPILE_STACK_BOUND_BYTES &&
               PM_COMPILE_STACK_BOUND_BYTES <= PM_SELFTEST_STACK_BOUND_BYTES,
               "Metal host stack-bound tiers must be monotonic");
_Static_assert(PM_HOST_MAX_SELF_STACK_BYTES <= PM_COMPILE_STACK_BOUND_BYTES,
               "PM_COMPILE_STACK_BOUND_BYTES must cover PM_HOST_MAX_SELF_STACK_BYTES");
