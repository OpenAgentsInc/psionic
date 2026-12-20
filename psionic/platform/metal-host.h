/* Device effects for Coax-generated Metal compute kernels (coax
   metal-compute): open the GPU, compile generated Metal Shading Language,
   allocate shared buffers, encode launches, wait. No arithmetic or scheduling
   decisions live here; Coax makes them. There is no CPU fallback: a machine
   without a Metal GPU reports PM_ABSENT, and a launch whose Coax checks
   failed reports PM_CHECK and must not be used.

   Launch ABI (coax metal-compute): buffer(0) is one constant argument block,
   the work-item count (8 bytes) and then each parameter after the work item
   in an 8-byte slot (a view takes 16: the device address of element 0, then
   the element count; an f64 is two f32, hi then lo); buffer(1) is the
   launch's two error words (failed checks, largest failing source line). */
#ifndef PSIONIC_METAL_HOST_H
#define PSIONIC_METAL_HOST_H
#include <stddef.h>
#include <stdint.h>

typedef enum {
    PM_OK = 0,
    PM_ABSENT = 1,   /* no Metal device */
    PM_COMPILE = 3,  /* the Metal compiler refused the source; see pm_log */
    PM_DEVICE = 4,   /* a command buffer failed; see pm_log */
    PM_ARGUMENT = 5, /* the host was asked for something malformed */
    PM_MEMORY = 6,   /* an allocation failed */
    PM_CHECK = 7     /* a Coax check failed inside a kernel; results are void */
} PmStatus;

#define PM_ERR PM_DEVICE

typedef void *PmBuffer; /* a shared MTLBuffer: the CPU and GPU see the same bytes */
typedef void *PmModule; /* an MTLLibrary */
typedef void *PmKernel; /* an MTLComputePipelineState */
typedef void *PmBatch;  /* one command buffer with one serial compute encoder */
typedef void *PmEvent;  /* a cross-queue MTLSharedEvent with queue-origin tracking */

typedef struct {
    char name[128];
    size_t working_set_bytes; /* recommendedMaxWorkingSetSize */
    size_t max_buffer_bytes;  /* maxBufferLength */
    size_t allocated_bytes;   /* currentAllocatedSize when asked */
    int unified_memory, apple_family; /* the highest MTLGPUFamilyAppleN supported */
} PmDeviceInfo;

/* Kernel arguments after the work item, in parameter order; the same kinds as
   the CUDA host (PcArgKind) and the device plan's DpArg. */
typedef enum { PM_ARG_INT = 0, PM_ARG_U32 = 1, PM_ARG_F32 = 2, PM_ARG_F64 = 3, PM_ARG_VIEW = 4 } PmArgKind;
typedef struct {
    PmArgKind kind;
    int64_t i;        /* INT, U32 */
    double f;         /* F32, F64 */
    PmBuffer buffer;  /* VIEW: the buffer */
    int64_t offset;   /* VIEW: byte offset of element 0 */
    int64_t count;    /* VIEW: elements */
} PmArg;

PmStatus pm_open(PmDeviceInfo *info);
const char *pm_log(void); /* the last error or compiler log */
PmStatus pm_memory(PmDeviceInfo *info);

/* Compile generated Metal (coax metal-compute output) with fast math off. */
PmStatus pm_compile(const char *source, size_t length, const char *name, PmModule *module, double *seconds);
/* Compile generated Metal with fast math enabled (FMA contraction, fast transcendentals). */
PmStatus pm_compile_fast(const char *source, size_t length, const char *name, PmModule *module, double *seconds);
PmStatus pm_kernel(PmModule module, const char *name, PmKernel *kernel);
/* Build `count` compute pipelines in parallel, backed by the module's disk binary archive cache. */
PmStatus pm_kernels_batch(PmModule module, const char *const *names, int count, PmKernel *out_kernels);
/* Release only after every batch using these objects has completed. */
PmStatus pm_kernel_free(PmKernel kernel);
PmStatus pm_unload(PmModule module);

/* Shared storage: pm_contents is the CPU address of the same bytes. */
PmStatus pm_alloc(size_t bytes, PmBuffer *buffer);
/* pm_alloc without writing the bytes first: for a buffer the caller fills
   before anything reads it. Its pages are only touched as they are written. */
PmStatus pm_alloc_unset(size_t bytes, PmBuffer *buffer);
/* Shared storage over existing memory, without a copy: bytes and length must
   be page-aligned, and the memory must outlive the buffer (a mapped model
   file, for example). The GPU reads the bytes where they are. */
PmStatus pm_wrap(void *bytes, size_t length, PmBuffer *buffer);
/* Mark a buffer read-only for subsequent batches (MTLResourceUsageRead). */
void pm_mark_readonly(PmBuffer buffer);
/* Synchronously zero [offset, offset + bytes) on GPU via MTLBlitCommandEncoder fillBuffer. */
PmStatus pm_zero_buffer(PmBuffer buffer, size_t offset, size_t bytes);
PmStatus pm_free(PmBuffer buffer);
void *pm_contents(PmBuffer buffer);

/* A batch encodes launches in order; each launch sees every earlier launch's
   writes. pm_wait commits, waits and reports the first failure: the command
   buffer's error, or the Coax checks that failed inside it. */
PmStatus pm_begin(PmBatch *batch);
/* Concurrent compute encoder: launches overlap until pm_barrier is called. */
PmStatus pm_begin_concurrent(PmBatch *batch);
void pm_barrier(PmBatch batch);
/* items work items; lanes is 1, 32 for a warp kernel (one simdgroup per
   item; block threads per threadgroup, a multiple of 32 lowered to what the
   pipeline allows), or a group kernel's size T (a multiple of 32 above 32,
   up to 1024: one threadgroup of exactly T threads per item; block is
   ignored). A group kernel of 32 threads is launched with lanes 32 and block
   32. */
PmStatus pm_launch(PmBatch batch, PmKernel kernel, int64_t items, int lanes, int block, const PmArg *args, int count);
/* Indirect threadgroup launch for group kernels (lanes > 32): reads {x, 1, 1} from indirect_buf at indirect_offset. */
PmStatus pm_launch_indirect(PmBatch batch, PmKernel kernel, int64_t max_items,
                            PmBuffer indirect_buf, int64_t indirect_offset, int lanes,
                            const PmArg *args, int count);
/* Indirect threadgroup launch supporting both group (lanes > 32) and warp/lane-1 (lanes <= 32, threadsPerThreadgroup = block) kernels. */
PmStatus pm_launch_indirect_block(PmBatch batch, PmKernel kernel, int64_t max_items,
                                  PmBuffer indirect_buf, int64_t indirect_offset, int lanes, int block,
                                  const PmArg *args, int count);
PmStatus pm_wait(PmBatch batch, double *gpu_seconds);

/* Metal 4 double-buffered async submission (overlap CPU encoding of step t+1 with GPU execution of step t). */
int pm_is_m4(void);
void pm_commit_residency(void);
PmStatus pm_begin_concurrent_slot(PmBatch *batch, int slot);
void pm_patch_first_arg_int(PmBatch batch, int64_t value);
PmStatus pm_submit_async(PmBatch batch, uint64_t *ticket, int *slot_out);
PmStatus pm_submit_async_after(PmBatch batch, uint64_t wait_ticket, uint64_t *ticket, int *slot_out);
PmStatus pm_wait_ticket(uint64_t ticket, int slot, double *gpu_seconds);
void pm_abort(PmBatch batch);

/* ---- AC-09 (`psionic#1280`): Non-Fatal Command-Buffer Recovery & Self-Queue `MTLSharedEvent` Guard ---- */
/* Tear down a poisoned Metal 3 `MTLCommandQueue` + Metal 4 `MTL4CommandQueue` / `m4_alloc[2]` /
   `m4_cb[2]` / `m4_at[2]` / `m4_arg_ring[2]` / `m4_errors[2]` / `m4_ev` and rebuild them cleanly,
   re-registering all existing `live` / `live_ro` `MTLBuffer` allocations into a fresh `MTLResidencySet`
   WITHOUT freeing or reallocating resident model weight `MTLBuffer`s. */
PmStatus pm_recover_queue(void);
uint64_t pm_recover_count(void);
int      pm_is_queue_poisoned(void);
/* Arm a deterministic one-shot `MTLCommandBufferStatusError` fault on the next committed
   Metal 3 or Metal 4 command buffer (also armed via `PSIONIC_METAL_INJECT_CB_FAULT_ONCE=1`). */
void     pm_inject_cb_fault_once(void);
uint64_t pm_user_buffer_alloc_count(void);
uint64_t pm_buffer_gpu_address(PmBuffer buffer);

/* Cross-queue `MTLSharedEvent` & async H2D / D2H / D2D blit helpers with self-queue deadlock guard:
   never encodes `encodeWaitForEvent` / `waitForEvent` on a command buffer targeting an event value
   signaled on that same serial command queue or behind uncommitted work. */
PmStatus pm_event_create(PmEvent *out_event);
PmStatus pm_event_destroy(PmEvent event);
PmStatus pm_event_record_blit(PmEvent event, uint64_t *out_value);
PmStatus pm_event_record_m4(PmEvent event, uint64_t *out_value);
PmStatus pm_event_wait_batch(PmBatch batch, PmEvent event, uint64_t value);
PmStatus pm_event_wait_cpu(PmEvent event, uint64_t value, uint64_t timeout_ms);
PmStatus pm_copy_async(PmBuffer dst, size_t dst_offset, PmBuffer src, size_t src_offset, size_t bytes,
                       uint64_t wait_m4_ticket, PmEvent signal_event, uint64_t *out_event_val);
PmStatus pm_copy_h2d_async(PmBuffer dst, size_t dst_offset, const void *src_host, size_t bytes,
                           uint64_t wait_m4_ticket, PmEvent signal_event, uint64_t *out_event_val);
PmStatus pm_copy_d2h_async(void *dst_host, PmBuffer src, size_t src_offset, size_t bytes,
                           uint64_t wait_m4_ticket, PmEvent signal_event, uint64_t *out_event_val);
PmStatus pm_sync_queues(void);
uint64_t pm_self_queue_event_waits_encoded(void);
uint64_t pm_self_queue_event_waits_elided(void);

/* ---- AC-01 (`psionic#1275`): M5+ TensorOps Startup Self-Test & Bit-Exact `tf32 -> f16` `matmul2d` ---- */
typedef enum {
    PM_M5_WT_BF16  = 0, /* w1: u32 [rows * (cols / 2)] packed BF16 pairs */
    PM_M5_WT_Q8S   = 1, /* w1: u32 [rows * (cols / 32) * 8] int8, w2: u16 [rows * (cols / 32)] half scale */
    PM_M5_WT_IQ4S  = 2, /* w1: u32 [rows * (cols / 32) * 4] iq4_nl, w2: u16 [rows * (cols / 32)] half scale */
    PM_M5_WT_Q4_K  = 3, /* w1: u16 [rows * (cols / 256) * 72] GGUF Q4_K */
    PM_M5_WT_Q6_K  = 4, /* w1: u16 [rows * (cols / 256) * 105] GGUF Q6_K */
    PM_M5_WT_Q4S4  = 5, /* w1: u32 [((rows + 3) / 4) * (cols / 256) * 148] planar Q4S4 */
    PM_M5_WT_Q6S4  = 6, /* w1: u32 [((rows + 3) / 4) * (cols / 256) * 212] planar Q6S4 */
    PM_M5_WT_I4B   = 7  /* w1: u8 [rows * (cols / 2)] M5 int4b nibbles, w2: u16 w_ds (w_mn at w2 + w2_elems when w2_elems > 1) */
} PmM5WeightKind;

typedef struct {
    int    supported;       /* 1 on Apple GPU family >= 10 (M5+) with Metal 4 */
    int    skipped;         /* 1 on M1-M4 (apple_family < 10) or pre-Metal-4 OS */
    int    verified;        /* 1 when capacity, lane-map, int8/int4b, and tf32->f16 parity all pass */
    int    fault_injected;  /* 1 when PSIONIC_METAL_SELFTEST_FORCE_FAIL=1 triggered fallback */
    double exec_ms;         /* On-device self-test execution wall time in milliseconds */
    double gpu_ms;          /* Hardware GPU execution time in milliseconds */
    double compile_ms;      /* Lazy pipeline compile / binary-archive load time in milliseconds */
    size_t scratch_bytes;   /* Transient device scratch allocated (and freed before return) */
    char   detail[256];     /* Structured diagnostic summary */
} PmM5SelfTestReport;

/* Run (or return cached) on-device startup self-test for M5+ Metal 4 cooperative tensors & matmul2d.
   M1-M4 skip cleanly with PM_OK (`skipped = 1, verified = 0`). Mismatch or PSIONIC_METAL_SELFTEST_FORCE_FAIL=1
   sets `verified = 0`, logs a structured receipt via `pm_log()`, and returns PM_OK so callers fall back
   cleanly to simdgroup kernels without aborting session init. */
PmStatus pm_m5_tensorops_selftest(PmM5SelfTestReport *report, int force_rerun);
int pm_m5_tensorops_verified(void);
int pm_m5_can_mm_tf32_f16(PmM5WeightKind wkind, int rows, int cols, int n_tok);
PmStatus pm_m5_prewarm_wkind(PmM5WeightKind wkind);

/* Single-pass register-resident power-of-two row-scaler: writes `half` `xh[n_tok * cols]` and interleaved
   8-byte `{ float xs; int32_t xf; }` records into `sf_buf` at `sf_off_bytes` (`>= n_tok * 8` bytes). */
PmStatus pm_m5_encode_cvt_tf32_f16(PmBatch batch, int n_tok, int cols,
                                   PmBuffer x_f32_buf, int64_t x_off_bytes,
                                   PmBuffer xh_buf, int64_t xh_off_bytes,
                                   PmBuffer sf_buf, int64_t sf_off_bytes);

/* Bit-exact power-of-two row-scaled `tf32 -> f16` `matmul2d` (`y = x @ W^T`) with automatic per-tile
   `f32` `matmul2d` fallback whenever any token row in `[rb, rb + NB)` has `xf[m] != 0`. */
PmStatus pm_m5_encode_mm_tf32_f16(PmBatch batch, PmM5WeightKind wkind,
                                  int rows, int cols, int n_tok,
                                  PmBuffer w1_buf, int64_t w1_off_bytes, int64_t w1_elems,
                                  PmBuffer w2_buf, int64_t w2_off_bytes, int64_t w2_elems,
                                  PmBuffer x_f32_buf, int64_t x_off_bytes,
                                  PmBuffer xh_buf, int64_t xh_off_bytes,
                                  PmBuffer sf_buf, int64_t sf_off_bytes,
                                  PmBuffer y_f32_buf, int64_t y_off_bytes);

/* 4x-pipelined M5 `int8 * int4b_format` (`GK = 128`, `has_dmin = 1`) `matmul2d(SUB_M, 64, 32)` for `n_tok >= 2`. */
PmStatus pm_m5_encode_mm_i8_i4_gk128(PmBatch batch, int rows, int cols, int n_tok,
                                     PmBuffer w_buf, int64_t wq_off, int64_t wd_off, int64_t wm_off,
                                     PmBuffer xq_buf, PmBuffer xd_buf, PmBuffer xs_buf,
                                     PmBuffer out_f32_buf);

/* Tile-major `[rt64, n_grp, sub4, 64, 16B]` + `half2(dw, wm)` M5 `int8 * int4b_format` (`n_tok >= 1`, `500+ GB/s` decode / `74+ TFLOPS` prefill). */
PmStatus pm_m5_encode_mm_i8_i4_tm64(PmBatch batch, int rows, int cols, int n_tok,
                                    PmBuffer w_buf, int64_t wq_off, int64_t wdm_off,
                                    PmBuffer xq_buf, PmBuffer xd_buf, PmBuffer xs_buf,
                                    PmBuffer out_f32_buf);
PmStatus pm_m5_encode_mm_i8_i4_tm64_off(PmBatch batch, int rows, int cols, int n_tok,
                                        PmBuffer w_buf, int64_t wq_off, int64_t wdm_off,
                                        PmBuffer xq_buf, PmBuffer xd_buf, PmBuffer xs_buf,
                                        PmBuffer out_f32_buf, int64_t out_byte_off);

/* Tile-major `[rt32, k32, 32, 32]` M5 `bfloat * bfloat` `matmul2d(16, 32, 32)` (`execution_simdgroups<2>`, `0` barriers, `0` SRAM). */
PmStatus pm_m5_encode_cvt_f32_bf16(PmBatch batch, int n_tok, int cols, PmBuffer x_f32_buf, PmBuffer xb_tmp_buf);
PmStatus pm_m5_encode_mm_bf16_tm32_raw(PmBatch batch, int rows, int cols, int n_tok,
                                       PmBuffer w_buf, int64_t w_off,
                                       PmBuffer xb_tmp_buf, PmBuffer out_f32_buf);
PmStatus pm_m5_encode_mm_bf16_tm32(PmBatch batch, int rows, int cols, int n_tok,
                                   PmBuffer w_buf, int64_t w_off,
                                   PmBuffer x_f32_buf, PmBuffer xb_tmp_buf, PmBuffer out_f32_buf);

/* Vectorized `float4` + monotonicity-pruned `simd_max` tournament top-K (`K = 1` or `K <= 16`, `192 B` SRAM). */
PmStatus pm_m5_encode_logits_softcap_topk(PmBatch batch, int n_tok, int vocab_size, int top_k, int write_logits,
                                          float logit_scale, float softcap,
                                          PmBuffer logits_buf, PmBuffer top_ids_buf, PmBuffer top_vals_buf);

/* Prewarm all Glimmer M5 tile-major `tm64`/`tm32` + FA2 pipelines in one batch at startup. */
PmStatus pm_m5_prewarm_glimmer_tm64(void);

/* Native M5 register-resident cooperative-tensor GQA FlashAttention-2 (`11.6 KiB` SRAM, `0` `o_tg`, `maxTotalThreads=1024`). */
PmStatus pm_m5_encode_attn_trunk_fa2(PmBatch batch, int n_tok, int n_splits,
                                     int qkv_stride, int gate_off,
                                     int pos0, int is_swa, int swa_win, int kv_cap, int emit_i8,
                                     PmBuffer q_f16_buf,
                                     PmBuffer k_cbuf, int64_t kv_byte_off, int64_t kv_f16_elems,
                                     PmBuffer v_cbuf,
                                     PmBuffer gate_f32_buf,
                                     PmBuffer part_out_buf, PmBuffer part_ml_buf,
                                     PmBuffer out_f32_buf,
                                     PmBuffer xq_buf, PmBuffer xd_buf, PmBuffer xs_buf);

/* Native M5 multi-split register-resident DFlash-2 SWA + non-causal block FlashAttention-2 (`64–128` CTAs across all 40 M5 cores). */
PmStatus pm_m5_encode_dflash_attn_fa2(PmBatch batch, int n_tok, int n_splits,
                                      int pos0, int swa_win, int kv_cap, int emit_i8,
                                      PmBuffer q_f16_buf, PmBuffer k_blk_buf, PmBuffer v_blk_buf,
                                      PmBuffer k_df_buf, int64_t df_kv_byte_off, int64_t df_kv_f16_elems,
                                      PmBuffer v_df_buf,
                                      PmBuffer part_out_buf, PmBuffer part_ml_buf,
                                      PmBuffer out_f32_buf,
                                      PmBuffer xq_buf, PmBuffer xd_buf, PmBuffer xs_buf);

/* Zero-loop-barrier `simd_sum` / `simd_max` `float4`->`char4` fused postnorm + residual + tap + prenorm (`GK = 128`, `emit_eo = 0`). */
PmStatus pm_m5_encode_postnorm_res_prenorm_i8(PmBatch batch, int n_tok, int dim, int tap_slot, int do_prenorm,
                                              float post_eps, float pre_eps,
                                              PmBuffer x_in, PmBuffer w_buf, int64_t post_w_off, int64_t pre_w_off,
                                              PmBuffer res_in, PmBuffer res_out, PmBuffer taps_b, int64_t taps_off, int64_t taps_cnt,
                                              PmBuffer xq_buf, PmBuffer xd_buf, PmBuffer xs_buf);

/* Zero-barrier `simd_max` / `simd_sum` `float4`->`char4` fused interleaved `[gate ; up]` SwiGLU -> `INT8 (GK = 128)`. */
PmStatus pm_m5_encode_swiglu_f32_i8(PmBatch batch, int ff_blocks, int interleaved_h,
                                    PmBuffer w13_buf, PmBuffer xq_buf, PmBuffer xd_buf, PmBuffer xs_buf);

/* ---- SYB-01 (`psionic#1282`): Hardware Copy-Bandwidth & Sustained GEMM Roofline Microprobe ---- */
typedef struct {
    int     ok;
    char    device_name[128];
    char    gemm_source[32];    /* "m5_matmul2d_f16" or "simdgroup_f16" */
    int64_t copy_bytes;         /* Per-buffer D2D copy bytes (1 GiB default; 2x traffic/iter) */
    int64_t usable_gpu_bytes;   /* Usable Metal working-set / UMA budget in bytes */
    double  bandwidth_gbs;      /* Median 5-iter D2D copy bandwidth in GB/s (10^9 B/s) */
    double  peak_tflops_4k;     /* Median 5-iter 4096^3 FP16->FP32 GEMM in TFLOP/s (10^12 FLOP/s) */
    double  sustained_tflops_8k;/* Median 5-iter 8192^3 FP16->FP32 GEMM in TFLOP/s (10^12 FLOP/s) */
    double  probe_ms;           /* End-to-end probe wall time in milliseconds */
    char    error[256];
} PmRooflineProbe;

/* Run on-device 1 GiB D2D copy + 4096^3 / 8192^3 FP16 GEMM microprobe under /tmp/psionic-metal-heavy.lock. */
PmStatus pm_probe_roofline(PmRooflineProbe *out);

/* ---- SYB-07 (`psionic#1286`): Identity-Keyed Persistent Binary Cache & Low-RAM Compile Throttle ---- */
int    pm_last_kernel_cache_hit(void);
double pm_last_compile_ms(void);
int    pm_last_compile_workers(void);

/* ---- PBD-07 (`psionic#1291`): Zero-Register-Spill Gate & Bounded 120s Cache Lock ---- */
typedef struct {
    int  total_kernels;
    int  spilling_kernels;
    int  waived_kernels;
    int  unwaived_spilling_kernels;
    int  max_regs;
    int  max_threadgroup_mem_bytes;
    int  min_max_threads_per_tg;
    int  total_spill_stores_bytes;
    int  total_spill_loads_bytes;
    int  total_stack_frame_bytes;
    int  first_bad_regs;
    int  first_bad_spill_stores;
    int  first_bad_spill_loads;
    int  first_bad_stack_frame;
    char first_bad_kernel[128];
} PmSpillSummary;

int      pm_cache_timeout_fallbacks(void);
void     pm_get_spill_summary(PmSpillSummary *out);
PmStatus pm_verify_archive_zero_spill(const void *archive_bytes, size_t archive_len,
                                      int strict_gate, PmSpillSummary *out_summary);

/* Static stack-frame upper bounds (bytes, verified via -fstack-usage with zero
   VLAs/alloca; mirrored in psionic/lib/device/host-shims-stack.coax).
   Largest self-frames in metal-host.m: pm_wait (~5.8 KiB),
   pm_m5_tensorops_selftest (~2.5 KiB), pm_check_admission_locked (~2.0 KiB),
   pm_kernels_batch (~1.6 KiB), pm_launch (~1.1 KiB). */
#define PM_HOST_MAX_SELF_STACK_BYTES    8192u
#define PM_GETTER_STACK_BOUND_BYTES     1024u
#define PM_BARRIER_STACK_BOUND_BYTES    4096u
#define PM_DISPATCH_STACK_BOUND_BYTES   8192u
#define PM_COMPILE_STACK_BOUND_BYTES   16384u
#define PM_SELFTEST_STACK_BOUND_BYTES  32768u

#endif
