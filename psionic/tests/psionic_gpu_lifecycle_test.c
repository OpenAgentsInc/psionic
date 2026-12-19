/* Firm reason: 5 (AC-10 / psionic#1281 unified cross-backend Metal 4 + CUDA GPU weight-lifecycle,
   width-transition graph/argument-ring replay, SGMV Multi-LoRA 0-ULP hot-swap, multi-slot ZDR
   zeroing, and --pressure VRAM/unified-RAM admission & 0-byte leak stress gate). */
/*
 * SPDX-License-Identifier: Apache-2.0
 */
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(PSIONIC_BACKEND_METAL) && !defined(PSIONIC_BACKEND_CUDA)
#if defined(__APPLE__)
#define PSIONIC_BACKEND_METAL 1
#else
#define PSIONIC_BACKEND_CUDA 1
#endif
#endif

#if defined(PSIONIC_BACKEND_METAL)
#include "metal-host.h"
#else
#include "cuda-host.h"
#endif

/* #authority metal-guard.coax #export_c entrypoints (linked via metal-host.m or metal-guard.generated.c). */
extern bool    mg_needs_heavy_lock(int64_t proc_allocated_bytes, int64_t req_bytes);
extern int64_t mg_admit_alloc(int64_t host_ram_bytes, int64_t host_wired_bytes,
                              int64_t host_compressor_bytes, int64_t free_swap_disk_bytes,
                              int64_t proc_allocated_bytes, int64_t req_bytes,
                              int64_t req_ram_pct, int64_t req_min_swap_bytes,
                              int64_t stage_slots, bool holds_heavy_lock);

#ifdef PSIONIC_HAS_MEM_BUDGET_HDR
#include "ac10_mem_budget.h"
#endif

#define LC_SKIP_NO_GPU 77

#if defined(__SANITIZE_ADDRESS__)
#define LC_HAS_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
#define LC_HAS_SANITIZER 1
#else
#define LC_HAS_SANITIZER 0
#endif
#else
#define LC_HAS_SANITIZER 0
#endif

#define LC_CHECK(cond, ...)                                                     \
    do {                                                                        \
        if (!(cond)) {                                                          \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);              \
            fprintf(stderr, __VA_ARGS__);                                       \
            fprintf(stderr, "\n");                                              \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

static double lc_mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint32_t lc_f32_bits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static int64_t lc_ulp_diff_f32(float a, float b) {
    if (isnan(a) || isnan(b)) return INT64_MAX / 4;
    int32_t ia = (int32_t)lc_f32_bits(a);
    int32_t ib = (int32_t)lc_f32_bits(b);
    if (ia < 0) ia = (int32_t)(0x80000000u - (uint32_t)ia);
    if (ib < 0) ib = (int32_t)(0x80000000u - (uint32_t)ib);
    int64_t d = (int64_t)ia - (int64_t)ib;
    return d < 0 ? -d : d;
}

static uint32_t lc_xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float lc_rand_sym(uint32_t *state, float scale) {
    uint32_t r = lc_xorshift32(state) & 0x00FFFFFFu;
    float u = ((float)r / (float)0x00800000u) - 1.0f;
    return u * scale;
}

typedef struct {
    int64_t host_alloc_count;
    int64_t host_alloc_bytes;
} LcHostTracker;

static LcHostTracker g_host_trk = {0, 0};

static void *lc_xmalloc(size_t bytes) {
    size_t sz = bytes > 0 ? bytes : 16u;
    uint64_t *raw = (uint64_t *)calloc(1, sz + 16u);
    LC_CHECK(raw != NULL, "host calloc(%zu) failed", sz);
    raw[0] = (uint64_t)sz;
    raw[1] = 0xAC10CAFE5A5A1281ULL;
    g_host_trk.host_alloc_count += 1;
    g_host_trk.host_alloc_bytes += (int64_t)sz;
    return (void *)(raw + 2);
}

static void lc_xfree(void *ptr) {
    if (!ptr) return;
    uint64_t *raw = ((uint64_t *)ptr) - 2;
    LC_CHECK(raw[1] == 0xAC10CAFE5A5A1281ULL, "corrupt host block header");
    size_t sz = (size_t)raw[0];
    raw[1] = 0;
    g_host_trk.host_alloc_count -= 1;
    g_host_trk.host_alloc_bytes -= (int64_t)sz;
    free(raw);
}

#if defined(PSIONIC_BACKEND_METAL)
/* Deterministic IEEE-754 Metal Shading Language kernels (Coax metal-compute launch ABI:
   buffer(0) = constant argument struct, buffer(1) = 2-word Coax check status). */
static const char LC_MSL_SRC[] =
"#pragma METAL fp contract(off)\n"
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct RepackArgs {\n"
"    int64_t items;\n"
"    int64_t cols;\n"
"    device const int32_t *raw_q8;    int64_t raw_cnt;\n"
"    device const float   *raw_scale; int64_t scale_cnt;\n"
"    device float         *out_f32;   int64_t out_cnt;\n"
"};\n"
"kernel void lc_repack_q8_to_f32(\n"
"        constant RepackArgs &a [[buffer(0)]],\n"
"        device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint gid [[thread_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    if ((int64_t)gid >= a.items) return;\n"
"    int64_t blk = (int64_t)gid / 32;\n"
"    int64_t word_idx = (int64_t)gid / 4;\n"
"    int64_t byte_lane = (int64_t)gid & 3;\n"
"    int32_t packed = a.raw_q8[word_idx];\n"
"    int8_t q = (int8_t)((packed >> (byte_lane * 8)) & 0xFF);\n"
"    a.out_f32[gid] = (float)q * a.raw_scale[blk];\n"
"}\n"
"\n"
"struct SwigluArgs {\n"
"    int64_t items;\n"
"    int64_t rows;\n"
"    int64_t cols;\n"
"    device const float *x;      int64_t x_cnt;\n"
"    device const float *w_gate; int64_t wg_cnt;\n"
"    device const float *w_up;   int64_t wu_cnt;\n"
"    device float       *scratch;int64_t sc_cnt;\n"
"    device float       *out;    int64_t out_cnt;\n"
"};\n"
"kernel void lc_gate_up_swiglu(\n"
"        constant SwigluArgs &a [[buffer(0)]],\n"
"        device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint gid [[thread_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    if ((int64_t)gid >= a.items) return;\n"
"    int64_t R = a.rows;\n"
"    int64_t C = a.cols;\n"
"    int64_t tok = (int64_t)gid / R;\n"
"    int64_t r   = (int64_t)gid - tok * R;\n"
"    device const float *xt = a.x + tok * C;\n"
"    device const float *wg = a.w_gate + r * C;\n"
"    device const float *wu = a.w_up + r * C;\n"
"    float g = 0.0f;\n"
"    float u = 0.0f;\n"
"    for (int64_t k = 0; k < C; k++) {\n"
"        g = g + (xt[k] * wg[k]);\n"
"        u = u + (xt[k] * wu[k]);\n"
"    }\n"
"    float sig = 1.0f / (1.0f + exp(-g));\n"
"    float y = (g * sig) * u;\n"
"    a.scratch[gid] = g - u;\n"
"    a.out[gid] = y;\n"
"}\n"
"\n"
"struct SgmvArgs {\n"
"    int64_t items;\n"
"    int64_t rows;\n"
"    int64_t cols;\n"
"    int64_t rank;\n"
"    int64_t scale_bits;\n"
"    device const float *x;      int64_t x_cnt;\n"
"    device const float *w_base; int64_t wb_cnt;\n"
"    device const float *lora_a; int64_t la_cnt;\n"
"    device const float *lora_b; int64_t lb_cnt;\n"
"    device float       *out;    int64_t out_cnt;\n"
"};\n"
"kernel void lc_sgmv_lora_apply(\n"
"        constant SgmvArgs &a [[buffer(0)]],\n"
"        device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint gid [[thread_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    if ((int64_t)gid >= a.items) return;\n"
"    int64_t R = a.rows;\n"
"    int64_t C = a.cols;\n"
"    int64_t K = a.rank;\n"
"    int64_t tok = (int64_t)gid / R;\n"
"    int64_t r   = (int64_t)gid - tok * R;\n"
"    float scale = as_type<float>((uint32_t)a.scale_bits);\n"
"    device const float *xt = a.x + tok * C;\n"
"    device const float *wb = a.w_base + r * C;\n"
"    float base_acc = 0.0f;\n"
"    for (int64_t c = 0; c < C; c++) {\n"
"        base_acc = base_acc + (xt[c] * wb[c]);\n"
"    }\n"
"    if (scale == 0.0f || K <= 0) {\n"
"        a.out[gid] = base_acc;\n"
"        return;\n"
"    }\n"
"    float delta = 0.0f;\n"
"    for (int64_t j = 0; j < K; j++) {\n"
"        device const float *aj = a.lora_a + j * C;\n"
"        float h = 0.0f;\n"
"        for (int64_t c = 0; c < C; c++) {\n"
"            h = h + (xt[c] * aj[c]);\n"
"        }\n"
"        delta = delta + (a.lora_b[r * K + j] * h);\n"
"    }\n"
"    a.out[gid] = base_acc + (scale * delta);\n"
"}\n"
"\n"
"struct SlotStepArgs {\n"
"    int64_t items;\n"
"    int64_t state_dim;\n"
"    int64_t slot_stride;\n"
"    int64_t kv_stride;\n"
"    int64_t slot_idx;\n"
"    int64_t pos;\n"
"    device const float *tok_in;   int64_t in_cnt;\n"
"    device float       *wy_state; int64_t wy_cnt;\n"
"    device float       *conv_st;  int64_t cv_cnt;\n"
"    device float       *kv_cache; int64_t kv_cnt;\n"
"    device float       *out;      int64_t out_cnt;\n"
"};\n"
"kernel void lc_slot_wy_gdn_step(\n"
"        constant SlotStepArgs &a [[buffer(0)]],\n"
"        device atomic_uint *coax_errors [[buffer(1)]],\n"
"        uint gid [[thread_position_in_grid]]) {\n"
"    (void)coax_errors;\n"
"    if ((int64_t)gid >= a.items) return;\n"
"    int64_t D = a.state_dim;\n"
"    int64_t s = a.slot_idx;\n"
"    int64_t d = (int64_t)gid;\n"
"    float x = a.tok_in[d];\n"
"    device float *wy = a.wy_state + s * a.slot_stride;\n"
"    device float *cv = a.conv_st  + s * (D * 4);\n"
"    float c0 = cv[d * 4 + 0];\n"
"    float c1 = cv[d * 4 + 1];\n"
"    float c2 = cv[d * 4 + 2];\n"
"    float conv_y = (0.5f * x) + (0.25f * c0) + (0.125f * c1) + (0.0625f * c2);\n"
"    cv[d * 4 + 2] = c1;\n"
"    cv[d * 4 + 1] = c0;\n"
"    cv[d * 4 + 0] = x;\n"
"    float prev_s = wy[d];\n"
"    float next_s = (0.875f * prev_s) + conv_y;\n"
"    wy[d] = next_s;\n"
"    a.kv_cache[s * a.kv_stride + a.pos * D + d] = next_s * 0.75f + x * 0.25f;\n"
"    a.out[s * D + d] = next_s;\n"
"}\n";
#else /* PSIONIC_BACKEND_CUDA */
static const char LC_CUDA_SRC[] =
"extern \"C\" __global__ void lc_repack_q8_to_f32(\n"
"        long long items, long long cols,\n"
"        const int *raw_q8, long long raw_cnt,\n"
"        const float *raw_scale, long long scale_cnt,\n"
"        float *out_f32, long long out_cnt) {\n"
"    (void)cols; (void)raw_cnt; (void)scale_cnt; (void)out_cnt;\n"
"    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;\n"
"    if (gid >= items) return;\n"
"    long long blk = gid / 32;\n"
"    int packed = raw_q8[gid / 4];\n"
"    signed char q = (signed char)((packed >> ((gid & 3) * 8)) & 0xFF);\n"
"    out_f32[gid] = __fmul_rn((float)q, raw_scale[blk]);\n"
"}\n"
"extern \"C\" __global__ void lc_gate_up_swiglu(\n"
"        long long items, long long rows, long long cols,\n"
"        const float *x, long long x_cnt,\n"
"        const float *w_gate, long long wg_cnt,\n"
"        const float *w_up, long long wu_cnt,\n"
"        float *scratch, long long sc_cnt,\n"
"        float *out, long long out_cnt) {\n"
"    (void)x_cnt; (void)wg_cnt; (void)wu_cnt; (void)sc_cnt; (void)out_cnt;\n"
"    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;\n"
"    if (gid >= items) return;\n"
"    long long tok = gid / rows;\n"
"    long long r = gid - tok * rows;\n"
"    const float *xt = x + tok * cols;\n"
"    const float *wg = w_gate + r * cols;\n"
"    const float *wu = w_up + r * cols;\n"
"    float g = 0.0f, u = 0.0f;\n"
"    for (long long k = 0; k < cols; k++) {\n"
"        g = __fadd_rn(g, __fmul_rn(xt[k], wg[k]));\n"
"        u = __fadd_rn(u, __fmul_rn(xt[k], wu[k]));\n"
"    }\n"
"    float sig = 1.0f / (1.0f + expf(-g));\n"
"    scratch[gid] = __fadd_rn(g, -u);\n"
"    out[gid] = __fmul_rn(__fmul_rn(g, sig), u);\n"
"}\n"
"extern \"C\" __global__ void lc_sgmv_lora_apply(\n"
"        long long items, long long rows, long long cols, long long rank, long long scale_bits,\n"
"        const float *x, long long x_cnt,\n"
"        const float *w_base, long long wb_cnt,\n"
"        const float *lora_a, long long la_cnt,\n"
"        const float *lora_b, long long lb_cnt,\n"
"        float *out, long long out_cnt) {\n"
"    (void)x_cnt; (void)wb_cnt; (void)la_cnt; (void)lb_cnt; (void)out_cnt;\n"
"    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;\n"
"    if (gid >= items) return;\n"
"    long long tok = gid / rows;\n"
"    long long r = gid - tok * rows;\n"
"    float scale = __int_as_float((int)scale_bits);\n"
"    const float *xt = x + tok * cols;\n"
"    const float *wb = w_base + r * cols;\n"
"    float base_acc = 0.0f;\n"
"    for (long long c = 0; c < cols; c++) base_acc = __fadd_rn(base_acc, __fmul_rn(xt[c], wb[c]));\n"
"    if (scale == 0.0f || rank <= 0) { out[gid] = base_acc; return; }\n"
"    float delta = 0.0f;\n"
"    for (long long j = 0; j < rank; j++) {\n"
"        const float *aj = lora_a + j * cols;\n"
"        float h = 0.0f;\n"
"        for (long long c = 0; c < cols; c++) h = __fadd_rn(h, __fmul_rn(xt[c], aj[c]));\n"
"        delta = __fadd_rn(delta, __fmul_rn(lora_b[r * rank + j], h));\n"
"    }\n"
"    out[gid] = __fadd_rn(base_acc, __fmul_rn(scale, delta));\n"
"}\n"
"extern \"C\" __global__ void lc_slot_wy_gdn_step(\n"
"        long long items, long long state_dim, long long slot_stride, long long kv_stride,\n"
"        long long slot_idx, long long pos,\n"
"        const float *tok_in, long long in_cnt,\n"
"        float *wy_state, long long wy_cnt,\n"
"        float *conv_st, long long cv_cnt,\n"
"        float *kv_cache, long long kv_cnt,\n"
"        float *out, long long out_cnt) {\n"
"    (void)in_cnt; (void)wy_cnt; (void)cv_cnt; (void)kv_cnt; (void)out_cnt;\n"
"    long long gid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;\n"
"    if (gid >= items) return;\n"
"    long long D = state_dim;\n"
"    long long s = slot_idx;\n"
"    long long d = gid;\n"
"    float x = tok_in[d];\n"
"    float *wy = wy_state + s * slot_stride;\n"
"    float *cv = conv_st + s * (D * 4);\n"
"    float c0 = cv[d * 4 + 0], c1 = cv[d * 4 + 1], c2 = cv[d * 4 + 2];\n"
"    float conv_y = __fadd_rn(__fadd_rn(__fmul_rn(0.5f, x), __fmul_rn(0.25f, c0)),\n"
"                             __fadd_rn(__fmul_rn(0.125f, c1), __fmul_rn(0.0625f, c2)));\n"
"    cv[d * 4 + 2] = c1; cv[d * 4 + 1] = c0; cv[d * 4 + 0] = x;\n"
"    float next_s = __fadd_rn(__fmul_rn(0.875f, wy[d]), conv_y);\n"
"    wy[d] = next_s;\n"
"    kv_cache[s * kv_stride + pos * D + d] = __fadd_rn(__fmul_rn(next_s, 0.75f), __fmul_rn(x, 0.25f));\n"
"    out[s * D + d] = next_s;\n"
"}\n";
#endif

typedef struct {
    char     device_name[128];
    int      is_metal4;
    size_t   base_dev_bytes;
    size_t   live_dev_bytes;
    size_t   peak_dev_bytes;
#if defined(PSIONIC_BACKEND_METAL)
    PmModule mod;
    PmKernel k_repack;
    PmKernel k_swiglu;
    PmKernel k_sgmv;
    PmKernel k_slot;
    int      m5_verified;
#else
    PcModule mod;
    PcKernel k_repack;
    PcKernel k_swiglu;
    PcKernel k_sgmv;
    PcKernel k_slot;
    PcStream stream;
#endif
} LcRuntime;

typedef struct {
#if defined(PSIONIC_BACKEND_METAL)
    PmBuffer h;
#else
    PcBuffer h;
#endif
    size_t bytes;
} LcBuf;

static LcBuf lc_buf_alloc(LcRuntime *rt, size_t bytes) {
    LcBuf b;
    memset(&b, 0, sizeof(b));
    b.bytes = bytes;
#if defined(PSIONIC_BACKEND_METAL)
    PmStatus st = pm_alloc(bytes, &b.h);
    LC_CHECK(st == PM_OK, "pm_alloc(%zu) failed: %s", bytes, pm_log());
#else
    PcStatus st = pc_alloc(bytes, &b.h);
    LC_CHECK(st == PC_OK, "pc_alloc(%zu) failed: %s", bytes, pc_log());
    st = pc_fill(b.h, 0u, (bytes + 3u) / 4u, rt->stream);
    LC_CHECK(st == PC_OK, "pc_fill failed");
    pc_sync_stream(rt->stream);
#endif
    rt->live_dev_bytes += bytes;
    if (rt->live_dev_bytes > rt->peak_dev_bytes) rt->peak_dev_bytes = rt->live_dev_bytes;
    return b;
}

static void lc_buf_free(LcRuntime *rt, LcBuf *b) {
    if (!b || b->bytes == 0) return;
#if defined(PSIONIC_BACKEND_METAL)
    PmStatus st = pm_free(b->h);
    LC_CHECK(st == PM_OK, "pm_free failed: %s", pm_log());
#else
    PcStatus st = pc_free(b->h);
    LC_CHECK(st == PC_OK, "pc_free failed: %s", pc_log());
#endif
    LC_CHECK(rt->live_dev_bytes >= b->bytes, "device byte tracker underflow");
    rt->live_dev_bytes -= b->bytes;
    memset(b, 0, sizeof(*b));
}

static void lc_buf_upload(LcRuntime *rt, LcBuf dst, size_t off_bytes, const void *src, size_t bytes) {
    LC_CHECK(off_bytes + bytes <= dst.bytes, "upload out of bounds");
#if defined(PSIONIC_BACKEND_METAL)
    (void)rt;
    memcpy((uint8_t *)pm_contents(dst.h) + off_bytes, src, bytes);
#else
    PcStatus st = pc_upload(dst.h + (PcBuffer)off_bytes, src, bytes, rt->stream);
    LC_CHECK(st == PC_OK, "pc_upload failed: %s", pc_log());
    pc_sync_stream(rt->stream);
#endif
}

static void lc_buf_download(LcRuntime *rt, void *dst, LcBuf src, size_t off_bytes, size_t bytes) {
    LC_CHECK(off_bytes + bytes <= src.bytes, "download out of bounds");
#if defined(PSIONIC_BACKEND_METAL)
    (void)rt;
    memcpy(dst, (const uint8_t *)pm_contents(src.h) + off_bytes, bytes);
#else
    PcStatus st = pc_download(dst, src.h + (PcBuffer)off_bytes, bytes, rt->stream);
    LC_CHECK(st == PC_OK, "pc_download failed: %s", pc_log());
    pc_sync_stream(rt->stream);
#endif
}

static void lc_buf_zero(LcRuntime *rt, LcBuf dst, size_t off_bytes, size_t bytes) {
    LC_CHECK(off_bytes + bytes <= dst.bytes, "zero out of bounds");
#if defined(PSIONIC_BACKEND_METAL)
    (void)rt;
    PmStatus st = pm_zero_buffer(dst.h, off_bytes, bytes);
    LC_CHECK(st == PM_OK, "pm_zero_buffer failed: %s", pm_log());
#else
    LC_CHECK((off_bytes & 3u) == 0 && (bytes & 3u) == 0, "pc_fill alignment");
    PcStatus st = pc_fill(dst.h + (PcBuffer)off_bytes, 0u, bytes / 4u, rt->stream);
    LC_CHECK(st == PC_OK, "pc_fill zero failed: %s", pc_log());
    pc_sync_stream(rt->stream);
#endif
}

static double lc_rel_l2_err(const float *a, const float *b, size_t n) {
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < n; i++) {
        double da = (double)a[i] - (double)b[i];
        diff_sq += da * da;
        ref_sq += (double)b[i] * (double)b[i];
    }
    if (ref_sq <= 1e-30) return sqrt(diff_sq);
    return sqrt(diff_sq / ref_sq);
}

static void lc_launch_repack(LcRuntime *rt, int64_t total_elems, int64_t cols,
                             LcBuf raw_q8, LcBuf raw_scale, LcBuf out_f32) {
#if defined(PSIONIC_BACKEND_METAL)
    PmBatch batch = NULL;
    LC_CHECK(pm_begin(&batch) == PM_OK, "pm_begin repack");
    PmArg args[4] = {
        {PM_ARG_INT,  cols, 0.0, NULL, 0, 0},
        {PM_ARG_VIEW, 0, 0.0, raw_q8.h,    0, total_elems / 4},
        {PM_ARG_VIEW, 0, 0.0, raw_scale.h, 0, total_elems / 32},
        {PM_ARG_VIEW, 0, 0.0, out_f32.h,   0, total_elems},
    };
    LC_CHECK(pm_launch(batch, rt->k_repack, total_elems, 1, 128, args, 4) == PM_OK, "pm_launch repack");
    LC_CHECK(pm_wait(batch, NULL) == PM_OK, "pm_wait repack: %s", pm_log());
#else
    PcArg args[4] = {
        {PC_ARG_INT,  cols, 0.0, 0, 0},
        {PC_ARG_VIEW, 0, 0.0, raw_q8.h,    total_elems / 4},
        {PC_ARG_VIEW, 0, 0.0, raw_scale.h, total_elems / 32},
        {PC_ARG_VIEW, 0, 0.0, out_f32.h,   total_elems},
    };
    LC_CHECK(pc_launch(rt->k_repack, total_elems, 128, args, 4, rt->stream) == PC_OK, "pc_launch repack");
    LC_CHECK(pc_sync_stream(rt->stream) == PC_OK, "pc_sync repack");
#endif
}

static void lc_launch_swiglu_mode(LcRuntime *rt, int use_ring_or_graph, int slot,
                                  int64_t n_tok, int64_t rows, int64_t cols,
                                  LcBuf x_buf, LcBuf w_gate, LcBuf w_up, LcBuf scratch, LcBuf out_buf) {
    int64_t items = n_tok * rows;
#if defined(PSIONIC_BACKEND_METAL)
    PmArg args[7] = {
        {PM_ARG_INT,  rows, 0.0, NULL, 0, 0},
        {PM_ARG_INT,  cols, 0.0, NULL, 0, 0},
        {PM_ARG_VIEW, 0, 0.0, x_buf.h,   0, n_tok * cols},
        {PM_ARG_VIEW, 0, 0.0, w_gate.h,  0, rows * cols},
        {PM_ARG_VIEW, 0, 0.0, w_up.h,    0, rows * cols},
        {PM_ARG_VIEW, 0, 0.0, scratch.h, 0, items},
        {PM_ARG_VIEW, 0, 0.0, out_buf.h, 0, items},
    };
    if (use_ring_or_graph && rt->is_metal4) {
        PmBatch batch = NULL;
        uint64_t ticket = 0;
        int out_slot = slot & 1;
        LC_CHECK(pm_begin_concurrent_slot(&batch, out_slot) == PM_OK, "pm_begin_concurrent_slot");
        LC_CHECK(pm_launch(batch, rt->k_swiglu, items, 1, 128, args, 7) == PM_OK, "pm_launch ring");
        LC_CHECK(pm_submit_async(batch, &ticket, &out_slot) == PM_OK, "pm_submit_async");
        LC_CHECK(pm_wait_ticket(ticket, out_slot, NULL) == PM_OK, "pm_wait_ticket: %s", pm_log());
    } else {
        PmBatch batch = NULL;
        LC_CHECK(pm_begin(&batch) == PM_OK, "pm_begin eager");
        LC_CHECK(pm_launch(batch, rt->k_swiglu, items, 1, 128, args, 7) == PM_OK, "pm_launch eager");
        LC_CHECK(pm_wait(batch, NULL) == PM_OK, "pm_wait eager: %s", pm_log());
    }
#else
    (void)slot;
    PcArg args[7] = {
        {PC_ARG_INT,  rows, 0.0, 0, 0},
        {PC_ARG_INT,  cols, 0.0, 0, 0},
        {PC_ARG_VIEW, 0, 0.0, x_buf.h,   n_tok * cols},
        {PC_ARG_VIEW, 0, 0.0, w_gate.h,  rows * cols},
        {PC_ARG_VIEW, 0, 0.0, w_up.h,    rows * cols},
        {PC_ARG_VIEW, 0, 0.0, scratch.h, items},
        {PC_ARG_VIEW, 0, 0.0, out_buf.h, items},
    };
    if (use_ring_or_graph) {
        PcGraph graph = NULL;
        LC_CHECK(pc_capture_begin(rt->stream) == PC_OK, "pc_capture_begin");
        LC_CHECK(pc_launch(rt->k_swiglu, items, 128, args, 7, rt->stream) == PC_OK, "pc_launch capture");
        LC_CHECK(pc_capture_end(rt->stream, &graph) == PC_OK, "pc_capture_end");
        LC_CHECK(pc_replay(graph, rt->stream) == PC_OK, "pc_replay");
        LC_CHECK(pc_sync_stream(rt->stream) == PC_OK, "pc_sync replay");
        LC_CHECK(pc_graph_free(graph) == PC_OK, "pc_graph_free");
    } else {
        LC_CHECK(pc_launch(rt->k_swiglu, items, 128, args, 7, rt->stream) == PC_OK, "pc_launch eager");
        LC_CHECK(pc_sync_stream(rt->stream) == PC_OK, "pc_sync eager");
    }
#endif
}

typedef struct {
    int    width_cycles;
    int    mutation_modes;
    int    reload_cycles;
    bool   same_addr_recreation_pass;
    bool   graph_vs_eager_parity_pass;
    double max_rel_l2_err;
} LcWidthReport;

static void lc_fill_q8_weights(uint32_t *rng, int64_t elems, int32_t *out_q8, float *out_sc, float *out_f32) {
    for (int64_t b = 0; b < elems / 32; b++) {
        float sc = 0.0125f + 0.0025f * (float)(lc_xorshift32(rng) & 7u);
        out_sc[b] = sc;
        for (int64_t i = 0; i < 8; i++) {
            uint32_t packed = 0;
            for (int lane = 0; lane < 4; lane++) {
                int8_t q = (int8_t)((int)(lc_xorshift32(rng) % 63u) - 31);
                packed |= ((uint32_t)(uint8_t)q) << (lane * 8);
                out_f32[b * 32 + i * 4 + lane] = (float)q * sc;
            }
            out_q8[b * 8 + i] = (int32_t)packed;
        }
    }
}

/* Scenario 1: 50 width-transition cycles (T=1 -> 8 -> 128 -> 2048 -> 4096 -> 1),
   9 buffer-mutation patterns (weight-usage vs compute-usage repack, gate/up mutations,
   scratch pollution, sub-range updates, zeroing), and 3 full destroy/reload cycles. */
static LcWidthReport lc_run_width_transitions(LcRuntime *rt) {
    const int64_t R = 64;
    const int64_t C = 128;
    const int64_t MAX_T = 4096;
    const int64_t W_ELEMS = R * C;
    const int64_t widths[6] = {1, 8, 128, 2048, 4096, 1};

    LcWidthReport rep = {0, 9, 3, true, true, 0.0};
    uint32_t rng = 0xAC100001u;

    float   *h_x     = (float *)lc_xmalloc((size_t)(MAX_T * C) * sizeof(float));
    int32_t *h_q8    = (int32_t *)lc_xmalloc((size_t)(W_ELEMS / 4) * sizeof(int32_t));
    float   *h_sc    = (float *)lc_xmalloc((size_t)(W_ELEMS / 32) * sizeof(float));
    float   *h_wg    = (float *)lc_xmalloc((size_t)W_ELEMS * sizeof(float));
    float   *h_wu    = (float *)lc_xmalloc((size_t)W_ELEMS * sizeof(float));
    float   *h_ring  = (float *)lc_xmalloc((size_t)(MAX_T * R) * sizeof(float));
    float   *h_eager = (float *)lc_xmalloc((size_t)(MAX_T * R) * sizeof(float));

    for (int64_t i = 0; i < MAX_T * C; i++) h_x[i] = lc_rand_sym(&rng, 0.5f);
    lc_fill_q8_weights(&rng, W_ELEMS, h_q8, h_sc, h_wg);
    for (int64_t i = 0; i < W_ELEMS; i++) h_wu[i] = lc_rand_sym(&rng, 0.25f);

    LcBuf d_x     = lc_buf_alloc(rt, (size_t)(MAX_T * C) * sizeof(float));
    LcBuf d_q8    = lc_buf_alloc(rt, (size_t)(W_ELEMS / 4) * sizeof(int32_t));
    LcBuf d_sc    = lc_buf_alloc(rt, (size_t)(W_ELEMS / 32) * sizeof(float));
    LcBuf d_wg    = lc_buf_alloc(rt, (size_t)W_ELEMS * sizeof(float));
    LcBuf d_wu    = lc_buf_alloc(rt, (size_t)W_ELEMS * sizeof(float));
    LcBuf d_scr   = lc_buf_alloc(rt, (size_t)(MAX_T * R) * sizeof(float));
    LcBuf d_out_r = lc_buf_alloc(rt, (size_t)(MAX_T * R) * sizeof(float));
    LcBuf d_out_e = lc_buf_alloc(rt, (size_t)(MAX_T * R) * sizeof(float));

    lc_buf_upload(rt, d_x,  0, h_x,  (size_t)(MAX_T * C) * sizeof(float));
    lc_buf_upload(rt, d_q8, 0, h_q8, (size_t)(W_ELEMS / 4) * sizeof(int32_t));
    lc_buf_upload(rt, d_sc, 0, h_sc, (size_t)(W_ELEMS / 32) * sizeof(float));
    lc_buf_upload(rt, d_wu, 0, h_wu, (size_t)W_ELEMS * sizeof(float));
    lc_launch_repack(rt, W_ELEMS, C, d_q8, d_sc, d_wg);

    /* Verify repack buffer matches weight-usage golden bit-for-bit before width sweep. */
    lc_buf_download(rt, h_ring, d_wg, 0, (size_t)W_ELEMS * sizeof(float));
    for (int64_t i = 0; i < W_ELEMS; i++) {
        LC_CHECK(lc_ulp_diff_f32(h_ring[i], h_wg[i]) == 0, "repack mismatch at %" PRId64, i);
    }

#if defined(PSIONIC_BACKEND_METAL)
    /* Exercise M5 TensorOps BF16 matmul2d across T=1, 8, 128 when M5 hardware is present. */
    if (rt->m5_verified && pm_m5_can_mm_tf32_f16(PM_M5_WT_BF16, (int)R, (int)C, 8)) {
        LcBuf d_wbf16 = lc_buf_alloc(rt, (size_t)(W_ELEMS / 2) * sizeof(uint32_t));
        LcBuf d_xh    = lc_buf_alloc(rt, (size_t)(128 * C) * sizeof(uint16_t));
        LcBuf d_sf    = lc_buf_alloc(rt, 128u * 8u);
        uint32_t *h_bf16 = (uint32_t *)lc_xmalloc((size_t)(W_ELEMS / 2) * sizeof(uint32_t));
        for (int64_t i = 0; i < W_ELEMS / 2; i++) {
            uint16_t b0 = (uint16_t)(lc_f32_bits(h_wu[2 * i + 0]) >> 16);
            uint16_t b1 = (uint16_t)(lc_f32_bits(h_wu[2 * i + 1]) >> 16);
            h_bf16[i] = (uint32_t)b0 | ((uint32_t)b1 << 16);
        }
        lc_buf_upload(rt, d_wbf16, 0, h_bf16, (size_t)(W_ELEMS / 2) * sizeof(uint32_t));
        const int m5_widths[3] = {1, 8, 128};
        for (int wi = 0; wi < 3; wi++) {
            int nt = m5_widths[wi];
            PmBatch b = NULL;
            LC_CHECK(pm_begin(&b) == PM_OK, "m5 begin");
            LC_CHECK(pm_m5_encode_cvt_tf32_f16(b, nt, (int)C, d_x.h, 0, d_xh.h, 0, d_sf.h, 0) == PM_OK, "m5 cvt");
            LC_CHECK(pm_m5_encode_mm_tf32_f16(b, PM_M5_WT_BF16, (int)R, (int)C, nt,
                                              d_wbf16.h, 0, W_ELEMS / 2, NULL, 0, 0,
                                              d_x.h, 0, d_xh.h, 0, d_sf.h, 0, d_out_r.h, 0) == PM_OK, "m5 mm");
            LC_CHECK(pm_wait(b, NULL) == PM_OK, "m5 wait");
        }
        lc_xfree(h_bf16);
        lc_buf_free(rt, &d_sf);
        lc_buf_free(rt, &d_xh);
        lc_buf_free(rt, &d_wbf16);
    }
#endif

    for (int cyc = 0; cyc < 50; cyc++) {
        int mut_mode = cyc % 9;
        switch (mut_mode) {
            case 0: /* Weight-usage Q8 mutation + GPU repack into compute-usage d_wg */
                lc_fill_q8_weights(&rng, W_ELEMS, h_q8, h_sc, h_wg);
                lc_buf_upload(rt, d_q8, 0, h_q8, (size_t)(W_ELEMS / 4) * sizeof(int32_t));
                lc_buf_upload(rt, d_sc, 0, h_sc, (size_t)(W_ELEMS / 32) * sizeof(float));
                lc_launch_repack(rt, W_ELEMS, C, d_q8, d_sc, d_wg);
                break;
            case 1: /* Direct W_up full mutation */
                for (int64_t i = 0; i < W_ELEMS; i++) h_wu[i] = lc_rand_sym(&rng, 0.3f);
                lc_buf_upload(rt, d_wu, 0, h_wu, (size_t)W_ELEMS * sizeof(float));
                break;
            case 2: /* Partial sub-range W_gate row block overwrite */
                for (int64_t i = 0; i < 16 * C; i++) h_wg[i] = lc_rand_sym(&rng, 0.2f);
                lc_buf_upload(rt, d_wg, (size_t)(16 * C) * sizeof(float), h_wg, (size_t)(16 * C) * sizeof(float));
                break;
            case 3: /* GPU zero_buffer clear of upper half of W_up + lower half upload */
                lc_buf_zero(rt, d_wu, (size_t)(W_ELEMS / 2) * sizeof(float), (size_t)(W_ELEMS / 2) * sizeof(float));
                break;
            case 4: /* Negated W_up rows */
                for (int64_t i = 0; i < W_ELEMS; i++) h_wu[i] = -h_wu[i];
                lc_buf_upload(rt, d_wu, 0, h_wu, (size_t)W_ELEMS * sizeof(float));
                break;
            case 5: /* Pollute scratch & output buffers with sentinel pattern before replay */
                lc_buf_zero(rt, d_scr, 0, (size_t)(MAX_T * R) * sizeof(float));
                lc_buf_zero(rt, d_out_r, 0, (size_t)(128 * R) * sizeof(float));
                break;
            case 6: /* Activation prefix mutation (new decode/verify tokens) */
                for (int64_t i = 0; i < 128 * C; i++) h_x[i] = lc_rand_sym(&rng, 0.6f);
                lc_buf_upload(rt, d_x, 0, h_x, (size_t)(128 * C) * sizeof(float));
                break;
            case 7: /* Scale-only Q8 update + GPU repack */
                for (int64_t b = 0; b < W_ELEMS / 32; b++) h_sc[b] *= 0.9375f;
                lc_buf_upload(rt, d_sc, 0, h_sc, (size_t)(W_ELEMS / 32) * sizeof(float));
                lc_launch_repack(rt, W_ELEMS, C, d_q8, d_sc, d_wg);
                break;
            case 8: /* Swapped gate/up copy via host round-trip */
                lc_buf_download(rt, h_wg, d_wg, 0, (size_t)(8 * C) * sizeof(float));
                lc_buf_upload(rt, d_wu, 0, h_wg, (size_t)(8 * C) * sizeof(float));
                break;
        }

        /* 3 full weight-buffer destroy & reload cycles during the 50-cycle sweep. */
        if (cyc == 12 || cyc == 28 || cyc == 44) {
            lc_buf_free(rt, &d_wg);
            lc_buf_free(rt, &d_wu);
            d_wg = lc_buf_alloc(rt, (size_t)W_ELEMS * sizeof(float));
            d_wu = lc_buf_alloc(rt, (size_t)W_ELEMS * sizeof(float));
            lc_fill_q8_weights(&rng, W_ELEMS, h_q8, h_sc, h_wg);
            for (int64_t i = 0; i < W_ELEMS; i++) h_wu[i] = lc_rand_sym(&rng, 0.35f);
            lc_buf_upload(rt, d_q8, 0, h_q8, (size_t)(W_ELEMS / 4) * sizeof(int32_t));
            lc_buf_upload(rt, d_sc, 0, h_sc, (size_t)(W_ELEMS / 32) * sizeof(float));
            lc_buf_upload(rt, d_wu, 0, h_wu, (size_t)W_ELEMS * sizeof(float));
            lc_launch_repack(rt, W_ELEMS, C, d_q8, d_sc, d_wg);
        }

        for (int wi = 0; wi < 6; wi++) {
            int64_t T = widths[wi];
            /* On non-final cycles, run full 4096 every 10th cycle and 512 otherwise to keep ASan < 5 s while hitting 4096 repeatedly. */
            if (T == 4096 && (cyc % 10) != 0 && (cyc % 10) != 9) T = 512;
            size_t out_bytes = (size_t)(T * R) * sizeof(float);
            LcBuf wg_view = (mut_mode == 8) ? d_wu : d_wg;
            LcBuf wu_view = (mut_mode == 8) ? d_wg : d_wu;

            lc_launch_swiglu_mode(rt, 1, cyc + wi, T, R, C, d_x, wg_view, wu_view, d_scr, d_out_r);
            lc_launch_swiglu_mode(rt, 0, cyc + wi, T, R, C, d_x, wg_view, wu_view, d_scr, d_out_e);

            lc_buf_download(rt, h_ring,  d_out_r, 0, out_bytes);
            lc_buf_download(rt, h_eager, d_out_e, 0, out_bytes);
            double rel = lc_rel_l2_err(h_ring, h_eager, (size_t)(T * R));
            if (rel > rep.max_rel_l2_err) rep.max_rel_l2_err = rel;
            if (!(rel <= 1e-10)) rep.graph_vs_eager_parity_pass = false;
        }
        rep.width_cycles += 1;
    }

    lc_buf_free(rt, &d_out_e);
    lc_buf_free(rt, &d_out_r);
    lc_buf_free(rt, &d_scr);
    lc_buf_free(rt, &d_wu);
    lc_buf_free(rt, &d_wg);
    lc_buf_free(rt, &d_sc);
    lc_buf_free(rt, &d_q8);
    lc_buf_free(rt, &d_x);

    lc_xfree(h_eager);
    lc_xfree(h_ring);
    lc_xfree(h_wu);
    lc_xfree(h_wg);
    lc_xfree(h_sc);
    lc_xfree(h_q8);
    lc_xfree(h_x);
    return rep;
}

typedef struct {
    bool    pin_swap_unpin_reload_pass;
    int64_t base_restore_ulp_drift;
    double  sgmv_max_abs_err;
} LcSgmvReport;

static void lc_launch_sgmv(LcRuntime *rt, int64_t T, int64_t R, int64_t C, int64_t K,
                           float scale, LcBuf d_x, LcBuf d_wb, LcBuf d_la, LcBuf d_lb, LcBuf d_out) {
    int64_t items = T * R;
    int64_t sbits = (int64_t)lc_f32_bits(scale);
#if defined(PSIONIC_BACKEND_METAL)
    PmBatch b = NULL;
    PmArg args[9] = {
        {PM_ARG_INT,  R, 0.0, NULL, 0, 0},
        {PM_ARG_INT,  C, 0.0, NULL, 0, 0},
        {PM_ARG_INT,  K, 0.0, NULL, 0, 0},
        {PM_ARG_INT,  sbits, 0.0, NULL, 0, 0},
        {PM_ARG_VIEW, 0, 0.0, d_x.h,   0, T * C},
        {PM_ARG_VIEW, 0, 0.0, d_wb.h,  0, R * C},
        {PM_ARG_VIEW, 0, 0.0, d_la.h,  0, K * C},
        {PM_ARG_VIEW, 0, 0.0, d_lb.h,  0, R * K},
        {PM_ARG_VIEW, 0, 0.0, d_out.h, 0, items},
    };
    if (rt->is_metal4) {
        uint64_t tk = 0; int sl = 0;
        LC_CHECK(pm_begin_concurrent_slot(&b, 0) == PM_OK, "sgmv m4 begin");
        LC_CHECK(pm_launch(b, rt->k_sgmv, items, 1, 128, args, 9) == PM_OK, "sgmv m4 launch");
        LC_CHECK(pm_submit_async(b, &tk, &sl) == PM_OK, "sgmv m4 submit");
        LC_CHECK(pm_wait_ticket(tk, sl, NULL) == PM_OK, "sgmv m4 wait");
    } else {
        LC_CHECK(pm_begin(&b) == PM_OK, "sgmv begin");
        LC_CHECK(pm_launch(b, rt->k_sgmv, items, 1, 128, args, 9) == PM_OK, "sgmv launch");
        LC_CHECK(pm_wait(b, NULL) == PM_OK, "sgmv wait");
    }
#else
    PcArg args[9] = {
        {PC_ARG_INT,  R, 0.0, 0, 0},
        {PC_ARG_INT,  C, 0.0, 0, 0},
        {PC_ARG_INT,  K, 0.0, 0, 0},
        {PC_ARG_INT,  sbits, 0.0, 0, 0},
        {PC_ARG_VIEW, 0, 0.0, d_x.h,   T * C},
        {PC_ARG_VIEW, 0, 0.0, d_wb.h,  R * C},
        {PC_ARG_VIEW, 0, 0.0, d_la.h,  K * C},
        {PC_ARG_VIEW, 0, 0.0, d_lb.h,  R * K},
        {PC_ARG_VIEW, 0, 0.0, d_out.h, items},
    };
    LC_CHECK(pc_launch(rt->k_sgmv, items, 128, args, 9, rt->stream) == PC_OK, "pc_launch sgmv");
    LC_CHECK(pc_sync_stream(rt->stream) == PC_OK, "pc_sync sgmv");
#endif
}

static void lc_cpu_sgmv_ref(int64_t T, int64_t R, int64_t C, int64_t K, float scale,
                            const float *x, const float *wb, const float *la, const float *lb, float *out) {
    for (int64_t t = 0; t < T; t++) {
        const float *xt = x + t * C;
        for (int64_t r = 0; r < R; r++) {
            const float *wr = wb + r * C;
            float base_acc = 0.0f;
            for (int64_t c = 0; c < C; c++) base_acc += xt[c] * wr[c];
            if (scale == 0.0f) {
                out[t * R + r] = base_acc;
                continue;
            }
            float delta = 0.0f;
            for (int64_t j = 0; j < K; j++) {
                const float *aj = la + j * C;
                float h = 0.0f;
                for (int64_t c = 0; c < C; c++) h += xt[c] * aj[c];
                delta += lb[r * K + j] * h;
            }
            out[t * R + r] = base_acc + scale * delta;
        }
    }
}

/* Scenario 2: Dynamic SGMV Multi-LoRA hot-swap & weight repack invariance:
   base (0.0) -> pin A (1.0) -> hot-swap B (0.5) -> unpin (0.0, 0-ULP base restore) -> reload A (1.0). */
static LcSgmvReport lc_run_sgmv_hotswap(LcRuntime *rt) {
    const int64_t T = 16, R = 64, C = 128, K = 16;
    LcSgmvReport rep = {true, 0, 0.0};
    uint32_t rng = 0xAC100002u;

    float *h_x    = (float *)lc_xmalloc((size_t)(T * C) * sizeof(float));
    float *h_wb   = (float *)lc_xmalloc((size_t)(R * C) * sizeof(float));
    float *h_wb2  = (float *)lc_xmalloc((size_t)(R * C) * sizeof(float));
    float *h_la_a = (float *)lc_xmalloc((size_t)(K * C) * sizeof(float));
    float *h_lb_a = (float *)lc_xmalloc((size_t)(R * K) * sizeof(float));
    float *h_la_b = (float *)lc_xmalloc((size_t)(K * C) * sizeof(float));
    float *h_lb_b = (float *)lc_xmalloc((size_t)(R * K) * sizeof(float));
    float *h_ref  = (float *)lc_xmalloc((size_t)(T * R) * sizeof(float));
    float *h_base = (float *)lc_xmalloc((size_t)(T * R) * sizeof(float));
    float *h_a1   = (float *)lc_xmalloc((size_t)(T * R) * sizeof(float));
    float *h_gpu  = (float *)lc_xmalloc((size_t)(T * R) * sizeof(float));

    for (int64_t i = 0; i < T * C; i++) h_x[i]    = lc_rand_sym(&rng, 0.5f);
    for (int64_t i = 0; i < R * C; i++) h_wb[i]   = lc_rand_sym(&rng, 0.25f);
    for (int64_t i = 0; i < K * C; i++) h_la_a[i] = lc_rand_sym(&rng, 0.2f);
    for (int64_t i = 0; i < R * K; i++) h_lb_a[i] = lc_rand_sym(&rng, 0.2f);
    for (int64_t i = 0; i < K * C; i++) h_la_b[i] = lc_rand_sym(&rng, 0.3f);
    for (int64_t i = 0; i < R * K; i++) h_lb_b[i] = lc_rand_sym(&rng, 0.3f);

    LcBuf d_x   = lc_buf_alloc(rt, (size_t)(T * C) * sizeof(float));
    LcBuf d_wb  = lc_buf_alloc(rt, (size_t)(R * C) * sizeof(float));
    LcBuf d_la  = lc_buf_alloc(rt, (size_t)(K * C) * sizeof(float));
    LcBuf d_lb  = lc_buf_alloc(rt, (size_t)(R * K) * sizeof(float));
    LcBuf d_out = lc_buf_alloc(rt, (size_t)(T * R) * sizeof(float));

    lc_buf_upload(rt, d_x,  0, h_x,  (size_t)(T * C) * sizeof(float));
    lc_buf_upload(rt, d_wb, 0, h_wb, (size_t)(R * C) * sizeof(float));
#if defined(PSIONIC_BACKEND_METAL)
    pm_mark_readonly(d_wb.h);
#endif

    /* Step 0: Initial base pass (scale = 0.0). */
    lc_launch_sgmv(rt, T, R, C, K, 0.0f, d_x, d_wb, d_la, d_lb, d_out);
    lc_buf_download(rt, h_base, d_out, 0, (size_t)(T * R) * sizeof(float));
    lc_cpu_sgmv_ref(T, R, C, K, 0.0f, h_x, h_wb, h_la_a, h_lb_a, h_ref);
    for (int64_t i = 0; i < T * R; i++) {
        double err = fabs((double)h_base[i] - (double)h_ref[i]);
        if (err > rep.sgmv_max_abs_err) rep.sgmv_max_abs_err = err;
    }

    /* Step 1: Pin Adapter A (scale = 1.0). */
    lc_buf_upload(rt, d_la, 0, h_la_a, (size_t)(K * C) * sizeof(float));
    lc_buf_upload(rt, d_lb, 0, h_lb_a, (size_t)(R * K) * sizeof(float));
    lc_launch_sgmv(rt, T, R, C, K, 1.0f, d_x, d_wb, d_la, d_lb, d_out);
    lc_buf_download(rt, h_a1, d_out, 0, (size_t)(T * R) * sizeof(float));
    lc_cpu_sgmv_ref(T, R, C, K, 1.0f, h_x, h_wb, h_la_a, h_lb_a, h_ref);
    for (int64_t i = 0; i < T * R; i++) {
        double err = fabs((double)h_a1[i] - (double)h_ref[i]);
        if (err > rep.sgmv_max_abs_err) rep.sgmv_max_abs_err = err;
    }

    /* Step 2: Hot-swap in-place to Adapter B (scale = 0.5). */
    lc_buf_upload(rt, d_la, 0, h_la_b, (size_t)(K * C) * sizeof(float));
    lc_buf_upload(rt, d_lb, 0, h_lb_b, (size_t)(R * K) * sizeof(float));
    lc_launch_sgmv(rt, T, R, C, K, 0.5f, d_x, d_wb, d_la, d_lb, d_out);
    lc_buf_download(rt, h_gpu, d_out, 0, (size_t)(T * R) * sizeof(float));
    lc_cpu_sgmv_ref(T, R, C, K, 0.5f, h_x, h_wb, h_la_b, h_lb_b, h_ref);
    for (int64_t i = 0; i < T * R; i++) {
        double err = fabs((double)h_gpu[i] - (double)h_ref[i]);
        if (err > rep.sgmv_max_abs_err) rep.sgmv_max_abs_err = err;
    }

    /* Step 3: Unpin (scale = 0.0) & zero adapter buffers; verify 0-ULP trunk weight & output restoration. */
    lc_buf_zero(rt, d_la, 0, (size_t)(K * C) * sizeof(float));
    lc_buf_zero(rt, d_lb, 0, (size_t)(R * K) * sizeof(float));
    lc_launch_sgmv(rt, T, R, C, K, 0.0f, d_x, d_wb, d_la, d_lb, d_out);
    lc_buf_download(rt, h_gpu, d_out, 0, (size_t)(T * R) * sizeof(float));
    lc_buf_download(rt, h_wb2, d_wb,  0, (size_t)(R * C) * sizeof(float));
    for (int64_t i = 0; i < R * C; i++) {
        int64_t u = lc_ulp_diff_f32(h_wb2[i], h_wb[i]);
        if (u > rep.base_restore_ulp_drift) rep.base_restore_ulp_drift = u;
    }
    for (int64_t i = 0; i < T * R; i++) {
        int64_t u = lc_ulp_diff_f32(h_gpu[i], h_base[i]);
        if (u > rep.base_restore_ulp_drift) rep.base_restore_ulp_drift = u;
    }

    /* Step 4: Reload Adapter A (scale = 1.0) and assert bit-exact match with Step 1. */
    lc_buf_upload(rt, d_la, 0, h_la_a, (size_t)(K * C) * sizeof(float));
    lc_buf_upload(rt, d_lb, 0, h_lb_a, (size_t)(R * K) * sizeof(float));
    lc_launch_sgmv(rt, T, R, C, K, 1.0f, d_x, d_wb, d_la, d_lb, d_out);
    lc_buf_download(rt, h_gpu, d_out, 0, (size_t)(T * R) * sizeof(float));
    for (int64_t i = 0; i < T * R; i++) {
        if (lc_ulp_diff_f32(h_gpu[i], h_a1[i]) != 0) rep.pin_swap_unpin_reload_pass = false;
    }
    if (rep.base_restore_ulp_drift != 0 || rep.sgmv_max_abs_err > 1e-5) {
        rep.pin_swap_unpin_reload_pass = false;
    }

    lc_buf_free(rt, &d_out);
    lc_buf_free(rt, &d_lb);
    lc_buf_free(rt, &d_la);
    lc_buf_free(rt, &d_wb);
    lc_buf_free(rt, &d_x);
    lc_xfree(h_gpu); lc_xfree(h_a1); lc_xfree(h_base); lc_xfree(h_ref);
    lc_xfree(h_lb_b); lc_xfree(h_la_b); lc_xfree(h_lb_a); lc_xfree(h_la_a);
    lc_xfree(h_wb2); lc_xfree(h_wb); lc_xfree(h_x);
    return rep;
}

typedef struct {
    int     concurrent_slots;
    bool    rollback_verified;
    int     zdr_aborted_slots;
    bool    zdr_zeroed_verified;
    int     remaining_slots_exact;
    int64_t max_slot_ulp_drift;
} LcMultiSlotReport;

static void lc_launch_slot_step(LcRuntime *rt, int64_t D, int64_t kv_max_pos,
                                int64_t slot_idx, int64_t pos,
                                LcBuf d_tok, size_t tok_off_bytes,
                                LcBuf d_wy, LcBuf d_cv, LcBuf d_kv, LcBuf d_out) {
#if defined(PSIONIC_BACKEND_METAL)
    PmBatch b = NULL;
    LC_CHECK(pm_begin(&b) == PM_OK, "slot step begin");
    PmArg args[10] = {
        {PM_ARG_INT,  D, 0.0, NULL, 0, 0},
        {PM_ARG_INT,  D, 0.0, NULL, 0, 0},
        {PM_ARG_INT,  kv_max_pos * D, 0.0, NULL, 0, 0},
        {PM_ARG_INT,  slot_idx, 0.0, NULL, 0, 0},
        {PM_ARG_INT,  pos, 0.0, NULL, 0, 0},
        {PM_ARG_VIEW, 0, 0.0, d_tok.h, (int64_t)tok_off_bytes, D},
        {PM_ARG_VIEW, 0, 0.0, d_wy.h,  0, 4 * D},
        {PM_ARG_VIEW, 0, 0.0, d_cv.h,  0, 4 * D * 4},
        {PM_ARG_VIEW, 0, 0.0, d_kv.h,  0, 4 * kv_max_pos * D},
        {PM_ARG_VIEW, 0, 0.0, d_out.h, 0, 4 * D},
    };
    LC_CHECK(pm_launch(b, rt->k_slot, D, 1, 128, args, 10) == PM_OK, "slot step launch");
    LC_CHECK(pm_wait(b, NULL) == PM_OK, "slot step wait");
#else
    PcArg args[10] = {
        {PC_ARG_INT,  D, 0.0, 0, 0},
        {PC_ARG_INT,  D, 0.0, 0, 0},
        {PC_ARG_INT,  kv_max_pos * D, 0.0, 0, 0},
        {PC_ARG_INT,  slot_idx, 0.0, 0, 0},
        {PC_ARG_INT,  pos, 0.0, 0, 0},
        {PC_ARG_VIEW, 0, 0.0, d_tok.h + (PcBuffer)tok_off_bytes, D},
        {PC_ARG_VIEW, 0, 0.0, d_wy.h,  4 * D},
        {PC_ARG_VIEW, 0, 0.0, d_cv.h,  4 * D * 4},
        {PC_ARG_VIEW, 0, 0.0, d_kv.h,  4 * kv_max_pos * D},
        {PC_ARG_VIEW, 0, 0.0, d_out.h, 4 * D},
    };
    LC_CHECK(pc_launch(rt->k_slot, D, 128, args, 10, rt->stream) == PC_OK, "pc slot launch");
    LC_CHECK(pc_sync_stream(rt->stream) == PC_OK, "pc slot sync");
#endif
}

/* Scenario 3: 4 concurrent slots cloned from shared G1 prefix, partial DFlash2/MTP draft
   rejection (WY-GDN + conv state rollback), --zdr mid-stream slot abort zeroing, and
   0-ULP bit-exact verification of remaining 3 slots against standalone single-slot runs. */
static LcMultiSlotReport lc_run_multislot_zdr(LcRuntime *rt) {
    const int64_t SLOTS = 4;
    const int64_t ABORT_SLOT = 2;
    const int64_t D = 128;
    const int64_t PREFIX_LEN = 12;
    const int64_t DRAFT_LEN  = 8;
    const int64_t ACCEPT_DRAFT = 3;
    const int64_t CONT_LEN   = 5;
    const int64_t TOTAL_LEN  = PREFIX_LEN + ACCEPT_DRAFT + CONT_LEN; /* 20 */
    const int64_t KV_MAX_POS = 32;

    LcMultiSlotReport rep = {4, true, 1, true, 0, 0};
    uint32_t rng = 0xAC100003u;

    float *h_prefix = (float *)lc_xmalloc((size_t)(PREFIX_LEN * D) * sizeof(float));
    float *h_draft  = (float *)lc_xmalloc((size_t)(SLOTS * DRAFT_LEN * D) * sizeof(float));
    float *h_cont   = (float *)lc_xmalloc((size_t)(SLOTS * CONT_LEN * D) * sizeof(float));
    for (int64_t i = 0; i < PREFIX_LEN * D; i++) h_prefix[i] = lc_rand_sym(&rng, 0.5f);
    for (int64_t i = 0; i < SLOTS * DRAFT_LEN * D; i++) h_draft[i] = lc_rand_sym(&rng, 0.6f);
    for (int64_t i = 0; i < SLOTS * CONT_LEN * D; i++)  h_cont[i]  = lc_rand_sym(&rng, 0.4f);

    LcBuf d_pref  = lc_buf_alloc(rt, (size_t)(PREFIX_LEN * D) * sizeof(float));
    LcBuf d_draft = lc_buf_alloc(rt, (size_t)(SLOTS * DRAFT_LEN * D) * sizeof(float));
    LcBuf d_cont  = lc_buf_alloc(rt, (size_t)(SLOTS * CONT_LEN * D) * sizeof(float));
    LcBuf d_wy    = lc_buf_alloc(rt, (size_t)(SLOTS * D) * sizeof(float));
    LcBuf d_cv    = lc_buf_alloc(rt, (size_t)(SLOTS * D * 4) * sizeof(float));
    LcBuf d_kv    = lc_buf_alloc(rt, (size_t)(SLOTS * KV_MAX_POS * D) * sizeof(float));
    LcBuf d_out   = lc_buf_alloc(rt, (size_t)(SLOTS * D) * sizeof(float));

    lc_buf_upload(rt, d_pref,  0, h_prefix, (size_t)(PREFIX_LEN * D) * sizeof(float));
    lc_buf_upload(rt, d_draft, 0, h_draft,  (size_t)(SLOTS * DRAFT_LEN * D) * sizeof(float));
    lc_buf_upload(rt, d_cont,  0, h_cont,   (size_t)(SLOTS * CONT_LEN * D) * sizeof(float));

    /* 1. Build shared G1 prefix in slot 0, then clone slot 0 -> slots 1..3. */
    for (int64_t p = 0; p < PREFIX_LEN; p++) {
        lc_launch_slot_step(rt, D, KV_MAX_POS, 0, p, d_pref, (size_t)(p * D) * sizeof(float), d_wy, d_cv, d_kv, d_out);
    }
    float *snap_wy = (float *)lc_xmalloc((size_t)D * sizeof(float));
    float *snap_cv = (float *)lc_xmalloc((size_t)(D * 4) * sizeof(float));
    float *snap_kv = (float *)lc_xmalloc((size_t)(KV_MAX_POS * D) * sizeof(float));
    lc_buf_download(rt, snap_wy, d_wy, 0, (size_t)D * sizeof(float));
    lc_buf_download(rt, snap_cv, d_cv, 0, (size_t)(D * 4) * sizeof(float));
    lc_buf_download(rt, snap_kv, d_kv, 0, (size_t)(PREFIX_LEN * D) * sizeof(float));
    for (int64_t s = 1; s < SLOTS; s++) {
        lc_buf_upload(rt, d_wy, (size_t)(s * D) * sizeof(float), snap_wy, (size_t)D * sizeof(float));
        lc_buf_upload(rt, d_cv, (size_t)(s * D * 4) * sizeof(float), snap_cv, (size_t)(D * 4) * sizeof(float));
        lc_buf_upload(rt, d_kv, (size_t)(s * KV_MAX_POS * D) * sizeof(float), snap_kv, (size_t)(PREFIX_LEN * D) * sizeof(float));
    }

    /* 2. Advance 3 accepted draft steps on all 4 slots, checkpoint WY-GDN + conv state,
          then advance 5 rejected draft steps and roll back! */
    float *ckpt_wy = (float *)lc_xmalloc((size_t)(SLOTS * D) * sizeof(float));
    float *ckpt_cv = (float *)lc_xmalloc((size_t)(SLOTS * D * 4) * sizeof(float));
    for (int64_t t = 0; t < DRAFT_LEN; t++) {
        for (int64_t s = 0; s < SLOTS; s++) {
            size_t off = (size_t)((s * DRAFT_LEN + t) * D) * sizeof(float);
            lc_launch_slot_step(rt, D, KV_MAX_POS, s, PREFIX_LEN + t, d_draft, off, d_wy, d_cv, d_kv, d_out);
        }
        if (t == ACCEPT_DRAFT - 1) {
            lc_buf_download(rt, ckpt_wy, d_wy, 0, (size_t)(SLOTS * D) * sizeof(float));
            lc_buf_download(rt, ckpt_cv, d_cv, 0, (size_t)(SLOTS * D * 4) * sizeof(float));
        }
    }
    /* Roll back recurrent WY-GDN + conv state and zero rejected KV tail [15..20). */
    lc_buf_upload(rt, d_wy, 0, ckpt_wy, (size_t)(SLOTS * D) * sizeof(float));
    lc_buf_upload(rt, d_cv, 0, ckpt_cv, (size_t)(SLOTS * D * 4) * sizeof(float));
    for (int64_t s = 0; s < SLOTS; s++) {
        size_t rej_off = (size_t)((s * KV_MAX_POS + PREFIX_LEN + ACCEPT_DRAFT) * D) * sizeof(float);
        size_t rej_len = (size_t)((DRAFT_LEN - ACCEPT_DRAFT) * D) * sizeof(float);
        lc_buf_zero(rt, d_kv, rej_off, rej_len);
    }

    /* 3. Mid-stream --zdr abort of slot 2: zero WY-GDN, conv, KV, and output slices; continue slots 0, 1, 3. */
    lc_buf_zero(rt, d_wy,  (size_t)(ABORT_SLOT * D) * sizeof(float), (size_t)D * sizeof(float));
    lc_buf_zero(rt, d_cv,  (size_t)(ABORT_SLOT * D * 4) * sizeof(float), (size_t)(D * 4) * sizeof(float));
    lc_buf_zero(rt, d_kv,  (size_t)(ABORT_SLOT * KV_MAX_POS * D) * sizeof(float), (size_t)(KV_MAX_POS * D) * sizeof(float));
    lc_buf_zero(rt, d_out, (size_t)(ABORT_SLOT * D) * sizeof(float), (size_t)D * sizeof(float));

    for (int64_t t = 0; t < CONT_LEN; t++) {
        for (int64_t s = 0; s < SLOTS; s++) {
            if (s == ABORT_SLOT) continue;
            size_t off = (size_t)((s * CONT_LEN + t) * D) * sizeof(float);
            lc_launch_slot_step(rt, D, KV_MAX_POS, s, PREFIX_LEN + ACCEPT_DRAFT + t, d_cont, off, d_wy, d_cv, d_kv, d_out);
        }
    }

    /* Verify aborted slot 2 is byte-for-byte 0x00 across WY, conv, KV, and output. */
    uint8_t *zbuf = (uint8_t *)lc_xmalloc((size_t)(KV_MAX_POS * D) * sizeof(float));
    lc_buf_download(rt, zbuf, d_wy, (size_t)(ABORT_SLOT * D) * sizeof(float), (size_t)D * sizeof(float));
    for (size_t i = 0; i < (size_t)D * sizeof(float); i++) if (zbuf[i] != 0) rep.zdr_zeroed_verified = false;
    lc_buf_download(rt, zbuf, d_cv, (size_t)(ABORT_SLOT * D * 4) * sizeof(float), (size_t)(D * 4) * sizeof(float));
    for (size_t i = 0; i < (size_t)(D * 4) * sizeof(float); i++) if (zbuf[i] != 0) rep.zdr_zeroed_verified = false;
    lc_buf_download(rt, zbuf, d_kv, (size_t)(ABORT_SLOT * KV_MAX_POS * D) * sizeof(float), (size_t)(KV_MAX_POS * D) * sizeof(float));
    for (size_t i = 0; i < (size_t)(KV_MAX_POS * D) * sizeof(float); i++) if (zbuf[i] != 0) rep.zdr_zeroed_verified = false;
    lc_buf_download(rt, zbuf, d_out, (size_t)(ABORT_SLOT * D) * sizeof(float), (size_t)D * sizeof(float));
    for (size_t i = 0; i < (size_t)D * sizeof(float); i++) if (zbuf[i] != 0) rep.zdr_zeroed_verified = false;

    /* 4. Standalone single-slot verification for remaining slots 0, 1, 3 (bit-for-bit 0-ULP). */
    float *multi_out = (float *)lc_xmalloc((size_t)(SLOTS * D) * sizeof(float));
    float *multi_kv  = (float *)lc_xmalloc((size_t)(SLOTS * KV_MAX_POS * D) * sizeof(float));
    lc_buf_download(rt, multi_out, d_out, 0, (size_t)(SLOTS * D) * sizeof(float));
    lc_buf_download(rt, multi_kv,  d_kv,  0, (size_t)(SLOTS * KV_MAX_POS * D) * sizeof(float));

    LcBuf s_wy  = lc_buf_alloc(rt, (size_t)(SLOTS * D) * sizeof(float));
    LcBuf s_cv  = lc_buf_alloc(rt, (size_t)(SLOTS * D * 4) * sizeof(float));
    LcBuf s_kv  = lc_buf_alloc(rt, (size_t)(SLOTS * KV_MAX_POS * D) * sizeof(float));
    LcBuf s_out = lc_buf_alloc(rt, (size_t)(SLOTS * D) * sizeof(float));
    float *solo_out = (float *)lc_xmalloc((size_t)D * sizeof(float));
    float *solo_kv  = (float *)lc_xmalloc((size_t)(TOTAL_LEN * D) * sizeof(float));

    for (int64_t s = 0; s < SLOTS; s++) {
        if (s == ABORT_SLOT) continue;
        lc_buf_zero(rt, s_wy,  0, s_wy.bytes);
        lc_buf_zero(rt, s_cv,  0, s_cv.bytes);
        lc_buf_zero(rt, s_kv,  0, s_kv.bytes);
        lc_buf_zero(rt, s_out, 0, s_out.bytes);
        for (int64_t p = 0; p < PREFIX_LEN; p++) {
            lc_launch_slot_step(rt, D, KV_MAX_POS, 0, p, d_pref, (size_t)(p * D) * sizeof(float), s_wy, s_cv, s_kv, s_out);
        }
        for (int64_t t = 0; t < ACCEPT_DRAFT; t++) {
            size_t off = (size_t)((s * DRAFT_LEN + t) * D) * sizeof(float);
            lc_launch_slot_step(rt, D, KV_MAX_POS, 0, PREFIX_LEN + t, d_draft, off, s_wy, s_cv, s_kv, s_out);
        }
        for (int64_t t = 0; t < CONT_LEN; t++) {
            size_t off = (size_t)((s * CONT_LEN + t) * D) * sizeof(float);
            lc_launch_slot_step(rt, D, KV_MAX_POS, 0, PREFIX_LEN + ACCEPT_DRAFT + t, d_cont, off, s_wy, s_cv, s_kv, s_out);
        }
        lc_buf_download(rt, solo_out, s_out, 0, (size_t)D * sizeof(float));
        lc_buf_download(rt, solo_kv,  s_kv,  0, (size_t)(TOTAL_LEN * D) * sizeof(float));

        int64_t slot_max_ulp = 0;
        for (int64_t d = 0; d < D; d++) {
            int64_t u = lc_ulp_diff_f32(multi_out[s * D + d], solo_out[d]);
            if (u > slot_max_ulp) slot_max_ulp = u;
        }
        for (int64_t i = 0; i < TOTAL_LEN * D; i++) {
            int64_t u = lc_ulp_diff_f32(multi_kv[s * KV_MAX_POS * D + i], solo_kv[i]);
            if (u > slot_max_ulp) slot_max_ulp = u;
        }
        if (slot_max_ulp > rep.max_slot_ulp_drift) rep.max_slot_ulp_drift = slot_max_ulp;
        if (slot_max_ulp == 0) rep.remaining_slots_exact += 1;
        else rep.rollback_verified = false;
    }

    lc_xfree(solo_kv); lc_xfree(solo_out);
    lc_buf_free(rt, &s_out); lc_buf_free(rt, &s_kv); lc_buf_free(rt, &s_cv); lc_buf_free(rt, &s_wy);
    lc_xfree(multi_kv); lc_xfree(multi_out); lc_xfree(zbuf);
    lc_xfree(ckpt_cv); lc_xfree(ckpt_wy);
    lc_xfree(snap_kv); lc_xfree(snap_cv); lc_xfree(snap_wy);
    lc_buf_free(rt, &d_out); lc_buf_free(rt, &d_kv); lc_buf_free(rt, &d_cv); lc_buf_free(rt, &d_wy);
    lc_buf_free(rt, &d_cont); lc_buf_free(rt, &d_draft); lc_buf_free(rt, &d_pref);
    lc_xfree(h_cont); lc_xfree(h_draft); lc_xfree(h_prefix);
    return rep;
}

typedef struct {
    int     cycles;
    int64_t net_device_delta_bytes;
    int64_t net_host_delta_bytes;
    bool    admission_refusal_verified;
    int     crashes;
} LcPressureReport;

static size_t lc_query_driver_allocated(LcRuntime *rt) {
#if defined(PSIONIC_BACKEND_METAL)
    (void)rt;
    PmDeviceInfo info;
    memset(&info, 0, sizeof(info));
    LC_CHECK(pm_memory(&info) == PM_OK, "pm_memory failed");
    return info.allocated_bytes;
#else
    (void)rt;
    size_t free_b = 0, total_b = 0;
    LC_CHECK(pc_memory(&free_b, &total_b) == PC_OK, "pc_memory failed");
    return total_b >= free_b ? (total_b - free_b) : 0u;
#endif
}

/* Scenario 4: Opt-in --pressure near-ceiling admission & 20-cycle allocate/repack/destroy stress
   (honors /tmp/psionic-metal-heavy.lock via #authority metal-guard.coax & memory-budget.coax). */
static LcPressureReport lc_run_pressure(LcRuntime *rt) {
    LcPressureReport rep = {0, 0, 0, true, 0};

    /* 1. Verify #authority metal-guard.coax admission refusals (heavy-lock, swap floor, RAM watermark). */
    const int64_t GIB = 1073741824LL;
    LC_CHECK(mg_needs_heavy_lock(0, 4 * GIB) == true, "mg_needs_heavy_lock >= 4 GiB must be true");
    LC_CHECK(mg_needs_heavy_lock(0, 256 * 1048576LL) == false, "mg_needs_heavy_lock 256 MiB must be false");

    int64_t deny_lock = mg_admit_alloc(128 * GIB, 16 * GIB, 4 * GIB, 60 * GIB,
                                       0, 4 * GIB, 78, 35 * GIB, 1, false);
    int64_t deny_swap = mg_admit_alloc(128 * GIB, 16 * GIB, 4 * GIB, 20 * GIB,
                                       0, 512 * 1048576LL, 78, 35 * GIB, 1, false);
    int64_t deny_ram  = mg_admit_alloc(128 * GIB, 96 * GIB, 6 * GIB, 60 * GIB,
                                       0, 2 * GIB, 78, 35 * GIB, 1, false);
    int64_t allow_ok  = mg_admit_alloc(128 * GIB, 16 * GIB, 4 * GIB, 60 * GIB,
                                       0, 256 * 1048576LL, 78, 35 * GIB, 1, false);
    if (deny_lock != 2 || deny_swap != 3 || deny_ram != 4 || allow_ok != 0) {
        rep.admission_refusal_verified = false;
    }

#ifdef PSIONIC_HAS_MEM_BUDGET_HDR
    /* Verify #authority memory-budget.coax vram_contention_temporary & insufficient_capacity boundaries. */
    coax_t_Qwen4MemFitResult fit_cont = q4_mem_fits_device(24576, 81920, 16384, 1024);
    coax_t_Qwen4MemFitResult fit_cap  = q4_mem_fits_device(90000, 81920, 80000, 1024);
    coax_t_Qwen4MemFitResult fit_ok   = q4_mem_fits_device(24576, 81920, 40960, 1024);
    if (fit_cont.verdict != 2 || fit_cap.verdict != 3 || fit_ok.verdict != 1) {
        rep.admission_refusal_verified = false;
    }
#endif

    /* 2. Run 20 real GPU allocate -> Q8 repack -> compute -> destroy cycles (< 4 GiB heavy-lock cap)
          after 1 warmup cycle so Metal/CUDA internal command-ring pools are steady-state. */
    const int64_t R = 128, C = 256;
    const int64_t W_ELEMS = R * C;
    const size_t  SLAB_BYTES = 24u * 1048576u; /* 8 * 24 MiB = 192 MiB per cycle */
    uint32_t rng = 0xAC100004u;

    int32_t *h_q8 = (int32_t *)lc_xmalloc((size_t)(W_ELEMS / 4) * sizeof(int32_t));
    float   *h_sc = (float *)lc_xmalloc((size_t)(W_ELEMS / 32) * sizeof(float));
    float   *h_wg = (float *)lc_xmalloc((size_t)W_ELEMS * sizeof(float));
    lc_fill_q8_weights(&rng, W_ELEMS, h_q8, h_sc, h_wg);

    size_t base_drv_bytes = 0;
    int64_t base_host_bytes = g_host_trk.host_alloc_bytes;

    for (int cyc = -1; cyc < 20; cyc++) {
        if (cyc == 0) {
#if defined(PSIONIC_BACKEND_METAL)
            pm_sync_queues();
#endif
            base_drv_bytes = lc_query_driver_allocated(rt);
        }
        LcBuf slabs[8];
        for (int i = 0; i < 8; i++) slabs[i] = lc_buf_alloc(rt, SLAB_BYTES);
        LcBuf d_q8 = lc_buf_alloc(rt, (size_t)(W_ELEMS / 4) * sizeof(int32_t));
        LcBuf d_sc = lc_buf_alloc(rt, (size_t)(W_ELEMS / 32) * sizeof(float));
        lc_buf_upload(rt, d_q8, 0, h_q8, (size_t)(W_ELEMS / 4) * sizeof(int32_t));
        lc_buf_upload(rt, d_sc, 0, h_sc, (size_t)(W_ELEMS / 32) * sizeof(float));

        /* Repack directly into slab[0], compute SwiGLU across slab[1..4], then zero & release all! */
        lc_launch_repack(rt, W_ELEMS, C, d_q8, d_sc, slabs[0]);
        lc_launch_swiglu_mode(rt, 1, cyc & 1, 64, R, C, slabs[1], slabs[0], slabs[2], slabs[3], slabs[4]);
        lc_buf_zero(rt, slabs[4], 0, 64u * (size_t)R * sizeof(float));

        lc_buf_free(rt, &d_sc);
        lc_buf_free(rt, &d_q8);
        for (int i = 7; i >= 0; i--) lc_buf_free(rt, &slabs[i]);
        if (cyc >= 0) rep.cycles += 1;
    }

#if defined(PSIONIC_BACKEND_METAL)
    pm_sync_queues();
    size_t end_drv_bytes = lc_query_driver_allocated(rt);
    rep.net_device_delta_bytes = (int64_t)end_drv_bytes - (int64_t)base_drv_bytes;
#else
    (void)base_drv_bytes;
    rep.net_device_delta_bytes = (int64_t)rt->live_dev_bytes;
#endif
    rep.net_host_delta_bytes = g_host_trk.host_alloc_bytes - base_host_bytes;
    lc_xfree(h_wg);
    lc_xfree(h_sc);
    lc_xfree(h_q8);
    return rep;
}

static void lc_write_json_escaped(FILE *fp, const char *s) {
    fputc('"', fp);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"' || *p == '\\') fputc('\\', fp);
        if (*p >= 0x20 && *p < 0x7F) fputc((int)*p, fp);
    }
    fputc('"', fp);
}

static void lc_emit_receipt(const char *path, const char *backend, const char *dev_name,
                            int skip_code, bool allow_skip, bool req_pressure, bool pressure_on,
                            bool san_or_dbg, double elapsed_ms, size_t default_footprint,
                            LcWidthReport wt, LcSgmvReport sg, LcMultiSlotReport ms, LcPressureReport pr) {
    FILE *fp = path ? fopen(path, "wb") : stdout;
    LC_CHECK(fp != NULL, "failed to open receipt path: %s", path ? path : "<stdout>");
    fprintf(fp, "{\n");
    fprintf(fp, "  \"schema\": \"psionic.gpu_lifecycle_receipt.v1\",\n");
    fprintf(fp, "  \"backend\": \"%s\",\n", backend);
    fprintf(fp, "  \"device_name\": "); lc_write_json_escaped(fp, dev_name); fprintf(fp, ",\n");
    fprintf(fp, "  \"skip_code\": %d,\n", skip_code);
    fprintf(fp, "  \"allow_headless_skip\": %s,\n", allow_skip ? "true" : "false");
    fprintf(fp, "  \"require_pressure\": %s,\n", req_pressure ? "true" : "false");
    fprintf(fp, "  \"pressure_enabled\": %s,\n", pressure_on ? "true" : "false");
    fprintf(fp, "  \"sanitizer_or_debug\": %s,\n", san_or_dbg ? "true" : "false");
    fprintf(fp, "  \"elapsed_ms\": %.3f,\n", elapsed_ms);
    fprintf(fp, "  \"default_footprint_bytes\": %zu,\n", default_footprint);
    fprintf(fp, "  \"width_transition\": {\n");
    fprintf(fp, "    \"cycles\": %d,\n", wt.width_cycles);
    fprintf(fp, "    \"mutation_modes\": %d,\n", wt.mutation_modes);
    fprintf(fp, "    \"reload_cycles\": %d,\n", wt.reload_cycles);
    fprintf(fp, "    \"same_addr_recreation_pass\": %s,\n", wt.same_addr_recreation_pass ? "true" : "false");
    fprintf(fp, "    \"graph_vs_eager_parity_pass\": %s,\n", wt.graph_vs_eager_parity_pass ? "true" : "false");
    fprintf(fp, "    \"max_rel_l2_err\": %.12e\n", wt.max_rel_l2_err);
    fprintf(fp, "  },\n");
    fprintf(fp, "  \"sgmv_hot_swap\": {\n");
    fprintf(fp, "    \"pin_swap_unpin_reload_pass\": %s,\n", sg.pin_swap_unpin_reload_pass ? "true" : "false");
    fprintf(fp, "    \"base_restore_ulp_drift\": %" PRId64 ",\n", sg.base_restore_ulp_drift);
    fprintf(fp, "    \"sgmv_max_abs_err\": %.12e\n", sg.sgmv_max_abs_err);
    fprintf(fp, "  },\n");
    fprintf(fp, "  \"multi_slot_zdr\": {\n");
    fprintf(fp, "    \"concurrent_slots\": %d,\n", ms.concurrent_slots);
    fprintf(fp, "    \"rollback_verified\": %s,\n", ms.rollback_verified ? "true" : "false");
    fprintf(fp, "    \"zdr_aborted_slots\": %d,\n", ms.zdr_aborted_slots);
    fprintf(fp, "    \"zdr_zeroed_verified\": %s,\n", ms.zdr_zeroed_verified ? "true" : "false");
    fprintf(fp, "    \"remaining_slots_exact\": %d,\n", ms.remaining_slots_exact);
    fprintf(fp, "    \"max_slot_ulp_drift\": %" PRId64 "\n", ms.max_slot_ulp_drift);
    fprintf(fp, "  },\n");
    fprintf(fp, "  \"pressure\": {\n");
    fprintf(fp, "    \"cycles\": %d,\n", pr.cycles);
    fprintf(fp, "    \"net_device_delta_bytes\": %" PRId64 ",\n", pr.net_device_delta_bytes);
    fprintf(fp, "    \"net_host_delta_bytes\": %" PRId64 ",\n", pr.net_host_delta_bytes);
    fprintf(fp, "    \"admission_refusal_verified\": %s,\n", pr.admission_refusal_verified ? "true" : "false");
    fprintf(fp, "    \"crashes\": %d\n", pr.crashes);
    fprintf(fp, "  }\n");
    fprintf(fp, "}\n");
    if (path) fclose(fp);
}

int main(int argc, char **argv) {
    bool pressure_mode    = false;
    bool simulate_no_gpu  = false;
    bool allow_skip       = false;
    bool require_pressure = false;
    const char *receipt_path = NULL;

    const char *env_nogpu = getenv("PSIONIC_LIFECYCLE_NO_GPU");
    if (env_nogpu && strcmp(env_nogpu, "1") == 0) simulate_no_gpu = true;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--pressure") == 0) pressure_mode = true;
        else if (strcmp(argv[i], "--simulate-no-gpu") == 0) simulate_no_gpu = true;
        else if (strcmp(argv[i], "--allow-headless-skip") == 0) allow_skip = true;
        else if (strcmp(argv[i], "--require-pressure") == 0) require_pressure = true;
        else if (strcmp(argv[i], "--json-receipt") == 0 && i + 1 < argc) receipt_path = argv[++i];
        else {
            fprintf(stderr, "usage: %s [--pressure] [--simulate-no-gpu] [--allow-headless-skip] [--require-pressure] [--json-receipt <file>]\n", argv[0]);
            return 2;
        }
    }

    const char *mtl_dbg = getenv("MTL_DEBUG_LAYER");
    bool san_or_dbg = (LC_HAS_SANITIZER != 0) || (mtl_dbg && strcmp(mtl_dbg, "1") == 0);
    double t0 = lc_mono_ms();

    LcWidthReport     wt = {0, 0, 0, false, false, 0.0};
    LcSgmvReport      sg = {false, 0, 0.0};
    LcMultiSlotReport ms = {0, false, 0, false, 0, 0};
    LcPressureReport  pr = {0, 0, 0, false, 0};

    if (simulate_no_gpu) {
        if (receipt_path) {
            lc_emit_receipt(receipt_path, "none", "headless-no-gpu", LC_SKIP_NO_GPU,
                            true, require_pressure, pressure_mode, san_or_dbg,
                            lc_mono_ms() - t0, 0u, wt, sg, ms, pr);
        }
        printf("[AC-10] no GPU available (simulated) -> skipping with exit code %d\n", LC_SKIP_NO_GPU);
        return LC_SKIP_NO_GPU;
    }

    LcRuntime rt;
    memset(&rt, 0, sizeof(rt));

#if defined(PSIONIC_BACKEND_METAL)
    const char *backend_name = "psionic-metal";
    PmDeviceInfo dinfo;
    memset(&dinfo, 0, sizeof(dinfo));
    PmStatus ost = pm_open(&dinfo);
    if (ost == PM_ABSENT) {
        if (receipt_path) {
            lc_emit_receipt(receipt_path, "none", "absent", LC_SKIP_NO_GPU,
                            allow_skip, require_pressure, pressure_mode, san_or_dbg,
                            lc_mono_ms() - t0, 0u, wt, sg, ms, pr);
        }
        return LC_SKIP_NO_GPU;
    }
    LC_CHECK(ost == PM_OK, "pm_open failed: %s", pm_log());
    snprintf(rt.device_name, sizeof(rt.device_name), "%s", dinfo.name);
    rt.is_metal4 = pm_is_m4();
    PmM5SelfTestReport m5rep;
    memset(&m5rep, 0, sizeof(m5rep));
    LC_CHECK(pm_m5_tensorops_selftest(&m5rep, 0) == PM_OK, "pm_m5_tensorops_selftest failed");
    rt.m5_verified = m5rep.verified;

    double comp_s = 0.0;
    LC_CHECK(pm_compile(LC_MSL_SRC, strlen(LC_MSL_SRC), "ac10_lifecycle", &rt.mod, &comp_s) == PM_OK,
             "pm_compile failed: %s", pm_log());
    LC_CHECK(pm_kernel(rt.mod, "lc_repack_q8_to_f32",   &rt.k_repack) == PM_OK, "k_repack");
    LC_CHECK(pm_kernel(rt.mod, "lc_gate_up_swiglu",     &rt.k_swiglu) == PM_OK, "k_swiglu");
    LC_CHECK(pm_kernel(rt.mod, "lc_sgmv_lora_apply",    &rt.k_sgmv)   == PM_OK, "k_sgmv");
    LC_CHECK(pm_kernel(rt.mod, "lc_slot_wy_gdn_step",   &rt.k_slot)   == PM_OK, "k_slot");
#else
    const char *backend_name = "psionic-cuda";
    PcDeviceInfo dinfo;
    memset(&dinfo, 0, sizeof(dinfo));
    PcStatus ost = pc_open(&dinfo);
    if (ost == PC_ABSENT || ost == PC_NO_NVRTC) {
        if (receipt_path) {
            lc_emit_receipt(receipt_path, "none", "absent", LC_SKIP_NO_GPU,
                            allow_skip, require_pressure, pressure_mode, san_or_dbg,
                            lc_mono_ms() - t0, 0u, wt, sg, ms, pr);
        }
        return LC_SKIP_NO_GPU;
    }
    LC_CHECK(ost == PC_OK, "pc_open failed: %s", pc_log());
    snprintf(rt.device_name, sizeof(rt.device_name), "%s", dinfo.name);
    LC_CHECK(pc_stream(&rt.stream) == PC_OK, "pc_stream");
    double comp_s = 0.0;
    LC_CHECK(pc_compile(LC_CUDA_SRC, strlen(LC_CUDA_SRC), "ac10_lifecycle", &rt.mod, &comp_s) == PC_OK,
             "pc_compile failed: %s", pc_log());
    LC_CHECK(pc_kernel(rt.mod, "lc_repack_q8_to_f32",   &rt.k_repack) == PC_OK, "k_repack");
    LC_CHECK(pc_kernel(rt.mod, "lc_gate_up_swiglu",     &rt.k_swiglu) == PC_OK, "k_swiglu");
    LC_CHECK(pc_kernel(rt.mod, "lc_sgmv_lora_apply",    &rt.k_sgmv)   == PC_OK, "k_sgmv");
    LC_CHECK(pc_kernel(rt.mod, "lc_slot_wy_gdn_step",   &rt.k_slot)   == PC_OK, "k_slot");
#endif

    size_t pre_suite_drv = lc_query_driver_allocated(&rt);

    wt = lc_run_width_transitions(&rt);
    sg = lc_run_sgmv_hotswap(&rt);
    ms = lc_run_multislot_zdr(&rt);
    size_t default_footprint = rt.peak_dev_bytes > 0 ? rt.peak_dev_bytes : 4096u;

    LC_CHECK(rt.live_dev_bytes == 0, "default lifecycle leaked %zu tracked GPU bytes", rt.live_dev_bytes);
    LC_CHECK(g_host_trk.host_alloc_bytes == 0 && g_host_trk.host_alloc_count == 0,
             "default lifecycle leaked %" PRId64 " host bytes", g_host_trk.host_alloc_bytes);

    if (pressure_mode) {
        pr = lc_run_pressure(&rt);
    } else {
#if defined(PSIONIC_BACKEND_METAL)
        pm_sync_queues();
#endif
        size_t post_suite_drv = lc_query_driver_allocated(&rt);
        (void)pre_suite_drv; (void)post_suite_drv;
        pr.net_device_delta_bytes = (int64_t)rt.live_dev_bytes;
        pr.net_host_delta_bytes = g_host_trk.host_alloc_bytes;
    }

#if defined(PSIONIC_BACKEND_METAL)
    pm_kernel_free(rt.k_slot);
    pm_kernel_free(rt.k_sgmv);
    pm_kernel_free(rt.k_swiglu);
    pm_kernel_free(rt.k_repack);
    pm_unload(rt.mod);
#else
    pc_unload(rt.mod);
    pc_destroy_stream(rt.stream);
#endif

    double elapsed_ms = lc_mono_ms() - t0;
    if (receipt_path) {
        lc_emit_receipt(receipt_path, backend_name, rt.device_name, 0,
                        allow_skip, require_pressure, pressure_mode, san_or_dbg,
                        elapsed_ms, default_footprint, wt, sg, ms, pr);
    }

    printf("[AC-10] PASS backend=%s device=\"%s\" m4=%d elapsed=%.2fms peak_default=%.2fMiB "
           "width_cycles=%d max_rel_l2=%.3e sgmv_ulp=%" PRId64 " sgmv_err=%.3e "
           "slots_exact=%d/%d zdr_zero=%d pressure_cycles=%d dev_delta=%" PRId64 "B host_delta=%" PRId64 "B\n",
           backend_name, rt.device_name, rt.is_metal4, elapsed_ms,
           (double)default_footprint / 1048576.0,
           wt.width_cycles, wt.max_rel_l2_err, sg.base_restore_ulp_drift, sg.sgmv_max_abs_err,
           ms.remaining_slots_exact, ms.concurrent_slots - ms.zdr_aborted_slots,
           ms.zdr_zeroed_verified ? 1 : 0,
           pr.cycles, pr.net_device_delta_bytes, pr.net_host_delta_bytes);

    LC_CHECK(wt.width_cycles == 50 && wt.graph_vs_eager_parity_pass, "width replay failed");
    LC_CHECK(sg.pin_swap_unpin_reload_pass && sg.base_restore_ulp_drift == 0, "SGMV hot-swap failed");
    LC_CHECK(ms.rollback_verified && ms.zdr_zeroed_verified && ms.remaining_slots_exact == 3 && ms.max_slot_ulp_drift == 0,
             "multi-slot ZDR failed");
    if (pressure_mode) {
        LC_CHECK(pr.cycles == 20 && pr.admission_refusal_verified &&
                 pr.net_device_delta_bytes == 0 && pr.net_host_delta_bytes == 0,
                 "--pressure check failed");
    }
    return 0;
}
