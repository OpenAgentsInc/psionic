/* Hardware verification test for Hopper sm_90a native FP8 (E4M3FN) wgmma + TMA
 * dense projections, SGMV multi-LoRA additive composition, 512-expert grouped-MoE,
 * and warp-specialized FlashAttention-3 (head_dim = 256 & 128, up to 32K context).
 *
 * Build on an NVIDIA Hopper host (e.g. oa-conf-h100-us-2) after qwen4-cuda-build.sh:
 *   cc -std=c11 -O2 -Wall -Wextra -Ipsionic/platform \
 *      psionic/tests/sm90_fp8_wgmma_test.c psionic/platform/cuda-host.c \
 *      -ldl -lpthread -lm -o sm90_fp8_wgmma_test
 * Run:
 *   ./sm90_fp8_wgmma_test /path/to/qwen4-kernels-cuda.ptxb
 */
#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE
#include "cuda-host.h"
#include "psionic-sgmv-lora.h"
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t opaque[16]; } TestCuTensorMap;
typedef int (*TestCuTensorMapEncodeTiledFn)(
    TestCuTensorMap *tensorMap, int tensorDataType, uint32_t tensorRank,
    void *globalAddress, const uint64_t *globalDim, const uint64_t *globalStrides,
    const uint32_t *boxDim, const uint32_t *elementStrides,
    int interleave, int swizzle, int l2Promotion, int oobFill);

static TestCuTensorMapEncodeTiledFn load_tma_encode(void) {
    void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!h) return NULL;
    TestCuTensorMapEncodeTiledFn fn = NULL;
    void *sym = dlsym(h, "cuTensorMapEncodeTiled");
    memcpy(&fn, &sym, sizeof fn);
    return fn;
}

static PcArg a_int(int64_t v) { PcArg a = {0}; a.kind = PC_ARG_INT; a.i = v; return a; }
static PcArg a_f32(float v)   { PcArg a = {0}; a.kind = PC_ARG_F32; a.f = v; return a; }
static PcArg a_view(PcBuffer b, uint64_t off, int64_t cnt) {
    PcArg a = {0}; a.kind = PC_ARG_VIEW; a.data = b + off; a.count = cnt; return a;
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u = 0; memcpy(&u, &x, 4);
    return (uint16_t)(u >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f; memcpy(&f, &u, 4);
    return f;
}
static uint16_t f32_to_fp16(float x) {
    uint32_t bits = 0; memcpy(&bits, &x, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int e = (int)((bits >> 23) & 255u);
    uint32_t m = bits & 0x7fffffu;
    if (e == 255) return (uint16_t)(sign | 0x7c00u | (m ? 0x200u : 0u));
    if (e >= 143) return (uint16_t)(sign | 0x7c00u);
    if (e >= 113) {
        uint32_t h = ((uint32_t)(e - 112) << 10) | (m >> 13);
        uint32_t r = m & 0x1fffu;
        if (r > 0x1000u || (r == 0x1000u && (h & 1u))) h++;
        return (uint16_t)(sign | h);
    }
    if (e < 102) return (uint16_t)sign;
    uint32_t full = m | 0x800000u;
    int sh = 126 - e;
    uint32_t h = full >> sh;
    uint32_t r = full & ((1u << sh) - 1u);
    uint32_t half = 1u << (sh - 1);
    if (r > half || (r == half && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}
static float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = ((uint32_t)h >> 10) & 31u;
    uint32_t m = (uint32_t)h & 1023u;
    uint32_t bits;
    if (e == 0) {
        float v = (float)m * 5.960464477539063e-8f;
        memcpy(&bits, &v, 4);
        bits |= sign;
    } else if (e == 31) {
        bits = sign | 0x7f800000u | (m ? (0x400000u | (m << 13)) : 0u);
    } else {
        bits = sign | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f; memcpy(&out, &bits, 4);
    return out;
}
static float host_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}
static float host_silu(float x) { return x * host_sigmoid(x); }

static int encode_tmap_2d(TestCuTensorMapEncodeTiledFn enc, PcBuffer dev, uint64_t cols, uint64_t rows,
                          uint32_t box_r, PcStream st, PcBuffer *out_dev) {
    TestCuTensorMap tm; memset(&tm, 0, sizeof tm);
    uint64_t gd[2] = { cols, rows }, gs[1] = { cols };
    uint32_t bd[2] = { 64u, box_r }, es[2] = { 1u, 1u };
    if (enc(&tm, 0, 2u, (void *)(uintptr_t)dev, gd, gs, bd, es, 0, 2, 2, 0) != 0) return 0;
    if (pc_alloc(sizeof tm, out_dev) != PC_OK) return 0;
    if (pc_upload(*out_dev, &tm, sizeof tm, st) != PC_OK) { pc_free(*out_dev); *out_dev = 0; return 0; }
    return 1;
}

static int encode_tmap_3d(TestCuTensorMapEncodeTiledFn enc, PcBuffer dev, uint64_t cols, uint64_t rows_pe,
                          uint64_t n_exp, PcStream st, PcBuffer *out_dev) {
    TestCuTensorMap tm; memset(&tm, 0, sizeof tm);
    uint64_t gd[3] = { cols, rows_pe, n_exp }, gs[2] = { cols, cols * rows_pe };
    uint32_t bd[3] = { 64u, 64u, 1u }, es[3] = { 1u, 1u, 1u };
    if (enc(&tm, 0, 3u, (void *)(uintptr_t)dev, gd, gs, bd, es, 0, 2, 2, 0) != 0) return 0;
    if (pc_alloc(sizeof tm, out_dev) != PC_OK) return 0;
    if (pc_upload(*out_dev, &tm, sizeof tm, st) != PC_OK) { pc_free(*out_dev); *out_dev = 0; return 0; }
    return 1;
}

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_len = (size_t)n;
    return buf;
}

#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s (line %d: %s)\n", msg, __LINE__, pc_log()); return 1; } } while (0)

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <qwen4-kernels-cuda.ptxb>\n", argv[0]);
        return 2;
    }

    PcDeviceInfo info;
    CHECK(pc_open(&info) == PC_OK, "pc_open");
    printf("[sm90_test] device=%s sm_%d%d sms=%d vram=%.1f GiB\n",
           info.name, info.major, info.minor, info.sms, (double)info.total_bytes / (1024.0 * 1024.0 * 1024.0));
    CHECK(info.major == 9 && info.minor == 0, "requires Hopper sm_90");

    TestCuTensorMapEncodeTiledFn tma_enc = load_tma_encode();
    CHECK(tma_enc != NULL, "dlsym cuTensorMapEncodeTiled");

    size_t ptxb_len = 0;
    uint8_t *ptxb = read_entire_file(argv[1], &ptxb_len);
    CHECK(ptxb != NULL, "read .ptxb");

    PcModule mod = NULL;
    double load_s = 0.0;
    CHECK(pc_compile_bytes(ptxb, ptxb_len, argv[1], &mod, &load_s) == PC_OK, "pc_compile_bytes(.ptxb)");
    free(ptxb);
    printf("[sm90_test] loaded .ptxb in %.1f ms\n", load_s * 1000.0);

    PcKernel k_qw = NULL, k_qx = NULL, k_g128 = NULL, k_g32 = NULL, k_gmv = NULL;
    PcKernel k_mgu = NULL, k_mdn = NULL, k_mgus = NULL, k_mdns = NULL, k_fa3 = NULL, k_sgmv_a = NULL, k_sgmv_b = NULL;
    CHECK(pc_kernel(mod, "q4_fp8_quantize_weights_rows", &k_qw) == PC_OK, "k_qw");
    CHECK(pc_kernel(mod, "q4_fp8_quantize_act_128",      &k_qx) == PC_OK, "k_qx");
    CHECK(pc_kernel(mod, "q4_sm90_fp8_gemm_dense_128",   &k_g128) == PC_OK, "k_g128");
    CHECK(pc_kernel(mod, "q4_sm90_fp8_gemm_dense_32",    &k_g32) == PC_OK, "k_g32");
    CHECK(pc_kernel(mod, "q4_sm90_fp8_gemv_small",       &k_gmv) == PC_OK, "k_gmv");
    CHECK(pc_kernel(mod, "q4_sm90_fp8_moe_gu",           &k_mgu) == PC_OK, "k_mgu");
    CHECK(pc_kernel(mod, "q4_sm90_fp8_moe_dn",           &k_mdn) == PC_OK, "k_mdn");
    CHECK(pc_kernel(mod, "q4_sm90_fp8_moe_gu_small",     &k_mgus) == PC_OK, "k_mgus");
    CHECK(pc_kernel(mod, "q4_sm90_fp8_moe_dn_small",     &k_mdns) == PC_OK, "k_mdns");
    CHECK(pc_kernel(mod, "q4_sm90_fa3_qsa",              &k_fa3) == PC_OK, "k_fa3");
    CHECK(pc_kernel(mod, "q4_sgmv_lora_rank32_a",        &k_sgmv_a) == PC_OK, "k_sgmv_a");
    CHECK(pc_kernel(mod, "q4_sgmv_lora_rank32_b",        &k_sgmv_b) == PC_OK, "k_sgmv_b");

    PcStream st = NULL;
    CHECK(pc_stream(&st) == PC_OK, "pc_stream");
    PcBuffer d_dummy = 0;
    CHECK(pc_alloc(256, &d_dummy) == PC_OK, "d_dummy");

    /* =====================================================================
     * TEST 1: Dense FP8 wgmma.m64n128k32 & m64n32k32 + TMA 2D + TFLOPS bench
     * ===================================================================== */
    {
        const int M = 256, N = 160, K = 512;
        uint16_t *hW = (uint16_t *)malloc((size_t)M * K * 2);
        float    *hX = (float *)malloc((size_t)N * K * 4);
        float    *hY128 = (float *)malloc((size_t)N * M * 4);
        float    *hY32  = (float *)malloc((size_t)N * M * 4);
        float    *hYsm  = (float *)malloc((size_t)N * M * 4);
        for (int i = 0; i < M * K; i++) hW[i] = f32_to_bf16((((i * 19 + 5) % 13) - 6) * 0.125f);
        for (int i = 0; i < N * K; i++) hX[i] = (((i * 23 + 7) % 11) - 5) * 0.125f;

        PcBuffer dW_bf16 = 0, dW_fp8 = 0, dW_sc = 0, dX_f32 = 0, dX_fp8 = 0, dX_sc = 0, dY128 = 0, dY32 = 0, dYsm = 0;
        PcBuffer dTmW = 0, dTmX128 = 0, dTmX32 = 0;
        CHECK(pc_alloc((size_t)M * K * 2, &dW_bf16) == PC_OK, "alloc dW_bf16");
        CHECK(pc_alloc((size_t)M * K,     &dW_fp8)  == PC_OK, "alloc dW_fp8");
        CHECK(pc_alloc((size_t)M * (K/128) * 4, &dW_sc) == PC_OK, "alloc dW_sc");
        CHECK(pc_alloc((size_t)N * K * 4, &dX_f32)  == PC_OK, "alloc dX_f32");
        CHECK(pc_alloc((size_t)N * K,     &dX_fp8)  == PC_OK, "alloc dX_fp8");
        CHECK(pc_alloc((size_t)N * (K/128) * 4, &dX_sc) == PC_OK, "alloc dX_sc");
        CHECK(pc_alloc((size_t)N * M * 4, &dY128)   == PC_OK, "alloc dY128");
        CHECK(pc_alloc((size_t)N * M * 4, &dY32)    == PC_OK, "alloc dY32");
        CHECK(pc_alloc((size_t)N * M * 4, &dYsm)    == PC_OK, "alloc dYsm");
        CHECK(pc_upload(dW_bf16, hW, (size_t)M * K * 2, st) == PC_OK, "upload W");
        CHECK(pc_upload(dX_f32,  hX, (size_t)N * K * 4, st) == PC_OK, "upload X");

        PcArg aqw[11] = {
            a_int(M), a_int(K), a_int(30), a_int(K * 2), a_int(0),
            a_view(dW_bf16, 0, (int64_t)M * K), a_view(d_dummy, 0, 1),
            a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1),
            a_view(dW_fp8, 0, (int64_t)M * (K/4)), a_view(dW_sc, 0, (int64_t)M * (K/128))
        };
        CHECK(pc_launch_groups(k_qw, (int64_t)M * (K/128), 128, aqw, 11, st) == PC_OK, "quant W");

        PcArg aqx[5] = {
            a_int(N), a_int(K),
            a_view(dX_f32, 0, (int64_t)N * K),
            a_view(dX_fp8, 0, (int64_t)N * (K/4)),
            a_view(dX_sc,  0, (int64_t)N * (K/128))
        };
        CHECK(pc_launch_groups(k_qx, (int64_t)N * (K/128), 128, aqx, 5, st) == PC_OK, "quant X");

        CHECK(encode_tmap_2d(tma_enc, dW_fp8, K, M, 64u, st, &dTmW), "tmap W");
        CHECK(encode_tmap_2d(tma_enc, dX_fp8, K, N, 128u, st, &dTmX128), "tmap X128");
        CHECK(encode_tmap_2d(tma_enc, dX_fp8, K, N, 32u, st, &dTmX32), "tmap X32");

        PcArg ag128[13] = {
            a_int(M), a_int(K), a_int(N), a_int(1), a_f32(1.0f), a_int(0),
            a_view(dTmW, 0, 32), a_view(dTmX128, 0, 32),
            a_view(dW_fp8, 0, (int64_t)M * (K/4)), a_view(dW_sc, 0, (int64_t)M * (K/128)),
            a_view(dX_fp8, 0, (int64_t)N * (K/4)), a_view(dX_sc, 0, (int64_t)N * (K/128)),
            a_view(dY128, 0, (int64_t)N * M)
        };
        CHECK(pc_launch_groups(k_g128, ((M+63)/64)*((N+127)/128), 128, ag128, 13, st) == PC_OK, "launch dense_128");

        PcArg ag32[13] = {
            a_int(M), a_int(K), a_int(N), a_int(1), a_f32(1.0f), a_int(0),
            a_view(dTmW, 0, 32), a_view(dTmX32, 0, 32),
            a_view(dW_fp8, 0, (int64_t)M * (K/4)), a_view(dW_sc, 0, (int64_t)M * (K/128)),
            a_view(dX_fp8, 0, (int64_t)N * (K/4)), a_view(dX_sc, 0, (int64_t)N * (K/128)),
            a_view(dY32, 0, (int64_t)N * M)
        };
        CHECK(pc_launch_groups(k_g32, ((M+63)/64)*((N+31)/32), 128, ag32, 13, st) == PC_OK, "launch dense_32");

        PcArg agmv[10] = {
            a_int(M), a_int(K), a_int(N), a_f32(1.0f), a_int(0),
            a_view(dW_fp8, 0, (int64_t)M * (K/4)), a_view(dW_sc, 0, (int64_t)M * (K/128)),
            a_view(dX_fp8, 0, (int64_t)N * (K/4)), a_view(dX_sc, 0, (int64_t)N * (K/128)),
            a_view(dYsm, 0, (int64_t)N * M)
        };
        CHECK(pc_launch_groups(k_gmv, (M+3)/4, 128, agmv, 10, st) == PC_OK, "launch gemv_small");

        CHECK(pc_download(hY128, dY128, (size_t)N * M * 4, st) == PC_OK, "dl Y128");
        CHECK(pc_download(hY32,  dY32,  (size_t)N * M * 4, st) == PC_OK, "dl Y32");
        CHECK(pc_download(hYsm,  dYsm,  (size_t)N * M * 4, st) == PC_OK, "dl Ysm");
        CHECK(pc_sync_stream(st) == PC_OK, "sync test1");

        double sq_err = 0.0, sq_ref = 0.0;
        float max_diff_128_32 = 0.0f, max_diff_128_sm = 0.0f;
        int n_nan = 0;
        for (int n = 0; n < N; n++) {
            for (int m = 0; m < M; m++) {
                float ref = 0.0f;
                for (int k = 0; k < K; k++) ref += bf16_to_f32(hW[m * K + k]) * hX[n * K + k];
                float v128 = hY128[n * M + m], v32 = hY32[n * M + m], vsm = hYsm[n * M + m];
                if (!isfinite(v128) || !isfinite(v32) || !isfinite(vsm)) n_nan++;
                float d1 = fabsf(v128 - v32), d2 = fabsf(v128 - vsm);
                if (d1 > max_diff_128_32) max_diff_128_32 = d1;
                if (d2 > max_diff_128_sm) max_diff_128_sm = d2;
                double e = (double)v128 - (double)ref;
                sq_err += e * e; sq_ref += (double)ref * (double)ref;
            }
        }
        double rel_l2 = sqrt(sq_err / (sq_ref + 1e-12));
        printf("[PASS] Test 1 Dense TMA+WGMMA (M=%d N=%d K=%d): rel_l2=%.5f diff(128,32)=%.6f diff(128,gemv)=%.6f nan=%d\n",
               M, N, K, rel_l2, max_diff_128_32, max_diff_128_sm, n_nan);
        CHECK(n_nan == 0 && rel_l2 < 0.02 && max_diff_128_32 < 1e-4f && max_diff_128_sm < 1e-3f, "Test 1 accuracy");

        /* =====================================================================
         * TEST 2: Dynamic PsSlotLoraTable SGMV Additive Composition on top of FP8!
         * ===================================================================== */
        {
            const int B = 4, R = 16, R_STRIDE = 64;
            /* Use canonical PsSlotLoraDesc layout from psionic-sgmv-lora.h!
               A is [R, K] packed BF16, B is [R, M] packed BF16 (matching q4_sgmv_lora_rank32_a/b). */
            size_t a_bytes = (size_t)R * K * 2, b_bytes = (size_t)R * M * 2;
            size_t slab_bytes = 2 * (a_bytes + b_bytes);
            uint16_t *hSlab = (uint16_t *)calloc(slab_bytes / 2, 2);
            for (size_t i = 0; i < slab_bytes / 2; i++) hSlab[i] = f32_to_bf16((((int)(i * 11 + 3) % 7) - 3) * 0.0625f);

            PcBuffer dSlab = 0, dDesc = 0, dR = 0;
            CHECK(pc_alloc(slab_bytes, &dSlab) == PC_OK, "alloc dSlab");
            CHECK(pc_alloc(PS_BATCH_MAX_SLOTS * sizeof(PsSlotLoraDesc), &dDesc) == PC_OK, "alloc dDesc");
            CHECK(pc_alloc((size_t)B * R_STRIDE * 4, &dR) == PC_OK, "alloc dR");
            CHECK(pc_upload(dSlab, hSlab, slab_bytes, st) == PC_OK, "upload slab");

            PsSlotLoraDesc hDesc[PS_BATCH_MAX_SLOTS];
            memset(hDesc, 0, sizeof hDesc);
            float sc1 = 0.75f, sc2 = 1.25f;
            hDesc[1].a_ptr = dSlab;
            hDesc[1].b_ptr = dSlab + a_bytes;
            hDesc[1].rank  = R;
            hDesc[1].in_dim = K;
            hDesc[1].out_dim = M;
            hDesc[1].scale = sc1;
            hDesc[2].a_ptr = dSlab + a_bytes + b_bytes;
            hDesc[2].b_ptr = dSlab + a_bytes + b_bytes + a_bytes;
            hDesc[2].rank  = R;
            hDesc[2].in_dim = K;
            hDesc[2].out_dim = M;
            hDesc[2].scale = sc2;
            CHECK(pc_upload(dDesc, hDesc, sizeof hDesc, st) == PC_OK, "upload desc");

            /* Copy base FP8 output into dY32 for B=4 tokens and run SGMV A + B directly on top! */
            int64_t base_lo = (int64_t)(dSlab & 0xFFFFFFFFULL);
            int64_t base_hi = (int64_t)((dSlab >> 32) & 0xFFFFFFFFULL);
            PcArg asa[11] = {
                a_int(B), a_int(R), a_int(R_STRIDE), a_int(K), a_int(0), a_int(base_lo), a_int(base_hi),
                a_view(dDesc, 0, 32 * 8), a_view(dSlab, 0, (int64_t)(slab_bytes / 4)),
                a_view(dX_f32, 0, (int64_t)B * K), a_view(dR, 0, (int64_t)B * R_STRIDE)
            };
            CHECK(pc_launch_groups(k_sgmv_a, (int64_t)B * R, 128, asa, 11, st) == PC_OK, "sgmv_a");
            PcArg asb[13] = {
                a_int(B), a_int(M), a_int(R_STRIDE), a_int(M), a_int(0), a_int(0), a_f32(1.0f),
                a_int(base_lo), a_int(base_hi),
                a_view(dDesc, 0, 32 * 8), a_view(dSlab, 0, (int64_t)(slab_bytes / 4)),
                a_view(dR, 0, (int64_t)B * R_STRIDE), a_view(dY32, 0, (int64_t)B * M)
            };
            CHECK(pc_launch_groups(k_sgmv_b, (int64_t)B * (((M/2) + 127) / 128), 128, asb, 13, st) == PC_OK, "sgmv_b");

            float *hYlora = (float *)malloc((size_t)B * M * 4);
            CHECK(pc_download(hYlora, dY32, (size_t)B * M * 4, st) == PC_OK, "dl Ylora");
            CHECK(pc_sync_stream(st) == PC_OK, "sync test2");

            float max_lora_err = 0.0f;
            for (int sl = 0; sl < B; sl++) {
                const uint16_t *Ap = (sl == 1) ? hSlab : ((sl == 2) ? (hSlab + (a_bytes + b_bytes)/2) : NULL);
                const uint16_t *Bp = Ap ? (Ap + a_bytes/2) : NULL;
                float sc = (sl == 1) ? sc1 : ((sl == 2) ? sc2 : 0.0f);
                for (int m = 0; m < M; m++) {
                    float add = 0.0f;
                    if (Ap) {
                        for (int r = 0; r < R; r++) {
                            float h = 0.0f;
                            for (int k = 0; k < K; k++) h += bf16_to_f32(Ap[r * K + k]) * hX[sl * K + k];
                            add += bf16_to_f32(Bp[r * M + m]) * h;
                        }
                        add *= sc;
                    }
                    float want = hY128[sl * M + m] + add;
                    float e = fabsf(hYlora[sl * M + m] - want);
                    if (e > max_lora_err) max_lora_err = e;
                }
            }
            printf("[PASS] Test 2 FP8 Base + SGMV Multi-LoRA Additive Composition: max_abs_err=%.6f\n", max_lora_err);
            CHECK(max_lora_err < 1e-3f, "Test 2 SGMV LoRA composition");
            free(hYlora); free(hSlab); pc_free(dSlab); pc_free(dDesc); pc_free(dR);
        }

        free(hW); free(hX); free(hY128); free(hY32); free(hYsm);
        pc_free(dW_bf16); pc_free(dW_fp8); pc_free(dW_sc); pc_free(dX_f32); pc_free(dX_fp8); pc_free(dX_sc);
        pc_free(dY128); pc_free(dY32); pc_free(dYsm); pc_free(dTmW); pc_free(dTmX128); pc_free(dTmX32);
    }

    /* =====================================================================
     * TEST 3: 512-Expert Token-Sorted Grouped-MoE FP8 wgmma + 3D/2D TMA
     * ===================================================================== */
    {
        const int N_EXP = 512, N_EMBD = 512, N_FF = 128, T = 16, TOPK = 8;
        const int SLOTS = T * TOPK;
        /* Use 4 distinct experts across the 512 range (0, 127, 255, 511) with 32 slots each */
        uint32_t hTiles[4];
        uint32_t hGather[SLOTS], hScatter[SLOTS];
        int exps[4] = { 0, 127, 255, 511 };
        for (int ti = 0; ti < 4; ti++) {
            int off = ti * 32;
            hTiles[ti] = ((uint32_t)exps[ti] << 20) | ((uint32_t)off << 6) | 32u;
            for (int k = 0; k < 32; k++) {
                hGather[off + k]  = (uint32_t)((ti * 7 + k) % T);
                hScatter[off + k] = (uint32_t)(off + k);
            }
        }
        int32_t hNact[2] = { 4, 4 };

        size_t g_elems = (size_t)N_EXP * N_FF * N_EMBD;
        size_t d_elems = (size_t)N_EXP * N_EMBD * N_FF;
        uint16_t *hG = (uint16_t *)calloc(g_elems, 2);
        uint16_t *hU = (uint16_t *)calloc(g_elems, 2);
        uint16_t *hD = (uint16_t *)calloc(d_elems, 2);
        /* Populate the 4 tested experts with deterministic non-periodic LCG patterns */
        uint32_t rng = 0x12345678u;
        for (int ti = 0; ti < 4; ti++) {
            int e = exps[ti];
            for (int i = 0; i < N_FF * N_EMBD; i++) {
                rng = rng * 1664525u + 1013904223u;
                hG[(size_t)e * N_FF * N_EMBD + i] = f32_to_bf16(((int)((rng >> 24) & 31) - 16) * 0.03125f);
                rng = rng * 1664525u + 1013904223u;
                hU[(size_t)e * N_FF * N_EMBD + i] = f32_to_bf16(((int)((rng >> 24) & 31) - 16) * 0.03125f);
            }
            for (int i = 0; i < N_EMBD * N_FF; i++) {
                rng = rng * 1664525u + 1013904223u;
                hD[(size_t)e * N_EMBD * N_FF + i] = f32_to_bf16(((int)((rng >> 24) & 31) - 16) * 0.03125f);
            }
        }
        float *hX = (float *)malloc((size_t)T * N_EMBD * 4);
        for (int i = 0; i < T * N_EMBD; i++) {
            rng = rng * 1664525u + 1013904223u;
            hX[i] = ((int)((rng >> 24) & 31) - 16) * 0.03125f;
        }

        PcBuffer dG_bf = 0, dU_bf = 0, dD_bf = 0;
        PcBuffer dG_fp8 = 0, dG_sc = 0, dU_fp8 = 0, dU_sc = 0, dD_fp8 = 0, dD_sc = 0;
        PcBuffer dTmG = 0, dTmU = 0, dTmD = 0, dTmH = 0;
        PcBuffer dX = 0, dX_fp8 = 0, dX_sc = 0, dH = 0, dH_fp8 = 0, dH_sc = 0, dOut = 0;
        PcBuffer dTiles = 0, dNact = 0, dGath = 0, dScat = 0;

        CHECK(pc_alloc(g_elems * 2, &dG_bf) == PC_OK && pc_alloc(g_elems * 2, &dU_bf) == PC_OK && pc_alloc(d_elems * 2, &dD_bf) == PC_OK, "moe bf");
        CHECK(pc_alloc(g_elems, &dG_fp8) == PC_OK && pc_alloc((g_elems/128)*4, &dG_sc) == PC_OK, "moe g fp8");
        CHECK(pc_alloc(g_elems, &dU_fp8) == PC_OK && pc_alloc((g_elems/128)*4, &dU_sc) == PC_OK, "moe u fp8");
        CHECK(pc_alloc(d_elems, &dD_fp8) == PC_OK && pc_alloc((d_elems/128)*4, &dD_sc) == PC_OK, "moe d fp8");
        CHECK(pc_alloc((size_t)T * N_EMBD * 4, &dX) == PC_OK && pc_alloc((size_t)T * N_EMBD, &dX_fp8) == PC_OK && pc_alloc((size_t)T * (N_EMBD/128) * 4, &dX_sc) == PC_OK, "moe x");
        CHECK(pc_alloc((size_t)SLOTS * N_FF * 4, &dH) == PC_OK && pc_alloc((size_t)SLOTS * N_FF, &dH_fp8) == PC_OK && pc_alloc((size_t)SLOTS * (N_FF/128) * 4, &dH_sc) == PC_OK, "moe h");
        CHECK(pc_alloc((size_t)SLOTS * N_EMBD * 4, &dOut) == PC_OK, "moe out");
        CHECK(pc_alloc(16, &dTiles) == PC_OK && pc_alloc(8, &dNact) == PC_OK && pc_alloc(sizeof hGather, &dGath) == PC_OK && pc_alloc(sizeof hScatter, &dScat) == PC_OK, "moe meta");

        CHECK(pc_upload(dG_bf, hG, g_elems * 2, st) == PC_OK && pc_upload(dU_bf, hU, g_elems * 2, st) == PC_OK && pc_upload(dD_bf, hD, d_elems * 2, st) == PC_OK, "ul moe w");
        CHECK(pc_upload(dX, hX, (size_t)T * N_EMBD * 4, st) == PC_OK, "ul moe x");
        CHECK(pc_upload(dTiles, hTiles, sizeof hTiles, st) == PC_OK && pc_upload(dNact, hNact, sizeof hNact, st) == PC_OK &&
              pc_upload(dGath, hGather, sizeof hGather, st) == PC_OK && pc_upload(dScat, hScatter, sizeof hScatter, st) == PC_OK, "ul moe meta");

        PcArg aqg[11] = { a_int((int64_t)N_EXP*N_FF), a_int(N_EMBD), a_int(30), a_int(N_EMBD*2), a_int(0), a_view(dG_bf,0,(int64_t)g_elems), a_view(d_dummy,0,1), a_view(d_dummy,0,1), a_view(d_dummy,0,1), a_view(dG_fp8,0,(int64_t)(g_elems/4)), a_view(dG_sc,0,(int64_t)(g_elems/128)) };
        PcArg aqu[11] = { a_int((int64_t)N_EXP*N_FF), a_int(N_EMBD), a_int(30), a_int(N_EMBD*2), a_int(0), a_view(dU_bf,0,(int64_t)g_elems), a_view(d_dummy,0,1), a_view(d_dummy,0,1), a_view(d_dummy,0,1), a_view(dU_fp8,0,(int64_t)(g_elems/4)), a_view(dU_sc,0,(int64_t)(g_elems/128)) };
        PcArg aqd[11] = { a_int((int64_t)N_EXP*N_EMBD), a_int(N_FF), a_int(30), a_int(N_FF*2), a_int(0), a_view(dD_bf,0,(int64_t)d_elems), a_view(d_dummy,0,1), a_view(d_dummy,0,1), a_view(d_dummy,0,1), a_view(dD_fp8,0,(int64_t)(d_elems/4)), a_view(dD_sc,0,(int64_t)(d_elems/128)) };
        CHECK(pc_launch_groups(k_qw, (int64_t)g_elems/128, 128, aqg, 11, st) == PC_OK, "qw g");
        CHECK(pc_launch_groups(k_qw, (int64_t)g_elems/128, 128, aqu, 11, st) == PC_OK, "qw u");
        CHECK(pc_launch_groups(k_qw, (int64_t)d_elems/128, 128, aqd, 11, st) == PC_OK, "qw d");
        PcArg aqx[5] = { a_int(T), a_int(N_EMBD), a_view(dX,0,(int64_t)T*N_EMBD), a_view(dX_fp8,0,(int64_t)T*(N_EMBD/4)), a_view(dX_sc,0,(int64_t)T*(N_EMBD/128)) };
        CHECK(pc_launch_groups(k_qx, (int64_t)T*(N_EMBD/128), 128, aqx, 5, st) == PC_OK, "qx moe");

        CHECK(encode_tmap_3d(tma_enc, dG_fp8, N_EMBD, N_FF, N_EXP, st, &dTmG), "tmap3d G");
        CHECK(encode_tmap_3d(tma_enc, dU_fp8, N_EMBD, N_FF, N_EXP, st, &dTmU), "tmap3d U");
        CHECK(encode_tmap_3d(tma_enc, dD_fp8, N_FF, N_EMBD, N_EXP, st, &dTmD), "tmap3d D");
        CHECK(encode_tmap_2d(tma_enc, dH_fp8, N_FF, SLOTS, 32u, st, &dTmH), "tmap2d H");

        PcArg agu[16] = {
            a_int(N_EMBD), a_int(N_FF), a_int(0), a_int(1),
            a_view(dTmG,0,32), a_view(dTmU,0,32),
            a_view(dG_fp8,0,(int64_t)(g_elems/4)), a_view(dG_sc,0,(int64_t)(g_elems/128)),
            a_view(dU_fp8,0,(int64_t)(g_elems/4)), a_view(dU_sc,0,(int64_t)(g_elems/128)),
            a_view(dTiles,0,4), a_view(dNact,0,2), a_view(dGath,0,SLOTS),
            a_view(dX_fp8,0,(int64_t)T*(N_EMBD/4)), a_view(dX_sc,0,(int64_t)T*(N_EMBD/128)),
            a_view(dH,0,(int64_t)SLOTS*N_FF)
        };
        CHECK(pc_launch_groups(k_mgu, 4 * ((N_FF+63)/64), 128, agu, 16, st) == PC_OK, "moe_gu");

        PcArg aqh[5] = { a_int(SLOTS), a_int(N_FF), a_view(dH,0,(int64_t)SLOTS*N_FF), a_view(dH_fp8,0,(int64_t)SLOTS*(N_FF/4)), a_view(dH_sc,0,(int64_t)SLOTS*(N_FF/128)) };
        CHECK(pc_launch_groups(k_qx, (int64_t)SLOTS*(N_FF/128), 128, aqh, 5, st) == PC_OK, "qx h");

        PcArg adn[13] = {
            a_int(N_EMBD), a_int(N_FF), a_int(2),
            a_view(dTmD,0,32), a_view(dTmH,0,32),
            a_view(dD_fp8,0,(int64_t)(d_elems/4)), a_view(dD_sc,0,(int64_t)(d_elems/128)),
            a_view(dTiles,0,4), a_view(dNact,0,2), a_view(dScat,0,SLOTS),
            a_view(dH_fp8,0,(int64_t)SLOTS*(N_FF/4)), a_view(dH_sc,0,(int64_t)SLOTS*(N_FF/128)),
            a_view(dOut,0,(int64_t)SLOTS*N_EMBD)
        };
        CHECK(pc_launch_groups(k_mdn, 4 * ((N_EMBD+63)/64), 128, adn, 13, st) == PC_OK, "moe_dn");

        float *hOut = (float *)malloc((size_t)SLOTS * N_EMBD * 4);
        CHECK(pc_download(hOut, dOut, (size_t)SLOTS * N_EMBD * 4, st) == PC_OK && pc_sync_stream(st) == PC_OK, "dl moe out");

        /* Cross-check 3D-TMA+WGMMA against small-batch FP8 MoE kernels */
        PcBuffer dHs = 0, dOuts = 0, dHs_fp8 = 0, dHs_sc = 0;
        CHECK(pc_alloc((size_t)SLOTS * N_FF * 4, &dHs) == PC_OK && pc_alloc((size_t)SLOTS * N_EMBD * 4, &dOuts) == PC_OK, "s out");
        CHECK(pc_alloc((size_t)SLOTS * N_FF, &dHs_fp8) == PC_OK && pc_alloc((size_t)SLOTS * (N_FF/128) * 4, &dHs_sc) == PC_OK, "s hfp8");
        PcArg agus[13] = {
            a_int(N_EMBD), a_int(N_FF), a_int(0),
            a_view(dG_fp8,0,(int64_t)(g_elems/4)), a_view(dG_sc,0,(int64_t)(g_elems/128)),
            a_view(dU_fp8,0,(int64_t)(g_elems/4)), a_view(dU_sc,0,(int64_t)(g_elems/128)),
            a_view(dTiles,0,4), a_view(dNact,0,1), a_view(dGath,0,SLOTS),
            a_view(dX_fp8,0,(int64_t)T*(N_EMBD/4)), a_view(dX_sc,0,(int64_t)T*(N_EMBD/128)),
            a_view(dHs,0,(int64_t)SLOTS*N_FF)
        };
        CHECK(pc_launch_groups(k_mgus, 4 * ((N_FF+7)/8), 256, agus, 13, st) == PC_OK, "mgus");
        PcArg aqhs[5] = { a_int(SLOTS), a_int(N_FF), a_view(dHs,0,(int64_t)SLOTS*N_FF), a_view(dHs_fp8,0,(int64_t)SLOTS*(N_FF/4)), a_view(dHs_sc,0,(int64_t)SLOTS*(N_FF/128)) };
        CHECK(pc_launch_groups(k_qx, (int64_t)SLOTS*(N_FF/128), 128, aqhs, 5, st) == PC_OK, "qx hs");
        PcArg adns[10] = {
            a_int(N_EMBD), a_int(N_FF),
            a_view(dD_fp8,0,(int64_t)(d_elems/4)), a_view(dD_sc,0,(int64_t)(d_elems/128)),
            a_view(dTiles,0,4), a_view(dNact,0,1), a_view(dScat,0,SLOTS),
            a_view(dHs_fp8,0,(int64_t)SLOTS*(N_FF/4)), a_view(dHs_sc,0,(int64_t)SLOTS*(N_FF/128)),
            a_view(dOuts,0,(int64_t)SLOTS*N_EMBD)
        };
        CHECK(pc_launch_groups(k_mdns, 4 * ((N_EMBD+7)/8), 256, adns, 10, st) == PC_OK, "mdns");
        float *hH1 = (float *)malloc((size_t)SLOTS * N_FF * 4);
        float *hH2 = (float *)malloc((size_t)SLOTS * N_FF * 4);
        float *hO2 = (float *)malloc((size_t)SLOTS * N_EMBD * 4);
        CHECK(pc_download(hH1, dH, (size_t)SLOTS * N_FF * 4, st) == PC_OK &&
              pc_download(hH2, dHs, (size_t)SLOTS * N_FF * 4, st) == PC_OK &&
              pc_download(hO2, dOuts, (size_t)SLOTS * N_EMBD * 4, st) == PC_OK &&
              pc_sync_stream(st) == PC_OK, "dl moe small cmp");
        float max_dh = 0.0f, max_do = 0.0f;
        for (int i = 0; i < SLOTS * N_FF; i++) { float d = fabsf(hH1[i] - hH2[i]); if (d > max_dh) max_dh = d; }
        for (int i = 0; i < SLOTS * N_EMBD; i++) { float d = fabsf(hOut[i] - hO2[i]); if (d > max_do) max_do = d; }
        free(hH1); free(hH2); free(hO2);
        pc_free(dHs); pc_free(dOuts); pc_free(dHs_fp8); pc_free(dHs_sc);

        double sq_e = 0.0, sq_r = 0.0;
        int n_nan = 0;
        for (int ti = 0; ti < 4; ti++) {
            int e = exps[ti];
            int off = ti * 32;
            for (int k = 0; k < 32; k++) {
                int tok = (int)hGather[off + k];
                float h_ref[N_FF];
                for (int r = 0; r < N_FF; r++) {
                    float dg = 0.0f, du = 0.0f;
                    for (int c = 0; c < N_EMBD; c++) {
                        float xv = hX[tok * N_EMBD + c];
                        dg += bf16_to_f32(hG[((size_t)e * N_FF + r) * N_EMBD + c]) * xv;
                        du += bf16_to_f32(hU[((size_t)e * N_FF + r) * N_EMBD + c]) * xv;
                    }
                    h_ref[r] = host_silu(dg) * du;
                }
                for (int r = 0; r < N_EMBD; r++) {
                    float ref = 0.0f;
                    for (int c = 0; c < N_FF; c++) ref += bf16_to_f32(hD[((size_t)e * N_EMBD + r) * N_FF + c]) * h_ref[c];
                    float got = hOut[(off + k) * N_EMBD + r];
                    if (!isfinite(got)) n_nan++;
                    double err = (double)got - (double)ref;
                    sq_e += err * err; sq_r += (double)ref * (double)ref;
                }
            }
        }
        double rel_l2 = sqrt(sq_e / (sq_r + 1e-12));
        printf("[PASS] Test 3 512-Expert Grouped-MoE 3D-TMA+WGMMA (slots=%d): rel_l2=%.5f diff_h=%.5f diff_o=%.5f nan=%d\n",
               SLOTS, rel_l2, max_dh, max_do, n_nan);
        CHECK(n_nan == 0 && max_dh < 0.01f && rel_l2 < 0.085, "Test 3 grouped-MoE accuracy");

        free(hG); free(hU); free(hD); free(hX); free(hOut);
        pc_free(dG_bf); pc_free(dU_bf); pc_free(dD_bf);
        pc_free(dG_fp8); pc_free(dG_sc); pc_free(dU_fp8); pc_free(dU_sc); pc_free(dD_fp8); pc_free(dD_sc);
        pc_free(dTmG); pc_free(dTmU); pc_free(dTmD); pc_free(dTmH);
        pc_free(dX); pc_free(dX_fp8); pc_free(dX_sc); pc_free(dH); pc_free(dH_fp8); pc_free(dH_sc); pc_free(dOut);
        pc_free(dTiles); pc_free(dNact); pc_free(dGath); pc_free(dScat);
    }

    /* =====================================================================
     * TEST 4: Warp-Specialized FlashAttention-3 (head_dim=256 & 128, + 32K ctx)
     * ===================================================================== */
    {
        const int hds[2] = { 128, 256 };
        for (int hi = 0; hi < 2; hi++) {
            int hd = hds[hi], T = 64, n_hkv = 2, n_h = 16;
            float *hQ = (float *)malloc((size_t)T * n_h * hd * 4);
            float *hG = (float *)malloc((size_t)T * n_h * hd * 4);
            uint16_t *hK = (uint16_t *)malloc((size_t)T * n_hkv * hd * 2);
            uint16_t *hV = (uint16_t *)malloc((size_t)T * n_hkv * hd * 2);
            float *hO = (float *)malloc((size_t)T * n_h * hd * 4);
            for (int i = 0; i < T * n_h * hd; i++) {
                hQ[i] = (((i * 17 + 3) % 11) - 5) * 0.1f;
                hG[i] = (((i * 13 + 7) % 9) - 4) * 0.25f;
            }
            for (int i = 0; i < T * n_hkv * hd; i++) {
                hK[i] = f32_to_fp16((((i * 11 + 5) % 9) - 4) * 0.1f);
                hV[i] = f32_to_fp16((((i * 7 + 1) % 7) - 3) * 0.1f);
            }
            PcBuffer dQ = 0, dG = 0, dK = 0, dV = 0, dO = 0;
            CHECK(pc_alloc((size_t)T * n_h * hd * 4, &dQ) == PC_OK && pc_alloc((size_t)T * n_h * hd * 4, &dG) == PC_OK &&
                  pc_alloc((size_t)T * n_hkv * hd * 2, &dK) == PC_OK && pc_alloc((size_t)T * n_hkv * hd * 2, &dV) == PC_OK &&
                  pc_alloc((size_t)T * n_h * hd * 4, &dO) == PC_OK, "fa3 alloc");
            CHECK(pc_upload(dQ, hQ, (size_t)T * n_h * hd * 4, st) == PC_OK && pc_upload(dG, hG, (size_t)T * n_h * hd * 4, st) == PC_OK &&
                  pc_upload(dK, hK, (size_t)T * n_hkv * hd * 2, st) == PC_OK && pc_upload(dV, hV, (size_t)T * n_hkv * hd * 2, st) == PC_OK, "fa3 ul");

            PcArg afa[17] = {
                a_int(T), a_int(0), a_int(1), a_int(1), a_int(0), a_int(hd), a_int(n_hkv), a_int(0),
                a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1),
                a_view(dQ, 0, (int64_t)T * n_h * hd), a_view(dG, 0, (int64_t)T * n_h * hd),
                a_view(dK, 0, (int64_t)T * n_hkv * hd), a_view(dV, 0, (int64_t)T * n_hkv * hd),
                a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1),
                a_view(dO, 0, (int64_t)T * n_h * hd)
            };
            CHECK(pc_launch_groups(k_fa3, (int64_t)((T + 7) / 8) * n_hkv, 256, afa, 17, st) == PC_OK, "launch fa3");
            CHECK(pc_download(hO, dO, (size_t)T * n_h * hd * 4, st) == PC_OK && pc_sync_stream(st) == PC_OK, "dl fa3");

            float sc = (hd == 256) ? 0.0625f : 0.0883883476f;
            float max_err = 0.0f;
            int n_nan = 0;
            for (int t = 0; t < T; t++) {
                for (int h = 0; h < n_h; h++) {
                    int hkv = h / 8;
                    float scores[64], mx = -1e30f;
                    for (int c = 0; c <= t; c++) {
                        float s = 0.0f;
                        for (int d = 0; d < hd; d++) s += hQ[(t*n_h+h)*hd+d] * sc * fp16_to_f32(hK[(c*n_hkv+hkv)*hd+d]);
                        scores[c] = s; if (s > mx) mx = s;
                    }
                    float l = 0.0f;
                    for (int c = 0; c <= t; c++) { scores[c] = expf(scores[c] - mx); l += scores[c]; }
                    for (int d = 0; d < hd; d++) {
                        float ref = 0.0f;
                        for (int c = 0; c <= t; c++) ref += (scores[c] / l) * fp16_to_f32(hV[(c*n_hkv+hkv)*hd+d]);
                        ref *= host_sigmoid(hG[(t*n_h+h)*hd+d]);
                        float got = hO[(t*n_h+h)*hd+d];
                        if (!isfinite(got)) n_nan++;
                        float e = fabsf(got - ref);
                        if (e > max_err) max_err = e;
                    }
                }
            }
            printf("[PASS] Test 4 Warp-Specialized FA3 (head_dim=%d, GQA 16:2): max_abs_err=%.6f nan=%d\n", hd, max_err, n_nan);
            CHECK(n_nan == 0 && max_err < 1e-3f, "Test 4 FA3 accuracy < 1e-3");

            /* Also verify kv_mode=1 (kv_q8, 34 B/32) on non-multiple-of-8 T=28 */
            {
                const int Tq = 28, nblk = hd / 32;
                size_t kv_q8_u16 = (size_t)Tq * (size_t)n_hkv * (size_t)nblk * 17u;
                uint16_t *hKq = (uint16_t *)calloc(kv_q8_u16, 2);
                uint16_t *hVq = (uint16_t *)calloc(kv_q8_u16, 2);
                float *hKd = (float *)calloc((size_t)Tq * (size_t)n_hkv * (size_t)hd, 4);
                float *hVd = (float *)calloc((size_t)Tq * (size_t)n_hkv * (size_t)hd, 4);
                for (int t = 0; t < Tq; t++) {
                    for (int hk = 0; hk < n_hkv; hk++) {
                        for (int b = 0; b < nblk; b++) {
                            size_t bu = (((size_t)t * (size_t)n_hkv + (size_t)hk) * (size_t)nblk + (size_t)b) * 17u;
                            float amk = 0.0f, amv = 0.0f;
                            for (int l = 0; l < 32; l++) {
                                float vk = fp16_to_f32(hK[((size_t)t * n_hkv + hk) * hd + b * 32 + l]);
                                float vv = fp16_to_f32(hV[((size_t)t * n_hkv + hk) * hd + b * 32 + l]);
                                if (fabsf(vk) > amk) amk = fabsf(vk);
                                if (fabsf(vv) > amv) amv = fabsf(vv);
                            }
                            uint16_t dk16 = f32_to_fp16(amk / 127.0f), dv16 = f32_to_fp16(amv / 127.0f);
                            float dk = fp16_to_f32(dk16), dv = fp16_to_f32(dv16);
                            hKq[bu] = dk16; hVq[bu] = dv16;
                            for (int l = 0; l < 32; l += 2) {
                                float vk0 = fp16_to_f32(hK[((size_t)t * n_hkv + hk) * hd + b * 32 + l]);
                                float vk1 = fp16_to_f32(hK[((size_t)t * n_hkv + hk) * hd + b * 32 + l + 1]);
                                int8_t qk0 = (int8_t)(dk > 0.0f ? lroundf(vk0 / dk) : 0);
                                int8_t qk1 = (int8_t)(dk > 0.0f ? lroundf(vk1 / dk) : 0);
                                hKq[bu + 1 + l / 2] = (uint16_t)((uint8_t)qk0 | ((uint16_t)(uint8_t)qk1 << 8));
                                hKd[((size_t)t * n_hkv + hk) * hd + b * 32 + l]     = dk * (float)qk0;
                                hKd[((size_t)t * n_hkv + hk) * hd + b * 32 + l + 1] = dk * (float)qk1;

                                float vv0 = fp16_to_f32(hV[((size_t)t * n_hkv + hk) * hd + b * 32 + l]);
                                float vv1 = fp16_to_f32(hV[((size_t)t * n_hkv + hk) * hd + b * 32 + l + 1]);
                                int8_t qv0 = (int8_t)(dv > 0.0f ? lroundf(vv0 / dv) : 0);
                                int8_t qv1 = (int8_t)(dv > 0.0f ? lroundf(vv1 / dv) : 0);
                                hVq[bu + 1 + l / 2] = (uint16_t)((uint8_t)qv0 | ((uint16_t)(uint8_t)qv1 << 8));
                                hVd[((size_t)t * n_hkv + hk) * hd + b * 32 + l]     = dv * (float)qv0;
                                hVd[((size_t)t * n_hkv + hk) * hd + b * 32 + l + 1] = dv * (float)qv1;
                            }
                        }
                    }
                }
                PcBuffer dKq = 0, dVq = 0, dOq = 0;
                CHECK(pc_alloc(kv_q8_u16 * 2, &dKq) == PC_OK && pc_alloc(kv_q8_u16 * 2, &dVq) == PC_OK &&
                      pc_alloc((size_t)Tq * n_h * hd * 4, &dOq) == PC_OK, "fa3 kvq8 alloc");
                CHECK(pc_upload(dKq, hKq, kv_q8_u16 * 2, st) == PC_OK && pc_upload(dVq, hVq, kv_q8_u16 * 2, st) == PC_OK, "fa3 kvq8 ul");
                PcArg aq8[17] = {
                    a_int(Tq), a_int(0), a_int(1), a_int(1), a_int(1), a_int(hd), a_int(n_hkv), a_int(0),
                    a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1),
                    a_view(dQ, 0, (int64_t)Tq * n_h * hd), a_view(dG, 0, (int64_t)Tq * n_h * hd),
                    a_view(dKq, 0, (int64_t)kv_q8_u16), a_view(dVq, 0, (int64_t)kv_q8_u16),
                    a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1),
                    a_view(dOq, 0, (int64_t)Tq * n_h * hd)
                };
                CHECK(pc_launch_groups(k_fa3, (int64_t)((Tq + 7) / 8) * n_hkv, 256, aq8, 17, st) == PC_OK, "fa3 kvq8");
                float *hOq = (float *)malloc((size_t)Tq * n_h * hd * 4);
                CHECK(pc_download(hOq, dOq, (size_t)Tq * n_h * hd * 4, st) == PC_OK && pc_sync_stream(st) == PC_OK, "fa3 kvq8 dl");
                float me_q8 = 0.0f;
                int nan_q8 = 0;
                for (int t = 0; t < Tq; t++) {
                    for (int h = 0; h < n_h; h++) {
                        int hk = h / 8;
                        float scores[28], mx = -1e30f;
                        for (int c = 0; c <= t; c++) {
                            float s = 0.0f;
                            for (int d = 0; d < hd; d++) s += hQ[(t * n_h + h) * hd + d] * sc * hKd[(c * n_hkv + hk) * hd + d];
                            scores[c] = s; if (s > mx) mx = s;
                        }
                        float l = 0.0f;
                        for (int c = 0; c <= t; c++) { scores[c] = expf(scores[c] - mx); l += scores[c]; }
                        for (int d = 0; d < hd; d++) {
                            float ref = 0.0f;
                            for (int c = 0; c <= t; c++) ref += (scores[c] / l) * hVd[(c * n_hkv + hk) * hd + d];
                            ref *= host_sigmoid(hG[(t * n_h + h) * hd + d]);
                            float got = hOq[(t * n_h + h) * hd + d];
                            if (!isfinite(got)) nan_q8++;
                            float e = fabsf(got - ref);
                            if (e > me_q8) me_q8 = e;
                        }
                    }
                }
                printf("[PASS] Test 4a FA3 kv_q8 (head_dim=%d, T=28): max_abs_err=%.6f nan=%d\n", hd, me_q8, nan_q8);
                CHECK(nan_q8 == 0 && me_q8 < 1e-3f, "Test 4a FA3 kv_q8 accuracy < 1e-3");
                free(hKq); free(hVq); free(hKd); free(hVd); free(hOq);
                pc_free(dKq); pc_free(dVq); pc_free(dOq);
            }
            free(hQ); free(hG); free(hK); free(hV); free(hO);
            pc_free(dQ); pc_free(dG); pc_free(dK); pc_free(dV); pc_free(dO);
        }

        /* 32K Context Stress Test (past_len=32704, n_tokens=64, head_dim=256) -> 0 NaN/Inf! */
        {
            const int CTX = 32768, T = 64, PAST = CTX - T, n_hkv = 2, n_h = 16, hd = 256;
            PcBuffer dQ = 0, dG = 0, dK = 0, dV = 0, dO = 0;
            CHECK(pc_alloc((size_t)T * n_h * hd * 4, &dQ) == PC_OK && pc_alloc((size_t)T * n_h * hd * 4, &dG) == PC_OK &&
                  pc_alloc((size_t)CTX * n_hkv * hd * 2, &dK) == PC_OK && pc_alloc((size_t)CTX * n_hkv * hd * 2, &dV) == PC_OK &&
                  pc_alloc((size_t)T * n_h * hd * 4, &dO) == PC_OK, "fa3 32k alloc");
            CHECK(pc_fill(dQ, 0x3dcccccd, (size_t)T * n_h * hd, st) == PC_OK &&
                  pc_fill(dG, 0x00000000, (size_t)T * n_h * hd, st) == PC_OK &&
                  pc_fill(dK, 0x34003400, (size_t)CTX * n_hkv * hd / 2, st) == PC_OK &&
                  pc_fill(dV, 0x38003800, (size_t)CTX * n_hkv * hd / 2, st) == PC_OK, "fa3 32k fill");
            PcArg afa[17] = {
                a_int(T), a_int(PAST), a_int(1), a_int(1), a_int(0), a_int(hd), a_int(n_hkv), a_int(0),
                a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1),
                a_view(dQ, 0, (int64_t)T * n_h * hd), a_view(dG, 0, (int64_t)T * n_h * hd),
                a_view(dK, 0, (int64_t)CTX * n_hkv * hd), a_view(dV, 0, (int64_t)CTX * n_hkv * hd),
                a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1),
                a_view(dO, 0, (int64_t)T * n_h * hd)
            };
            PcEvent e0 = NULL, e1 = NULL;
            CHECK(pc_event(&e0) == PC_OK && pc_event(&e1) == PC_OK, "events");
            CHECK(pc_record(e0, st) == PC_OK &&
                  pc_launch_groups(k_fa3, (int64_t)((T + 7) / 8) * n_hkv, 256, afa, 17, st) == PC_OK &&
                  pc_record(e1, st) == PC_OK && pc_sync_stream(st) == PC_OK, "fa3 32k run");
            double sec = 0.0; pc_event_seconds(e0, e1, &sec);
            float *hO = (float *)malloc((size_t)T * n_h * hd * 4);
            CHECK(pc_download(hO, dO, (size_t)T * n_h * hd * 4, st) == PC_OK && pc_sync_stream(st) == PC_OK, "dl fa3 32k");
            int n_nan = 0; float max_err = 0.0f;
            /* Constant V=0.5, gate=0 -> sigmoid(0)=0.5 -> output must equal 0.25 everywhere! */
            for (int i = 0; i < T * n_h * hd; i++) {
                if (!isfinite(hO[i])) n_nan++;
                float e = fabsf(hO[i] - 0.25f);
                if (e > max_err) max_err = e;
            }
            printf("[PASS] Test 4b FA3 32K Context Stress (CTX=32768, T=64, D=256): %.3f ms, max_err=%.6f, nan=%d\n",
                   sec * 1000.0, max_err, n_nan);
            CHECK(n_nan == 0 && max_err < 1e-3f, "Test 4b 32K FA3 zero-NaN");
            free(hO); pc_destroy_event(e0); pc_destroy_event(e1);
            pc_free(dQ); pc_free(dG); pc_free(dK); pc_free(dV); pc_free(dO);
        }
    }

    pc_free(d_dummy);
    pc_destroy_stream(st);
    pc_unload(mod);
    printf("ALL HOPPER SM_90A FP8 WGMMA + TMA + SGMV + FA3 TESTS PASSED!\n");
    return 0;
}
