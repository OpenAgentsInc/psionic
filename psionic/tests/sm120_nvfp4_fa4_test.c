/* Hardware verification & benchmark suite for Blackwell sm_120a native NVFP4 (block-16),
 * MXFP8 (block-32), Programmatic Dependent Launch (PDL / griddepcontrol), SGMV multi-LoRA
 * additive composition, 512-expert grouped-MoE, Blackwell FlashAttention-4 (head_dim=128/256),
 * and live Inkling-2-Mini Safetensors (L0..19 NVFP4 + L20..23 MXFP8) parity & throughput (IE-08 / #1232).
 *
 * Build on an NVIDIA Blackwell sm_120 host (g4-standard-48 RTX PRO 6000) after qwen4-cuda-build.sh:
 *   cc -std=c11 -O2 -Wall -Wextra -Ipsionic/platform \
 *      psionic/tests/sm120_nvfp4_fa4_test.c psionic/platform/cuda-host.c \
 *      psionic/platform/inkling-safetensors.c -ldl -lpthread -lm -o sm120_nvfp4_fa4_test
 * Run:
 *   ./sm120_nvfp4_fa4_test <qwen4-kernels-cuda.ptxb> [inkling-kernels-cuda.ptxb] [Inkling-2-Mini-dir]
 */
#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE
#include "cuda-host.h"
#include "psionic-cuda-common.h"
#include "psionic-sgmv-lora.h"
#include "inkling-safetensors.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
        memcpy(&bits, &v, 4); bits |= sign;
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
static uint8_t host_f32_to_e4m3(float x) {
    uint32_t bits = 0; memcpy(&bits, &x, 4);
    uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    float ax = fabsf(x);
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7eu);
    if (ax <= 0.0009765625f) return sign;
    if (ax < 0.015625f) {
        int q = (int)lrintf(ax * 512.0f);
        if (q >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)q);
    }
    uint32_t ab = bits & 0x7fffffffu;
    uint32_t e32 = (ab >> 23) & 255u;
    uint32_t m23 = ab & 0x7fffffu;
    uint32_t exp4 = e32 - 120u;
    uint32_t m3 = m23 >> 20;
    uint32_t rem = m23 & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        m3++; if (m3 >= 8u) { m3 = 0u; exp4++; }
    }
    uint32_t code = (exp4 << 3) | m3;
    if (code > 0x7eu) code = 0x7eu;
    return (uint8_t)(sign | code);
}
static float host_e4m3_to_f32(uint8_t b) {
    if ((b & 0x7fu) == 0x7fu) return 0.0f;
    uint32_t sign = (uint32_t)(b & 0x80u) << 24;
    uint32_t e = (b >> 3) & 15u, m = b & 7u;
    float v;
    if (e == 0u) v = (float)m * (1.0f / 512.0f);
    else { uint32_t u = ((e + 120u) << 23) | (m << 20); memcpy(&v, &u, 4); }
    return sign ? -v : v;
}

static float lcg_f32(uint32_t *state) {
    float s = 0.0f;
    for (int i = 0; i < 3; i++) {
        *state = (*state) * 1664525u + 1013904223u;
        s += ((float)((*state >> 8) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
    }
    return s;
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
        fprintf(stderr, "usage: %s <qwen4-kernels-cuda.ptxb> [inkling-kernels-cuda.ptxb] [Inkling-2-Mini-dir]\n", argv[0]);
        return 2;
    }

    PcDeviceInfo info;
    CHECK(pc_open(&info) == PC_OK, "pc_open");
    printf("[sm120_test] device=%s sm_%d%d sms=%d vram=%.1f GiB l2=%.1f MiB pdl_avail=%d\n",
           info.name, info.major, info.minor, info.sms,
           (double)info.total_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)info.l2_bytes / (1024.0 * 1024.0),
           ps_cuda_pdl_available());
    CHECK(info.major == 12, "requires Blackwell sm_120");
    CHECK(ps_cuda_pdl_available() == 1, "cuLaunchKernelEx PDL required");

    size_t ptxb_len = 0;
    uint8_t *ptxb = read_entire_file(argv[1], &ptxb_len);
    CHECK(ptxb != NULL, "read qwen4 .ptxb");

    PcModule mod = NULL;
    double load_s = 0.0;
    CHECK(pc_compile_bytes(ptxb, ptxb_len, argv[1], &mod, &load_s) == PC_OK, "pc_compile_bytes(qwen4.ptxb)");
    free(ptxb);
    printf("[sm120_test] loaded qwen4 .ptxb in %.1f ms\n", load_s * 1000.0);

    PcStream st = NULL;
    CHECK(pc_stream(&st) == PC_OK, "pc_stream");

    PcKernel k_nv_qw = NULL, k_nv_qx = NULL, k_mx_qw = NULL, k_mx_qx = NULL;
    PcKernel k_nv_g64 = NULL, k_nv_g16 = NULL, k_nv_gv = NULL;
    PcKernel k_mx_g32 = NULL, k_mx_gv = NULL;
    PcKernel k_moe_gu = NULL, k_moe_dn = NULL, k_moe_gus = NULL, k_moe_dns = NULL;
    PcKernel k_fa4 = NULL, k_lora_a = NULL, k_lora_b = NULL;
    CHECK(pc_kernel(mod, "q4_nvfp4_quantize_weights_rows", &k_nv_qw) == PC_OK, "k_nv_qw");
    CHECK(pc_kernel(mod, "q4_nvfp4_quantize_act_16", &k_nv_qx) == PC_OK, "k_nv_qx");
    CHECK(pc_kernel(mod, "q4_mxfp8_quantize_weights_rows", &k_mx_qw) == PC_OK, "k_mx_qw");
    CHECK(pc_kernel(mod, "q4_mxfp8_quantize_act_32", &k_mx_qx) == PC_OK, "k_mx_qx");
    CHECK(pc_kernel(mod, "q4_sm120_nvfp4_gemm_64", &k_nv_g64) == PC_OK, "k_nv_g64");
    CHECK(pc_kernel(mod, "q4_sm120_nvfp4_gemm_16", &k_nv_g16) == PC_OK, "k_nv_g16");
    CHECK(pc_kernel(mod, "q4_sm120_nvfp4_gemv_small", &k_nv_gv) == PC_OK, "k_nv_gv");
    CHECK(pc_kernel(mod, "q4_sm120_mxfp8_gemm_32", &k_mx_g32) == PC_OK, "k_mx_g32");
    CHECK(pc_kernel(mod, "q4_sm120_mxfp8_gemv_small", &k_mx_gv) == PC_OK, "k_mx_gv");
    CHECK(pc_kernel(mod, "q4_sm120_nvfp4_moe_gu", &k_moe_gu) == PC_OK, "k_moe_gu");
    CHECK(pc_kernel(mod, "q4_sm120_nvfp4_moe_dn", &k_moe_dn) == PC_OK, "k_moe_dn");
    CHECK(pc_kernel(mod, "q4_sm120_nvfp4_moe_gu_small", &k_moe_gus) == PC_OK, "k_moe_gus");
    CHECK(pc_kernel(mod, "q4_sm120_nvfp4_moe_dn_small", &k_moe_dns) == PC_OK, "k_moe_dns");
    CHECK(pc_kernel(mod, "q4_sm120_fa4_qsa", &k_fa4) == PC_OK, "k_fa4");
    CHECK(pc_kernel(mod, "q4_sgmv_lora_rank32_a", &k_lora_a) == PC_OK, "k_lora_a");
    CHECK(pc_kernel(mod, "q4_sgmv_lora_rank32_b", &k_lora_b) == PC_OK, "k_lora_b");

    PcBuffer d_dummy = 0;
    CHECK(pc_alloc(256, &d_dummy) == PC_OK, "d_dummy");

    /* =========================================================================
     * TEST 1 & 2: Dense NVFP4 (m16n8k64) & MXFP8 (m16n8k32) + SGMV Multi-LoRA
     * ========================================================================= */
    {
        const int M = 256, N = 96, K = 512;
        const float w_gs = 0.015625f, x_gs = 0.0625f;
        uint16_t *h_w_bf16 = (uint16_t *)malloc((size_t)M * K * sizeof(uint16_t));
        float *h_x = (float *)malloc((size_t)N * K * sizeof(float));
        float *h_ref = (float *)calloc((size_t)N * M, sizeof(float));
        float *h_o64 = (float *)calloc((size_t)N * M, sizeof(float));
        float *h_o16 = (float *)calloc((size_t)N * M, sizeof(float));
        float *h_ogv = (float *)calloc((size_t)N * M, sizeof(float));
        float *h_omx = (float *)calloc((size_t)N * M, sizeof(float));
        float *h_omv = (float *)calloc((size_t)N * M, sizeof(float));
        uint32_t rng = 0x12345678u;
        for (int r = 0; r < M; r++)
            for (int c = 0; c < K; c++)
                h_w_bf16[r * K + c] = f32_to_bf16(lcg_f32(&rng) * 0.45f);
        for (int t = 0; t < N; t++)
            for (int c = 0; c < K; c++)
                h_x[t * K + c] = lcg_f32(&rng) * 0.55f;
        for (int t = 0; t < N; t++)
            for (int r = 0; r < M; r++) {
                double s = 0.0;
                for (int c = 0; c < K; c++) s += (double)bf16_to_f32(h_w_bf16[r * K + c]) * (double)h_x[t * K + c];
                h_ref[t * M + r] = (float)s;
            }

        PcBuffer d_wbf = 0, d_x = 0, d_wnv = 0, d_wns = 0, d_xnv = 0, d_xns = 0;
        PcBuffer d_wmx = 0, d_wms = 0, d_xmx = 0, d_xms = 0;
        PcBuffer d_o64 = 0, d_o16 = 0, d_ogv = 0, d_omx = 0, d_omv = 0;
        CHECK(pc_alloc((size_t)M * K * 2, &d_wbf) == PC_OK, "d_wbf");
        CHECK(pc_alloc((size_t)N * K * 4, &d_x) == PC_OK, "d_x");
        CHECK(pc_alloc((size_t)M * (K / 2), &d_wnv) == PC_OK, "d_wnv");
        CHECK(pc_alloc((size_t)M * (K / 64) * 4, &d_wns) == PC_OK, "d_wns");
        CHECK(pc_alloc((size_t)N * (K / 2), &d_xnv) == PC_OK, "d_xnv");
        CHECK(pc_alloc((size_t)N * (K / 64) * 4, &d_xns) == PC_OK, "d_xns");
        CHECK(pc_alloc((size_t)M * K, &d_wmx) == PC_OK, "d_wmx");
        CHECK(pc_alloc((size_t)M * (K / 128) * 4, &d_wms) == PC_OK, "d_wms");
        CHECK(pc_alloc((size_t)N * K, &d_xmx) == PC_OK, "d_xmx");
        CHECK(pc_alloc((size_t)N * (K / 128) * 4, &d_xms) == PC_OK, "d_xms");
        CHECK(pc_alloc((size_t)N * M * 4, &d_o64) == PC_OK, "d_o64");
        CHECK(pc_alloc((size_t)N * M * 4, &d_o16) == PC_OK, "d_o16");
        CHECK(pc_alloc((size_t)N * M * 4, &d_ogv) == PC_OK, "d_ogv");
        CHECK(pc_alloc((size_t)N * M * 4, &d_omx) == PC_OK, "d_omx");
        CHECK(pc_alloc((size_t)N * M * 4, &d_omv) == PC_OK, "d_omv");

        CHECK(pc_upload(d_wbf, h_w_bf16, (size_t)M * K * 2, st) == PC_OK, "up wbf");
        CHECK(pc_upload(d_x, h_x, (size_t)N * K * 4, st) == PC_OK, "up x");

        /* Quantize NVFP4 weights & activations */
        PcArg a_nqw[12] = {
            a_int(M), a_int(K), a_int(30), a_int(K * 2), a_int(0), a_f32(w_gs),
            a_view(d_wbf, 0, M * K), a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1),
            a_view(d_wnv, 0, M * (K / 8)), a_view(d_wns, 0, M * (K / 64))
        };
        CHECK(pc_launch_groups(k_nv_qw, M * (K / 64), 64, a_nqw, 12, st) == PC_OK, "nv_qw");
        PcArg a_nqx[6] = {
            a_int(N), a_int(K), a_f32(x_gs),
            a_view(d_x, 0, N * K), a_view(d_xnv, 0, N * (K / 8)), a_view(d_xns, 0, N * (K / 64))
        };
        CHECK(ps_cuda_launch_groups_pdl(k_nv_qx, N * (K / 64), 64, a_nqx, 6, st, 1) == PC_OK, "nv_qx");

        PcArg a_ng64[10] = {
            a_int(M), a_int(K), a_int(N), a_f32(w_gs * x_gs), a_int(0),
            a_view(d_wnv, 0, M * (K / 8)), a_view(d_wns, 0, M * (K / 64)),
            a_view(d_xnv, 0, N * (K / 8)), a_view(d_xns, 0, N * (K / 64)),
            a_view(d_o64, 0, N * M)
        };
        CHECK(ps_cuda_launch_groups_pdl(k_nv_g64, ((M + 63) / 64) * ((N + 63) / 64), 128, a_ng64, 10, st, 1) == PC_OK, "nv_g64");
        PcArg a_ng16[10] = {
            a_int(M), a_int(K), a_int(N), a_f32(w_gs * x_gs), a_int(0),
            a_view(d_wnv, 0, M * (K / 8)), a_view(d_wns, 0, M * (K / 64)),
            a_view(d_xnv, 0, N * (K / 8)), a_view(d_xns, 0, N * (K / 64)),
            a_view(d_o16, 0, N * M)
        };
        CHECK(ps_cuda_launch_groups_pdl(k_nv_g16, ((M + 63) / 64) * ((N + 15) / 16), 128, a_ng16, 10, st, 1) == PC_OK, "nv_g16");
        PcArg a_ngv[9] = {
            a_int(M), a_int(K), a_int(N), a_f32(w_gs), a_int(0),
            a_view(d_wnv, 0, M * (K / 8)), a_view(d_wns, 0, M * (K / 64)),
            a_view(d_x, 0, N * K), a_view(d_ogv, 0, N * M)
        };
        CHECK(ps_cuda_launch_groups_pdl(k_nv_gv, (M + 3) / 4, 128, a_ngv, 9, st, 1) == PC_OK, "nv_gv");

        /* Quantize MXFP8 weights & activations + run MXFP8 GEMM & GEMV */
        PcArg a_mqw[11] = {
            a_int(M), a_int(K), a_int(30), a_int(K * 2), a_int(0),
            a_view(d_wbf, 0, M * K), a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1),
            a_view(d_wmx, 0, M * (K / 4)), a_view(d_wms, 0, M * (K / 128))
        };
        CHECK(pc_launch_groups(k_mx_qw, M * (K / 128), 128, a_mqw, 11, st) == PC_OK, "mx_qw");
        PcArg a_mqx[5] = {
            a_int(N), a_int(K),
            a_view(d_x, 0, N * K), a_view(d_xmx, 0, N * (K / 4)), a_view(d_xms, 0, N * (K / 128))
        };
        CHECK(ps_cuda_launch_groups_pdl(k_mx_qx, N * (K / 128), 128, a_mqx, 5, st, 1) == PC_OK, "mx_qx");
        PcArg a_mg32[10] = {
            a_int(M), a_int(K), a_int(N), a_f32(1.0f), a_int(0),
            a_view(d_wmx, 0, M * (K / 4)), a_view(d_wms, 0, M * (K / 128)),
            a_view(d_xmx, 0, N * (K / 4)), a_view(d_xms, 0, N * (K / 128)),
            a_view(d_omx, 0, N * M)
        };
        CHECK(ps_cuda_launch_groups_pdl(k_mx_g32, ((M + 63) / 64) * ((N + 31) / 32), 128, a_mg32, 10, st, 1) == PC_OK, "mx_g32");
        PcArg a_mgv[9] = {
            a_int(M), a_int(K), a_int(N), a_f32(1.0f), a_int(0),
            a_view(d_wmx, 0, M * (K / 4)), a_view(d_wms, 0, M * (K / 128)),
            a_view(d_x, 0, N * K), a_view(d_omv, 0, N * M)
        };
        CHECK(ps_cuda_launch_groups_pdl(k_mx_gv, (M + 3) / 4, 128, a_mgv, 9, st, 1) == PC_OK, "mx_gv");

        CHECK(pc_download(h_o64, d_o64, (size_t)N * M * 4, st) == PC_OK, "dl o64");
        CHECK(pc_download(h_o16, d_o16, (size_t)N * M * 4, st) == PC_OK, "dl o16");
        CHECK(pc_download(h_ogv, d_ogv, (size_t)N * M * 4, st) == PC_OK, "dl ogv");
        CHECK(pc_download(h_omx, d_omx, (size_t)N * M * 4, st) == PC_OK, "dl omx");
        CHECK(pc_download(h_omv, d_omv, (size_t)N * M * 4, st) == PC_OK, "dl omv");
        CHECK(pc_sync_stream(st) == PC_OK, "sync test1+2");

        double n2_ref = 0, e2_nv = 0, e2_gv = 0, e2_mx = 0, e2_mv = 0;
        float max_d64_16 = 0.0f;
        int nans = 0;
        for (int i = 0; i < N * M; i++) {
            if (!isfinite(h_o64[i]) || !isfinite(h_o16[i]) || !isfinite(h_ogv[i]) || !isfinite(h_omx[i]) || !isfinite(h_omv[i])) nans++;
            float d12 = fabsf(h_o64[i] - h_o16[i]);
            if (d12 > max_d64_16) max_d64_16 = d12;
            n2_ref += (double)h_ref[i] * h_ref[i];
            e2_nv  += (double)(h_o64[i] - h_ref[i]) * (h_o64[i] - h_ref[i]);
            e2_gv  += (double)(h_ogv[i] - h_ref[i]) * (h_ogv[i] - h_ref[i]);
            e2_mx  += (double)(h_omx[i] - h_ref[i]) * (h_omx[i] - h_ref[i]);
            e2_mv  += (double)(h_omv[i] - h_ref[i]) * (h_omv[i] - h_ref[i]);
        }
        double rel_nv = sqrt(e2_nv / n2_ref), rel_gv = sqrt(e2_gv / n2_ref);
        double rel_mx = sqrt(e2_mx / n2_ref), rel_mv = sqrt(e2_mv / n2_ref);
        printf("[TEST 1] NVFP4 m16n8k64 (256x96x512): rel_l2=%.5f (gemv=%.5f) diff(64,16)=%.6f nan=%d -> %s\n",
               rel_nv, rel_gv, max_d64_16, nans, (nans == 0 && max_d64_16 < 1e-4f && rel_nv < 0.15 && rel_gv < 0.11) ? "PASS" : "FAIL");
        printf("[TEST 2] MXFP8 m16n8k32 (256x96x512): rel_l2=%.5f (gemv=%.5f) nan=%d -> %s\n",
               rel_mx, rel_mv, nans, (nans == 0 && rel_mx < 0.045 && rel_mv < 0.032) ? "PASS" : "FAIL");
        CHECK(nans == 0 && max_d64_16 < 1e-4f && rel_nv < 0.15 && rel_gv < 0.11, "Test 1 NVFP4");
        CHECK(nans == 0 && rel_mx < 0.045 && rel_mv < 0.032, "Test 2 MXFP8");

        /* =========================================================================
         * TEST 3: Dynamic PsSlotLoraTable SGMV Additive Composition on NVFP4
         * ========================================================================= */
        {
            const int B_L = 4, R_L = 16, R_STRIDE = 64;
            size_t a_bytes = (size_t)R_L * K * 2, b_bytes = (size_t)R_L * M * 2;
            size_t slab_bytes = 2 * (a_bytes + b_bytes);
            uint16_t *h_slab = (uint16_t *)calloc(slab_bytes / 2, 2);
            for (size_t i = 0; i < slab_bytes / 2; i++)
                h_slab[i] = f32_to_bf16((((int)(i * 11 + 3) % 7) - 3) * 0.0625f);

            PcBuffer d_slab = 0, d_desc = 0, d_mid = 0, d_yl = 0;
            CHECK(pc_alloc(slab_bytes, &d_slab) == PC_OK, "d_slab");
            CHECK(pc_alloc(PS_BATCH_MAX_SLOTS * sizeof(PsSlotLoraDesc), &d_desc) == PC_OK, "d_desc");
            CHECK(pc_alloc((size_t)B_L * R_STRIDE * 4, &d_mid) == PC_OK, "d_mid");
            CHECK(pc_alloc((size_t)B_L * M * 4, &d_yl) == PC_OK, "d_yl");
            CHECK(pc_upload(d_slab, h_slab, slab_bytes, st) == PC_OK, "up slab");

            PsSlotLoraDesc descs[PS_BATCH_MAX_SLOTS];
            memset(descs, 0, sizeof descs);
            float sc0 = 0.5f, sc2 = 1.25f;
            descs[0].a_ptr   = d_slab;
            descs[0].b_ptr   = d_slab + a_bytes;
            descs[0].rank    = R_L;
            descs[0].in_dim  = K;
            descs[0].out_dim = M;
            descs[0].scale   = sc0;
            descs[2].a_ptr   = d_slab + a_bytes + b_bytes;
            descs[2].b_ptr   = d_slab + a_bytes + b_bytes + a_bytes;
            descs[2].rank    = R_L;
            descs[2].in_dim  = K;
            descs[2].out_dim = M;
            descs[2].scale   = sc2;
            CHECK(pc_upload(d_desc, descs, sizeof descs, st) == PC_OK, "up desc");

            PcArg a_base[9] = {
                a_int(M), a_int(K), a_int(B_L), a_f32(w_gs), a_int(0),
                a_view(d_wnv, 0, M * (K / 8)), a_view(d_wns, 0, M * (K / 64)),
                a_view(d_x, 0, B_L * K), a_view(d_yl, 0, B_L * M)
            };
            CHECK(ps_cuda_launch_groups_pdl(k_nv_gv, (M + 3) / 4, 128, a_base, 9, st, 1) == PC_OK, "lora base nv");

            int64_t base_lo = (int64_t)(d_slab & 0xFFFFFFFFULL);
            int64_t base_hi = (int64_t)((d_slab >> 32) & 0xFFFFFFFFULL);
            PcArg ala[11] = {
                a_int(B_L), a_int(R_L), a_int(R_STRIDE), a_int(K), a_int(0),
                a_int(base_lo), a_int(base_hi),
                a_view(d_desc, 0, PS_BATCH_MAX_SLOTS * 8),
                a_view(d_slab, 0, (int64_t)(slab_bytes / 4)),
                a_view(d_x, 0, (int64_t)B_L * K),
                a_view(d_mid, 0, (int64_t)B_L * R_STRIDE)
            };
            CHECK(pc_launch_groups(k_lora_a, (int64_t)B_L * R_L, 128, ala, 11, st) == PC_OK, "lora_a");
            PcArg alb[13] = {
                a_int(B_L), a_int(M), a_int(R_STRIDE), a_int(M), a_int(0), a_int(0), a_f32(1.0f),
                a_int(base_lo), a_int(base_hi),
                a_view(d_desc, 0, PS_BATCH_MAX_SLOTS * 8),
                a_view(d_slab, 0, (int64_t)(slab_bytes / 4)),
                a_view(d_mid, 0, (int64_t)B_L * R_STRIDE),
                a_view(d_yl, 0, (int64_t)B_L * M)
            };
            CHECK(pc_launch_groups(k_lora_b, (int64_t)B_L * (((M / 2) + 127) / 128), 128, alb, 13, st) == PC_OK, "lora_b");
            float *h_yl = (float *)calloc((size_t)B_L * M, sizeof(float));
            CHECK(pc_download(h_yl, d_yl, (size_t)B_L * M * 4, st) == PC_OK, "dl yl");
            CHECK(pc_sync_stream(st) == PC_OK, "sync lora");

            float max_lerr = 0.0f;
            for (int s_i = 0; s_i < B_L; s_i++) {
                const uint16_t *Ap = (s_i == 0) ? h_slab : ((s_i == 2) ? (h_slab + (a_bytes + b_bytes) / 2) : NULL);
                const uint16_t *Bp = Ap ? (Ap + a_bytes / 2) : NULL;
                float sc = (s_i == 0) ? sc0 : ((s_i == 2) ? sc2 : 0.0f);
                float mid_ref[16] = {0};
                if (Ap) {
                    for (int r = 0; r < R_L; r++) {
                        float acc = 0.0f;
                        for (int c = 0; c < K; c++) acc += bf16_to_f32(Ap[r * K + c]) * h_x[s_i * K + c];
                        mid_ref[r] = acc;
                    }
                }
                for (int o = 0; o < M; o++) {
                    float exp_y = h_ogv[s_i * M + o];
                    if (Ap) {
                        float dlt = 0.0f;
                        for (int r = 0; r < R_L; r++) dlt += bf16_to_f32(Bp[r * M + o]) * mid_ref[r];
                        exp_y += sc * dlt;
                    }
                    float e = fabsf(h_yl[s_i * M + o] - exp_y);
                    if (e > max_lerr) max_lerr = e;
                }
            }
            printf("[TEST 3] NVFP4 + Dynamic PsSlotLoraTable SGMV (4 slots, rank-16): max_abs_err=%.6f -> %s\n",
                   max_lerr, max_lerr < 1e-4f ? "PASS" : "FAIL");
            CHECK(max_lerr < 1e-4f, "Test 3 SGMV LoRA on NVFP4");
            free(h_slab); free(h_yl);
            pc_free(d_slab); pc_free(d_desc); pc_free(d_mid); pc_free(d_yl);
        }

        /* =========================================================================
         * TEST 5: CUDA Graph Capture Bucket + PDL ON vs OFF Latency Microbenchmark
         * ========================================================================= */
        {
            const int B_G = 16, ITERS = 400;
            PsMultiSlotGraphBucket gb_off, gb_on;
            ps_cuda_graph_bucket_init(&gb_off);
            ps_cuda_graph_bucket_init(&gb_on);
            gb_on.pdl_enabled = 1;

            PcArg aq[6] = {
                a_int(B_G), a_int(K), a_f32(x_gs),
                a_view(d_x, 0, B_G * K), a_view(d_xnv, 0, B_G * (K / 8)), a_view(d_xns, 0, B_G * (K / 64))
            };
            PcArg ag[10] = {
                a_int(M), a_int(K), a_int(B_G), a_f32(w_gs * x_gs), a_int(0),
                a_view(d_wnv, 0, M * (K / 8)), a_view(d_wns, 0, M * (K / 64)),
                a_view(d_xnv, 0, B_G * (K / 8)), a_view(d_xns, 0, B_G * (K / 64)),
                a_view(d_o16, 0, B_G * M)
            };

            /* Capture graph with PDL OFF */
            PcGraph g_off = NULL, g_on = NULL;
            CHECK(pc_capture_begin(st) == PC_OK, "cap off begin");
            for (int step = 0; step < 8; step++) {
                CHECK(ps_cuda_launch_groups_pdl(k_nv_qx, B_G * (K / 64), 64, aq, 6, st, 0) == PC_OK, "cap off qx");
                CHECK(ps_cuda_launch_groups_pdl(k_nv_g16, ((M + 63) / 64) * ((B_G + 15) / 16), 128, ag, 10, st, 0) == PC_OK, "cap off g16");
            }
            CHECK(pc_capture_end(st, &g_off) == PC_OK, "cap off end");
            ps_cuda_graph_bucket_store(&gb_off, B_G, g_off, NULL);

            /* Capture graph with PDL ON */
            CHECK(pc_capture_begin(st) == PC_OK, "cap on begin");
            for (int step = 0; step < 8; step++) {
                CHECK(ps_cuda_launch_groups_pdl(k_nv_qx, B_G * (K / 64), 64, aq, 6, st, 1) == PC_OK, "cap on qx");
                CHECK(ps_cuda_launch_groups_pdl(k_nv_g16, ((M + 63) / 64) * ((B_G + 15) / 16), 128, ag, 10, st, 1) == PC_OK, "cap on g16");
            }
            CHECK(pc_capture_end(st, &g_on) == PC_OK, "cap on end");
            ps_cuda_graph_bucket_store(&gb_on, B_G, g_on, NULL);

            int bsz = 0;
            PcGraph l_off = ps_cuda_graph_bucket_lookup(&gb_off, B_G, &bsz);
            PcGraph l_on  = ps_cuda_graph_bucket_lookup(&gb_on,  B_G, &bsz);
            CHECK(l_off != NULL && l_on != NULL && bsz == 16, "graph bucket lookup");

            /* Verify bit-exact parity PDL ON vs OFF */
            float *res_off = (float *)calloc((size_t)B_G * M, sizeof(float));
            float *res_on  = (float *)calloc((size_t)B_G * M, sizeof(float));
            CHECK(pc_replay(l_off, st) == PC_OK && pc_download(res_off, d_o16, (size_t)B_G * M * 4, st) == PC_OK && pc_sync_stream(st) == PC_OK, "run off");
            CHECK(pc_replay(l_on,  st) == PC_OK && pc_download(res_on,  d_o16, (size_t)B_G * M * 4, st) == PC_OK && pc_sync_stream(st) == PC_OK, "run on");
            float pdl_diff = 0.0f;
            for (int i = 0; i < B_G * M; i++) {
                float d = fabsf(res_off[i] - res_on[i]);
                if (d > pdl_diff) pdl_diff = d;
            }

            /* Warmup + time 400 replays each */
            for (int w = 0; w < 20; w++) { pc_replay(l_off, st); pc_replay(l_on, st); }
            CHECK(pc_sync_stream(st) == PC_OK, "warmup sync");
            double t0 = pc_seconds();
            for (int i = 0; i < ITERS; i++) CHECK(pc_replay(l_off, st) == PC_OK, "bench off");
            CHECK(pc_sync_stream(st) == PC_OK, "sync off");
            double us_off = (pc_seconds() - t0) * 1e6 / (double)ITERS;

            t0 = pc_seconds();
            for (int i = 0; i < ITERS; i++) CHECK(pc_replay(l_on, st) == PC_OK, "bench on");
            CHECK(pc_sync_stream(st) == PC_OK, "sync on");
            double us_on = (pc_seconds() - t0) * 1e6 / (double)ITERS;

            printf("[TEST 5] PDL Graph Bucket (16-kernel chain, B=16): off=%.2f us on=%.2f us delta=%+.2f%% diff=%.6f -> %s\n",
                   us_off, us_on, ((us_on - us_off) / us_off) * 100.0, pdl_diff, pdl_diff == 0.0f ? "PASS" : "FAIL");
            CHECK(pdl_diff == 0.0f, "Test 5 PDL bit-exact");

            free(res_off); free(res_on);
            ps_cuda_graph_bucket_invalidate(&gb_off, pc_graph_free);
            ps_cuda_graph_bucket_invalidate(&gb_on, pc_graph_free);
        }

        free(h_w_bf16); free(h_x); free(h_ref);
        free(h_o64); free(h_o16); free(h_ogv); free(h_omx); free(h_omv);
        pc_free(d_wbf); pc_free(d_x); pc_free(d_wnv); pc_free(d_wns); pc_free(d_xnv); pc_free(d_xns);
        pc_free(d_wmx); pc_free(d_wms); pc_free(d_xmx); pc_free(d_xms);
        pc_free(d_o64); pc_free(d_o16); pc_free(d_ogv); pc_free(d_omx); pc_free(d_omv);
    }

    /* =========================================================================
     * TEST 4: 512-Expert Grouped-MoE NVFP4 (m16n8k64) + SwiGLU
     * ========================================================================= */
    {
        const int N_EXP = 512, D = 256, FF = 128, N_TOK = 32;
        const int ACT_EXP[4] = { 0, 127, 255, 511 };
        const int SLOTS = 128;
        const float w_gs = 0.015625f, x_gs = 0.0625f;

        uint32_t rng4 = 0xCAFEBABEu;
        uint16_t *h_g = (uint16_t *)calloc((size_t)N_EXP * FF * D, 2);
        uint16_t *h_u = (uint16_t *)calloc((size_t)N_EXP * FF * D, 2);
        uint16_t *h_d = (uint16_t *)calloc((size_t)N_EXP * D * FF, 2);
        for (int ei = 0; ei < 4; ei++) {
            int e = ACT_EXP[ei];
            for (int r = 0; r < FF; r++)
                for (int c = 0; c < D; c++) {
                    h_g[(e * FF + r) * D + c] = f32_to_bf16(lcg_f32(&rng4) * 0.35f);
                    h_u[(e * FF + r) * D + c] = f32_to_bf16(lcg_f32(&rng4) * 0.35f);
                }
            for (int r = 0; r < D; r++)
                for (int c = 0; c < FF; c++)
                    h_d[(e * D + r) * FF + c] = f32_to_bf16(lcg_f32(&rng4) * 0.35f);
        }
        float *h_x = (float *)malloc((size_t)N_TOK * D * 4);
        for (int i = 0; i < N_TOK * D; i++) h_x[i] = lcg_f32(&rng4) * 0.45f;

        uint32_t h_tiles[4], h_gtok[128], h_sslot[128];
        int32_t h_nact[2] = { 4, 4 };
        for (int ei = 0; ei < 4; ei++) {
            int off = ei * 32;
            h_tiles[ei] = ((uint32_t)ACT_EXP[ei] << 20) | ((uint32_t)off << 6) | 32u;
            for (int k = 0; k < 32; k++) {
                h_gtok[off + k] = (uint32_t)k;
                h_sslot[off + k] = (uint32_t)(off + k);
            }
        }

        PcBuffer d_gbf = 0, d_ubf = 0, d_dbf = 0, d_gnv = 0, d_gns = 0, d_unv = 0, d_uns = 0, d_dnv = 0, d_dns = 0;
        PcBuffer d_x = 0, d_xnv = 0, d_xns = 0, d_h = 0, d_hnv = 0, d_hns = 0, d_out = 0, d_hs = 0, d_outs = 0;
        PcBuffer d_tiles = 0, d_nact = 0, d_gtok = 0, d_sslot = 0;
        CHECK(pc_alloc((size_t)N_EXP * FF * D * 2, &d_gbf) == PC_OK, "d_gbf");
        CHECK(pc_alloc((size_t)N_EXP * FF * D * 2, &d_ubf) == PC_OK, "d_ubf");
        CHECK(pc_alloc((size_t)N_EXP * D * FF * 2, &d_dbf) == PC_OK, "d_dbf");
        CHECK(pc_alloc((size_t)N_EXP * FF * (D / 2), &d_gnv) == PC_OK, "d_gnv");
        CHECK(pc_alloc((size_t)N_EXP * FF * (D / 64) * 4, &d_gns) == PC_OK, "d_gns");
        CHECK(pc_alloc((size_t)N_EXP * FF * (D / 2), &d_unv) == PC_OK, "d_unv");
        CHECK(pc_alloc((size_t)N_EXP * FF * (D / 64) * 4, &d_uns) == PC_OK, "d_uns");
        CHECK(pc_alloc((size_t)N_EXP * D * (FF / 2), &d_dnv) == PC_OK, "d_dnv");
        CHECK(pc_alloc((size_t)N_EXP * D * (FF / 64) * 4, &d_dns) == PC_OK, "d_dns");
        CHECK(pc_alloc((size_t)N_TOK * D * 4, &d_x) == PC_OK, "d_x");
        CHECK(pc_alloc((size_t)N_TOK * (D / 2), &d_xnv) == PC_OK, "d_xnv");
        CHECK(pc_alloc((size_t)N_TOK * (D / 64) * 4, &d_xns) == PC_OK, "d_xns");
        CHECK(pc_alloc((size_t)SLOTS * FF * 4, &d_h) == PC_OK, "d_h");
        CHECK(pc_alloc((size_t)SLOTS * (FF / 2), &d_hnv) == PC_OK, "d_hnv");
        CHECK(pc_alloc((size_t)SLOTS * (FF / 64) * 4, &d_hns) == PC_OK, "d_hns");
        CHECK(pc_alloc((size_t)SLOTS * D * 4, &d_out) == PC_OK, "d_out");
        CHECK(pc_alloc((size_t)SLOTS * FF * 4, &d_hs) == PC_OK, "d_hs");
        CHECK(pc_alloc((size_t)SLOTS * D * 4, &d_outs) == PC_OK, "d_outs");
        CHECK(pc_alloc(sizeof h_tiles, &d_tiles) == PC_OK, "d_tiles");
        CHECK(pc_alloc(sizeof h_nact, &d_nact) == PC_OK, "d_nact");
        CHECK(pc_alloc(sizeof h_gtok, &d_gtok) == PC_OK, "d_gtok");
        CHECK(pc_alloc(sizeof h_sslot, &d_sslot) == PC_OK, "d_sslot");

        CHECK(pc_upload(d_gbf, h_g, (size_t)N_EXP * FF * D * 2, st) == PC_OK, "up gbf");
        CHECK(pc_upload(d_ubf, h_u, (size_t)N_EXP * FF * D * 2, st) == PC_OK, "up ubf");
        CHECK(pc_upload(d_dbf, h_d, (size_t)N_EXP * D * FF * 2, st) == PC_OK, "up dbf");
        CHECK(pc_upload(d_x, h_x, (size_t)N_TOK * D * 4, st) == PC_OK, "up x");
        CHECK(pc_upload(d_tiles, h_tiles, sizeof h_tiles, st) == PC_OK, "up tiles");
        CHECK(pc_upload(d_nact, h_nact, sizeof h_nact, st) == PC_OK, "up nact");
        CHECK(pc_upload(d_gtok, h_gtok, sizeof h_gtok, st) == PC_OK, "up gtok");
        CHECK(pc_upload(d_sslot, h_sslot, sizeof h_sslot, st) == PC_OK, "up sslot");

        PcArg a_qg[12] = { a_int((int64_t)N_EXP * FF), a_int(D), a_int(30), a_int(D * 2), a_int(0), a_f32(w_gs),
            a_view(d_gbf, 0, (int64_t)N_EXP * FF * D), a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1),
            a_view(d_gnv, 0, (int64_t)N_EXP * FF * (D / 8)), a_view(d_gns, 0, (int64_t)N_EXP * FF * (D / 64)) };
        PcArg a_qu[12] = { a_int((int64_t)N_EXP * FF), a_int(D), a_int(30), a_int(D * 2), a_int(0), a_f32(w_gs),
            a_view(d_ubf, 0, (int64_t)N_EXP * FF * D), a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1),
            a_view(d_unv, 0, (int64_t)N_EXP * FF * (D / 8)), a_view(d_uns, 0, (int64_t)N_EXP * FF * (D / 64)) };
        PcArg a_qd[12] = { a_int((int64_t)N_EXP * D), a_int(FF), a_int(30), a_int(FF * 2), a_int(0), a_f32(w_gs),
            a_view(d_dbf, 0, (int64_t)N_EXP * D * FF), a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1),
            a_view(d_dnv, 0, (int64_t)N_EXP * D * (FF / 8)), a_view(d_dns, 0, (int64_t)N_EXP * D * (FF / 64)) };
        CHECK(pc_launch_groups(k_nv_qw, (int64_t)N_EXP * FF * (D / 64), 64, a_qg, 12, st) == PC_OK, "qg");
        CHECK(pc_launch_groups(k_nv_qw, (int64_t)N_EXP * FF * (D / 64), 64, a_qu, 12, st) == PC_OK, "qu");
        CHECK(pc_launch_groups(k_nv_qw, (int64_t)N_EXP * D * (FF / 64), 64, a_qd, 12, st) == PC_OK, "qd");

        PcArg a_qx[6] = { a_int(N_TOK), a_int(D), a_f32(x_gs),
            a_view(d_x, 0, N_TOK * D), a_view(d_xnv, 0, N_TOK * (D / 8)), a_view(d_xns, 0, N_TOK * (D / 64)) };
        CHECK(ps_cuda_launch_groups_pdl(k_nv_qx, N_TOK * (D / 64), 64, a_qx, 6, st, 1) == PC_OK, "qx");

        PcArg agu[15] = {
            a_int(D), a_int(FF), a_int(0), a_f32(w_gs * x_gs), a_f32(w_gs * x_gs),
            a_view(d_gnv, 0, (int64_t)N_EXP * FF * (D / 8)), a_view(d_gns, 0, (int64_t)N_EXP * FF * (D / 64)),
            a_view(d_unv, 0, (int64_t)N_EXP * FF * (D / 8)), a_view(d_uns, 0, (int64_t)N_EXP * FF * (D / 64)),
            a_view(d_tiles, 0, 4), a_view(d_nact, 0, 2), a_view(d_gtok, 0, SLOTS),
            a_view(d_xnv, 0, N_TOK * (D / 8)), a_view(d_xns, 0, N_TOK * (D / 64)), a_view(d_h, 0, SLOTS * FF)
        };
        CHECK(ps_cuda_launch_groups_pdl(k_moe_gu, 4 * ((FF + 63) / 64), 128, agu, 15, st, 1) == PC_OK, "moe_gu");
        PcArg a_qh[6] = { a_int(SLOTS), a_int(FF), a_f32(x_gs),
            a_view(d_h, 0, SLOTS * FF), a_view(d_hnv, 0, SLOTS * (FF / 8)), a_view(d_hns, 0, SLOTS * (FF / 64)) };
        CHECK(ps_cuda_launch_groups_pdl(k_nv_qx, SLOTS * (FF / 64), 64, a_qh, 6, st, 1) == PC_OK, "qh");
        PcArg adn[11] = {
            a_int(D), a_int(FF), a_f32(w_gs * x_gs),
            a_view(d_dnv, 0, (int64_t)N_EXP * D * (FF / 8)), a_view(d_dns, 0, (int64_t)N_EXP * D * (FF / 64)),
            a_view(d_tiles, 0, 4), a_view(d_nact, 0, 2), a_view(d_sslot, 0, SLOTS),
            a_view(d_hnv, 0, SLOTS * (FF / 8)), a_view(d_hns, 0, SLOTS * (FF / 64)), a_view(d_out, 0, SLOTS * D)
        };
        CHECK(ps_cuda_launch_groups_pdl(k_moe_dn, 4 * ((D + 63) / 64), 128, adn, 11, st, 1) == PC_OK, "moe_dn");

        /* Also run small-batch MoE kernels */
        PcArg agus[14] = {
            a_int(D), a_int(FF), a_int(0), a_f32(w_gs), a_f32(w_gs),
            a_view(d_gnv, 0, (int64_t)N_EXP * FF * (D / 8)), a_view(d_gns, 0, (int64_t)N_EXP * FF * (D / 64)),
            a_view(d_unv, 0, (int64_t)N_EXP * FF * (D / 8)), a_view(d_uns, 0, (int64_t)N_EXP * FF * (D / 64)),
            a_view(d_tiles, 0, 4), a_view(d_nact, 0, 1), a_view(d_gtok, 0, SLOTS),
            a_view(d_x, 0, N_TOK * D), a_view(d_hs, 0, SLOTS * FF)
        };
        CHECK(ps_cuda_launch_groups_pdl(k_moe_gus, 4 * ((FF + 7) / 8), 256, agus, 14, st, 1) == PC_OK, "moe_gus");
        PcArg adns[10] = {
            a_int(D), a_int(FF), a_f32(w_gs),
            a_view(d_dnv, 0, (int64_t)N_EXP * D * (FF / 8)), a_view(d_dns, 0, (int64_t)N_EXP * D * (FF / 64)),
            a_view(d_tiles, 0, 4), a_view(d_nact, 0, 1), a_view(d_sslot, 0, SLOTS),
            a_view(d_hs, 0, SLOTS * FF), a_view(d_outs, 0, SLOTS * D)
        };
        CHECK(ps_cuda_launch_groups_pdl(k_moe_dns, 4 * ((D + 7) / 8), 256, adns, 10, st, 1) == PC_OK, "moe_dns");

        float *h_out = (float *)calloc((size_t)SLOTS * D, 4);
        float *h_outs = (float *)calloc((size_t)SLOTS * D, 4);
        CHECK(pc_download(h_out, d_out, (size_t)SLOTS * D * 4, st) == PC_OK, "dl moe_out");
        CHECK(pc_download(h_outs, d_outs, (size_t)SLOTS * D * 4, st) == PC_OK, "dl moe_outs");
        CHECK(pc_sync_stream(st) == PC_OK, "sync moe");

        double n2 = 0, e2_m = 0, e2_s = 0; int nans = 0;
        for (int ei = 0; ei < 4; ei++) {
            int e = ACT_EXP[ei];
            for (int k = 0; k < 32; k++) {
                int sl = ei * 32 + k;
                float hid_ref[128];
                for (int r = 0; r < FF; r++) {
                    double sg = 0, su = 0;
                    for (int c = 0; c < D; c++) {
                        double xv = h_x[k * D + c];
                        sg += (double)bf16_to_f32(h_g[(e * FF + r) * D + c]) * xv;
                        su += (double)bf16_to_f32(h_u[(e * FF + r) * D + c]) * xv;
                    }
                    hid_ref[r] = host_silu((float)sg) * (float)su;
                }
                for (int r = 0; r < D; r++) {
                    double sd = 0;
                    for (int c = 0; c < FF; c++) sd += (double)bf16_to_f32(h_d[(e * D + r) * FF + c]) * (double)hid_ref[c];
                    float ref = (float)sd, gm = h_out[sl * D + r], gs_v = h_outs[sl * D + r];
                    if (!isfinite(gm) || !isfinite(gs_v)) nans++;
                    n2 += (double)ref * ref;
                    e2_m += (double)(gm - ref) * (gm - ref);
                    e2_s += (double)(gs_v - ref) * (gs_v - ref);
                }
            }
        }
        double rm = sqrt(e2_m / n2), rs = sqrt(e2_s / n2);
        printf("[TEST 4] 512-Expert Grouped-MoE NVFP4 (m16n8k64): rel_l2=%.5f (small=%.5f) nan=%d -> %s\n",
               rm, rs, nans, (nans == 0 && rm < 0.30 && rs < 0.20) ? "PASS" : "FAIL");
        CHECK(nans == 0 && rm < 0.30 && rs < 0.20, "Test 4 512-expert MoE NVFP4");

        free(h_g); free(h_u); free(h_d); free(h_x); free(h_out); free(h_outs);
        pc_free(d_gbf); pc_free(d_ubf); pc_free(d_dbf); pc_free(d_gnv); pc_free(d_gns);
        pc_free(d_unv); pc_free(d_uns); pc_free(d_dnv); pc_free(d_dns);
        pc_free(d_x); pc_free(d_xnv); pc_free(d_xns); pc_free(d_h); pc_free(d_hnv); pc_free(d_hns);
        pc_free(d_out); pc_free(d_hs); pc_free(d_outs); pc_free(d_tiles); pc_free(d_nact); pc_free(d_gtok); pc_free(d_sslot);
    }

    /* =========================================================================
     * TEST 6: Blackwell FlashAttention-4 (head_dim=128 & 256, FP16/kv_q8/FP8/BF16 KV,
     *         fast polynomial exp2, Qwen4 QSA gated + Inkling GQA ungated + 32K stress)
     * ========================================================================= */
    {
        const int hds[2] = { 128, 256 };
        const int modes[4] = { 0, 1, 3, 4 }; /* FP16, kv_q8, FP8, BF16 */
        const char *mnames[4] = { "FP16", "kv_q8", "FP8", "BF16" };
        for (int hi = 0; hi < 2; hi++) {
            int HD = hds[hi];
            int N_KV = 2, GQA = (HD == 256) ? 8 : 6, N_H = N_KV * GQA;
            int HAS_GATE = (HD == 256) ? 1 : 0;
            int PAST = 20, NT = 28, TOT = PAST + NT;
            float scale = (HD == 256) ? 0.0625f : 0.0883883476f;

            float *h_q = (float *)malloc((size_t)NT * N_H * HD * 4);
            float *h_gate = (float *)malloc((size_t)NT * N_H * HD * 4);
            float *h_kf = (float *)malloc((size_t)TOT * N_KV * HD * 4);
            float *h_vf = (float *)malloc((size_t)TOT * N_KV * HD * 4);
            for (int i = 0; i < NT * N_H * HD; i++) {
                h_q[i] = sinf((float)i * 0.017f) * 0.6f;
                h_gate[i] = cosf((float)i * 0.013f) * 0.8f;
            }
            for (int i = 0; i < TOT * N_KV * HD; i++) {
                h_kf[i] = cosf((float)i * 0.019f) * 0.5f;
                h_vf[i] = sinf((float)i * 0.023f) * 0.5f;
            }

            PcBuffer d_q = 0, d_gate = 0, d_out = 0;
            CHECK(pc_alloc((size_t)NT * N_H * HD * 4, &d_q) == PC_OK, "d_q");
            CHECK(pc_alloc((size_t)NT * N_H * HD * 4, &d_gate) == PC_OK, "d_gate");
            CHECK(pc_alloc((size_t)NT * N_H * HD * 4, &d_out) == PC_OK, "d_out");
            CHECK(pc_upload(d_q, h_q, (size_t)NT * N_H * HD * 4, st) == PC_OK, "up q");
            CHECK(pc_upload(d_gate, h_gate, (size_t)NT * N_H * HD * 4, st) == PC_OK, "up gate");

            for (int mi = 0; mi < 4; mi++) {
                int km = modes[mi];
                int blks_hd = HD / 32;
                size_t kv_u16 = (km == 0 || km == 4) ? ((size_t)TOT * N_KV * HD) : ((size_t)TOT * N_KV * blks_hd * 17);
                uint16_t *h_kc = (uint16_t *)calloc(kv_u16, 2);
                uint16_t *h_vc = (uint16_t *)calloc(kv_u16, 2);
                float *h_kdec = (float *)malloc((size_t)TOT * N_KV * HD * 4);
                float *h_vdec = (float *)malloc((size_t)TOT * N_KV * HD * 4);

                for (int cell = 0; cell < TOT; cell++) {
                    for (int hkv = 0; hkv < N_KV; hkv++) {
                        int base = (cell * N_KV + hkv) * HD;
                        if (km == 0) {
                            for (int d = 0; d < HD; d++) {
                                h_kc[base + d] = f32_to_fp16(h_kf[base + d]);
                                h_vc[base + d] = f32_to_fp16(h_vf[base + d]);
                                h_kdec[base + d] = fp16_to_f32(h_kc[base + d]);
                                h_vdec[base + d] = fp16_to_f32(h_vc[base + d]);
                            }
                        } else if (km == 4) {
                            for (int d = 0; d < HD; d++) {
                                h_kc[base + d] = f32_to_bf16(h_kf[base + d]);
                                h_vc[base + d] = f32_to_bf16(h_vf[base + d]);
                                h_kdec[base + d] = bf16_to_f32(h_kc[base + d]);
                                h_vdec[base + d] = bf16_to_f32(h_vc[base + d]);
                            }
                        } else {
                            for (int blk = 0; blk < blks_hd; blk++) {
                                float amk = 0, amv = 0;
                                for (int l = 0; l < 32; l++) {
                                    float ak = fabsf(h_kf[base + blk * 32 + l]); if (ak > amk) amk = ak;
                                    float av = fabsf(h_vf[base + blk * 32 + l]); if (av > amv) amv = av;
                                }
                                float sk = (km == 1) ? (amk / 127.0f) : (amk / 448.0f);
                                float sv = (km == 1) ? (amv / 127.0f) : (amv / 448.0f);
                                uint16_t dkh = f32_to_fp16(sk), dvh = f32_to_fp16(sv);
                                float dkf = fp16_to_f32(dkh), dvf = fp16_to_f32(dvh);
                                size_t bu = ((size_t)(cell * N_KV + hkv) * blks_hd + blk) * 17;
                                h_kc[bu] = dkh; h_vc[bu] = dvh;
                                for (int p = 0; p < 16; p++) {
                                    uint8_t k0, k1, v0, v1;
                                    if (km == 1) {
                                        int ik0 = dkf > 0 ? (int)lrintf(h_kf[base + blk * 32 + p * 2] / dkf) : 0;
                                        int ik1 = dkf > 0 ? (int)lrintf(h_kf[base + blk * 32 + p * 2 + 1] / dkf) : 0;
                                        int iv0 = dvf > 0 ? (int)lrintf(h_vf[base + blk * 32 + p * 2] / dvf) : 0;
                                        int iv1 = dvf > 0 ? (int)lrintf(h_vf[base + blk * 32 + p * 2 + 1] / dvf) : 0;
                                        if (ik0 < -127) ik0 = -127;
                                        if (ik0 > 127)  ik0 = 127;
                                        if (ik1 < -127) ik1 = -127;
                                        if (ik1 > 127)  ik1 = 127;
                                        if (iv0 < -127) iv0 = -127;
                                        if (iv0 > 127)  iv0 = 127;
                                        if (iv1 < -127) iv1 = -127;
                                        if (iv1 > 127)  iv1 = 127;
                                        k0 = (uint8_t)(int8_t)ik0; k1 = (uint8_t)(int8_t)ik1;
                                        v0 = (uint8_t)(int8_t)iv0; v1 = (uint8_t)(int8_t)iv1;
                                        h_kdec[base + blk * 32 + p * 2]     = dkf * (float)(int8_t)k0;
                                        h_kdec[base + blk * 32 + p * 2 + 1] = dkf * (float)(int8_t)k1;
                                        h_vdec[base + blk * 32 + p * 2]     = dvf * (float)(int8_t)v0;
                                        h_vdec[base + blk * 32 + p * 2 + 1] = dvf * (float)(int8_t)v1;
                                    } else {
                                        k0 = host_f32_to_e4m3(dkf > 0 ? h_kf[base + blk * 32 + p * 2] / dkf : 0.0f);
                                        k1 = host_f32_to_e4m3(dkf > 0 ? h_kf[base + blk * 32 + p * 2 + 1] / dkf : 0.0f);
                                        v0 = host_f32_to_e4m3(dvf > 0 ? h_vf[base + blk * 32 + p * 2] / dvf : 0.0f);
                                        v1 = host_f32_to_e4m3(dvf > 0 ? h_vf[base + blk * 32 + p * 2 + 1] / dvf : 0.0f);
                                        h_kdec[base + blk * 32 + p * 2]     = dkf * host_e4m3_to_f32(k0);
                                        h_kdec[base + blk * 32 + p * 2 + 1] = dkf * host_e4m3_to_f32(k1);
                                        h_vdec[base + blk * 32 + p * 2]     = dvf * host_e4m3_to_f32(v0);
                                        h_vdec[base + blk * 32 + p * 2 + 1] = dvf * host_e4m3_to_f32(v1);
                                    }
                                    h_kc[bu + 1 + p] = (uint16_t)k0 | ((uint16_t)k1 << 8);
                                    h_vc[bu + 1 + p] = (uint16_t)v0 | ((uint16_t)v1 << 8);
                                }
                            }
                        }
                    }
                }

                PcBuffer d_kc = 0, d_vc = 0;
                CHECK(pc_alloc(kv_u16 * 2, &d_kc) == PC_OK, "d_kc");
                CHECK(pc_alloc(kv_u16 * 2, &d_vc) == PC_OK, "d_vc");
                CHECK(pc_upload(d_kc, h_kc, kv_u16 * 2, st) == PC_OK, "up kc");
                CHECK(pc_upload(d_vc, h_vc, kv_u16 * 2, st) == PC_OK, "up vc");

                int n_qg = (NT + 7) / 8;
                PcArg afa4[16] = {
                    a_int(NT), a_int(PAST), a_int(1), a_int(1), a_int(km), a_int(HD), a_int(N_KV), a_int(GQA), a_int(HAS_GATE),
                    a_view(d_q, 0, NT * N_H * HD), a_view(d_gate, 0, NT * N_H * HD),
                    a_view(d_kc, 0, (int64_t)kv_u16), a_view(d_vc, 0, (int64_t)kv_u16),
                    a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1),
                    a_view(d_out, 0, NT * N_H * HD)
                };
                CHECK(ps_cuda_launch_groups_pdl(k_fa4, (int64_t)n_qg * N_KV, 256, afa4, 16, st, 1) == PC_OK, "fa4");
                float *h_got = (float *)malloc((size_t)NT * N_H * HD * 4);
                CHECK(pc_download(h_got, d_out, (size_t)NT * N_H * HD * 4, st) == PC_OK, "dl fa4");
                CHECK(pc_sync_stream(st) == PC_OK, "sync fa4");

                float max_err = 0.0f; int nans = 0;
                for (int tok = 0; tok < NT; tok++) {
                    int pq = PAST + tok;
                    for (int hq = 0; hq < N_H; hq++) {
                        int hkv = hq / GQA;
                        int qb = (tok * N_H + hq) * HD;
                        double mx = -1e30;
                        double scs[64];
                        for (int c = 0; c <= pq; c++) {
                            double dot = 0.0;
                            int kb = (c * N_KV + hkv) * HD;
                            for (int d = 0; d < HD; d++) dot += (double)h_q[qb + d] * scale * (double)h_kdec[kb + d];
                            scs[c] = dot;
                            if (dot > mx) mx = dot;
                        }
                        double lsum = 0.0;
                        for (int c = 0; c <= pq; c++) { scs[c] = exp(scs[c] - mx); lsum += scs[c]; }
                        for (int d = 0; d < HD; d++) {
                            double ov = 0.0;
                            for (int c = 0; c <= pq; c++) ov += scs[c] * (double)h_vdec[(c * N_KV + hkv) * HD + d];
                            float ref = (float)(ov / lsum);
                            if (HAS_GATE) ref *= host_sigmoid(h_gate[qb + d]);
                            float got = h_got[qb + d];
                            if (!isfinite(got)) nans++;
                            float e = fabsf(got - ref);
                            if (e > max_err) max_err = e;
                        }
                    }
                }
                printf("[TEST 6] FA4 sm_120a (hd=%d, gqa=%d, gate=%d, kv=%s): max_abs_err=%.6f nan=%d -> %s\n",
                       HD, GQA, HAS_GATE, mnames[mi], max_err, nans, (nans == 0 && max_err < 1e-3f) ? "PASS" : "FAIL");
                CHECK(nans == 0 && max_err < 1e-3f, "Test 6 FA4 < 1e-3");
                free(h_kc); free(h_vc); free(h_kdec); free(h_vdec); free(h_got);
                pc_free(d_kc); pc_free(d_vc);
            }
            free(h_q); free(h_gate); free(h_kf); free(h_vf);
            pc_free(d_q); pc_free(d_gate); pc_free(d_out);
        }

        /* 32K Long-Context FA4 Stress Test (CTX=32768, T=64, head_dim=256, BF16 KV) */
        {
            const int CTX = 32768, NT = 64, N_KV = 2, GQA = 8, N_H = 16, HD = 256;
            PcBuffer d_q = 0, d_g = 0, d_k = 0, d_v = 0, d_o = 0;
            CHECK(pc_alloc((size_t)NT * N_H * HD * 4, &d_q) == PC_OK, "32k q");
            CHECK(pc_alloc((size_t)NT * N_H * HD * 4, &d_g) == PC_OK, "32k g");
            CHECK(pc_alloc((size_t)CTX * N_KV * HD * 2, &d_k) == PC_OK, "32k k");
            CHECK(pc_alloc((size_t)CTX * N_KV * HD * 2, &d_v) == PC_OK, "32k v");
            CHECK(pc_alloc((size_t)NT * N_H * HD * 4, &d_o) == PC_OK, "32k o");
            /* Fill K=0.5 (bf16 0x3f00), V=1.0 (bf16 0x3f80), Q=0.25, gate=0 -> exact output = 0.5! */
            uint32_t f32_025 = 0x3e800000u, bf_05 = 0x3f003f00u, bf_10 = 0x3f803f80u;
            CHECK(pc_fill(d_q, f32_025, (size_t)NT * N_H * HD, st) == PC_OK, "fill q");
            CHECK(pc_fill(d_g, 0u, (size_t)NT * N_H * HD, st) == PC_OK, "fill g");
            CHECK(pc_fill(d_k, bf_05, (size_t)CTX * N_KV * HD / 2, st) == PC_OK, "fill k");
            CHECK(pc_fill(d_v, bf_10, (size_t)CTX * N_KV * HD / 2, st) == PC_OK, "fill v");
            CHECK(pc_sync_stream(st) == PC_OK, "sync fill 32k");

            PcArg afa[16] = {
                a_int(NT), a_int(CTX - NT), a_int(1), a_int(1), a_int(4), a_int(HD), a_int(N_KV), a_int(GQA), a_int(1),
                a_view(d_q, 0, NT * N_H * HD), a_view(d_g, 0, NT * N_H * HD),
                a_view(d_k, 0, (int64_t)CTX * N_KV * HD), a_view(d_v, 0, (int64_t)CTX * N_KV * HD),
                a_view(d_dummy, 0, 1), a_view(d_dummy, 0, 1), a_view(d_o, 0, NT * N_H * HD)
            };
            double t0 = pc_seconds();
            CHECK(ps_cuda_launch_groups_pdl(k_fa4, (int64_t)((NT + 7) / 8) * N_KV, 256, afa, 16, st, 1) == PC_OK, "fa4 32k");
            CHECK(pc_sync_stream(st) == PC_OK, "sync 32k");
            double ms = (pc_seconds() - t0) * 1000.0;
            float *ho = (float *)malloc((size_t)NT * N_H * HD * 4);
            CHECK(pc_download(ho, d_o, (size_t)NT * N_H * HD * 4, st) == PC_OK && pc_sync_stream(st) == PC_OK, "dl 32k");
            float me = 0.0f; int nans = 0;
            for (int i = 0; i < NT * N_H * HD; i++) {
                if (!isfinite(ho[i])) nans++;
                float e = fabsf(ho[i] - 0.5f);
                if (e > me) me = e;
            }
            printf("[TEST 6b] FA4 32K Stress (CTX=32768, T=64, hd=256): %.3f ms, max_err=%.6f, nan=%d -> %s\n",
                   ms, me, nans, (nans == 0 && me < 1e-3f) ? "PASS" : "FAIL");
            CHECK(nans == 0 && me < 1e-3f, "Test 6b FA4 32K stress");
            free(ho); pc_free(d_q); pc_free(d_g); pc_free(d_k); pc_free(d_v); pc_free(d_o);
        }
    }

    /* =========================================================================
     * TEST 7 (Optional): Real Inkling-2-Mini Safetensors (L0..19 NVFP4 + L20..23 MXFP8)
     *         Parity vs ch266 CPU Oracle + Live sm_120a Throughput Benchmark!
     * ========================================================================= */
    if (argc >= 4) {
        const char *ink_ptxb_path = argv[2];
        const char *ink_dir = argv[3];
        size_t ip_len = 0;
        uint8_t *ip_buf = read_entire_file(ink_ptxb_path, &ip_len);
        CHECK(ip_buf != NULL, "read inkling .ptxb");
        PcModule imod = NULL; double ils = 0.0;
        CHECK(pc_compile_bytes(ip_buf, ip_len, ink_ptxb_path, &imod, &ils) == PC_OK, "compile inkling .ptxb");
        free(ip_buf);

        PcKernel ik_nqx = NULL, ik_mqx = NULL, ik_nvg = NULL, ik_mxg = NULL, ik_fa4 = NULL;
        CHECK(pc_kernel(imod, "ink_sm120_nvfp4_quant_act_16", &ik_nqx) == PC_OK, "ik_nqx");
        CHECK(pc_kernel(imod, "ink_sm120_mxfp8_quant_act_32", &ik_mqx) == PC_OK, "ik_mqx");
        CHECK(pc_kernel(imod, "ink_sm120_nvfp4_gemm_32", &ik_nvg) == PC_OK, "ik_nvg");
        CHECK(pc_kernel(imod, "ink_sm120_mxfp8_gemm_32", &ik_mxg) == PC_OK, "ik_mxg");
        CHECK(pc_kernel(imod, "ink_sm120_fa4_gqa", &ik_fa4) == PC_OK, "ik_fa4");

        InkSafetensors ist;
        char ierr[512] = {0};
        CHECK(ink_st_open(ink_dir, &ist, ierr, sizeof ierr) == 0, "ink_st_open");
        printf("[TEST 7] Opened Inkling-2-Mini Safetensors: %d tensors, n_phys=%lld, n_embd=%lld, n_expert=%lld\n",
               ist.n_tensors, (long long)ist.hp.n_phys, (long long)ist.hp.n_embd, (long long)ist.hp.n_expert);

        /* Real Inkling-2-Mini Layer-0 NVFP4 3D expert weight [128, 2304, 1152]
         * and Layer-20 MXFP8 3D expert weight [128, 2304, 2304] */
        const InkStTensor *t_nv   = ink_st_find(&ist, "model.llm.layers.0.mlp.experts.w13_weight");
        const InkStTensor *t_nvs  = ink_st_find(&ist, "model.llm.layers.0.mlp.experts.w13_weight_scale");
        const InkStTensor *t_nva  = ink_st_find(&ist, "model.llm.layers.0.mlp.experts.w13_weight_amax");
        const InkStTensor *t_nvd  = ink_st_find(&ist, "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator");
        const InkStTensor *t_mx   = ink_st_find(&ist, "model.llm.layers.20.mlp.experts.w13_weight");
        const InkStTensor *t_mxs  = ink_st_find(&ist, "model.llm.layers.20.mlp.experts.w13_weight_scale");
        CHECK(t_nv && t_nvs && t_nva && t_nvd && t_mx && t_mxs, "locate Inkling-2-Mini L0 NVFP4 & L20 MXFP8 tensors");
        {
            /* Expert 0 slice: [R=2304, C=2304] */
            int64_t R = t_nv->shape[1], C = t_nv->shape[2] * 2;
            size_t e_pack_bytes = (size_t)R * (size_t)(C / 2);
            size_t e_sc_bytes   = (size_t)R * (size_t)(C / 16);
            float amax_arr[128] = {0}, denom = 448.0f * 6.0f;
            CHECK(ink_st_read_f32(t_nva, amax_arr, 128) == 0, "read amax0");
            CHECK(ink_st_read_f32(t_nvd, &denom, 1) == 0, "read denom");
            float amax0 = amax_arr[0];
            float gs = (denom > 0.0f && amax0 > 0.0f) ? (amax0 / denom) : (1.0f / 64.0f);
            const int B_T = 32;
            uint32_t rng7 = 0xBEEF1234u;
            float *hx = (float *)malloc((size_t)B_T * C * 4);
            for (int i = 0; i < B_T * C; i++) hx[i] = lcg_f32(&rng7) * 0.5f;
            float *hw = (float *)malloc((size_t)R * C * 4);
            CHECK(ink_st_dequant_nvfp4(R, C, t_nv->ptr, e_pack_bytes,
                                       t_nvs->ptr, e_sc_bytes, gs, hw, (size_t)R * C) == INK_ST_OK,
                  "ch266 nvfp4 cpu oracle");
            PcBuffer d_w = 0, d_ws = 0, d_x = 0, d_xnv = 0, d_xns = 0, d_o = 0;
            CHECK(pc_alloc(e_pack_bytes, &d_w) == PC_OK && pc_alloc(e_sc_bytes, &d_ws) == PC_OK, "alloc ink nv");
            CHECK(pc_alloc((size_t)B_T * C * 4, &d_x) == PC_OK && pc_alloc((size_t)B_T * (C / 2), &d_xnv) == PC_OK, "alloc ink x");
            CHECK(pc_alloc((size_t)B_T * (C / 64) * 4, &d_xns) == PC_OK && pc_alloc((size_t)B_T * R * 4, &d_o) == PC_OK, "alloc ink o");
            CHECK(pc_upload(d_w, t_nv->ptr, e_pack_bytes, st) == PC_OK &&
                  pc_upload(d_ws, t_nvs->ptr, e_sc_bytes, st) == PC_OK &&
                  pc_upload(d_x, hx, (size_t)B_T * C * 4, st) == PC_OK, "up ink nv");
            float xgs = 0.0625f;
            PcArg aq[6] = { a_int(B_T), a_int(C), a_f32(xgs), a_view(d_x, 0, B_T * C), a_view(d_xnv, 0, B_T * (C / 8)), a_view(d_xns, 0, B_T * (C / 64)) };
            PcArg ag[10] = { a_int(R), a_int(C), a_int(B_T), a_f32(gs * xgs), a_int(0),
                a_view(d_w, 0, (int64_t)(e_pack_bytes / 4)), a_view(d_ws, 0, (int64_t)(e_sc_bytes / 4)),
                a_view(d_xnv, 0, B_T * (C / 8)), a_view(d_xns, 0, B_T * (C / 64)), a_view(d_o, 0, B_T * R) };
            CHECK(ps_cuda_launch_groups_pdl(ik_nqx, B_T * (C / 64), 64, aq, 6, st, 1) == PC_OK, "ik_nqx");
            CHECK(ps_cuda_launch_groups_pdl(ik_nvg, ((R + 63) / 64) * ((B_T + 31) / 32), 128, ag, 10, st, 1) == PC_OK, "ik_nvg");
            float *ho = (float *)malloc((size_t)B_T * R * 4);
            CHECK(pc_download(ho, d_o, (size_t)B_T * R * 4, st) == PC_OK && pc_sync_stream(st) == PC_OK, "dl ink nv");
            double n2 = 0, e2 = 0; int nans = 0;
            for (int t = 0; t < 4; t++) {
                for (int r = 0; r < R; r++) {
                    double ref = 0.0;
                    for (int c = 0; c < C; c++) ref += (double)hw[r * C + c] * (double)hx[t * C + c];
                    float g = ho[t * R + r];
                    if (!isfinite(g)) nans++;
                    n2 += ref * ref; e2 += (g - ref) * (g - ref);
                }
            }
            double rl2 = sqrt(e2 / (n2 + 1e-12));
            /* Benchmark Inkling Layer-0 NVFP4 Tensor Core GEMM throughput */
            double bt0 = pc_seconds();
            for (int it = 0; it < 200; it++) {
                ps_cuda_launch_groups_pdl(ik_nvg, ((R + 63) / 64) * ((B_T + 31) / 32), 128, ag, 10, st, 1);
            }
            pc_sync_stream(st);
            double us = (pc_seconds() - bt0) * 1e6 / 200.0;
            double tflops = (2.0 * (double)R * (double)C * (double)B_T) / (us * 1e6);
            printf("[TEST 7a] Inkling-2-Mini L0 NVFP4 (%s[0] [%lldx%lld], gs=%.6g): rel_l2=%.5f nan=%d, B=32 %.1f us (%.1f TFLOP/s) -> %s\n",
                   t_nv->name, (long long)R, (long long)C, gs, rl2, nans, us, tflops, (nans == 0 && rl2 < 0.12) ? "PASS" : "FAIL");
            CHECK(nans == 0 && rl2 < 0.12, "Test 7a Inkling L0 NVFP4");
            free(hx); free(hw); free(ho);
            pc_free(d_w); pc_free(d_ws); pc_free(d_x); pc_free(d_xnv); pc_free(d_xns); pc_free(d_o);
        }
        {
            /* Expert 0 slice: [R=2304, C=2304] */
            int64_t R = t_mx->shape[1], C = t_mx->shape[2];
            size_t e_data_bytes = (size_t)R * (size_t)C;
            size_t e_sc_bytes   = (size_t)R * (size_t)(C / 32);
            const int B_T = 32;
            uint32_t rng7b = 0xDEAD5678u;
            float *hx = (float *)malloc((size_t)B_T * C * 4);
            for (int i = 0; i < B_T * C; i++) hx[i] = lcg_f32(&rng7b) * 0.5f;
            float *hw = (float *)malloc((size_t)R * C * 4);
            CHECK(ink_st_dequant_mxfp8(R, C, t_mx->ptr, e_data_bytes,
                                       t_mxs->ptr, e_sc_bytes, hw, (size_t)R * C) == INK_ST_OK,
                  "ch266 mxfp8 cpu oracle");
            PcBuffer d_w = 0, d_ws = 0, d_x = 0, d_xmx = 0, d_xms = 0, d_o = 0;
            CHECK(pc_alloc(e_data_bytes, &d_w) == PC_OK && pc_alloc(e_sc_bytes, &d_ws) == PC_OK, "alloc ink mx");
            CHECK(pc_alloc((size_t)B_T * C * 4, &d_x) == PC_OK && pc_alloc((size_t)B_T * C, &d_xmx) == PC_OK, "alloc ink xmx");
            CHECK(pc_alloc((size_t)B_T * (C / 128) * 4, &d_xms) == PC_OK && pc_alloc((size_t)B_T * R * 4, &d_o) == PC_OK, "alloc ink omx");
            CHECK(pc_upload(d_w, t_mx->ptr, e_data_bytes, st) == PC_OK &&
                  pc_upload(d_ws, t_mxs->ptr, e_sc_bytes, st) == PC_OK &&
                  pc_upload(d_x, hx, (size_t)B_T * C * 4, st) == PC_OK, "up ink mx");
            PcArg aq[5] = { a_int(B_T), a_int(C), a_view(d_x, 0, B_T * C), a_view(d_xmx, 0, B_T * (C / 4)), a_view(d_xms, 0, B_T * (C / 128)) };
            PcArg ag[10] = { a_int(R), a_int(C), a_int(B_T), a_f32(1.0f), a_int(0),
                a_view(d_w, 0, (int64_t)(e_data_bytes / 4)), a_view(d_ws, 0, (int64_t)(e_sc_bytes / 4)),
                a_view(d_xmx, 0, B_T * (C / 4)), a_view(d_xms, 0, B_T * (C / 128)), a_view(d_o, 0, B_T * R) };
            CHECK(ps_cuda_launch_groups_pdl(ik_mqx, B_T * (C / 128), 128, aq, 5, st, 1) == PC_OK, "ik_mqx");
            CHECK(ps_cuda_launch_groups_pdl(ik_mxg, ((R + 63) / 64) * ((B_T + 31) / 32), 128, ag, 10, st, 1) == PC_OK, "ik_mxg");
            float *ho = (float *)malloc((size_t)B_T * R * 4);
            CHECK(pc_download(ho, d_o, (size_t)B_T * R * 4, st) == PC_OK && pc_sync_stream(st) == PC_OK, "dl ink mx");
            double n2 = 0, e2 = 0; int nans = 0;
            for (int t = 0; t < 4; t++) {
                for (int r = 0; r < R; r++) {
                    double ref = 0.0;
                    for (int c = 0; c < C; c++) ref += (double)hw[r * C + c] * (double)hx[t * C + c];
                    float g = ho[t * R + r];
                    if (!isfinite(g)) nans++;
                    n2 += ref * ref; e2 += (g - ref) * (g - ref);
                }
            }
            double rl2 = sqrt(e2 / (n2 + 1e-12));
            double bt0 = pc_seconds();
            for (int it = 0; it < 200; it++) {
                ps_cuda_launch_groups_pdl(ik_mxg, ((R + 63) / 64) * ((B_T + 31) / 32), 128, ag, 10, st, 1);
            }
            pc_sync_stream(st);
            double us = (pc_seconds() - bt0) * 1e6 / 200.0;
            double tflops = (2.0 * (double)R * (double)C * (double)B_T) / (us * 1e6);
            printf("[TEST 7b] Inkling-2-Mini L20 MXFP8 (%s[0] [%lldx%lld]): rel_l2=%.5f nan=%d, B=32 %.1f us (%.1f TFLOP/s) -> %s\n",
                   t_mx->name, (long long)R, (long long)C, rl2, nans, us, tflops, (nans == 0 && rl2 < 0.04) ? "PASS" : "FAIL");
            CHECK(nans == 0 && rl2 < 0.04, "Test 7b Inkling L20 MXFP8");
            free(hx); free(hw); free(ho);
            pc_free(d_w); pc_free(d_ws); pc_free(d_x); pc_free(d_xmx); pc_free(d_xms); pc_free(d_o);
        }
        ink_st_close(&ist);
        pc_unload(imod);
    }

    pc_free(d_dummy);
    pc_destroy_stream(st);
    pc_unload(mod);
    printf("[sm120_test] ALL BLACKWELL sm_120a NVFP4/MXFP8/PDL/FA4 TESTS PASSED!\n");
    return 0;
}
