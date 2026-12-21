/* Firm reason: 5 (CUDA sm_89/sm_90 vector-load and warp-shuffle specializations for coax-emitted DeepSeek kernels) */
#ifndef PSIONIC_DEEPSEEK_CUDA_FAST_CUH
#define PSIONIC_DEEPSEEK_CUDA_FAST_CUH

#include <cuda_fp16.h>

static __device__ __forceinline__ float ds_fp4_reg(uint32_t nib) {
    uint32_t sgn = (nib & 8u) << 28;
    uint32_t mag = nib & 7u;
    uint32_t exp_m = (mag < 2u)
        ? (mag * 0x3f000000u)
        : (((125u + (mag >> 1)) << 23) | ((mag & 1u) << 22));
    return __uint_as_float(sgn | exp_m);
}

static __device__ __forceinline__ void ds_fp4x8_decode(uint32_t pw, float sc, float u[8]) {
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        uint32_t b = (pw >> (k * 8)) & 255u;
        uint32_t h2 = __byte_perm(0x3e3c3800u, 0x46444240u, ((b & 0x70u) << 8) | ((b & 0x07u) << 4))
                    | ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
        float2 fv = __half22float2(*reinterpret_cast<const __half2 *>(&h2));
        u[2 * k + 0] = fv.x * sc;
        u[2 * k + 1] = fv.y * sc;
    }
}

static __device__ __forceinline__ float ds_warp_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ float ds_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

static __device__ __forceinline__ uint16_t ds_fast_f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) == 0u) return (uint16_t)(u >> 16);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ float ds_fast_ue8m0(uint32_t sc) {
    uint32_t bits = (sc == 0u) ? 0x00400000u : ((sc >= 255u) ? 0u : (sc << 23));
    return __uint_as_float(bits);
}

static __device__ __forceinline__ float ds_fast_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

static __device__ __forceinline__ float ds_fast_bf16_round_f32(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) == 0u) return x;
    uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(r & 0xffff0000u);
}

static __device__ __forceinline__ void ds_decode_fp8x8(uint2 w64, float sc, float u[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        uint32_t word = (k < 2) ? w64.x : w64.y;
        uint16_t p2 = (uint16_t)((k & 1) ? (word >> 16) : (word & 0xffffu));
        uint32_t h2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(p2));
        __half2 hv = *reinterpret_cast<const __half2 *>(&h2);
        float2 fv = __half22float2(hv);
        if ((p2 & 0x007fu) == 0x007fu) fv.x = 0.0f;
        if ((p2 & 0x7f00u) == 0x7f00u) fv.y = 0.0f;
        u[2 * k + 0] = fv.x * sc;
        u[2 * k + 1] = fv.y * sc;
    }
#else
    uint32_t w0 = w64.x, w1 = w64.y;
    u[0] = coax_p_dsk_fp8_unit(w0 & 255u) * sc;
    u[1] = coax_p_dsk_fp8_unit((w0 >> 8) & 255u) * sc;
    u[2] = coax_p_dsk_fp8_unit((w0 >> 16) & 255u) * sc;
    u[3] = coax_p_dsk_fp8_unit((w0 >> 24) & 255u) * sc;
    u[4] = coax_p_dsk_fp8_unit(w1 & 255u) * sc;
    u[5] = coax_p_dsk_fp8_unit((w1 >> 8) & 255u) * sc;
    u[6] = coax_p_dsk_fp8_unit((w1 >> 16) & 255u) * sc;
    u[7] = coax_p_dsk_fp8_unit((w1 >> 24) & 255u) * sc;
#endif
}

static __device__ __forceinline__ void ds_fast_tile8_row(
    int row, int rows, int g_cols, int in_stride, int grp_in_off_mode, int o_lora,
    int tb, int nt, int qtype, const uint16_t * __restrict__ w_u16,
    const uint8_t * __restrict__ scales, const float * __restrict__ x, float * __restrict__ out
) {
    int lane = (int)threadIdx.x & 31;
    if (nt <= 0 || row >= rows) return;

    int grp_off = grp_in_off_mode ? ((row / o_lora) * g_cols) : 0;
    int nc8 = g_cols >> 3;
    const uint8_t * __restrict__ w_u8 = reinterpret_cast<const uint8_t *>(w_u16);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (qtype == 101) { /* DSK_QT_FP8_UE8M0 */
        size_t rbo = (size_t)row * (size_t)g_cols;
        size_t s_base = (size_t)(row >> 5) * (size_t)(g_cols >> 5);
        for (int c8 = lane; c8 < nc8; c8 += 32) {
            int col = c8 << 3;
            float sc = ds_fast_ue8m0(__ldg(&scales[s_base + (size_t)(col >> 5)]));
            uint2 w64 = __ldg(reinterpret_cast<const uint2 *>(w_u8 + rbo + (size_t)col));
            float u[8];
            ds_decode_fp8x8(w64, sc, u);
            const float *xp = x + (size_t)tb * (size_t)in_stride + (size_t)(grp_off + col);
            #pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t < nt) {
                    float4 xl = __ldg(reinterpret_cast<const float4 *>(xp));
                    float4 xh = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                    acc[t] += u[0]*xl.x + u[1]*xl.y + u[2]*xl.z + u[3]*xl.w +
                              u[4]*xh.x + u[5]*xh.y + u[6]*xh.z + u[7]*xh.w;
                    xp += in_stride;
                }
            }
        }
    } else if (qtype == 100) { /* DSK_QT_FP4_UE8M0 */
        size_t rbo = (size_t)row * (size_t)(g_cols >> 1);
        size_t s_base = (size_t)row * (size_t)(g_cols >> 5);
        int nc32 = g_cols >> 5;
        for (int c32 = lane; c32 < nc32; c32 += 32) {
            int col0 = c32 << 5;
            float sc = ds_fast_ue8m0(__ldg(&scales[s_base + (size_t)c32]));
            uint4 pw4 = __ldg(reinterpret_cast<const uint4 *>(w_u8 + rbo + (size_t)(col0 >> 1)));
            uint32_t pws[4] = { pw4.x, pw4.y, pw4.z, pw4.w };
            #pragma unroll
            for (int sub = 0; sub < 4; sub++) {
                float u[8];
                ds_fp4x8_decode(pws[sub], sc, u);
                const float *xp = x + (size_t)tb * (size_t)in_stride + (size_t)(grp_off + col0 + (sub << 3));
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    if (t < nt) {
                        float4 xl = __ldg(reinterpret_cast<const float4 *>(xp));
                        float4 xh = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                        acc[t] += u[0]*xl.x + u[1]*xl.y + u[2]*xl.z + u[3]*xl.w +
                                  u[4]*xh.x + u[5]*xh.y + u[6]*xh.z + u[7]*xh.w;
                        xp += in_stride;
                    }
                }
            }
        }
    } else if (qtype == 8) { /* DSK_QT_Q8_0 */
        size_t rb = (size_t)(g_cols >> 5) * 34u;
        size_t rbo = (size_t)row * rb;
        for (int c8 = lane; c8 < nc8; c8 += 32) {
            int col = c8 << 3;
            size_t b16 = (rbo + (size_t)(c8 >> 2) * 34u) >> 1;
            uint16_t dh = __ldg(&w_u16[b16]);
            float sc = __half2float(*reinterpret_cast<const __half *>(&dh));
            size_t q16 = b16 + 1u + (size_t)(c8 & 3) * 4u;
            uint16_t p0 = __ldg(&w_u16[q16 + 0]), p1 = __ldg(&w_u16[q16 + 1]);
            uint16_t p2 = __ldg(&w_u16[q16 + 2]), p3 = __ldg(&w_u16[q16 + 3]);
            float u0 = (float)(int8_t)(p0 & 255u) * sc,  u1 = (float)(int8_t)(p0 >> 8) * sc;
            float u2 = (float)(int8_t)(p1 & 255u) * sc,  u3 = (float)(int8_t)(p1 >> 8) * sc;
            float u4 = (float)(int8_t)(p2 & 255u) * sc,  u5 = (float)(int8_t)(p2 >> 8) * sc;
            float u6 = (float)(int8_t)(p3 & 255u) * sc,  u7 = (float)(int8_t)(p3 >> 8) * sc;
            const float *xp = x + (size_t)tb * (size_t)in_stride + (size_t)(grp_off + col);
            #pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t < nt) {
                    float4 xl = __ldg(reinterpret_cast<const float4 *>(xp));
                    float4 xh = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                    acc[t] += u0*xl.x + u1*xl.y + u2*xl.z + u3*xl.w + u4*xh.x + u5*xh.y + u6*xh.z + u7*xh.w;
                    xp += in_stride;
                }
            }
        }
    } else { /* DSK_QT_BF16 == 30 */
        size_t rhw = (size_t)row * (size_t)g_cols;
        for (int c8 = lane; c8 < nc8; c8 += 32) {
            int col = c8 << 3;
            uint4 wv = __ldg(reinterpret_cast<const uint4 *>(&w_u16[rhw + (size_t)col]));
            float u0 = ds_fast_bf16_to_f32((uint16_t)wv.x),        u1 = ds_fast_bf16_to_f32((uint16_t)(wv.x >> 16));
            float u2 = ds_fast_bf16_to_f32((uint16_t)wv.y),        u3 = ds_fast_bf16_to_f32((uint16_t)(wv.y >> 16));
            float u4 = ds_fast_bf16_to_f32((uint16_t)wv.z),        u5 = ds_fast_bf16_to_f32((uint16_t)(wv.z >> 16));
            float u6 = ds_fast_bf16_to_f32((uint16_t)wv.w),        u7 = ds_fast_bf16_to_f32((uint16_t)(wv.w >> 16));
            const float *xp = x + (size_t)tb * (size_t)in_stride + (size_t)(grp_off + col);
            #pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t < nt) {
                    float4 xl = __ldg(reinterpret_cast<const float4 *>(xp));
                    float4 xh = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                    acc[t] += u0*xl.x + u1*xl.y + u2*xl.z + u3*xl.w + u4*xh.x + u5*xh.y + u6*xh.z + u7*xh.w;
                    xp += in_stride;
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < 8; t++) {
        if (t < nt) {
            float s = ds_warp_sum(acc[t]);
            if (lane == 0) out[(size_t)(tb + t) * (size_t)rows + (size_t)row] = s;
        }
    }
}

static __device__ __forceinline__ void ds_fast_tile8_rows2(
    int r0, int rows, int g_cols, int in_stride, int grp_in_off_mode, int o_lora,
    int tb, int nt, int qtype, const uint16_t * __restrict__ w_u16,
    const uint8_t * __restrict__ scales, const float * __restrict__ x, float * __restrict__ out
) {
    if (nt <= 0 || r0 >= rows) return;
    if (r0 + 1 >= rows || (grp_in_off_mode && ((r0 / o_lora) != ((r0 + 1) / o_lora)))) {
        ds_fast_tile8_row(r0, rows, g_cols, in_stride, grp_in_off_mode, o_lora, tb, nt, qtype, w_u16, scales, x, out);
        ds_fast_tile8_row(r0 + 1, rows, g_cols, in_stride, grp_in_off_mode, o_lora, tb, nt, qtype, w_u16, scales, x, out);
        return;
    }
    int lane = (int)threadIdx.x & 31;
    int grp_off = grp_in_off_mode ? ((r0 / o_lora) * g_cols) : 0;
    const uint8_t * __restrict__ w_u8 = reinterpret_cast<const uint8_t *>(w_u16);
    float a0[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    float a1[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    if (qtype == 101 && (g_cols & 15) == 0) { /* FP8_UE8M0 128-bit uint4 x 2 rows */
        size_t rbo0 = (size_t)r0 * (size_t)g_cols, rbo1 = rbo0 + (size_t)g_cols;
        size_t s_base = (size_t)(r0 >> 5) * (size_t)(g_cols >> 5);
        int nc16 = g_cols >> 4;
        for (int c16 = lane; c16 < nc16; c16 += 32) {
            int col0 = c16 << 4;
            float sc = ds_fast_ue8m0(__ldg(&scales[s_base + (size_t)(col0 >> 5)]));
            uint4 wv0 = __ldg(reinterpret_cast<const uint4 *>(w_u8 + rbo0 + (size_t)col0));
            uint4 wv1 = __ldg(reinterpret_cast<const uint4 *>(w_u8 + rbo1 + (size_t)col0));
            uint2 p0[2] = { make_uint2(wv0.x, wv0.y), make_uint2(wv0.z, wv0.w) };
            uint2 p1[2] = { make_uint2(wv1.x, wv1.y), make_uint2(wv1.z, wv1.w) };
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                float u0[8], u1[8];
                ds_decode_fp8x8(p0[h], sc, u0);
                ds_decode_fp8x8(p1[h], sc, u1);
                const float *xp = x + (size_t)tb * (size_t)in_stride + (size_t)(grp_off + col0 + (h << 3));
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    if (t < nt) {
                        float4 xl = __ldg(reinterpret_cast<const float4 *>(xp));
                        float4 xh = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                        a0[t] += u0[0]*xl.x + u0[1]*xl.y + u0[2]*xl.z + u0[3]*xl.w + u0[4]*xh.x + u0[5]*xh.y + u0[6]*xh.z + u0[7]*xh.w;
                        a1[t] += u1[0]*xl.x + u1[1]*xl.y + u1[2]*xl.z + u1[3]*xl.w + u1[4]*xh.x + u1[5]*xh.y + u1[6]*xh.z + u1[7]*xh.w;
                        xp += in_stride;
                    }
                }
            }
        }
    } else if (qtype == 100) { /* FP4_UE8M0 x 2 rows */
        size_t rb = (size_t)(g_cols >> 1), sb = (size_t)(g_cols >> 5);
        size_t rbo0 = (size_t)r0 * rb, rbo1 = rbo0 + rb;
        size_t sb0 = (size_t)r0 * sb, sb1 = sb0 + sb;
        int nc32 = g_cols >> 5;
        for (int c32 = lane; c32 < nc32; c32 += 32) {
            int col0 = c32 << 5;
            float sc0 = ds_fast_ue8m0(__ldg(&scales[sb0 + (size_t)c32]));
            float sc1 = ds_fast_ue8m0(__ldg(&scales[sb1 + (size_t)c32]));
            uint4 pw0 = __ldg(reinterpret_cast<const uint4 *>(w_u8 + rbo0 + (size_t)(col0 >> 1)));
            uint4 pw1 = __ldg(reinterpret_cast<const uint4 *>(w_u8 + rbo1 + (size_t)(col0 >> 1)));
            uint32_t s0[4] = { pw0.x, pw0.y, pw0.z, pw0.w }, s1[4] = { pw1.x, pw1.y, pw1.z, pw1.w };
            #pragma unroll
            for (int sub = 0; sub < 4; sub++) {
                float u0[8], u1[8];
                ds_fp4x8_decode(s0[sub], sc0, u0);
                ds_fp4x8_decode(s1[sub], sc1, u1);
                const float *xp = x + (size_t)tb * (size_t)in_stride + (size_t)(grp_off + col0 + (sub << 3));
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    if (t < nt) {
                        float4 xl = __ldg(reinterpret_cast<const float4 *>(xp));
                        float4 xh = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                        a0[t] += u0[0]*xl.x + u0[1]*xl.y + u0[2]*xl.z + u0[3]*xl.w + u0[4]*xh.x + u0[5]*xh.y + u0[6]*xh.z + u0[7]*xh.w;
                        a1[t] += u1[0]*xl.x + u1[1]*xl.y + u1[2]*xl.z + u1[3]*xl.w + u1[4]*xh.x + u1[5]*xh.y + u1[6]*xh.z + u1[7]*xh.w;
                        xp += in_stride;
                    }
                }
            }
        }
    } else if (qtype == 8) { /* Q8_0 x 2 rows */
        size_t rb = (size_t)(g_cols >> 5) * 34u;
        size_t rbo0 = (size_t)r0 * rb, rbo1 = rbo0 + rb;
        int nc8 = g_cols >> 3;
        for (int c8 = lane; c8 < nc8; c8 += 32) {
            int col = c8 << 3;
            size_t b0 = (rbo0 + (size_t)(c8 >> 2) * 34u) >> 1;
            size_t b1 = (rbo1 + (size_t)(c8 >> 2) * 34u) >> 1;
            uint16_t dh0 = __ldg(&w_u16[b0]), dh1 = __ldg(&w_u16[b1]);
            float sc0 = __half2float(*reinterpret_cast<const __half *>(&dh0));
            float sc1 = __half2float(*reinterpret_cast<const __half *>(&dh1));
            size_t q0 = b0 + 1u + (size_t)(c8 & 3) * 4u, q1 = b1 + 1u + (size_t)(c8 & 3) * 4u;
            uint16_t p00 = __ldg(&w_u16[q0]), p01 = __ldg(&w_u16[q0 + 1]), p02 = __ldg(&w_u16[q0 + 2]), p03 = __ldg(&w_u16[q0 + 3]);
            uint16_t p10 = __ldg(&w_u16[q1]), p11 = __ldg(&w_u16[q1 + 1]), p12 = __ldg(&w_u16[q1 + 2]), p13 = __ldg(&w_u16[q1 + 3]);
            float u0[8] = { (float)(int8_t)(p00 & 255u)*sc0, (float)(int8_t)(p00 >> 8)*sc0, (float)(int8_t)(p01 & 255u)*sc0, (float)(int8_t)(p01 >> 8)*sc0, (float)(int8_t)(p02 & 255u)*sc0, (float)(int8_t)(p02 >> 8)*sc0, (float)(int8_t)(p03 & 255u)*sc0, (float)(int8_t)(p03 >> 8)*sc0 };
            float u1[8] = { (float)(int8_t)(p10 & 255u)*sc1, (float)(int8_t)(p10 >> 8)*sc1, (float)(int8_t)(p11 & 255u)*sc1, (float)(int8_t)(p11 >> 8)*sc1, (float)(int8_t)(p12 & 255u)*sc1, (float)(int8_t)(p12 >> 8)*sc1, (float)(int8_t)(p13 & 255u)*sc1, (float)(int8_t)(p13 >> 8)*sc1 };
            const float *xp = x + (size_t)tb * (size_t)in_stride + (size_t)(grp_off + col);
            #pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t < nt) {
                    float4 xl = __ldg(reinterpret_cast<const float4 *>(xp));
                    float4 xh = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                    a0[t] += u0[0]*xl.x + u0[1]*xl.y + u0[2]*xl.z + u0[3]*xl.w + u0[4]*xh.x + u0[5]*xh.y + u0[6]*xh.z + u0[7]*xh.w;
                    a1[t] += u1[0]*xl.x + u1[1]*xl.y + u1[2]*xl.z + u1[3]*xl.w + u1[4]*xh.x + u1[5]*xh.y + u1[6]*xh.z + u1[7]*xh.w;
                    xp += in_stride;
                }
            }
        }
    } else { /* BF16 == 30 x 2 rows (e.g. lm_head [129280, 5120]!) */
        size_t rhw0 = (size_t)r0 * (size_t)g_cols, rhw1 = rhw0 + (size_t)g_cols;
        int nc8 = g_cols >> 3;
        for (int c8 = lane; c8 < nc8; c8 += 32) {
            int col = c8 << 3;
            uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(&w_u16[rhw0 + (size_t)col]));
            uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(&w_u16[rhw1 + (size_t)col]));
            float u0[8] = { ds_fast_bf16_to_f32((uint16_t)w0.x), ds_fast_bf16_to_f32((uint16_t)(w0.x>>16)), ds_fast_bf16_to_f32((uint16_t)w0.y), ds_fast_bf16_to_f32((uint16_t)(w0.y>>16)), ds_fast_bf16_to_f32((uint16_t)w0.z), ds_fast_bf16_to_f32((uint16_t)(w0.z>>16)), ds_fast_bf16_to_f32((uint16_t)w0.w), ds_fast_bf16_to_f32((uint16_t)(w0.w>>16)) };
            float u1[8] = { ds_fast_bf16_to_f32((uint16_t)w1.x), ds_fast_bf16_to_f32((uint16_t)(w1.x>>16)), ds_fast_bf16_to_f32((uint16_t)w1.y), ds_fast_bf16_to_f32((uint16_t)(w1.y>>16)), ds_fast_bf16_to_f32((uint16_t)w1.z), ds_fast_bf16_to_f32((uint16_t)(w1.z>>16)), ds_fast_bf16_to_f32((uint16_t)w1.w), ds_fast_bf16_to_f32((uint16_t)(w1.w>>16)) };
            const float *xp = x + (size_t)tb * (size_t)in_stride + (size_t)(grp_off + col);
            #pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t < nt) {
                    float4 xl = __ldg(reinterpret_cast<const float4 *>(xp));
                    float4 xh = __ldg(reinterpret_cast<const float4 *>(xp + 4));
                    a0[t] += u0[0]*xl.x + u0[1]*xl.y + u0[2]*xl.z + u0[3]*xl.w + u0[4]*xh.x + u0[5]*xh.y + u0[6]*xh.z + u0[7]*xh.w;
                    a1[t] += u1[0]*xl.x + u1[1]*xl.y + u1[2]*xl.z + u1[3]*xl.w + u1[4]*xh.x + u1[5]*xh.y + u1[6]*xh.z + u1[7]*xh.w;
                    xp += in_stride;
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; t++) {
        if (t < nt) {
            float s0 = ds_warp_sum(a0[t]);
            float s1 = ds_warp_sum(a1[t]);
            if (lane == 0) {
                out[(size_t)(tb + t) * (size_t)rows + (size_t)r0] = s0;
                out[(size_t)(tb + t) * (size_t)rows + (size_t)(r0 + 1)] = s1;
            }
        }
    }
}

template <int QT>
static __device__ __forceinline__ void ds_tile4_qt(
    int r_cta, int rows, int g_cols, int in_stride, int grp_off,
    int tb, int nt, const uint16_t * __restrict__ w_u16,
    const uint8_t * __restrict__ scales, const float * __restrict__ x, float * __restrict__ out,
    float *sh_x
) {
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31, col_rel = lane << 3;
    int r0 = r_cta + (sg << 2);
    const uint8_t * __restrict__ w_u8 = reinterpret_cast<const uint8_t *>(w_u16);
    float a0[6] = {0,0,0,0,0,0}, a1[6] = {0,0,0,0,0,0};
    float a2[6] = {0,0,0,0,0,0}, a3[6] = {0,0,0,0,0,0};
    for (int cbase = 0; cbase < g_cols; cbase += 256) {
        int idx2 = tid << 1;
        for (int t = 0; t < nt; t++) {
            const float *xp = x + (size_t)(tb + t) * (size_t)in_stride + (size_t)(grp_off + cbase + idx2);
            float2 xv = __ldg(reinterpret_cast<const float2 *>(xp));
            sh_x[t * 256 + idx2 + 0] = xv.x;
            sh_x[t * 256 + idx2 + 1] = xv.y;
        }
        __syncthreads();
        int col = cbase + col_rel;
        #define DS_T4_ROW(KR, ACC) do { \
            int row = r0 + (KR); \
            if (row < rows) { \
                float u[8]; \
                if (QT == 101) { \
                    float sc = ds_fast_ue8m0(__ldg(&scales[(size_t)(row >> 5) * (size_t)(g_cols >> 5) + (size_t)(col >> 5)])); \
                    uint2 w64 = __ldg(reinterpret_cast<const uint2 *>(w_u8 + (size_t)row * (size_t)g_cols + (size_t)col)); \
                    ds_decode_fp8x8(w64, sc, u); \
                } else if (QT == 30) { \
                    uint4 wv = __ldg(reinterpret_cast<const uint4 *>(&w_u16[(size_t)row * (size_t)g_cols + (size_t)col])); \
                    u[0] = ds_fast_bf16_to_f32((uint16_t)wv.x); u[1] = ds_fast_bf16_to_f32((uint16_t)(wv.x >> 16)); \
                    u[2] = ds_fast_bf16_to_f32((uint16_t)wv.y); u[3] = ds_fast_bf16_to_f32((uint16_t)(wv.y >> 16)); \
                    u[4] = ds_fast_bf16_to_f32((uint16_t)wv.z); u[5] = ds_fast_bf16_to_f32((uint16_t)(wv.z >> 16)); \
                    u[6] = ds_fast_bf16_to_f32((uint16_t)wv.w); u[7] = ds_fast_bf16_to_f32((uint16_t)(wv.w >> 16)); \
                } else { \
                    size_t rb = (size_t)(g_cols >> 5) * 34u; \
                    size_t b16 = ((size_t)row * rb + (size_t)(col >> 5) * 34u) >> 1; \
                    uint16_t dh = __ldg(&w_u16[b16]); \
                    float sc = __half2float(*reinterpret_cast<const __half *>(&dh)); \
                    size_t q16 = b16 + 1u + (size_t)((col >> 3) & 3) * 4u; \
                    uint16_t p0 = __ldg(&w_u16[q16 + 0]), p1 = __ldg(&w_u16[q16 + 1]); \
                    uint16_t p2 = __ldg(&w_u16[q16 + 2]), p3 = __ldg(&w_u16[q16 + 3]); \
                    u[0] = (float)(int8_t)(p0 & 255u) * sc; u[1] = (float)(int8_t)(p0 >> 8) * sc; \
                    u[2] = (float)(int8_t)(p1 & 255u) * sc; u[3] = (float)(int8_t)(p1 >> 8) * sc; \
                    u[4] = (float)(int8_t)(p2 & 255u) * sc; u[5] = (float)(int8_t)(p2 >> 8) * sc; \
                    u[6] = (float)(int8_t)(p3 & 255u) * sc; u[7] = (float)(int8_t)(p3 >> 8) * sc; \
                } \
                const float *sx = &sh_x[col_rel]; \
                ACC[0] += u[0]*sx[0] + u[1]*sx[1] + u[2]*sx[2] + u[3]*sx[3] + u[4]*sx[4] + u[5]*sx[5] + u[6]*sx[6] + u[7]*sx[7]; \
                if (nt > 1) { sx += 256; ACC[1] += u[0]*sx[0] + u[1]*sx[1] + u[2]*sx[2] + u[3]*sx[3] + u[4]*sx[4] + u[5]*sx[5] + u[6]*sx[6] + u[7]*sx[7]; } \
                if (nt > 2) { sx += 256; ACC[2] += u[0]*sx[0] + u[1]*sx[1] + u[2]*sx[2] + u[3]*sx[3] + u[4]*sx[4] + u[5]*sx[5] + u[6]*sx[6] + u[7]*sx[7]; } \
                if (nt > 3) { sx += 256; ACC[3] += u[0]*sx[0] + u[1]*sx[1] + u[2]*sx[2] + u[3]*sx[3] + u[4]*sx[4] + u[5]*sx[5] + u[6]*sx[6] + u[7]*sx[7]; } \
                if (nt > 4) { sx += 256; ACC[4] += u[0]*sx[0] + u[1]*sx[1] + u[2]*sx[2] + u[3]*sx[3] + u[4]*sx[4] + u[5]*sx[5] + u[6]*sx[6] + u[7]*sx[7]; } \
                if (nt > 5) { sx += 256; ACC[5] += u[0]*sx[0] + u[1]*sx[1] + u[2]*sx[2] + u[3]*sx[3] + u[4]*sx[4] + u[5]*sx[5] + u[6]*sx[6] + u[7]*sx[7]; } \
            } \
        } while (0)
        DS_T4_ROW(0, a0); DS_T4_ROW(1, a1); DS_T4_ROW(2, a2); DS_T4_ROW(3, a3);
        #undef DS_T4_ROW
        __syncthreads();
    }
    #define DS_T4_OUT(KR, ACC) do { \
        int row = r0 + (KR); \
        if (row < rows) { \
            for (int t = 0; t < nt; t++) { \
                float s = ds_warp_sum(ACC[t]); \
                if (lane == 0) out[(size_t)(tb + t) * (size_t)rows + (size_t)row] = s; \
            } \
        } \
    } while (0)
    DS_T4_OUT(0, a0); DS_T4_OUT(1, a1); DS_T4_OUT(2, a2); DS_T4_OUT(3, a3);
    #undef DS_T4_OUT
}

static __device__ __forceinline__ void ds_fast_tile8_rows4_smem(
    int r_cta, int rows, int g_cols, int in_stride, int grp_in_off_mode, int o_lora,
    int tb, int nt, int qtype, const uint16_t * __restrict__ w_u16,
    const uint8_t * __restrict__ scales, const float * __restrict__ x, float * __restrict__ out,
    float *sh_x
) {
    if (nt <= 0) return;
    if (nt <= 6 && (g_cols & 255) == 0 && (!grp_in_off_mode || (o_lora & 15) == 0)) {
        int grp_off = grp_in_off_mode ? ((r_cta / o_lora) * g_cols) : 0;
        if (qtype == 101) { ds_tile4_qt<101>(r_cta, rows, g_cols, in_stride, grp_off, tb, nt, w_u16, scales, x, out, sh_x); return; }
        if (qtype == 30)  { ds_tile4_qt<30>(r_cta, rows, g_cols, in_stride, grp_off, tb, nt, w_u16, scales, x, out, sh_x); return; }
        if (qtype == 8)   { ds_tile4_qt<8>(r_cta, rows, g_cols, in_stride, grp_off, tb, nt, w_u16, scales, x, out, sh_x); return; }
    }
    int r0 = r_cta + (((int)threadIdx.x >> 5) << 2);
    ds_fast_tile8_rows2(r0,     rows, g_cols, in_stride, grp_in_off_mode, o_lora, tb, nt, qtype, w_u16, scales, x, out);
    ds_fast_tile8_rows2(r0 + 2, rows, g_cols, in_stride, grp_in_off_mode, o_lora, tb, nt, qtype, w_u16, scales, x, out);
}

static __device__ __noinline__ void ds_fast_moe_gu_fp4(
    int item, int n_dispatches, int dim, int inter, float clamp_limit,
    const int32_t * __restrict__ disp_tok, const float * __restrict__ disp_weight,
    const int32_t * __restrict__ disp_slot, const uint16_t * __restrict__ vram_w,
    const uint8_t * __restrict__ vram_scales, const uint16_t * __restrict__ miss_w,
    const uint8_t * __restrict__ miss_scales, int64_t expert_stride_bytes,
    int64_t expert_scale_stride, int64_t w3_byte_off, int64_t w3_scale_off,
    const float * __restrict__ x_in, float * __restrict__ act_out
) {
    int inter_groups = (inter + 7) >> 3;
    int disp = item / inter_groups;
    int ig = item % inter_groups;
    int tid = (int)threadIdx.x;
    int sg = tid >> 5;
    int lane = tid & 31;
    int r0 = ig * 8 + sg * 2;
    if (disp >= n_dispatches || r0 >= inter) return;
    int r1 = (r0 + 1 < inter) ? (r0 + 1) : r0;

    int slot = __ldg(&disp_slot[disp]);
    int rank = 0;
    for (int d2 = 0; d2 < disp; d2++) {
        if (__ldg(&disp_slot[d2]) == slot) rank++;
    }
    if ((rank % 3) != 0) return;

    int md0 = disp, md1 = -1, md2 = -1;
    int mt0 = __ldg(&disp_tok[disp]), mt1 = 0, mt2 = 0;
    for (int d2 = disp + 1; d2 < n_dispatches; d2++) {
        if (__ldg(&disp_slot[d2]) == slot) {
            if (md1 < 0) { md1 = d2; mt1 = __ldg(&disp_tok[d2]); }
            else { md2 = d2; mt2 = __ldg(&disp_tok[d2]); break; }
        }
    }

    bool use_vram = slot >= 0;
    int idx = use_vram ? slot : (-1 - slot);
    const uint8_t * __restrict__ wb = reinterpret_cast<const uint8_t *>(use_vram ? vram_w : miss_w);
    const uint8_t * __restrict__ sb = use_vram ? vram_scales : miss_scales;
    size_t rb = (size_t)(dim >> 1);
    size_t sb_row = (size_t)(dim >> 5);
    size_t e_bo = (size_t)idx * (size_t)expert_stride_bytes;
    size_t e_so = (size_t)idx * (size_t)expert_scale_stride;
    size_t g0_bo = e_bo + (size_t)r0 * rb, g1_bo = e_bo + (size_t)r1 * rb;
    size_t u0_bo = e_bo + (size_t)w3_byte_off + (size_t)r0 * rb, u1_bo = e_bo + (size_t)w3_byte_off + (size_t)r1 * rb;
    size_t gs0_b = e_so + (size_t)r0 * sb_row, gs1_b = e_so + (size_t)r1 * sb_row;
    size_t us0_b = e_so + (size_t)w3_scale_off + (size_t)r0 * sb_row, us1_b = e_so + (size_t)w3_scale_off + (size_t)r1 * sb_row;
    int nc32 = dim >> 5;
    float ag00 = 0.f, ag01 = 0.f, ag02 = 0.f, au00 = 0.f, au01 = 0.f, au02 = 0.f;
    float ag10 = 0.f, ag11 = 0.f, ag12 = 0.f, au10 = 0.f, au11 = 0.f, au12 = 0.f;

    for (int c32 = lane; c32 < nc32; c32 += 32) {
        int col0 = c32 << 5;
        float gsc0 = ds_fast_ue8m0(__ldg(&sb[gs0_b + (size_t)c32])), gsc1 = ds_fast_ue8m0(__ldg(&sb[gs1_b + (size_t)c32]));
        float usc0 = ds_fast_ue8m0(__ldg(&sb[us0_b + (size_t)c32])), usc1 = ds_fast_ue8m0(__ldg(&sb[us1_b + (size_t)c32]));
        uint4 gw0 = __ldg(reinterpret_cast<const uint4 *>(wb + g0_bo + (size_t)(col0 >> 1)));
        uint4 gw1 = __ldg(reinterpret_cast<const uint4 *>(wb + g1_bo + (size_t)(col0 >> 1)));
        uint4 uw0 = __ldg(reinterpret_cast<const uint4 *>(wb + u0_bo + (size_t)(col0 >> 1)));
        uint4 uw1 = __ldg(reinterpret_cast<const uint4 *>(wb + u1_bo + (size_t)(col0 >> 1)));
        uint32_t gws0[4] = {gw0.x, gw0.y, gw0.z, gw0.w}, gws1[4] = {gw1.x, gw1.y, gw1.z, gw1.w};
        uint32_t uws0[4] = {uw0.x, uw0.y, uw0.z, uw0.w}, uws1[4] = {uw1.x, uw1.y, uw1.z, uw1.w};
        #pragma unroll
        for (int sub = 0; sub < 4; sub++) {
            float gv0[8], uv0[8], gv1[8], uv1[8];
            ds_fp4x8_decode(gws0[sub], gsc0, gv0); ds_fp4x8_decode(uws0[sub], usc0, uv0);
            ds_fp4x8_decode(gws1[sub], gsc1, gv1); ds_fp4x8_decode(uws1[sub], usc1, uv1);
            int col = col0 + (sub << 3);
            const float *xb0 = x_in + (size_t)mt0 * (size_t)dim + (size_t)col;
            float4 xl = __ldg(reinterpret_cast<const float4 *>(xb0)), xh = __ldg(reinterpret_cast<const float4 *>(xb0 + 4));
            ag00 += gv0[0]*xl.x + gv0[1]*xl.y + gv0[2]*xl.z + gv0[3]*xl.w + gv0[4]*xh.x + gv0[5]*xh.y + gv0[6]*xh.z + gv0[7]*xh.w;
            au00 += uv0[0]*xl.x + uv0[1]*xl.y + uv0[2]*xl.z + uv0[3]*xl.w + uv0[4]*xh.x + uv0[5]*xh.y + uv0[6]*xh.z + uv0[7]*xh.w;
            ag10 += gv1[0]*xl.x + gv1[1]*xl.y + gv1[2]*xl.z + gv1[3]*xl.w + gv1[4]*xh.x + gv1[5]*xh.y + gv1[6]*xh.z + gv1[7]*xh.w;
            au10 += uv1[0]*xl.x + uv1[1]*xl.y + uv1[2]*xl.z + uv1[3]*xl.w + uv1[4]*xh.x + uv1[5]*xh.y + uv1[6]*xh.z + uv1[7]*xh.w;
            if (md1 >= 0) {
                const float *xb1 = x_in + (size_t)mt1 * (size_t)dim + (size_t)col;
                float4 xl1 = __ldg(reinterpret_cast<const float4 *>(xb1)), xh1 = __ldg(reinterpret_cast<const float4 *>(xb1 + 4));
                ag01 += gv0[0]*xl1.x + gv0[1]*xl1.y + gv0[2]*xl1.z + gv0[3]*xl1.w + gv0[4]*xh1.x + gv0[5]*xh1.y + gv0[6]*xh1.z + gv0[7]*xh1.w;
                au01 += uv0[0]*xl1.x + uv0[1]*xl1.y + uv0[2]*xl1.z + uv0[3]*xl1.w + uv0[4]*xh1.x + uv0[5]*xh1.y + uv0[6]*xh1.z + uv0[7]*xh1.w;
                ag11 += gv1[0]*xl1.x + gv1[1]*xl1.y + gv1[2]*xl1.z + gv1[3]*xl1.w + gv1[4]*xh1.x + gv1[5]*xh1.y + gv1[6]*xh1.z + gv1[7]*xh1.w;
                au11 += uv1[0]*xl1.x + uv1[1]*xl1.y + uv1[2]*xl1.z + uv1[3]*xl1.w + uv1[4]*xh1.x + uv1[5]*xh1.y + uv1[6]*xh1.z + uv1[7]*xh1.w;
            }
            if (md2 >= 0) {
                const float *xb2 = x_in + (size_t)mt2 * (size_t)dim + (size_t)col;
                float4 xl2 = __ldg(reinterpret_cast<const float4 *>(xb2)), xh2 = __ldg(reinterpret_cast<const float4 *>(xb2 + 4));
                ag02 += gv0[0]*xl2.x + gv0[1]*xl2.y + gv0[2]*xl2.z + gv0[3]*xl2.w + gv0[4]*xh2.x + gv0[5]*xh2.y + gv0[6]*xh2.z + gv0[7]*xh2.w;
                au02 += uv0[0]*xl2.x + uv0[1]*xl2.y + uv0[2]*xl2.z + uv0[3]*xl2.w + uv0[4]*xh2.x + uv0[5]*xh2.y + uv0[6]*xh2.z + uv0[7]*xh2.w;
                ag12 += gv1[0]*xl2.x + gv1[1]*xl2.y + gv1[2]*xl2.z + gv1[3]*xl2.w + gv1[4]*xh2.x + gv1[5]*xh2.y + gv1[6]*xh2.z + gv1[7]*xh2.w;
                au12 += uv1[0]*xl2.x + uv1[1]*xl2.y + uv1[2]*xl2.z + uv1[3]*xl2.w + uv1[4]*xh2.x + uv1[5]*xh2.y + uv1[6]*xh2.z + uv1[7]*xh2.w;
            }
        }
    }
    auto write_gu = [&](float g_acc, float u_acc, int d_id, int r) {
        float g = ds_warp_sum(g_acc);
        float u = ds_warp_sum(u_acc);
        if (lane == 0) {
            if (clamp_limit > 0.0f) {
                if (g > clamp_limit) g = clamp_limit;
                if (u > clamp_limit) u = clamp_limit;
                else if (u < -clamp_limit) u = -clamp_limit;
            }
            float sig = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
            act_out[(size_t)d_id * (size_t)inter + (size_t)r] = (g * sig * u) * __ldg(&disp_weight[d_id]);
        }
    };
    write_gu(ag00, au00, md0, r0);
    if (r0 + 1 < inter) write_gu(ag10, au10, md0, r0 + 1);
    if (md1 >= 0) {
        write_gu(ag01, au01, md1, r0);
        if (r0 + 1 < inter) write_gu(ag11, au11, md1, r0 + 1);
    }
    if (md2 >= 0) {
        write_gu(ag02, au02, md2, r0);
        if (r0 + 1 < inter) write_gu(ag12, au12, md2, r0 + 1);
    }
}
static __device__ __noinline__ void ds_fast_moe_dn_fp4(
    int item, int n_dispatches, int dim, int inter,
    const int32_t * __restrict__ disp_slot, const uint16_t * __restrict__ vram_w,
    const uint8_t * __restrict__ vram_scales, const uint16_t * __restrict__ miss_w,
    const uint8_t * __restrict__ miss_scales, int64_t expert_stride_bytes,
    int64_t expert_scale_stride, int64_t w2_byte_off, int64_t w2_scale_off,
    const float * __restrict__ act_in, float * __restrict__ part_out
) {
    int dim_groups = (dim + 15) >> 4;
    int disp = item / dim_groups;
    int dg = item % dim_groups;
    int tid = (int)threadIdx.x;
    int sg = tid >> 5;
    int lane = tid & 31;
    int r0 = dg * 16 + sg * 4;
    if (disp >= n_dispatches || r0 >= dim) return;
    int r1 = (r0 + 1 < dim) ? (r0 + 1) : r0;
    int r2 = (r0 + 2 < dim) ? (r0 + 2) : r0;
    int r3 = (r0 + 3 < dim) ? (r0 + 3) : r0;

    int slot = __ldg(&disp_slot[disp]);
    int rank = 0;
    for (int d2 = 0; d2 < disp; d2++) {
        if (__ldg(&disp_slot[d2]) == slot) rank++;
    }
    if ((rank % 3) != 0) return;

    int md0 = disp, md1 = -1, md2 = -1;
    for (int d2 = disp + 1; d2 < n_dispatches; d2++) {
        if (__ldg(&disp_slot[d2]) == slot) {
            if (md1 < 0) md1 = d2;
            else { md2 = d2; break; }
        }
    }

    bool use_vram = slot >= 0;
    int idx = use_vram ? slot : (-1 - slot);
    const uint8_t * __restrict__ wb = reinterpret_cast<const uint8_t *>(use_vram ? vram_w : miss_w);
    const uint8_t * __restrict__ sb = use_vram ? vram_scales : miss_scales;
    size_t rb = (size_t)(inter >> 1);
    size_t sb_row = (size_t)(inter >> 5);
    size_t e_bo = (size_t)idx * (size_t)expert_stride_bytes + (size_t)w2_byte_off;
    size_t e_so = (size_t)idx * (size_t)expert_scale_stride + (size_t)w2_scale_off;
    size_t d0_bo = e_bo + (size_t)r0 * rb, d1_bo = e_bo + (size_t)r1 * rb;
    size_t d2_bo = e_bo + (size_t)r2 * rb, d3_bo = e_bo + (size_t)r3 * rb;
    size_t s0_b = e_so + (size_t)r0 * sb_row, s1_b = e_so + (size_t)r1 * sb_row;
    size_t s2_b = e_so + (size_t)r2 * sb_row, s3_b = e_so + (size_t)r3 * sb_row;
    int nc16 = inter >> 4;
    float a00 = 0.f, a01 = 0.f, a02 = 0.f, a10 = 0.f, a11 = 0.f, a12 = 0.f;
    float a20 = 0.f, a21 = 0.f, a22 = 0.f, a30 = 0.f, a31 = 0.f, a32 = 0.f;

    for (int c16 = lane; c16 < nc16; c16 += 32) {
        int col0 = c16 << 4;
        size_t cs = (size_t)(c16 >> 1);
        float sc0 = ds_fast_ue8m0(__ldg(&sb[s0_b + cs])), sc1 = ds_fast_ue8m0(__ldg(&sb[s1_b + cs]));
        float sc2 = ds_fast_ue8m0(__ldg(&sb[s2_b + cs])), sc3 = ds_fast_ue8m0(__ldg(&sb[s3_b + cs]));
        uint2 dw0 = __ldg(reinterpret_cast<const uint2 *>(wb + d0_bo + (size_t)(col0 >> 1)));
        uint2 dw1 = __ldg(reinterpret_cast<const uint2 *>(wb + d1_bo + (size_t)(col0 >> 1)));
        uint2 dw2 = __ldg(reinterpret_cast<const uint2 *>(wb + d2_bo + (size_t)(col0 >> 1)));
        uint2 dw3 = __ldg(reinterpret_cast<const uint2 *>(wb + d3_bo + (size_t)(col0 >> 1)));
        uint32_t w0s[2] = {dw0.x, dw0.y}, w1s[2] = {dw1.x, dw1.y}, w2s[2] = {dw2.x, dw2.y}, w3s[2] = {dw3.x, dw3.y};
        #pragma unroll
        for (int sub = 0; sub < 2; sub++) {
            float v0[8], v1[8], v2[8], v3[8];
            ds_fp4x8_decode(w0s[sub], sc0, v0); ds_fp4x8_decode(w1s[sub], sc1, v1);
            ds_fp4x8_decode(w2s[sub], sc2, v2); ds_fp4x8_decode(w3s[sub], sc3, v3);
            int col = col0 + (sub << 3);
            const float *ab0 = act_in + (size_t)md0 * (size_t)inter + (size_t)col;
            float4 xl = __ldg(reinterpret_cast<const float4 *>(ab0)), xh = __ldg(reinterpret_cast<const float4 *>(ab0 + 4));
            a00 += v0[0]*xl.x + v0[1]*xl.y + v0[2]*xl.z + v0[3]*xl.w + v0[4]*xh.x + v0[5]*xh.y + v0[6]*xh.z + v0[7]*xh.w;
            a10 += v1[0]*xl.x + v1[1]*xl.y + v1[2]*xl.z + v1[3]*xl.w + v1[4]*xh.x + v1[5]*xh.y + v1[6]*xh.z + v1[7]*xh.w;
            a20 += v2[0]*xl.x + v2[1]*xl.y + v2[2]*xl.z + v2[3]*xl.w + v2[4]*xh.x + v2[5]*xh.y + v2[6]*xh.z + v2[7]*xh.w;
            a30 += v3[0]*xl.x + v3[1]*xl.y + v3[2]*xl.z + v3[3]*xl.w + v3[4]*xh.x + v3[5]*xh.y + v3[6]*xh.z + v3[7]*xh.w;
            if (md1 >= 0) {
                const float *ab1 = act_in + (size_t)md1 * (size_t)inter + (size_t)col;
                float4 xl1 = __ldg(reinterpret_cast<const float4 *>(ab1)), xh1 = __ldg(reinterpret_cast<const float4 *>(ab1 + 4));
                a01 += v0[0]*xl1.x + v0[1]*xl1.y + v0[2]*xl1.z + v0[3]*xl1.w + v0[4]*xh1.x + v0[5]*xh1.y + v0[6]*xh1.z + v0[7]*xh1.w;
                a11 += v1[0]*xl1.x + v1[1]*xl1.y + v1[2]*xl1.z + v1[3]*xl1.w + v1[4]*xh1.x + v1[5]*xh1.y + v1[6]*xh1.z + v1[7]*xh1.w;
                a21 += v2[0]*xl1.x + v2[1]*xl1.y + v2[2]*xl1.z + v2[3]*xl1.w + v2[4]*xh1.x + v2[5]*xh1.y + v2[6]*xh1.z + v2[7]*xh1.w;
                a31 += v3[0]*xl1.x + v3[1]*xl1.y + v3[2]*xl1.z + v3[3]*xl1.w + v3[4]*xh1.x + v3[5]*xh1.y + v3[6]*xh1.z + v3[7]*xh1.w;
            }
            if (md2 >= 0) {
                const float *ab2 = act_in + (size_t)md2 * (size_t)inter + (size_t)col;
                float4 xl2 = __ldg(reinterpret_cast<const float4 *>(ab2)), xh2 = __ldg(reinterpret_cast<const float4 *>(ab2 + 4));
                a02 += v0[0]*xl2.x + v0[1]*xl2.y + v0[2]*xl2.z + v0[3]*xl2.w + v0[4]*xh2.x + v0[5]*xh2.y + v0[6]*xh2.z + v0[7]*xh2.w;
                a12 += v1[0]*xl2.x + v1[1]*xl2.y + v1[2]*xl2.z + v1[3]*xl2.w + v1[4]*xh2.x + v1[5]*xh2.y + v1[6]*xh2.z + v1[7]*xh2.w;
                a22 += v2[0]*xl2.x + v2[1]*xl2.y + v2[2]*xl2.z + v2[3]*xl2.w + v2[4]*xh2.x + v2[5]*xh2.y + v2[6]*xh2.z + v2[7]*xh2.w;
                a32 += v3[0]*xl2.x + v3[1]*xl2.y + v3[2]*xl2.z + v3[3]*xl2.w + v3[4]*xh2.x + v3[5]*xh2.y + v3[6]*xh2.z + v3[7]*xh2.w;
            }
        }
    }
    auto write_dn = [&](float v0, float v1, float v2, float v3, int d_id) {
        float s0 = ds_warp_sum(v0), s1 = ds_warp_sum(v1), s2 = ds_warp_sum(v2), s3 = ds_warp_sum(v3);
        if (lane == 0) {
            size_t base = (size_t)d_id * (size_t)dim;
            part_out[base + (size_t)r0] = s0;
            if (r0 + 1 < dim) part_out[base + (size_t)(r0 + 1)] = s1;
            if (r0 + 2 < dim) part_out[base + (size_t)(r0 + 2)] = s2;
            if (r0 + 3 < dim) part_out[base + (size_t)(r0 + 3)] = s3;
        }
    };
    write_dn(a00, a10, a20, a30, md0);
    if (md1 >= 0) write_dn(a01, a11, a21, a31, md1);
    if (md2 >= 0) write_dn(a02, a12, a22, a32, md2);
}

static __device__ __forceinline__ float ds_iq_decode8(
    int qtype, const uint8_t * __restrict__ wb, size_t b, int sub32,
    const uint32_t * __restrict__ grids, float u[8]
) {
    int ib32 = sub32 >> 2, l = sub32 & 3;
    uint16_t dh = __ldg(reinterpret_cast<const uint16_t *>(wb + b));
    float d = __half2float(*reinterpret_cast<const __half *>(&dh));
    float db;
    uint32_t signs, lo, hi;
    if (qtype == 22) {
        uint32_t sc_b = __ldg(&wb[b + 74u + (size_t)ib32]);
        uint32_t sn = (l < 2) ? (sc_b & 15u) : (sc_b >> 4);
        db = d * (0.5f + (float)sn) * 0.25f;
        uint32_t qs_b = __ldg(&wb[b + 2u + (size_t)sub32]);
        signs = __ldg(&wb[b + 34u + (size_t)sub32]);
        uint32_t qh_b = __ldg(&wb[b + 66u + (size_t)ib32]);
        int gidx = (int)(qs_b | ((qh_b << (8 - 2 * l)) & 0x300u));
        uint2 glh = __ldg(reinterpret_cast<const uint2 *>(&grids[1536 + gidx * 2]));
        lo = glh.x; hi = glh.y;
    } else {
        uint32_t sc_b = __ldg(&wb[b + 106u + (size_t)(ib32 >> 1)]);
        uint32_t sn = (ib32 & 1) ? (sc_b >> 4) : (sc_b & 15u);
        db = d * (float)(1 + 2 * (int)sn);
        uint32_t qhb = __ldg(&wb[b + 66u + (size_t)ib32]);
        uint16_t qs16 = __ldg(reinterpret_cast<const uint16_t *>(wb + b + 2u + (size_t)(sub32 * 2)));
        uint32_t qs0 = qs16 & 255u, qs1 = qs16 >> 8;
        int idx0 = (int)(qs0 | ((qhb << (8 - 2 * l)) & 256u));
        int idx1 = (int)(qs1 | ((qhb << (7 - 2 * l)) & 256u));
        signs = __ldg(&wb[b + 74u + (size_t)sub32]);
        lo = __ldg(&grids[3840 + idx0]);
        hi = __ldg(&grids[3840 + idx1]);
    }
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        float vl = (float)((lo >> (8 * m)) & 255u);
        u[m] = (signs & (1u << m)) ? -vl : vl;
        float vh = (float)((hi >> (8 * m)) & 255u);
        u[4 + m] = (signs & (16u << m)) ? -vh : vh;
    }
    return db;
}

static __device__ __forceinline__ void ds_fast_moe_gu_iq(
    int item, int n_dispatches, int dim, int inter, int qtype, float clamp_limit,
    const int32_t * __restrict__ disp_tok, const float * __restrict__ disp_weight,
    const int32_t * __restrict__ disp_slot, const uint16_t * __restrict__ vram_w,
    const uint16_t * __restrict__ miss_w, const uint32_t * __restrict__ grids,
    int64_t expert_stride_bytes, int64_t w3_byte_off,
    const float * __restrict__ x_in, float * __restrict__ act_out
) {
    int inter_groups = (inter + 7) >> 3;
    int disp = item / inter_groups, ig = item % inter_groups;
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int r0 = ig * 8 + sg * 2;
    if (disp >= n_dispatches || r0 >= inter) return;
    int r1 = (r0 + 1 < inter) ? (r0 + 1) : r0;
    int slot = __ldg(&disp_slot[disp]), rank = 0;
    for (int d2 = 0; d2 < disp; d2++) if (__ldg(&disp_slot[d2]) == slot) rank++;
    if ((rank % 3) != 0) return;
    int md0 = disp, md1 = -1, md2 = -1;
    int mt0 = __ldg(&disp_tok[disp]), mt1 = -1, mt2 = -1;
    for (int d2 = disp + 1; d2 < n_dispatches; d2++) {
        if (__ldg(&disp_slot[d2]) == slot) {
            if (md1 < 0) { md1 = d2; mt1 = __ldg(&disp_tok[d2]); }
            else { md2 = d2; mt2 = __ldg(&disp_tok[d2]); break; }
        }
    }
    int idx = (slot >= 0) ? slot : (-1 - slot);
    int is_c2 = (slot < 0 && (qtype & 256) != 0) ? 1 : 0;
    int eff_qt = is_c2 ? 22 : (qtype & 255);
    const uint8_t * __restrict__ wb = reinterpret_cast<const uint8_t *>((slot >= 0) ? vram_w : miss_w);
    size_t blk_b = (eff_qt == 22) ? 82u : 110u;
    int n_sblk = dim >> 8;
    size_t rb = (size_t)n_sblk * blk_b;
    size_t stride_b = is_c2 ? (((size_t)expert_stride_bytes / 110u) * 82u) : (size_t)expert_stride_bytes;
    size_t w3_bo = is_c2 ? (((size_t)w3_byte_off / 110u) * 82u) : (size_t)w3_byte_off;
    size_t e_bo = (size_t)idx * stride_b;
    size_t g0_bo = e_bo + (size_t)r0 * rb, g1_bo = e_bo + (size_t)r1 * rb;
    size_t u0_bo = e_bo + w3_bo + (size_t)r0 * rb, u1_bo = e_bo + w3_bo + (size_t)r1 * rb;
    float ag00 = 0.f, ag01 = 0.f, ag02 = 0.f, au00 = 0.f, au01 = 0.f, au02 = 0.f;
    float ag10 = 0.f, ag11 = 0.f, ag12 = 0.f, au10 = 0.f, au11 = 0.f, au12 = 0.f;
    for (int sbk = 0; sbk < n_sblk; sbk++) {
        size_t bo = (size_t)sbk * blk_b;
        float gv0[8], uv0[8], gv1[8], uv1[8];
        float gd0 = ds_iq_decode8(eff_qt, wb, g0_bo + bo, lane, grids, gv0);
        float ud0 = ds_iq_decode8(eff_qt, wb, u0_bo + bo, lane, grids, uv0);
        float gd1 = ds_iq_decode8(eff_qt, wb, g1_bo + bo, lane, grids, gv1);
        float ud1 = ds_iq_decode8(eff_qt, wb, u1_bo + bo, lane, grids, uv1);
        int col = sbk * 256 + lane * 8;
        auto acc_tok = [&](int mt, float &ag0, float &au0, float &ag1, float &au1) {
            const float *xp = x_in + (size_t)mt * (size_t)dim + (size_t)col;
            float4 xl = __ldg(reinterpret_cast<const float4 *>(xp)), xh = __ldg(reinterpret_cast<const float4 *>(xp + 4));
            ag0 += gd0 * (gv0[0]*xl.x + gv0[1]*xl.y + gv0[2]*xl.z + gv0[3]*xl.w + gv0[4]*xh.x + gv0[5]*xh.y + gv0[6]*xh.z + gv0[7]*xh.w);
            au0 += ud0 * (uv0[0]*xl.x + uv0[1]*xl.y + uv0[2]*xl.z + uv0[3]*xl.w + uv0[4]*xh.x + uv0[5]*xh.y + uv0[6]*xh.z + uv0[7]*xh.w);
            ag1 += gd1 * (gv1[0]*xl.x + gv1[1]*xl.y + gv1[2]*xl.z + gv1[3]*xl.w + gv1[4]*xh.x + gv1[5]*xh.y + gv1[6]*xh.z + gv1[7]*xh.w);
            au1 += ud1 * (uv1[0]*xl.x + uv1[1]*xl.y + uv1[2]*xl.z + uv1[3]*xl.w + uv1[4]*xh.x + uv1[5]*xh.y + uv1[6]*xh.z + uv1[7]*xh.w);
        };
        acc_tok(mt0, ag00, au00, ag10, au10);
        if (md1 >= 0) acc_tok(mt1, ag01, au01, ag11, au11);
        if (md2 >= 0) acc_tok(mt2, ag02, au02, ag12, au12);
    }
    auto write_gu = [&](float g_acc, float u_acc, int d_id, int r) {
        float g = ds_warp_sum(g_acc), u = ds_warp_sum(u_acc);
        if (lane == 0) {
            if (clamp_limit > 0.0f) {
                if (g > clamp_limit) g = clamp_limit;
                if (u > clamp_limit) u = clamp_limit; else if (u < -clamp_limit) u = -clamp_limit;
            }
            float sig = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
            act_out[(size_t)d_id * (size_t)inter + (size_t)r] = (g * sig * u) * __ldg(&disp_weight[d_id]);
        }
    };
    write_gu(ag00, au00, md0, r0); if (r0 + 1 < inter) write_gu(ag10, au10, md0, r0 + 1);
    if (md1 >= 0) { write_gu(ag01, au01, md1, r0); if (r0 + 1 < inter) write_gu(ag11, au11, md1, r0 + 1); }
    if (md2 >= 0) { write_gu(ag02, au02, md2, r0); if (r0 + 1 < inter) write_gu(ag12, au12, md2, r0 + 1); }
}

static __device__ __forceinline__ void ds_fast_moe_dn_iq(
    int item, int n_dispatches, int dim, int inter, int qtype,
    const int32_t * __restrict__ disp_slot, const uint16_t * __restrict__ vram_w,
    const uint16_t * __restrict__ miss_w, const uint32_t * __restrict__ grids,
    int64_t expert_stride_bytes, int64_t w2_byte_off,
    const float * __restrict__ act_in, float * __restrict__ part_out
) {
    int dim_groups = (dim + 15) >> 4;
    int disp = item / dim_groups, dg = item % dim_groups;
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int r0 = dg * 16 + sg * 4;
    if (disp >= n_dispatches || r0 >= dim) return;
    int r1 = (r0 + 1 < dim) ? (r0 + 1) : r0;
    int r2 = (r0 + 2 < dim) ? (r0 + 2) : r0;
    int r3 = (r0 + 3 < dim) ? (r0 + 3) : r0;
    int slot = __ldg(&disp_slot[disp]), rank = 0;
    for (int d2 = 0; d2 < disp; d2++) if (__ldg(&disp_slot[d2]) == slot) rank++;
    if ((rank % 3) != 0) return;
    int md0 = disp, md1 = -1, md2 = -1;
    for (int d2 = disp + 1; d2 < n_dispatches; d2++) {
        if (__ldg(&disp_slot[d2]) == slot) {
            if (md1 < 0) md1 = d2; else { md2 = d2; break; }
        }
    }
    int idx = (slot >= 0) ? slot : (-1 - slot);
    int is_c2 = (slot < 0 && (qtype & 256) != 0) ? 1 : 0;
    int eff_qt = is_c2 ? 22 : (qtype & 255);
    const uint8_t * __restrict__ wb = reinterpret_cast<const uint8_t *>((slot >= 0) ? vram_w : miss_w);
    size_t blk_b = (eff_qt == 22) ? 82u : 110u;
    int n_sblk = inter >> 8;
    size_t rb = (size_t)n_sblk * blk_b;
    size_t stride_b = is_c2 ? (((size_t)expert_stride_bytes / 110u) * 82u) : (size_t)expert_stride_bytes;
    size_t w2_bo = is_c2 ? (((size_t)w2_byte_off / 110u) * 82u) : (size_t)w2_byte_off;
    size_t e_bo = (size_t)idx * stride_b + w2_bo;
    size_t d0_bo = e_bo + (size_t)r0 * rb, d1_bo = e_bo + (size_t)r1 * rb;
    size_t d2_bo = e_bo + (size_t)r2 * rb, d3_bo = e_bo + (size_t)r3 * rb;
    float a00 = 0.f, a01 = 0.f, a02 = 0.f, a10 = 0.f, a11 = 0.f, a12 = 0.f;
    float a20 = 0.f, a21 = 0.f, a22 = 0.f, a30 = 0.f, a31 = 0.f, a32 = 0.f;
    for (int sbk = 0; sbk < n_sblk; sbk++) {
        size_t bo = (size_t)sbk * blk_b;
        float v0[8], v1[8], v2[8], v3[8];
        float db0 = ds_iq_decode8(eff_qt, wb, d0_bo + bo, lane, grids, v0);
        float db1 = ds_iq_decode8(eff_qt, wb, d1_bo + bo, lane, grids, v1);
        float db2 = ds_iq_decode8(eff_qt, wb, d2_bo + bo, lane, grids, v2);
        float db3 = ds_iq_decode8(eff_qt, wb, d3_bo + bo, lane, grids, v3);
        int col = sbk * 256 + lane * 8;
        auto acc_dn = [&](int md, float &x0, float &x1, float &x2, float &x3) {
            const float *ap = act_in + (size_t)md * (size_t)inter + (size_t)col;
            float4 xl = __ldg(reinterpret_cast<const float4 *>(ap)), xh = __ldg(reinterpret_cast<const float4 *>(ap + 4));
            x0 += db0 * (v0[0]*xl.x + v0[1]*xl.y + v0[2]*xl.z + v0[3]*xl.w + v0[4]*xh.x + v0[5]*xh.y + v0[6]*xh.z + v0[7]*xh.w);
            x1 += db1 * (v1[0]*xl.x + v1[1]*xl.y + v1[2]*xl.z + v1[3]*xl.w + v1[4]*xh.x + v1[5]*xh.y + v1[6]*xh.z + v1[7]*xh.w);
            x2 += db2 * (v2[0]*xl.x + v2[1]*xl.y + v2[2]*xl.z + v2[3]*xl.w + v2[4]*xh.x + v2[5]*xh.y + v2[6]*xh.z + v2[7]*xh.w);
            x3 += db3 * (v3[0]*xl.x + v3[1]*xl.y + v3[2]*xl.z + v3[3]*xl.w + v3[4]*xh.x + v3[5]*xh.y + v3[6]*xh.z + v3[7]*xh.w);
        };
        acc_dn(md0, a00, a10, a20, a30);
        if (md1 >= 0) acc_dn(md1, a01, a11, a21, a31);
        if (md2 >= 0) acc_dn(md2, a02, a12, a22, a32);
    }
    auto write_dn = [&](float w0, float w1, float w2, float w3, int d_id) {
        float s0 = ds_warp_sum(w0), s1 = ds_warp_sum(w1), s2 = ds_warp_sum(w2), s3 = ds_warp_sum(w3);
        if (lane == 0) {
            size_t base = (size_t)d_id * (size_t)dim;
            part_out[base + (size_t)r0] = s0;
            if (r0 + 1 < dim) part_out[base + (size_t)(r0 + 1)] = s1;
            if (r0 + 2 < dim) part_out[base + (size_t)(r0 + 2)] = s2;
            if (r0 + 3 < dim) part_out[base + (size_t)(r0 + 3)] = s3;
        }
    };
    write_dn(a00, a10, a20, a30, md0);
    if (md1 >= 0) write_dn(a01, a11, a21, a31, md1);
    if (md2 >= 0) write_dn(a02, a12, a22, a32, md2);
}

static __device__ __forceinline__ void ds_fast_hc_apply(
    int item, int dim, const float * __restrict__ x_hc, const float * __restrict__ carry,
    const float * __restrict__ hc_scale, const float * __restrict__ hc_base,
    float * __restrict__ sub_out, float * __restrict__ mix_out, float *sh_aff
) {
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31, n4 = 4 * dim;
    if (tid < 24) {
        float inv = rsqrtf(sh_aff[24] / (float)n4 + 1e-20f);
        int grp = (tid < 4) ? 0 : ((tid < 8) ? 1 : 2);
        sh_aff[tid] = sh_aff[tid] * inv * hc_scale[grp] + hc_base[tid];
    }
    __syncthreads();

    if (sg == 0) {
        size_t mb = (size_t)item * 24u;
        if (lane < 4) {
            float a = sh_aff[lane], b = sh_aff[4 + lane];
            float sa = (a >= 0.f) ? (1.f / (1.f + expf(-a))) : (expf(a) / (1.f + expf(a)));
            float sb = (b >= 0.f) ? (1.f / (1.f + expf(-b))) : (expf(b) / (1.f + expf(b)));
            mix_out[mb + (size_t)lane] = sa + 1e-6f;
            mix_out[mb + 4u + (size_t)lane] = 2.0f * sb;
        }
        int r = lane & 3;
        float v0 = sh_aff[8 + 4*r], v1 = sh_aff[9 + 4*r], v2 = sh_aff[10 + 4*r], v3 = sh_aff[11 + 4*r];
        float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        float e0 = expf(v0 - mx), e1 = expf(v1 - mx), e2 = expf(v2 - mx), e3 = expf(v3 - mx);
        float inv_d = 1.0f / (e0 + e1 + e2 + e3);
        float c0 = e0 * inv_d + 1e-6f, c1 = e1 * inv_d + 1e-6f;
        float c2 = e2 * inv_d + 1e-6f, c3 = e3 * inv_d + 1e-6f;
        #define DS_HC_COL_NORM() do { \
            float s0 = c0 + __shfl_xor_sync(0xffffffffu, c0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2); \
            float s1 = c1 + __shfl_xor_sync(0xffffffffu, c1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2); \
            float s2 = c2 + __shfl_xor_sync(0xffffffffu, c2, 1); s2 += __shfl_xor_sync(0xffffffffu, s2, 2); \
            float s3 = c3 + __shfl_xor_sync(0xffffffffu, c3, 1); s3 += __shfl_xor_sync(0xffffffffu, s3, 2); \
            c0 /= (s0 + 1e-6f); c1 /= (s1 + 1e-6f); c2 /= (s2 + 1e-6f); c3 /= (s3 + 1e-6f); \
        } while (0)
        DS_HC_COL_NORM();
        for (int it = 1; it < 20; it++) {
            float rs = c0 + c1 + c2 + c3 + 1e-6f;
            c0 /= rs; c1 /= rs; c2 /= rs; c3 /= rs;
            DS_HC_COL_NORM();
        }
        #undef DS_HC_COL_NORM
        if (lane < 4) {
            mix_out[mb + 8u + (size_t)(4*r + 0)] = c0;
            mix_out[mb + 8u + (size_t)(4*r + 1)] = c1;
            mix_out[mb + 8u + (size_t)(4*r + 2)] = c2;
            mix_out[mb + 8u + (size_t)(4*r + 3)] = c3;
        }
    }

    float p0 = carry[item * 4], p1 = carry[item * 4 + 1], p2 = carry[item * 4 + 2], p3 = carry[item * 4 + 3];
    const float * __restrict__ xb = x_hc + (size_t)item * (size_t)n4;
    float * __restrict__ so = sub_out + (size_t)item * (size_t)dim;
    for (int j = tid; j < dim; j += 256) {
        so[j] = p0 * xb[j] + p1 * xb[dim + j] + p2 * xb[2 * dim + j] + p3 * xb[3 * dim + j];
    }
}

static __device__ __forceinline__ void ds_fast_hc_prepare(
    int item, int dim, const float * __restrict__ x_hc, const float * __restrict__ carry,
    const float * __restrict__ hc_fn, const float * __restrict__ hc_scale,
    const float * __restrict__ hc_base, float * __restrict__ sub_out,
    float * __restrict__ mix_out, float *sh_aff
) {
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31, n4 = 4 * dim;
    const float4 * __restrict__ xv4 = reinterpret_cast<const float4 *>(x_hc + (size_t)item * (size_t)n4);
    const float4 * __restrict__ f0 = reinterpret_cast<const float4 *>(hc_fn + (size_t)(sg + 0) * (size_t)n4);
    const float4 * __restrict__ f1 = reinterpret_cast<const float4 *>(hc_fn + (size_t)(sg + 8) * (size_t)n4);
    const float4 * __restrict__ f2 = reinterpret_cast<const float4 *>(hc_fn + (size_t)(sg + 16) * (size_t)n4);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, sq = 0.0f;
    for (int v = lane; v < dim; v += 32) {
        float4 x4 = __ldg(&xv4[v]);
        float4 g0 = __ldg(&f0[v]), g1 = __ldg(&f1[v]), g2 = __ldg(&f2[v]);
        a0 += g0.x*x4.x + g0.y*x4.y + g0.z*x4.z + g0.w*x4.w;
        a1 += g1.x*x4.x + g1.y*x4.y + g1.z*x4.z + g1.w*x4.w;
        a2 += g2.x*x4.x + g2.y*x4.y + g2.z*x4.z + g2.w*x4.w;
        if (sg == 0) sq += x4.x*x4.x + x4.y*x4.y + x4.z*x4.z + x4.w*x4.w;
    }
    a0 = ds_warp_sum(a0); a1 = ds_warp_sum(a1); a2 = ds_warp_sum(a2);
    if (sg == 0) sq = ds_warp_sum(sq);
    if (lane == 0) {
        sh_aff[sg] = a0; sh_aff[sg + 8] = a1; sh_aff[sg + 16] = a2;
        if (sg == 0) sh_aff[24] = sq;
    }
    __syncthreads();
    ds_fast_hc_apply(item, dim, x_hc, carry, hc_scale, hc_base, sub_out, mix_out, sh_aff);
}

static __device__ __forceinline__ void ds_fast_rmsnorm_bf16(
    int item, int dim, const float * __restrict__ x, const uint16_t * __restrict__ norm_w,
    float * __restrict__ out, float *sh_w
) {
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    size_t base = (size_t)item * (size_t)dim;
    float s = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        float xb = ds_fast_bf16_round_f32(__ldg(&x[base + (size_t)j]));
        s += xb * xb;
    }
    s = ds_warp_sum(s);
    if (lane == 0) sh_w[sg] = s;
    __syncthreads();
    float tot = (lane < 8) ? sh_w[lane] : 0.0f;
    tot = __shfl_sync(0xffffffffu, ds_warp_sum(tot), 0);
    float inv = rsqrtf(tot / (float)dim + 1e-20f);
    for (int j = tid; j < dim; j += 256) {
        float xb = ds_fast_bf16_round_f32(__ldg(&x[base + (size_t)j]));
        float wv = ds_fast_bf16_to_f32(__ldg(&norm_w[j]));
        out[base + (size_t)j] = ds_fast_bf16_round_f32((xb * inv) * wv);
    }
}

static __device__ __forceinline__ void ds_fast_quantize_act_fp8(
    int item, int total_blocks, const float * __restrict__ x, float * __restrict__ out_q
) {
    if (item >= total_blocks) return;
    int lane = (int)threadIdx.x & 31;
    size_t idx = (size_t)item * 32u + (size_t)lane;
    float v = __ldg(&x[idx]);
    float mx = ds_warp_max(fmaxf(fabsf(v), 0.0001f));
    uint32_t sc_code = coax_p_dsk_choose_ue8m0_fp8(mx);
    float sc_val = ds_fast_ue8m0(sc_code);
    uint32_t code = coax_p_dsk_fp8_round(v / sc_val);
    out_q[idx] = coax_p_dsk_fp8_unit(code) * sc_val;
}

static __device__ __forceinline__ void ds_fast_router_v41(
    int item, int n_tok, int n_experts, int top_k, float route_scale,
    const float * __restrict__ logits, const float * __restrict__ bias,
    int32_t * __restrict__ ids_out, float * __restrict__ weights_out,
    float *sh_raw, float *sh_rank
) {
    if (item >= n_tok) return;
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    size_t lb = (size_t)item * (size_t)n_experts;
    for (int k = 0; k < 2; k++) {
        int e = k * 256 + tid;
        float rw = 0.0f, rk = -1e38f;
        if (e < n_experts) {
            float xv = __ldg(&logits[lb + (size_t)e]);
            float sp;
            if (xv > 20.0f) sp = xv;
            else {
                float y = expf(xv), u = 1.0f + y;
                sp = (u == 1.0f) ? y : (logf(u) * (y / (u - 1.0f)));
            }
            rw = sqrtf(sp);
            rk = rw + __ldg(&bias[e]);
        }
        sh_raw[e] = rw;
        sh_rank[e] = rk;
    }
    __syncthreads();
    if (sg == 0) {
        size_t ob = (size_t)item * (size_t)top_k;
        float den = 0.0f;
        for (int slot = 0; slot < top_k; slot++) {
            float brk = -1e38f;
            int be = 0x7fffffff;
            for (int e = lane; e < n_experts; e += 32) {
                float rk = sh_rank[e];
                if (rk > brk || (rk == brk && e < be)) { brk = rk; be = e; }
            }
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) {
                float ork = __shfl_xor_sync(0xffffffffu, brk, d);
                int oe = __shfl_xor_sync(0xffffffffu, be, d);
                if (ork > brk || (ork == brk && oe < be)) { brk = ork; be = oe; }
            }
            if (lane == 0) {
                sh_rank[be] = -1e38f;
                ids_out[ob + (size_t)slot] = (int32_t)be;
                den += sh_raw[be];
            }
            __syncwarp();
        }
        den = (top_k > 1) ? (den + 1e-20f) : 1.0f;
        den = __shfl_sync(0xffffffffu, den, 0);
        if (lane < top_k) {
            int eid = (int)ids_out[ob + (size_t)lane];
            weights_out[ob + (size_t)lane] = (sh_raw[eid] / den) * route_scale;
        }
    }
}

static __device__ __forceinline__ void ds_fast_rope_kv_stage(
    int coax_item, int coax_items, int n_tok, int pos_base, int q_heads, int head_dim, int rope_dim,
    const float * __restrict__ rope_win_cs, const float * __restrict__ q_in,
    const float * __restrict__ kv_in, uint16_t * __restrict__ q_rot_bf16,
    uint8_t * __restrict__ stage_data, uint8_t * __restrict__ stage_scales,
    const int32_t * __restrict__ step_pos_buf, uint16_t *sh_kv
) {
    int n_chunks = (n_tok > 0 && coax_items > n_tok) ? (coax_items / n_tok) : 1;
    int item = coax_item / n_chunks, chunk = coax_item % n_chunks;
    if (item >= n_tok) return;
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int pos = ((pos_base >= 0) ? pos_base : (int)__ldg(&step_pos_buf[-1 - pos_base])) + item;
    int prefix = head_dim - rope_dim;
    int total_q = q_heads * head_dim;
    size_t cs_base = (size_t)pos * (size_t)rope_dim;
    size_t qb = (size_t)item * (size_t)total_q;

    for (int p = chunk * 256 + tid; p < (total_q >> 1); p += n_chunks * 256) {
        int idx = p << 1;
        int d = idx % head_dim;
        if (d < prefix) {
            q_rot_bf16[qb + (size_t)idx]     = ds_fast_f32_to_bf16(__ldg(&q_in[qb + (size_t)idx]));
            q_rot_bf16[qb + (size_t)idx + 1] = ds_fast_f32_to_bf16(__ldg(&q_in[qb + (size_t)idx + 1]));
        } else {
            int rp = (d - prefix) >> 1;
            float cs = __ldg(&rope_win_cs[cs_base + (size_t)(2 * rp)]);
            float sn = __ldg(&rope_win_cs[cs_base + (size_t)(2 * rp + 1)]);
            float a = ds_fast_bf16_round_f32(__ldg(&q_in[qb + (size_t)idx]));
            float b = ds_fast_bf16_round_f32(__ldg(&q_in[qb + (size_t)idx + 1]));
            q_rot_bf16[qb + (size_t)idx]     = ds_fast_f32_to_bf16(a * cs - b * sn);
            q_rot_bf16[qb + (size_t)idx + 1] = ds_fast_f32_to_bf16(b * cs + a * sn);
        }
    }
    if (chunk != 0) return;
    size_t kvb = (size_t)item * (size_t)head_dim;
    if (tid < (head_dim >> 1)) {
        int d = tid << 1;
        if (d < prefix) {
            sh_kv[d]     = ds_fast_f32_to_bf16(__ldg(&kv_in[kvb + (size_t)d]));
            sh_kv[d + 1] = ds_fast_f32_to_bf16(__ldg(&kv_in[kvb + (size_t)d + 1]));
        } else {
            int rp = (d - prefix) >> 1;
            float cs = __ldg(&rope_win_cs[cs_base + (size_t)(2 * rp)]);
            float sn = __ldg(&rope_win_cs[cs_base + (size_t)(2 * rp + 1)]);
            float a = ds_fast_bf16_round_f32(__ldg(&kv_in[kvb + (size_t)d]));
            float b = ds_fast_bf16_round_f32(__ldg(&kv_in[kvb + (size_t)d + 1]));
            sh_kv[d]     = ds_fast_f32_to_bf16(a * cs - b * sn);
            sh_kv[d + 1] = ds_fast_f32_to_bf16(b * cs + a * sn);
        }
    }
    __syncthreads();
    int n_groups = head_dim >> 5;
    for (int g = sg; g < n_groups; g += 8) {
        float v = ds_fast_bf16_to_f32(sh_kv[g * 32 + lane]);
        float mx = ds_warp_max(fmaxf(fabsf(v), 0.0001f));
        uint32_t sc_code = coax_p_dsk_choose_ue8m0_fp8(mx);
        if (lane == 0) stage_scales[(size_t)item * (size_t)n_groups + (size_t)g] = (uint8_t)sc_code;
        stage_data[kvb + (size_t)(g * 32 + lane)] = (uint8_t)coax_p_dsk_fp8_round(v / ds_fast_ue8m0(sc_code));
    }
}

static __device__ __forceinline__ void ds_fast_indexer_score(
    int coax_item, int coax_items, int n_tok, int pos_base, int ratio, int comp_cap, int rope_dim,
    const float * __restrict__ rope_comp_cs, const float * __restrict__ iq_in,
    const float * __restrict__ iw_in, const uint8_t * __restrict__ key_data,
    const uint8_t * __restrict__ key_scales, float * __restrict__ scores_out,
    const int32_t * __restrict__ step_pos_buf, uint16_t *sh_iq, uint16_t *sh_iq_q, uint16_t *sh_iw
) {
    int n_chunks = (n_tok > 0 && coax_items > n_tok) ? (coax_items / n_tok) : 1;
    int item = coax_item / n_chunks, chunk = coax_item % n_chunks;
    int pos = ((pos_base >= 0) ? pos_base : (int)__ldg(&step_pos_buf[-1 - pos_base])) + item;
    int visible = (ratio > 0) ? ((pos + 1) / ratio) : 0;
    if (item >= n_tok || visible <= 0 || chunk * 8 >= visible) return;
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int prefix = 128 - rope_dim;
    size_t cs_base = (size_t)pos * (size_t)rope_dim;
    size_t iqb = (size_t)item * 4096u;

    for (int p = tid; p < 2048; p += 256) {
        int idx = p << 1, d = idx & 127;
        if (d < prefix) {
            sh_iq[idx]     = ds_fast_f32_to_bf16(__ldg(&iq_in[iqb + (size_t)idx]));
            sh_iq[idx + 1] = ds_fast_f32_to_bf16(__ldg(&iq_in[iqb + (size_t)idx + 1]));
        } else {
            int rp = (d - prefix) >> 1;
            float cs = __ldg(&rope_comp_cs[cs_base + (size_t)(2 * rp)]);
            float sn = __ldg(&rope_comp_cs[cs_base + (size_t)(2 * rp + 1)]);
            float a = ds_fast_bf16_round_f32(__ldg(&iq_in[iqb + (size_t)idx]));
            float b = ds_fast_bf16_round_f32(__ldg(&iq_in[iqb + (size_t)idx + 1]));
            sh_iq[idx]     = ds_fast_f32_to_bf16(a * cs - b * sn);
            sh_iq[idx + 1] = ds_fast_f32_to_bf16(b * cs + a * sn);
        }
    }
    if (tid < 32) {
        float wb = ds_fast_bf16_round_f32(__ldg(&iw_in[(size_t)item * 32u + (size_t)tid]));
        sh_iw[tid] = ds_fast_f32_to_bf16(wb * 0.015625f); /* 1 / sqrt(32 * 128) = 1 / 64 */
    }
    __syncthreads();
    for (int g = sg; g < 128; g += 8) {
        float v = ds_fast_bf16_to_f32(sh_iq[g * 32 + lane]);
        float mx = ds_warp_max(fmaxf(fabsf(v), 7.052966104933725e-38f));
        uint32_t sc_code = coax_p_dsk_choose_ue8m0_fp4(mx);
        uint32_t code = coax_p_dsk_fp4_round(v / ds_fast_ue8m0(sc_code));
        sh_iq_q[g * 32 + lane] = coax_p_dsk_kv_lane_bf16(2, code, sc_code);
    }
    __syncthreads();
    float *sh_kv = reinterpret_cast<float *>(sh_iq) + sg * 128;
    size_t sb = (size_t)item * (size_t)comp_cap;
    int row_stride = n_chunks * 8;
    for (int row = chunk * 8 + sg; row < visible; row += row_stride) {
        if (lane < 16) {
            int j0 = lane << 3;
            size_t at = (size_t)row * 128u + (size_t)j0;
            uint32_t pw = __ldg(reinterpret_cast<const uint32_t *>(key_data + (at >> 1)));
            float sc = ds_fast_ue8m0(__ldg(&key_scales[at >> 5]));
            float u[8];
            ds_fp4x8_decode(pw, sc, u);
            #pragma unroll
            for (int m = 0; m < 8; m++) sh_kv[j0 + m] = ds_fast_bf16_round_f32(u[m]);
        }
        __syncwarp();
        const uint16_t *qh = sh_iq_q + lane * 128;
        float sum = 0.0f;
        for (int j = 0; j < 128; j++) sum += ds_fast_bf16_to_f32(qh[j]) * sh_kv[j];
        float dot_bf = ds_fast_bf16_round_f32(sum);
        float pos_dot = (dot_bf > 0.0f) ? dot_bf : 0.0f;
        float prod_bf = ds_fast_bf16_round_f32(pos_dot * ds_fast_bf16_to_f32(sh_iw[lane]));
        float tot = ds_warp_sum(prod_bf);
        if (lane == 0) scores_out[sb + (size_t)row] = ds_fast_bf16_round_f32(tot);
        __syncwarp();
    }
}

static __device__ __forceinline__ void ds_fast_indexer_score_grouped(
    int coax_item, int coax_items, int n_tok, int pos_base, int ratio, int comp_cap, int rope_dim,
    const float * __restrict__ rope_comp_cs, const float * __restrict__ iq_in,
    const float * __restrict__ iw_in, const uint8_t * __restrict__ key_data,
    const uint8_t * __restrict__ key_scales, float * __restrict__ scores_out,
    const int32_t * __restrict__ step_pos_buf,
    uint16_t *sh_iw, uint16_t *sh_kv, uint32_t *sh_q_fp4, uint8_t *sh_qsc
) {
    int n_groups = (n_tok + 7) >> 3;
    int n_chunks = (n_groups > 0 && coax_items > n_groups) ? (coax_items / n_groups) : 1;
    int grp = coax_item / n_chunks, chunk = coax_item % n_chunks;
    int q0 = grp * 8;
    int nq = (q0 >= n_tok) ? 0 : ((q0 + 8 <= n_tok) ? 8 : (n_tok - q0));
    int pos0 = (pos_base >= 0) ? pos_base : (int)__ldg(&step_pos_buf[-1 - pos_base]);
    int max_vis = (ratio > 0 && nq > 0) ? ((pos0 + q0 + nq) / ratio) : 0;
    if (grp >= n_groups || nq <= 0 || max_vis <= 0 || chunk * 8 >= max_vis) return;

    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int prefix = 128 - rope_dim;

    {
        int qi_w = tid >> 5, h_w = tid & 31;
        int vis_w = (pos0 + q0 + qi_w + 1) / ratio;
        uint16_t iw_u = 0u;
        if (qi_w < nq && vis_w > 0) {
            float wb = ds_fast_bf16_round_f32(__ldg(&iw_in[(size_t)(q0 + qi_w) * 32u + (size_t)h_w]));
            iw_u = ds_fast_f32_to_bf16(wb * 0.015625f);
        }
        sh_iw[tid] = iw_u;
    }

    int total_groups = nq * 128;
    for (int g_all = sg; g_all < total_groups; g_all += 8) {
        int qi = g_all >> 7, g = g_all & 127;
        int pos_q = pos0 + q0 + qi;
        int vis_q = (pos_q + 1) / ratio;
        uint32_t pk = 0u;
        uint32_t sc_code = 127u;
        if (vis_q > 0) {
            int idx = g * 32 + lane;
            int d = idx & 127;
            size_t iqb = (size_t)(q0 + qi) * 4096u;
            uint16_t qbf;
            if (d < prefix) {
                qbf = ds_fast_f32_to_bf16(__ldg(&iq_in[iqb + (size_t)idx]));
            } else {
                int off = d - prefix;
                int rp = off >> 1;
                size_t even_idx = (size_t)(idx & ~1);
                size_t cs_base = (size_t)pos_q * (size_t)rope_dim + (size_t)(2 * rp);
                float cs = __ldg(&rope_comp_cs[cs_base]);
                float sn = __ldg(&rope_comp_cs[cs_base + 1u]);
                float a = ds_fast_bf16_round_f32(__ldg(&iq_in[iqb + even_idx]));
                float b = ds_fast_bf16_round_f32(__ldg(&iq_in[iqb + even_idx + 1u]));
                qbf = ds_fast_f32_to_bf16(((off & 1) == 0) ? (a * cs - b * sn) : (b * cs + a * sn));
            }
            float v = ds_fast_bf16_to_f32(qbf);
            float mx = ds_warp_max(fmaxf(fabsf(v), 7.052966104933725e-38f));
            sc_code = coax_p_dsk_choose_ue8m0_fp4(mx);
            uint32_t code = coax_p_dsk_fp4_round(v / ds_fast_ue8m0(sc_code)) & 15u;
            code |= __shfl_down_sync(0xffffffffu, code, 1) << 4;
            code |= __shfl_down_sync(0xffffffffu, code, 2) << 8;
            code |= __shfl_down_sync(0xffffffffu, code, 4) << 16;
            pk = code;
        }
        if ((lane & 7) == 0) sh_q_fp4[qi * 512 + g * 4 + (lane >> 3)] = pk;
        if (lane == 0) sh_qsc[qi * 128 + g] = (uint8_t)sc_code;
    }
    __syncthreads();

    __shared__ uint16_t sh_kv4[4 * 8 * 128];
    (void)sh_kv;
    uint16_t *w_kv0 = sh_kv4 + sg * 512;
    uint16_t *w_kv1 = w_kv0 + 128;
    uint16_t *w_kv2 = w_kv0 + 256;
    uint16_t *w_kv3 = w_kv0 + 384;
    int row_stride4 = n_chunks * 32;
    for (int row0 = chunk * 32 + sg * 4; row0 < max_vis; row0 += row_stride4) {
        if (row0 + 3 < max_vis) {
            int sub_r = lane >> 4;
            int j0    = (lane & 15) << 3;
            #pragma unroll
            for (int pair = 0; pair < 2; pair++) {
                int r_idx = pair * 2 + sub_r;
                size_t at = (size_t)(row0 + r_idx) * 128u + (size_t)j0;
                uint32_t pw = __ldg(reinterpret_cast<const uint32_t *>(key_data + (at >> 1)));
                float sc = ds_fast_ue8m0(__ldg(&key_scales[at >> 5]));
                float u[8];
                ds_fp4x8_decode(pw, sc, u);
                uint16_t *dst_kv = w_kv0 + r_idx * 128 + j0;
                #pragma unroll
                for (int m = 0; m < 8; m++) dst_kv[m] = ds_fast_f32_to_bf16(u[m]);
            }
            __syncwarp();
            for (int qi = 0; qi < nq; qi++) {
                int vis_q = (pos0 + q0 + qi + 1) / ratio;
                if (row0 >= vis_q) continue;
                const uint32_t *qp = sh_q_fp4 + qi * 512 + lane * 16;
                const uint8_t  *qs = sh_qsc + qi * 128 + lane * 4;
                float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
                for (int c8 = 0; c8 < 16; c8++) {
                    float qsc = ds_fast_ue8m0(qs[c8 >> 2]);
                    float qu[8];
                    ds_fp4x8_decode(qp[c8], qsc, qu);
                    int jb = c8 << 3;
                    #pragma unroll
                    for (int m = 0; m < 8; m++) {
                        float qf = ds_fast_bf16_round_f32(qu[m]);
                        sum0 += qf * ds_fast_bf16_to_f32(w_kv0[jb + m]);
                        sum1 += qf * ds_fast_bf16_to_f32(w_kv1[jb + m]);
                        sum2 += qf * ds_fast_bf16_to_f32(w_kv2[jb + m]);
                        sum3 += qf * ds_fast_bf16_to_f32(w_kv3[jb + m]);
                    }
                }
                float w_scale = ds_fast_bf16_to_f32(sh_iw[qi * 32 + lane]);
                size_t out_b  = (size_t)(q0 + qi) * (size_t)comp_cap + (size_t)row0;
                float sums[4] = { sum0, sum1, sum2, sum3 };
                #pragma unroll
                for (int r_idx = 0; r_idx < 4; r_idx++) {
                    if (row0 + r_idx < vis_q) {
                        float dot_bf = ds_fast_bf16_round_f32(sums[r_idx]);
                        float pos_dot = (dot_bf > 0.0f) ? dot_bf : 0.0f;
                        float prod_bf = ds_fast_bf16_round_f32(pos_dot * w_scale);
                        float tot = ds_warp_sum(prod_bf);
                        if (lane == 0) scores_out[out_b + (size_t)r_idx] = ds_fast_bf16_round_f32(tot);
                    }
                }
            }
            __syncwarp();
            continue;
        }
        for (int r_idx = 0; r_idx < 4 && row0 + r_idx < max_vis; r_idx++) {
            int row = row0 + r_idx;
            if (lane < 16) {
                int j0 = lane << 3;
                size_t at = (size_t)row * 128u + (size_t)j0;
                uint32_t pw = __ldg(reinterpret_cast<const uint32_t *>(key_data + (at >> 1)));
                float sc = ds_fast_ue8m0(__ldg(&key_scales[at >> 5]));
                float u[8];
                ds_fp4x8_decode(pw, sc, u);
                #pragma unroll
                for (int m = 0; m < 8; m++) w_kv0[j0 + m] = ds_fast_f32_to_bf16(u[m]);
            }
            __syncwarp();
            for (int qi = 0; qi < nq; qi++) {
                int vis_q = (pos0 + q0 + qi + 1) / ratio;
                if (row < vis_q) {
                    const uint32_t *qp = sh_q_fp4 + qi * 512 + lane * 16;
                    const uint8_t *qs = sh_qsc + qi * 128 + lane * 4;
                    float sum = 0.0f;
                    for (int c8 = 0; c8 < 16; c8++) {
                        float qsc = ds_fast_ue8m0(qs[c8 >> 2]);
                        float qu[8];
                        ds_fp4x8_decode(qp[c8], qsc, qu);
                        int jb = c8 << 3;
                        #pragma unroll
                        for (int m = 0; m < 8; m++) {
                            sum += ds_fast_bf16_round_f32(qu[m]) * ds_fast_bf16_to_f32(w_kv0[jb + m]);
                        }
                    }
                    float dot_bf = ds_fast_bf16_round_f32(sum);
                    float pos_dot = (dot_bf > 0.0f) ? dot_bf : 0.0f;
                    float prod_bf = ds_fast_bf16_round_f32(pos_dot * ds_fast_bf16_to_f32(sh_iw[qi * 32 + lane]));
                    float tot = ds_warp_sum(prod_bf);
                    if (lane == 0) scores_out[(size_t)(q0 + qi) * (size_t)comp_cap + (size_t)row] = ds_fast_bf16_round_f32(tot);
                }
            }
            __syncwarp();
        }
    }
}

static __device__ __forceinline__ void ds_fast_mla_sparse_attend_unrot(
    int item, int n_tok, int pos_base_arg, int ratio, int q_heads, int rope_dim,
    int win_cap, int max_attend, int topk_stride, const float * __restrict__ rope_win_cs,
    const uint16_t * __restrict__ q_rot_bf16, const uint8_t * __restrict__ win_data,
    const uint8_t * __restrict__ win_scales, const uint8_t * __restrict__ stage_data,
    const uint8_t * __restrict__ stage_scales, const uint8_t * __restrict__ comp_data,
    const uint8_t * __restrict__ comp_scales, const int32_t * __restrict__ picks_in,
    const int32_t * __restrict__ counts_in, const float * __restrict__ attn_sink,
    float * __restrict__ scores_work, float * __restrict__ out_f32,
    const int32_t * __restrict__ step_pos_buf, float *sh_q, float *sh_den, uint16_t *sh_out
) {
    int tok = item / q_heads, head = item % q_heads;
    if (tok >= n_tok) return;
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int pos_base = (pos_base_arg >= 0) ? pos_base_arg : (int)__ldg(&step_pos_buf[-1 - pos_base_arg]);
    int pos = pos_base + tok;
    int ring_cnt = (pos + 1 < win_cap) ? (pos + 1) : win_cap;
    int ring_first = pos + 1 - ring_cnt;
    int sel_cnt = (ratio > 0) ? (int)__ldg(&counts_in[tok]) : 0;
    int total_cnt = ring_cnt + sel_cnt;
    size_t sw_base = (size_t)item * (size_t)max_attend;
    size_t qb = (size_t)item * 512u;

    #pragma unroll
    for (int k = 0; k < 4; k++) sh_q[k * 128 + tid] = ds_fast_bf16_to_f32(__ldg(&q_rot_bf16[qb + (size_t)(k * 128 + tid)]));
    __syncthreads();

    float inv_sd = 1.0f / sqrtf(512.0f);
    int j16 = lane << 4;
    for (int i = sg; i < total_cnt; i += 4) {
        float u0[8], u1[8];
        if (i < ring_cnt) {
            int p = ring_first + i;
            bool in_st = (p >= pos_base);
            size_t row = (size_t)(in_st ? (p - pos_base) : (p % win_cap));
            const uint8_t *kd = (in_st ? stage_data : win_data) + row * 512u;
            const uint8_t *ks = (in_st ? stage_scales : win_scales) + row * 16u;
            float sc = ds_fast_ue8m0(__ldg(&ks[lane >> 1]));
            ds_decode_fp8x8(__ldg(reinterpret_cast<const uint2 *>(kd + j16)), sc, u0);
            ds_decode_fp8x8(__ldg(reinterpret_cast<const uint2 *>(kd + j16 + 8)), sc, u1);
        } else {
            size_t row = (size_t)__ldg(&picks_in[(size_t)tok * (size_t)topk_stride + (size_t)(i - ring_cnt)]);
            size_t at = row * 512u + (size_t)j16;
            uint2 pw2 = __ldg(reinterpret_cast<const uint2 *>(comp_data + (at >> 1)));
            float sc = coax_p_dsk_fp8_unit(__ldg(&comp_scales[at >> 4]));
            ds_fp4x8_decode(pw2.x, sc, u0);
            ds_fp4x8_decode(pw2.y, sc, u1);
        }
        float part = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; m++) {
            part += sh_q[j16 + m] * ds_fast_bf16_round_f32(u0[m])
                  + sh_q[j16 + 8 + m] * ds_fast_bf16_round_f32(u1[m]);
        }
        float sum = ds_warp_sum(part);
        if (lane == 0) scores_work[sw_base + (size_t)i] = sum * inv_sd;
    }
    __syncthreads();

    float sink_v = __ldg(&attn_sink[head]);
    float lmx = sink_v;
    for (int i = tid; i < total_cnt; i += 128) lmx = fmaxf(lmx, scores_work[sw_base + (size_t)i]);
    lmx = ds_warp_max(lmx);
    if (lane == 0) sh_den[sg] = lmx;
    __syncthreads();
    float mx = fmaxf(fmaxf(sh_den[0], sh_den[1]), fmaxf(sh_den[2], sh_den[3]));
    float lden = (tid == 0) ? expf(sink_v - mx) : 0.0f;
    for (int i = tid; i < total_cnt; i += 128) {
        float e = expf(scores_work[sw_base + (size_t)i] - mx);
        scores_work[sw_base + (size_t)i] = e;
        lden += e;
    }
    lden = ds_warp_sum(lden);
    if (lane == 0) sh_den[sg] = lden;
    __syncthreads();
    float inv_den = 1.0f / (sh_den[0] + sh_den[1] + sh_den[2] + sh_den[3]);

    float acc[16] = {0.f};
    for (int i = sg; i < total_cnt; i += 4) {
        float pr = scores_work[sw_base + (size_t)i];
        float u0[8], u1[8];
        if (i < ring_cnt) {
            int p = ring_first + i;
            bool in_st = (p >= pos_base);
            size_t row = (size_t)(in_st ? (p - pos_base) : (p % win_cap));
            const uint8_t *kd = (in_st ? stage_data : win_data) + row * 512u;
            const uint8_t *ks = (in_st ? stage_scales : win_scales) + row * 16u;
            float sc = ds_fast_ue8m0(__ldg(&ks[lane >> 1]));
            ds_decode_fp8x8(__ldg(reinterpret_cast<const uint2 *>(kd + j16)), sc, u0);
            ds_decode_fp8x8(__ldg(reinterpret_cast<const uint2 *>(kd + j16 + 8)), sc, u1);
        } else {
            size_t row = (size_t)__ldg(&picks_in[(size_t)tok * (size_t)topk_stride + (size_t)(i - ring_cnt)]);
            size_t at = row * 512u + (size_t)j16;
            uint2 pw2 = __ldg(reinterpret_cast<const uint2 *>(comp_data + (at >> 1)));
            float sc = coax_p_dsk_fp8_unit(__ldg(&comp_scales[at >> 4]));
            ds_fp4x8_decode(pw2.x, sc, u0);
            ds_fp4x8_decode(pw2.y, sc, u1);
        }
        #pragma unroll
        for (int m = 0; m < 8; m++) {
            acc[m]     += pr * ds_fast_bf16_round_f32(u0[m]);
            acc[8 + m] += pr * ds_fast_bf16_round_f32(u1[m]);
        }
    }
    __syncthreads();
    if (sg == 0) {
        #pragma unroll
        for (int m = 0; m < 16; m++) sh_q[j16 + m] = acc[m];
    }
    __syncthreads();
    for (int w = 1; w < 4; w++) {
        if (sg == w) {
            #pragma unroll
            for (int m = 0; m < 16; m++) sh_q[j16 + m] += acc[m];
        }
        __syncthreads();
    }
    int j4 = tid << 2;
    sh_out[j4 + 0] = ds_fast_f32_to_bf16(sh_q[j4 + 0] * inv_den);
    sh_out[j4 + 1] = ds_fast_f32_to_bf16(sh_q[j4 + 1] * inv_den);
    sh_out[j4 + 2] = ds_fast_f32_to_bf16(sh_q[j4 + 2] * inv_den);
    sh_out[j4 + 3] = ds_fast_f32_to_bf16(sh_q[j4 + 3] * inv_den);
    __syncthreads();

    int prefix = 512 - rope_dim;
    size_t cs_base = (size_t)pos * (size_t)rope_dim;
    for (int k = 0; k < 2; k++) {
        int d = (k * 128 + tid) << 1;
        if (d < prefix) {
            out_f32[qb + (size_t)d]     = ds_fast_bf16_to_f32(sh_out[d]);
            out_f32[qb + (size_t)d + 1] = ds_fast_bf16_to_f32(sh_out[d + 1]);
        } else {
            int rp = (d - prefix) >> 1;
            float cs = __ldg(&rope_win_cs[cs_base + (size_t)(2 * rp)]);
            float sn = -__ldg(&rope_win_cs[cs_base + (size_t)(2 * rp + 1)]);
            float a = ds_fast_bf16_to_f32(sh_out[d]);
            float b = ds_fast_bf16_to_f32(sh_out[d + 1]);
            out_f32[qb + (size_t)d]     = ds_fast_bf16_round_f32(a * cs - b * sn);
            out_f32[qb + (size_t)d + 1] = ds_fast_bf16_round_f32(b * cs + a * sn);
        }
    }
}

static __device__ __forceinline__ void ds_fast_indexer_select(
    int item, int n_tok, int pos_base, int ratio, int produce_candidates, int use_candidate_mask,
    int comp_cap, int block_size, int keep_blocks, int topk,
    const float * __restrict__ scores_in, uint8_t * __restrict__ cand_mask_inout,
    float * __restrict__ block_work, int32_t * __restrict__ picks_out,
    int32_t * __restrict__ counts_out, const int32_t * __restrict__ step_pos_buf,
    int32_t *sh_heap, uint32_t *sh_bm
) {
    if (item >= n_tok) return;
    int lane = (int)threadIdx.x & 31;
    int pos = ((pos_base >= 0) ? pos_base : (int)__ldg(&step_pos_buf[-1 - pos_base])) + item;
    int visible = (ratio > 0) ? ((pos + 1) / ratio) : 0;
    if (visible <= 0) {
        if (lane == 0) counts_out[item] = 0;
        return;
    }
    size_t sb = (size_t)item * (size_t)comp_cap;
    size_t mb = (size_t)item * (size_t)comp_cap;
    size_t pb = (size_t)item * (size_t)topk;
    size_t bb = (size_t)item * (size_t)((comp_cap + block_size - 1) / block_size);

    if (produce_candidates != 0) {
        for (int i = lane; i < comp_cap; i += 32) cand_mask_inout[mb + (size_t)i] = 0;
        __syncwarp();
        int last_blk = (visible - 1) / block_size;
        int cap_b = (keep_blocks > 1) ? (keep_blocks - 1) : 0;
        if (last_blk <= cap_b) {
            int en0 = (last_blk + 1) * block_size;
            if (en0 > comp_cap) en0 = comp_cap;
            for (int i = lane; i < en0; i += 32) cand_mask_inout[mb + (size_t)i] = 1;
            __syncwarp();
        } else {
            int cnt_b = 0;
            for (int b = 0; b < last_blk; b++) {
                float lmx = -1e38f;
                int bstart = b * block_size;
                for (int j = lane; j < block_size; j += 32) lmx = fmaxf(lmx, __ldg(&scores_in[sb + (size_t)(bstart + j)]));
                float bmax = ds_warp_max(lmx);
                if (lane == 0) {
                    block_work[bb + (size_t)b] = bmax;
                    if (cap_b > 0) {
                        if (cnt_b < cap_b) {
                            int at = cnt_b++;
                            sh_heap[at] = b;
                            while (at > 0) {
                                int par = (at + 1) / 2 - 1;
                                int pi = sh_heap[par], ai = sh_heap[at];
                                float sp = block_work[bb + (size_t)pi], sa = block_work[bb + (size_t)ai];
                                if (!(sp > sa || (sp == sa && pi < ai))) break;
                                sh_heap[par] = ai; sh_heap[at] = pi; at = par;
                            }
                        } else {
                            int r0 = sh_heap[0];
                            float sr = block_work[bb + (size_t)r0];
                            if (bmax > sr || (bmax == sr && b < r0)) {
                                sh_heap[0] = b;
                                int at = 0;
                                while (2 * at + 1 < cnt_b) {
                                    int ch = 2 * at + 1;
                                    if (ch + 1 < cnt_b) {
                                        int c0 = sh_heap[ch], c1 = sh_heap[ch + 1];
                                        float sc0 = block_work[bb + (size_t)c0], sc1 = block_work[bb + (size_t)c1];
                                        if (sc0 > sc1 || (sc0 == sc1 && c0 < c1)) ch++;
                                    }
                                    int ai = sh_heap[at], ci = sh_heap[ch];
                                    float sa = block_work[bb + (size_t)ai], sc = block_work[bb + (size_t)ci];
                                    if (!(sa > sc || (sa == sc && ai < ci))) break;
                                    sh_heap[at] = ci; sh_heap[ch] = ai; at = ch;
                                }
                            }
                        }
                    }
                }
            }
            if (lane == 0) sh_heap[cnt_b++] = last_blk;
            cnt_b = __shfl_sync(0xffffffffu, cnt_b, 0);
            for (int j = 0; j < cnt_b; j++) {
                int bi = sh_heap[j], st0 = bi * block_size;
                int en0 = (st0 + block_size < comp_cap) ? (st0 + block_size) : comp_cap;
                for (int i = st0 + lane; i < en0; i += 32) cand_mask_inout[mb + (size_t)i] = 1;
            }
            __syncwarp();
        }
    }

    if (visible <= topk) {
        int cnt_s = 0;
        for (int base = 0; base < visible; base += 32) {
            int i = base + lane;
            bool ok = (i < visible) && (use_candidate_mask == 0 || cand_mask_inout[mb + (size_t)i] == 1);
            uint32_t m = __ballot_sync(0xffffffffu, ok);
            if (ok) picks_out[pb + (size_t)(cnt_s + __popc(m & ((1u << lane) - 1u)))] = (int32_t)i;
            cnt_s += __popc(m);
        }
        if (lane == 0) counts_out[item] = (int32_t)cnt_s;
        return;
    }

    int cnt_s = 0;
    if (lane == 0) {
        for (int i = 0; i < visible; i++) {
            if (use_candidate_mask != 0 && cand_mask_inout[mb + (size_t)i] != 1) continue;
            float si = __ldg(&scores_in[sb + (size_t)i]);
            if (cnt_s < topk) {
                int at = cnt_s++;
                sh_heap[at] = i;
                while (at > 0) {
                    int par = (at + 1) / 2 - 1;
                    int pi = sh_heap[par], ai = sh_heap[at];
                    float sp = scores_in[sb + (size_t)pi], sa = scores_in[sb + (size_t)ai];
                    if (!(sp > sa || (sp == sa && pi < ai))) break;
                    sh_heap[par] = ai; sh_heap[at] = pi; at = par;
                }
            } else {
                int r0 = sh_heap[0];
                float sr = scores_in[sb + (size_t)r0];
                if (si > sr || (si == sr && i < r0)) {
                    sh_heap[0] = i;
                    int at = 0;
                    while (2 * at + 1 < cnt_s) {
                        int ch = 2 * at + 1;
                        if (ch + 1 < cnt_s) {
                            int c0 = sh_heap[ch], c1 = sh_heap[ch + 1];
                            float sc0 = scores_in[sb + (size_t)c0], sc1 = scores_in[sb + (size_t)c1];
                            if (sc0 > sc1 || (sc0 == sc1 && c0 < c1)) ch++;
                        }
                        int ai = sh_heap[at], ci = sh_heap[ch];
                        float sa = scores_in[sb + (size_t)ai], sc = scores_in[sb + (size_t)ci];
                        if (!(sa > sc || (sa == sc && ai < ci))) break;
                        sh_heap[at] = ci; sh_heap[ch] = ai; at = ch;
                    }
                }
            }
        }
    }
    cnt_s = __shfl_sync(0xffffffffu, cnt_s, 0);
    int n_words = (visible + 31) >> 5;
    for (int w = lane; w < n_words; w += 32) sh_bm[w] = 0u;
    __syncwarp();
    for (int k = lane; k < cnt_s; k += 32) {
        int idx = sh_heap[k];
        atomicOr(&sh_bm[idx >> 5], 1u << (idx & 31));
    }
    __syncwarp();
    int out_p = 0;
    for (int w = 0; w < n_words; w++) {
        uint32_t bits = sh_bm[w];
        if (!bits) continue;
        bool has = ((bits >> lane) & 1u) != 0u;
        uint32_t m = __ballot_sync(0xffffffffu, has);
        if (has) picks_out[pb + (size_t)(out_p + __popc(m & ((1u << lane) - 1u)))] = (int32_t)((w << 5) + lane);
        out_p += __popc(m);
    }
    if (lane == 0) counts_out[item] = (int32_t)cnt_s;
}

static __device__ __forceinline__ void ds_fast_add_argmax_f32(
    int item, int n_tok, int vocab, int has_bias,
    const float * __restrict__ logits_a, const float * __restrict__ logits_b,
    int32_t * __restrict__ out_ids, float *sh_val, int32_t *sh_idx
) {
    if (item >= n_tok) return;
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    size_t ab = (size_t)item * (size_t)vocab;
    float bval = -1e38f;
    int32_t bidx = 0x7fffffff;
    for (int v = tid; v < vocab; v += 256) {
        float lv = __ldg(&logits_a[ab + (size_t)v]) + (has_bias ? __ldg(&logits_b[ab + (size_t)v]) : 0.0f);
        if (lv > bval || (lv == bval && v < bidx)) { bval = lv; bidx = v; }
    }
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bval, d);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bidx, d);
        if (ov > bval || (ov == bval && oi < bidx)) { bval = ov; bidx = oi; }
    }
    if (lane == 0) { sh_val[sg] = bval; sh_idx[sg] = bidx; }
    __syncthreads();
    if (sg == 0) {
        float wv = (lane < 8) ? sh_val[lane] : -1e38f;
        int32_t wi = (lane < 8) ? sh_idx[lane] : 0x7fffffff;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, d);
            int32_t oi = __shfl_xor_sync(0xffffffffu, wi, d);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) out_ids[item] = wi;
    }
}

static __device__ __forceinline__ void ds_fast_dspark_attn_step(
    int item, int blk, int li, int pos_arg, int win_cap, int q_heads, int rope_dim,
    const float * __restrict__ rope_win_cs, const float * __restrict__ q_rot_f32,
    const uint16_t * __restrict__ mtp_win_kv, const uint16_t * __restrict__ dkv_rot_bf16,
    const float * __restrict__ attn_sink, float * __restrict__ out_f32,
    const int32_t * __restrict__ step_pos_buf, float *sh_q, float *sh_scores, float *sh_den, float *sh_out
) {
    int tok = item / q_heads, head = item % q_heads;
    if (tok >= blk) return;
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int pos = (pos_arg >= 0) ? pos_arg : (int)__ldg(&step_pos_buf[-1 - pos_arg]);
    int tot_k = win_cap + blk;
    float inv_sqrt = 1.0f / sqrtf(512.0f);
    size_t win_base = (size_t)li * (size_t)win_cap * 512u;
    size_t qb = (size_t)item * 512u;

    #pragma unroll
    for (int k = 0; k < 4; k++) sh_q[k * 128 + tid] = __ldg(&q_rot_f32[qb + (size_t)(k * 128 + tid)]);
    if (tid < 256) sh_scores[tid] = -1e30f;
    if (tid + 128 < 256) sh_scores[tid + 128] = -1e30f;
    __syncthreads();

    int j16 = lane << 4;
    for (int ki = sg; ki < tot_k; ki += 4) {
        if (ki < win_cap && ki > pos) continue;
        const uint16_t *kp = (ki < win_cap)
            ? (mtp_win_kv + win_base + (size_t)ki * 512u + (size_t)j16)
            : (dkv_rot_bf16 + (size_t)(ki - win_cap) * 512u + (size_t)j16);
        uint4 v0 = __ldg(reinterpret_cast<const uint4 *>(kp));
        uint4 v1 = __ldg(reinterpret_cast<const uint4 *>(kp + 8));
        float part = sh_q[j16+0]*ds_fast_bf16_to_f32((uint16_t)v0.x) + sh_q[j16+1]*ds_fast_bf16_to_f32((uint16_t)(v0.x>>16))
                   + sh_q[j16+2]*ds_fast_bf16_to_f32((uint16_t)v0.y) + sh_q[j16+3]*ds_fast_bf16_to_f32((uint16_t)(v0.y>>16))
                   + sh_q[j16+4]*ds_fast_bf16_to_f32((uint16_t)v0.z) + sh_q[j16+5]*ds_fast_bf16_to_f32((uint16_t)(v0.z>>16))
                   + sh_q[j16+6]*ds_fast_bf16_to_f32((uint16_t)v0.w) + sh_q[j16+7]*ds_fast_bf16_to_f32((uint16_t)(v0.w>>16))
                   + sh_q[j16+8]*ds_fast_bf16_to_f32((uint16_t)v1.x) + sh_q[j16+9]*ds_fast_bf16_to_f32((uint16_t)(v1.x>>16))
                   + sh_q[j16+10]*ds_fast_bf16_to_f32((uint16_t)v1.y) + sh_q[j16+11]*ds_fast_bf16_to_f32((uint16_t)(v1.y>>16))
                   + sh_q[j16+12]*ds_fast_bf16_to_f32((uint16_t)v1.z) + sh_q[j16+13]*ds_fast_bf16_to_f32((uint16_t)(v1.z>>16))
                   + sh_q[j16+14]*ds_fast_bf16_to_f32((uint16_t)v1.w) + sh_q[j16+15]*ds_fast_bf16_to_f32((uint16_t)(v1.w>>16));
        float sum = ds_warp_sum(part);
        if (lane == 0) sh_scores[ki] = sum * inv_sqrt;
    }
    __syncthreads();

    float sink_v = __ldg(&attn_sink[head]);
    float lmx = sink_v;
    for (int ki = tid; ki < tot_k; ki += 128) if (ki >= win_cap || ki <= pos) lmx = fmaxf(lmx, sh_scores[ki]);
    lmx = ds_warp_max(lmx);
    if (lane == 0) sh_den[sg] = lmx;
    __syncthreads();
    float mx = fmaxf(fmaxf(sh_den[0], sh_den[1]), fmaxf(sh_den[2], sh_den[3]));
    float lden = (tid == 0) ? expf(sink_v - mx) : 0.0f;
    for (int ki = tid; ki < tot_k; ki += 128) {
        float e = (ki >= win_cap || ki <= pos) ? expf(sh_scores[ki] - mx) : 0.0f;
        sh_scores[ki] = e;
        lden += e;
    }
    lden = ds_warp_sum(lden);
    if (lane == 0) sh_den[sg] = lden;
    __syncthreads();
    float inv_den = 1.0f / (sh_den[0] + sh_den[1] + sh_den[2] + sh_den[3]);

    int j4 = tid << 2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int ki = 0; ki < tot_k; ki++) {
        if (ki < win_cap && ki > pos) continue;
        float w = sh_scores[ki];
        const uint16_t *kp = (ki < win_cap)
            ? (mtp_win_kv + win_base + (size_t)ki * 512u + (size_t)j4)
            : (dkv_rot_bf16 + (size_t)(ki - win_cap) * 512u + (size_t)j4);
        uint2 kv4 = __ldg(reinterpret_cast<const uint2 *>(kp));
        a0 += w * ds_fast_bf16_to_f32((uint16_t)kv4.x);
        a1 += w * ds_fast_bf16_to_f32((uint16_t)(kv4.x >> 16));
        a2 += w * ds_fast_bf16_to_f32((uint16_t)kv4.y);
        a3 += w * ds_fast_bf16_to_f32((uint16_t)(kv4.y >> 16));
    }
    sh_out[j4 + 0] = a0 * inv_den; sh_out[j4 + 1] = a1 * inv_den;
    sh_out[j4 + 2] = a2 * inv_den; sh_out[j4 + 3] = a3 * inv_den;
    __syncthreads();

    int prefix = 512 - rope_dim;
    size_t cs_d = (size_t)(pos + 1 + tok) * (size_t)rope_dim;
    for (int k = 0; k < 2; k++) {
        int d = (k * 128 + tid) << 1;
        if (d < prefix) {
            out_f32[qb + (size_t)d] = sh_out[d];
            out_f32[qb + (size_t)d + 1] = sh_out[d + 1];
        } else {
            int rp = (d - prefix) >> 1;
            float cs = __ldg(&rope_win_cs[cs_d + (size_t)(2 * rp)]);
            float sn = -__ldg(&rope_win_cs[cs_d + (size_t)(2 * rp + 1)]);
            float a = sh_out[d], b = sh_out[d + 1];
            out_f32[qb + (size_t)d] = a * cs - b * sn;
            out_f32[qb + (size_t)d + 1] = b * cs + a * sn;
        }
    }
}

struct DsCudaPpCopyOp {
    uint64_t dev_ptr;
    uint32_t pack_off;
    uint32_t byte_len;
};

struct DsCudaD2dOp {
    uint64_t dst_ptr;
    uint64_t src_ptr;
    uint32_t byte_len;
    uint32_t pad;
};

extern "C" __global__ OA_LB(256, 4) void ds_cuda_pp_scatter_gather(
    int64_t coax_items, int64_t l_mode, coax_v_u8 l_io
) {
    int op_idx = (int)blockIdx.x;
    if (op_idx >= (int)coax_items) return;
    if (l_mode == 2) {
        const DsCudaD2dOp *dops = reinterpret_cast<const DsCudaD2dOp *>(l_io.data);
        DsCudaD2dOp dop = dops[op_idx];
        uint8_t *dst = reinterpret_cast<uint8_t *>(dop.dst_ptr);
        const uint8_t *src = reinterpret_cast<const uint8_t *>(dop.src_ptr);
        uint32_t len = dop.byte_len;
        if ((((uintptr_t)dst | (uintptr_t)src | (uintptr_t)len) & 3u) == 0u) {
            uint32_t *d32 = reinterpret_cast<uint32_t *>(dst);
            const uint32_t *s32 = reinterpret_cast<const uint32_t *>(src);
            uint32_t nw = len >> 2;
            if (src == nullptr) {
                for (uint32_t i = threadIdx.x; i < nw; i += 256u) d32[i] = 0u;
            } else {
                for (uint32_t i = threadIdx.x; i < nw; i += 256u) d32[i] = s32[i];
            }
        } else {
            if (src == nullptr) {
                for (uint32_t i = threadIdx.x; i < len; i += 256u) dst[i] = 0u;
            } else {
                for (uint32_t i = threadIdx.x; i < len; i += 256u) dst[i] = src[i];
            }
        }
        return;
    }
    const DsCudaPpCopyOp *ops = reinterpret_cast<const DsCudaPpCopyOp *>(l_io.data);
    DsCudaPpCopyOp op = ops[op_idx];
    uint8_t *dp = reinterpret_cast<uint8_t *>(op.dev_ptr);
    uint8_t *wp = l_io.data + 4096u + (size_t)op.pack_off;
    uint32_t len = op.byte_len;
    if ((((uintptr_t)dp | (uintptr_t)wp | (uintptr_t)len) & 3u) == 0u) {
        uint32_t *d32 = reinterpret_cast<uint32_t *>(dp);
        uint32_t *w32 = reinterpret_cast<uint32_t *>(wp);
        uint32_t nw = len >> 2;
        if (l_mode == 0) {
            for (uint32_t i = threadIdx.x; i < nw; i += 256u) d32[i] = w32[i];
        } else {
            for (uint32_t i = threadIdx.x; i < nw; i += 256u) w32[i] = d32[i];
        }
    } else {
        if (l_mode == 0) {
            for (uint32_t i = threadIdx.x; i < len; i += 256u) dp[i] = wp[i];
        } else {
            for (uint32_t i = threadIdx.x; i < len; i += 256u) wp[i] = dp[i];
        }
    }
}

extern "C" __global__ OA_LB(256, 4) void ds_cuda_ring_reduce_scatter_bf16(
    int64_t coax_items, int64_t l_n_elems, int64_t l_rank, int64_t l_world_size,
    int64_t l_step_round_bf16, coax_v_u8 l_peer_ptrs, coax_v_u16 l_dst
) {
    if ((int64_t)blockIdx.x >= coax_items) return;
    int W = (int)l_world_size;
    int r = (int)l_rank;
    int mode = (int)(l_step_round_bf16 & 255);
    size_t n_el = (size_t)l_n_elems;
    if (W < 1 || r < 0 || r >= W || n_el == 0u) return;
    const uint64_t *ptrs = reinterpret_cast<const uint64_t *>(l_peer_ptrs.data);
    uint16_t *dst = l_dst.data;
    size_t slice_off = (size_t)r * n_el;
    size_t stride = (size_t)coax_items * 256u;
    size_t tid_all = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;

    size_t n_vec8 = n_el >> 3;
    if ((n_el & 7u) == 0u && (((uintptr_t)dst) & 15u) == 0u) {
        for (size_t v = tid_all; v < n_vec8; v += stride) {
            size_t base = slice_off + (v << 3);
            uint16_t acc_bf[8] = {0,0,0,0,0,0,0,0};
            float acc_f[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            for (int s = 0; s < W; s++) {
                int peer = (mode == 2) ? (int)(((uint64_t)l_step_round_bf16 >> (8 + 4 * s)) & 15u) : ((r + 1 + s) % W);
                const uint16_t *sp = reinterpret_cast<const uint16_t *>(ptrs[peer]) + base;
                uint4 wv = *reinterpret_cast<const uint4 *>(sp);
                uint16_t pv[8] = {
                    (uint16_t)wv.x, (uint16_t)(wv.x >> 16),
                    (uint16_t)wv.y, (uint16_t)(wv.y >> 16),
                    (uint16_t)wv.z, (uint16_t)(wv.z >> 16),
                    (uint16_t)wv.w, (uint16_t)(wv.w >> 16)
                };
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    if (mode != 0) {
                        acc_bf[k] = (s == 0) ? pv[k] : ds_fast_f32_to_bf16(ds_fast_bf16_to_f32(acc_bf[k]) + ds_fast_bf16_to_f32(pv[k]));
                    } else {
                        acc_f[k] += ds_fast_bf16_to_f32(pv[k]);
                    }
                }
            }
            if (mode == 0) {
                #pragma unroll
                for (int k = 0; k < 8; k++) acc_bf[k] = ds_fast_f32_to_bf16(acc_f[k]);
            }
            uint4 outv = make_uint4(
                (uint32_t)acc_bf[0] | ((uint32_t)acc_bf[1] << 16),
                (uint32_t)acc_bf[2] | ((uint32_t)acc_bf[3] << 16),
                (uint32_t)acc_bf[4] | ((uint32_t)acc_bf[5] << 16),
                (uint32_t)acc_bf[6] | ((uint32_t)acc_bf[7] << 16)
            );
            *reinterpret_cast<uint4 *>(dst + (v << 3)) = outv;
        }
        return;
    }

    for (size_t i = tid_all; i < n_el; i += stride) {
        if (mode != 0) {
            uint16_t acc = 0u;
            for (int s = 0; s < W; s++) {
                int peer = (mode == 2) ? (int)(((uint64_t)l_step_round_bf16 >> (8 + 4 * s)) & 15u) : ((r + 1 + s) % W);
                const uint16_t *sp = reinterpret_cast<const uint16_t *>(ptrs[peer]);
                uint16_t pv = sp[slice_off + i];
                acc = (s == 0) ? pv : ds_fast_f32_to_bf16(ds_fast_bf16_to_f32(acc) + ds_fast_bf16_to_f32(pv));
            }
            dst[i] = acc;
        } else {
            float acc = 0.0f;
            for (int s = 0; s < W; s++) {
                int peer = (r + 1 + s) % W;
                const uint16_t *sp = reinterpret_cast<const uint16_t *>(ptrs[peer]);
                acc += ds_fast_bf16_to_f32(sp[slice_off + i]);
            }
            dst[i] = ds_fast_f32_to_bf16(acc);
        }
    }
}

#include "deepseek-cuda-tc.cuh"
#include "deepseek-cuda-fused.cuh"

static __device__ __forceinline__ void ds_wo_a_strided_fallback_cta(
    int grp, int r_loc0, int o_groups, int o_lora, int g_cols, int eff_out_stride,
    int tb, int nt, int qtype, const uint16_t * __restrict__ w_u16,
    const uint8_t * __restrict__ scales, const float * __restrict__ x, float * __restrict__ out
) {
    int sg = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    int in_stride = o_groups * g_cols;
    int grp_off = grp * g_cols;
    int nc8 = g_cols >> 3;
    const uint8_t * __restrict__ w_u8 = reinterpret_cast<const uint8_t *>(w_u16);
    for (int kr = 0; kr < 4; kr++) {
        int r_loc = r_loc0 + sg * 4 + kr;
        if (r_loc >= o_lora) continue;
        int row = grp * o_lora + r_loc;
        float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        if (qtype == 101) {
            size_t rbo = (size_t)row * (size_t)g_cols;
            size_t s_base = (size_t)(row >> 5) * (size_t)(g_cols >> 5);
            for (int c8 = lane; c8 < nc8; c8 += 32) {
                int col = c8 << 3;
                float sc = ds_fast_ue8m0(__ldg(&scales[s_base + (size_t)(col >> 5)]));
                uint2 w64 = __ldg(reinterpret_cast<const uint2 *>(w_u8 + rbo + (size_t)col));
                float u[8]; ds_decode_fp8x8(w64, sc, u);
                const float *xp = x + (size_t)tb * (size_t)in_stride + (size_t)(grp_off + col);
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    if (t < nt) {
                        acc[t] += u[0]*xp[0] + u[1]*xp[1] + u[2]*xp[2] + u[3]*xp[3] + u[4]*xp[4] + u[5]*xp[5] + u[6]*xp[6] + u[7]*xp[7];
                        xp += in_stride;
                    }
                }
            }
        } else if (qtype == 100) {
            size_t rbo = (size_t)row * (size_t)(g_cols >> 1);
            size_t s_base = (size_t)row * (size_t)(g_cols >> 5);
            for (int c8 = lane; c8 < nc8; c8 += 32) {
                int col = c8 << 3;
                float sc = ds_fast_ue8m0(__ldg(&scales[s_base + (size_t)(col >> 5)]));
                uint32_t pw = __ldg(reinterpret_cast<const uint32_t *>(w_u8 + rbo + (size_t)(col >> 1)));
                float u[8]; ds_fp4x8_decode(pw, sc, u);
                const float *xp = x + (size_t)tb * (size_t)in_stride + (size_t)(grp_off + col);
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    if (t < nt) {
                        acc[t] += u[0]*xp[0] + u[1]*xp[1] + u[2]*xp[2] + u[3]*xp[3] + u[4]*xp[4] + u[5]*xp[5] + u[6]*xp[6] + u[7]*xp[7];
                        xp += in_stride;
                    }
                }
            }
        } else if (qtype == 8) {
            size_t rb = (size_t)(g_cols >> 5) * 34u;
            size_t rbo = (size_t)row * rb;
            for (int c8 = lane; c8 < nc8; c8 += 32) {
                int col = c8 << 3;
                size_t b16 = (rbo + (size_t)(c8 >> 2) * 34u) >> 1;
                uint16_t dh = __ldg(&w_u16[b16]);
                float sc = __half2float(*reinterpret_cast<const __half *>(&dh));
                size_t q16 = b16 + 1u + (size_t)(c8 & 3) * 4u;
                uint16_t p0 = __ldg(&w_u16[q16 + 0]), p1 = __ldg(&w_u16[q16 + 1]);
                uint16_t p2 = __ldg(&w_u16[q16 + 2]), p3 = __ldg(&w_u16[q16 + 3]);
                float u0 = (float)(int8_t)(p0 & 255u) * sc, u1 = (float)(int8_t)(p0 >> 8) * sc;
                float u2 = (float)(int8_t)(p1 & 255u) * sc, u3 = (float)(int8_t)(p1 >> 8) * sc;
                float u4 = (float)(int8_t)(p2 & 255u) * sc, u5 = (float)(int8_t)(p2 >> 8) * sc;
                float u6 = (float)(int8_t)(p3 & 255u) * sc, u7 = (float)(int8_t)(p3 >> 8) * sc;
                const float *xp = x + (size_t)tb * (size_t)in_stride + (size_t)(grp_off + col);
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    if (t < nt) {
                        acc[t] += u0*xp[0] + u1*xp[1] + u2*xp[2] + u3*xp[3] + u4*xp[4] + u5*xp[5] + u6*xp[6] + u7*xp[7];
                        xp += in_stride;
                    }
                }
            }
        } else {
            size_t rhw = (size_t)row * (size_t)g_cols;
            for (int c8 = lane; c8 < nc8; c8 += 32) {
                int col = c8 << 3;
                uint4 wv = __ldg(reinterpret_cast<const uint4 *>(&w_u16[rhw + (size_t)col]));
                float u0 = ds_fast_bf16_to_f32((uint16_t)wv.x), u1 = ds_fast_bf16_to_f32((uint16_t)(wv.x >> 16));
                float u2 = ds_fast_bf16_to_f32((uint16_t)wv.y), u3 = ds_fast_bf16_to_f32((uint16_t)(wv.y >> 16));
                float u4 = ds_fast_bf16_to_f32((uint16_t)wv.z), u5 = ds_fast_bf16_to_f32((uint16_t)(wv.z >> 16));
                float u6 = ds_fast_bf16_to_f32((uint16_t)wv.w), u7 = ds_fast_bf16_to_f32((uint16_t)(wv.w >> 16));
                const float *xp = x + (size_t)tb * (size_t)in_stride + (size_t)(grp_off + col);
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    if (t < nt) {
                        acc[t] += u0*xp[0] + u1*xp[1] + u2*xp[2] + u3*xp[3] + u4*xp[4] + u5*xp[5] + u6*xp[6] + u7*xp[7];
                        xp += in_stride;
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 8; t++) {
            if (t < nt) {
                float s = ds_warp_sum(acc[t]);
                if (lane == 0) out[(size_t)(tb + t) * (size_t)eff_out_stride + (size_t)row] = s;
            }
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t ds_fp4x2_to_bf16x2(uint8_t byte_val, float sc) {
    float v0 = coax_p_dsk_fp4_unit(byte_val & 15u) * sc;
    float v1 = coax_p_dsk_fp4_unit((byte_val >> 4) & 15u) * sc;
    return ds_f32x2_pack_bf16(v0, v1);
}

static __device__ __forceinline__ void ds_smem_tc_wo_a_token_major(
    int grp, int r_loc0, int o_groups, int o_lora, int g_cols, int out_stride,
    int tb, int nt, int qtype, const uint16_t * __restrict__ w_u16,
    const uint8_t * __restrict__ scales, const float * __restrict__ x, float * __restrict__ out,
    DsTile8Smem16 &sm
) {
    int rows = o_groups * o_lora;
    int eff_out_stride = (out_stride > 0) ? out_stride : rows;
    if (nt <= 0 || grp < 0 || grp >= o_groups || r_loc0 >= o_lora) return;
    if (!((qtype == 101 || qtype == 100 || qtype == 30) && (g_cols & 255) == 0)) {
        ds_wo_a_strided_fallback_cta(grp, r_loc0, o_groups, o_lora, g_cols, eff_out_stride, tb, nt, qtype, w_u16, scales, x, out);
        return;
    }
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int gid = lane >> 2, t4 = lane & 3, r0_s = gid, r1_s = gid + 8;
    int r_cta = grp * o_lora + r_loc0;
    int r_end = grp * o_lora + o_lora;
    int r0_g = r_cta + r0_s, r1_g = r_cta + r1_s;
    int in_stride = o_groups * g_cols;
    int grp_off = grp * g_cols;
    const uint8_t * __restrict__ w_u8 = reinterpret_cast<const uint8_t *>(w_u16);
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    if (qtype == 101) {
        size_t s_cols = (size_t)(g_cols >> 5);
        for (int k_base = 0; k_base < g_cols; k_base += 256) {
            #pragma unroll
            for (int p = 0; p < 2; p++) {
                int lidx = p * 128 + tid, rs = lidx >> 4, c16 = (lidx & 15) << 4, gr = r_cta + rs;
                ds_cp_async16(&sm.w[rs][c16], w_u8 + (size_t)gr * (size_t)g_cols + k_base + c16, gr < r_end);
            }
            asm volatile("cp.async.commit_group;\n");
            for (int tk = 0; tk < nt; tk++) {
                float2 xv = __ldg(reinterpret_cast<const float2 *>(x + (size_t)(tb + tk) * in_stride + grp_off + k_base + tid * 2));
                sm.x[tk][tid] = ds_f32x2_pack_bf16(xv.x, xv.y);
            }
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            #pragma unroll
            for (int sub = 0; sub < 4; sub++) {
                int ko = sg * 64 + sub * 16, xb = sg * 32 + sub * 8 + t4;
                size_t sc_col = (size_t)((k_base + ko) >> 5);
                float sc0 = (r0_g < r_end) ? ds_fast_ue8m0(__ldg(&scales[(size_t)(r0_g >> 5) * s_cols + sc_col])) : 0.f;
                float sc1 = (r1_g < r_end) ? ds_fast_ue8m0(__ldg(&scales[(size_t)(r1_g >> 5) * s_cols + sc_col])) : 0.f;
                uint32_t b0 = (gid < nt) ? sm.x[gid][xb] : 0u, b1 = (gid < nt) ? sm.x[gid][xb + 4] : 0u;
                uint32_t a0 = ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sm.w[r0_s][ko + t4 * 2]), sc0);
                uint32_t a2 = ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sm.w[r0_s][ko + t4 * 2 + 8]), sc0);
                uint32_t a1 = ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sm.w[r1_s][ko + t4 * 2]), sc1);
                uint32_t a3 = ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sm.w[r1_s][ko + t4 * 2 + 8]), sc1);
                ds_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            __syncthreads();
        }
    } else if (qtype == 100) {
        size_t s_cols = (size_t)(g_cols >> 5);
        size_t w_rb = (size_t)(g_cols >> 1);
        for (int k_base = 0; k_base < g_cols; k_base += 256) {
            int rs = tid >> 3, c16 = (tid & 7) << 4, gr = r_cta + rs;
            ds_cp_async16(&sm.w[rs][c16], w_u8 + (size_t)gr * w_rb + (size_t)(k_base >> 1) + c16, gr < r_end);
            asm volatile("cp.async.commit_group;\n");
            for (int tk = 0; tk < nt; tk++) {
                float2 xv = __ldg(reinterpret_cast<const float2 *>(x + (size_t)(tb + tk) * in_stride + grp_off + k_base + tid * 2));
                sm.x[tk][tid] = ds_f32x2_pack_bf16(xv.x, xv.y);
            }
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            #pragma unroll
            for (int sub = 0; sub < 4; sub++) {
                int ko = sg * 64 + sub * 16, xb = sg * 32 + sub * 8 + t4;
                size_t sc_col = (size_t)((k_base + ko) >> 5);
                float sc0 = (r0_g < r_end) ? ds_fast_ue8m0(__ldg(&scales[(size_t)r0_g * s_cols + sc_col])) : 0.f;
                float sc1 = (r1_g < r_end) ? ds_fast_ue8m0(__ldg(&scales[(size_t)r1_g * s_cols + sc_col])) : 0.f;
                int bo = (ko >> 1) + t4;
                uint32_t b0 = (gid < nt) ? sm.x[gid][xb] : 0u, b1 = (gid < nt) ? sm.x[gid][xb + 4] : 0u;
                uint32_t a0 = ds_fp4x2_to_bf16x2(sm.w[r0_s][bo], sc0);
                uint32_t a2 = ds_fp4x2_to_bf16x2(sm.w[r0_s][bo + 4], sc0);
                uint32_t a1 = ds_fp4x2_to_bf16x2(sm.w[r1_s][bo], sc1);
                uint32_t a3 = ds_fp4x2_to_bf16x2(sm.w[r1_s][bo + 4], sc1);
                ds_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            __syncthreads();
        }
    } else {
        for (int k_base = 0; k_base < g_cols; k_base += 256) {
            #pragma unroll
            for (int r_sub = 0; r_sub < 4; r_sub++) {
                int rs = sg * 4 + r_sub, gr = r_cta + rs, c16 = lane << 4;
                ds_cp_async16(&sm.w[rs][c16], w_u8 + ((size_t)gr * (size_t)g_cols + k_base) * 2u + c16, gr < r_end);
            }
            asm volatile("cp.async.commit_group;\n");
            for (int tk = 0; tk < nt; tk++) {
                float2 xv = __ldg(reinterpret_cast<const float2 *>(x + (size_t)(tb + tk) * in_stride + grp_off + k_base + tid * 2));
                sm.x[tk][tid] = ds_f32x2_pack_bf16(xv.x, xv.y);
            }
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            #pragma unroll
            for (int sub = 0; sub < 4; sub++) {
                int bo = sg * 128 + sub * 32, xb = sg * 32 + sub * 8 + t4;
                uint32_t b0 = (gid < nt) ? sm.x[gid][xb] : 0u, b1 = (gid < nt) ? sm.x[gid][xb + 4] : 0u;
                uint32_t a0 = *reinterpret_cast<const uint32_t *>(&sm.w[r0_s][bo + t4 * 4]);
                uint32_t a2 = *reinterpret_cast<const uint32_t *>(&sm.w[r0_s][bo + t4 * 4 + 16]);
                uint32_t a1 = *reinterpret_cast<const uint32_t *>(&sm.w[r1_s][bo + t4 * 4]);
                uint32_t a3 = *reinterpret_cast<const uint32_t *>(&sm.w[r1_s][bo + t4 * 4 + 16]);
                ds_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            __syncthreads();
        }
    }
    int tk0 = t4 * 2, tk1 = tk0 + 1;
    sm.red[sg][r0_s][tk0] = d0; sm.red[sg][r0_s][tk1] = d1;
    sm.red[sg][r1_s][tk0] = d2; sm.red[sg][r1_s][tk1] = d3;
    __syncthreads();
    if (sg == 0) {
        float s0 = sm.red[0][r0_s][tk0] + sm.red[1][r0_s][tk0] + sm.red[2][r0_s][tk0] + sm.red[3][r0_s][tk0];
        float s1 = sm.red[0][r0_s][tk1] + sm.red[1][r0_s][tk1] + sm.red[2][r0_s][tk1] + sm.red[3][r0_s][tk1];
        float s2 = sm.red[0][r1_s][tk0] + sm.red[1][r1_s][tk0] + sm.red[2][r1_s][tk0] + sm.red[3][r1_s][tk0];
        float s3 = sm.red[0][r1_s][tk1] + sm.red[1][r1_s][tk1] + sm.red[2][r1_s][tk1] + sm.red[3][r1_s][tk1];
        if (r0_g < r_end) {
            if (tk0 < nt) out[(size_t)(tb + tk0) * eff_out_stride + r0_g] = s0;
            if (tk1 < nt) out[(size_t)(tb + tk1) * eff_out_stride + r0_g] = s1;
        }
        if (r1_g < r_end) {
            if (tk0 < nt) out[(size_t)(tb + tk0) * eff_out_stride + r1_g] = s2;
            if (tk1 < nt) out[(size_t)(tb + tk1) * eff_out_stride + r1_g] = s3;
        }
    }
}
#endif

static __device__ __noinline__ void ds_fast_quant_iq3s_to_iq2s(
    int item, int rows, const uint16_t * __restrict__ src_w,
    const uint32_t * __restrict__ grids, uint16_t * __restrict__ dst_w
) {
    __shared__ uint32_t sh_grid[2048];
    __shared__ float sh_x[256], sh_wmax[8], sh_be[512];
    __shared__ uint16_t sh_bg[512], sh_qh8[8], sh_sc8[8];
    int tid = (int)threadIdx.x;
    for (int k = 0; k < 8; k++) sh_grid[tid + k * 256] = grids[1536 + tid + k * 256];
    float xv = 0.0f;
    if (item < rows) {
        const uint8_t *wb = reinterpret_cast<const uint8_t *>(src_w) + (size_t)item * 110u;
        int sub32 = tid >> 3, m = tid & 7, ib32 = sub32 >> 2, l = sub32 & 3;
        uint16_t dh_in = *reinterpret_cast<const uint16_t *>(wb);
        float d_in = __half2float(*reinterpret_cast<const __half *>(&dh_in));
        uint32_t sc_b = wb[106 + (ib32 >> 1)], sn_in = (ib32 & 1) ? (sc_b >> 4) : (sc_b & 15u);
        float db_in = d_in * (float)(1 + 2 * (int)sn_in);
        uint32_t qhb = wb[66 + ib32], qs = wb[2 + sub32 * 2 + (m < 4 ? 0 : 1)];
        uint32_t hb = (m < 4) ? ((qhb << (8 - 2 * l)) & 256u) : ((qhb << (7 - 2 * l)) & 256u);
        float mag = (float)((grids[3840 + (qs | hb)] >> (8 * (m & 3))) & 255u);
        xv = ((wb[74 + sub32] >> m) & 1u) ? -(db_in * mag) : (db_in * mag);
        sh_x[tid] = xv;
    }
    float wmx = ds_warp_max(fabsf(xv));
    if ((tid & 31) == 0) sh_wmax[tid >> 5] = wmx;
    __syncthreads();
    if (item >= rows) return;
    float amax = 0.0f;
    for (int k = 0; k < 8; k++) amax = fmaxf(amax, sh_wmax[k]);
    __half dh = __float2half_rn(amax / 166.625f);
    uint16_t dh_u = *reinterpret_cast<uint16_t *>(&dh);
    float d = __half2float(dh);
    size_t dst_hw = (size_t)item * 41u;
    if (d == 0.0f) { if (tid < 41) dst_w[dst_hw + (size_t)tid] = 0; return; }
    int sub8 = tid >> 3, lane8 = tid & 7, b8 = sub8 * 8;
    float ax0 = fabsf(sh_x[b8+0]), ax1 = fabsf(sh_x[b8+1]), ax2 = fabsf(sh_x[b8+2]), ax3 = fabsf(sh_x[b8+3]);
    float ax4 = fabsf(sh_x[b8+4]), ax5 = fabsf(sh_x[b8+5]), ax6 = fabsf(sh_x[b8+6]), ax7 = fabsf(sh_x[b8+7]);
    float db_sn[16], be[16]; uint16_t bg[16];
    for (int sn = 0; sn < 16; sn++) { db_sn[sn] = d * (0.5f + (float)sn) * 0.25f; be[sn] = 1e38f; bg[sn] = 0u; }
    for (int g = lane8 * 128; g < lane8 * 128 + 128; g++) {
        uint2 glh = *reinterpret_cast<const uint2 *>(&sh_grid[g * 2]);
        float g0 = (float)(glh.x & 255u), g1 = (float)((glh.x >> 8) & 255u), g2 = (float)((glh.x >> 16) & 255u), g3 = (float)(glh.x >> 24);
        float g4 = (float)(glh.y & 255u), g5 = (float)((glh.y >> 8) & 255u), g6 = (float)((glh.y >> 16) & 255u), g7 = (float)(glh.y >> 24);
        float pg = ax0*g0 + ax1*g1 + ax2*g2 + ax3*g3 + ax4*g4 + ax5*g5 + ax6*g6 + ax7*g7;
        float ng = g0*g0 + g1*g1 + g2*g2 + g3*g3 + g4*g4 + g5*g5 + g6*g6 + g7*g7;
        #pragma unroll
        for (int sn = 0; sn < 16; sn++) {
            float e = db_sn[sn] * (db_sn[sn] * ng - 2.0f * pg);
            if (e < be[sn]) { be[sn] = e; bg[sn] = (uint16_t)g; }
        }
    }
    for (int sn = 0; sn < 16; sn++) {
        for (int off = 4; off >= 1; off >>= 1) {
            float oe = __shfl_xor_sync(0xffffffffu, be[sn], off);
            uint32_t og = __shfl_xor_sync(0xffffffffu, (uint32_t)bg[sn], off);
            if (oe < be[sn] || (oe == be[sn] && og < (uint32_t)bg[sn])) { be[sn] = oe; bg[sn] = (uint16_t)og; }
        }
        if (lane8 == 0) { sh_be[sub8 * 16 + sn] = be[sn]; sh_bg[sub8 * 16 + sn] = bg[sn]; }
    }
    __syncthreads();
    if (tid < 8) {
        if (tid == 0) dst_w[dst_hw] = dh_u;
        uint32_t qh_b = 0u, sc_b = 0u;
        for (int h = 0; h < 2; h++) {
            int b16_i = tid * 2 + h, b16 = b16_i * 16, s8 = b16_i * 2;
            uint32_t s0 = 0u, s1 = 0u, bsn = 0u; float btot = 1e38f;
            for (int j = 0; j < 8; j++) { if (sh_x[b16 + j] < 0.0f) s0 |= 1u << j; if (sh_x[b16 + 8 + j] < 0.0f) s1 |= 1u << j; }
            for (int sn = 0; sn < 16; sn++) { float t = sh_be[s8*16+sn] + sh_be[(s8+1)*16+sn]; if (t < btot) { btot = t; bsn = (uint32_t)sn; } }
            uint32_t g0 = sh_bg[s8*16+bsn], g1 = sh_bg[(s8+1)*16+bsn];
            dst_w[dst_hw + 1 + b16_i] = (uint16_t)((g0 & 255u) | ((g1 & 255u) << 8));
            dst_w[dst_hw + 17 + b16_i] = (uint16_t)(s0 | (s1 << 8));
            qh_b |= (((g0 >> 8) & 3u) << (4 * h)) | (((g1 >> 8) & 3u) << (4 * h + 2));
            sc_b |= bsn << (4 * h);
        }
        sh_qh8[tid] = (uint16_t)qh_b; sh_sc8[tid] = (uint16_t)sc_b;
    }
    __syncthreads();
    if (tid < 4) {
        dst_w[dst_hw + 33 + tid] = (uint16_t)(sh_qh8[tid * 2] | (sh_qh8[tid * 2 + 1] << 8));
        dst_w[dst_hw + 37 + tid] = (uint16_t)(sh_sc8[tid * 2] | (sh_sc8[tid * 2 + 1] << 8));
    }
}

#endif /* PSIONIC_DEEPSEEK_CUDA_FAST_CUH */
