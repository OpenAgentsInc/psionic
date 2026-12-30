// Native Apple Silicon Metal 4 W8A8 INT8 (`mpp::tensor_ops::matmul2d` + static-extent `HD=64` FlashAttention)
// and Metal 3.1 `simdgroup_matrix` compute shaders for `zealot-gate-96m-q8-v1`
// (`D=768, L=16, H=12, HKV=2, HD=64, F=1280`, `state_sees_no_questions` `<|cand|>` isolation,
// adjacent-pair 1D RoPE, QK-RMSNorm, `x0` value skip, Sigmoid Attention Output Gate, and 26-row multi-head readout).
#include <metal_stdlib>
using namespace metal;

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

struct ZgEmbedParams {
    uint T;
    uint T_pad;
    float eps;
};

struct ZgNormI8Params {
    uint T;
    uint T_pad;
    float eps;
    float loop_scale;
    uint has_res;
    uint out_f32_only;
};

struct ZgGemmParams {
    uint T_pad;
    uint N;
    uint K;
    uint K_stride; // row stride of W in bytes (== K normally; == 1280 for MatFormer m_g=640 wfd)
};

struct ZgQkvRopeParams {
    uint T;
    uint T_pad;
    float eps;
    float x0_alpha;
    float q_attn_scale; // (1/sqrt(64)) * log2(e) for exp2 FlashAttention, or (1/sqrt(64)) for M3
};

struct ZgAttnParams {
    uint T;
    uint T_pad;
    uint state_len;
    uint window;
    uint is_global;
};

struct ZgSwigluParams {
    uint T;
    uint T_pad;
    uint ffn_dim; // 1280 (full) or 640 (MatFormer half-FFN)
};

// 1. Gather symmetric FeZealotQ8 embedding [T_pad, 768] -> float x_f32 [T_pad, 768] + float x0_f32 [T_pad, 768] + half x0_kv_h [T_pad, 128].
kernel void zg_embed(
    device const int8_t  *emb_codes  [[buffer(0)]],
    device const float   *emb_scales [[buffer(1)]],
    device const int32_t *token_ids  [[buffer(2)]],
    device float         *x_f32      [[buffer(3)]],
    device half          *x0_kv_h    [[buffer(4)]],
    device float         *x0_f32     [[buffer(5)]],
    constant ZgEmbedParams &p        [[buffer(6)]],
    uint gid                         [[thread_position_in_grid]]
) {
    uint total = p.T_pad * 768u;
    if (gid >= total) return;
    uint t = gid / 768u;
    uint d = gid - t * 768u;
    float val = 0.0f;
    if (t < p.T) {
        int32_t tid = token_ids[t];
        if (tid >= 0 && tid < 32768) {
            float sc = emb_scales[tid];
            int8_t qc = emb_codes[(ulong)tid * 768u + d];
            val = float(qc) * sc;
        }
    }
    x_f32[gid]  = val;
    x0_f32[gid] = val;
    if (d < 128u) {
        x0_kv_h[(ulong)t * 128u + d] = half(clamp(val, -65500.0f, 65500.0f));
    }
}

// 1B. Fused gather FeZealotQ8 embedding + x0/x0_kv_h + Layer-0 RMSNorm(768) + symmetric [-127, 127] int8 quant (192 threads/TG).
kernel void zg_embed_norm_i8(
    device const int8_t  *emb_codes  [[buffer(0)]],
    device const float   *emb_scales [[buffer(1)]],
    device const int32_t *token_ids  [[buffer(2)]],
    device const float   *gain0      [[buffer(3)]],
    device float         *x_f32      [[buffer(4)]],
    device half          *x0_kv_h    [[buffer(5)]],
    device float         *x0_f32     [[buffer(6)]],
    device int8_t        *out_i8     [[buffer(7)]],
    device float         *out_sc     [[buffer(8)]],
    constant ZgEmbedParams &p        [[buffer(9)]],
    device int8_t        *act1280_i8 [[buffer(10)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]]
) {
    if (tg_id >= p.T_pad) return;
    ulong base = (ulong)tg_id * 768u;
    if (tg_id >= p.T) {
        if (tid < 192u) {
            ((device float4 *)(x_f32 + base))[tid]  = float4(0.0f);
            ((device float4 *)(x0_f32 + base))[tid] = float4(0.0f);
            ((device char4 *)(out_i8 + base))[tid]  = char4(0);
            ((device char4 *)(act1280_i8 + (ulong)tg_id * 640u))[tid < 160u ? tid : 0u] = char4(0);
            if (tid < 32u) ((device half4 *)(x0_kv_h + (ulong)tg_id * 128u))[tid] = half4(0.0h);
        }
        for (uint i = tid; i < 320u; i += 192u) {
            ((device char4 *)(act1280_i8 + (ulong)tg_id * 1280u))[i] = char4(0);
        }
        if (tid == 0u) out_sc[tg_id] = 0.0f;
        return;
    }

    threadgroup float s_red[10];
    float4 v = float4(0.0f);
    float local_sq = 0.0f;
    if (tid < 192u) {
        int32_t tok = token_ids[tg_id];
        if (tok >= 0 && tok < 32768) {
            float sc = emb_scales[tok];
            char4 qc = ((device const char4 *)(emb_codes + (ulong)tok * 768u))[tid];
            v = float4(qc) * sc;
        }
        ((device float4 *)(x_f32 + base))[tid]  = v;
        ((device float4 *)(x0_f32 + base))[tid] = v;
        if (tid < 32u) {
            ((device half4 *)(x0_kv_h + (ulong)tg_id * 128u))[tid] = half4(clamp(v, -65500.0f, 65500.0f));
        }
        local_sq = dot(v, v);
    }
    float wsq = simd_sum(local_sq);
    uint wid = tid >> 5;
    uint lid = tid & 31u;
    if (lid == 0u) s_red[wid] = wsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5];
        s_red[8] = fast::rsqrt(tot * (1.0f / 768.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_red[8];

    float4 nv = float4(0.0f);
    float local_max = 0.0f;
    if (tid < 192u) {
        nv = v * (inv * ((device const float4 *)gain0)[tid]);
        float4 av = fabs(nv);
        local_max = max(max(av.x, av.y), max(av.z, av.w));
    }
    float wmax = simd_max(local_max);
    if (lid == 0u) s_red[wid] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float amax = max(max(s_red[0], s_red[1]), max(max(s_red[2], s_red[3]), max(s_red[4], s_red[5])));
        float sc = amax * (1.0f / 127.0f);
        out_sc[tg_id] = sc;
        s_red[9] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 192u) {
        float inv_sc = s_red[9];
        ((device char4 *)(out_i8 + base))[tid] = char4(int4(clamp(rint(nv * inv_sc), -127.0f, 127.0f)));
    }
}

// 2. Register-resident fused (optional int32 residual add + optional L6..L9 loop x0 injection) + RMSNorm(768) + dynamic symmetric [-127, 127] int8 quant.
// 192 threads/TG (6 simdgroups), D=768 => EVERY thread holds EXACTLY ONE float4 in registers (0 idle warps!).
kernel void zg_res_rmsnorm_i8(
    device float          *x_f32     [[buffer(0)]],
    device const int32_t  *res_i32   [[buffer(1)]],
    device const float    *res_x_sc  [[buffer(2)]],
    device const float    *res_w_sc  [[buffer(3)]],
    device const float    *gain      [[buffer(4)]],
    device float          *out_f32   [[buffer(5)]],
    device int8_t         *out_i8    [[buffer(6)]],
    device float          *out_sc    [[buffer(7)]],
    device const float    *x0_f32    [[buffer(8)]],
    constant ZgNormI8Params &p       [[buffer(9)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]]
) {
    if (tg_id >= p.T_pad) return;
    ulong base = (ulong)tg_id * 768u;
    if (tg_id >= p.T) {
        if (tid < 192u) {
            if (p.out_f32_only == 0u) ((device char4 *)(out_i8 + base))[tid] = char4(0);
            else ((device float4 *)(out_f32 + base))[tid] = float4(0.0f);
        }
        if (tid == 0u && p.out_f32_only == 0u) out_sc[tg_id] = 0.0f;
        return;
    }

    threadgroup float s_red[10];
    float4 v = float4(0.0f);
    float local_sq = 0.0f;
    if (tid < 192u) {
        device float4 *x4 = (device float4 *)(x_f32 + base);
        v = x4[tid];
        if (p.has_res != 0u) {
            float rxs = res_x_sc[tg_id];
            int4 r4 = ((device const int4 *)(res_i32 + base))[tid];
            float4 ws4 = ((device const float4 *)res_w_sc)[tid];
            v += float4(r4) * (ws4 * rxs);
            if (p.loop_scale != 0.0f) {
                v += p.loop_scale * ((device const float4 *)(x0_f32 + base))[tid];
            }
            x4[tid] = v;
        }
        local_sq = dot(v, v);
    }
    float wsq = simd_sum(local_sq);
    uint wid = tid >> 5;
    uint lid = tid & 31u;
    if (lid == 0u) s_red[wid] = wsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5];
        s_red[8] = fast::rsqrt(tot * (1.0f / 768.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_red[8];

    float4 nv = float4(0.0f);
    float local_max = 0.0f;
    if (tid < 192u) {
        float4 g4 = ((device const float4 *)gain)[tid];
        nv = v * (inv * g4);
        if (p.out_f32_only != 0u) {
            ((device float4 *)(out_f32 + base))[tid] = nv;
        } else {
            float4 av = fabs(nv);
            local_max = max(max(av.x, av.y), max(av.z, av.w));
        }
    }
    if (p.out_f32_only != 0u) return;

    float wmax = simd_max(local_max);
    if (lid == 0u) s_red[wid] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float amax = max(max(s_red[0], s_red[1]), max(max(s_red[2], s_red[3]), max(s_red[4], s_red[5])));
        float sc = amax * (1.0f / 127.0f);
        out_sc[tg_id] = sc;
        s_red[9] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 192u) {
        float inv_sc = s_red[9];
        float4 qf = clamp(rint(nv * inv_sc), -127.0f, 127.0f);
        ((device char4 *)(out_i8 + base))[tid] = char4(int4(qf));
    }
}

#if __METAL_VERSION__ >= 400
// 3A. Metal 4 Neural Accelerator native INT8 GEMM: Y_i32[T_pad, N] = X_i8[T_pad, K] @ W_i8[N, K]^T (64x64 SG4).
// Supports strided W (K_stride >= K) for zero-copy MatFormer m_g=640 slicing of wfd_i8 [768, 1280]!
kernel void zg_gemm_m4_i8_64x64(
    device const int8_t   *X  [[buffer(0)]],
    device const int8_t   *W  [[buffer(1)]],
    device int32_t        *Y  [[buffer(2)]],
    constant ZgGemmParams &p  [[buffer(3)]],
    uint2 gid                 [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    uint row0 = gid.y * 64u;
    uint col0 = gid.x * 64u;
    if (row0 >= p.T_pad || col0 >= p.N) return;
    int K = int(p.K);
    int Ks = int(p.K_stride);
    int N = int(p.N);
    auto tX = tensor<device int8_t, extents<int32_t, dynamic_extent, 64>, tensor_inline>(
        (device int8_t *)(X + (ulong)row0 * p.K),
        extents<int32_t, dynamic_extent, 64>(K),
        array<int32_t, 2>({1, K})
    );
    auto tW = tensor<device int8_t, extents<int32_t, dynamic_extent, 64>, tensor_inline>(
        (device int8_t *)(W + (ulong)col0 * p.K_stride),
        extents<int32_t, dynamic_extent, 64>(K),
        array<int32_t, 2>({1, Ks})
    );
    auto tC = tensor<device int32_t, extents<int32_t, 64, 64>, tensor_inline>(
        Y + (ulong)row0 * p.N + col0,
        extents<int32_t, 64, 64>(),
        array<int32_t, 2>({1, N})
    );
    constexpr auto d = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, true, false
    );
    matmul2d<d, execution_simdgroups<4>> op;
    op.run(tX, tW, tC);
}

// 3A-fused. Metal 4 32x64 INT8 QKVG GEMM (`K=768, N=1088`, 17 head tiles of 64 cols x 32 rows -> 34 TGs at T_pad=64!)
// fused in 8 KB threadgroup SRAM with QK-RMSNorm(64) + adjacent-pair 1D RoPE + x0_alpha V-skip + 12-head Sigmoid gate!
kernel void zg_gemm_m4_qkvg_rope_32x64(
    device const int8_t   *X        [[buffer(0)]],
    device const int8_t   *W        [[buffer(1)]], // [1088, 768]
    device const float    *X_sc     [[buffer(2)]],
    device const float    *W_sc     [[buffer(3)]], // [1036]
    device const float    *rms_q    [[buffer(4)]], // [64]
    device const float    *rms_k    [[buffer(5)]], // [64]
    device const half     *x0_kv_h  [[buffer(6)]], // [T_pad, 128]
    device const int32_t  *pos_ids  [[buffer(7)]],
    device const float    *inv_freq [[buffer(8)]], // [32]
    device half           *Q_out    [[buffer(9)]], // [12, T_pad, 64]
    device half           *K_out    [[buffer(10)]],// [2, T_pad, 64]
    device half           *V_out    [[buffer(11)]],// [2, T_pad, 64]
    device half           *gate_sig [[buffer(12)]],// [T_pad, 12]
    constant ZgQkvRopeParams &p     [[buffer(13)]],
    uint2 gid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint hh   = gid.x; // 0..11 = Q, 12..13 = K, 14..15 = V, 16 = gate12
    uint row0 = gid.y * 32u;
    uint col0 = hh * 64u;
    if (row0 >= p.T_pad || hh >= 17u) return;

    threadgroup int32_t sY[32 * 64];
    auto tX = tensor<device int8_t, extents<int32_t, 768, 32>, tensor_inline>(
        (device int8_t *)(X + (ulong)row0 * 768u),
        extents<int32_t, 768, 32>(),
        array<int32_t, 2>({1, 768})
    );
    auto tW = tensor<device int8_t, extents<int32_t, 768, 64>, tensor_inline>(
        (device int8_t *)(W + (ulong)col0 * 768u),
        extents<int32_t, 768, 64>(),
        array<int32_t, 2>({1, 768})
    );
    auto tS = tensor<threadgroup int32_t, extents<int32_t, 64, 32>, tensor_inline>(
        sY,
        extents<int32_t, 64, 32>(),
        array<int32_t, 2>({1, 64})
    );
    constexpr auto d = matmul2d_descriptor(32, 64, 768, false, true, false);
    matmul2d<d, execution_simdgroups<2>> op;
    op.run(tX, tW, tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint wid  = tid >> 5;
    uint lane = tid & 31u;
    uint c0   = lane * 2u;
    uint c1   = c0 + 1u;
    if (wid >= 2u) return;

    if (hh == 16u) {
        for (uint r = wid * 16u; r < wid * 16u + 16u; r++) {
            uint t = row0 + r;
            if (t >= p.T_pad) break;
            if (lane < 12u) {
                if (t >= p.T) {
                    gate_sig[(ulong)t * 12u + lane] = half(0.0h);
                } else {
                    float g = clamp(float(sY[r * 64u + lane]) * (X_sc[t] * W_sc[1024u + lane]), -80.0f, 80.0f);
                    gate_sig[(ulong)t * 12u + lane] = half(1.0f / (1.0f + exp(-g)));
                }
            }
        }
        return;
    }

    float wsc0 = W_sc[col0 + c0];
    float wsc1 = W_sc[col0 + c1];
    float gn0  = (hh < 12u) ? rms_q[c0] : ((hh < 14u) ? rms_k[c0] : 0.0f);
    float gn1  = (hh < 12u) ? rms_q[c1] : ((hh < 14u) ? rms_k[c1] : 0.0f);
    float invf = inv_freq[lane];

    for (uint r = wid * 16u; r < wid * 16u + 16u; r++) {
        uint t = row0 + r;
        if (t >= p.T_pad) break;
        if (t >= p.T) {
            if (hh < 12u) {
                ulong o = ((ulong)hh * p.T_pad + t) * 64u + c0;
                Q_out[o] = half(0.0h); Q_out[o + 1u] = half(0.0h);
            } else if (hh < 14u) {
                ulong o = ((ulong)(hh - 12u) * p.T_pad + t) * 64u + c0;
                K_out[o] = half(0.0h); K_out[o + 1u] = half(0.0h);
            } else {
                ulong o = ((ulong)(hh - 14u) * p.T_pad + t) * 64u + c0;
                V_out[o] = half(0.0h); V_out[o + 1u] = half(0.0h);
            }
            continue;
        }
        float xs = X_sc[t];
        float v0 = float(sY[r * 64u + c0]) * (xs * wsc0);
        float v1 = float(sY[r * 64u + c1]) * (xs * wsc1);
        if (hh >= 14u) {
            uint vh = hh - 14u;
            ulong x0_idx = (ulong)t * 128u + vh * 64u + c0;
            v0 += p.x0_alpha * float(x0_kv_h[x0_idx]);
            v1 += p.x0_alpha * float(x0_kv_h[x0_idx + 1u]);
            ulong o = ((ulong)vh * p.T_pad + t) * 64u + c0;
            V_out[o]      = half(clamp(v0, -65500.0f, 65500.0f));
            V_out[o + 1u] = half(clamp(v1, -65500.0f, 65500.0f));
        } else {
            float sq = simd_sum(v0 * v0 + v1 * v1);
            float inv = fast::rsqrt(sq * (1.0f / 64.0f) + p.eps);
            v0 *= inv * gn0;
            v1 *= inv * gn1;
            float ang = float(pos_ids[t]) * invf;
            float cs;
            float sn = fast::sincos(ang, cs);
            float r0 = v0 * cs - v1 * sn;
            float r1 = v0 * sn + v1 * cs;
            if (hh < 12u) {
                ulong o = ((ulong)hh * p.T_pad + t) * 64u + c0;
                Q_out[o]      = half(r0 * p.q_attn_scale);
                Q_out[o + 1u] = half(r1 * p.q_attn_scale);
            } else {
                uint kh = hh - 12u;
                ulong o = ((ulong)kh * p.T_pad + t) * 64u + c0;
                K_out[o]      = half(r0);
                K_out[o + 1u] = half(r1);
            }
        }
    }
}

// 3A-thin. Metal 4 64x32 SG2 tile for small-T (T_pad <= 128) where 64x64 under-fills wide GPUs (e.g. 12 TGs on 40 cores).
kernel void zg_gemm_m4_i8_64x32(
    device const int8_t   *X  [[buffer(0)]],
    device const int8_t   *W  [[buffer(1)]],
    device int32_t        *Y  [[buffer(2)]],
    constant ZgGemmParams &p  [[buffer(3)]],
    uint2 gid                 [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    uint row0 = gid.y * 64u;
    uint col0 = gid.x * 32u;
    if (row0 >= p.T_pad || col0 >= p.N) return;
    int N = int(p.N);
    auto tC = tensor<device int32_t, extents<int32_t, 32, 64>, tensor_inline>(
        Y + (ulong)row0 * p.N + col0,
        extents<int32_t, 32, 64>(),
        array<int32_t, 2>({1, N})
    );
    if (p.K == 768u && p.K_stride == 768u) {
        auto tX7 = tensor<device int8_t, extents<int32_t, 768, 64>, tensor_inline>((device int8_t *)(X + (ulong)row0 * 768u), extents<int32_t, 768, 64>(), array<int32_t, 2>({1, 768}));
        auto tW7 = tensor<device int8_t, extents<int32_t, 768, 32>, tensor_inline>((device int8_t *)(W + (ulong)col0 * 768u), extents<int32_t, 768, 32>(), array<int32_t, 2>({1, 768}));
        constexpr auto d7 = matmul2d_descriptor(64, 32, 768, false, true, false);
        matmul2d<d7, execution_simdgroups<2>> op7;
        op7.run(tX7, tW7, tC);
        return;
    }
    int K = int(p.K);
    int Ks = int(p.K_stride);
    auto tX = tensor<device int8_t, extents<int32_t, dynamic_extent, 64>, tensor_inline>(
        (device int8_t *)(X + (ulong)row0 * p.K),
        extents<int32_t, dynamic_extent, 64>(K),
        array<int32_t, 2>({1, K})
    );
    auto tW = tensor<device int8_t, extents<int32_t, dynamic_extent, 32>, tensor_inline>(
        (device int8_t *)(W + (ulong)col0 * p.K_stride),
        extents<int32_t, dynamic_extent, 32>(K),
        array<int32_t, 2>({1, Ks})
    );
    constexpr auto d = matmul2d_descriptor(
        64, 32, static_cast<int>(dynamic_extent), false, true, false
    );
    matmul2d<d, execution_simdgroups<2>> op;
    op.run(tX, tW, tC);
}

// 3A-ultra-thin. Metal 4 64x16 SG1 tile for small-T + narrow-N (e.g. T_pad=64, N=768 -> 48 TGs >= 40 GPU cores, 0 duplicate W reads!).
kernel void zg_gemm_m4_i8_64x16(
    device const int8_t   *X  [[buffer(0)]],
    device const int8_t   *W  [[buffer(1)]],
    device int32_t        *Y  [[buffer(2)]],
    constant ZgGemmParams &p  [[buffer(3)]],
    uint2 gid                 [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    uint row0 = gid.y * 64u;
    uint col0 = gid.x * 16u;
    if (row0 >= p.T_pad || col0 >= p.N) return;
    int N = int(p.N);
    auto tC = tensor<device int32_t, extents<int32_t, 16, 64>, tensor_inline>(
        Y + (ulong)row0 * p.N + col0,
        extents<int32_t, 16, 64>(),
        array<int32_t, 2>({1, N})
    );
    if (p.K == 768u && p.K_stride == 768u) {
        auto tX7 = tensor<device int8_t, extents<int32_t, 768, 64>, tensor_inline>((device int8_t *)(X + (ulong)row0 * 768u), extents<int32_t, 768, 64>(), array<int32_t, 2>({1, 768}));
        auto tW7 = tensor<device int8_t, extents<int32_t, 768, 16>, tensor_inline>((device int8_t *)(W + (ulong)col0 * 768u), extents<int32_t, 768, 16>(), array<int32_t, 2>({1, 768}));
        constexpr auto d7 = matmul2d_descriptor(64, 16, 768, false, true, false);
        matmul2d<d7, execution_simdgroups<1>> op7;
        op7.run(tX7, tW7, tC);
        return;
    }
    if (p.K == 640u && p.K_stride == 640u) {
        auto tX6 = tensor<device int8_t, extents<int32_t, 640, 64>, tensor_inline>((device int8_t *)(X + (ulong)row0 * 640u), extents<int32_t, 640, 64>(), array<int32_t, 2>({1, 640}));
        auto tW6 = tensor<device int8_t, extents<int32_t, 640, 16>, tensor_inline>((device int8_t *)(W + (ulong)col0 * 640u), extents<int32_t, 640, 16>(), array<int32_t, 2>({1, 640}));
        constexpr auto d6 = matmul2d_descriptor(64, 16, 640, false, true, false);
        matmul2d<d6, execution_simdgroups<1>> op6;
        op6.run(tX6, tW6, tC);
        return;
    }
    if (p.K == 1280u && p.K_stride == 1280u) {
        auto tX12 = tensor<device int8_t, extents<int32_t, 1280, 64>, tensor_inline>((device int8_t *)(X + (ulong)row0 * 1280u), extents<int32_t, 1280, 64>(), array<int32_t, 2>({1, 1280}));
        auto tW12 = tensor<device int8_t, extents<int32_t, 1280, 16>, tensor_inline>((device int8_t *)(W + (ulong)col0 * 1280u), extents<int32_t, 1280, 16>(), array<int32_t, 2>({1, 1280}));
        constexpr auto d12 = matmul2d_descriptor(64, 16, 1280, false, true, false);
        matmul2d<d12, execution_simdgroups<1>> op12;
        op12.run(tX12, tW12, tC);
        return;
    }
    int K = int(p.K);
    int Ks = int(p.K_stride);
    auto tX = tensor<device int8_t, extents<int32_t, dynamic_extent, 64>, tensor_inline>(
        (device int8_t *)(X + (ulong)row0 * p.K),
        extents<int32_t, dynamic_extent, 64>(K),
        array<int32_t, 2>({1, K})
    );
    auto tW = tensor<device int8_t, extents<int32_t, dynamic_extent, 16>, tensor_inline>(
        (device int8_t *)(W + (ulong)col0 * p.K_stride),
        extents<int32_t, dynamic_extent, 16>(K),
        array<int32_t, 2>({1, Ks})
    );
    constexpr auto d = matmul2d_descriptor(
        64, 16, static_cast<int>(dynamic_extent), false, true, false
    );
    matmul2d<d, execution_simdgroups<1>> op;
    op.run(tX, tW, tC);
}

// 3A-mini-thin. Metal 4 32x16 SG1 tile for short prompts (T_pad <= 64, N <= 1280 -> 48..160 TGs across 40 GPU cores).
kernel void zg_gemm_m4_i8_32x16(
    device const int8_t   *X  [[buffer(0)]],
    device const int8_t   *W  [[buffer(1)]],
    device int32_t        *Y  [[buffer(2)]],
    constant ZgGemmParams &p  [[buffer(3)]],
    uint2 gid                 [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    uint row0 = gid.y * 32u;
    uint col0 = gid.x * 16u;
    if (row0 >= p.T_pad || col0 >= p.N) return;
    int N = int(p.N);
    auto tC = tensor<device int32_t, extents<int32_t, 16, 32>, tensor_inline>(
        Y + (ulong)row0 * p.N + col0,
        extents<int32_t, 16, 32>(),
        array<int32_t, 2>({1, N})
    );
    if (p.K == 768u && p.K_stride == 768u) {
        auto tX7 = tensor<device int8_t, extents<int32_t, 768, 32>, tensor_inline>((device int8_t *)(X + (ulong)row0 * 768u), extents<int32_t, 768, 32>(), array<int32_t, 2>({1, 768}));
        auto tW7 = tensor<device int8_t, extents<int32_t, 768, 16>, tensor_inline>((device int8_t *)(W + (ulong)col0 * 768u), extents<int32_t, 768, 16>(), array<int32_t, 2>({1, 768}));
        constexpr auto d7 = matmul2d_descriptor(32, 16, 768, false, true, false);
        matmul2d<d7, execution_simdgroups<1>> op7;
        op7.run(tX7, tW7, tC);
        return;
    }
    if (p.K == 640u && p.K_stride == 640u) {
        auto tX6 = tensor<device int8_t, extents<int32_t, 640, 32>, tensor_inline>((device int8_t *)(X + (ulong)row0 * 640u), extents<int32_t, 640, 32>(), array<int32_t, 2>({1, 640}));
        auto tW6 = tensor<device int8_t, extents<int32_t, 640, 16>, tensor_inline>((device int8_t *)(W + (ulong)col0 * 640u), extents<int32_t, 640, 16>(), array<int32_t, 2>({1, 640}));
        constexpr auto d6 = matmul2d_descriptor(32, 16, 640, false, true, false);
        matmul2d<d6, execution_simdgroups<1>> op6;
        op6.run(tX6, tW6, tC);
        return;
    }
    if (p.K == 1280u && p.K_stride == 1280u) {
        auto tX12 = tensor<device int8_t, extents<int32_t, 1280, 32>, tensor_inline>((device int8_t *)(X + (ulong)row0 * 1280u), extents<int32_t, 1280, 32>(), array<int32_t, 2>({1, 1280}));
        auto tW12 = tensor<device int8_t, extents<int32_t, 1280, 16>, tensor_inline>((device int8_t *)(W + (ulong)col0 * 1280u), extents<int32_t, 1280, 16>(), array<int32_t, 2>({1, 1280}));
        constexpr auto d12 = matmul2d_descriptor(32, 16, 1280, false, true, false);
        matmul2d<d12, execution_simdgroups<1>> op12;
        op12.run(tX12, tW12, tC);
        return;
    }
    int K = int(p.K);
    int Ks = int(p.K_stride);
    auto tX = tensor<device int8_t, extents<int32_t, dynamic_extent, 32>, tensor_inline>(
        (device int8_t *)(X + (ulong)row0 * p.K),
        extents<int32_t, dynamic_extent, 32>(K),
        array<int32_t, 2>({1, K})
    );
    auto tW = tensor<device int8_t, extents<int32_t, dynamic_extent, 16>, tensor_inline>(
        (device int8_t *)(W + (ulong)col0 * p.K_stride),
        extents<int32_t, dynamic_extent, 16>(K),
        array<int32_t, 2>({1, Ks})
    );
    constexpr auto d = matmul2d_descriptor(
        32, 16, static_cast<int>(dynamic_extent), false, true, false
    );
    matmul2d<d, execution_simdgroups<1>> op;
    op.run(tX, tW, tC);
}

// 3A-mini. Metal 4 32x32 SG2 tile for ultra-short prompts (T <= 32, T_pad = 32).
kernel void zg_gemm_m4_i8_32x32(
    device const int8_t   *X  [[buffer(0)]],
    device const int8_t   *W  [[buffer(1)]],
    device int32_t        *Y  [[buffer(2)]],
    constant ZgGemmParams &p  [[buffer(3)]],
    uint2 gid                 [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    uint row0 = gid.y * 32u;
    uint col0 = gid.x * 32u;
    if (row0 >= p.T_pad || col0 >= p.N) return;
    int N = int(p.N);
    auto tC = tensor<device int32_t, extents<int32_t, 32, 32>, tensor_inline>(
        Y + (ulong)row0 * p.N + col0,
        extents<int32_t, 32, 32>(),
        array<int32_t, 2>({1, N})
    );
    if (p.K == 768u && p.K_stride == 768u) {
        auto tX7 = tensor<device int8_t, extents<int32_t, 768, 32>, tensor_inline>((device int8_t *)(X + (ulong)row0 * 768u), extents<int32_t, 768, 32>(), array<int32_t, 2>({1, 768}));
        auto tW7 = tensor<device int8_t, extents<int32_t, 768, 32>, tensor_inline>((device int8_t *)(W + (ulong)col0 * 768u), extents<int32_t, 768, 32>(), array<int32_t, 2>({1, 768}));
        constexpr auto d7 = matmul2d_descriptor(32, 32, 768, false, true, false);
        matmul2d<d7, execution_simdgroups<2>> op7;
        op7.run(tX7, tW7, tC);
        return;
    }
    int K = int(p.K);
    int Ks = int(p.K_stride);
    auto tX = tensor<device int8_t, extents<int32_t, dynamic_extent, 32>, tensor_inline>(
        (device int8_t *)(X + (ulong)row0 * p.K),
        extents<int32_t, dynamic_extent, 32>(K),
        array<int32_t, 2>({1, K})
    );
    auto tW = tensor<device int8_t, extents<int32_t, dynamic_extent, 32>, tensor_inline>(
        (device int8_t *)(W + (ulong)col0 * p.K_stride),
        extents<int32_t, dynamic_extent, 32>(K),
        array<int32_t, 2>({1, Ks})
    );
    constexpr auto d = matmul2d_descriptor(
        32, 32, static_cast<int>(dynamic_extent), false, true, false
    );
    matmul2d<d, execution_simdgroups<2>> op;
    op.run(tX, tW, tC);
}

// 3A-fused-16x64. Metal 4 16x64 SG1 INT8 QKVG GEMM (`K=768, N=1088` -> 68 TGs at T_pad=64 across all 40 GPU cores, 0 TG barrier!).
kernel void zg_gemm_m4_qkvg_rope_16x64(
    device const int8_t   *X        [[buffer(0)]],
    device const int8_t   *W        [[buffer(1)]],
    device const float    *X_sc     [[buffer(2)]],
    device const float    *W_sc     [[buffer(3)]],
    device const float    *rms_q    [[buffer(4)]],
    device const float    *rms_k    [[buffer(5)]],
    device const half     *x0_kv_h  [[buffer(6)]],
    device const int32_t  *pos_ids  [[buffer(7)]],
    device const float    *inv_freq [[buffer(8)]],
    device half           *Q_out    [[buffer(9)]],
    device half           *K_out    [[buffer(10)]],
    device half           *V_out    [[buffer(11)]],
    device half           *gate_sig [[buffer(12)]],
    constant ZgQkvRopeParams &p     [[buffer(13)]],
    uint2 gid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint hh   = gid.x;
    uint row0 = gid.y * 16u;
    uint col0 = hh * 64u;
    if (row0 >= p.T_pad || hh >= 17u) return;

    threadgroup int32_t sY[16 * 64];
    auto tX = tensor<device int8_t, extents<int32_t, 768, 16>, tensor_inline>((device int8_t *)(X + (ulong)row0 * 768u), extents<int32_t, 768, 16>(), array<int32_t, 2>({1, 768}));
    auto tW = tensor<device int8_t, extents<int32_t, 768, 64>, tensor_inline>((device int8_t *)(W + (ulong)col0 * 768u), extents<int32_t, 768, 64>(), array<int32_t, 2>({1, 768}));
    auto tS = tensor<threadgroup int32_t, extents<int32_t, 64, 16>, tensor_inline>(sY, extents<int32_t, 64, 16>(), array<int32_t, 2>({1, 64}));
    constexpr auto d = matmul2d_descriptor(16, 64, 768, false, true, false);
    matmul2d<d, execution_simdgroups<1>> op;
    op.run(tX, tW, tS);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint lane = tid & 31u;
    if (tid >= 32u) return;
    if (hh == 16u) {
        for (uint r = 0u; r < 16u; r++) {
            uint t = row0 + r;
            if (t >= p.T_pad) break;
            if (lane < 12u) {
                if (t >= p.T) gate_sig[(ulong)t * 12u + lane] = half(0.0h);
                else {
                    float g = clamp(float(sY[r * 64u + lane]) * (X_sc[t] * W_sc[1024u + lane]), -80.0f, 80.0f);
                    gate_sig[(ulong)t * 12u + lane] = half(1.0f / (1.0f + exp(-g)));
                }
            }
        }
        return;
    }
    uint c0 = lane * 2u, c1 = c0 + 1u;
    float wsc0 = W_sc[col0 + c0], wsc1 = W_sc[col0 + c1];
    float gn0  = (hh < 12u) ? rms_q[c0] : ((hh < 14u) ? rms_k[c0] : 0.0f);
    float gn1  = (hh < 12u) ? rms_q[c1] : ((hh < 14u) ? rms_k[c1] : 0.0f);
    float invf = inv_freq[lane];
    for (uint r = 0u; r < 16u; r++) {
        uint t = row0 + r;
        if (t >= p.T_pad) break;
        if (t >= p.T) {
            if (hh < 12u) { ulong o = ((ulong)hh * p.T_pad + t) * 64u + c0; Q_out[o] = half(0.0h); Q_out[o + 1u] = half(0.0h); }
            else if (hh < 14u) { ulong o = ((ulong)(hh - 12u) * p.T_pad + t) * 64u + c0; K_out[o] = half(0.0h); K_out[o + 1u] = half(0.0h); }
            else { ulong o = ((ulong)(hh - 14u) * p.T_pad + t) * 64u + c0; V_out[o] = half(0.0h); V_out[o + 1u] = half(0.0h); }
            continue;
        }
        float xs = X_sc[t];
        float v0 = float(sY[r * 64u + c0]) * (xs * wsc0);
        float v1 = float(sY[r * 64u + c1]) * (xs * wsc1);
        if (hh >= 14u) {
            uint vh = hh - 14u;
            ulong x0_idx = (ulong)t * 128u + vh * 64u + c0;
            v0 += p.x0_alpha * float(x0_kv_h[x0_idx]);
            v1 += p.x0_alpha * float(x0_kv_h[x0_idx + 1u]);
            ulong o = ((ulong)vh * p.T_pad + t) * 64u + c0;
            V_out[o] = half(clamp(v0, -65500.0f, 65500.0f)); V_out[o + 1u] = half(clamp(v1, -65500.0f, 65500.0f));
        } else {
            float sq = simd_sum(v0 * v0 + v1 * v1);
            float inv = fast::rsqrt(sq * (1.0f / 64.0f) + p.eps);
            v0 *= inv * gn0; v1 *= inv * gn1;
            float cs, sn = fast::sincos(float(pos_ids[t]) * invf, cs);
            float r0 = v0 * cs - v1 * sn, r1 = v0 * sn + v1 * cs;
            if (hh < 12u) { ulong o = ((ulong)hh * p.T_pad + t) * 64u + c0; Q_out[o] = half(r0 * p.q_attn_scale); Q_out[o + 1u] = half(r1 * p.q_attn_scale); }
            else { ulong o = ((ulong)(hh - 12u) * p.T_pad + t) * 64u + c0; K_out[o] = half(r0); K_out[o + 1u] = half(r1); }
        }
    }
}

// 3A-micro-16x16. Metal 4 16x16 SG1 tile for T_pad <= 64, N <= 1280 (192..320 TGs across 40 GPU cores -> 96..100% core occupancy!).
kernel void zg_gemm_m4_i8_16x16(
    device const int8_t   *X  [[buffer(0)]],
    device const int8_t   *W  [[buffer(1)]],
    device int32_t        *Y  [[buffer(2)]],
    constant ZgGemmParams &p  [[buffer(3)]],
    uint2 gid                 [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    uint row0 = gid.y * 16u, col0 = gid.x * 16u;
    if (row0 >= p.T_pad || col0 >= p.N) return;
    int N = int(p.N);
    auto tC = tensor<device int32_t, extents<int32_t, 16, 16>, tensor_inline>(Y + (ulong)row0 * p.N + col0, extents<int32_t, 16, 16>(), array<int32_t, 2>({1, N}));
    if (p.K == 768u && p.K_stride == 768u) {
        auto tX7 = tensor<device int8_t, extents<int32_t, 768, 16>, tensor_inline>((device int8_t *)(X + (ulong)row0 * 768u), extents<int32_t, 768, 16>(), array<int32_t, 2>({1, 768}));
        auto tW7 = tensor<device int8_t, extents<int32_t, 768, 16>, tensor_inline>((device int8_t *)(W + (ulong)col0 * 768u), extents<int32_t, 768, 16>(), array<int32_t, 2>({1, 768}));
        constexpr auto d7 = matmul2d_descriptor(16, 16, 768, false, true, false);
        matmul2d<d7, execution_simdgroups<1>> op7;
        op7.run(tX7, tW7, tC);
        return;
    }
    if (p.K == 640u && p.K_stride == 640u) {
        auto tX6 = tensor<device int8_t, extents<int32_t, 640, 16>, tensor_inline>((device int8_t *)(X + (ulong)row0 * 640u), extents<int32_t, 640, 16>(), array<int32_t, 2>({1, 640}));
        auto tW6 = tensor<device int8_t, extents<int32_t, 640, 16>, tensor_inline>((device int8_t *)(W + (ulong)col0 * 640u), extents<int32_t, 640, 16>(), array<int32_t, 2>({1, 640}));
        constexpr auto d6 = matmul2d_descriptor(16, 16, 640, false, true, false);
        matmul2d<d6, execution_simdgroups<1>> op6;
        op6.run(tX6, tW6, tC);
        return;
    }
    if (p.K == 1280u && p.K_stride == 1280u) {
        auto tX12 = tensor<device int8_t, extents<int32_t, 1280, 16>, tensor_inline>((device int8_t *)(X + (ulong)row0 * 1280u), extents<int32_t, 1280, 16>(), array<int32_t, 2>({1, 1280}));
        auto tW12 = tensor<device int8_t, extents<int32_t, 1280, 16>, tensor_inline>((device int8_t *)(W + (ulong)col0 * 1280u), extents<int32_t, 1280, 16>(), array<int32_t, 2>({1, 1280}));
        constexpr auto d12 = matmul2d_descriptor(16, 16, 1280, false, true, false);
        matmul2d<d12, execution_simdgroups<1>> op12;
        op12.run(tX12, tW12, tC);
        return;
    }
    int K = int(p.K), Ks = int(p.K_stride);
    auto tX = tensor<device int8_t, extents<int32_t, dynamic_extent, 16>, tensor_inline>((device int8_t *)(X + (ulong)row0 * p.K), extents<int32_t, dynamic_extent, 16>(K), array<int32_t, 2>({1, K}));
    auto tW = tensor<device int8_t, extents<int32_t, dynamic_extent, 16>, tensor_inline>((device int8_t *)(W + (ulong)col0 * p.K_stride), extents<int32_t, dynamic_extent, 16>(K), array<int32_t, 2>({1, Ks}));
    constexpr auto d = matmul2d_descriptor(16, 16, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<d, execution_simdgroups<1>> op;
    op.run(tX, tW, tC);
}

// 3A-micro-16x32. Metal 4 16x32 SG2 tile for T_pad <= 64, N = 2560 (320 TGs = 8 exact waves on 40 GPU cores!).
kernel void zg_gemm_m4_i8_16x32(
    device const int8_t   *X  [[buffer(0)]],
    device const int8_t   *W  [[buffer(1)]],
    device int32_t        *Y  [[buffer(2)]],
    constant ZgGemmParams &p  [[buffer(3)]],
    uint2 gid                 [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    uint row0 = gid.y * 16u, col0 = gid.x * 32u;
    if (row0 >= p.T_pad || col0 >= p.N) return;
    int N = int(p.N);
    auto tC = tensor<device int32_t, extents<int32_t, 32, 16>, tensor_inline>(Y + (ulong)row0 * p.N + col0, extents<int32_t, 32, 16>(), array<int32_t, 2>({1, N}));
    if (p.K == 768u && p.K_stride == 768u) {
        auto tX7 = tensor<device int8_t, extents<int32_t, 768, 16>, tensor_inline>((device int8_t *)(X + (ulong)row0 * 768u), extents<int32_t, 768, 16>(), array<int32_t, 2>({1, 768}));
        auto tW7 = tensor<device int8_t, extents<int32_t, 768, 32>, tensor_inline>((device int8_t *)(W + (ulong)col0 * 768u), extents<int32_t, 768, 32>(), array<int32_t, 2>({1, 768}));
        constexpr auto d7 = matmul2d_descriptor(16, 32, 768, false, true, false);
        matmul2d<d7, execution_simdgroups<2>> op7;
        op7.run(tX7, tW7, tC);
        return;
    }
    int K = int(p.K), Ks = int(p.K_stride);
    auto tX = tensor<device int8_t, extents<int32_t, dynamic_extent, 16>, tensor_inline>((device int8_t *)(X + (ulong)row0 * p.K), extents<int32_t, dynamic_extent, 16>(K), array<int32_t, 2>({1, K}));
    auto tW = tensor<device int8_t, extents<int32_t, dynamic_extent, 32>, tensor_inline>((device int8_t *)(W + (ulong)col0 * p.K_stride), extents<int32_t, dynamic_extent, 32>(K), array<int32_t, 2>({1, Ks}));
    constexpr auto d = matmul2d_descriptor(16, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<d, execution_simdgroups<2>> op;
    op.run(tX, tW, tC);
}
#endif

// 3B. Metal 3.1 `simdgroup_matrix<float, 8, 8>` INT8 GEMM (BM=32, BN=64, BK=32, 128 threads/TG).
// Vectorized char4 global loads (4x fewer load instructions), bank-conflict-free stride-40 SRAM,
// aliased sOut union (8 KB SRAM instead of 14 KB -> higher iPhone GPU occupancy), and strided W for MatFormer m_g=640.
kernel void zg_gemm_m3_i8_tiled(
    device const int8_t   *X  [[buffer(0)]],
    device const int8_t   *W  [[buffer(1)]],
    device int32_t        *Y  [[buffer(2)]],
    constant ZgGemmParams &p  [[buffer(3)]],
    uint2 gid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint sg_row = (sg_id >> 1) * 16u;
    uint sg_col = (sg_id & 1u) * 32u;
    uint row0 = gid.y * 32u;
    uint col0 = gid.x * 64u;
    if (row0 >= p.T_pad || col0 >= p.N) return;

    union TgGemmSmem {
        struct {
            half sX[32 * 40];
            half sW[64 * 40];
        } ab;
        float sOut[32 * 64];
    };
    threadgroup TgGemmSmem smem;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; i++)
        #pragma unroll
        for (uint j = 0; j < 4; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint k4_stride_x = p.K >> 2;
    uint k4_stride_w = p.K_stride >> 2;
    device const char4 *X4 = (device const char4 *)X;
    device const char4 *W4 = (device const char4 *)W;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        uint k0_4 = k0 >> 2;
        // 32 rows x 8 char4 = 256 char4 loads (2 per thread)
        #pragma unroll
        for (uint e = tid; e < 256u; e += 128u) {
            uint r = e >> 3;
            uint c4 = e & 7u;
            char4 v = X4[(ulong)(row0 + r) * k4_stride_x + (k0_4 + c4)];
            threadgroup half4 *dst = (threadgroup half4 *)(smem.ab.sX + r * 40u + (c4 << 2));
            *dst = half4(v);
        }
        // 64 rows x 8 char4 = 512 char4 loads (4 per thread)
        #pragma unroll
        for (uint e = tid; e < 512u; e += 128u) {
            uint r = e >> 3;
            uint c4 = e & 7u;
            char4 v = W4[(ulong)(col0 + r) * k4_stride_w + (k0_4 + c4)];
            threadgroup half4 *dst = (threadgroup half4 *)(smem.ab.sW + r * 40u + (c4 << 2));
            *dst = half4(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 mA[2], mB[4];
        #pragma unroll
        for (uint k = 0; k < 4; k++) {
            #pragma unroll
            for (uint i = 0; i < 2; i++)
                simdgroup_load(mA[i], smem.ab.sX + (sg_row + i * 8u) * 40u + k * 8u, 40u);
            #pragma unroll
            for (uint j = 0; j < 4; j++)
                simdgroup_load(mB[j], smem.ab.sW + (sg_col + j * 8u) * 40u + k * 8u, 40u, ulong2(0), true);
            #pragma unroll
            for (uint i = 0; i < 2; i++)
                #pragma unroll
                for (uint j = 0; j < 4; j++)
                    simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0; i < 2; i++)
        #pragma unroll
        for (uint j = 0; j < 4; j++)
            simdgroup_store(acc[i][j], smem.sOut + (sg_row + i * 8u) * 64u + (sg_col + j * 8u), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device int4 *Y4 = (device int4 *)Y;
    uint n4 = p.N >> 2;
    uint col0_4 = col0 >> 2;
    #pragma unroll
    for (uint e = tid; e < 512u; e += 128u) {
        uint r = e >> 4;
        uint c4 = e & 15u;
        float4 fv = ((threadgroup float4 *)smem.sOut)[e];
        Y4[(ulong)(row0 + r) * n4 + (col0_4 + c4)] = int4(rint(fv));
    }
}

// 3C. Metal 3.1 64x64 `simdgroup_matrix<float, 8, 8>` INT8 GEMM (BM=64, BN=64, BK=32, 128 threads/TG).
// Halves global W reads vs BM=32 for T >= 64 (1 row-tile at T=63, 7 row-tiles at T=432) in only 10 KB SRAM!
kernel void zg_gemm_m3_i8_64x64(
    device const int8_t   *X  [[buffer(0)]],
    device const int8_t   *W  [[buffer(1)]],
    device int32_t        *Y  [[buffer(2)]],
    constant ZgGemmParams &p  [[buffer(3)]],
    uint2 gid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    uint sg_id = tid >> 5;
    uint sg_row = (sg_id >> 1) * 32u;
    uint sg_col = (sg_id & 1u) * 32u;
    uint row0 = gid.y * 64u;
    uint col0 = gid.x * 64u;
    if (row0 >= p.T_pad || col0 >= p.N) return;

    union TgGemm64Smem {
        struct {
            half sX[64 * 40];
            half sW[64 * 40];
        } ab;
        float sOut[32 * 64]; // staged in two 32-row halves -> keeps SRAM at 10 KB!
    };
    threadgroup TgGemm64Smem smem;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; i++)
        #pragma unroll
        for (uint j = 0; j < 4; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint k4_stride_x = p.K >> 2;
    uint k4_stride_w = p.K_stride >> 2;
    device const char4 *X4 = (device const char4 *)X;
    device const char4 *W4 = (device const char4 *)W;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        uint k0_4 = k0 >> 2;
        #pragma unroll
        for (uint e = tid; e < 512u; e += 128u) {
            uint r = e >> 3;
            uint c4 = e & 7u;
            char4 vx = X4[(ulong)(row0 + r) * k4_stride_x + (k0_4 + c4)];
            *((threadgroup half4 *)(smem.ab.sX + r * 40u + (c4 << 2))) = half4(vx);
            char4 vw = W4[(ulong)(col0 + r) * k4_stride_w + (k0_4 + c4)];
            *((threadgroup half4 *)(smem.ab.sW + r * 40u + (c4 << 2))) = half4(vw);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 mA[4], mB[4];
        #pragma unroll
        for (uint k = 0; k < 4; k++) {
            #pragma unroll
            for (uint i = 0; i < 4; i++)
                simdgroup_load(mA[i], smem.ab.sX + (sg_row + i * 8u) * 40u + k * 8u, 40u);
            #pragma unroll
            for (uint j = 0; j < 4; j++)
                simdgroup_load(mB[j], smem.ab.sW + (sg_col + j * 8u) * 40u + k * 8u, 40u, ulong2(0), true);
            #pragma unroll
            for (uint i = 0; i < 4; i++)
                #pragma unroll
                for (uint j = 0; j < 4; j++)
                    simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device int4 *Y4 = (device int4 *)Y;
    uint n4 = p.N >> 2;
    uint col0_4 = col0 >> 2;

    // Stage top 32 rows (sg_id in {0, 1}), then bottom 32 rows (sg_id in {2, 3})
    if (sg_id < 2u) {
        #pragma unroll
        for (uint i = 0; i < 4; i++)
            #pragma unroll
            for (uint j = 0; j < 4; j++)
                simdgroup_store(acc[i][j], smem.sOut + (i * 8u) * 64u + (sg_col + j * 8u), 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint e = tid; e < 512u; e += 128u) {
        uint r = e >> 4;
        uint c4 = e & 15u;
        float4 fv = ((threadgroup float4 *)smem.sOut)[e];
        Y4[(ulong)(row0 + r) * n4 + (col0_4 + c4)] = int4(rint(fv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id >= 2u) {
        #pragma unroll
        for (uint i = 0; i < 4; i++)
            #pragma unroll
            for (uint j = 0; j < 4; j++)
                simdgroup_store(acc[i][j], smem.sOut + (i * 8u) * 64u + (sg_col + j * 8u), 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint e = tid; e < 512u; e += 128u) {
        uint r = e >> 4;
        uint c4 = e & 15u;
        float4 fv = ((threadgroup float4 *)smem.sOut)[e];
        Y4[(ulong)(row0 + 32u + r) * n4 + (col0_4 + c4)] = int4(rint(fv));
    }
}

// 4A. Sigmoid Attention Output Gate [T, 12]: 4 simdgroups (128 threads) compute 4 rows per TG over K=768.
kernel void zg_gate12_i8(
    device const int8_t *act_i8   [[buffer(0)]],
    device const float  *act_sc   [[buffer(1)]],
    device const int8_t *wgate_i8 [[buffer(2)]],
    device const float  *wgate_sc [[buffer(3)]],
    device half         *gate_sig [[buffer(4)]],
    constant uint      &T         [[buffer(5)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint h = gid.x * 4u + sg;
    uint t = gid.y;
    if (t >= T || h >= 12u) return;
    device const char4 *x4 = (device const char4 *)(act_i8 + (ulong)t * 768u);
    device const char4 *w4 = (device const char4 *)(wgate_i8 + (ulong)h * 768u);
    int acc = 0;
    for (uint i = lane; i < 192u; i += 32u) {
        int4 xv = int4(x4[i]);
        int4 wv = int4(w4[i]);
        acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
    }
    int sum = simd_sum(acc);
    if (lane == 0u) {
        float g = clamp(float(sum) * (act_sc[t] * wgate_sc[h]), -80.0f, 80.0f);
        gate_sig[(ulong)t * 12u + h] = half(1.0f / (1.0f + exp(-g)));
    }
}

// 4B. Zero-barrier simdgroup-register QK-RMSNorm(64) + adjacent-pair (2k, 2k+1) 1D RoPE + x0_alpha V-skip + Sigmoid gate12!
// Consumes fused QKVG_i32 [T_pad, 1088] (`0..1023` = QKV, `1024..1035` = 12-head gate)!
kernel void zg_qkv_rmsnorm_rope(
    device const int32_t *QKVG_i32 [[buffer(0)]],
    device const float   *X_sc     [[buffer(1)]],
    device const float   *W_sc     [[buffer(2)]], // [1036]: wq_sc[768], wk_sc[128], wv_sc[128], wgate_sc[12]
    device const float   *rms_q    [[buffer(3)]], // [64]
    device const float   *rms_k    [[buffer(4)]], // [64]
    device const half    *x0_kv_h  [[buffer(5)]], // [T_pad, 128]
    device const int32_t *pos_ids  [[buffer(6)]],
    device const float   *inv_freq [[buffer(7)]], // [32]
    device half          *Q_out    [[buffer(8)]], // [12, T_pad, 64]
    device half          *K_out    [[buffer(9)]], // [2, T_pad, 64]
    device half          *V_out    [[buffer(10)]],// [2, T_pad, 64]
    device half          *gate_sig [[buffer(11)]],// [T_pad, 12]
    constant ZgQkvRopeParams &p    [[buffer(12)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint wid  = tid >> 5;
    uint lane = tid & 31u;
    uint hh   = gid.x * 8u + wid; // 8 warps per TG -> gid.x in {0, 1} covers all 16 QKV heads!
    uint t    = gid.y;
    if (hh >= 16u || t >= p.T_pad) return;
    uint c0 = lane * 2u;
    uint c1 = c0 + 1u;

    if (t >= p.T) {
        if (hh < 12u) {
            ulong o = ((ulong)hh * p.T_pad + t) * 64u + c0;
            Q_out[o] = half(0.0h); Q_out[o + 1u] = half(0.0h);
            if (lane == 0u) gate_sig[(ulong)t * 12u + hh] = half(0.0h);
        } else if (hh < 14u) {
            ulong o = ((ulong)(hh - 12u) * p.T_pad + t) * 64u + c0;
            K_out[o] = half(0.0h); K_out[o + 1u] = half(0.0h);
        } else {
            ulong o = ((ulong)(hh - 14u) * p.T_pad + t) * 64u + c0;
            V_out[o] = half(0.0h); V_out[o + 1u] = half(0.0h);
        }
        return;
    }

    ulong row_in = (ulong)t * 1088u;
    float xs = X_sc[t];
    if (hh < 12u && lane == 0u) {
        float g = clamp(float(QKVG_i32[row_in + 1024u + hh]) * (xs * W_sc[1024u + hh]), -80.0f, 80.0f);
        gate_sig[(ulong)t * 12u + hh] = half(1.0f / (1.0f + exp(-g)));
    }
    uint col = hh * 64u + c0;
    float v0 = float(QKVG_i32[row_in + col])      * (xs * W_sc[col]);
    float v1 = float(QKVG_i32[row_in + col + 1u]) * (xs * W_sc[col + 1u]);

    if (hh >= 14u) {
        uint vh = hh - 14u;
        ulong x0_idx = (ulong)t * 128u + vh * 64u + c0;
        v0 += p.x0_alpha * float(x0_kv_h[x0_idx]);
        v1 += p.x0_alpha * float(x0_kv_h[x0_idx + 1u]);
        ulong o = ((ulong)vh * p.T_pad + t) * 64u + c0;
        V_out[o]      = half(clamp(v0, -65500.0f, 65500.0f));
        V_out[o + 1u] = half(clamp(v1, -65500.0f, 65500.0f));
        return;
    }

    float sq = simd_sum(v0 * v0 + v1 * v1);
    float inv = fast::rsqrt(sq * (1.0f / 64.0f) + p.eps);
    device const float *gn = (hh < 12u) ? rms_q : rms_k;
    v0 *= inv * gn[c0];
    v1 *= inv * gn[c1];

    float ang = float(pos_ids[t]) * inv_freq[lane];
    float cs;
    float sn = fast::sincos(ang, cs);
    float r0 = v0 * cs - v1 * sn;
    float r1 = v0 * sn + v1 * cs;

    if (hh < 12u) {
        ulong o = ((ulong)hh * p.T_pad + t) * 64u + c0;
        Q_out[o]      = half(r0 * p.q_attn_scale);
        Q_out[o + 1u] = half(r1 * p.q_attn_scale);
    } else {
        uint kh = hh - 12u;
        ulong o = ((ulong)kh * p.T_pad + t) * 64u + c0;
        K_out[o]      = half(r0);
        K_out[o + 1u] = half(r1);
    }
}

static inline bool zg_mask_ok(
    int32_t di, int32_t dj,
    int32_t ci, int32_t cj,
    int32_t pi, int32_t pj,
    uint is_glb, uint win, uint ti, uint tj
) {
    if (ti == tj) return true;
    if (di != dj || di <= 0) return false;
    if (cj != 0 && cj != ci) return false;
    if (is_glb != 0u) return true;
    if (ci > 0 && cj == 0 && pj < 5) return true;
    int32_t diff = (pi >= pj) ? (pi - pj) : (pj - pi);
    return uint(diff) <= win;
}

#if __METAL_VERSION__ >= 400
// 5A. Metal 4 static-extent HD=64 FlashAttention (1 head x 32 query tokens x 128 key tile, 4 simdgroups = 128 threads,
// 0% row waste, 0 SRAM Q copy, exact local-window [j_start, j_end) loop bounds, `<|cand|>` isolation, AND fused Sigmoid gate)!
kernel void zg_attn_flash_m4_hd64(
    device const half    *Q        [[buffer(0)]], // [12, T_pad, 64]
    device const half    *K        [[buffer(1)]], // [2, T_pad, 64]
    device const half    *V        [[buffer(2)]], // [2, T_pad, 64]
    device const half    *gate_sig [[buffer(3)]], // [T_pad, 12]
    device const int32_t *doc_ids  [[buffer(4)]],
    device const int32_t *cand_ids [[buffer(5)]],
    device const int32_t *pos_ids  [[buffer(6)]],
    device half          *O_gated  [[buffer(7)]], // [T_pad, 768]
    constant ZgAttnParams &p       [[buffer(8)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint h  = gid.x;
    uint t0 = gid.y * 32u;
    if (h >= 12u || t0 >= p.T) return;
    int nt = int(min(32u, p.T - t0));
    uint kvh = h / 6u; // GQA 12:2 -> 6 Q heads per KV head!

    device const half *Q_base  = Q + ((ulong)h * p.T_pad + t0) * 64u;
    device const half *K_hbase = K + (ulong)kvh * p.T_pad * 64u;
    device const half *V_hbase = V + (ulong)kvh * p.T_pad * 64u;

    threadgroup half    S_mat[32 * 128];
    threadgroup int32_t q_doc[32], q_cnd[32], q_pos[32];
    threadgroup float   alpha_row[32];
    threadgroup float   l_row[32];
    threadgroup uint    tile_flags[1];

    if (tid < 32u) {
        if (int(tid) < nt) {
            q_doc[tid] = doc_ids[t0 + tid];
            q_cnd[tid] = cand_ids[t0 + tid];
            q_pos[tid] = pos_ids[t0 + tid];
        } else {
            q_doc[tid] = 0; q_cnd[tid] = -1; q_pos[tid] = 0;
        }
        alpha_row[tid] = 1.0f;
        l_row[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool pure_state_q = (p.state_len > 0u && t0 + uint(nt) <= p.state_len &&
        q_doc[0] == q_doc[nt - 1] && q_doc[0] > 0 &&
        q_cnd[0] == 0 && q_cnd[nt - 1] == 0 &&
        uint(q_pos[0]) == t0 && uint(q_pos[nt - 1]) == (t0 + uint(nt - 1)));
    uint j_limit = (p.state_len > 0u && t0 + uint(nt) <= p.state_len && q_cnd[0] == 0 && q_cnd[nt - 1] == 0) ? p.state_len : p.T;
    uint j_start = (p.is_global == 0u && pure_state_q && uint(q_pos[0]) > p.window) ? ((uint(q_pos[0]) - p.window) & ~127u) : 0u;
    uint j_end   = (p.is_global == 0u && pure_state_q) ? min(j_limit, uint(q_pos[nt - 1]) + 1u + p.window) : j_limit;

    using DevHalfQ = tensor<device half, extents<int32_t, 64, 32>, tensor_inline>;
    using DevHalfK = tensor<device half, extents<int32_t, 64, 128>, tensor_inline>;
    using DevHalfV = tensor<device half, extents<int32_t, 64, 128>, tensor_inline>;
    using TgHalfS  = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>;

    auto tQ = DevHalfQ((device half *)Q_base, extents<int32_t, 64, 32>(), array<int32_t, 2>({1, 64}));
    constexpr auto d_qk = matmul2d_descriptor(32, 128, 64, false, true, true);
    matmul2d<d_qk, execution_simdgroups<4>> op_qk;
    constexpr auto d_pv = matmul2d_descriptor(32, 64, 128, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_pv, execution_simdgroups<4>> op_pv;
    auto ct_O = op_pv.template get_destination_cooperative_tensor<TgHalfS, DevHalfV, float>();
    #pragma unroll
    for (int i = 0; i < ct_O.get_capacity(); i++) ct_O[i] = 0.0f;

    float m_reg[8], l_reg[8];
    #pragma unroll
    for (int ri = 0; ri < 8; ri++) { m_reg[ri] = -1.0e30f; l_reg[ri] = 0.0f; }

    uint sg = tid >> 5;
    int dj = int(tid & 31u);
    bool has_accum = false;

    for (uint j0 = j_start; j0 < j_end; j0 += 128u) {
        int nk = int(min(128u, j_limit - j0));
        bool unmasked_tile = pure_state_q && (nt == 32) && (nk == 128) &&
            (doc_ids[j0] == q_doc[0] && doc_ids[j0 + 127u] == q_doc[0]) &&
            ((p.is_global != 0u) ||
             ((uint(q_pos[31]) <= uint(pos_ids[j0]) + p.window) && (uint(pos_ids[j0 + 127u]) <= uint(q_pos[0]) + p.window)));

        device const half *Kp = K_hbase + (ulong)j0 * 64u;
        auto tS = TgHalfS(S_mat, extents<int32_t, 128, 32>(), array<int32_t, 2>({1, 128}));
        auto tK = DevHalfK((device half *)Kp, extents<int32_t, 64, 128>(), array<int32_t, 2>({1, 64}));
        op_qk.run(tQ, tK, tS);
        if (tid == 0u) tile_flags[0] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool warp_rescale = false;
        if (unmasked_tile) {
            #pragma unroll
            for (int ri = 0; ri < 8; ri++) {
                int dt = int(sg * 8u) + ri;
                if (dt < nt) {
                    float sc0 = float(S_mat[dt * 128 + dj]);
                    float sc1 = float(S_mat[dt * 128 + dj + 32]);
                    float sc2 = float(S_mat[dt * 128 + dj + 64]);
                    float sc3 = float(S_mat[dt * 128 + dj + 96]);
                    float tile_max = simd_max(max(max(sc0, sc1), max(sc2, sc3)));
                    float m_old = m_reg[ri];
                    float m_new = max(m_old, tile_max);
                    float alpha = (m_old > -1.0e29f) ? exp2(clamp(m_old - m_new, -80.0f, 0.0f)) : 0.0f;
                    if (alpha != 1.0f) warp_rescale = true;
                    float p0 = exp2(clamp(sc0 - m_new, -80.0f, 0.0f));
                    float p1 = exp2(clamp(sc1 - m_new, -80.0f, 0.0f));
                    float p2 = exp2(clamp(sc2 - m_new, -80.0f, 0.0f));
                    float p3 = exp2(clamp(sc3 - m_new, -80.0f, 0.0f));
                    m_reg[ri] = m_new;
                    l_reg[ri] = l_reg[ri] * alpha + simd_sum((p0 + p1) + (p2 + p3));
                    if (dj == 0) alpha_row[dt] = alpha;
                    S_mat[dt * 128 + dj]      = half(p0);
                    S_mat[dt * 128 + dj + 32] = half(p1);
                    S_mat[dt * 128 + dj + 64] = half(p2);
                    S_mat[dt * 128 + dj + 96] = half(p3);
                } else {
                    S_mat[dt * 128 + dj] = half(0.0h); S_mat[dt * 128 + dj + 32] = half(0.0h);
                    S_mat[dt * 128 + dj + 64] = half(0.0h); S_mat[dt * 128 + dj + 96] = half(0.0h);
                }
            }
        } else {
            int32_t kd[4], kc[4], kp[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                int col = dj + u * 32;
                if (col < nk) {
                    uint tj = j0 + uint(col);
                    kd[u] = doc_ids[tj]; kc[u] = cand_ids[tj]; kp[u] = pos_ids[tj];
                } else {
                    kd[u] = -1; kc[u] = -2; kp[u] = 0;
                }
            }
            #pragma unroll
            for (int ri = 0; ri < 8; ri++) {
                int dt = int(sg * 8u) + ri;
                if (dt < nt) {
                    uint ti = t0 + uint(dt);
                    int32_t di = q_doc[dt], ci = q_cnd[dt], pi = q_pos[dt];
                    bool v0 = (dj < nk)      && zg_mask_ok(di, kd[0], ci, kc[0], pi, kp[0], p.is_global, p.window, ti, j0 + uint(dj));
                    bool v1 = (dj + 32 < nk) && zg_mask_ok(di, kd[1], ci, kc[1], pi, kp[1], p.is_global, p.window, ti, j0 + uint(dj + 32));
                    bool v2 = (dj + 64 < nk) && zg_mask_ok(di, kd[2], ci, kc[2], pi, kp[2], p.is_global, p.window, ti, j0 + uint(dj + 64));
                    bool v3 = (dj + 96 < nk) && zg_mask_ok(di, kd[3], ci, kc[3], pi, kp[3], p.is_global, p.window, ti, j0 + uint(dj + 96));

                    float sc0 = v0 ? float(S_mat[dt * 128 + dj])      : -1.0e30f;
                    float sc1 = v1 ? float(S_mat[dt * 128 + dj + 32]) : -1.0e30f;
                    float sc2 = v2 ? float(S_mat[dt * 128 + dj + 64]) : -1.0e30f;
                    float sc3 = v3 ? float(S_mat[dt * 128 + dj + 96]) : -1.0e30f;
                    float tile_max = simd_max(max(max(sc0, sc1), max(sc2, sc3)));
                    float m_old = m_reg[ri], alpha = 1.0f;
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    if (tile_max > -1.0e29f) {
                        float m_new = max(m_old, tile_max);
                        alpha = (m_old > -1.0e29f) ? exp2(clamp(m_old - m_new, -80.0f, 0.0f)) : 0.0f;
                        if (alpha != 1.0f) warp_rescale = true;
                        p0 = v0 ? exp2(clamp(sc0 - m_new, -80.0f, 0.0f)) : 0.0f;
                        p1 = v1 ? exp2(clamp(sc1 - m_new, -80.0f, 0.0f)) : 0.0f;
                        p2 = v2 ? exp2(clamp(sc2 - m_new, -80.0f, 0.0f)) : 0.0f;
                        p3 = v3 ? exp2(clamp(sc3 - m_new, -80.0f, 0.0f)) : 0.0f;
                        m_reg[ri] = m_new;
                        l_reg[ri] = l_reg[ri] * alpha + simd_sum((p0 + p1) + (p2 + p3));
                    }
                    if (dj == 0) alpha_row[dt] = alpha;
                    S_mat[dt * 128 + dj]      = half(p0);
                    S_mat[dt * 128 + dj + 32] = half(p1);
                    S_mat[dt * 128 + dj + 64] = half(p2);
                    S_mat[dt * 128 + dj + 96] = half(p3);
                } else {
                    S_mat[dt * 128 + dj] = half(0.0h); S_mat[dt * 128 + dj + 32] = half(0.0h);
                    S_mat[dt * 128 + dj + 64] = half(0.0h); S_mat[dt * 128 + dj + 96] = half(0.0h);
                }
            }
        }
        if (dj == 0 && warp_rescale) tile_flags[0] = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_accum && tile_flags[0] != 0u) {
            #pragma unroll
            for (int i = 0; i < ct_O.get_capacity(); i++) {
                if (ct_O.is_valid_element(i)) {
                    auto idx = ct_O.get_multidimensional_index(i);
                    ct_O[i] *= alpha_row[idx[1]];
                }
            }
        }

        device const half *Vp = V_hbase + (ulong)j0 * 64u;
        auto tV = DevHalfV((device half *)Vp, extents<int32_t, 64, 128>(), array<int32_t, 2>({1, 64}));
        op_pv.run(tS, tV, ct_O);
        has_accum = true;
        if (j0 + 128u < j_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (dj == 0) {
        #pragma unroll
        for (int ri = 0; ri < 8; ri++) {
            int dt = int(sg * 8u) + ri;
            if (dt < nt) {
                float g = float(gate_sig[(ulong)(t0 + uint(dt)) * 12u + h]);
                l_row[dt] = (l_reg[ri] > 0.0f) ? (g / l_reg[ri]) : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int i = 0; i < ct_O.get_capacity(); i++) {
        if (ct_O.is_valid_element(i)) {
            auto idx = ct_O.get_multidimensional_index(i);
            if (int(idx[1]) < nt) {
                float val = clamp(ct_O[i] * l_row[idx[1]], -65500.0f, 65500.0f);
                O_gated[(ulong)(t0 + uint(idx[1])) * 768u + h * 64u + uint(idx[0])] = half(val);
            }
        }
    }
}
#endif

// 5B. Metal 3.1 fallback HD=64 attention + fused Sigmoid gate (1 simdgroup = 32 lanes per (h, t)).
kernel void zg_attn_m3_hd64(
    device const half    *Q        [[buffer(0)]],
    device const half    *K        [[buffer(1)]],
    device const half    *V        [[buffer(2)]],
    device const half    *gate_sig [[buffer(3)]],
    device const int32_t *doc_ids  [[buffer(4)]],
    device const int32_t *cand_ids [[buffer(5)]],
    device const int32_t *pos_ids  [[buffer(6)]],
    device half          *O_gated  [[buffer(7)]],
    constant ZgAttnParams &p       [[buffer(8)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_threadgroup]]
) {
    uint h = gid.x;
    uint t = gid.y;
    if (h >= 12u || t >= p.T) return;
    uint kvh = h / 6u;
    uint c0 = lane * 2u;

    device const half2 *qp = (device const half2 *)(Q + ((ulong)h * p.T_pad + t) * 64u);
    float2 qv = float2(qp[lane]);
    int32_t di = doc_ids[t], ci = cand_ids[t], pi = pos_ids[t];
    uint j_lim = (ci == 0 && p.state_len > 0u) ? p.state_len : p.T;

    float m_i = -1.0e30f, l_i = 0.0f;
    float2 acc = float2(0.0f);
    uint j_beg = (p.is_global == 0u && ci == 0 && p.state_len > 0u && uint(pi) == t && t > p.window) ? (t - p.window) : 0u;
    uint j_end_m3 = (p.is_global == 0u && ci == 0 && p.state_len > 0u && uint(pi) == t) ? min(j_lim, t + p.window + 1u) : j_lim;
    for (uint j = j_beg; j < j_end_m3; j++) {
        int32_t dj = doc_ids[j];
        if (dj != di) continue;
        if (!zg_mask_ok(di, dj, ci, cand_ids[j], pi, pos_ids[j], p.is_global, p.window, t, j)) continue;
        device const half2 *kp = (device const half2 *)(K + ((ulong)kvh * p.T_pad + j) * 64u);
        float2 kv = float2(kp[lane]);
        float sc = simd_sum(qv.x * kv.x + qv.y * kv.y);
        float nm = max(m_i, sc);
        float al = (l_i > 0.0f) ? exp(clamp(m_i - nm, -80.0f, 0.0f)) : 0.0f;
        float bt = exp(clamp(sc - nm, -80.0f, 0.0f));
        l_i = l_i * al + bt;
        m_i = nm;
        device const half2 *vp = (device const half2 *)(V + ((ulong)kvh * p.T_pad + j) * 64u);
        acc = acc * al + bt * float2(vp[lane]);
    }
    float g = float(gate_sig[(ulong)t * 12u + h]);
    float inv_l = (l_i > 0.0f) ? (g / l_i) : 0.0f;
    ulong ob = (ulong)t * 768u + h * 64u + c0;
    O_gated[ob]      = half(clamp(acc.x * inv_l, -65500.0f, 65500.0f));
    O_gated[ob + 1u] = half(clamp(acc.y * inv_l, -65500.0f, 65500.0f));
}

// 5C. Fused 12-warp (384 threads/TG) small-T HD=64 GQA attention + Sigmoid gate + symmetric [-127, 127] int8 quant!
// Eliminates O_gated DRAM roundtrip + separate quant dispatch, pre-filters valid keys once per token, and shares L1 KV cache 6x across GQA heads.
kernel void zg_attn_m3_quant_i8(
    device const half    *Q        [[buffer(0)]],
    device const half    *K        [[buffer(1)]],
    device const half    *V        [[buffer(2)]],
    device const half    *gate_sig [[buffer(3)]],
    device const int32_t *doc_ids  [[buffer(4)]],
    device const int32_t *cand_ids [[buffer(5)]],
    device const int32_t *pos_ids  [[buffer(6)]],
    device int8_t        *out_i8   [[buffer(7)]],
    device float         *out_sc   [[buffer(8)]],
    constant ZgAttnParams &p       [[buffer(9)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    if (tg_id >= p.T_pad) return;
    uint h    = tid >> 5;
    uint lane = tid & 31u;
    uint c0   = lane * 2u;
    ulong base = (ulong)tg_id * 768u;
    if (tg_id >= p.T) {
        if (h < 12u) {
            out_i8[base + h * 64u + c0]      = 0;
            out_i8[base + h * 64u + c0 + 1u] = 0;
        }
        if (tid == 0u) out_sc[tg_id] = 0.0f;
        return;
    }

    uint t = tg_id;
    int32_t di = doc_ids[t], ci = cand_ids[t], pi = pos_ids[t];
    uint j_lim = (ci == 0 && p.state_len > 0u) ? p.state_len : p.T;
    uint j_beg = (p.is_global == 0u && ci == 0 && p.state_len > 0u && uint(pi) == t && t > p.window) ? (t - p.window) : 0u;
    uint j_end = (p.is_global == 0u && ci == 0 && p.state_len > 0u && uint(pi) == t) ? min(j_lim, t + p.window + 1u) : j_lim;
    uint span  = (j_end > j_beg) ? (j_end - j_beg) : 0u;

    threadgroup uint8_t  s_ok[128];
    threadgroup uint16_t s_valid_j[128];
    threadgroup uint     s_nv;
    threadgroup uint     s_all_ok;
    threadgroup float    s_red[12];

    if (span <= 128u) {
        bool ok = true;
        if (tid < span) {
            uint j = j_beg + tid;
            int32_t dj = doc_ids[j];
            ok = (dj == di) && zg_mask_ok(di, dj, ci, cand_ids[j], pi, pos_ids[j], p.is_global, p.window, t, j);
            s_ok[tid] = ok ? 1u : 0u;
        }
        bool warp_ok = simd_all(ok);
        if (h < 4u && lane == 0u) s_red[h] = warp_ok ? 1.0f : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            bool all_v = (s_red[0] != 0.0f) && (s_red[1] != 0.0f) && (s_red[2] != 0.0f) && (s_red[3] != 0.0f);
            s_all_ok = all_v ? 1u : 0u;
            if (!all_v) {
                uint nv = 0u;
                for (uint k = 0u; k < span; k++) {
                    if (s_ok[k] != 0u) s_valid_j[nv++] = uint16_t(j_beg + k);
                }
                s_nv = nv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float ox = 0.0f, oy = 0.0f;
    if (h < 12u) {
        uint kvh = h / 6u;
        device const half2 *qp = (device const half2 *)(Q + ((ulong)h * p.T_pad + t) * 64u);
        device const half  *Kh = K + (ulong)kvh * p.T_pad * 64u;
        device const half  *Vh = V + (ulong)kvh * p.T_pad * 64u;
        float2 qv = float2(qp[lane]);
        float m_i = -1.0e30f, l_i = 0.0f;
        float2 acc = float2(0.0f);

        if (span <= 128u && s_all_ok != 0u) {
            uint j = j_beg;
            for (; j + 3u < j_end; j += 4u) {
                float2 k0 = float2(((device const half2 *)(Kh + (ulong)(j + 0u) * 64u))[lane]);
                float2 k1 = float2(((device const half2 *)(Kh + (ulong)(j + 1u) * 64u))[lane]);
                float2 k2 = float2(((device const half2 *)(Kh + (ulong)(j + 2u) * 64u))[lane]);
                float2 k3 = float2(((device const half2 *)(Kh + (ulong)(j + 3u) * 64u))[lane]);
                float s0 = simd_sum(qv.x * k0.x + qv.y * k0.y);
                float s1 = simd_sum(qv.x * k1.x + qv.y * k1.y);
                float s2 = simd_sum(qv.x * k2.x + qv.y * k2.y);
                float s3 = simd_sum(qv.x * k3.x + qv.y * k3.y);
                float nm = max(m_i, max(max(s0, s1), max(s2, s3)));
                float al = (l_i > 0.0f) ? fast::exp(clamp(m_i - nm, -80.0f, 0.0f)) : 0.0f;
                float b0 = fast::exp(clamp(s0 - nm, -80.0f, 0.0f));
                float b1 = fast::exp(clamp(s1 - nm, -80.0f, 0.0f));
                float b2 = fast::exp(clamp(s2 - nm, -80.0f, 0.0f));
                float b3 = fast::exp(clamp(s3 - nm, -80.0f, 0.0f));
                l_i = l_i * al + ((b0 + b1) + (b2 + b3));
                m_i = nm;
                float2 v0 = float2(((device const half2 *)(Vh + (ulong)(j + 0u) * 64u))[lane]);
                float2 v1 = float2(((device const half2 *)(Vh + (ulong)(j + 1u) * 64u))[lane]);
                float2 v2 = float2(((device const half2 *)(Vh + (ulong)(j + 2u) * 64u))[lane]);
                float2 v3 = float2(((device const half2 *)(Vh + (ulong)(j + 3u) * 64u))[lane]);
                acc = acc * al + (b0 * v0 + b1 * v1) + (b2 * v2 + b3 * v3);
            }
            for (; j < j_end; j++) {
                float2 kv = float2(((device const half2 *)(Kh + (ulong)j * 64u))[lane]);
                float sc = simd_sum(qv.x * kv.x + qv.y * kv.y);
                float nm = max(m_i, sc);
                float al = (l_i > 0.0f) ? fast::exp(clamp(m_i - nm, -80.0f, 0.0f)) : 0.0f;
                float bt = fast::exp(clamp(sc - nm, -80.0f, 0.0f));
                l_i = l_i * al + bt;
                m_i = nm;
                acc = acc * al + bt * float2(((device const half2 *)(Vh + (ulong)j * 64u))[lane]);
            }
        } else if (span <= 128u) {
            uint nv = s_nv;
            for (uint vi = 0u; vi < nv; vi++) {
                uint j = uint(s_valid_j[vi]);
                device const half2 *kp = (device const half2 *)(K + ((ulong)kvh * p.T_pad + j) * 64u);
                float2 kv = float2(kp[lane]);
                float sc = simd_sum(qv.x * kv.x + qv.y * kv.y);
                float nm = max(m_i, sc);
                float al = (l_i > 0.0f) ? exp(clamp(m_i - nm, -80.0f, 0.0f)) : 0.0f;
                float bt = exp(clamp(sc - nm, -80.0f, 0.0f));
                l_i = l_i * al + bt;
                m_i = nm;
                device const half2 *vp = (device const half2 *)(V + ((ulong)kvh * p.T_pad + j) * 64u);
                acc = acc * al + bt * float2(vp[lane]);
            }
        } else {
            for (uint j = j_beg; j < j_end; j++) {
                int32_t dj = doc_ids[j];
                if (dj != di) continue;
                if (!zg_mask_ok(di, dj, ci, cand_ids[j], pi, pos_ids[j], p.is_global, p.window, t, j)) continue;
                device const half2 *kp = (device const half2 *)(K + ((ulong)kvh * p.T_pad + j) * 64u);
                float2 kv = float2(kp[lane]);
                float sc = simd_sum(qv.x * kv.x + qv.y * kv.y);
                float nm = max(m_i, sc);
                float al = (l_i > 0.0f) ? exp(clamp(m_i - nm, -80.0f, 0.0f)) : 0.0f;
                float bt = exp(clamp(sc - nm, -80.0f, 0.0f));
                l_i = l_i * al + bt;
                m_i = nm;
                device const half2 *vp = (device const half2 *)(V + ((ulong)kvh * p.T_pad + j) * 64u);
                acc = acc * al + bt * float2(vp[lane]);
            }
        }

        float g = float(gate_sig[(ulong)t * 12u + h]);
        float inv_l = (l_i > 0.0f) ? (g / l_i) : 0.0f;
        ox = float(half(clamp(acc.x * inv_l, -65500.0f, 65500.0f)));
        oy = float(half(clamp(acc.y * inv_l, -65500.0f, 65500.0f)));
        float wmax = simd_max(max(fabs(ox), fabs(oy)));
        if (lane == 0u) s_red[h] = wmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (h == 0u) {
        float v = (lane < 12u) ? s_red[lane] : 0.0f;
        float amax = simd_max(v);
        if (lane == 0u) {
            float sc = amax * (1.0f / 127.0f);
            out_sc[t] = sc;
            s_red[0] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (h < 12u) {
        float inv_sc = s_red[0];
        ulong ob = base + h * 64u + c0;
        out_i8[ob]      = int8_t(int(clamp(rint(ox * inv_sc), -127.0f, 127.0f)));
        out_i8[ob + 1u] = int8_t(int(clamp(rint(oy * inv_sc), -127.0f, 127.0f)));
    }
}

// 6. Quantize half [T_pad, 768] -> symmetric [-127, 127] int8 [T_pad, 768] + float scale [T_pad] (for wo_i8 input).
kernel void zg_quant_h768_i8(
    device const half *in_h   [[buffer(0)]],
    device int8_t     *out_i8 [[buffer(1)]],
    device float      *out_sc [[buffer(2)]],
    constant ZgEmbedParams &p [[buffer(3)]],
    uint tg_id                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_position_in_threadgroup]]
) {
    if (tg_id >= p.T_pad) return;
    ulong base = (ulong)tg_id * 768u;
    if (tg_id >= p.T) {
        if (tid < 192u) ((device char4 *)(out_i8 + base))[tid] = char4(0);
        if (tid == 0u) out_sc[tg_id] = 0.0f;
        return;
    }
    threadgroup float s_red[8];
    float4 v = (tid < 192u) ? float4(((device const half4 *)(in_h + base))[tid]) : float4(0.0f);
    float4 av = fabs(v);
    float wmax = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
    uint wid = tid >> 5, lid = tid & 31u;
    if (lid == 0u) s_red[wid] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float amax = max(max(s_red[0], s_red[1]), max(max(s_red[2], s_red[3]), max(s_red[4], s_red[5])));
        float sc = amax * (1.0f / 127.0f);
        out_sc[tg_id] = sc;
        s_red[7] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 192u) {
        float inv_sc = s_red[7];
        ((device char4 *)(out_i8 + base))[tid] = char4(int4(clamp(rint(v * inv_sc), -127.0f, 127.0f)));
    }
}

// 7. Fused SwiGLU dequant from MatFormer-packed FFGU_i32 [T_pad, 2*ffn_dim] + dynamic symmetric [-127, 127] int8 quant -> [T_pad, ffn_dim].
// MatFormer layout of wffgu_i8/wffgu_sc:
//   [0..639]    = gate[0..639],   [640..1279]  = up[0..639]   (m_g = 640 prefix -> 160 threads/TG, 0 loop, 0 idle warps!)
//   [1280..1919]= gate[640..1279],[1920..2559] = up[640..1279](m_g = 1280 tail  -> 256 threads/TG, 320 float4s)
kernel void zg_swiglu_i32_i8(
    device const int32_t *FFGU_i32 [[buffer(0)]],
    device const float   *X_sc     [[buffer(1)]],
    device const float   *W_sc     [[buffer(2)]],
    device int8_t        *out_i8   [[buffer(3)]],
    device float         *out_sc   [[buffer(4)]],
    constant ZgSwigluParams &p     [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]]
) {
    if (tg_id >= p.T_pad) return;
    uint ffn_dim = p.ffn_dim;
    uint f4 = ffn_dim >> 2; // 160 (m_g=640) or 320 (m_g=1280)
    ulong bo = (ulong)tg_id * ffn_dim;
    if (tg_id >= p.T) {
        if (ffn_dim == 640u) {
            if (tid < 160u) ((device char4 *)(out_i8 + bo))[tid] = char4(0);
        } else {
            for (uint i = tid; i < 320u; i += 256u) ((device char4 *)(out_i8 + bo))[i] = char4(0);
        }
        if (tid == 0u) out_sc[tg_id] = 0.0f;
        return;
    }
    threadgroup float s_red[10];
    ulong bi = (ulong)tg_id * (ffn_dim * 2u);
    float xs = X_sc[tg_id];
    uint wid = tid >> 5, lid = tid & 31u;

    if (ffn_dim == 640u) {
        // 160 threads/TG (5 simdgroups): each thread handles EXACTLY ONE float4 in registers!
        float4 act = float4(0.0f);
        float local_max = 0.0f;
        if (tid < 160u) {
            float4 g  = float4(((device const int4 *)(FFGU_i32 + bi))[tid])        * (((device const float4 *)W_sc)[tid] * xs);
            float4 up = float4(((device const int4 *)(FFGU_i32 + bi + 640u))[tid]) * (((device const float4 *)(W_sc + 640u))[tid] * xs);
            act = (g / (1.0f + exp(-clamp(g, -80.0f, 80.0f)))) * up;
            float4 av = fabs(act);
            local_max = max(max(av.x, av.y), max(av.z, av.w));
        }
        float wmax = simd_max(local_max);
        if (lid == 0u) s_red[wid] = wmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float amax = max(max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3])), s_red[4]);
            float sc = amax * (1.0f / 127.0f);
            out_sc[tg_id] = sc;
            s_red[8] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 160u) {
            float inv_sc = s_red[8];
            ((device char4 *)(out_i8 + bo))[tid] = char4(int4(clamp(rint(act * inv_sc), -127.0f, 127.0f)));
        }
        return;
    }

    // Full m_g = 1280 path (256 threads/TG, 8 simdgroups):
    // i < 160 -> gate_lo [0..639], up_lo [640..1279]
    // i >= 160 -> gate_hi [1280..1919], up_hi [1920..2559]
    float4 rv[2];
    float local_max = 0.0f;
    uint u = 0u;
    for (uint i = tid; i < f4; i += 256u) {
        uint g_idx = (i < 160u) ? i : (320u + (i - 160u));
        uint u_idx = g_idx + 160u;
        float4 g  = float4(((device const int4 *)(FFGU_i32 + bi))[g_idx]) * (((device const float4 *)W_sc)[g_idx] * xs);
        float4 up = float4(((device const int4 *)(FFGU_i32 + bi))[u_idx]) * (((device const float4 *)W_sc)[u_idx] * xs);
        float4 act = (g / (1.0f + exp(-clamp(g, -80.0f, 80.0f)))) * up;
        rv[u++] = act;
        float4 av = fabs(act);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    float wmax = simd_max(local_max);
    if (lid == 0u) s_red[wid] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float amax = max(max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3])),
                         max(max(s_red[4], s_red[5]), max(s_red[6], s_red[7])));
        float sc = amax * (1.0f / 127.0f);
        out_sc[tg_id] = sc;
        s_red[8] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = s_red[8];
    u = 0u;
    for (uint i = tid; i < f4; i += 256u) {
        ((device char4 *)(out_i8 + bo))[i] = char4(int4(clamp(rint(rv[u++] * inv_sc), -127.0f, 127.0f)));
    }
}

// 8. Pure FP32 26-row multi-head readout: out_logits[T, 26] = norm_f32[T, 768] @ w_heads[26, 768]^T + b_heads[26].
// Grid: (7, T) with 4 simdgroups (128 threads) per TG -> 28 rows covered, guarded by r < 26!
kernel void zg_heads26(
    device const float *norm_f32   [[buffer(0)]],
    device const float *w_heads    [[buffer(1)]],
    device const float *b_heads    [[buffer(2)]],
    device float       *out_logits [[buffer(3)]],
    constant uint     &T           [[buffer(4)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint sg = tid >> 5, lane = tid & 31u;
    uint r = gid.x * 4u + sg;
    uint t = gid.y;
    if (t >= T || r >= 26u) return;
    device const float4 *x4 = (device const float4 *)(norm_f32 + (ulong)t * 768u);
    device const float4 *w4 = (device const float4 *)(w_heads  + (ulong)r * 768u);
    float acc = 0.0f;
    for (uint i = lane; i < 192u; i += 32u) acc += dot(x4[i], w4[i]);
    float sum = simd_sum(acc);
    if (lane == 0u) out_logits[(ulong)t * 26u + r] = sum + b_heads[r];
}

// 8B. Fused Final Residual + RMSNorm(768) + 26-row FP32 Readout in 3 KB SRAM (0 b_norm_f32 DRAM roundtrip, 192 threads/TG).
kernel void zg_final_norm_heads26(
    device const float    *x_f32      [[buffer(0)]],
    device const int32_t  *res_i32    [[buffer(1)]],
    device const float    *res_x_sc   [[buffer(2)]],
    device const float    *res_w_sc   [[buffer(3)]],
    device const float    *gain       [[buffer(4)]],
    device const float    *w_heads    [[buffer(5)]],
    device const float    *b_heads    [[buffer(6)]],
    device float          *out_logits [[buffer(7)]],
    constant ZgNormI8Params &p        [[buffer(8)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]]
) {
    if (tg_id >= p.T) return;
    threadgroup float s_red[8];
    threadgroup float4 s_norm[192];
    ulong base = (ulong)tg_id * 768u;
    float rxs = res_x_sc[tg_id];
    float4 v = ((device const float4 *)(x_f32 + base))[tid] +
               float4(((device const int4 *)(res_i32 + base))[tid]) * (((device const float4 *)res_w_sc)[tid] * rxs);
    float wsq = simd_sum(dot(v, v));
    uint wid = tid >> 5, lid = tid & 31u;
    if (lid == 0u) s_red[wid] = wsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5];
        s_red[7] = fast::rsqrt(tot * (1.0f / 768.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_norm[tid] = v * (s_red[7] * ((device const float4 *)gain)[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = wid; r < 26u; r += 6u) {
        device const float4 *w4 = (device const float4 *)(w_heads + (ulong)r * 768u);
        float acc = 0.0f;
        for (uint i = lid; i < 192u; i += 32u) acc += dot(s_norm[i], w4[i]);
        float sum = simd_sum(acc);
        if (lid == 0u) out_logits[(ulong)tg_id * 26u + r] = sum + b_heads[r];
    }
}

// 9A. Surgical Rank-R ZCT1 Cartridge LoRA Delta: out_delta[t, d] (+)= ((dequant(x_i8[t]) @ A^T) @ B^T)[d]
// Dispatched with 256 threads/TG (8 warps) for w_qkv (out_stride=1024) or 192 threads/TG (6 warps) for w_o (out_stride=768).
struct ZgLoraParams {
    uint T;
    uint rank;
    uint accumulate;
    uint d_out;
    uint out_stride;
    uint _pad;
};

kernel void zg_lora_delta_i8_f32(
    device const int8_t *x_i8      [[buffer(0)]],
    device const float  *x_sc      [[buffer(1)]],
    device const float  *a_mat     [[buffer(2)]], // [R, 768]
    device const float  *b_mat     [[buffer(3)]], // [d_out, R]
    device float        *out_delta [[buffer(4)]], // [T, out_stride]
    constant ZgLoraParams &p       [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint tg_size                   [[threads_per_threadgroup]]
) {
    if (tg_id >= p.T) return;
    threadgroup float4 s_x[192];
    threadgroup float  s_u[32];
    ulong base_in = (ulong)tg_id * 768u;
    float sc = x_sc[tg_id];
    if (tid < 192u) {
        s_x[tid] = float4(((device const char4 *)(x_i8 + base_in))[tid]) * sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint wid = tid >> 5, lid = tid & 31u;
    uint n_warps = tg_size >> 5;
    for (uint r = wid; r < p.rank; r += n_warps) {
        device const float4 *a4 = (device const float4 *)(a_mat + (ulong)r * 768u);
        float acc = 0.0f;
        for (uint i = lid; i < 192u; i += 32u) acc += dot(s_x[i], a4[i]);
        float sum = simd_sum(acc);
        if (lid == 0u) s_u[r] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d0 = tid * 4u;
    if (d0 >= p.out_stride) return;
    float4 o = float4(0.0f);
    if (d0 + 3u < p.d_out) {
        for (uint r = 0u; r < p.rank; r++) {
            float ur = s_u[r];
            o.x += ur * b_mat[(ulong)(d0 + 0u) * p.rank + r];
            o.y += ur * b_mat[(ulong)(d0 + 1u) * p.rank + r];
            o.z += ur * b_mat[(ulong)(d0 + 2u) * p.rank + r];
            o.w += ur * b_mat[(ulong)(d0 + 3u) * p.rank + r];
        }
    }
    device float4 *dst = (device float4 *)(out_delta + (ulong)tg_id * p.out_stride);
    if (p.accumulate != 0u) dst[tid] += o;
    else dst[tid] = o;
}

// 9B. QKV RMSNorm + 1D RoPE + x0 V-skip + Sigmoid gate12 with full additive QKV-LoRA delta [T, 1024].
kernel void zg_qkv_rmsnorm_rope_lora(
    device const int32_t *QKVG_i32 [[buffer(0)]],
    device const float   *X_sc     [[buffer(1)]],
    device const float   *W_sc     [[buffer(2)]],
    device const float   *rms_q    [[buffer(3)]],
    device const float   *rms_k    [[buffer(4)]],
    device const half    *x0_kv_h  [[buffer(5)]],
    device const int32_t *pos_ids  [[buffer(6)]],
    device const float   *inv_freq [[buffer(7)]],
    device half          *Q_out    [[buffer(8)]],
    device half          *K_out    [[buffer(9)]],
    device half          *V_out    [[buffer(10)]],
    device half          *gate_sig [[buffer(11)]],
    constant ZgQkvRopeParams &p    [[buffer(12)]],
    device const float   *q_lora   [[buffer(13)]], // [T, 1024]: Q [0..767], K [768..895], V [896..1023]
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint wid  = tid >> 5;
    uint lane = tid & 31u;
    uint hh   = gid.x * 8u + wid;
    uint t    = gid.y;
    if (hh >= 16u || t >= p.T_pad) return;
    uint c0 = lane * 2u;
    uint c1 = c0 + 1u;

    if (t >= p.T) {
        if (hh < 12u) {
            ulong o = ((ulong)hh * p.T_pad + t) * 64u + c0;
            Q_out[o] = half(0.0h); Q_out[o + 1u] = half(0.0h);
            if (lane == 0u) gate_sig[(ulong)t * 12u + hh] = half(0.0h);
        } else if (hh < 14u) {
            ulong o = ((ulong)(hh - 12u) * p.T_pad + t) * 64u + c0;
            K_out[o] = half(0.0h); K_out[o + 1u] = half(0.0h);
        } else {
            ulong o = ((ulong)(hh - 14u) * p.T_pad + t) * 64u + c0;
            V_out[o] = half(0.0h); V_out[o + 1u] = half(0.0h);
        }
        return;
    }

    ulong row_in = (ulong)t * 1088u;
    float xs = X_sc[t];
    if (hh < 12u && lane == 0u) {
        float g = clamp(float(QKVG_i32[row_in + 1024u + hh]) * (xs * W_sc[1024u + hh]), -80.0f, 80.0f);
        gate_sig[(ulong)t * 12u + hh] = half(1.0f / (1.0f + exp(-g)));
    }
    uint col = hh * 64u + c0;
    float v0 = float(QKVG_i32[row_in + col])      * (xs * W_sc[col]);
    float v1 = float(QKVG_i32[row_in + col + 1u]) * (xs * W_sc[col + 1u]);
    ulong ql = (ulong)t * 1024u + col;
    v0 += q_lora[ql];
    v1 += q_lora[ql + 1u];

    if (hh >= 14u) {
        uint vh = hh - 14u;
        ulong x0_idx = (ulong)t * 128u + vh * 64u + c0;
        v0 += p.x0_alpha * float(x0_kv_h[x0_idx]);
        v1 += p.x0_alpha * float(x0_kv_h[x0_idx + 1u]);
        ulong o = ((ulong)vh * p.T_pad + t) * 64u + c0;
        V_out[o]      = half(clamp(v0, -65500.0f, 65500.0f));
        V_out[o + 1u] = half(clamp(v1, -65500.0f, 65500.0f));
        return;
    }

    float sq = simd_sum(v0 * v0 + v1 * v1);
    float inv = fast::rsqrt(sq * (1.0f / 64.0f) + p.eps);
    device const float *gn = (hh < 12u) ? rms_q : rms_k;
    v0 *= inv * gn[c0];
    v1 *= inv * gn[c1];

    float ang = float(pos_ids[t]) * inv_freq[lane];
    float cs;
    float sn = fast::sincos(ang, cs);
    float r0 = v0 * cs - v1 * sn;
    float r1 = v0 * sn + v1 * cs;

    if (hh < 12u) {
        ulong o = ((ulong)hh * p.T_pad + t) * 64u + c0;
        Q_out[o]      = half(r0 * p.q_attn_scale);
        Q_out[o + 1u] = half(r1 * p.q_attn_scale);
    } else {
        uint kh = hh - 12u;
        ulong o = ((ulong)kh * p.T_pad + t) * 64u + c0;
        K_out[o]      = half(r0);
        K_out[o + 1u] = half(r1);
    }
}

// 9C. In-place float4 residual add: x_f32[t, d] += delta_f32[t, d] (for O-LoRA).
kernel void zg_add_f32(
    device float       *x_f32     [[buffer(0)]],
    device const float *delta_f32 [[buffer(1)]],
    constant uint      &T         [[buffer(2)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]]
) {
    if (tg_id >= T) return;
    ulong base = (ulong)tg_id * 768u;
    ((device float4 *)(x_f32 + base))[tid] += ((device const float4 *)(delta_f32 + base))[tid];
}

// ============================================================================
// 10. ZQ8L0001 Zealot-Large 350M (D=1024, L=24, H=16, HKV=4, HD=64, F={1408,2816})
//     Half-split RoPE (k, k+32), QK-RMSNorm, Sigmoid 16-head gate, FP32 FlashAttention
// ============================================================================

// 10A. Fused gather FeQ8 embedding [T_pad, 1024] + Layer-0 RMSNorm(1024) + symmetric [-127, 127] int8 quant (256 threads/TG).
kernel void zgl_embed_norm_i8(
    device const int8_t  *emb_codes  [[buffer(0)]],
    device const float   *emb_scales [[buffer(1)]],
    device const int32_t *token_ids  [[buffer(2)]],
    device const float   *gain0      [[buffer(3)]],
    device float         *x_f32      [[buffer(4)]],
    device int8_t        *out_i8     [[buffer(5)]],
    device float         *out_sc     [[buffer(6)]],
    constant ZgEmbedParams &p        [[buffer(7)]],
    device int8_t        *act_ff_i8  [[buffer(8)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]]
) {
    if (tg_id >= p.T_pad) return;
    ulong base = (ulong)tg_id * 1024u;
    if (tg_id >= p.T) {
        ((device float4 *)(x_f32 + base))[tid] = float4(0.0f);
        ((device char4 *)(out_i8 + base))[tid] = char4(0);
        for (uint i = tid; i < 704u; i += 256u) {
            ((device char4 *)(act_ff_i8 + (ulong)tg_id * 2816u))[i] = char4(0);
        }
        if (tid == 0u) out_sc[tg_id] = 0.0f;
        return;
    }

    threadgroup float s_red[10];
    float4 v = float4(0.0f);
    int32_t tok = token_ids[tg_id];
    if (tok >= 0 && tok < 32768) {
        float sc = emb_scales[tok];
        char4 qc = ((device const char4 *)(emb_codes + (ulong)tok * 1024u))[tid];
        v = float4(qc) * sc;
    }
    ((device float4 *)(x_f32 + base))[tid] = v;
    float wsq = simd_sum(dot(v, v));
    uint wid = tid >> 5, lid = tid & 31u;
    if (lid == 0u) s_red[wid] = wsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]) + (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);
        s_red[8] = fast::rsqrt(tot * (1.0f / 1024.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 nv = v * (s_red[8] * ((device const float4 *)gain0)[tid]);
    float4 av = fabs(nv);
    float wmax = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
    if (lid == 0u) s_red[wid] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float amax = max(max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3])),
                         max(max(s_red[4], s_red[5]), max(s_red[6], s_red[7])));
        float sc = amax * (1.0f / 127.0f);
        out_sc[tg_id] = sc;
        s_red[9] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ((device char4 *)(out_i8 + base))[tid] = char4(int4(clamp(rint(nv * s_red[9]), -127.0f, 127.0f)));
}

// 10B. Fused D=1024 residual add + RMSNorm(1024) + symmetric [-127, 127] int8 quant (256 threads/TG).
kernel void zgl_res_rmsnorm_i8(
    device float          *x_f32     [[buffer(0)]],
    device const int32_t  *res_i32   [[buffer(1)]],
    device const float    *res_x_sc  [[buffer(2)]],
    device const float    *res_w_sc  [[buffer(3)]],
    device const float    *gain      [[buffer(4)]],
    device int8_t         *out_i8    [[buffer(5)]],
    device float          *out_sc    [[buffer(6)]],
    constant ZgNormI8Params &p       [[buffer(7)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]]
) {
    if (tg_id >= p.T_pad) return;
    ulong base = (ulong)tg_id * 1024u;
    if (tg_id >= p.T) {
        ((device char4 *)(out_i8 + base))[tid] = char4(0);
        if (tid == 0u) out_sc[tg_id] = 0.0f;
        return;
    }
    threadgroup float s_red[10];
    device float4 *x4 = (device float4 *)(x_f32 + base);
    float4 v = x4[tid];
    if (p.has_res != 0u) {
        float rxs = res_x_sc[tg_id];
        int4 r4 = ((device const int4 *)(res_i32 + base))[tid];
        float4 ws4 = ((device const float4 *)res_w_sc)[tid];
        v += float4(r4) * (ws4 * rxs);
        x4[tid] = v;
    }
    float wsq = simd_sum(dot(v, v));
    uint wid = tid >> 5, lid = tid & 31u;
    if (lid == 0u) s_red[wid] = wsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]) + (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);
        s_red[8] = fast::rsqrt(tot * (1.0f / 1024.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 nv = v * (s_red[8] * ((device const float4 *)gain)[tid]);
    float4 av = fabs(nv);
    float wmax = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
    if (lid == 0u) s_red[wid] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float amax = max(max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3])),
                         max(max(s_red[4], s_red[5]), max(s_red[6], s_red[7])));
        float sc = amax * (1.0f / 127.0f);
        out_sc[tg_id] = sc;
        s_red[9] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ((device char4 *)(out_i8 + base))[tid] = char4(int4(clamp(rint(nv * s_red[9]), -127.0f, 127.0f)));
}

// 10C. ZQ8L0001 QK-RMSNorm(64) + half-split (k, k+32) 1D RoPE + Sigmoid 16-head gate!
// Consumes fused QKVG_i32 [T_pad, 1600]: Q[0..1023], K[1024..1279], V[1280..1535], Gate[1536..1551].
// Grid: (3, qkv_rows), 8 warps (256 threads) per TG -> 24 heads total (16 Q + 4 K + 4 V)!
kernel void zgl_qkv_rmsnorm_rope(
    device const int32_t *QKVG_i32 [[buffer(0)]],
    device const float   *X_sc     [[buffer(1)]],
    device const float   *W_sc     [[buffer(2)]], // [1552]
    device const float   *rms_q    [[buffer(3)]], // [64]
    device const float   *rms_k    [[buffer(4)]], // [64]
    device const int32_t *pos_ids  [[buffer(5)]],
    device const float   *inv_freq [[buffer(6)]], // [32]
    device half          *Q_out    [[buffer(7)]], // [16, T_pad, 64]
    device half          *K_out    [[buffer(8)]], // [4, T_pad, 64]
    device half          *V_out    [[buffer(9)]], // [4, T_pad, 64]
    device half          *gate_sig [[buffer(10)]],// [T_pad, 16]
    constant ZgQkvRopeParams &p    [[buffer(11)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint wid  = tid >> 5;
    uint lane = tid & 31u;
    uint hh   = gid.x * 8u + wid;
    uint t    = gid.y;
    if (hh >= 24u || t >= p.T_pad) return;
    uint c0 = lane;
    uint c1 = lane + 32u;

    if (t >= p.T) {
        if (hh < 16u) {
            ulong o = ((ulong)hh * p.T_pad + t) * 64u;
            Q_out[o + c0] = half(0.0h); Q_out[o + c1] = half(0.0h);
            if (lane == 0u) gate_sig[(ulong)t * 16u + hh] = half(0.0h);
        } else if (hh < 20u) {
            ulong o = ((ulong)(hh - 16u) * p.T_pad + t) * 64u;
            K_out[o + c0] = half(0.0h); K_out[o + c1] = half(0.0h);
        } else {
            ulong o = ((ulong)(hh - 20u) * p.T_pad + t) * 64u;
            V_out[o + c0] = half(0.0h); V_out[o + c1] = half(0.0h);
        }
        return;
    }

    ulong row_in = (ulong)t * 1600u;
    float xs = X_sc[t];
    if (hh < 16u && lane == 0u) {
        float g = clamp(float(QKVG_i32[row_in + 1536u + hh]) * (xs * W_sc[1536u + hh]), -80.0f, 80.0f);
        gate_sig[(ulong)t * 16u + hh] = half(1.0f / (1.0f + exp(-g)));
    }
    uint base_col = hh * 64u;
    float v0 = float(QKVG_i32[row_in + base_col + c0]) * (xs * W_sc[base_col + c0]);
    float v1 = float(QKVG_i32[row_in + base_col + c1]) * (xs * W_sc[base_col + c1]);

    if (hh >= 20u) {
        uint vh = hh - 20u;
        ulong o = ((ulong)vh * p.T_pad + t) * 64u;
        V_out[o + c0] = half(clamp(v0, -65500.0f, 65500.0f));
        V_out[o + c1] = half(clamp(v1, -65500.0f, 65500.0f));
        return;
    }

    float sq = simd_sum(v0 * v0 + v1 * v1);
    float inv = fast::rsqrt(sq * (1.0f / 64.0f) + p.eps);
    device const float *gn = (hh < 16u) ? rms_q : rms_k;
    v0 *= inv * gn[c0];
    v1 *= inv * gn[c1];

    float ang = float(pos_ids[t]) * inv_freq[lane];
    float cs;
    float sn = fast::sincos(ang, cs);
    float r0 = v0 * cs - v1 * sn;
    float r1 = v1 * cs + v0 * sn;

    if (hh < 16u) {
        ulong o = ((ulong)hh * p.T_pad + t) * 64u;
        Q_out[o + c0] = half(clamp(r0 * p.q_attn_scale, -65500.0f, 65500.0f));
        Q_out[o + c1] = half(clamp(r1 * p.q_attn_scale, -65500.0f, 65500.0f));
    } else {
        uint kh = hh - 16u;
        ulong o = ((ulong)kh * p.T_pad + t) * 64u;
        K_out[o + c0] = half(clamp(r0, -65500.0f, 65500.0f));
        K_out[o + c1] = half(clamp(r1, -65500.0f, 65500.0f));
    }
}

#if __METAL_VERSION__ >= 400
// 10D. ZQ8L0001 Metal 4 FP32-Accumulator FlashAttention (H=16, HKV=4, GQA 4:1, HD=64, output [T_pad, 1024])!
kernel void zgl_attn_flash_m4_hd64(
    device const half    *Q        [[buffer(0)]], // [16, T_pad, 64]
    device const half    *K        [[buffer(1)]], // [4, T_pad, 64]
    device const half    *V        [[buffer(2)]], // [4, T_pad, 64]
    device const half    *gate_sig [[buffer(3)]], // [T_pad, 16]
    device const int32_t *doc_ids  [[buffer(4)]],
    device const int32_t *cand_ids [[buffer(5)]],
    device const int32_t *pos_ids  [[buffer(6)]],
    device half          *O_gated  [[buffer(7)]], // [T_pad, 1024]
    constant ZgAttnParams &p       [[buffer(8)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint h  = gid.x;
    uint t0 = gid.y * 32u;
    if (h >= 16u || t0 >= p.T) return;
    int nt = int(min(32u, p.T - t0));
    uint kvh = h >> 2; // GQA 16:4 -> 4 Q heads per KV head

    device const half *Q_base  = Q + ((ulong)h * p.T_pad + t0) * 64u;
    device const half *K_hbase = K + (ulong)kvh * p.T_pad * 64u;
    device const half *V_hbase = V + (ulong)kvh * p.T_pad * 64u;

    threadgroup half    S_mat[32 * 128];
    threadgroup int32_t q_doc[32], q_cnd[32], q_pos[32];
    threadgroup float   alpha_row[32];
    threadgroup float   l_row[32];
    threadgroup uint    tile_flags[1];

    if (tid < 32u) {
        if (int(tid) < nt) {
            q_doc[tid] = doc_ids[t0 + tid];
            q_cnd[tid] = cand_ids[t0 + tid];
            q_pos[tid] = pos_ids[t0 + tid];
        } else {
            q_doc[tid] = 0; q_cnd[tid] = -1; q_pos[tid] = 0;
        }
        alpha_row[tid] = 1.0f;
        l_row[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool pure_state_q = (p.state_len > 0u && t0 + uint(nt) <= p.state_len &&
        q_doc[0] == q_doc[nt - 1] && q_doc[0] > 0 &&
        q_cnd[0] == 0 && q_cnd[nt - 1] == 0);
    uint j_limit = (p.state_len > 0u && t0 + uint(nt) <= p.state_len && q_cnd[0] == 0 && q_cnd[nt - 1] == 0) ? p.state_len : p.T;

    using DevHalfQ = tensor<device half, extents<int32_t, 64, 32>, tensor_inline>;
    using DevHalfK = tensor<device half, extents<int32_t, 64, 128>, tensor_inline>;
    using DevHalfV = tensor<device half, extents<int32_t, 64, 128>, tensor_inline>;
    using TgHalfS  = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>;

    auto tQ = DevHalfQ((device half *)Q_base, extents<int32_t, 64, 32>(), array<int32_t, 2>({1, 64}));
    constexpr auto d_qk = matmul2d_descriptor(32, 128, 64, false, true, true);
    matmul2d<d_qk, execution_simdgroups<4>> op_qk;
    constexpr auto d_pv = matmul2d_descriptor(32, 64, 128, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_pv, execution_simdgroups<4>> op_pv;
    auto ct_O = op_pv.template get_destination_cooperative_tensor<TgHalfS, DevHalfV, float>();
    #pragma unroll
    for (int i = 0; i < ct_O.get_capacity(); i++) ct_O[i] = 0.0f;

    float m_reg[8], l_reg[8];
    #pragma unroll
    for (int ri = 0; ri < 8; ri++) { m_reg[ri] = -1.0e30f; l_reg[ri] = 0.0f; }

    uint sg = tid >> 5;
    int dj = int(tid & 31u);
    bool has_accum = false;

    for (uint j0 = 0u; j0 < j_limit; j0 += 128u) {
        int nk = int(min(128u, j_limit - j0));
        bool unmasked_tile = pure_state_q && (nt == 32) && (nk == 128) &&
            (doc_ids[j0] == q_doc[0] && doc_ids[j0 + 127u] == q_doc[0]) &&
            (cand_ids[j0] == 0 && cand_ids[j0 + 127u] == 0);

        device const half *Kp = K_hbase + (ulong)j0 * 64u;
        auto tS = TgHalfS(S_mat, extents<int32_t, 128, 32>(), array<int32_t, 2>({1, 128}));
        auto tK = DevHalfK((device half *)Kp, extents<int32_t, 64, 128>(), array<int32_t, 2>({1, 64}));
        op_qk.run(tQ, tK, tS);
        if (tid == 0u) tile_flags[0] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool warp_rescale = false;
        if (unmasked_tile) {
            #pragma unroll
            for (int ri = 0; ri < 8; ri++) {
                int dt = int(sg * 8u) + ri;
                float sc0 = float(S_mat[dt * 128 + dj]);
                float sc1 = float(S_mat[dt * 128 + dj + 32]);
                float sc2 = float(S_mat[dt * 128 + dj + 64]);
                float sc3 = float(S_mat[dt * 128 + dj + 96]);
                float tile_max = simd_max(max(max(sc0, sc1), max(sc2, sc3)));
                float m_old = m_reg[ri];
                float m_new = max(m_old, tile_max);
                float alpha = (m_old > -1.0e29f) ? exp2(clamp(m_old - m_new, -80.0f, 0.0f)) : 0.0f;
                if (alpha != 1.0f) warp_rescale = true;
                float p0 = exp2(clamp(sc0 - m_new, -80.0f, 0.0f));
                float p1 = exp2(clamp(sc1 - m_new, -80.0f, 0.0f));
                float p2 = exp2(clamp(sc2 - m_new, -80.0f, 0.0f));
                float p3 = exp2(clamp(sc3 - m_new, -80.0f, 0.0f));
                m_reg[ri] = m_new;
                l_reg[ri] = l_reg[ri] * alpha + simd_sum((p0 + p1) + (p2 + p3));
                if (dj == 0) alpha_row[dt] = alpha;
                S_mat[dt * 128 + dj]      = half(p0);
                S_mat[dt * 128 + dj + 32] = half(p1);
                S_mat[dt * 128 + dj + 64] = half(p2);
                S_mat[dt * 128 + dj + 96] = half(p3);
            }
        } else {
            int32_t kd[4], kc[4], kp[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                int col = dj + u * 32;
                if (col < nk) {
                    uint tj = j0 + uint(col);
                    kd[u] = doc_ids[tj]; kc[u] = cand_ids[tj]; kp[u] = pos_ids[tj];
                } else {
                    kd[u] = -1; kc[u] = -2; kp[u] = 0;
                }
            }
            #pragma unroll
            for (int ri = 0; ri < 8; ri++) {
                int dt = int(sg * 8u) + ri;
                if (dt < nt) {
                    uint ti = t0 + uint(dt);
                    int32_t di = q_doc[dt], ci = q_cnd[dt], pi = q_pos[dt];
                    bool v0 = (dj < nk)      && zg_mask_ok(di, kd[0], ci, kc[0], pi, kp[0], 1u, p.window, ti, j0 + uint(dj));
                    bool v1 = (dj + 32 < nk) && zg_mask_ok(di, kd[1], ci, kc[1], pi, kp[1], 1u, p.window, ti, j0 + uint(dj + 32));
                    bool v2 = (dj + 64 < nk) && zg_mask_ok(di, kd[2], ci, kc[2], pi, kp[2], 1u, p.window, ti, j0 + uint(dj + 64));
                    bool v3 = (dj + 96 < nk) && zg_mask_ok(di, kd[3], ci, kc[3], pi, kp[3], 1u, p.window, ti, j0 + uint(dj + 96));
                    float sc0 = v0 ? float(S_mat[dt * 128 + dj])      : -1.0e30f;
                    float sc1 = v1 ? float(S_mat[dt * 128 + dj + 32]) : -1.0e30f;
                    float sc2 = v2 ? float(S_mat[dt * 128 + dj + 64]) : -1.0e30f;
                    float sc3 = v3 ? float(S_mat[dt * 128 + dj + 96]) : -1.0e30f;
                    float tile_max = simd_max(max(max(sc0, sc1), max(sc2, sc3)));
                    float m_old = m_reg[ri], alpha = 1.0f;
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    if (tile_max > -1.0e29f) {
                        float m_new = max(m_old, tile_max);
                        alpha = (m_old > -1.0e29f) ? exp2(clamp(m_old - m_new, -80.0f, 0.0f)) : 0.0f;
                        if (alpha != 1.0f) warp_rescale = true;
                        p0 = v0 ? exp2(clamp(sc0 - m_new, -80.0f, 0.0f)) : 0.0f;
                        p1 = v1 ? exp2(clamp(sc1 - m_new, -80.0f, 0.0f)) : 0.0f;
                        p2 = v2 ? exp2(clamp(sc2 - m_new, -80.0f, 0.0f)) : 0.0f;
                        p3 = v3 ? exp2(clamp(sc3 - m_new, -80.0f, 0.0f)) : 0.0f;
                        m_reg[ri] = m_new;
                        l_reg[ri] = l_reg[ri] * alpha + simd_sum((p0 + p1) + (p2 + p3));
                    }
                    if (dj == 0) alpha_row[dt] = alpha;
                    S_mat[dt * 128 + dj]      = half(p0);
                    S_mat[dt * 128 + dj + 32] = half(p1);
                    S_mat[dt * 128 + dj + 64] = half(p2);
                    S_mat[dt * 128 + dj + 96] = half(p3);
                } else {
                    S_mat[dt * 128 + dj] = half(0.0h); S_mat[dt * 128 + dj + 32] = half(0.0h);
                    S_mat[dt * 128 + dj + 64] = half(0.0h); S_mat[dt * 128 + dj + 96] = half(0.0h);
                }
            }
        }
        if (dj == 0 && warp_rescale) tile_flags[0] = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_accum && tile_flags[0] != 0u) {
            #pragma unroll
            for (int i = 0; i < ct_O.get_capacity(); i++) {
                if (ct_O.is_valid_element(i)) {
                    auto idx = ct_O.get_multidimensional_index(i);
                    ct_O[i] *= alpha_row[idx[1]];
                }
            }
        }

        device const half *Vp = V_hbase + (ulong)j0 * 64u;
        auto tV = DevHalfV((device half *)Vp, extents<int32_t, 64, 128>(), array<int32_t, 2>({1, 64}));
        op_pv.run(tS, tV, ct_O);
        has_accum = true;
        if (j0 + 128u < j_limit) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (dj == 0) {
        #pragma unroll
        for (int ri = 0; ri < 8; ri++) {
            int dt = int(sg * 8u) + ri;
            if (dt < nt) {
                float g = float(gate_sig[(ulong)(t0 + uint(dt)) * 16u + h]);
                l_row[dt] = (l_reg[ri] > 0.0f) ? (g / l_reg[ri]) : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int i = 0; i < ct_O.get_capacity(); i++) {
        if (ct_O.is_valid_element(i)) {
            auto idx = ct_O.get_multidimensional_index(i);
            if (int(idx[1]) < nt) {
                float val = clamp(ct_O[i] * l_row[idx[1]], -65500.0f, 65500.0f);
                O_gated[(ulong)(t0 + uint(idx[1])) * 1024u + h * 64u + uint(idx[0])] = half(val);
            }
        }
    }
}
#endif

// 10E. ZQ8L0001 Metal 3.1 fallback HD=64 attention + fused Sigmoid gate (H=16, HKV=4).
kernel void zgl_attn_m3_hd64(
    device const half    *Q        [[buffer(0)]],
    device const half    *K        [[buffer(1)]],
    device const half    *V        [[buffer(2)]],
    device const half    *gate_sig [[buffer(3)]],
    device const int32_t *doc_ids  [[buffer(4)]],
    device const int32_t *cand_ids [[buffer(5)]],
    device const int32_t *pos_ids  [[buffer(6)]],
    device half          *O_gated  [[buffer(7)]],
    constant ZgAttnParams &p       [[buffer(8)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_threadgroup]]
) {
    uint h = gid.x;
    uint t = gid.y;
    if (h >= 16u || t >= p.T) return;
    uint kvh = h >> 2;
    uint c0 = lane * 2u;

    device const half2 *qp = (device const half2 *)(Q + ((ulong)h * p.T_pad + t) * 64u);
    float2 qv = float2(qp[lane]);
    int32_t di = doc_ids[t], ci = cand_ids[t], pi = pos_ids[t];
    uint j_lim = (ci == 0 && p.state_len > 0u) ? p.state_len : p.T;

    float m_i = -1.0e30f, l_i = 0.0f;
    float2 acc = float2(0.0f);
    for (uint j = 0u; j < j_lim; j++) {
        int32_t dj = doc_ids[j];
        if (dj != di) continue;
        if (!zg_mask_ok(di, dj, ci, cand_ids[j], pi, pos_ids[j], 1u, p.window, t, j)) continue;
        device const half2 *kp = (device const half2 *)(K + ((ulong)kvh * p.T_pad + j) * 64u);
        float2 kv = float2(kp[lane]);
        float sc = simd_sum(qv.x * kv.x + qv.y * kv.y);
        float nm = max(m_i, sc);
        float al = (l_i > 0.0f) ? exp(clamp(m_i - nm, -80.0f, 0.0f)) : 0.0f;
        float bt = exp(clamp(sc - nm, -80.0f, 0.0f));
        l_i = l_i * al + bt;
        m_i = nm;
        device const half2 *vp = (device const half2 *)(V + ((ulong)kvh * p.T_pad + j) * 64u);
        acc = acc * al + bt * float2(vp[lane]);
    }
    float g = float(gate_sig[(ulong)t * 16u + h]);
    float inv_l = (l_i > 0.0f) ? (g / l_i) : 0.0f;
    ulong ob = (ulong)t * 1024u + h * 64u + c0;
    O_gated[ob]      = half(clamp(acc.x * inv_l, -65500.0f, 65500.0f));
    O_gated[ob + 1u] = half(clamp(acc.y * inv_l, -65500.0f, 65500.0f));
}

// 10F. Quantize half [T_pad, 1024] -> symmetric [-127, 127] int8 [T_pad, 1024] + float scale [T_pad] (256 threads/TG).
kernel void zgl_quant_h1024_i8(
    device const half *in_h   [[buffer(0)]],
    device int8_t     *out_i8 [[buffer(1)]],
    device float      *out_sc [[buffer(2)]],
    constant ZgEmbedParams &p [[buffer(3)]],
    uint tg_id                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_position_in_threadgroup]]
) {
    if (tg_id >= p.T_pad) return;
    ulong base = (ulong)tg_id * 1024u;
    if (tg_id >= p.T) {
        ((device char4 *)(out_i8 + base))[tid] = char4(0);
        if (tid == 0u) out_sc[tg_id] = 0.0f;
        return;
    }
    threadgroup float s_red[9];
    float4 v = float4(((device const half4 *)(in_h + base))[tid]);
    float4 av = fabs(v);
    float wmax = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
    uint wid = tid >> 5, lid = tid & 31u;
    if (lid == 0u) s_red[wid] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float amax = max(max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3])),
                         max(max(s_red[4], s_red[5]), max(s_red[6], s_red[7])));
        float sc = amax * (1.0f / 127.0f);
        out_sc[tg_id] = sc;
        s_red[8] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ((device char4 *)(out_i8 + base))[tid] = char4(int4(clamp(rint(v * s_red[8]), -127.0f, 127.0f)));
}

// 10G. ZQ8L0001 MatFormer SwiGLU dequant from FFGU_i32 [T_pad, 2*ffn_dim] + dynamic symmetric int8 quant -> [T_pad, ffn_dim].
// MatFormer layout of wffgu: [0..1407]=gate_lo, [1408..2815]=up_lo, [2816..4223]=gate_hi, [4224..5631]=up_hi (256 threads/TG).
kernel void zgl_swiglu_i32_i8(
    device const int32_t *FFGU_i32 [[buffer(0)]],
    device const float   *X_sc     [[buffer(1)]],
    device const float   *W_sc     [[buffer(2)]],
    device int8_t        *out_i8   [[buffer(3)]],
    device float         *out_sc   [[buffer(4)]],
    constant ZgSwigluParams &p     [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]]
) {
    if (tg_id >= p.T_pad) return;
    uint ffn_dim = p.ffn_dim;
    uint f4 = ffn_dim >> 2; // 352 (1408) or 704 (2816)
    ulong bo = (ulong)tg_id * ffn_dim;
    if (tg_id >= p.T) {
        for (uint i = tid; i < f4; i += 256u) ((device char4 *)(out_i8 + bo))[i] = char4(0);
        if (tid == 0u) out_sc[tg_id] = 0.0f;
        return;
    }
    threadgroup float s_red[10];
    ulong bi = (ulong)tg_id * (ffn_dim * 2u);
    float xs = X_sc[tg_id];
    uint wid = tid >> 5, lid = tid & 31u;

    float4 rv[3];
    float local_max = 0.0f;
    uint u = 0u;
    for (uint i = tid; i < f4; i += 256u) {
        uint g_idx = (ffn_dim == 1408u) ? i : ((i < 352u) ? i : (704u + (i - 352u)));
        uint u_idx = g_idx + 352u;
        float4 g  = float4(((device const int4 *)(FFGU_i32 + bi))[g_idx]) * (((device const float4 *)W_sc)[g_idx] * xs);
        float4 up = float4(((device const int4 *)(FFGU_i32 + bi))[u_idx]) * (((device const float4 *)W_sc)[u_idx] * xs);
        float4 act = (g / (1.0f + exp(-clamp(g, -80.0f, 80.0f)))) * up;
        rv[u++] = act;
        float4 av = fabs(act);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    float wmax = simd_max(local_max);
    if (lid == 0u) s_red[wid] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float amax = max(max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3])),
                         max(max(s_red[4], s_red[5]), max(s_red[6], s_red[7])));
        float sc = amax * (1.0f / 127.0f);
        out_sc[tg_id] = sc;
        s_red[8] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = s_red[8];
    u = 0u;
    for (uint i = tid; i < f4; i += 256u) {
        ((device char4 *)(out_i8 + bo))[i] = char4(int4(clamp(rint(rv[u++] * inv_sc), -127.0f, 127.0f)));
    }
}

// 10H. ZQ8L0001 Fused Final Residual + RMSNorm(1024) + 26-row FP32 Readout (256 threads/TG, 4 KB SRAM).
kernel void zgl_final_norm_heads26(
    device const float    *x_f32      [[buffer(0)]],
    device const int32_t  *res_i32    [[buffer(1)]],
    device const float    *res_x_sc   [[buffer(2)]],
    device const float    *res_w_sc   [[buffer(3)]],
    device const float    *gain       [[buffer(4)]],
    device const float    *w_heads    [[buffer(5)]], // [26, 1024]
    device const float    *b_heads    [[buffer(6)]], // [26]
    device float          *out_logits [[buffer(7)]],
    constant ZgNormI8Params &p        [[buffer(8)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]]
) {
    if (tg_id >= p.T) return;
    threadgroup float s_red[9];
    threadgroup float4 s_norm[256];
    ulong base = (ulong)tg_id * 1024u;
    float rxs = res_x_sc[tg_id];
    float4 v = ((device const float4 *)(x_f32 + base))[tid] +
               float4(((device const int4 *)(res_i32 + base))[tid]) * (((device const float4 *)res_w_sc)[tid] * rxs);
    float wsq = simd_sum(dot(v, v));
    uint wid = tid >> 5, lid = tid & 31u;
    if (lid == 0u) s_red[wid] = wsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]) + (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);
        s_red[8] = fast::rsqrt(tot * (1.0f / 1024.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_norm[tid] = v * (s_red[8] * ((device const float4 *)gain)[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = wid; r < 26u; r += 8u) {
        device const float4 *w4 = (device const float4 *)(w_heads + (ulong)r * 1024u);
        float acc = 0.0f;
        for (uint i = lid; i < 256u; i += 32u) acc += dot(s_norm[i], w4[i]);
        float sum = simd_sum(acc);
        if (lid == 0u) out_logits[(ulong)tg_id * 26u + r] = sum + b_heads[r];
    }
}
