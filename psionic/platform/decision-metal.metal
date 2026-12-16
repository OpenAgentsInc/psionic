// Native Metal compute shaders for NVIDIA-Nemotron-3.5-Decision-8B
// (Ministral 3 dense GQA Transformer with bidirectional and packed decision
// attention, YaRN RoPE + split-half rotation + Llama 4 query scaling, SwiGLU,
// Metal 4 mpp::tensor_ops::matmul2d BF16/Q8_0/Q4_0 prefill GEMM + SRAM-tiled
// FlashAttention with segment-block skipping, Metal 3.1 simdgroup_matrix
// fallback, and sparse candidate-only LM head readout).
#include <metal_stdlib>
using namespace metal;

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

static inline float nd_bf16_to_f32(uint16_t bits) {
    return as_type<float>(uint(bits) << 16);
}

// Weight storage formats shared with host:
//   0 = BF16 (2 B/elem)
//   1 = F32  (4 B/elem)
//   2 = Q8_0 (34 B per 32 elems: half scale + 32 int8_t)
//   3 = Q4_0 (18 B per 32 elems: half scale + 16 packed uint8_t nibbles, signed -8..7)
struct NdBlockQ8_0 {
    half d;
    int8_t qs[32];
};

struct NdBlockQ4_0 {
    half d;
    uint8_t qs[16];
};

struct NdGemmParams {
    uint T;
    uint N;
    uint K;
    uint add_residual;
    uint fmt;
};

struct NdNormParams {
    uint T;
    uint D;
    float eps;
    uint fmt;
    uint out_mode; // 0 = float, 1 = bfloat, 2 = half
};

struct NdRopeParams {
    uint T;
    uint heads;
    uint head_dim;
    uint apply_q_scale;
    uint orig_max_pos;
    float llama4_beta;
};

struct NdAttnParams {
    uint T;
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint layout; // 0 = own_question, 1 = no_questions, 2 = all_questions
    float scale;
    uint out_mode; // 0 = float, 1 = bfloat, 2 = half
};

struct NdSwigluParams {
    uint total;
    uint out_mode; // 0 = float in-place, 1 = bfloat, 2 = half
};

struct NdEmbedParams {
    uint T;
    uint D;
    uint vocab;
    uint fmt;
};

struct NdReadoutParams {
    uint total_cands;
    uint D;
    uint vocab;
    uint fmt;
};

static inline float nd_read_weight(
    device const uint16_t *w_bf16,
    device const float    *w_f32,
    device const uint8_t  *w_raw,
    uint fmt,
    uint row,
    uint col,
    uint K
) {
    if (fmt == 1) return w_f32[row * K + col];
    if (fmt == 0) return nd_bf16_to_f32(w_bf16[row * K + col]);
    uint blk_per_row = K / 32;
    uint blk = row * blk_per_row + (col >> 5);
    uint in_blk = col & 31;
    if (fmt == 2) {
        device const NdBlockQ8_0 *b = (device const NdBlockQ8_0 *)(w_raw + blk * 34);
        return float(b->d) * float(b->qs[in_blk]);
    }
    device const NdBlockQ4_0 *b = (device const NdBlockQ4_0 *)(w_raw + blk * 18);
    uint8_t packed = b->qs[in_blk >> 1];
    int q = (in_blk & 1) ? int(packed >> 4) : int(packed & 0x0f);
    return float(b->d) * float(q - 8);
}

// Gather [T, D] from embed_tokens (BF16/F32/Q8_0/Q4_0) into f32 hidden.
kernel void nd_embed(
    device const uint16_t *embed_bf16 [[buffer(0)]],
    device const float    *embed_f32  [[buffer(1)]],
    device const int32_t  *token_ids  [[buffer(2)]],
    device float          *out        [[buffer(3)]],
    constant NdEmbedParams &p         [[buffer(4)]],
    uint gid                          [[thread_position_in_grid]]
) {
    uint total = p.T * p.D;
    if (gid >= total) return;
    uint t = gid / p.D;
    uint d = gid - t * p.D;
    int32_t tid = token_ids[t];
    if (tid < 0 || uint(tid) >= p.vocab) {
        out[gid] = 0.0f;
        return;
    }
    out[gid] = nd_read_weight(embed_bf16, embed_f32, (device const uint8_t *)embed_bf16, p.fmt, uint(tid), d, p.D);
}

// Per-token RMSNorm: one threadgroup of 256 threads per token t.
// Supports writing either float out (out_bf16 == 0) or bfloat out_bf16 (out_bf16 == 1).
kernel void nd_rmsnorm(
    device const float    *x          [[buffer(0)]],
    device const uint16_t *gain_bf16  [[buffer(1)]],
    device const float    *gain_f32   [[buffer(2)]],
    device float          *out_f32    [[buffer(3)]],
    device bfloat         *out_bf16   [[buffer(4)]],
    constant NdNormParams &p          [[buffer(5)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint tg_size                      [[threads_per_threadgroup]]
) {
    if (tg_id >= p.T) return;
    threadgroup float s_sum[8];
    uint base = tg_id * p.D;
    float local_sq = 0.0f;
    if ((p.D & 3u) == 0u) {
        device const float4 *x4 = (device const float4 *)(x + base);
        uint d4 = p.D >> 2;
        for (uint i = tid; i < d4; i += tg_size) {
            float4 v = x4[i];
            local_sq += dot(v, v);
        }
    } else {
        for (uint i = tid; i < p.D; i += tg_size) {
            float v = x[base + i];
            local_sq += v * v;
        }
    }
    float warp_sq = simd_sum(local_sq);
    uint warp_id = tid >> 5;
    uint lane_id = tid & 31u;
    if (lane_id == 0u) s_sum[warp_id] = warp_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_warps = (tg_size + 31u) >> 5;
    if (tid == 0u) {
        float total_sq = 0.0f;
        for (uint w = 0u; w < n_warps; w++) total_sq += s_sum[w];
        s_sum[0] = rsqrt(total_sq / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_sum[0];
    if (p.out_mode == 1u) {
        for (uint i = tid; i < p.D; i += tg_size) {
            float g = (p.fmt == 1u) ? gain_f32[i] : nd_bf16_to_f32(gain_bf16[i]);
            out_bf16[base + i] = bfloat(x[base + i] * inv * g);
        }
    } else if (p.out_mode == 2u) {
        device half *out_h = (device half *)out_bf16;
        for (uint i = tid; i < p.D; i += tg_size) {
            float g = (p.fmt == 1u) ? gain_f32[i] : nd_bf16_to_f32(gain_bf16[i]);
            out_h[base + i] = half(x[base + i] * inv * g);
        }
    } else {
        for (uint i = tid; i < p.D; i += tg_size) {
            float g = (p.fmt == 1u) ? gain_f32[i] : nd_bf16_to_f32(gain_bf16[i]);
            out_f32[base + i] = x[base + i] * inv * g;
        }
    }
}

// Small-T GEMV / fallback linear projection Y[T, N] = X[T, K] @ W[N, K]^T (+ residual).
// Supports BF16, F32, Q8_0, and Q4_0 weights. One simdgroup (32 lanes) per (t, n).
kernel void nd_gemm(
    device const float    *X          [[buffer(0)]],
    device const uint16_t *W_bf16     [[buffer(1)]],
    device const float    *W_f32      [[buffer(2)]],
    device float          *Y          [[buffer(3)]],
    constant NdGemmParams &p          [[buffer(4)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint2 tid2                        [[thread_position_in_threadgroup]]
) {
    uint tid = tid2.x;
    uint warp_in_tg = tid >> 5;
    uint lane = tid & 31u;
    uint n = gid.x * 4u + warp_in_tg;
    uint t = gid.y;
    if (t >= p.T || n >= p.N) return;

    device const float *x_row = X + t * p.K;
    float acc = 0.0f;
    if (p.fmt == 1u) {
        device const float *w_row = W_f32 + n * p.K;
        for (uint k = lane; k < p.K; k += 32u) acc += x_row[k] * w_row[k];
    } else if (p.fmt == 0u) {
        device const uint16_t *w_row = W_bf16 + n * p.K;
        uint k = lane;
        for (; k + 96u < p.K; k += 128u) {
            acc += x_row[k]       * nd_bf16_to_f32(w_row[k]);
            acc += x_row[k + 32u] * nd_bf16_to_f32(w_row[k + 32u]);
            acc += x_row[k + 64u] * nd_bf16_to_f32(w_row[k + 64u]);
            acc += x_row[k + 96u] * nd_bf16_to_f32(w_row[k + 96u]);
        }
        for (; k < p.K; k += 32u) acc += x_row[k] * nd_bf16_to_f32(w_row[k]);
    } else if (p.fmt == 2u) {
        uint nb = p.K >> 5;
        device const uint8_t *w_raw = (device const uint8_t *)W_bf16 + (n * nb) * 34u;
        for (uint b = 0u; b < nb; b++) {
            device const NdBlockQ8_0 *blk = (device const NdBlockQ8_0 *)(w_raw + b * 34u);
            acc += x_row[b * 32u + lane] * (float(blk->d) * float(blk->qs[lane]));
        }
    } else {
        uint nb = p.K >> 5;
        device const uint8_t *w_raw = (device const uint8_t *)W_bf16 + (n * nb) * 18u;
        for (uint b = 0u; b < nb; b++) {
            device const NdBlockQ4_0 *blk = (device const NdBlockQ4_0 *)(w_raw + b * 18u);
            uint8_t packed = blk->qs[lane >> 1];
            int q = (lane & 1u) ? int(packed >> 4) : int(packed & 0x0fu);
            acc += x_row[b * 32u + lane] * (float(blk->d) * float(q - 8));
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        uint out_idx = t * p.N + n;
        Y[out_idx] = p.add_residual ? (Y[out_idx] + sum) : sum;
    }
}

// Metal 3.1 fallback tiled simdgroup_matrix prefill GEMM: Y[T, N] = X[T, K] @ W[N, K]^T (+ residual).
// Threadgroup tile: BM=32, BN=64, BK=32 (4 simdgroups = 128 threads, 2x2 simdgroups, each 16x32).
kernel void nd_gemm_tiled(
    device const float    *X          [[buffer(0)]],
    device const uint16_t *W_bf16     [[buffer(1)]],
    device const float    *W_f32      [[buffer(2)]],
    device float          *Y          [[buffer(3)]],
    constant NdGemmParams &p          [[buffer(4)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint2 tid2                        [[thread_position_in_threadgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 64;
    constexpr uint BK = 32;

    uint tid = tid2.x;
    uint sg_id = tid >> 5;       // 0..3
    uint sg_row = (sg_id >> 1) * 16u;
    uint sg_col = (sg_id & 1u) * 32u;

    uint row0 = gid.y * BM;
    uint col0 = gid.x * BN;

    threadgroup half sX[BM * BK]; // [32, 32] row-major
    threadgroup half sW[BN * BK]; // [64, 32] stored as [n, k] (transposed in simdgroup_load!)
    threadgroup float sOut[BM * BN];

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; i++)
        #pragma unroll
        for (uint j = 0; j < 4; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint8_t *w_raw = (device const uint8_t *)W_bf16;
    uint nb = p.K >> 5;

    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        for (uint e = tid; e < BM * BK; e += 128u) {
            uint r = e >> 5;
            uint c = e & 31u;
            uint gr = row0 + r;
            uint gc = k0 + c;
            sX[e] = (gr < p.T && gc < p.K) ? half(X[gr * p.K + gc]) : half(0.0h);
        }
        if (p.fmt == 2u) {
            // 64 rows x 1 block/row = 64 blocks; 2 threads per block (16 elems/thread)
            uint r = tid >> 1;
            uint half_blk = (tid & 1u) * 16u;
            uint gn = col0 + r;
            threadgroup half *dst = sW + r * BK + half_blk;
            if (gn < p.N) {
                device const uint8_t *bp = w_raw + (gn * nb + (k0 >> 5)) * 34u;
                half sc = *(device const half *)bp;
                device const int8_t *qs = (device const int8_t *)(bp + 2u + half_blk);
                #pragma unroll
                for (uint i = 0; i < 16; i++) dst[i] = sc * half(qs[i]);
            } else {
                #pragma unroll
                for (uint i = 0; i < 16; i++) dst[i] = half(0.0h);
            }
        } else if (p.fmt == 3u) {
            uint r = tid >> 1;
            uint half_blk = (tid & 1u) * 8u;
            uint gn = col0 + r;
            threadgroup half *dst = sW + r * BK + (half_blk << 1);
            if (gn < p.N) {
                device const uint8_t *bp = w_raw + (gn * nb + (k0 >> 5)) * 18u;
                half sc = *(device const half *)bp;
                device const uint8_t *qs = bp + 2u + half_blk;
                #pragma unroll
                for (uint j = 0; j < 8; j++) {
                    uint8_t pk = qs[j];
                    dst[2u * j]      = sc * half(int(pk & 0x0fu) - 8);
                    dst[2u * j + 1u] = sc * half(int(pk >> 4) - 8);
                }
            } else {
                #pragma unroll
                for (uint i = 0; i < 16; i++) dst[i] = half(0.0h);
            }
        } else {
            for (uint e = tid; e < BN * BK; e += 128u) {
                uint r = e >> 5;
                uint c = e & 31u;
                uint gn = col0 + r;
                uint gk = k0 + c;
                half wv = half(0.0h);
                if (gn < p.N && gk < p.K) {
                    wv = (p.fmt == 1u) ? half(W_f32[gn * p.K + gk]) : half(nd_bf16_to_f32(W_bf16[gn * p.K + gk]));
                }
                sW[e] = wv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sX + (sg_row + 0u) * BK + kk, BK);
            simdgroup_load(a1, sX + (sg_row + 8u) * BK + kk, BK);
            simdgroup_load(b0, sW + (sg_col +  0u) * BK + kk, BK, ulong2(0, 0), true);
            simdgroup_load(b1, sW + (sg_col +  8u) * BK + kk, BK, ulong2(0, 0), true);
            simdgroup_load(b2, sW + (sg_col + 16u) * BK + kk, BK, ulong2(0, 0), true);
            simdgroup_load(b3, sW + (sg_col + 24u) * BK + kk, BK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0; i < 2; i++)
        #pragma unroll
        for (uint j = 0; j < 4; j++)
            simdgroup_store(acc[i][j], sOut + (sg_row + i * 8u) * BN + (sg_col + j * 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < BM * BN; e += 128u) {
        uint r = e >> 6;
        uint c = e & 63u;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < p.T && gc < p.N) {
            uint idx = gr * p.N + gc;
            Y[idx] = p.add_residual ? (Y[idx] + sOut[e]) : sOut[e];
        }
    }
}

#if __METAL_VERSION__ >= 400
// Metal 4 Neural Accelerator BF16 GEMM: Y[T, N] = X_bf16[T, K] @ W_bf16[N, K]^T (+ residual).
// Zero threadgroup copy: reads device bfloat X and device bfloat W directly via mpp::tensor_ops::matmul2d!
// N-inner grid (gid.x = N tile, gid.y = M tile) with 64x64 tile and 2 simdgroups (64 threads) hits 64.3 TFLOP/s on M5 Max.
kernel void nd_gemm_m4_bf16(
    device const bfloat   *X          [[buffer(0)]],
    device const bfloat   *W          [[buffer(1)]],
    device float          *Y          [[buffer(2)]],
    constant NdGemmParams &p          [[buffer(3)]],
    uint2 gid                         [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    uint row0 = gid.y * 64u;
    uint col0 = gid.x * 64u;
    if (row0 >= p.T || col0 >= p.N) return;
    int nt = int(min(64u, p.T - row0));
    int nr = int(min(64u, p.N - col0));
    int K = int(p.K);
    int N = int(p.N);

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)(X + (ulong)row0 * p.K),
        dextents<int32_t, 2>(K, nt),
        array<int32_t, 2>({1, K})
    );
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        (device bfloat *)(W + (ulong)col0 * p.K),
        dextents<int32_t, 2>(K, nr),
        array<int32_t, 2>({1, K})
    );
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        Y + (ulong)row0 * p.N + col0,
        dextents<int32_t, 2>(nr, nt),
        array<int32_t, 2>({1, N})
    );
    if (p.add_residual != 0u) {
        constexpr auto d_acc = matmul2d_descriptor(
            64, 64, static_cast<int>(dynamic_extent),
            false, true, false, matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<d_acc, execution_simdgroups<2>> op;
        op.run(tX, tW, tC);
    } else {
        constexpr auto d_mul = matmul2d_descriptor(
            64, 64, static_cast<int>(dynamic_extent),
            false, true, false
        );
        matmul2d<d_mul, execution_simdgroups<2>> op;
        op.run(tX, tW, tC);
    }
}

// Metal 4 Neural Accelerator Q8_0 GEMM: Y[T, N] = X_f16[T, K] @ W_q8[N, K]^T (+ residual).
// Uses FP16 activations + FP16 SRAM weight tile (11-bit mantissa -> <3e-4 parity, zero bfloat casts!).
// Tile: TM=128 (2x weight reuse), TN=64, BK=64, N-inner grid.
kernel void nd_gemm_m4_q8_0(
    device const half     *X          [[buffer(0)]],
    device const uint8_t  *W_raw      [[buffer(1)]],
    device float          *Y          [[buffer(2)]],
    constant NdGemmParams &p          [[buffer(3)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint row0 = gid.y * 128u;
    uint col0 = gid.x * 64u;
    if (row0 >= p.T || col0 >= p.N) return;
    int nt = int(min(128u, p.T - row0));
    int nt0 = min(64, nt);
    int nt1 = (nt > 64) ? (nt - 64) : 0;
    int nr = int(min(64u, p.N - col0));
    int K = int(p.K);
    int N = int(p.N);
    uint nb = p.K >> 5;

    threadgroup half W_tg[64 * 64];

    auto tX0_proto = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(X + (ulong)row0 * p.K),
        dextents<int32_t, 2>(64, nt0),
        array<int32_t, 2>({1, K})
    );
    auto tW0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        W_tg,
        dextents<int32_t, 2>(64, nr),
        array<int32_t, 2>({1, 64})
    );
    auto tC0 = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        Y + (ulong)row0 * p.N + col0,
        dextents<int32_t, 2>(nr, nt0),
        array<int32_t, 2>({1, N})
    );
    constexpr auto d = matmul2d_descriptor(
        64, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<d, execution_simdgroups<4>> op;
    auto ct0 = op.template get_destination_cooperative_tensor<decltype(tX0_proto), decltype(tW0), float>();
    auto ct1 = op.template get_destination_cooperative_tensor<decltype(tX0_proto), decltype(tW0), float>();

    if (p.add_residual != 0u) {
        ct0.load(tC0);
        if (nt1 > 0) {
            auto tC1 = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                Y + (ulong)(row0 + 64u) * p.N + col0,
                dextents<int32_t, 2>(nr, nt1),
                array<int32_t, 2>({1, N})
            );
            ct1.load(tC1);
        }
    } else {
        for (int i = 0; i < ct0.get_capacity(); i++) {
            ct0[i] = 0.0f;
            ct1[i] = 0.0f;
        }
    }

    uint r = tid >> 1;      // 0..63
    uint b = tid & 1u;      // 0..1
    uint gn = col0 + r;
    threadgroup half *dst = W_tg + r * 64u + b * 32u;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (gn < p.N) {
            uint blk = gn * nb + (k0 >> 5) + b;
            device const uint8_t *bp = W_raw + (ulong)blk * 34u;
            half sc = *(device const half *)bp;
            device const ushort *q16 = (device const ushort *)(bp + 2u);
            #pragma unroll
            for (uint j = 0u; j < 16u; j++) {
                ushort v = q16[j];
                int8_t q0 = int8_t(v & 0xffu);
                int8_t q1 = int8_t(v >> 8);
                dst[2u * j]      = sc * half(q0);
                dst[2u * j + 1u] = sc * half(q1);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; j++) dst[j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tXk0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            (device half *)(X + (ulong)row0 * p.K + k0),
            dextents<int32_t, 2>(64, nt0),
            array<int32_t, 2>({1, K})
        );
        op.run(tXk0, tW0, ct0);
        if (nt1 > 0) {
            auto tXk1 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                (device half *)(X + (ulong)(row0 + 64u) * p.K + k0),
                dextents<int32_t, 2>(64, nt1),
                array<int32_t, 2>({1, K})
            );
            op.run(tXk1, tW0, ct1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ct0.store(tC0);
    if (nt1 > 0) {
        auto tC1 = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            Y + (ulong)(row0 + 64u) * p.N + col0,
            dextents<int32_t, 2>(nr, nt1),
            array<int32_t, 2>({1, N})
        );
        ct1.store(tC1);
    }
}

// Metal 4 Neural Accelerator Q4_0 GEMM: Y[T, N] = X_f16[T, K] @ W_q4[N, K]^T (+ residual).
// Uses FP16 activations + FP16 SRAM weight tile (11-bit mantissa -> <3e-4 parity, zero bfloat casts!).
// Tile: TM=128 (2x weight reuse), TN=64, BK=64, N-inner grid.
kernel void nd_gemm_m4_q4_0(
    device const half     *X          [[buffer(0)]],
    device const uint8_t  *W_raw      [[buffer(1)]],
    device float          *Y          [[buffer(2)]],
    constant NdGemmParams &p          [[buffer(3)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint row0 = gid.y * 128u;
    uint col0 = gid.x * 64u;
    if (row0 >= p.T || col0 >= p.N) return;
    int nt = int(min(128u, p.T - row0));
    int nt0 = min(64, nt);
    int nt1 = (nt > 64) ? (nt - 64) : 0;
    int nr = int(min(64u, p.N - col0));
    int K = int(p.K);
    int N = int(p.N);
    uint nb = p.K >> 5;

    threadgroup half W_tg[64 * 64];

    auto tX0_proto = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half *)(X + (ulong)row0 * p.K),
        dextents<int32_t, 2>(64, nt0),
        array<int32_t, 2>({1, K})
    );
    auto tW0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        W_tg,
        dextents<int32_t, 2>(64, nr),
        array<int32_t, 2>({1, 64})
    );
    auto tC0 = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        Y + (ulong)row0 * p.N + col0,
        dextents<int32_t, 2>(nr, nt0),
        array<int32_t, 2>({1, N})
    );
    constexpr auto d = matmul2d_descriptor(
        64, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<d, execution_simdgroups<4>> op;
    auto ct0 = op.template get_destination_cooperative_tensor<decltype(tX0_proto), decltype(tW0), float>();
    auto ct1 = op.template get_destination_cooperative_tensor<decltype(tX0_proto), decltype(tW0), float>();

    if (p.add_residual != 0u) {
        ct0.load(tC0);
        if (nt1 > 0) {
            auto tC1 = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
                Y + (ulong)(row0 + 64u) * p.N + col0,
                dextents<int32_t, 2>(nr, nt1),
                array<int32_t, 2>({1, N})
            );
            ct1.load(tC1);
        }
    } else {
        for (int i = 0; i < ct0.get_capacity(); i++) {
            ct0[i] = 0.0f;
            ct1[i] = 0.0f;
        }
    }

    uint r = tid >> 1;      // 0..63
    uint b = tid & 1u;      // 0..1
    uint gn = col0 + r;
    threadgroup half *dst = W_tg + r * 64u + b * 32u;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (gn < p.N) {
            uint blk = gn * nb + (k0 >> 5) + b;
            device const uint8_t *bp = W_raw + (ulong)blk * 18u;
            half sc = *(device const half *)bp;
            device const ushort *q16 = (device const ushort *)(bp + 2u);
            #pragma unroll
            for (uint j = 0u; j < 8u; j++) {
                ushort v = q16[j];
                dst[4u * j + 0u] = sc * half(int(v & 0x0fu) - 8);
                dst[4u * j + 1u] = sc * half(int((v >> 4) & 0x0fu) - 8);
                dst[4u * j + 2u] = sc * half(int((v >> 8) & 0x0fu) - 8);
                dst[4u * j + 3u] = sc * half(int((v >> 12) & 0x0fu) - 8);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 32u; j++) dst[j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tXk0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            (device half *)(X + (ulong)row0 * p.K + k0),
            dextents<int32_t, 2>(64, nt0),
            array<int32_t, 2>({1, K})
        );
        op.run(tXk0, tW0, ct0);
        if (nt1 > 0) {
            auto tXk1 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                (device half *)(X + (ulong)(row0 + 64u) * p.K + k0),
                dextents<int32_t, 2>(64, nt1),
                array<int32_t, 2>({1, K})
            );
            op.run(tXk1, tW0, ct1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ct0.store(tC0);
    if (nt1 > 0) {
        auto tC1 = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            Y + (ulong)(row0 + 64u) * p.N + col0,
            dextents<int32_t, 2>(nr, nt1),
            array<int32_t, 2>({1, N})
        );
        ct1.store(tC1);
    }
}
#endif

// In-place HuggingFace Ministral3 split-half YaRN RoPE + optional Llama 4 query scaling.
kernel void nd_rope_half(
    device float         *V      [[buffer(0)]],
    device const int32_t *pos    [[buffer(1)]],
    device const float   *freqs  [[buffer(2)]],
    constant NdRopeParams &p     [[buffer(3)]],
    uint gid                     [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1;
    uint total = p.T * p.heads * half_d;
    if (gid >= total) return;
    uint i = gid % half_d;
    uint tmp = gid / half_d;
    uint h = tmp % p.heads;
    uint t = tmp / p.heads;

    int32_t position = pos[t];
    float angle = float(position) * freqs[i];
    float c = cos(angle);
    float s = sin(angle);
    float qscale = 1.0f;
    if (p.apply_q_scale && uint(position) >= p.orig_max_pos) {
        qscale = 1.0f + p.llama4_beta * log(float(1u + uint(position) / p.orig_max_pos));
    }
    uint base = (t * p.heads + h) * p.head_dim;
    float x1 = V[base + i];
    float x2 = V[base + half_d + i];
    V[base + i]          = (x1 * c - x2 * s) * qscale;
    V[base + half_d + i] = (x1 * s + x2 * c) * qscale;
}

// Fused RoPE Q -> half (with optional Llama 4 scaling) for FlashAttention.
kernel void nd_rope_q_f16(
    device const float   *Q_in   [[buffer(0)]],
    device half          *Q_out  [[buffer(1)]],
    device const int32_t *pos    [[buffer(2)]],
    device const float   *freqs  [[buffer(3)]],
    constant NdRopeParams &p     [[buffer(4)]],
    uint gid                     [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1;
    uint total = p.T * p.heads * half_d;
    if (gid >= total) return;
    uint i = gid % half_d;
    uint tmp = gid / half_d;
    uint h = tmp % p.heads;
    uint t = tmp / p.heads;

    int32_t position = pos[t];
    float angle = float(position) * freqs[i];
    float c = cos(angle);
    float s = sin(angle);
    float qscale = 1.0f;
    if (p.apply_q_scale && uint(position) >= p.orig_max_pos) {
        qscale = 1.0f + p.llama4_beta * log(float(1u + uint(position) / p.orig_max_pos));
    }
    uint base = (t * p.heads + h) * p.head_dim;
    float x1 = Q_in[base + i];
    float x2 = Q_in[base + half_d + i];
    Q_out[base + i]          = half((x1 * c - x2 * s) * qscale);
    Q_out[base + half_d + i] = half((x1 * s + x2 * c) * qscale);
}

// Fused RoPE K -> half + cast V -> half in one dispatch for FlashAttention!
kernel void nd_rope_kv_f16(
    device const float   *K_in   [[buffer(0)]],
    device const float   *V_in   [[buffer(1)]],
    device half          *K_out  [[buffer(2)]],
    device half          *V_out  [[buffer(3)]],
    device const int32_t *pos    [[buffer(4)]],
    device const float   *freqs  [[buffer(5)]],
    constant NdRopeParams &p     [[buffer(6)]],
    uint gid                     [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1;
    uint total = p.T * p.heads * half_d;
    if (gid >= total) return;
    uint i = gid % half_d;
    uint tmp = gid / half_d;
    uint h = tmp % p.heads;
    uint t = tmp / p.heads;

    int32_t position = pos[t];
    float angle = float(position) * freqs[i];
    float c = cos(angle);
    float s = sin(angle);
    uint base = (t * p.heads + h) * p.head_dim;
    float x1 = K_in[base + i];
    float x2 = K_in[base + half_d + i];
    K_out[base + i]          = half(x1 * c - x2 * s);
    K_out[base + half_d + i] = half(x1 * s + x2 * c);
    V_out[base + i]          = half(V_in[base + i]);
    V_out[base + half_d + i] = half(V_in[base + half_d + i]);
}

#if __METAL_VERSION__ >= 400
// Metal 4 SRAM-tiled FlashAttention for bidirectional & packed decision GQA (head_dim == 128).
// Br=32, Bc=64, 4 simdgroups (128 threads), 21 KB threadgroup SRAM. Zero O(T^2) DRAM matrix!
// Uses direct device-half matmul2d for Q@K^T (32x64x128) and P@V (32x64x64), online softmax,
// and skips completely invisible question-vs-question tiles in packed layouts.
kernel void nd_attn_decision_flash_m4(
    device const half    *Q       [[buffer(0)]],
    device const half    *K       [[buffer(1)]],
    device const half    *V       [[buffer(2)]],
    device const int32_t *seg_ids [[buffer(3)]],
    device float         *O_f32   [[buffer(4)]],
    device bfloat        *O_bf16  [[buffer(5)]],
    constant NdAttnParams &p      [[buffer(6)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint h = gid.x;
    uint t0 = gid.y * 32u;
    if (h >= p.heads || t0 >= p.T) return;
    int nt = int(min(32u, p.T - t0));
    uint group = p.heads / p.kv_heads;
    uint kvh = h / group;
    int qdim = int(p.heads * 128u);
    int kvdim = int(p.kv_heads * 128u);

    threadgroup half    Q_tg[32 * 128];   // 8 KB (reused as O_stg[32*64] float in epilogue)
    threadgroup float   S_mat[32 * 64];   // 8 KB (reused as V_stg[64*64] half on tail nk < 64)
    threadgroup half    P_tg[32 * 64];    // 4 KB
    threadgroup int32_t q_seg[32];
    threadgroup int32_t k_seg[64];
    threadgroup float   alpha_row[32];
    threadgroup float   l_row[32];
    threadgroup uint    tile_flags[2];    // [0] = any_vis, [1] = any_rescale

    // Load Q tile [nt, 128] into SRAM pre-scaled by p.scale
    half h_scale = half(p.scale);
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint dt = idx >> 5;
        uint d4 = (idx & 31u) << 2;
        half4 hv = half4(0.0h);
        if (int(dt) < nt) {
            hv = *(device const half4 *)(Q + (ulong)(t0 + dt) * (ulong)qdim + h * 128u + d4) * h_scale;
        }
        *(threadgroup half4 *)(Q_tg + dt * 128u + d4) = hv;
    }
    if (tid < 32u) {
        q_seg[tid] = (int(tid) < nt) ? seg_ids[t0 + tid] : -1;
        alpha_row[tid] = 1.0f;
        l_row[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using TgHalf2D  = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
    using DevHalf2D = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto tQ = TgHalf2D(Q_tg, dextents<int32_t, 2>(128, nt), array<int32_t, 2>({1, 128}));
    constexpr auto d_qk = matmul2d_descriptor(32, 64, 128, false, true, true);
    matmul2d<d_qk, execution_simdgroups<4>> op_qk;
    constexpr auto d_pv = matmul2d_descriptor(32, 64, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_pv, execution_simdgroups<4>> op_pv;
    auto ct_O0 = op_pv.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    auto ct_O1 = op_pv.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    for (int i = 0; i < ct_O0.get_capacity(); i++) {
        ct_O0[i] = 0.0f;
        ct_O1[i] = 0.0f;
    }

    float m_reg[8], l_reg[8];
    #pragma unroll
    for (int ri = 0; ri < 8; ri++) { m_reg[ri] = -INFINITY; l_reg[ri] = 0.0f; }

    uint sg = tid >> 5;
    int dj = int(tid & 31u);
    bool has_accum = false;

    for (uint j0 = 0u; j0 < p.T; j0 += 64u) {
        int nk = int(min(64u, p.T - j0));
        if (tid < 64u) {
            k_seg[tid] = (int(tid) < nk) ? seg_ids[j0 + tid] : -2;
        }
        if (tid == 0u) {
            tile_flags[0] = (p.layout == 0u) ? 1u : 0u;
            tile_flags[1] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Fast segment-block skip check for packed decision layouts (zero cost when k_seg[0] == 0 state!)
        if (p.layout != 0u && k_seg[0] != 0) {
            int32_t ks0 = k_seg[dj];
            int32_t ks1 = k_seg[dj + 32];
            bool lane_any = false;
            #pragma unroll
            for (int ri = 0; ri < 8; ri++) {
                int dt = int(sg * 8u) + ri;
                if (dt < nt) {
                    int32_t qs = q_seg[dt];
                    if (dj < nk && ((ks0 == 0) || (qs == ks0) || (p.layout == 2u && qs == 0))) lane_any = true;
                    if (dj + 32 < nk && ((ks1 == 0) || (qs == ks1) || (p.layout == 2u && qs == 0))) lane_any = true;
                }
            }
            if (simd_any(lane_any) && dj == 0) tile_flags[0] = 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tile_flags[0] == 0u) continue;
        }

        // Q @ K^T -> S_mat[nt, nk] directly from device half K!
        auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
            S_mat, dextents<int32_t, 2>(nk, nt), array<int32_t, 2>({1, 64})
        );
        auto tK = DevHalf2D(
            (device half *)(K + (ulong)j0 * (ulong)kvdim + kvh * 128u),
            dextents<int32_t, 2>(128, nk),
            array<int32_t, 2>({1, kvdim})
        );
        op_qk.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across 4 simdgroups (8 rows/simdgroup, 2 keys/lane = 64 keys/simdgroup)
        int32_t ks0 = k_seg[dj];
        int32_t ks1 = k_seg[dj + 32];
        bool warp_rescale = false;
        #pragma unroll
        for (int ri = 0; ri < 8; ri++) {
            int dt = int(sg * 8u) + ri;
            if (dt < nt) {
                int32_t qs = q_seg[dt];
                bool v0 = (dj < nk) &&
                    ((p.layout == 0u) || (ks0 == 0) || (qs == ks0) || (p.layout == 2u && qs == 0));
                bool v1 = (dj + 32 < nk) &&
                    ((p.layout == 0u) || (ks1 == 0) || (qs == ks1) || (p.layout == 2u && qs == 0));
                float sc0 = v0 ? S_mat[dt * 64 + dj]      : -INFINITY;
                float sc1 = v1 ? S_mat[dt * 64 + dj + 32] : -INFINITY;
                float tile_max = simd_max(max(sc0, sc1));
                float m_old = m_reg[ri];
                float alpha = 1.0f;
                float p0 = 0.0f, p1 = 0.0f;
                if (tile_max > -INFINITY) {
                    float m_new = max(m_old, tile_max);
                    alpha = (m_old > -INFINITY) ? exp(m_old - m_new) : 0.0f;
                    if (alpha != 1.0f) warp_rescale = true;
                    p0 = v0 ? exp(sc0 - m_new) : 0.0f;
                    p1 = v1 ? exp(sc1 - m_new) : 0.0f;
                    float tile_sum = simd_sum(p0 + p1);
                    m_reg[ri] = m_new;
                    l_reg[ri] = l_reg[ri] * alpha + tile_sum;
                }
                if (dj == 0) alpha_row[dt] = alpha;
                P_tg[dt * 64 + dj]      = half(p0);
                P_tg[dt * 64 + dj + 32] = half(p1);
            }
        }
        if (dj == 0 && warp_rescale) tile_flags[1] = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_accum && tile_flags[1] != 0u) {
            for (int i = 0; i < ct_O0.get_capacity(); i++) {
                if (ct_O0.is_valid_element(i)) {
                    auto idx = ct_O0.get_multidimensional_index(i);
                    ct_O0[i] *= alpha_row[idx[1]];
                }
            }
            for (int i = 0; i < ct_O1.get_capacity(); i++) {
                if (ct_O1.is_valid_element(i)) {
                    auto idx = ct_O1.get_multidimensional_index(i);
                    ct_O1[i] *= alpha_row[idx[1]];
                }
            }
        }

        auto tP = TgHalf2D(P_tg, dextents<int32_t, 2>(64, nt), array<int32_t, 2>({1, 64}));
        if (nk == 64) {
            auto tV0 = DevHalf2D(
                (device half *)(V + (ulong)j0 * (ulong)kvdim + kvh * 128u),
                dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, kvdim})
            );
            auto tV1 = DevHalf2D(
                (device half *)(V + (ulong)j0 * (ulong)kvdim + kvh * 128u + 64u),
                dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, kvdim})
            );
            op_pv.run(tP, tV0, ct_O0);
            op_pv.run(tP, tV1, ct_O1);
        } else {
            // Tail tile (nk < 64): stage V0 then V1 into S_mat (8 KB = 64*64 half)
            threadgroup half *V_stg = (threadgroup half *)S_mat;
            for (uint idx = tid; idx < 1024u; idx += 128u) {
                uint dk = idx >> 4;
                uint d4 = (idx & 15u) << 2;
                half4 hv = (int(dk) < nk)
                    ? *(device const half4 *)(V + (ulong)(j0 + dk) * (ulong)kvdim + kvh * 128u + d4)
                    : half4(0.0h);
                *(threadgroup half4 *)(V_stg + dk * 64u + d4) = hv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tV0 = TgHalf2D(V_stg, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
            op_pv.run(tP, tV0, ct_O0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 1024u; idx += 128u) {
                uint dk = idx >> 4;
                uint d4 = (idx & 15u) << 2;
                half4 hv = (int(dk) < nk)
                    ? *(device const half4 *)(V + (ulong)(j0 + dk) * (ulong)kvdim + kvh * 128u + 64u + d4)
                    : half4(0.0h);
                *(threadgroup half4 *)(V_stg + dk * 64u + d4) = hv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tV1 = TgHalf2D(V_stg, dextents<int32_t, 2>(64, 64), array<int32_t, 2>({1, 64}));
            op_pv.run(tP, tV1, ct_O1);
        }
        has_accum = true;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (dj == 0) {
        #pragma unroll
        for (int ri = 0; ri < 8; ri++) {
            int dt = int(sg * 8u) + ri;
            if (dt < nt) l_row[dt] = (l_reg[ri] > 0.0f) ? (1.0f / l_reg[ri]) : 0.0f;
        }
    }
    // Reuse Q_tg (32*128 half = 32*64 float!) as float staging buffer for O0 then O1
    threadgroup float *O_stg = (threadgroup float *)Q_tg;
    auto tO = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        O_stg, dextents<int32_t, 2>(64, nt), array<int32_t, 2>({1, 64})
    );
    ct_O0.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.out_mode == 1u) {
        for (uint idx = tid; idx < uint(nt) * 16u; idx += 128u) {
            uint dt = idx >> 4;
            uint dc = (idx & 15u) << 2;
            float inv = l_row[dt];
            ulong oidx = (ulong)(t0 + dt) * (ulong)qdim + h * 128u + dc;
            float4 ov = *(threadgroup const float4 *)(O_stg + dt * 64u + dc) * inv;
            O_bf16[oidx + 0u] = bfloat(ov.x);
            O_bf16[oidx + 1u] = bfloat(ov.y);
            O_bf16[oidx + 2u] = bfloat(ov.z);
            O_bf16[oidx + 3u] = bfloat(ov.w);
        }
    } else if (p.out_mode == 2u) {
        device half *O_h = (device half *)O_bf16;
        for (uint idx = tid; idx < uint(nt) * 16u; idx += 128u) {
            uint dt = idx >> 4;
            uint dc = (idx & 15u) << 2;
            float inv = l_row[dt];
            ulong oidx = (ulong)(t0 + dt) * (ulong)qdim + h * 128u + dc;
            *(device half4 *)(O_h + oidx) = half4(*(threadgroup const float4 *)(O_stg + dt * 64u + dc) * inv);
        }
    } else {
        for (uint idx = tid; idx < uint(nt) * 16u; idx += 128u) {
            uint dt = idx >> 4;
            uint dc = (idx & 15u) << 2;
            float inv = l_row[dt];
            ulong oidx = (ulong)(t0 + dt) * (ulong)qdim + h * 128u + dc;
            *(device float4 *)(O_f32 + oidx) = *(threadgroup const float4 *)(O_stg + dt * 64u + dc) * inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ct_O1.store(tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.out_mode == 1u) {
        for (uint idx = tid; idx < uint(nt) * 16u; idx += 128u) {
            uint dt = idx >> 4;
            uint dc = (idx & 15u) << 2;
            float inv = l_row[dt];
            ulong oidx = (ulong)(t0 + dt) * (ulong)qdim + h * 128u + 64u + dc;
            float4 ov = *(threadgroup const float4 *)(O_stg + dt * 64u + dc) * inv;
            O_bf16[oidx + 0u] = bfloat(ov.x);
            O_bf16[oidx + 1u] = bfloat(ov.y);
            O_bf16[oidx + 2u] = bfloat(ov.z);
            O_bf16[oidx + 3u] = bfloat(ov.w);
        }
    } else if (p.out_mode == 2u) {
        device half *O_h = (device half *)O_bf16;
        for (uint idx = tid; idx < uint(nt) * 16u; idx += 128u) {
            uint dt = idx >> 4;
            uint dc = (idx & 15u) << 2;
            float inv = l_row[dt];
            ulong oidx = (ulong)(t0 + dt) * (ulong)qdim + h * 128u + 64u + dc;
            *(device half4 *)(O_h + oidx) = half4(*(threadgroup const float4 *)(O_stg + dt * 64u + dc) * inv);
        }
    } else {
        for (uint idx = tid; idx < uint(nt) * 16u; idx += 128u) {
            uint dt = idx >> 4;
            uint dc = (idx & 15u) << 2;
            float inv = l_row[dt];
            ulong oidx = (ulong)(t0 + dt) * (ulong)qdim + h * 128u + 64u + dc;
            *(device float4 *)(O_f32 + oidx) = *(threadgroup const float4 *)(O_stg + dt * 64u + dc) * inv;
        }
    }
}
#endif

// General fallback bidirectional & packed decision GQA attention (any head_dim <= 256).
// One simdgroup (32 lanes) per (t, head).
kernel void nd_attn_decision(
    device const float   *Q       [[buffer(0)]],
    device const float   *K       [[buffer(1)]],
    device const float   *V       [[buffer(2)]],
    device const int32_t *seg_ids [[buffer(3)]],
    device float         *O       [[buffer(4)]],
    device bfloat        *O_bf16  [[buffer(5)]],
    constant NdAttnParams &p      [[buffer(6)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint2 lane2                   [[thread_position_in_threadgroup]]
) {
    uint lane = lane2.x;
    uint h = gid.x;
    uint t = gid.y;
    if (t >= p.T || h >= p.heads) return;

    uint group = p.heads / p.kv_heads;
    uint kvh = h / group;
    uint qdim = p.heads * p.head_dim;
    uint kvdim = p.kv_heads * p.head_dim;
    device const float *q_ptr = Q + t * qdim + h * p.head_dim;
    int32_t qs = seg_ids[t];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[8];
    uint per_lane = (p.head_dim + 31u) >> 5;
    for (uint u = 0u; u < per_lane; u++) acc[u] = 0.0f;

    for (uint j = 0u; j < p.T; j++) {
        int32_t ks = seg_ids[j];
        bool vis = (p.layout == 0u) || (ks == 0) || (qs == ks) || (p.layout == 2u && qs == 0);
        if (!vis) continue;

        device const float *k_ptr = K + j * kvdim + kvh * p.head_dim;
        float dot = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) dot += q_ptr[d] * k_ptr[d];
        float sc = simd_sum(dot) * p.scale;
        float new_m = max(m_i, sc);
        float alpha = (l_i > 0.0f) ? exp(m_i - new_m) : 0.0f;
        float beta = exp(sc - new_m);
        l_i = l_i * alpha + beta;
        m_i = new_m;

        device const float *v_ptr = V + j * kvdim + kvh * p.head_dim;
        for (uint u = 0u; u < per_lane; u++) {
            uint d = lane + u * 32u;
            if (d < p.head_dim) acc[u] = acc[u] * alpha + beta * v_ptr[d];
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint obase = t * qdim + h * p.head_dim;
    if (p.out_mode == 1u) {
        for (uint u = 0u; u < per_lane; u++) {
            uint d = lane + u * 32u;
            if (d < p.head_dim) O_bf16[obase + d] = bfloat(acc[u] * inv_l);
        }
    } else if (p.out_mode == 2u) {
        device half *O_h = (device half *)O_bf16;
        for (uint u = 0u; u < per_lane; u++) {
            uint d = lane + u * 32u;
            if (d < p.head_dim) O_h[obase + d] = half(acc[u] * inv_l);
        }
    } else {
        for (uint u = 0u; u < per_lane; u++) {
            uint d = lane + u * 32u;
            if (d < p.head_dim) O[obase + d] = acc[u] * inv_l;
        }
    }
}

// Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i] (float in-place, bfloat, or half).
kernel void nd_swiglu(
    device float         *gate     [[buffer(0)]],
    device const float   *up       [[buffer(1)]],
    device bfloat        *out_bf16 [[buffer(2)]],
    constant NdSwigluParams &p     [[buffer(3)]],
    uint gid                       [[thread_position_in_grid]]
) {
    if (gid >= p.total) return;
    float g = gate[gid];
    float v = (g / (1.0f + exp(-g))) * up[gid];
    if (p.out_mode == 1u) out_bf16[gid] = bfloat(v);
    else if (p.out_mode == 2u) ((device half *)out_bf16)[gid] = half(v);
    else gate[gid] = v;
}

// Sparse candidate-only LM head readout: one simdgroup (32 lanes) per candidate.
kernel void nd_readout_cand(
    device const float    *normed_h     [[buffer(0)]],
    device const uint16_t *lm_head_bf16 [[buffer(1)]],
    device const float    *lm_head_f32  [[buffer(2)]],
    device const int32_t  *readout_rows [[buffer(3)]],
    device const int32_t  *cand_ids     [[buffer(4)]],
    device float          *out_logits   [[buffer(5)]],
    constant NdReadoutParams &p         [[buffer(6)]],
    uint tg_id                          [[threadgroup_position_in_grid]],
    uint lane                           [[thread_position_in_threadgroup]]
) {
    if (tg_id >= p.total_cands) return;
    int32_t row = readout_rows[tg_id];
    int32_t cid = cand_ids[tg_id];
    if (row < 0 || cid < 0 || uint(cid) >= p.vocab) {
        if (lane == 0u) out_logits[tg_id] = 0.0f;
        return;
    }
    device const float *h = normed_h + uint(row) * p.D;
    device const uint8_t *w_raw = (device const uint8_t *)lm_head_bf16;
    float acc = 0.0f;
    for (uint i = lane; i < p.D; i += 32u) {
        acc += h[i] * nd_read_weight(lm_head_bf16, lm_head_f32, w_raw, p.fmt, uint(cid), i, p.D);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) out_logits[tg_id] = sum;
}
