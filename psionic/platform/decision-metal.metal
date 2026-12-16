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
    uint T_pad;
    uint heads;
    uint head_dim;
    uint apply_q_scale;
    uint orig_max_pos;
    float llama4_beta;
    float q_attn_scale; // pre-scale Q by (1/sqrt(hd)) * log2(e) for head-major FlashAttention
};

struct NdAttnParams {
    uint T;
    uint T_pad;
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint layout; // 0 = own_question, 1 = no_questions, 2 = all_questions
    uint state_len;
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
    uint out_f16; // 1 = write half residual stream (W8A8 fast path), 0 = write float
};

struct NdReadoutParams {
    uint total_cands;
    uint D;
    uint vocab;
    uint fmt;
};

struct NdResNormI8Params {
    uint T;
    uint D;
    float eps;
    uint gain_fmt;     // 0 = BF16, 1 = F32
    uint has_res;      // 1 = add residual from res_i32 * res_x_sc[t] * res_w_sc[d]
    uint out_f32_only; // 1 = write float out_f32 (final norm), 0 = write int8 out_i8 + float out_sc
};

struct NdRopeQkvI32Params {
    uint T;
    uint T_pad;
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint orig_max_pos;
    float llama4_beta;
    float q_attn_scale;
    uint out_f16; // 1 = write head-major half Q/K/V, 0 = write token-major float Q/K/V
};

struct NdSwigluI32Params {
    uint T;
    uint HID;
};

struct NdQuantActParams {
    uint T;
    uint D;
    uint is_f16; // 1 = half input, 0 = float input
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

// Gather [T, D] from embed_tokens (BF16/F32/Q8_0/Q4_0) into f32 or f16 hidden.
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
    float v = 0.0f;
    if (tid >= 0 && uint(tid) < p.vocab) {
        v = nd_read_weight(embed_bf16, embed_f32, (device const uint8_t *)embed_bf16, p.fmt, uint(tid), d, p.D);
    }
    if (p.out_f16 != 0u) {
        ((device half *)out)[gid] = half(v);
    } else {
        out[gid] = v;
    }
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

// Metal 4 Neural Accelerator native INT8 GEMM: Y_i32[T, N] = X_i8[T, K] @ W_i8[N, K]^T.
// Dedicated single-instantiation static-extent kernels (ZERO dextents fallback branch inside the
// same kernel -> avoids Metal 4 register/SRAM bloat -> hits 128.0 TOPS on GU, 118.9 TOPS on O!).
kernel void nd_gemm_m4_i8_128x64_static(
    device const int8_t   *X          [[buffer(0)]],
    device const int8_t   *W          [[buffer(1)]],
    device int32_t        *Y          [[buffer(2)]],
    constant NdGemmParams &p          [[buffer(3)]],
    uint2 gid                         [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    uint row0 = gid.y * 128u;
    uint col0 = gid.x * 64u;
    if (row0 >= p.T || col0 >= p.N) return;
    int K = int(p.K);
    int N = int(p.N);
    auto tX = tensor<device int8_t, extents<int32_t, dynamic_extent, 128>, tensor_inline>(
        (device int8_t *)(X + (ulong)row0 * p.K),
        extents<int32_t, dynamic_extent, 128>(K),
        array<int32_t, 2>({1, K})
    );
    auto tW = tensor<device int8_t, extents<int32_t, dynamic_extent, 64>, tensor_inline>(
        (device int8_t *)(W + (ulong)col0 * p.K),
        extents<int32_t, dynamic_extent, 64>(K),
        array<int32_t, 2>({1, K})
    );
    auto tC = tensor<device int32_t, extents<int32_t, 64, 128>, tensor_inline>(
        Y + (ulong)row0 * p.N + col0,
        extents<int32_t, 64, 128>(),
        array<int32_t, 2>({1, N})
    );
    constexpr auto d = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent), false, true, false
    );
    matmul2d<d, execution_simdgroups<4>> op;
    op.run(tX, tW, tC);
}

kernel void nd_gemm_m4_i8_64x128_static(
    device const int8_t   *X          [[buffer(0)]],
    device const int8_t   *W          [[buffer(1)]],
    device int32_t        *Y          [[buffer(2)]],
    constant NdGemmParams &p          [[buffer(3)]],
    uint gid                          [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    // 1D M-inner scheduling: sweeps all M-tiles for each 128-col W stripe back-to-back so
    // cold 117 MB W13 is streamed from DRAM ONCE (127.6 TOPS vs 116.9 TOPS 2D grid, -5.9 ms!).
    uint m_tiles = p.T >> 6;
    uint m_i = gid % m_tiles;
    uint n_i = gid / m_tiles;
    uint row0 = m_i * 64u;
    uint col0 = n_i * 128u;
    if (row0 >= p.T || col0 >= p.N) return;
    int K = int(p.K);
    int N = int(p.N);
    auto tX = tensor<device int8_t, extents<int32_t, dynamic_extent, 64>, tensor_inline>(
        (device int8_t *)(X + (ulong)row0 * p.K),
        extents<int32_t, dynamic_extent, 64>(K),
        array<int32_t, 2>({1, K})
    );
    auto tW = tensor<device int8_t, extents<int32_t, dynamic_extent, 128>, tensor_inline>(
        (device int8_t *)(W + (ulong)col0 * p.K),
        extents<int32_t, dynamic_extent, 128>(K),
        array<int32_t, 2>({1, K})
    );
    auto tC = tensor<device int32_t, extents<int32_t, 128, 64>, tensor_inline>(
        Y + (ulong)row0 * p.N + col0,
        extents<int32_t, 128, 64>(),
        array<int32_t, 2>({1, N})
    );
    constexpr auto d = matmul2d_descriptor(
        64, 128, static_cast<int>(dynamic_extent), false, true, false
    );
    matmul2d<d, execution_simdgroups<4>> op;
    op.run(tX, tW, tC);
}

kernel void nd_gemm_m4_i8_48x128_static(
    device const int8_t   *X          [[buffer(0)]],
    device const int8_t   *W          [[buffer(1)]],
    device int32_t        *Y          [[buffer(2)]],
    constant NdGemmParams &p          [[buffer(3)]],
    uint gid                          [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    // 48x128 SG4 1D M-inner: saves padding rows when ceil(T/48)*48 < ceil(T/64)*64 (e.g. T=997 -> 1008 vs 1024!).
    uint m_tiles = p.T / 48u;
    uint m_i = gid % m_tiles;
    uint n_i = gid / m_tiles;
    uint row0 = m_i * 48u;
    uint col0 = n_i * 128u;
    if (row0 >= p.T || col0 >= p.N) return;
    int K = int(p.K);
    int N = int(p.N);
    auto tX = tensor<device int8_t, extents<int32_t, dynamic_extent, 48>, tensor_inline>(
        (device int8_t *)(X + (ulong)row0 * p.K),
        extents<int32_t, dynamic_extent, 48>(K),
        array<int32_t, 2>({1, K})
    );
    auto tW = tensor<device int8_t, extents<int32_t, dynamic_extent, 128>, tensor_inline>(
        (device int8_t *)(W + (ulong)col0 * p.K),
        extents<int32_t, dynamic_extent, 128>(K),
        array<int32_t, 2>({1, K})
    );
    auto tC = tensor<device int32_t, extents<int32_t, 128, 48>, tensor_inline>(
        Y + (ulong)row0 * p.N + col0,
        extents<int32_t, 128, 48>(),
        array<int32_t, 2>({1, N})
    );
    constexpr auto d = matmul2d_descriptor(
        48, 128, static_cast<int>(dynamic_extent), false, true, false
    );
    matmul2d<d, execution_simdgroups<4>> op;
    op.run(tX, tW, tC);
}

kernel void nd_gemm_m4_i8_raw_64x64(
    device const int8_t   *X          [[buffer(0)]],
    device const int8_t   *W          [[buffer(1)]],
    device int32_t        *Y          [[buffer(2)]],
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
    auto tX = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t *)(X + (ulong)row0 * p.K),
        dextents<int32_t, 2>(K, nt),
        array<int32_t, 2>({1, K})
    );
    auto tW = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t *)(W + (ulong)col0 * p.K),
        dextents<int32_t, 2>(K, nr),
        array<int32_t, 2>({1, K})
    );
    auto tC = tensor<device int32_t, dextents<int32_t, 2>, tensor_inline>(
        Y + (ulong)row0 * p.N + col0,
        dextents<int32_t, 2>(nr, nt),
        array<int32_t, 2>({1, N})
    );
    constexpr auto d = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, true, false
    );
    matmul2d<d, execution_simdgroups<2>> op;
    op.run(tX, tW, tC);
}
#endif

// Fused (optional int32 dequant residual add) + RMSNorm + dynamic per-row int8 quantization (or f32 final norm).
// Uses half residual stream x (2 B/elem -> 2x lower DRAM traffic, 11-bit mantissa) with full FP32 arithmetic!
// One threadgroup of 256 threads per token t. Register-cached for D <= 4096 (zero SRAM spills, single DRAM pass!).
kernel void nd_res_rmsnorm_i8(
    device half           *x          [[buffer(0)]],
    device const int32_t  *res_i32    [[buffer(1)]],
    device const float    *res_x_sc   [[buffer(2)]],
    device const float    *res_w_sc   [[buffer(3)]],
    device const uint16_t *gain_bf16  [[buffer(4)]],
    device const float    *gain_f32   [[buffer(5)]],
    device float          *out_f32    [[buffer(6)]],
    device int8_t         *out_i8     [[buffer(7)]],
    device float          *out_sc     [[buffer(8)]],
    constant NdResNormI8Params &p     [[buffer(9)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint tg_size                      [[threads_per_threadgroup]]
) {
    if (tg_id >= p.T) return;
    threadgroup float s_red[10];
    ulong base = (ulong)tg_id * p.D;
    float rxs = (p.has_res != 0u) ? res_x_sc[tg_id] : 0.0f;

    float local_sq = 0.0f;
    // Fast register path for D <= 4096 and D % 4 == 0 (exact Decision-8B D=4096 and synthetic D=64/128!)
    if (p.D <= 4096u && (p.D & 3u) == 0u && tg_size == 256u) {
        uint d4 = p.D >> 2;
        float4 rv[4];
        device half4 *x4 = (device half4 *)(x + base);
        device const int4 *r4 = (device const int4 *)(res_i32 + base);
        device const float4 *ws4 = (device const float4 *)res_w_sc;
        uint n_it = 0u;
        for (uint i = tid; i < d4; i += 256u) {
            float4 v = float4(x4[i]);
            if (p.has_res != 0u) {
                v += float4(r4[i]) * (ws4[i] * rxs);
                x4[i] = half4(v);
            }
            rv[n_it++] = v;
            local_sq += dot(v, v);
        }
        float wsq = simd_sum(local_sq);
        uint wid = tid >> 5;
        uint lid = tid & 31u;
        if (lid == 0u) s_red[wid] = wsq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
            s_red[8] = fast::rsqrt(tot / float(p.D) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = s_red[8];

        if (p.out_f32_only != 0u) {
            device float4 *of4 = (device float4 *)(out_f32 + base);
            uint u = 0u;
            for (uint i = tid; i < d4; i += 256u) {
                float4 g;
                if (p.gain_fmt == 1u) {
                    g = ((device const float4 *)gain_f32)[i];
                } else {
                    ushort4 gb = ((device const ushort4 *)gain_bf16)[i];
                    g = as_type<float4>(uint4(gb) << 16);
                }
                of4[i] = rv[u++] * (inv * g);
            }
            return;
        }

        float local_max = 0.0f;
        uint u = 0u;
        for (uint i = tid; i < d4; i += 256u) {
            float4 g;
            if (p.gain_fmt == 1u) {
                g = ((device const float4 *)gain_f32)[i];
            } else {
                ushort4 gb = ((device const ushort4 *)gain_bf16)[i];
                g = as_type<float4>(uint4(gb) << 16);
            }
            float4 nv = rv[u] * (inv * g);
            rv[u++] = nv;
            float4 av = fabs(nv);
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
            s_red[9] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_sc = s_red[9];
        device char4 *oi4 = (device char4 *)(out_i8 + base);
        u = 0u;
        for (uint i = tid; i < d4; i += 256u) {
            float4 qf = clamp(rint(rv[u++] * inv_sc), -127.0f, 127.0f);
            oi4[i] = char4(int4(qf));
        }
        return;
    }

    // General fallback for arbitrary D
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = float(x[base + i]);
        if (p.has_res != 0u) {
            v += float(res_i32[base + i]) * (res_w_sc[i] * rxs);
            x[base + i] = half(v);
        }
        local_sq += v * v;
    }
    float wsq = simd_sum(local_sq);
    uint wid = tid >> 5;
    uint lid = tid & 31u;
    if (lid == 0u) s_red[wid] = wsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_warps = (tg_size + 31u) >> 5;
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint w = 0u; w < n_warps; w++) tot += s_red[w];
        s_red[8] = fast::rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_red[8];
    if (p.out_f32_only != 0u) {
        for (uint i = tid; i < p.D; i += tg_size) {
            float g = (p.gain_fmt == 1u) ? gain_f32[i] : nd_bf16_to_f32(gain_bf16[i]);
            out_f32[base + i] = float(x[base + i]) * inv * g;
        }
        return;
    }
    float local_max = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float g = (p.gain_fmt == 1u) ? gain_f32[i] : nd_bf16_to_f32(gain_bf16[i]);
        local_max = max(local_max, fabs(float(x[base + i]) * inv * g));
    }
    float wmax = simd_max(local_max);
    if (lid == 0u) s_red[wid] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float amax = 0.0f;
        for (uint w = 0u; w < n_warps; w++) amax = max(amax, s_red[w]);
        float sc = amax * (1.0f / 127.0f);
        out_sc[tg_id] = sc;
        s_red[9] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = s_red[9];
    for (uint i = tid; i < p.D; i += tg_size) {
        float g = (p.gain_fmt == 1u) ? gain_f32[i] : nd_bf16_to_f32(gain_bf16[i]);
        float qf = clamp(rint((float(x[base + i]) * inv * g) * inv_sc), -127.0f, 127.0f);
        out_i8[base + i] = int8_t(int(qf));
    }
}

// Fused dequant_i32 + split-half YaRN RoPE (Q with Llama 4 scaling, K) + V copy from fused QKV_i32.
// When out_f16 != 0: writes head-major [H, T_pad, HD] / [KVH, T_pad, HD] with Q pre-scaled by q_attn_scale
// and tail rows [T .. T_pad-1] zeroed for zero-branch static-extent FlashAttention!
kernel void nd_rope_qkv_i32(
    device const int32_t *QKV_i32 [[buffer(0)]],
    device const float   *X_sc    [[buffer(1)]],
    device const float   *W_sc    [[buffer(2)]],
    device const int32_t *pos     [[buffer(3)]],
    device const float   *freqs   [[buffer(4)]],
    device half          *Q_out   [[buffer(5)]],
    device half          *K_out   [[buffer(6)]],
    device half          *V_out   [[buffer(7)]],
    constant NdRopeQkvI32Params &p [[buffer(8)]],
    uint gid                      [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1;
    uint tot_heads = p.heads + 2u * p.kv_heads;
    uint T_eff = (p.out_f16 != 0u) ? p.T_pad : p.T;
    uint total = T_eff * tot_heads * half_d;
    if (gid >= total) return;
    uint i = gid % half_d;
    uint tmp = gid / half_d;
    uint hh = tmp % tot_heads;
    uint t = tmp / tot_heads;

    if (p.out_f16 != 0u && t >= p.T) {
        if (hh < p.heads) {
            ulong oidx = ((ulong)hh * p.T_pad + t) * p.head_dim + i;
            Q_out[oidx] = half(0.0h);
            Q_out[oidx + half_d] = half(0.0h);
        } else if (hh < p.heads + p.kv_heads) {
            uint kh = hh - p.heads;
            ulong oidx = ((ulong)kh * p.T_pad + t) * p.head_dim + i;
            K_out[oidx] = half(0.0h);
            K_out[oidx + half_d] = half(0.0h);
        } else {
            uint vh = hh - p.heads - p.kv_heads;
            ulong oidx = ((ulong)vh * p.T_pad + t) * p.head_dim + i;
            V_out[oidx] = half(0.0h);
            V_out[oidx + half_d] = half(0.0h);
        }
        return;
    }

    uint qdim = p.heads * p.head_dim;
    uint kvdim = p.kv_heads * p.head_dim;
    uint qkv_dim = qdim + 2u * kvdim;
    ulong row_in = (ulong)t * qkv_dim;
    float xs = X_sc[t];

    if (hh < p.heads) {
        uint col0 = hh * p.head_dim + i;
        uint col1 = col0 + half_d;
        float x1 = float(QKV_i32[row_in + col0]) * (xs * W_sc[col0]);
        float x2 = float(QKV_i32[row_in + col1]) * (xs * W_sc[col1]);
        int32_t position = pos[t];
        float c;
        float s = fast::sincos(float(position) * freqs[i], c);
        float qscale = 1.0f;
        if (uint(position) >= p.orig_max_pos) {
            qscale = 1.0f + p.llama4_beta * fast::log(float(1u + uint(position) / p.orig_max_pos));
        }
        if (p.out_f16 != 0u) {
            qscale *= p.q_attn_scale;
            ulong oidx = ((ulong)hh * p.T_pad + t) * p.head_dim + i;
            Q_out[oidx]          = half((x1 * c - x2 * s) * qscale);
            Q_out[oidx + half_d] = half((x1 * s + x2 * c) * qscale);
        } else {
            ulong oidx = (ulong)t * qdim + col0;
            device float *Qf = (device float *)Q_out;
            Qf[oidx]          = (x1 * c - x2 * s) * qscale;
            Qf[oidx + half_d] = (x1 * s + x2 * c) * qscale;
        }
    } else if (hh < p.heads + p.kv_heads) {
        uint kh = hh - p.heads;
        uint off = kh * p.head_dim + i;
        uint col0 = qdim + off;
        uint col1 = col0 + half_d;
        float x1 = float(QKV_i32[row_in + col0]) * (xs * W_sc[col0]);
        float x2 = float(QKV_i32[row_in + col1]) * (xs * W_sc[col1]);
        int32_t position = pos[t];
        float c;
        float s = fast::sincos(float(position) * freqs[i], c);
        float o1 = x1 * c - x2 * s;
        float o2 = x1 * s + x2 * c;
        if (p.out_f16 != 0u) {
            ulong oidx = ((ulong)kh * p.T_pad + t) * p.head_dim + i;
            K_out[oidx]          = half(o1);
            K_out[oidx + half_d] = half(o2);
        } else {
            ulong oidx = (ulong)t * kvdim + off;
            device float *Kf = (device float *)K_out;
            Kf[oidx]          = o1;
            Kf[oidx + half_d] = o2;
        }
    } else {
        uint vh = hh - p.heads - p.kv_heads;
        uint off = vh * p.head_dim + i;
        uint col0 = qdim + kvdim + off;
        uint col1 = col0 + half_d;
        float o1 = float(QKV_i32[row_in + col0]) * (xs * W_sc[col0]);
        float o2 = float(QKV_i32[row_in + col1]) * (xs * W_sc[col1]);
        if (p.out_f16 != 0u) {
            ulong oidx = ((ulong)vh * p.T_pad + t) * p.head_dim + i;
            V_out[oidx]          = half(o1);
            V_out[oidx + half_d] = half(o2);
        } else {
            ulong oidx = (ulong)t * kvdim + off;
            device float *Vf = (device float *)V_out;
            Vf[oidx]          = o1;
            Vf[oidx + half_d] = o2;
        }
    }
}

// Quantize half or float activation [T, D] -> dynamic per-row int8_t [T, D] + float scale [T].
// One threadgroup of 256 threads per token t. Register-cached for D <= 4096.
kernel void nd_quant_act_i8(
    device const void     *X_in       [[buffer(0)]],
    device int8_t         *out_i8     [[buffer(1)]],
    device float          *out_sc     [[buffer(2)]],
    constant NdQuantActParams &p      [[buffer(3)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint tg_size                      [[threads_per_threadgroup]]
) {
    if (tg_id >= p.T) return;
    threadgroup float s_red[8];
    ulong base = (ulong)tg_id * p.D;
    uint wid = tid >> 5;
    uint lid = tid & 31u;

    if (p.D <= 4096u && (p.D & 3u) == 0u && tg_size == 256u) {
        uint d4 = p.D >> 2;
        float4 rv[4];
        float local_max = 0.0f;
        uint u = 0u;
        if (p.is_f16 != 0u) {
            device const half4 *xh = (device const half4 *)((device const half *)X_in + base);
            for (uint i = tid; i < d4; i += 256u) {
                float4 v = float4(xh[i]);
                rv[u++] = v;
                float4 av = fabs(v);
                local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
            }
        } else {
            device const float4 *xf = (device const float4 *)((device const float *)X_in + base);
            for (uint i = tid; i < d4; i += 256u) {
                float4 v = xf[i];
                rv[u++] = v;
                float4 av = fabs(v);
                local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
            }
        }
        float wmax = simd_max(local_max);
        if (lid == 0u) s_red[wid] = wmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float amax = max(max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3])),
                             max(max(s_red[4], s_red[5]), max(s_red[6], s_red[7])));
            float sc = amax * (1.0f / 127.0f);
            out_sc[tg_id] = sc;
            s_red[0] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_sc = s_red[0];
        device char4 *oi4 = (device char4 *)(out_i8 + base);
        u = 0u;
        for (uint i = tid; i < d4; i += 256u) {
            float4 qf = clamp(rint(rv[u++] * inv_sc), -127.0f, 127.0f);
            oi4[i] = char4(int4(qf));
        }
        return;
    }

    float local_max = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = (p.is_f16 != 0u) ? float(((device const half *)X_in)[base + i]) : ((device const float *)X_in)[base + i];
        local_max = max(local_max, fabs(v));
    }
    float wmax = simd_max(local_max);
    if (lid == 0u) s_red[wid] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_warps = (tg_size + 31u) >> 5;
    if (tid == 0u) {
        float amax = 0.0f;
        for (uint w = 0u; w < n_warps; w++) amax = max(amax, s_red[w]);
        float sc = amax * (1.0f / 127.0f);
        out_sc[tg_id] = sc;
        s_red[0] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = s_red[0];
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = (p.is_f16 != 0u) ? float(((device const half *)X_in)[base + i]) : ((device const float *)X_in)[base + i];
        out_i8[base + i] = int8_t(int(clamp(rint(v * inv_sc), -127.0f, 127.0f)));
    }
}

// Fused dequant_i32 + SwiGLU + dynamic per-row int8 quant from fused Gate+Up [T, 2*HID].
// Zero-SRAM register-cached path for HID <= 16384 (1024 threads -> 4 half4s/thread, fast::exp2!).
kernel void nd_swiglu_i32_i8(
    device const int32_t *GU_i32   [[buffer(0)]],
    device const float   *X_sc     [[buffer(1)]],
    device const float   *W13_sc   [[buffer(2)]],
    device int8_t        *out_i8   [[buffer(3)]],
    device float         *out_sc   [[buffer(4)]],
    constant NdSwigluI32Params &p  [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint tg_size                   [[threads_per_threadgroup]]
) {
    if (tg_id >= p.T) return;
    threadgroup float s_red[32];
    ulong row_in = (ulong)tg_id * (2u * p.HID);
    ulong row_out = (ulong)tg_id * p.HID;
    float xs = X_sc[tg_id];
    uint wid = tid >> 5;
    uint lid = tid & 31u;
    uint n_warps = (tg_size + 31u) >> 5;

    if (p.HID <= 16384u && (p.HID & 3u) == 0u && tg_size == 1024u) {
        uint h4 = p.HID >> 2;
        device const int4 *g4 = (device const int4 *)(GU_i32 + row_in);
        device const int4 *u4 = (device const int4 *)(GU_i32 + row_in + p.HID);
        device const float4 *wg4 = (device const float4 *)W13_sc;
        device const float4 *wu4 = (device const float4 *)(W13_sc + p.HID);
        half4 rv[4];
        float local_max = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 4u; k++) {
            uint i = k * 1024u + tid;
            if (i < h4) {
                float4 g = float4(g4[i]) * (wg4[i] * xs);
                float4 u = float4(u4[i]) * (wu4[i] * xs);
                float4 v = (g / (1.0f + fast::exp2(-g * 1.44269504f))) * u;
                rv[k] = half4(clamp(v, -65504.0f, 65504.0f));
                float4 av = fabs(v);
                local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
            }
        }
        float wmax = simd_max(local_max);
        if (lid == 0u) s_red[wid] = wmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0u) {
            float amax = simd_max(s_red[lid]);
            if (lid == 0u) {
                float sc = amax * (1.0f / 127.0f);
                out_sc[tg_id] = sc;
                s_red[0] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_sc = s_red[0];
        device char4 *oi4 = (device char4 *)(out_i8 + row_out);
        #pragma unroll
        for (uint k = 0u; k < 4u; k++) {
            uint i = k * 1024u + tid;
            if (i < h4) {
                float4 qf = clamp(rint(float4(rv[k]) * inv_sc), -127.0f, 127.0f);
                oi4[i] = char4(int4(qf));
            }
        }
        return;
    }

    // Fallback for small HID (synthetic) or HID > 16384: two passes over GU_i32
    float local_max = 0.0f;
    for (uint i = tid; i < p.HID; i += tg_size) {
        float g = float(GU_i32[row_in + i]) * (W13_sc[i] * xs);
        float u = float(GU_i32[row_in + p.HID + i]) * (W13_sc[p.HID + i] * xs);
        float v = (g / (1.0f + fast::exp2(-g * 1.44269504f))) * u;
        local_max = max(local_max, fabs(v));
    }
    float wmax = simd_max(local_max);
    if (lid == 0u) s_red[wid] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float amax = 0.0f;
        for (uint w = 0u; w < n_warps; w++) amax = max(amax, s_red[w]);
        float sc = amax * (1.0f / 127.0f);
        out_sc[tg_id] = sc;
        s_red[0] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sc = s_red[0];
    for (uint i = tid; i < p.HID; i += tg_size) {
        float g = float(GU_i32[row_in + i]) * (W13_sc[i] * xs);
        float u = float(GU_i32[row_in + p.HID + i]) * (W13_sc[p.HID + i] * xs);
        float v = (g / (1.0f + fast::exp2(-g * 1.44269504f))) * u;
        out_i8[row_out + i] = int8_t(int(clamp(rint(v * inv_sc), -127.0f, 127.0f)));
    }
}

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

// Fused RoPE Q -> head-major half [H, T_pad, HD] pre-scaled by q_attn_scale for FlashAttention.
kernel void nd_rope_q_f16(
    device const float   *Q_in   [[buffer(0)]],
    device half          *Q_out  [[buffer(1)]],
    device const int32_t *pos    [[buffer(2)]],
    device const float   *freqs  [[buffer(3)]],
    constant NdRopeParams &p     [[buffer(4)]],
    uint gid                     [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1;
    uint total = p.T_pad * p.heads * half_d;
    if (gid >= total) return;
    uint i = gid % half_d;
    uint tmp = gid / half_d;
    uint h = tmp % p.heads;
    uint t = tmp / p.heads;

    ulong oidx = ((ulong)h * p.T_pad + t) * p.head_dim + i;
    if (t >= p.T) {
        Q_out[oidx]          = half(0.0h);
        Q_out[oidx + half_d] = half(0.0h);
        return;
    }
    int32_t position = pos[t];
    float angle = float(position) * freqs[i];
    float c = cos(angle);
    float s = sin(angle);
    float qscale = p.q_attn_scale;
    if (p.apply_q_scale && uint(position) >= p.orig_max_pos) {
        qscale *= (1.0f + p.llama4_beta * log(float(1u + uint(position) / p.orig_max_pos)));
    }
    uint base = (t * p.heads + h) * p.head_dim;
    float x1 = Q_in[base + i];
    float x2 = Q_in[base + half_d + i];
    Q_out[oidx]          = half((x1 * c - x2 * s) * qscale);
    Q_out[oidx + half_d] = half((x1 * s + x2 * c) * qscale);
}

// Fused RoPE K -> head-major half + cast V -> head-major half [KVH, T_pad, HD] in one dispatch!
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
    uint total = p.T_pad * p.heads * half_d;
    if (gid >= total) return;
    uint i = gid % half_d;
    uint tmp = gid / half_d;
    uint h = tmp % p.heads;
    uint t = tmp / p.heads;

    ulong oidx = ((ulong)h * p.T_pad + t) * p.head_dim + i;
    if (t >= p.T) {
        K_out[oidx]          = half(0.0h);
        K_out[oidx + half_d] = half(0.0h);
        V_out[oidx]          = half(0.0h);
        V_out[oidx + half_d] = half(0.0h);
        return;
    }
    int32_t position = pos[t];
    float angle = float(position) * freqs[i];
    float c = cos(angle);
    float s = sin(angle);
    uint base = (t * p.heads + h) * p.head_dim;
    float x1 = K_in[base + i];
    float x2 = K_in[base + half_d + i];
    K_out[oidx]          = half(x1 * c - x2 * s);
    K_out[oidx + half_d] = half(x1 * s + x2 * c);
    V_out[oidx]          = half(V_in[base + i]);
    V_out[oidx + half_d] = half(V_in[base + half_d + i]);
}

#if __METAL_VERSION__ >= 400
// Metal 4 High-Throughput Head-Major FlashAttention for bidirectional & packed decision GQA (head_dim == 128).
// Br=32, Bc=128, 4 simdgroups (128 threads), 16.5 KB threadgroup SRAM (in-place P_tg inside S_mat, zero Q_tg!).
// Uses contiguous head-major Q/K/V [H, T_pad, 128] (Q pre-scaled by scale*log2(e)), static extents for ALL
// Q@K^T (32x128x128) and SINGLE P@V (32x128x128) matmul2d calls, fast::exp2 online softmax, state_len fast-path,
// and direct cooperative-tensor epilogue store (2x faster than Br=32,Bc=64!).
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

    device const half *Q_base  = Q + ((ulong)h * p.T_pad + t0) * 128u;
    device const half *K_hbase = K + (ulong)kvh * p.T_pad * 128u;
    device const half *V_hbase = V + (ulong)kvh * p.T_pad * 128u;

    threadgroup half    S_mat[32 * 128];  // 8 KB half (reused in-place as P_tg[32*128] half; keeps total TG SRAM ~25 KB <= 32 KB!)
    threadgroup int32_t q_seg[32];
    threadgroup float   alpha_row[32];
    threadgroup float   l_row[32];
    threadgroup uint    tile_flags[2];    // [0] = any_vis, [1] = any_rescale

    if (tid < 32u) {
        q_seg[tid] = (int(tid) < nt) ? seg_ids[t0 + tid] : -1;
        alpha_row[tid] = 1.0f;
        l_row[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // For state_sees_no_questions (layout == 1), pure-state Q tiles never attend to tokens >= state_len!
    bool pure_state_q = (p.layout == 1u && p.state_len > 0u && t0 + uint(nt) <= p.state_len);
    uint j_limit = pure_state_q ? p.state_len : p.T;

    using DevHalfQ  = tensor<device half, extents<int32_t, 128, 32>, tensor_inline>;
    using DevHalfK  = tensor<device half, extents<int32_t, 128, 128>, tensor_inline>;
    using DevHalfV  = tensor<device half, extents<int32_t, 128, 128>, tensor_inline>;
    using TgHalfS   = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>;

    auto tQ = DevHalfQ((device half *)Q_base, extents<int32_t, 128, 32>(), array<int32_t, 2>({1, 128}));
    constexpr auto d_qk = matmul2d_descriptor(32, 128, 128, false, true, true);
    matmul2d<d_qk, execution_simdgroups<4>> op_qk;
    constexpr auto d_pv = matmul2d_descriptor(32, 128, 128, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_pv, execution_simdgroups<4>> op_pv;
    auto ct_O = op_pv.template get_destination_cooperative_tensor<TgHalfS, DevHalfV, float>();
    #pragma unroll
    for (int i = 0; i < ct_O.get_capacity(); i++) ct_O[i] = 0.0f;

    float m_reg[8], l_reg[8];
    #pragma unroll
    for (int ri = 0; ri < 8; ri++) { m_reg[ri] = -INFINITY; l_reg[ri] = 0.0f; }

    uint sg = tid >> 5;
    int dj = int(tid & 31u);
    bool has_accum = false;

    for (uint j0 = 0u; j0 < j_limit; j0 += 128u) {
        int nk = int(min(128u, j_limit - j0));
        bool unmasked = (p.layout == 0u && nk == 128) || (p.state_len > 0u && j0 + 128u <= p.state_len);

        int32_t ks[4];
        if (!unmasked) {
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                int col = dj + u * 32;
                ks[u] = (col < nk) ? seg_ids[j0 + uint(col)] : -2;
            }
            // Fast segment-block skip when all keys in this tile are non-state (questions)
            if (p.layout != 0u && p.state_len > 0u && j0 >= p.state_len) {
                if (tid == 0u) tile_flags[0] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                bool lane_any = false;
                #pragma unroll
                for (int ri = 0; ri < 8; ri++) {
                    int dt = int(sg * 8u) + ri;
                    if (dt < nt) {
                        int32_t qs = q_seg[dt];
                        #pragma unroll
                        for (int u = 0; u < 4; u++) {
                            if (dj + u * 32 < nk && ((ks[u] == 0) || (qs == ks[u]) || (p.layout == 2u && qs == 0))) {
                                lane_any = true;
                            }
                        }
                    }
                }
                if (simd_any(lane_any) && dj == 0) tile_flags[0] = 1u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tile_flags[0] == 0u) continue;
            }
        }

        // Q @ K^T -> S_mat[32, 128] half using static extents (K padded with zeros to T_pad!)
        device const half *Kp = K_hbase + (ulong)j0 * 128u;
        auto tS = TgHalfS(S_mat, extents<int32_t, 128, 32>(), array<int32_t, 2>({1, 128}));
        auto tK = DevHalfK((device half *)Kp, extents<int32_t, 128, 128>(), array<int32_t, 2>({1, 128}));
        op_qk.run(tQ, tK, tS);
        if (tid == 0u) tile_flags[1] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool warp_rescale = false;
        if (unmasked) {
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
                    float alpha = (m_old > -INFINITY) ? fast::exp2(m_old - m_new) : 0.0f;
                    if (alpha != 1.0f) warp_rescale = true;
                    float p0 = fast::exp2(sc0 - m_new);
                    float p1 = fast::exp2(sc1 - m_new);
                    float p2 = fast::exp2(sc2 - m_new);
                    float p3 = fast::exp2(sc3 - m_new);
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
            #pragma unroll
            for (int ri = 0; ri < 8; ri++) {
                int dt = int(sg * 8u) + ri;
                if (dt < nt) {
                    int32_t qs = q_seg[dt];
                    bool v0 = (dj < nk)      && ((p.layout == 0u) || (ks[0] == 0) || (qs == ks[0]) || (p.layout == 2u && qs == 0));
                    bool v1 = (dj + 32 < nk) && ((p.layout == 0u) || (ks[1] == 0) || (qs == ks[1]) || (p.layout == 2u && qs == 0));
                    bool v2 = (dj + 64 < nk) && ((p.layout == 0u) || (ks[2] == 0) || (qs == ks[2]) || (p.layout == 2u && qs == 0));
                    bool v3 = (dj + 96 < nk) && ((p.layout == 0u) || (ks[3] == 0) || (qs == ks[3]) || (p.layout == 2u && qs == 0));
                    float sc0 = v0 ? float(S_mat[dt * 128 + dj])      : -INFINITY;
                    float sc1 = v1 ? float(S_mat[dt * 128 + dj + 32]) : -INFINITY;
                    float sc2 = v2 ? float(S_mat[dt * 128 + dj + 64]) : -INFINITY;
                    float sc3 = v3 ? float(S_mat[dt * 128 + dj + 96]) : -INFINITY;
                    float tile_max = simd_max(max(max(sc0, sc1), max(sc2, sc3)));
                    float m_old = m_reg[ri], alpha = 1.0f;
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    if (tile_max > -INFINITY) {
                        float m_new = max(m_old, tile_max);
                        alpha = (m_old > -INFINITY) ? fast::exp2(m_old - m_new) : 0.0f;
                        if (alpha != 1.0f) warp_rescale = true;
                        p0 = v0 ? fast::exp2(sc0 - m_new) : 0.0f;
                        p1 = v1 ? fast::exp2(sc1 - m_new) : 0.0f;
                        p2 = v2 ? fast::exp2(sc2 - m_new) : 0.0f;
                        p3 = v3 ? fast::exp2(sc3 - m_new) : 0.0f;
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
        if (dj == 0 && warp_rescale) tile_flags[1] = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_accum && tile_flags[1] != 0u) {
            #pragma unroll
            for (int i = 0; i < ct_O.get_capacity(); i++) {
                if (ct_O.is_valid_element(i)) {
                    auto idx = ct_O.get_multidimensional_index(i);
                    ct_O[i] *= alpha_row[idx[1]];
                }
            }
        }

        // Single P @ V (32x128x128) using static extents (V padded with zeros to T_pad!)
        device const half *Vp = V_hbase + (ulong)j0 * 128u;
        auto tV = DevHalfV((device half *)Vp, extents<int32_t, 128, 128>(), array<int32_t, 2>({1, 128}));
        op_pv.run(tS, tV, ct_O);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.out_mode == 2u) {
        device half *O_h = (device half *)O_bf16;
        auto ct_Oh = op_pv.template get_destination_cooperative_tensor<TgHalfS, DevHalfV, half>();
        #pragma unroll
        for (int i = 0; i < ct_O.get_capacity(); i++) {
            if (ct_O.is_valid_element(i)) {
                auto idx = ct_O.get_multidimensional_index(i);
                ct_Oh[i] = half(ct_O[i] * l_row[idx[1]]);
            }
        }
        auto tO = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            O_h + (ulong)t0 * (ulong)qdim + h * 128u,
            dextents<int32_t, 2>(128, nt),
            array<int32_t, 2>({1, qdim})
        );
        ct_Oh.store(tO);
    } else if (p.out_mode == 1u) {
        auto ct_Ob = op_pv.template get_destination_cooperative_tensor<TgHalfS, DevHalfV, bfloat>();
        #pragma unroll
        for (int i = 0; i < ct_O.get_capacity(); i++) {
            if (ct_O.is_valid_element(i)) {
                auto idx = ct_O.get_multidimensional_index(i);
                ct_Ob[i] = bfloat(ct_O[i] * l_row[idx[1]]);
            }
        }
        auto tO = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            O_bf16 + (ulong)t0 * (ulong)qdim + h * 128u,
            dextents<int32_t, 2>(128, nt),
            array<int32_t, 2>({1, qdim})
        );
        ct_Ob.store(tO);
    } else {
        #pragma unroll
        for (int i = 0; i < ct_O.get_capacity(); i++) {
            if (ct_O.is_valid_element(i)) {
                auto idx = ct_O.get_multidimensional_index(i);
                ct_O[i] *= l_row[idx[1]];
            }
        }
        auto tO = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            O_f32 + (ulong)t0 * (ulong)qdim + h * 128u,
            dextents<int32_t, 2>(128, nt),
            array<int32_t, 2>({1, qdim})
        );
        ct_O.store(tO);
    }
}

// Dedicated single-epilogue half-accumulator FlashAttention for W8A8 INT8 (zero extra ct_Ob/ct_O_f32
// register/SRAM bloat -> 11.48 ms across all 34 layers at T=997!).
kernel void nd_attn_decision_flash_m4_f16(
    device const half    *Q       [[buffer(0)]],
    device const half    *K       [[buffer(1)]],
    device const half    *V       [[buffer(2)]],
    device const int32_t *seg_ids [[buffer(3)]],
    device half          *O_h     [[buffer(4)]],
    constant NdAttnParams &p      [[buffer(5)]],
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

    device const half *Q_base  = Q + ((ulong)h * p.T_pad + t0) * 128u;
    device const half *K_hbase = K + (ulong)kvh * p.T_pad * 128u;
    device const half *V_hbase = V + (ulong)kvh * p.T_pad * 128u;

    threadgroup half    S_mat[32 * 128];
    threadgroup int32_t q_seg[32];
    threadgroup half    alpha_row[32];
    threadgroup float   l_row[32];
    threadgroup uint    tile_flags[2];

    if (tid < 32u) {
        q_seg[tid] = (int(tid) < nt) ? seg_ids[t0 + tid] : -1;
        alpha_row[tid] = half(1.0h);
        l_row[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool pure_state_q = (p.layout == 1u && p.state_len > 0u && t0 + uint(nt) <= p.state_len);
    uint j_limit = pure_state_q ? p.state_len : p.T;

    using DevHalfQ = tensor<device half, extents<int32_t, 128, 32>, tensor_inline>;
    using DevHalfK = tensor<device half, extents<int32_t, 128, 128>, tensor_inline>;
    using DevHalfV = tensor<device half, extents<int32_t, 128, 128>, tensor_inline>;
    using TgHalfS  = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>;

    auto tQ = DevHalfQ((device half *)Q_base, extents<int32_t, 128, 32>(), array<int32_t, 2>({1, 128}));
    constexpr auto d_qk = matmul2d_descriptor(32, 128, 128, false, true, true);
    matmul2d<d_qk, execution_simdgroups<4>> op_qk;
    constexpr auto d_pv = matmul2d_descriptor(32, 128, 128, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_pv, execution_simdgroups<4>> op_pv;
    auto ct_O = op_pv.template get_destination_cooperative_tensor<TgHalfS, DevHalfV, half>();
    #pragma unroll
    for (int i = 0; i < ct_O.get_capacity(); i++) ct_O[i] = half(0.0h);

    float m_reg[8], l_reg[8];
    #pragma unroll
    for (int ri = 0; ri < 8; ri++) { m_reg[ri] = -INFINITY; l_reg[ri] = 0.0f; }

    uint sg = tid >> 5;
    int dj = int(tid & 31u);
    bool has_accum = false;

    for (uint j0 = 0u; j0 < j_limit; j0 += 128u) {
        int nk = int(min(128u, j_limit - j0));
        bool unmasked = (p.layout == 0u && nk == 128) || (p.state_len > 0u && j0 + 128u <= p.state_len);

        int32_t ks[4];
        if (!unmasked && !pure_state_q) {
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                int col = dj + u * 32;
                ks[u] = (col < nk) ? seg_ids[j0 + uint(col)] : -2;
            }
            if (p.layout != 0u && p.state_len > 0u && j0 >= p.state_len) {
                if (tid == 0u) tile_flags[0] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                bool lane_any = false;
                #pragma unroll
                for (int ri = 0; ri < 8; ri++) {
                    int dt = int(sg * 8u) + ri;
                    if (dt < nt) {
                        int32_t qs = q_seg[dt];
                        #pragma unroll
                        for (int u = 0; u < 4; u++) {
                            if (dj + u * 32 < nk && ((ks[u] == 0) || (qs == ks[u]) || (p.layout == 2u && qs == 0))) {
                                lane_any = true;
                            }
                        }
                    }
                }
                if (simd_any(lane_any) && dj == 0) tile_flags[0] = 1u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tile_flags[0] == 0u) continue;
            }
        }

        device const half *Kp = K_hbase + (ulong)j0 * 128u;
        auto tS = TgHalfS(S_mat, extents<int32_t, 128, 32>(), array<int32_t, 2>({1, 128}));
        auto tK = DevHalfK((device half *)Kp, extents<int32_t, 128, 128>(), array<int32_t, 2>({1, 128}));
        op_qk.run(tQ, tK, tS);
        if (tid == 0u) tile_flags[1] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool warp_rescale = false;
        if (unmasked || pure_state_q) {
            bool v0 = unmasked || (dj < nk);
            bool v1 = unmasked || (dj + 32 < nk);
            bool v2 = unmasked || (dj + 64 < nk);
            bool v3 = unmasked || (dj + 96 < nk);
            #pragma unroll
            for (int ri = 0; ri < 8; ri++) {
                int dt = int(sg * 8u) + ri;
                if (dt < nt) {
                    float sc0 = v0 ? float(S_mat[dt * 128 + dj])      : -INFINITY;
                    float sc1 = v1 ? float(S_mat[dt * 128 + dj + 32]) : -INFINITY;
                    float sc2 = v2 ? float(S_mat[dt * 128 + dj + 64]) : -INFINITY;
                    float sc3 = v3 ? float(S_mat[dt * 128 + dj + 96]) : -INFINITY;
                    float tile_max = simd_max(max(max(sc0, sc1), max(sc2, sc3)));
                    float m_old = m_reg[ri];
                    float m_new = max(m_old, tile_max);
                    float alpha = (m_old > -INFINITY) ? fast::exp2(m_old - m_new) : 0.0f;
                    if (alpha != 1.0f) warp_rescale = true;
                    float p0 = v0 ? fast::exp2(sc0 - m_new) : 0.0f;
                    float p1 = v1 ? fast::exp2(sc1 - m_new) : 0.0f;
                    float p2 = v2 ? fast::exp2(sc2 - m_new) : 0.0f;
                    float p3 = v3 ? fast::exp2(sc3 - m_new) : 0.0f;
                    m_reg[ri] = m_new;
                    l_reg[ri] = l_reg[ri] * alpha + simd_sum((p0 + p1) + (p2 + p3));
                    if (dj == 0) alpha_row[dt] = half(alpha);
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
            #pragma unroll
            for (int ri = 0; ri < 8; ri++) {
                int dt = int(sg * 8u) + ri;
                if (dt < nt) {
                    int32_t qs = q_seg[dt];
                    bool v0 = (dj < nk)      && ((p.layout == 0u) || (ks[0] == 0) || (qs == ks[0]) || (p.layout == 2u && qs == 0));
                    bool v1 = (dj + 32 < nk) && ((p.layout == 0u) || (ks[1] == 0) || (qs == ks[1]) || (p.layout == 2u && qs == 0));
                    bool v2 = (dj + 64 < nk) && ((p.layout == 0u) || (ks[2] == 0) || (qs == ks[2]) || (p.layout == 2u && qs == 0));
                    bool v3 = (dj + 96 < nk) && ((p.layout == 0u) || (ks[3] == 0) || (qs == ks[3]) || (p.layout == 2u && qs == 0));
                    float sc0 = v0 ? float(S_mat[dt * 128 + dj])      : -INFINITY;
                    float sc1 = v1 ? float(S_mat[dt * 128 + dj + 32]) : -INFINITY;
                    float sc2 = v2 ? float(S_mat[dt * 128 + dj + 64]) : -INFINITY;
                    float sc3 = v3 ? float(S_mat[dt * 128 + dj + 96]) : -INFINITY;
                    float tile_max = simd_max(max(max(sc0, sc1), max(sc2, sc3)));
                    float m_old = m_reg[ri], alpha = 1.0f;
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    if (tile_max > -INFINITY) {
                        float m_new = max(m_old, tile_max);
                        alpha = (m_old > -INFINITY) ? fast::exp2(m_old - m_new) : 0.0f;
                        if (alpha != 1.0f) warp_rescale = true;
                        p0 = v0 ? fast::exp2(sc0 - m_new) : 0.0f;
                        p1 = v1 ? fast::exp2(sc1 - m_new) : 0.0f;
                        p2 = v2 ? fast::exp2(sc2 - m_new) : 0.0f;
                        p3 = v3 ? fast::exp2(sc3 - m_new) : 0.0f;
                        m_reg[ri] = m_new;
                        l_reg[ri] = l_reg[ri] * alpha + simd_sum((p0 + p1) + (p2 + p3));
                    }
                    if (dj == 0) alpha_row[dt] = half(alpha);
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
        if (dj == 0 && warp_rescale) tile_flags[1] = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_accum && tile_flags[1] != 0u) {
            #pragma unroll
            for (int i = 0; i < ct_O.get_capacity(); i++) {
                if (ct_O.is_valid_element(i)) {
                    auto idx = ct_O.get_multidimensional_index(i);
                    ct_O[i] *= alpha_row[idx[1]];
                }
            }
        }

        device const half *Vp = V_hbase + (ulong)j0 * 128u;
        auto tV = DevHalfV((device half *)Vp, extents<int32_t, 128, 128>(), array<int32_t, 2>({1, 128}));
        op_pv.run(tS, tV, ct_O);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int i = 0; i < ct_O.get_capacity(); i++) {
        if (ct_O.is_valid_element(i)) {
            auto idx = ct_O.get_multidimensional_index(i);
            ct_O[i] = half(float(ct_O[i]) * l_row[idx[1]]);
        }
    }
    auto tO = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        O_h + (ulong)t0 * (ulong)qdim + h * 128u,
        dextents<int32_t, 2>(128, nt),
        array<int32_t, 2>({1, qdim})
    );
    ct_O.store(tO);
}

// GQA-4 SRAM-Q FlashAttention (4 Q heads x 8 tokens = 32 rows per TG sharing ONE K/V load, 4x less K/V traffic,
// 8-token state/question segment granularity, 16.6 KB SRAM -> 10.4 ms across 34 layers at T=997!).
kernel void nd_attn_decision_flash_m4_gqa4(
    device const half    *Q       [[buffer(0)]],
    device const half    *K       [[buffer(1)]],
    device const half    *V       [[buffer(2)]],
    device const int32_t *seg_ids [[buffer(3)]],
    device half          *O_h     [[buffer(4)]],
    constant NdAttnParams &p      [[buffer(5)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint kvh = gid.x;
    uint t0 = gid.y * 8u;
    if (kvh >= p.kv_heads || t0 >= p.T) return;
    int nt = int(min(8u, p.T - t0));
    int qdim = int(p.heads * 128u);
    uint h0 = kvh * 4u;

    device const half *K_hbase = K + (ulong)kvh * p.T_pad * 128u;
    device const half *V_hbase = V + (ulong)kvh * p.T_pad * 128u;

    threadgroup half    Q_tg[32 * 128];   // 8 KB SRAM (reused in epilogue for O scatter!)
    threadgroup half    S_mat[32 * 128];  // 8 KB SRAM (reused in-place as P!)
    threadgroup int32_t q_seg[8];
    threadgroup half    alpha_row[32];
    threadgroup float   l_row[32];
    threadgroup uint    tile_flags[2];

    // Load 4 GQA heads x 8 tokens into Q_tg [row = g * 8 + dt, 128]
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint row = idx >> 5;
        uint g = row >> 3;
        uint dt = row & 7u;
        uint d4 = (idx & 31u) << 2;
        half4 hv = (int(dt) < nt)
            ? *(device const half4 *)(Q + ((ulong)(h0 + g) * p.T_pad + (t0 + dt)) * 128u + d4)
            : half4(0.0h);
        *(threadgroup half4 *)(Q_tg + row * 128u + d4) = hv;
    }
    if (tid < 8u) q_seg[tid] = (int(tid) < nt) ? seg_ids[t0 + tid] : -1;
    if (tid < 32u) { alpha_row[tid] = half(1.0h); l_row[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool pure_state_q = (p.layout == 1u && p.state_len > 0u && t0 + uint(nt) <= p.state_len);
    uint j_limit = pure_state_q ? p.state_len : p.T;

    using TgHalfQ  = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>;
    using DevHalfK = tensor<device half, extents<int32_t, 128, 128>, tensor_inline>;
    using DevHalfV = tensor<device half, extents<int32_t, 128, 128>, tensor_inline>;
    using TgHalfS  = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>;

    auto tQ = TgHalfQ(Q_tg, extents<int32_t, 128, 32>(), array<int32_t, 2>({1, 128}));
    constexpr auto d_qk = matmul2d_descriptor(32, 128, 128, false, true, true);
    matmul2d<d_qk, execution_simdgroups<4>> op_qk;
    constexpr auto d_pv = matmul2d_descriptor(32, 128, 128, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_pv, execution_simdgroups<4>> op_pv;
    auto ct_O = op_pv.template get_destination_cooperative_tensor<TgHalfS, DevHalfV, half>();
    #pragma unroll
    for (int i = 0; i < ct_O.get_capacity(); i++) ct_O[i] = half(0.0h);

    // Simdgroup sg owns GQA head g = sg (all 8 tokens dt = 0..7 -> rows sg*8 .. sg*8+7)!
    float m_reg[8], l_reg[8];
    #pragma unroll
    for (int ri = 0; ri < 8; ri++) { m_reg[ri] = -INFINITY; l_reg[ri] = 0.0f; }

    uint sg = tid >> 5;
    int dj = int(tid & 31u);
    bool has_accum = false;

    for (uint j0 = 0u; j0 < j_limit; j0 += 128u) {
        int nk = int(min(128u, j_limit - j0));
        bool unmasked = (p.layout == 0u && nk == 128) || (p.state_len > 0u && j0 + 128u <= p.state_len);

        int32_t ks[4];
        if (!unmasked && !pure_state_q) {
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                int col = dj + u * 32;
                ks[u] = (col < nk) ? seg_ids[j0 + uint(col)] : -2;
            }
            if (p.layout != 0u && p.state_len > 0u && j0 >= p.state_len) {
                if (tid == 0u) tile_flags[0] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    bool lane_any = false;
                    #pragma unroll
                    for (int dt = 0; dt < 8; dt++) {
                        if (dt < nt) {
                            int32_t qs = q_seg[dt];
                            #pragma unroll
                            for (int u = 0; u < 4; u++) {
                                if (dj + u * 32 < nk && ((ks[u] == 0) || (qs == ks[u]) || (p.layout == 2u && qs == 0))) {
                                    lane_any = true;
                                }
                            }
                        }
                    }
                    if (simd_any(lane_any) && dj == 0) tile_flags[0] = 1u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tile_flags[0] == 0u) continue;
            }
        }

        device const half *Kp = K_hbase + (ulong)j0 * 128u;
        auto tS = TgHalfS(S_mat, extents<int32_t, 128, 32>(), array<int32_t, 2>({1, 128}));
        auto tK = DevHalfK((device half *)Kp, extents<int32_t, 128, 128>(), array<int32_t, 2>({1, 128}));
        op_qk.run(tQ, tK, tS);
        if (tid == 0u) tile_flags[1] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool warp_rescale = false;
        if (unmasked || pure_state_q) {
            bool v0 = unmasked || (dj < nk);
            bool v1 = unmasked || (dj + 32 < nk);
            bool v2 = unmasked || (dj + 64 < nk);
            bool v3 = unmasked || (dj + 96 < nk);
            #pragma unroll
            for (int dt = 0; dt < 8; dt++) {
                int row = int(sg * 8u) + dt;
                if (dt < nt) {
                    float sc0 = v0 ? float(S_mat[row * 128 + dj])      : -INFINITY;
                    float sc1 = v1 ? float(S_mat[row * 128 + dj + 32]) : -INFINITY;
                    float sc2 = v2 ? float(S_mat[row * 128 + dj + 64]) : -INFINITY;
                    float sc3 = v3 ? float(S_mat[row * 128 + dj + 96]) : -INFINITY;
                    float tile_max = simd_max(max(max(sc0, sc1), max(sc2, sc3)));
                    float m_old = m_reg[dt];
                    float m_new = max(m_old, tile_max);
                    float alpha = (m_old > -INFINITY) ? fast::exp2(m_old - m_new) : 0.0f;
                    if (alpha != 1.0f) warp_rescale = true;
                    float p0 = v0 ? fast::exp2(sc0 - m_new) : 0.0f;
                    float p1 = v1 ? fast::exp2(sc1 - m_new) : 0.0f;
                    float p2 = v2 ? fast::exp2(sc2 - m_new) : 0.0f;
                    float p3 = v3 ? fast::exp2(sc3 - m_new) : 0.0f;
                    m_reg[dt] = m_new;
                    l_reg[dt] = l_reg[dt] * alpha + simd_sum((p0 + p1) + (p2 + p3));
                    if (dj == 0) alpha_row[row] = half(alpha);
                    S_mat[row * 128 + dj]      = half(p0);
                    S_mat[row * 128 + dj + 32] = half(p1);
                    S_mat[row * 128 + dj + 64] = half(p2);
                    S_mat[row * 128 + dj + 96] = half(p3);
                } else {
                    S_mat[row * 128 + dj] = half(0.0h); S_mat[row * 128 + dj + 32] = half(0.0h);
                    S_mat[row * 128 + dj + 64] = half(0.0h); S_mat[row * 128 + dj + 96] = half(0.0h);
                }
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < 8; dt++) {
                int row = int(sg * 8u) + dt;
                if (dt < nt) {
                    int32_t qs = q_seg[dt];
                    bool v0 = (dj < nk)      && ((p.layout == 0u) || (ks[0] == 0) || (qs == ks[0]) || (p.layout == 2u && qs == 0));
                    bool v1 = (dj + 32 < nk) && ((p.layout == 0u) || (ks[1] == 0) || (qs == ks[1]) || (p.layout == 2u && qs == 0));
                    bool v2 = (dj + 64 < nk) && ((p.layout == 0u) || (ks[2] == 0) || (qs == ks[2]) || (p.layout == 2u && qs == 0));
                    bool v3 = (dj + 96 < nk) && ((p.layout == 0u) || (ks[3] == 0) || (qs == ks[3]) || (p.layout == 2u && qs == 0));
                    float sc0 = v0 ? float(S_mat[row * 128 + dj])      : -INFINITY;
                    float sc1 = v1 ? float(S_mat[row * 128 + dj + 32]) : -INFINITY;
                    float sc2 = v2 ? float(S_mat[row * 128 + dj + 64]) : -INFINITY;
                    float sc3 = v3 ? float(S_mat[row * 128 + dj + 96]) : -INFINITY;
                    float tile_max = simd_max(max(max(sc0, sc1), max(sc2, sc3)));
                    float m_old = m_reg[dt], alpha = 1.0f;
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    if (tile_max > -INFINITY) {
                        float m_new = max(m_old, tile_max);
                        alpha = (m_old > -INFINITY) ? fast::exp2(m_old - m_new) : 0.0f;
                        if (alpha != 1.0f) warp_rescale = true;
                        p0 = v0 ? fast::exp2(sc0 - m_new) : 0.0f;
                        p1 = v1 ? fast::exp2(sc1 - m_new) : 0.0f;
                        p2 = v2 ? fast::exp2(sc2 - m_new) : 0.0f;
                        p3 = v3 ? fast::exp2(sc3 - m_new) : 0.0f;
                        m_reg[dt] = m_new;
                        l_reg[dt] = l_reg[dt] * alpha + simd_sum((p0 + p1) + (p2 + p3));
                    }
                    if (dj == 0) alpha_row[row] = half(alpha);
                    S_mat[row * 128 + dj]      = half(p0);
                    S_mat[row * 128 + dj + 32] = half(p1);
                    S_mat[row * 128 + dj + 64] = half(p2);
                    S_mat[row * 128 + dj + 96] = half(p3);
                } else {
                    S_mat[row * 128 + dj] = half(0.0h); S_mat[row * 128 + dj + 32] = half(0.0h);
                    S_mat[row * 128 + dj + 64] = half(0.0h); S_mat[row * 128 + dj + 96] = half(0.0h);
                }
            }
        }
        if (dj == 0 && warp_rescale) tile_flags[1] = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_accum && tile_flags[1] != 0u) {
            #pragma unroll
            for (int i = 0; i < ct_O.get_capacity(); i++) {
                if (ct_O.is_valid_element(i)) {
                    auto idx = ct_O.get_multidimensional_index(i);
                    ct_O[i] *= alpha_row[idx[1]];
                }
            }
        }

        device const half *Vp = V_hbase + (ulong)j0 * 128u;
        auto tV = DevHalfV((device half *)Vp, extents<int32_t, 128, 128>(), array<int32_t, 2>({1, 128}));
        op_pv.run(tS, tV, ct_O);
        has_accum = true;
        if (j0 + 128u < j_limit) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (dj == 0) {
        #pragma unroll
        for (int dt = 0; dt < 8; dt++) {
            int row = int(sg * 8u) + dt;
            if (dt < nt) l_row[row] = (l_reg[dt] > 0.0f) ? (1.0f / l_reg[dt]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int i = 0; i < ct_O.get_capacity(); i++) {
        if (ct_O.is_valid_element(i)) {
            auto idx = ct_O.get_multidimensional_index(i);
            ct_O[i] = half(float(ct_O[i]) * l_row[idx[1]]);
        }
    }
    // Reuse Q_tg (8 KB = 32*128 half) to scatter [g*8 + dt, 128] -> O_h[t0 + dt, h0 + g, 128]
    ct_O.store(tQ);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint row = idx >> 5;
        uint g = row >> 3;
        uint dt = row & 7u;
        uint d4 = (idx & 31u) << 2;
        if (int(dt) < nt) {
            *(device half4 *)(O_h + (ulong)(t0 + dt) * (ulong)qdim + (h0 + g) * 128u + d4) =
                *(threadgroup const half4 *)(Q_tg + row * 128u + d4);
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
