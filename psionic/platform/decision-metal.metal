// Native Metal compute shaders for NVIDIA-Nemotron-3.5-Decision-8B
// (Ministral 3 dense GQA Transformer with bidirectional and packed decision
// attention, YaRN RoPE + split-half rotation + Llama 4 query scaling, SwiGLU,
// tiled simdgroup_matrix BF16/F32 prefill GEMM, Q8_0/Q4_0 quantized GEMM for
// 24-36 GB Mac co-residency, and sparse candidate-only LM head readout).
#include <metal_stdlib>
using namespace metal;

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
};

struct NdSwigluParams {
    uint total;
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
kernel void nd_rmsnorm(
    device const float    *x          [[buffer(0)]],
    device const uint16_t *gain_bf16  [[buffer(1)]],
    device const float    *gain_f32   [[buffer(2)]],
    device float          *out        [[buffer(3)]],
    constant NdNormParams &p          [[buffer(4)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint tg_size                      [[threads_per_threadgroup]]
) {
    if (tg_id >= p.T) return;
    threadgroup float s_sum[8];
    uint base = tg_id * p.D;
    float local_sq = 0.0f;
    for (uint i = tid; i < p.D; i += tg_size) {
        float v = x[base + i];
        local_sq += v * v;
    }
    float warp_sq = simd_sum(local_sq);
    uint warp_id = tid / 32;
    uint lane_id = tid & 31;
    if (lane_id == 0) s_sum[warp_id] = warp_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = 0.0f;
    uint n_warps = (tg_size + 31) / 32;
    if (tid == 0) {
        for (uint w = 0; w < n_warps; w++) total_sq += s_sum[w];
        s_sum[0] = rsqrt(total_sq / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_sum[0];
    for (uint i = tid; i < p.D; i += tg_size) {
        float g = (p.fmt == 1) ? gain_f32[i] : nd_bf16_to_f32(gain_bf16[i]);
        out[base + i] = x[base + i] * inv * g;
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
    uint warp_in_tg = tid / 32;
    uint lane = tid & 31;
    uint n = gid.x * 4 + warp_in_tg;
    uint t = gid.y;
    if (t >= p.T || n >= p.N) return;

    device const float *x_row = X + t * p.K;
    float acc = 0.0f;
    if (p.fmt == 1) {
        device const float *w_row = W_f32 + n * p.K;
        for (uint k = lane; k < p.K; k += 32) acc += x_row[k] * w_row[k];
    } else if (p.fmt == 0) {
        device const uint16_t *w_row = W_bf16 + n * p.K;
        uint k = lane;
        for (; k + 96 < p.K; k += 128) {
            acc += x_row[k]      * nd_bf16_to_f32(w_row[k]);
            acc += x_row[k + 32] * nd_bf16_to_f32(w_row[k + 32]);
            acc += x_row[k + 64] * nd_bf16_to_f32(w_row[k + 64]);
            acc += x_row[k + 96] * nd_bf16_to_f32(w_row[k + 96]);
        }
        for (; k < p.K; k += 32) acc += x_row[k] * nd_bf16_to_f32(w_row[k]);
    } else if (p.fmt == 2) {
        uint nb = p.K / 32;
        device const uint8_t *w_raw = (device const uint8_t *)W_bf16 + (n * nb) * 34;
        for (uint b = 0; b < nb; b++) {
            device const NdBlockQ8_0 *blk = (device const NdBlockQ8_0 *)(w_raw + b * 34);
            acc += x_row[b * 32 + lane] * (float(blk->d) * float(blk->qs[lane]));
        }
    } else {
        uint nb = p.K / 32;
        device const uint8_t *w_raw = (device const uint8_t *)W_bf16 + (n * nb) * 18;
        for (uint b = 0; b < nb; b++) {
            device const NdBlockQ4_0 *blk = (device const NdBlockQ4_0 *)(w_raw + b * 18);
            uint8_t packed = blk->qs[lane >> 1];
            int q = (lane & 1) ? int(packed >> 4) : int(packed & 0x0f);
            acc += x_row[b * 32 + lane] * (float(blk->d) * float(q - 8));
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0) {
        uint out_idx = t * p.N + n;
        Y[out_idx] = p.add_residual ? (Y[out_idx] + sum) : sum;
    }
}

// Tiled simdgroup_matrix prefill GEMM: Y[T, N] = X[T, K] @ W[N, K]^T (+ residual).
// Threadgroup tile: BM=32 (tokens), BN=32 (output cols), BK=32 (reduction).
// 4 simdgroups (128 threads) arranged 2x2; each simdgroup computes a 16x16 subtile
// using 2x2 8x8 fp32 accumulators over fp16 SRAM tiles (huge bandwidth reduction
// for T >= 8 packed decision prefills; works for BF16, F32, Q8_0, and Q4_0!).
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
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint tid = tid2.x;
    uint sg_id = tid >> 5;       // 0..3
    uint sg_row = (sg_id >> 1) * 16;
    uint sg_col = (sg_id & 1) * 16;

    uint row0 = gid.y * BM;
    uint col0 = gid.x * BN;

    threadgroup half sX[BM * BK]; // [32, 32] row-major
    threadgroup half sW[BK * BN]; // [32, 32] stored as [k, n] so sX @ sW = X @ W^T
    threadgroup float sOut[BM * BN];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const uint8_t *w_raw = (device const uint8_t *)W_bf16;

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        // Cooperatively load 32x32 = 1024 elements using 128 threads (8 elems/thread).
        for (uint e = tid; e < BM * BK; e += 128) {
            uint r = e >> 5;
            uint c = e & 31;
            uint gr = row0 + r;
            uint gc = k0 + c;
            sX[e] = (gr < p.T && gc < p.K) ? half(X[gr * p.K + gc]) : half(0.0h);
        }
        for (uint e = tid; e < BN * BK; e += 128) {
            uint n_loc = e >> 5;
            uint k_loc = e & 31;
            uint gn = col0 + n_loc;
            uint gk = k0 + k_loc;
            half wv = half(0.0h);
            if (gn < p.N && gk < p.K) {
                wv = half(nd_read_weight(W_bf16, W_f32, w_raw, p.fmt, gn, gk, p.K));
            }
            sW[k_loc * BN + n_loc] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sX + (sg_row + 0) * BK + kk, BK);
            simdgroup_load(a1, sX + (sg_row + 8) * BK + kk, BK);
            simdgroup_load(b0, sW + kk * BN + (sg_col + 0), BN);
            simdgroup_load(b1, sW + kk * BN + (sg_col + 8), BN);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, sOut + (sg_row + 0) * BN + (sg_col + 0), BN);
    simdgroup_store(acc01, sOut + (sg_row + 0) * BN + (sg_col + 8), BN);
    simdgroup_store(acc10, sOut + (sg_row + 8) * BN + (sg_col + 0), BN);
    simdgroup_store(acc11, sOut + (sg_row + 8) * BN + (sg_col + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < BM * BN; e += 128) {
        uint r = e >> 5;
        uint c = e & 31;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < p.T && gc < p.N) {
            uint idx = gr * p.N + gc;
            Y[idx] = p.add_residual ? (Y[idx] + sOut[e]) : sOut[e];
        }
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
    uint half_d = p.head_dim / 2;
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
        qscale = 1.0f + p.llama4_beta * log(float(1 + uint(position) / p.orig_max_pos));
    }
    uint base = (t * p.heads + h) * p.head_dim;
    float x1 = V[base + i];
    float x2 = V[base + half_d + i];
    V[base + i]          = (x1 * c - x2 * s) * qscale;
    V[base + half_d + i] = (x1 * s + x2 * c) * qscale;
}

// Bidirectional & packed decision GQA attention.
// One simdgroup (32 lanes) per (t, head); supports head_dim up to 256.
kernel void nd_attn_decision(
    device const float   *Q       [[buffer(0)]],
    device const float   *K       [[buffer(1)]],
    device const float   *V       [[buffer(2)]],
    device const int32_t *seg_ids [[buffer(3)]],
    device float         *O       [[buffer(4)]],
    constant NdAttnParams &p      [[buffer(5)]],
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
    uint per_lane = (p.head_dim + 31) / 32;
    for (uint u = 0; u < per_lane; u++) acc[u] = 0.0f;

    for (uint j = 0; j < p.T; j++) {
        int32_t ks = seg_ids[j];
        bool vis = (p.layout == 0) || (ks == 0) || (qs == ks) || (p.layout == 2 && qs == 0);
        if (!vis) continue;

        device const float *k_ptr = K + j * kvdim + kvh * p.head_dim;
        float dot = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32) dot += q_ptr[d] * k_ptr[d];
        float sc = simd_sum(dot) * p.scale;
        float new_m = max(m_i, sc);
        float alpha = (l_i > 0.0f) ? exp(m_i - new_m) : 0.0f;
        float beta = exp(sc - new_m);
        l_i = l_i * alpha + beta;
        m_i = new_m;

        device const float *v_ptr = V + j * kvdim + kvh * p.head_dim;
        for (uint u = 0; u < per_lane; u++) {
            uint d = lane + u * 32;
            if (d < p.head_dim) acc[u] = acc[u] * alpha + beta * v_ptr[d];
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device float *o_ptr = O + t * qdim + h * p.head_dim;
    for (uint u = 0; u < per_lane; u++) {
        uint d = lane + u * 32;
        if (d < p.head_dim) o_ptr[d] = acc[u] * inv_l;
    }
}

// Elementwise SwiGLU: gate[i] = silu(gate[i]) * up[i].
kernel void nd_swiglu(
    device float       *gate [[buffer(0)]],
    device const float *up   [[buffer(1)]],
    constant NdSwigluParams &p [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    if (gid >= p.total) return;
    float g = gate[gid];
    float silu = g / (1.0f + exp(-g));
    gate[gid] = silu * up[gid];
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
        if (lane == 0) out_logits[tg_id] = 0.0f;
        return;
    }
    device const float *h = normed_h + uint(row) * p.D;
    device const uint8_t *w_raw = (device const uint8_t *)lm_head_bf16;
    float acc = 0.0f;
    for (uint i = lane; i < p.D; i += 32) {
        acc += h[i] * nd_read_weight(lm_head_bf16, lm_head_f32, w_raw, p.fmt, uint(cid), i, p.D);
    }
    float sum = simd_sum(acc);
    if (lane == 0) out_logits[tg_id] = sum;
}
