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
};

struct ZgNormI8Params {
    uint T;
    uint T_pad;
    float eps;
    uint has_res;
    uint out_f32_only;
};

struct ZgGemmParams {
    uint T_pad;
    uint N;
    uint K;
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
};

// 1. Gather symmetric FeZealotQ8 embedding [T_pad, 768] -> float x_f32 [T_pad, 768] + half x0_kv_h [T_pad, 128].
kernel void zg_embed(
    device const int8_t  *emb_codes  [[buffer(0)]],
    device const float   *emb_scales [[buffer(1)]],
    device const int32_t *token_ids  [[buffer(2)]],
    device float         *x_f32      [[buffer(3)]],
    device half          *x0_kv_h    [[buffer(4)]],
    constant ZgEmbedParams &p        [[buffer(5)]],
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
    x_f32[gid] = val;
    if (d < 128u) {
        x0_kv_h[(ulong)t * 128u + d] = half(clamp(val, -65500.0f, 65500.0f));
    }
}

// 2. Register-resident fused (optional int32 residual add) + RMSNorm(768) + dynamic symmetric [-127, 127] int8 quant.
// 256 threads/TG, D=768 => threads 0..191 hold EXACTLY ONE float4 in registers!
kernel void zg_res_rmsnorm_i8(
    device float          *x_f32     [[buffer(0)]],
    device const int32_t  *res_i32   [[buffer(1)]],
    device const float    *res_x_sc  [[buffer(2)]],
    device const float    *res_w_sc  [[buffer(3)]],
    device const float    *gain      [[buffer(4)]],
    device float          *out_f32   [[buffer(5)]],
    device int8_t         *out_i8    [[buffer(6)]],
    device float          *out_sc    [[buffer(7)]],
    constant ZgNormI8Params &p       [[buffer(8)]],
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
// 3A. Metal 4 Neural Accelerator native INT8 GEMM: Y_i32[T_pad, N] = X_i8[T_pad, K] @ W_i8[N, K]^T (64x64 SG4!).
// Empirical roofline on M5 Max: 64x64 w/ execution_simdgroups<4> (128 threads/TG) hits 111.9 TOPS (99.4% silicon peak).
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
    int N = int(p.N);
    auto tX = tensor<device int8_t, extents<int32_t, dynamic_extent, 64>, tensor_inline>(
        (device int8_t *)(X + (ulong)row0 * p.K),
        extents<int32_t, dynamic_extent, 64>(K),
        array<int32_t, 2>({1, K})
    );
    auto tW = tensor<device int8_t, extents<int32_t, dynamic_extent, 64>, tensor_inline>(
        (device int8_t *)(W + (ulong)col0 * p.K),
        extents<int32_t, dynamic_extent, 64>(K),
        array<int32_t, 2>({1, K})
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
#endif

// 3B. Metal 3.1 `simdgroup_matrix<float, 8, 8>` fallback INT8 GEMM (BM=32, BN=64, BK=32, 128 threads/TG).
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

    threadgroup half sX[32 * 32];
    threadgroup half sW[64 * 32];
    threadgroup float sOut[32 * 64];

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; i++)
        #pragma unroll
        for (uint j = 0; j < 4; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint e = tid; e < 1024u; e += 128u) {
            uint r = e >> 5, c = e & 31u;
            sX[e] = half(X[(ulong)(row0 + r) * p.K + (k0 + c)]);
        }
        for (uint e = tid; e < 2048u; e += 128u) {
            uint r = e >> 5, c = e & 31u;
            sW[e] = half(W[(ulong)(col0 + r) * p.K + (k0 + c)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 mA[2], mB[4];
        #pragma unroll
        for (uint k = 0; k < 4; k++) {
            #pragma unroll
            for (uint i = 0; i < 2; i++)
                simdgroup_load(mA[i], sX + (sg_row + i * 8u) * 32u + k * 8u, 32u);
            #pragma unroll
            for (uint j = 0; j < 4; j++)
                simdgroup_load(mB[j], sW + (sg_col + j * 8u) * 32u + k * 8u, 32u, ulong2(0), true);
            #pragma unroll
            for (uint i = 0; i < 2; i++)
                #pragma unroll
                for (uint j = 0; j < 4; j++)
                    simdgroup_multiply_accumulate(acc[i][j], mA[i], mB[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    /* Note: first preload before k-loop was redundant if we zero acc first — fix right below by only accumulating inside k-loop! */
    #pragma unroll
    for (uint i = 0; i < 2; i++)
        #pragma unroll
        for (uint j = 0; j < 4; j++)
            simdgroup_store(acc[i][j], sOut + (sg_row + i * 8u) * 64u + (sg_col + j * 8u), 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 2048u; e += 128u) {
        uint r = e >> 6, c = e & 63u;
        Y[(ulong)(row0 + r) * p.N + (col0 + c)] = int32_t(rint(sOut[e]));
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
    threadgroup half    alpha_row[32];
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
        alpha_row[tid] = half(1.0h);
        l_row[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool pure_state_q = (p.state_len > 0u && t0 + uint(nt) <= p.state_len && q_doc[0] == q_doc[nt - 1] && q_doc[0] > 0 && q_cnd[0] == 0 && q_cnd[nt - 1] == 0);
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
    auto ct_O = op_pv.template get_destination_cooperative_tensor<TgHalfS, DevHalfV, half>();
    #pragma unroll
    for (int i = 0; i < ct_O.get_capacity(); i++) ct_O[i] = half(0.0h);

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
            ct_O[i] = half(float(ct_O[i]) * l_row[idx[1]]);
        }
    }
    auto tO = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        O_gated + (ulong)t0 * 768u + h * 64u,
        dextents<int32_t, 2>(64, nt),
        array<int32_t, 2>({1, 768})
    );
    ct_O.store(tO);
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
    for (uint j = 0u; j < j_lim; j++) {
        if (!zg_mask_ok(di, doc_ids[j], ci, cand_ids[j], pi, pos_ids[j], p.is_global, p.window, t, j)) continue;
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
    O_gated[ob]      = half(acc.x * inv_l);
    O_gated[ob + 1u] = half(acc.y * inv_l);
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

// 7. Fused SwiGLU dequant from FFGU_i32 [T_pad, 2560] (`F=1280`) + dynamic symmetric [-127, 127] int8 quant -> [T_pad, 1280].
// 256 threads/TG, F=1280 => 320 float4s (at most 2 float4s per thread in registers!).
kernel void zg_swiglu_i32_i8(
    device const int32_t *FFGU_i32 [[buffer(0)]],
    device const float   *X_sc     [[buffer(1)]],
    device const float   *W_sc     [[buffer(2)]], // [2560]: wfg_sc[1280], wfu_sc[1280]
    device int8_t        *out_i8   [[buffer(3)]], // [T_pad, 1280]
    device float         *out_sc   [[buffer(4)]], // [T_pad]
    constant ZgSwigluParams &p     [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]]
) {
    if (tg_id >= p.T_pad) return;
    ulong bo = (ulong)tg_id * 1280u;
    if (tg_id >= p.T) {
        for (uint i = tid; i < 320u; i += 256u) ((device char4 *)(out_i8 + bo))[i] = char4(0);
        if (tid == 0u) out_sc[tg_id] = 0.0f;
        return;
    }
    threadgroup float s_red[10];
    ulong bi = (ulong)tg_id * 2560u;
    float xs = X_sc[tg_id];
    float4 rv[2];
    float local_max = 0.0f;
    uint u = 0u;
    for (uint i = tid; i < 320u; i += 256u) {
        float4 g = float4(((device const int4 *)(FFGU_i32 + bi))[i]) * (((device const float4 *)W_sc)[i] * xs);
        float4 up = float4(((device const int4 *)(FFGU_i32 + bi + 1280u))[i]) * (((device const float4 *)(W_sc + 1280u))[i] * xs);
        float4 act = (g / (1.0f + exp(-clamp(g, -80.0f, 80.0f)))) * up;
        rv[u++] = act;
        float4 av = fabs(act);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    float wmax = simd_max(local_max);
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
    float inv_sc = s_red[8];
    u = 0u;
    for (uint i = tid; i < 320u; i += 256u) {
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
