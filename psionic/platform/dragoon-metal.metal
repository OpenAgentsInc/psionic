// Firm reason: 5 (Native Apple Silicon Metal 4 W8A8 block-64 SmoothQuant Neural Accelerator
// mpp::tensor_ops::matmul2d + bandwidth-saturated 4-row simdgroup GEMV + Flash-Decoding GQA
// shaders for psionic-dragoon-serve DQ8V0001 24-layer MatFormer {1408, 2816} runtime).
#include <metal_stdlib>
using namespace metal;

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

inline float dg_bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16u);
}

inline ushort dg_f32_to_bf16(float f) {
    uint u = as_type<uint>(f);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return ushort(u >> 16u);
}

inline int8_t dg_round_s8(float x) {
    float c = clamp(rint(x), -127.0f, 127.0f);
    return int8_t(int(c));
}

inline int dg_quarterwarp_sum_i32(int v) {
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float dg_quarter_combine_f32(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    return v;
}

inline float dg_octwarp_sum_f32(float v) {
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float dg_oct_combine_f32(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    return v;
}

inline float dg_dot16_f32(device const char4 *wp, device const char4 *xp) {
    return dot(float4(wp[0]), float4(xp[0]))
         + dot(float4(wp[1]), float4(xp[1]))
         + dot(float4(wp[2]), float4(xp[2]))
         + dot(float4(wp[3]), float4(xp[3]));
}

struct DgEmbedParams {
    uint n_toks;
    uint tok_off;
};

struct DgQuantQkvParams {
    uint total_blks;
    float eps;
};

struct DgQuantVecParams {
    uint total_blks;
    uint nb;
    uint in_stride;
    uint in_col_off;
    uint use_wscale;
};

struct DgGemmParams {
    uint rows;
    uint n_toks;
    uint nb;
    uint out_stride;
    uint accum;
    uint use_row_scale;
};

struct DgGemmGuParams {
    uint ffn_width;
    uint n_toks;
};

struct DgQkRopeParams {
    uint n_toks;
    uint pos0;
    uint kv_layer_off;
    float eps;
};

struct DgAttnParams {
    uint n_toks;
    uint pos0;
    uint kv_layer_off;
    float attn_scale;
};

struct DgSwigluQuantParams {
    uint total_blks;
    uint nb;
    uint col_off;
};

struct DgLmQuantParams {
    float eps;
    uint last_off_f32;
};

// 1. Token embedding dequant: [n_toks, 1024] (each thread unpacks 4 int8 dims).
kernel void dg_m_embed(
    device const int32_t *tok_ids    [[buffer(0)]],
    device const float   *emb_scales [[buffer(1)]],
    device const char4   *emb_c4     [[buffer(2)]],
    device float4        *h_out      [[buffer(3)]],
    constant DgEmbedParams &p        [[buffer(4)]],
    uint gid                         [[thread_position_in_grid]]
) {
    uint total = p.n_toks * 256u;
    if (gid >= total) return;
    uint t = gid >> 8u;
    uint d4 = gid & 255u;
    int32_t id = tok_ids[p.tok_off + t];
    if (id < 0 || id >= 32768) id = 32738;
    float sc = emb_scales[uint(id)];
    char4 pk = emb_c4[uint(id) * 256u + d4];
    h_out[t * 256u + d4] = float4(pk) * sc;
}

// 2. Parallel Fused Pre-Attention RMSNorm + 3x Q/K/V SmoothQuant (nb=16, 1 simdgroup per block).
kernel void dg_m_quant_qkv(
    device const float *h_in     [[buffer(0)]],
    device const float *rms_w    [[buffer(1)]],
    device const float *sc_q     [[buffer(2)]],
    device const float *sc_k     [[buffer(3)]],
    device const float *sc_v     [[buffer(4)]],
    device char4       *qq_c4    [[buffer(5)]],
    device float       *qq_sx    [[buffer(6)]],
    device char4       *qk_c4    [[buffer(7)]],
    device float       *qk_sx    [[buffer(8)]],
    device char4       *qv_c4    [[buffer(9)]],
    device float       *qv_sx    [[buffer(10)]],
    constant DgQuantQkvParams &p [[buffer(11)]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgs_per_tg              [[simdgroups_per_threadgroup]]
) {
    uint item = tg_id * sgs_per_tg + sg_id;
    if (item >= p.total_blks) return;
    uint t = item >> 4u;
    uint b = item & 15u;
    uint hbase = t * 1024u;
    float ss = 0.0f;
    for (uint s = 0u; s < 32u; s++) {
        float hv = h_in[hbase + s * 32u + lane];
        ss += hv * hv;
    }
    float rms_inv = 1.0f / sqrt(simd_sum(ss) * (1.0f / 1024.0f) + p.eps);

    float4 qv = float4(0.0f), kv = float4(0.0f), vv = float4(0.0f);
    float mq = 0.0f, mk = 0.0f, mv = 0.0f;
    if (lane < 16u) {
        uint xo = hbase + b * 64u + lane * 4u;
        uint so = b * 64u + lane * 4u;
        float4 h4 = ((device const float4 *)(h_in + xo))[0];
        float4 w4 = ((device const float4 *)(rms_w + so))[0];
        float4 n4 = h4 * rms_inv * w4;
        qv = n4 * ((device const float4 *)(sc_q + so))[0];
        kv = n4 * ((device const float4 *)(sc_k + so))[0];
        vv = n4 * ((device const float4 *)(sc_v + so))[0];
        float4 aq = fabs(qv), ak = fabs(kv), av = fabs(vv);
        mq = max(max(aq.x, aq.y), max(aq.z, aq.w));
        mk = max(max(ak.x, ak.y), max(ak.z, ak.w));
        mv = max(max(av.x, av.y), max(av.z, av.w));
    }
    float amax_q = simd_max(mq);
    float amax_k = simd_max(mk);
    float amax_v = simd_max(mv);
    float inv_q = (amax_q > 1.0e-30f) ? (127.0f / amax_q) : 0.0f;
    float inv_k = (amax_k > 1.0e-30f) ? (127.0f / amax_k) : 0.0f;
    float inv_v = (amax_v > 1.0e-30f) ? (127.0f / amax_v) : 0.0f;
    if (lane == 0u) {
        qq_sx[item] = amax_q * (1.0f / 127.0f);
        qk_sx[item] = amax_k * (1.0f / 127.0f);
        qv_sx[item] = amax_v * (1.0f / 127.0f);
    }
    if (lane < 16u) {
        uint po = item * 16u + lane;
        qq_c4[po] = char4(dg_round_s8(qv.x * inv_q), dg_round_s8(qv.y * inv_q), dg_round_s8(qv.z * inv_q), dg_round_s8(qv.w * inv_q));
        qk_c4[po] = char4(dg_round_s8(kv.x * inv_k), dg_round_s8(kv.y * inv_k), dg_round_s8(kv.z * inv_k), dg_round_s8(kv.w * inv_k));
        qv_c4[po] = char4(dg_round_s8(vv.x * inv_v), dg_round_s8(vv.y * inv_v), dg_round_s8(vv.z * inv_v), dg_round_s8(vv.w * inv_v));
    }
}

// 3. Parallel Fused Pre-FFN RMSNorm + 2x Gate/Up SmoothQuant (nb=16).
kernel void dg_m_quant_gu(
    device const float *h_in     [[buffer(0)]],
    device const float *rms_w    [[buffer(1)]],
    device const float *sc_g     [[buffer(2)]],
    device const float *sc_u     [[buffer(3)]],
    device char4       *qg_c4    [[buffer(4)]],
    device float       *qg_sx    [[buffer(5)]],
    device char4       *qu_c4    [[buffer(6)]],
    device float       *qu_sx    [[buffer(7)]],
    constant DgQuantQkvParams &p [[buffer(8)]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgs_per_tg              [[simdgroups_per_threadgroup]]
) {
    uint item = tg_id * sgs_per_tg + sg_id;
    if (item >= p.total_blks) return;
    uint t = item >> 4u;
    uint b = item & 15u;
    uint hbase = t * 1024u;
    float ss = 0.0f;
    for (uint s = 0u; s < 32u; s++) {
        float hv = h_in[hbase + s * 32u + lane];
        ss += hv * hv;
    }
    float rms_inv = 1.0f / sqrt(simd_sum(ss) * (1.0f / 1024.0f) + p.eps);

    float4 gv = float4(0.0f), uv = float4(0.0f);
    float mg = 0.0f, mu = 0.0f;
    if (lane < 16u) {
        uint xo = hbase + b * 64u + lane * 4u;
        uint so = b * 64u + lane * 4u;
        float4 h4 = ((device const float4 *)(h_in + xo))[0];
        float4 w4 = ((device const float4 *)(rms_w + so))[0];
        float4 n4 = h4 * rms_inv * w4;
        gv = n4 * ((device const float4 *)(sc_g + so))[0];
        uv = n4 * ((device const float4 *)(sc_u + so))[0];
        float4 ag = fabs(gv), au = fabs(uv);
        mg = max(max(ag.x, ag.y), max(ag.z, ag.w));
        mu = max(max(au.x, au.y), max(au.z, au.w));
    }
    float amax_g = simd_max(mg);
    float amax_u = simd_max(mu);
    float inv_g = (amax_g > 1.0e-30f) ? (127.0f / amax_g) : 0.0f;
    float inv_u = (amax_u > 1.0e-30f) ? (127.0f / amax_u) : 0.0f;
    if (lane == 0u) {
        qg_sx[item] = amax_g * (1.0f / 127.0f);
        qu_sx[item] = amax_u * (1.0f / 127.0f);
    }
    if (lane < 16u) {
        uint po = item * 16u + lane;
        qg_c4[po] = char4(dg_round_s8(gv.x * inv_g), dg_round_s8(gv.y * inv_g), dg_round_s8(gv.z * inv_g), dg_round_s8(gv.w * inv_g));
        qu_c4[po] = char4(dg_round_s8(uv.x * inv_u), dg_round_s8(uv.y * inv_u), dg_round_s8(uv.z * inv_u), dg_round_s8(uv.w * inv_u));
    }
}

// 4. Block-64 SmoothQuant vector quantizer (O proj).
kernel void dg_m_quant_vec(
    device const float *x        [[buffer(0)]],
    device const float *w_scale  [[buffer(1)]],
    device char4       *q_c4     [[buffer(2)]],
    device float       *q_sx     [[buffer(3)]],
    constant DgQuantVecParams &p [[buffer(4)]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgs_per_tg              [[simdgroups_per_threadgroup]]
) {
    uint item = tg_id * sgs_per_tg + sg_id;
    if (item >= p.total_blks) return;
    uint t = item / p.nb;
    uint b = item - t * p.nb;
    float4 v = float4(0.0f);
    float lmax = 0.0f;
    if (lane < 16u) {
        uint xo = t * p.in_stride + p.in_col_off + b * 64u + lane * 4u;
        v = ((device const float4 *)(x + xo))[0];
        if (p.use_wscale != 0u) {
            uint so = p.in_col_off + b * 64u + lane * 4u;
            v *= ((device const float4 *)(w_scale + so))[0];
        }
        float4 av = fabs(v);
        lmax = max(max(av.x, av.y), max(av.z, av.w));
    }
    float amax = simd_max(lmax);
    float inv = (amax > 1.0e-30f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) q_sx[item] = amax * (1.0f / 127.0f);
    if (lane < 16u) {
        q_c4[item * 16u + lane] = char4(
            dg_round_s8(v.x * inv), dg_round_s8(v.y * inv), dg_round_s8(v.z * inv), dg_round_s8(v.w * inv));
    }
}

// 5. Fused SwiGLU + W_down SmoothQuant (nb=22 per 1408 half).
kernel void dg_m_swiglu_quant(
    device const float *g_buf       [[buffer(0)]],
    device const float *u_buf       [[buffer(1)]],
    device const float *sc_d        [[buffer(2)]],
    device char4       *qd_c4       [[buffer(3)]],
    device float       *qd_sx       [[buffer(4)]],
    constant DgSwigluQuantParams &p [[buffer(5)]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sgs_per_tg                 [[simdgroups_per_threadgroup]]
) {
    uint item = tg_id * sgs_per_tg + sg_id;
    if (item >= p.total_blks) return;
    uint t = item / p.nb;
    uint b = item - t * p.nb;
    float4 v = float4(0.0f);
    float lmax = 0.0f;
    if (lane < 16u) {
        uint fo = t * 2816u + p.col_off + b * 64u + lane * 4u;
        uint so = p.col_off + b * 64u + lane * 4u;
        float4 g4 = ((device const float4 *)(g_buf + fo))[0];
        float4 u4 = ((device const float4 *)(u_buf + fo))[0];
        float4 s4 = ((device const float4 *)(sc_d + so))[0];
        float4 sig = 1.0f / (1.0f + exp(-g4));
        v = (g4 * sig * u4) * s4;
        float4 av = fabs(v);
        lmax = max(max(av.x, av.y), max(av.z, av.w));
    }
    float amax = simd_max(lmax);
    float inv = (amax > 1.0e-30f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) qd_sx[item] = amax * (1.0f / 127.0f);
    if (lane < 16u) {
        qd_c4[item * 16u + lane] = char4(
            dg_round_s8(v.x * inv), dg_round_s8(v.y * inv), dg_round_s8(v.z * inv), dg_round_s8(v.w * inv));
    }
}

// 6. Parallel Fused Final RMSNorm + LM Head Quant (16 simdgroups).
kernel void dg_m_rmsnorm_quant_lm(
    device const float *h_buf   [[buffer(0)]],
    device const float *rms_w   [[buffer(1)]],
    device char4       *q_c4    [[buffer(2)]],
    device float       *q_sx    [[buffer(3)]],
    constant DgLmQuantParams &p [[buffer(4)]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sgs_per_tg             [[simdgroups_per_threadgroup]]
) {
    uint item = tg_id * sgs_per_tg + sg_id;
    if (item >= 16u) return;
    device const float *h_last = h_buf + p.last_off_f32;
    float ss = 0.0f;
    for (uint s = 0u; s < 32u; s++) {
        float hv = h_last[s * 32u + lane];
        ss += hv * hv;
    }
    float rms_inv = 1.0f / sqrt(simd_sum(ss) * (1.0f / 1024.0f) + p.eps);

    float4 v = float4(0.0f);
    float lmax = 0.0f;
    if (lane < 16u) {
        uint xo = item * 64u + lane * 4u;
        v = ((device const float4 *)(h_last + xo))[0] * rms_inv * ((device const float4 *)(rms_w + xo))[0];
        float4 av = fabs(v);
        lmax = max(max(av.x, av.y), max(av.z, av.w));
    }
    float amax = simd_max(lmax);
    float inv = (amax > 1.0e-30f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) q_sx[item] = amax * (1.0f / 127.0f);
    if (lane < 16u) {
        q_c4[item * 16u + lane] = char4(
            dg_round_s8(v.x * inv), dg_round_s8(v.y * inv), dg_round_s8(v.z * inv), dg_round_s8(v.w * inv));
    }
}

// 7A-1. High-occupancy 1-row-per-simdgroup Decode Q8 GEMV (4 lanes/block = 16B/lane = 8 blocks/iter!).
kernel void dg_m_gemv_q8_1r(
    device const char4 *q_c4      [[buffer(0)]],
    device const float *q_sx      [[buffer(1)]],
    device const char4 *wt_c4     [[buffer(2)]],
    device const float *row_scale [[buffer(3)]],
    device float       *out       [[buffer(4)]],
    constant DgGemmParams &p      [[buffer(5)]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sgs_per_tg               [[simdgroups_per_threadgroup]]
) {
    uint r = tg_id * sgs_per_tg + sg_id;
    if (r >= p.rows) return;
    uint nb = p.nb;
    uint row_c4 = nb * 16u;
    uint oct = lane >> 2u;       // 0..7 (8 blocks per iter!)
    uint sub = (lane & 3u) * 4u; // 0,4,8,12 (16 bytes per lane!)
    uint octs = (nb + 7u) >> 3u;
    device const char4 *wp = wt_c4 + (ulong)r * row_c4;

    float acc = 0.0f;
    for (uint o = 0u; o < octs; o++) {
        uint b = o * 8u + oct;
        float d = 0.0f;
        float sx = 0.0f;
        if (b < nb) {
            uint boff = b * 16u + sub;
            d = dg_dot16_f32(wp + boff, q_c4 + boff);
            sx = q_sx[b];
        }
        acc += sx * dg_octwarp_sum_f32(d);
    }
    acc = dg_oct_combine_f32(acc);
    if (lane == 0u) {
        if (p.use_row_scale != 0u) acc *= row_scale[r];
        if (p.accum != 0u) out[r] += acc; else out[r] = acc;
    }
}

// 7A. Bandwidth-saturated 4-row-per-simdgroup Decode Q8 GEMV (LM head 32768 rows, 4 lanes/block = 2 iters!).
kernel void dg_m_gemv_q8_4r(
    device const char4 *q_c4      [[buffer(0)]],
    device const float *q_sx      [[buffer(1)]],
    device const char4 *wt_c4     [[buffer(2)]],
    device const float *row_scale [[buffer(3)]],
    device float       *out       [[buffer(4)]],
    constant DgGemmParams &p      [[buffer(5)]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sgs_per_tg               [[simdgroups_per_threadgroup]]
) {
    uint r0 = (tg_id * sgs_per_tg + sg_id) * 4u;
    if (r0 >= p.rows) return;
    uint nb = p.nb;
    uint row_c4 = nb * 16u;
    uint oct = lane >> 2u;
    uint sub = (lane & 3u) * 4u;
    uint octs = (nb + 7u) >> 3u;
    device const char4 *w0p = wt_c4 + (ulong)(r0 + 0u) * row_c4;
    device const char4 *w1p = wt_c4 + (ulong)(r0 + 1u) * row_c4;
    device const char4 *w2p = wt_c4 + (ulong)(r0 + 2u) * row_c4;
    device const char4 *w3p = wt_c4 + (ulong)(r0 + 3u) * row_c4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint o = 0u; o < octs; o++) {
        uint b = o * 8u + oct;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float sx = 0.0f;
        if (b < nb) {
            uint boff = b * 16u + sub;
            float4 x0 = float4(q_c4[boff + 0u]);
            float4 x1 = float4(q_c4[boff + 1u]);
            float4 x2 = float4(q_c4[boff + 2u]);
            float4 x3 = float4(q_c4[boff + 3u]);
            sx = q_sx[b];
            d0 = dot(float4(w0p[boff]), x0) + dot(float4(w0p[boff+1u]), x1) + dot(float4(w0p[boff+2u]), x2) + dot(float4(w0p[boff+3u]), x3);
            d1 = dot(float4(w1p[boff]), x0) + dot(float4(w1p[boff+1u]), x1) + dot(float4(w1p[boff+2u]), x2) + dot(float4(w1p[boff+3u]), x3);
            d2 = dot(float4(w2p[boff]), x0) + dot(float4(w2p[boff+1u]), x1) + dot(float4(w2p[boff+2u]), x2) + dot(float4(w2p[boff+3u]), x3);
            d3 = dot(float4(w3p[boff]), x0) + dot(float4(w3p[boff+1u]), x1) + dot(float4(w3p[boff+2u]), x2) + dot(float4(w3p[boff+3u]), x3);
        }
        a0 += sx * dg_octwarp_sum_f32(d0);
        a1 += sx * dg_octwarp_sum_f32(d1);
        a2 += sx * dg_octwarp_sum_f32(d2);
        a3 += sx * dg_octwarp_sum_f32(d3);
    }
    a0 = dg_oct_combine_f32(a0);
    a1 = dg_oct_combine_f32(a1);
    a2 = dg_oct_combine_f32(a2);
    a3 = dg_oct_combine_f32(a3);
    if (lane == 0u) {
        if (p.use_row_scale != 0u) {
            a0 *= row_scale[r0 + 0u];
            a1 *= row_scale[r0 + 1u];
            a2 *= row_scale[r0 + 2u];
            a3 *= row_scale[r0 + 3u];
        }
        if (p.accum != 0u) {
            out[r0 + 0u] += a0;
            out[r0 + 1u] += a1;
            out[r0 + 2u] += a2;
            out[r0 + 3u] += a3;
        } else {
            out[r0 + 0u] = a0;
            out[r0 + 1u] = a1;
            out[r0 + 2u] = a2;
            out[r0 + 3u] = a3;
        }
    }
}

// 7B. High-occupancy Fused Decode Q+K+V GEMV (1536 simdgroups, nb=16 -> ONLY 2 ITERS!).
kernel void dg_m_gemv_qkv_4r(
    device const char4 *qq_c4 [[buffer(0)]],
    device const float *qq_sx [[buffer(1)]],
    device const char4 *qk_c4 [[buffer(2)]],
    device const float *qk_sx [[buffer(3)]],
    device const char4 *qv_c4 [[buffer(4)]],
    device const float *qv_sx [[buffer(5)]],
    device const char4 *wt_q  [[buffer(6)]],
    device const char4 *wt_k  [[buffer(7)]],
    device const char4 *wt_v  [[buffer(8)]],
    device float       *q_out [[buffer(9)]],
    device float       *k_out [[buffer(10)]],
    device float       *v_out [[buffer(11)]],
    uint sg_id                [[simdgroup_index_in_threadgroup]],
    uint tg_id                [[threadgroup_position_in_grid]],
    uint lane                 [[thread_index_in_simdgroup]],
    uint sgs_per_tg           [[simdgroups_per_threadgroup]]
) {
    uint r_all = tg_id * sgs_per_tg + sg_id;
    if (r_all >= 1536u) return;
    uint part = (r_all < 1024u) ? 0u : ((r_all < 1280u) ? 1u : 2u);
    uint row = (part == 0u) ? r_all : ((part == 1u) ? (r_all - 1024u) : (r_all - 1280u));
    device const char4 *wt = (part == 0u) ? wt_q : ((part == 1u) ? wt_k : wt_v);
    device const char4 *xq_buf = (part == 0u) ? qq_c4 : ((part == 1u) ? qk_c4 : qv_c4);
    device const float *sx_buf = (part == 0u) ? qq_sx : ((part == 1u) ? qk_sx : qv_sx);
    device float *dst = (part == 0u) ? q_out : ((part == 1u) ? k_out : v_out);

    uint oct = lane >> 2u;
    uint sub = (lane & 3u) * 4u;
    device const char4 *wp = wt + (ulong)row * 256u;

    uint boff0 = oct * 16u + sub;
    uint boff1 = (oct + 8u) * 16u + sub;
    float a0 = sx_buf[oct]      * dg_octwarp_sum_f32(dg_dot16_f32(wp + boff0, xq_buf + boff0))
             + sx_buf[oct + 8u] * dg_octwarp_sum_f32(dg_dot16_f32(wp + boff1, xq_buf + boff1));
    a0 = dg_oct_combine_f32(a0);
    if (lane == 0u) dst[row] = a0;
}

// 7C. High-occupancy Fused Decode Gate+Up GEMV (2*ffn_width simdgroups, nb=16 -> ONLY 2 ITERS!).
kernel void dg_m_gemv_gu_4r(
    device const char4 *qg_c4   [[buffer(0)]],
    device const float *qg_sx   [[buffer(1)]],
    device const char4 *qu_c4   [[buffer(2)]],
    device const float *qu_sx   [[buffer(3)]],
    device const char4 *wt_g    [[buffer(4)]],
    device const char4 *wt_u    [[buffer(5)]],
    device float       *g_out   [[buffer(6)]],
    device float       *u_out   [[buffer(7)]],
    constant DgGemmGuParams &p  [[buffer(8)]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sgs_per_tg             [[simdgroups_per_threadgroup]]
) {
    uint r_all = tg_id * sgs_per_tg + sg_id;
    uint rows2 = p.ffn_width * 2u;
    if (r_all >= rows2) return;
    uint is_up = (r_all >= p.ffn_width) ? 1u : 0u;
    uint row = is_up ? (r_all - p.ffn_width) : r_all;
    device const char4 *wt = is_up ? wt_u : wt_g;
    device const char4 *xq_buf = is_up ? qu_c4 : qg_c4;
    device const float *sx_buf = is_up ? qu_sx : qg_sx;
    device float *dst = is_up ? u_out : g_out;

    uint oct = lane >> 2u;
    uint sub = (lane & 3u) * 4u;
    device const char4 *wp = wt + (ulong)row * 256u;

    uint boff0 = oct * 16u + sub;
    uint boff1 = (oct + 8u) * 16u + sub;
    float a0 = sx_buf[oct]      * dg_octwarp_sum_f32(dg_dot16_f32(wp + boff0, xq_buf + boff0))
             + sx_buf[oct + 8u] * dg_octwarp_sum_f32(dg_dot16_f32(wp + boff1, xq_buf + boff1));
    a0 = dg_oct_combine_f32(a0);
    if (lane == 0u) dst[row] = a0;
}

// 7D. 4-token-tiled Prefill Q8 GEMM (used for small T < 8 or Metal 3.1 fallback).
kernel void dg_m_gemm_q8_4t(
    device const char4 *q_c4      [[buffer(0)]],
    device const float *q_sx      [[buffer(1)]],
    device const char4 *wt_c4     [[buffer(2)]],
    device const float *row_scale [[buffer(3)]],
    device float       *out       [[buffer(4)]],
    constant DgGemmParams &p      [[buffer(5)]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sgs_per_tg               [[simdgroups_per_threadgroup]]
) {
    uint item = tg_id * sgs_per_tg + sg_id;
    uint t_groups = (p.n_toks + 3u) >> 2u;
    if (item >= p.rows * t_groups) return;
    uint grp = item / p.rows;
    uint row = item - grp * p.rows;
    uint t0 = grp * 4u;
    uint nb = p.nb;
    uint q_tok_c4 = nb * 16u;
    uint oct = lane >> 2u;
    uint sub = (lane & 3u) * 4u;
    uint octs = (nb + 7u) >> 3u;
    device const char4 *wp = wt_c4 + (ulong)row * q_tok_c4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint o = 0u; o < octs; o++) {
        uint b = o * 8u + oct;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (b < nb) {
            uint boff = b * 16u + sub;
            float4 w0 = float4(wp[boff + 0u]);
            float4 w1 = float4(wp[boff + 1u]);
            float4 w2 = float4(wp[boff + 2u]);
            float4 w3 = float4(wp[boff + 3u]);
            device const char4 *x0p = q_c4 + t0 * q_tok_c4 + boff;
            d0 = dot(w0, float4(x0p[0])) + dot(w1, float4(x0p[1])) + dot(w2, float4(x0p[2])) + dot(w3, float4(x0p[3]));
            s0 = q_sx[t0 * nb + b];
            if (t0 + 1u < p.n_toks) {
                device const char4 *x1p = q_c4 + (t0 + 1u) * q_tok_c4 + boff;
                d1 = dot(w0, float4(x1p[0])) + dot(w1, float4(x1p[1])) + dot(w2, float4(x1p[2])) + dot(w3, float4(x1p[3]));
                s1 = q_sx[(t0 + 1u) * nb + b];
            }
            if (t0 + 2u < p.n_toks) {
                device const char4 *x2p = q_c4 + (t0 + 2u) * q_tok_c4 + boff;
                d2 = dot(w0, float4(x2p[0])) + dot(w1, float4(x2p[1])) + dot(w2, float4(x2p[2])) + dot(w3, float4(x2p[3]));
                s2 = q_sx[(t0 + 2u) * nb + b];
            }
            if (t0 + 3u < p.n_toks) {
                device const char4 *x3p = q_c4 + (t0 + 3u) * q_tok_c4 + boff;
                d3 = dot(w0, float4(x3p[0])) + dot(w1, float4(x3p[1])) + dot(w2, float4(x3p[2])) + dot(w3, float4(x3p[3]));
                s3 = q_sx[(t0 + 3u) * nb + b];
            }
        }
        a0 += s0 * dg_octwarp_sum_f32(d0);
        a1 += s1 * dg_octwarp_sum_f32(d1);
        a2 += s2 * dg_octwarp_sum_f32(d2);
        a3 += s3 * dg_octwarp_sum_f32(d3);
    }
    a0 = dg_oct_combine_f32(a0);
    a1 = dg_oct_combine_f32(a1);
    a2 = dg_oct_combine_f32(a2);
    a3 = dg_oct_combine_f32(a3);
    if (lane == 0u) {
        float rsc = (p.use_row_scale != 0u) ? row_scale[row] : 1.0f;
        float v0 = a0 * rsc, v1 = a1 * rsc, v2 = a2 * rsc, v3 = a3 * rsc;
        uint o0 = t0 * p.out_stride + row;
        if (p.accum != 0u) out[o0] += v0; else out[o0] = v0;
        if (t0 + 1u < p.n_toks) {
            uint o1 = (t0 + 1u) * p.out_stride + row;
            if (p.accum != 0u) out[o1] += v1; else out[o1] = v1;
        }
        if (t0 + 2u < p.n_toks) {
            uint o2 = (t0 + 2u) * p.out_stride + row;
            if (p.accum != 0u) out[o2] += v2; else out[o2] = v2;
        }
        if (t0 + 3u < p.n_toks) {
            uint o3 = (t0 + 3u) * p.out_stride + row;
            if (p.accum != 0u) out[o3] += v3; else out[o3] = v3;
        }
    }
}

#if __METAL_VERSION__ >= 400
// 7E. Metal 4 Neural Accelerator Block-64 SmoothQuant W8A8 GEMM (32x64 tile, BK=64 exact!).
//     Computes exact Y[t, r] = sum_{b=0}^{nb-1} q_sx[t, b] * (X_i8[t, b*64..] . W_i8[r, b*64..]).
kernel void dg_m4_gemm_q8_32x64(
    device const int8_t *q_i8     [[buffer(0)]],
    device const float  *q_sx     [[buffer(1)]],
    device const int8_t *wt_i8    [[buffer(2)]],
    device const float  *row_scale [[buffer(3)]],
    device float        *out      [[buffer(4)]],
    constant DgGemmParams &p      [[buffer(5)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    uint row0 = gid.y * 32u;
    uint col0 = gid.x * 64u;
    if (row0 >= p.n_toks || col0 >= p.rows) return;

    int K = int(p.nb * 64u);
    threadgroup int32_t sTile[32 * 64];
    float acc[16];
    for (uint i = 0u; i < 16u; i++) acc[i] = 0.0f;

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tS = tensor<threadgroup int32_t, extents<int32_t, 64, 32>, tensor_inline>(
        sTile,
        extents<int32_t, 64, 32>(),
        array<int32_t, 2>({1, 64})
    );

    uint nb = p.nb;
    // Each of the 128 threads owns 16 elements: 4 rows (tid>>5 + k*4? no, 128 threads -> 2 threads per col, 16 rows each)
    uint c_local = tid & 63u;
    uint r_half  = tid >> 6u; // 0 or 1

    for (uint b = 0u; b < nb; b++) {
        auto tX = tensor<device int8_t, extents<int32_t, 64, 32>, tensor_inline>(
            (device int8_t *)(q_i8 + (ulong)row0 * uint(K) + b * 64u),
            extents<int32_t, 64, 32>(),
            array<int32_t, 2>({1, K})
        );
        auto tW = tensor<device int8_t, extents<int32_t, 64, 64>, tensor_inline>(
            (device int8_t *)(wt_i8 + (ulong)col0 * uint(K) + b * 64u),
            extents<int32_t, 64, 64>(),
            array<int32_t, 2>({1, K})
        );
        op.run(tX, tW, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; i++) {
            uint r_local = r_half * 16u + i;
            uint t = row0 + r_local;
            if (t < p.n_toks) {
                float sx = q_sx[t * nb + b];
                acc[i] += sx * float(sTile[r_local * 64u + c_local]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint out_col = col0 + c_local;
    if (out_col < p.rows) {
        float rsc = (p.use_row_scale != 0u) ? row_scale[out_col] : 1.0f;
        for (uint i = 0u; i < 16u; i++) {
            uint t = row0 + r_half * 16u + i;
            if (t < p.n_toks) {
                float v = acc[i] * rsc;
                uint oi = t * p.out_stride + out_col;
                if (p.accum != 0u) out[oi] += v; else out[oi] = v;
            }
        }
    }
}
#endif

// 8. Q/K Head RMSNorm (D=64) + Split-Half RoPE + BF16 KV Cache Write (n_toks * 20 simdgroups).
kernel void dg_m_qk_norm_rope_kv(
    device float        *q_buf   [[buffer(0)]],
    device float        *k_buf   [[buffer(1)]],
    device const float  *v_buf   [[buffer(2)]],
    device const float  *rms_q   [[buffer(3)]],
    device const float  *rms_k   [[buffer(4)]],
    device const float  *cos_tab [[buffer(5)]],
    device const float  *sin_tab [[buffer(6)]],
    device ushort       *k_cache [[buffer(7)]],
    device ushort       *v_cache [[buffer(8)]],
    constant DgQkRopeParams &p   [[buffer(9)]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgs_per_tg              [[simdgroups_per_threadgroup]]
) {
    uint item = tg_id * sgs_per_tg + sg_id;
    uint total = p.n_toks * 20u;
    if (item >= total) return;
    uint t = item / 20u;
    uint h = item - t * 20u;
    uint pos = p.pos0 + t;
    uint cs_off = pos * 32u;
    float co = cos_tab[cs_off + lane];
    float si = sin_tab[cs_off + lane];
    if (h < 16u) {
        uint qbase = t * 1024u + h * 64u;
        float q1 = q_buf[qbase + lane];
        float q2 = q_buf[qbase + 32u + lane];
        float ss = simd_sum(q1 * q1 + q2 * q2);
        float inv = 1.0f / sqrt(ss * (1.0f / 64.0f) + p.eps);
        float n1 = q1 * inv * rms_q[lane];
        float n2 = q2 * inv * rms_q[32u + lane];
        q_buf[qbase + lane]       = n1 * co - n2 * si;
        q_buf[qbase + 32u + lane] = n2 * co + n1 * si;
    } else {
        uint kvh = h - 16u;
        uint kbase = t * 256u + kvh * 64u;
        ulong kv_dst = (ulong)p.kv_layer_off + (ulong)pos * 256u + kvh * 64u;
        float k1 = k_buf[kbase + lane];
        float k2 = k_buf[kbase + 32u + lane];
        float ss = simd_sum(k1 * k1 + k2 * k2);
        float inv = 1.0f / sqrt(ss * (1.0f / 64.0f) + p.eps);
        float n1 = k1 * inv * rms_k[lane];
        float n2 = k2 * inv * rms_k[32u + lane];
        float rk1 = n1 * co - n2 * si;
        float rk2 = n2 * co + n1 * si;
        k_cache[kv_dst + lane]       = dg_f32_to_bf16(rk1);
        k_cache[kv_dst + 32u + lane] = dg_f32_to_bf16(rk2);
        v_cache[kv_dst + lane]       = dg_f32_to_bf16(v_buf[kbase + lane]);
        v_cache[kv_dst + 32u + lane] = dg_f32_to_bf16(v_buf[kbase + 32u + lane]);
    }
}

// 9A. Causal Online-Softmax GQA for Prefill (T > 1, n_toks * 16 simdgroups).
kernel void dg_m_gqa_attn(
    device const float  *q_buf   [[buffer(0)]],
    device const ushort *k_cache [[buffer(1)]],
    device const ushort *v_cache [[buffer(2)]],
    device float        *att_out [[buffer(3)]],
    constant DgAttnParams &p     [[buffer(4)]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgs_per_tg              [[simdgroups_per_threadgroup]]
) {
    uint item = tg_id * sgs_per_tg + sg_id;
    if (item >= p.n_toks * 16u) return;
    uint t = item >> 4u;
    uint hd = item & 15u;
    uint kvh = hd >> 2u;
    uint seq_len = p.pos0 + t + 1u;
    uint qbase = t * 1024u + hd * 64u;
    uint kv_hbase = kvh * 64u;

    float q0 = q_buf[qbase + lane];
    float q1 = q_buf[qbase + 32u + lane];
    float m_val = -1.0e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    for (uint sp = 0u; sp < seq_len; sp++) {
        ulong koff = (ulong)p.kv_layer_off + (ulong)sp * 256u + kv_hbase;
        float k0 = dg_bf16_to_f32(k_cache[koff + lane]);
        float k1 = dg_bf16_to_f32(k_cache[koff + 32u + lane]);
        float sc = simd_sum(q0 * k0 + q1 * k1) * p.attn_scale;
        float m_new = max(m_val, sc);
        float alpha = exp(m_val - m_new);
        float beta  = exp(sc - m_new);
        l_sum = l_sum * alpha + beta;
        float v0 = dg_bf16_to_f32(v_cache[koff + lane]);
        float v1 = dg_bf16_to_f32(v_cache[koff + 32u + lane]);
        o0 = o0 * alpha + beta * v0;
        o1 = o1 * alpha + beta * v1;
        m_val = m_new;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    att_out[qbase + lane]       = o0 * inv_l;
    att_out[qbase + 32u + lane] = o1 * inv_l;
}

// 9B. Flash-Decoding 16-way Split-K GQA for Decode (T == 1, 256 simdgroups).
kernel void dg_m_gqa_splitk(
    device const float  *q_buf   [[buffer(0)]],
    device const ushort *k_cache [[buffer(1)]],
    device const ushort *v_cache [[buffer(2)]],
    device float        *part_ml [[buffer(3)]],
    device float        *part_o  [[buffer(4)]],
    constant DgAttnParams &p     [[buffer(5)]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sgs_per_tg              [[simdgroups_per_threadgroup]]
) {
    uint item = tg_id * sgs_per_tg + sg_id;
    if (item >= 256u) return;
    uint hd = item >> 4u;
    uint sp_idx = item & 15u;
    uint kvh = hd >> 2u;
    uint seq_len = p.pos0 + 1u;
    uint chunk = (seq_len + 15u) >> 4u;
    uint sp0 = sp_idx * chunk;
    uint sp1 = min(sp0 + chunk, seq_len);
    uint qbase = hd * 64u;
    uint kv_hbase = kvh * 64u;
    uint obase = item * 64u;

    float q0 = q_buf[qbase + lane];
    float q1 = q_buf[qbase + 32u + lane];
    float m_val = -1.0e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    for (uint sp = sp0; sp < sp1; sp++) {
        ulong koff = (ulong)p.kv_layer_off + (ulong)sp * 256u + kv_hbase;
        float k0 = dg_bf16_to_f32(k_cache[koff + lane]);
        float k1 = dg_bf16_to_f32(k_cache[koff + 32u + lane]);
        float sc = simd_sum(q0 * k0 + q1 * k1) * p.attn_scale;
        float m_new = max(m_val, sc);
        float alpha = exp(m_val - m_new);
        float beta  = exp(sc - m_new);
        l_sum = l_sum * alpha + beta;
        float v0 = dg_bf16_to_f32(v_cache[koff + lane]);
        float v1 = dg_bf16_to_f32(v_cache[koff + 32u + lane]);
        o0 = o0 * alpha + beta * v0;
        o1 = o1 * alpha + beta * v1;
        m_val = m_new;
    }
    if (lane == 0u) {
        part_ml[item * 2u]      = m_val;
        part_ml[item * 2u + 1u] = l_sum;
    }
    part_o[obase + lane]       = o0;
    part_o[obase + 32u + lane] = o1;
}

// 9C. Flash-Decoding 16-split online-softmax reducer + Fused O-SmoothQuant (16 simdgroups).
kernel void dg_m_gqa_reduce(
    device const float *part_ml [[buffer(0)]],
    device const float *part_o  [[buffer(1)]],
    device const float *sc_o    [[buffer(2)]],
    device int8_t      *qo_i8   [[buffer(3)]],
    device float       *qo_sx   [[buffer(4)]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sgs_per_tg             [[simdgroups_per_threadgroup]]
) {
    uint item = tg_id * sgs_per_tg + sg_id;
    if (item >= 16u) return;
    uint qbase = item * 64u;
    float m_acc = -1.0e30f;
    float l_acc = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    for (uint sp_idx = 0u; sp_idx < 16u; sp_idx++) {
        uint pitem = item * 16u + sp_idx;
        float ls = part_ml[pitem * 2u + 1u];
        if (ls > 0.0f) {
            float ms = part_ml[pitem * 2u];
            float m_new = max(m_acc, ms);
            float alpha = exp(m_acc - m_new);
            float beta  = exp(ms - m_new);
            l_acc = l_acc * alpha + ls * beta;
            uint pbase = pitem * 64u;
            o0 = o0 * alpha + part_o[pbase + lane] * beta;
            o1 = o1 * alpha + part_o[pbase + 32u + lane] * beta;
            m_acc = m_new;
        }
    }
    float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    float a0 = (o0 * inv_l) * sc_o[qbase + lane];
    float a1 = (o1 * inv_l) * sc_o[qbase + 32u + lane];
    float amax = simd_max(max(fabs(a0), fabs(a1)));
    float inv = (amax > 1.0e-30f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) qo_sx[item] = amax * (1.0f / 127.0f);
    qo_i8[qbase + lane]       = dg_round_s8(a0 * inv);
    qo_i8[qbase + 32u + lane] = dg_round_s8(a1 * inv);
}

// 10A. 32-chunk vocab greedy argmax (V=32768 -> 32 chunks of 1024, 32 simdgroups).
kernel void dg_m_argmax_chunks(
    device const float *logits     [[buffer(0)]],
    device float       *chunk_vals [[buffer(1)]],
    device int32_t     *chunk_ids  [[buffer(2)]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sgs_per_tg                [[simdgroups_per_threadgroup]]
) {
    uint item = tg_id * sgs_per_tg + sg_id;
    if (item >= 32u) return;
    uint v0 = item * 1024u;
    float bv = -1.0e30f;
    int32_t bi = int32_t(v0 + lane);
    for (uint s = 0u; s < 32u; s++) {
        uint idx = v0 + s * 32u + lane;
        float lg = logits[idx];
        if (lg > bv || (lg == bv && int32_t(idx) < bi)) {
            bv = lg;
            bi = int32_t(idx);
        }
    }
    for (uint off = 16u; off >= 1u; off >>= 1u) {
        float ov = simd_shuffle_xor(bv, off);
        int32_t oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) {
        chunk_vals[item] = bv;
        chunk_ids[item]  = bi;
    }
}

// 10B. Final 32->1 vocab greedy argmax (1 simdgroup).
kernel void dg_m_argmax_final(
    device const float   *chunk_vals [[buffer(0)]],
    device const int32_t *chunk_ids  [[buffer(1)]],
    device int32_t       *out_id     [[buffer(2)]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    float bv = chunk_vals[lane];
    int32_t bi = chunk_ids[lane];
    for (uint off = 16u; off >= 1u; off >>= 1u) {
        float ov = simd_shuffle_xor(bv, off);
        int32_t oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) {
        out_id[0] = bi;
    }
}
