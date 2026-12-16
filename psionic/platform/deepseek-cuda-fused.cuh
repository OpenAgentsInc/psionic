/* Firm reason: 5 (Hopper CC=ON kernel-boundary fusion specializations for Coax DeepSeek-V4.1 CUDA runtime) */
#ifndef PSIONIC_DEEPSEEK_CUDA_FUSED_CUH
#define PSIONIC_DEEPSEEK_CUDA_FUSED_CUH

static __device__ __forceinline__ void ds_cuda_quant_item_fp8(
    int item, int cols, const float * __restrict__ x, float * __restrict__ out_q
) {
    int sg = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    int n_grp = cols >> 5;
    size_t base = (size_t)item * (size_t)cols;
    for (int g = sg; g < n_grp; g += 8) {
        size_t idx = base + (size_t)(g * 32 + lane);
        float v = x[idx];
        float mx = ds_warp_max(fmaxf(fabsf(v), 0.0001f));
        uint32_t sc_code = coax_p_dsk_choose_ue8m0_fp8(mx);
        float sc_val = ds_fast_ue8m0(sc_code);
        uint32_t code = coax_p_dsk_fp8_round(v / sc_val);
        out_q[idx] = coax_p_dsk_fp8_unit(code) * sc_val;
    }
}

extern "C" __global__ OA_LB(256, 3) void ds_cuda_hc_norm_qfp8(
    int64_t coax_items, int64_t l_dim, int64_t l_emit_qfp8,
    coax_v_f32 l_x_hc, coax_v_f32 l_carry, coax_v_f32 l_hc_fn, coax_v_f32 l_hc_scale, coax_v_f32 l_hc_base,
    coax_v_f32 l_sub_out, coax_v_f32 l_mix_out, coax_v_u16 l_norm_w, coax_v_f32 l_norm_out, coax_v_f32 l_norm_q_out
) {
    __shared__ float sh_aff[256];
    __shared__ float sh_w[8];
    int blk = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (blk >= (int)coax_items) return;
    int mode = (int)(l_emit_qfp8 >> 1), emit_q = (int)(l_emit_qfp8 & 1);
    if (mode == 1) {
        int dim = (int)(l_dim & 0xffff), n_tok = (int)(l_dim >> 16);
        int cs = blk >> 3, rg = blk & 7, sg = tid >> 5, lane = tid & 31, n4 = 4 * dim;
        int v_per = dim >> 4, v0 = cs * v_per, v1 = v0 + v_per;
        const float4 *xv_base = reinterpret_cast<const float4 *>(l_x_hc.data);
        const float4 *f0 = reinterpret_cast<const float4 *>(l_hc_fn.data + (size_t)(rg + 0) * (size_t)n4);
        const float4 *f1 = reinterpret_cast<const float4 *>(l_hc_fn.data + (size_t)(rg + 8) * (size_t)n4);
        const float4 *f2 = reinterpret_cast<const float4 *>(l_hc_fn.data + (size_t)(rg + 16) * (size_t)n4);
        float a0[8] = {0}, a1[8] = {0}, a2[8] = {0}, sq[8] = {0};
        for (int v = v0 + tid; v < v1; v += 256) {
            float4 g0 = __ldg(&f0[v]), g1 = __ldg(&f1[v]), g2 = __ldg(&f2[v]);
            for (int it = 0; it < n_tok; it++) {
                float4 x4 = __ldg(&xv_base[(size_t)it * (size_t)dim + (size_t)v]);
                a0[it] += g0.x*x4.x + g0.y*x4.y + g0.z*x4.z + g0.w*x4.w;
                a1[it] += g1.x*x4.x + g1.y*x4.y + g1.z*x4.z + g1.w*x4.w;
                a2[it] += g2.x*x4.x + g2.y*x4.y + g2.z*x4.z + g2.w*x4.w;
                if (rg == 0) sq[it] += x4.x*x4.x + x4.y*x4.y + x4.z*x4.z + x4.w*x4.w;
            }
        }
        for (int it = 0; it < n_tok; it++) {
            float s0 = ds_warp_sum(a0[it]), s1 = ds_warp_sum(a1[it]), s2 = ds_warp_sum(a2[it]);
            float ssq = (rg == 0) ? ds_warp_sum(sq[it]) : 0.f;
            if (lane == 0) {
                sh_aff[sg * 32 + it * 4 + 0] = s0;
                sh_aff[sg * 32 + it * 4 + 1] = s1;
                sh_aff[sg * 32 + it * 4 + 2] = s2;
                sh_aff[sg * 32 + it * 4 + 3] = ssq;
            }
        }
        __syncthreads();
        if (tid < n_tok * 4) {
            int it = tid >> 2, c = tid & 3;
            float tot = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; w++) tot += sh_aff[w * 32 + tid];
            float *dst = l_norm_out.data + (size_t)it * (size_t)dim + (size_t)(cs * 25);
            if (c < 3) dst[c * 8 + rg] = tot;
            else if (rg == 0) dst[24] = tot;
        }
        return;
    }
    int item = blk, dim = (int)l_dim;
    if (mode == 2) {
        if (tid < 25) {
            float s = 0.f;
            const float *p = l_norm_out.data + (size_t)item * (size_t)dim + (size_t)tid;
            #pragma unroll
            for (int cs = 0; cs < 16; cs++) s += p[cs * 25];
            sh_aff[tid] = s;
        }
        __syncthreads();
        ds_fast_hc_apply(item, dim, l_x_hc.data, l_carry.data, l_hc_scale.data,
                         l_hc_base.data, l_sub_out.data, l_mix_out.data, sh_aff);
    } else {
        ds_fast_hc_prepare(item, dim, l_x_hc.data, l_carry.data, l_hc_fn.data, l_hc_scale.data,
                           l_hc_base.data, l_sub_out.data, l_mix_out.data, sh_aff);
    }
    __syncthreads();
    ds_fast_rmsnorm_bf16(item, dim, l_sub_out.data, l_norm_w.data, l_norm_out.data, sh_w);
    if (emit_q != 0) {
        __syncthreads();
        ds_cuda_quant_item_fp8(item, dim, l_norm_out.data, l_norm_q_out.data);
    }
}

extern "C" __global__ OA_LB(256, 4) void ds_cuda_ffn_prep_fused(
    int64_t coax_items, int64_t l_dim, int64_t l_emit_qfp8,
    coax_v_f32 l_x_cur, coax_v_f32 l_branch, coax_v_f32 l_mix_in, coax_v_f32 l_c_tmp, coax_v_f32 l_x_tmp,
    coax_v_f32 l_hc_fn, coax_v_f32 l_hc_scale, coax_v_f32 l_hc_base,
    coax_v_f32 l_sub_out, coax_v_f32 l_mix_out, coax_v_u16 l_norm_w, coax_v_f32 l_norm_out, coax_v_f32 l_norm_q_out
) {
    __shared__ float sh_aff[32];
    __shared__ float sh_w[8];
    int blk = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (blk >= (int)coax_items) return;
    int dim = (int)l_dim;
    if (l_emit_qfp8 == 2) {
        int n_cblk = (dim + 255) >> 8;
        int item = blk / n_cblk, cblk = blk % n_cblk, j = (cblk << 8) + tid;
        size_t mb = (size_t)item * 24u, xb = (size_t)item * 4u * (size_t)dim, bb = (size_t)item * (size_t)dim;
        const float *mi = l_mix_in.data + mb;
        if (j < dim) {
            float r0 = l_x_cur.data[xb + j], r1 = l_x_cur.data[xb + dim + j];
            float r2 = l_x_cur.data[xb + 2*dim + j], r3 = l_x_cur.data[xb + 3*dim + j];
            float yv = l_branch.data[bb + j];
            l_x_tmp.data[xb + j]         = mi[4] * yv + mi[8] * r0 + mi[12] * r1 + mi[16] * r2 + mi[20] * r3;
            l_x_tmp.data[xb + dim + j]   = mi[5] * yv + mi[9] * r0 + mi[13] * r1 + mi[17] * r2 + mi[21] * r3;
            l_x_tmp.data[xb + 2*dim + j] = mi[6] * yv + mi[10] * r0 + mi[14] * r1 + mi[18] * r2 + mi[22] * r3;
            l_x_tmp.data[xb + 3*dim + j] = mi[7] * yv + mi[11] * r0 + mi[15] * r1 + mi[19] * r2 + mi[23] * r3;
        }
        if (cblk == 0 && tid < 4) l_c_tmp.data[(size_t)item * 4u + (size_t)tid] = mi[tid];
        return;
    }
    int item = blk;
    size_t mb = (size_t)item * 24u, xb = (size_t)item * 4u * (size_t)dim, bb = (size_t)item * (size_t)dim;
    const float *mi = l_mix_in.data + mb;
    float p0 = mi[4], p1 = mi[5], p2 = mi[6], p3 = mi[7];
    float c00 = mi[8],  c01 = mi[9],  c02 = mi[10], c03 = mi[11];
    float c10 = mi[12], c11 = mi[13], c12 = mi[14], c13 = mi[15];
    float c20 = mi[16], c21 = mi[17], c22 = mi[18], c23 = mi[19];
    float c30 = mi[20], c31 = mi[21], c32 = mi[22], c33 = mi[23];
    for (int j = tid; j < dim; j += 256) {
        float r0 = l_x_cur.data[xb + j], r1 = l_x_cur.data[xb + dim + j];
        float r2 = l_x_cur.data[xb + 2*dim + j], r3 = l_x_cur.data[xb + 3*dim + j];
        float yv = l_branch.data[bb + j];
        l_x_tmp.data[xb + j]         = p0 * yv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3;
        l_x_tmp.data[xb + dim + j]   = p1 * yv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3;
        l_x_tmp.data[xb + 2*dim + j] = p2 * yv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3;
        l_x_tmp.data[xb + 3*dim + j] = p3 * yv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3;
    }
    if (tid < 4) l_c_tmp.data[(size_t)item * 4u + (size_t)tid] = mi[tid];
    __syncthreads();
    ds_fast_hc_prepare(item, dim, l_x_tmp.data, l_c_tmp.data, l_hc_fn.data, l_hc_scale.data,
                       l_hc_base.data, l_sub_out.data, l_mix_out.data, sh_aff);
    __syncthreads();
    ds_fast_rmsnorm_bf16(item, dim, l_sub_out.data, l_norm_w.data, l_norm_out.data, sh_w);
    if (l_emit_qfp8 != 0) {
        __syncthreads();
        ds_cuda_quant_item_fp8(item, dim, l_norm_out.data, l_norm_q_out.data);
    }
}

extern "C" __global__ OA_LB(256, 4) void ds_cuda_qkv_norm_qfp8(
    int64_t coax_items, int64_t l_q_rank, int64_t l_head_dim, int64_t l_emit_qfp8,
    coax_v_f32 l_q_in, coax_v_u16 l_q_nw, coax_v_f32 l_q_out, coax_v_f32 l_q_qfp8,
    coax_v_f32 l_kv_in, coax_v_u16 l_kv_nw, coax_v_f32 l_kv_out
) {
    __shared__ float sh_w[8];
    int item = (int)blockIdx.x;
    if (item >= (int)coax_items) return;
    ds_fast_rmsnorm_bf16(item, (int)l_q_rank, l_q_in.data, l_q_nw.data, l_q_out.data, sh_w);
    if (l_emit_qfp8 != 0) {
        __syncthreads();
        ds_cuda_quant_item_fp8(item, (int)l_q_rank, l_q_out.data, l_q_qfp8.data);
    }
    __syncthreads();
    ds_fast_rmsnorm_bf16(item, (int)l_head_dim, l_kv_in.data, l_kv_nw.data, l_kv_out.data, sh_w);
}

extern "C" __global__ OA_LB(128, 6) void ds_cuda_multi_matvec2(
    int64_t coax_items, int64_t l_rowsA, int64_t l_rowsB, int64_t l_cols, int64_t l_n_tok,
    int64_t l_qtA, int64_t l_qtB,
    coax_v_u16 l_wA, coax_v_u8 l_scA, coax_v_f32 l_xA, coax_v_f32 l_outA,
    coax_v_u16 l_wB, coax_v_u8 l_scB, coax_v_f32 l_xB, coax_v_f32 l_outB
) {
    __shared__ __align__(16) DsTile8Smem16 sm;
    int item = (int)blockIdx.x;
    if (item >= (int)coax_items) return;
    int rgA = ((int)l_rowsA + 15) >> 4;
    int rgB = ((int)l_rowsB + 15) >> 4;
    int rg_tot = rgA + rgB;
    int tile = item / rg_tot, rg = item % rg_tot;
    int tb = tile * 8;
    int nt = (tb + 8 <= (int)l_n_tok) ? 8 : ((int)l_n_tok - tb);
    if (rg < rgA) {
        ds_smem_tc_tile8_cta16(rg * 16, (int)l_rowsA, (int)l_cols, (int)l_cols, 0, 1,
                               tb, nt, (int)l_qtA, l_wA.data, l_scA.data, l_xA.data, l_outA.data, sm);
    } else {
        ds_smem_tc_tile8_cta16((rg - rgA) * 16, (int)l_rowsB, (int)l_cols, (int)l_cols, 0, 1,
                               tb, nt, (int)l_qtB, l_wB.data, l_scB.data, l_xB.data, l_outB.data, sm);
    }
}

extern "C" __global__ OA_LB(128, 6) void ds_cuda_shared_gu_router(
    int64_t coax_items, int64_t l_sh_inter, int64_t l_n_exp, int64_t l_dim, int64_t l_n_tok,
    int64_t l_qt_sh, int64_t l_qt_rt, float l_clamp,
    coax_v_u16 l_w1, coax_v_u8 l_s1, coax_v_u16 l_w3, coax_v_u8 l_s3, coax_v_f32 l_xq, coax_v_f32 l_sh_act,
    coax_v_u16 l_wg, coax_v_u8 l_sg, coax_v_f32 l_xnorm, coax_v_f32 l_rlogits
) {
    __shared__ __align__(16) DsTile8Smem16 sm;
    __shared__ __align__(16) uint8_t sh_w3[16][272];
    int item = (int)blockIdx.x;
    if (item >= (int)coax_items) return;
    int rg_sh = ((int)l_sh_inter + 15) >> 4;
    int rg_rt = ((int)l_n_exp + 15) >> 4;
    int rg_tot = rg_sh + rg_rt;
    int tile = item / rg_tot, rg = item % rg_tot;
    int tb = tile * 8;
    int nt = (tb + 8 <= (int)l_n_tok) ? 8 : ((int)l_n_tok - tb);
    if (rg >= rg_sh) {
        ds_smem_tc_tile8_cta16((rg - rg_sh) * 16, (int)l_n_exp, (int)l_dim, (int)l_dim, 0, 1,
                               tb, nt, (int)l_qt_rt, l_wg.data, l_sg.data, l_xnorm.data, l_rlogits.data, sm);
        return;
    }
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int r_cta = rg * 16, inter = (int)l_sh_inter, dim = (int)l_dim;
    if (nt <= 0 || r_cta >= inter) return;
    int gid = lane >> 2, t4 = lane & 3, r0_s = gid, r1_s = gid + 8;
    const uint8_t *w1 = reinterpret_cast<const uint8_t *>(l_w1.data);
    const uint8_t *w3 = reinterpret_cast<const uint8_t *>(l_w3.data);
    size_t s_row0 = (size_t)(r_cta >> 5) * (size_t)(dim >> 5);
    float gd0 = 0.f, gd1 = 0.f, gd2 = 0.f, gd3 = 0.f;
    float ud0 = 0.f, ud1 = 0.f, ud2 = 0.f, ud3 = 0.f;
    for (int k_base = 0; k_base < dim; k_base += 256) {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            int lidx = p * 128 + tid, rs = lidx >> 4, c16 = (lidx & 15) << 4, gr = r_cta + rs;
            ds_cp_async16(&sm.w[rs][c16], w1 + (size_t)gr * dim + k_base + c16, gr < inter);
            ds_cp_async16(&sh_w3[rs][c16], w3 + (size_t)gr * dim + k_base + c16, gr < inter);
        }
        asm volatile("cp.async.commit_group;\n");
        for (int tk = 0; tk < nt; tk++) {
            float2 xv = __ldg(reinterpret_cast<const float2 *>(l_xq.data + (size_t)(tb + tk) * dim + k_base + tid * 2));
            sm.x[tk][tid] = ds_f32x2_pack_bf16(xv.x, xv.y);
        }
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        #pragma unroll
        for (int sub = 0; sub < 4; sub++) {
            int ko = sg * 64 + sub * 16, xb = sg * 32 + sub * 8 + t4;
            float sc1 = ds_fast_ue8m0(__ldg(&l_s1.data[s_row0 + (size_t)((k_base + ko) >> 5)]));
            float sc3 = ds_fast_ue8m0(__ldg(&l_s3.data[s_row0 + (size_t)((k_base + ko) >> 5)]));
            uint32_t b0 = (gid < nt) ? sm.x[gid][xb] : 0u, b1 = (gid < nt) ? sm.x[gid][xb + 4] : 0u;
            ds_mma_m16n8k16_bf16(gd0, gd1, gd2, gd3,
                ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sm.w[r0_s][ko + t4 * 2]), sc1),
                ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sm.w[r1_s][ko + t4 * 2]), sc1),
                ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sm.w[r0_s][ko + t4 * 2 + 8]), sc1),
                ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sm.w[r1_s][ko + t4 * 2 + 8]), sc1), b0, b1);
            ds_mma_m16n8k16_bf16(ud0, ud1, ud2, ud3,
                ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sh_w3[r0_s][ko + t4 * 2]), sc3),
                ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sh_w3[r1_s][ko + t4 * 2]), sc3),
                ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sh_w3[r0_s][ko + t4 * 2 + 8]), sc3),
                ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sh_w3[r1_s][ko + t4 * 2 + 8]), sc3), b0, b1);
        }
        __syncthreads();
    }
    int tk0 = t4 * 2, tk1 = tk0 + 1;
    sm.red[sg][r0_s][tk0] = gd0; sm.red[sg][r0_s][tk1] = gd1; sm.red[sg][r1_s][tk0] = gd2; sm.red[sg][r1_s][tk1] = gd3;
    __syncthreads();
    float fg0 = 0.f, fg1 = 0.f, fg2 = 0.f, fg3 = 0.f;
    if (sg == 0) {
        fg0 = sm.red[0][r0_s][tk0] + sm.red[1][r0_s][tk0] + sm.red[2][r0_s][tk0] + sm.red[3][r0_s][tk0];
        fg1 = sm.red[0][r0_s][tk1] + sm.red[1][r0_s][tk1] + sm.red[2][r0_s][tk1] + sm.red[3][r0_s][tk1];
        fg2 = sm.red[0][r1_s][tk0] + sm.red[1][r1_s][tk0] + sm.red[2][r1_s][tk0] + sm.red[3][r1_s][tk0];
        fg3 = sm.red[0][r1_s][tk1] + sm.red[1][r1_s][tk1] + sm.red[2][r1_s][tk1] + sm.red[3][r1_s][tk1];
    }
    __syncthreads();
    sm.red[sg][r0_s][tk0] = ud0; sm.red[sg][r0_s][tk1] = ud1; sm.red[sg][r1_s][tk0] = ud2; sm.red[sg][r1_s][tk1] = ud3;
    __syncthreads();
    if (sg == 0) {
        float fu0 = sm.red[0][r0_s][tk0] + sm.red[1][r0_s][tk0] + sm.red[2][r0_s][tk0] + sm.red[3][r0_s][tk0];
        float fu1 = sm.red[0][r0_s][tk1] + sm.red[1][r0_s][tk1] + sm.red[2][r0_s][tk1] + sm.red[3][r0_s][tk1];
        float fu2 = sm.red[0][r1_s][tk0] + sm.red[1][r1_s][tk0] + sm.red[2][r1_s][tk0] + sm.red[3][r1_s][tk0];
        float fu3 = sm.red[0][r1_s][tk1] + sm.red[1][r1_s][tk1] + sm.red[2][r1_s][tk1] + sm.red[3][r1_s][tk1];
        int r0 = r_cta + r0_s, r1 = r_cta + r1_s;
        #define DS_SH_SWIGLU_OUT(GV, UV, TK, ROW) do { \
            if ((TK) < nt && (ROW) < inter) { \
                float g = (GV), u = (UV); \
                if (l_clamp > 0.0f) { if (g > l_clamp) g = l_clamp; if (u > l_clamp) u = l_clamp; else if (u < -l_clamp) u = -l_clamp; } \
                float sig = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g))); \
                l_sh_act.data[(size_t)(tb + (TK)) * (size_t)inter + (size_t)(ROW)] = g * sig * u; \
            } \
        } while (0)
        DS_SH_SWIGLU_OUT(fg0, fu0, tk0, r0); DS_SH_SWIGLU_OUT(fg1, fu1, tk1, r0);
        DS_SH_SWIGLU_OUT(fg2, fu2, tk0, r1); DS_SH_SWIGLU_OUT(fg3, fu3, tk1, r1);
        #undef DS_SH_SWIGLU_OUT
    }
}

extern "C" __global__ OA_LB(256, 4) void ds_cuda_router_dispatch_qact(
    int64_t coax_items, int64_t l_n_tok, int64_t l_n_exp, int64_t l_top_k, int64_t l_sh_inter,
    int64_t l_emit_qact, float l_route_scale,
    coax_v_f32 l_logits, coax_v_f32 l_bias, coax_v_s32 l_ids_out, coax_v_f32 l_wts_out,
    coax_v_s32 l_disp_tok, coax_v_f32 l_disp_wt, coax_v_s32 l_disp_slot, coax_v_s32 l_tok_map,
    coax_v_f32 l_sh_act, coax_v_f32 l_act_q
) {
    __shared__ float sh_raw[512];
    __shared__ float sh_rank[512];
    int item = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (item >= (int)coax_items) return;
    int top_k = (int)l_top_k;
    ds_fast_router_v41(item, (int)l_n_tok, (int)l_n_exp, top_k, l_route_scale,
                       l_logits.data, l_bias.data, l_ids_out.data, l_wts_out.data, sh_raw, sh_rank);
    __syncthreads();
    if (tid < top_k) {
        size_t d = (size_t)item * (size_t)top_k + (size_t)tid;
        l_disp_tok.data[d]  = (int32_t)item;
        l_disp_wt.data[d]   = l_wts_out.data[d];
        l_disp_slot.data[d] = l_ids_out.data[d];
        l_tok_map.data[d]   = (int32_t)d;
    }
    if (l_emit_qact != 0) {
        ds_cuda_quant_item_fp8(item, (int)l_sh_inter, l_sh_act.data, l_act_q.data);
    }
}

extern "C" __global__ OA_LB(256, 4) void ds_cuda_moe_combine_hc_finish(
    int64_t coax_items, int64_t l_n_tok, int64_t l_dim, int64_t l_top_k,
    coax_v_s32 l_tok_map, coax_v_f32 l_routed_parts, coax_v_f32 l_shared_out,
    coax_v_f32 l_x_in, coax_v_f32 l_mix_in, coax_v_f32 l_c_out, coax_v_f32 l_x_out
) {
    int blk = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (blk >= (int)coax_items) return;
    int dim = (int)l_dim, top_k = (int)l_top_k;
    int n_cblk = (dim + 255) >> 8;
    int item = blk / n_cblk, cblk = blk % n_cblk;
    if (item >= (int)l_n_tok) return;
    size_t mb = (size_t)item * 24u, xb = (size_t)item * 4u * (size_t)dim, bb = (size_t)item * (size_t)dim;
    const float *mi = l_mix_in.data + mb;
    int j = (cblk << 8) + tid;
    if (j < dim) {
        float yv = __ldg(&l_shared_out.data[bb + (size_t)j]);
        for (int k = 0; k < top_k && k < 8; k++) {
            int di = (int)__ldg(&l_tok_map.data[item * top_k + k]);
            yv += __ldg(&l_routed_parts.data[(size_t)di * (size_t)dim + (size_t)j]);
        }
        float r0 = l_x_in.data[xb + j], r1 = l_x_in.data[xb + dim + j];
        float r2 = l_x_in.data[xb + 2*dim + j], r3 = l_x_in.data[xb + 3*dim + j];
        l_x_out.data[xb + j]         = mi[4] * yv + mi[8]  * r0 + mi[12] * r1 + mi[16] * r2 + mi[20] * r3;
        l_x_out.data[xb + dim + j]   = mi[5] * yv + mi[9]  * r0 + mi[13] * r1 + mi[17] * r2 + mi[21] * r3;
        l_x_out.data[xb + 2*dim + j] = mi[6] * yv + mi[10] * r0 + mi[14] * r1 + mi[18] * r2 + mi[22] * r3;
        l_x_out.data[xb + 3*dim + j] = mi[7] * yv + mi[11] * r0 + mi[15] * r1 + mi[19] * r2 + mi[23] * r3;
    }
    if (cblk == 0 && tid < 4) l_c_out.data[(size_t)item * 4u + (size_t)tid] = mi[tid];
}

extern "C" __global__ OA_LB(256, 4) void ds_cuda_commit_quant_woa(
    int64_t coax_items, int64_t l_n_commit, int64_t l_commit_start, int64_t l_pos_base,
    int64_t l_head_dim, int64_t l_win_cap, int64_t l_qblocks,
    coax_v_u8 l_stage_d, coax_v_u8 l_stage_s, coax_v_u8 l_win_d, coax_v_u8 l_win_s,
    coax_v_s32 l_step_pos, coax_v_f32 l_x, coax_v_f32 l_out_q
) {
    int blk = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (blk >= (int)coax_items) return;
    if (blk < (int)l_n_commit) {
        int hdim = (int)l_head_dim, n_grp = hdim >> 5;
        int pbase = (l_pos_base >= 0) ? (int)l_pos_base : (int)__ldg(&l_step_pos.data[-1 - (int)l_pos_base]);
        int t = (int)l_commit_start + blk;
        int slot = (pbase + t) % (int)l_win_cap;
        for (int d = tid; d < hdim; d += 256) l_win_d.data[(size_t)slot * (size_t)hdim + (size_t)d] = l_stage_d.data[(size_t)t * (size_t)hdim + (size_t)d];
        if (tid < n_grp) l_win_s.data[(size_t)slot * (size_t)n_grp + (size_t)tid] = l_stage_s.data[(size_t)t * (size_t)n_grp + (size_t)tid];
    } else if (l_qblocks > 0) {
        int qid = (blk - (int)l_n_commit) * 8 + (tid >> 5);
        ds_fast_quantize_act_fp8(qid, (int)l_qblocks, l_x.data, l_out_q.data);
    }
}

#endif /* PSIONIC_DEEPSEEK_CUDA_FUSED_CUH */
