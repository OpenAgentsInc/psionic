/* Firm reason: 5 (Hopper/Ada shared-memory uint4-coalesced m16n8k16.bf16 Tensor Core kernels for lossless FP8_UE8M0 and BF16 DeepSeek-V4.1 inference) */
#ifndef PSIONIC_DEEPSEEK_CUDA_TC_CUH
#define PSIONIC_DEEPSEEK_CUDA_TC_CUH

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint32_t ds_f32x2_pack_bf16(float x0, float x1) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(x0), "f"(x1));
    return r;
}

static __device__ __forceinline__ uint32_t ds_fp8x2_to_bf16x2(uint16_t p2, float sc) {
#if __CUDA_ARCH__ >= 900
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(p2));
    float2 fv = __half22float2(*reinterpret_cast<const __half2 *>(&h2));
    if ((p2 & 0x007fu) == 0x007fu) fv.x = 0.0f;
    if ((p2 & 0x7f00u) == 0x7f00u) fv.y = 0.0f;
    return ds_f32x2_pack_bf16(fv.x * sc, fv.y * sc);
#else
    float v0 = coax_p_dsk_fp8_unit(p2 & 255u) * sc;
    float v1 = coax_p_dsk_fp8_unit((p2 >> 8) & 255u) * sc;
    return ds_f32x2_pack_bf16(v0, v1);
#endif
}

static __device__ __forceinline__ void ds_mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

static __device__ __forceinline__ void ds_cp_async16(void *smem_ptr, const void *glob_ptr, bool pred) {
    uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_u32), "l"(glob_ptr), "r"(src_sz));
}
static __device__ __forceinline__ void ds_cp_async8(void *smem_ptr, const void *glob_ptr, bool pred) {
    uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_sz = pred ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(smem_u32), "l"(glob_ptr), "r"(src_sz));
}

struct DsTile8Smem16 {
    uint8_t w[16][528];
    uint32_t x[8][128];
    float red[4][16][8];
};

static __device__ __noinline__ void ds_tc_fallback_cta16(
    int r_cta, int rows, int g_cols, int in_stride, int grp_in_off_mode, int o_lora,
    int tb, int nt, int qtype, const uint16_t * __restrict__ w_u16,
    const uint8_t * __restrict__ scales, const float * __restrict__ x, float * __restrict__ out
) {
    int r_warp = r_cta + (((int)threadIdx.x >> 5) << 2);
    for (int k = 0; k < 4; k += 2) {
        ds_fast_tile8_rows2(r_warp + k, rows, g_cols, in_stride, grp_in_off_mode, o_lora, tb, nt, qtype, w_u16, scales, x, out);
    }
}

static __device__ __forceinline__ void ds_smem_tc_tile8_cta16(
    int r_cta, int rows, int g_cols, int in_stride, int grp_in_off_mode, int o_lora,
    int tb, int nt, int qtype, const uint16_t * __restrict__ w_u16,
    const uint8_t * __restrict__ scales, const float * __restrict__ x, float * __restrict__ out,
    DsTile8Smem16 &sm
) {
    if (nt <= 0 || r_cta >= rows) return;
    bool ok_grp = !grp_in_off_mode || ((o_lora & 15) == 0);
    if (!ok_grp || !((qtype == 101 || qtype == 30) && (g_cols & 255) == 0)) {
        ds_tc_fallback_cta16(r_cta, rows, g_cols, in_stride, grp_in_off_mode, o_lora, tb, nt, qtype, w_u16, scales, x, out);
        return;
    }
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int gid = lane >> 2, t4 = lane & 3, r0_s = gid, r1_s = gid + 8;
    int grp_off = grp_in_off_mode ? ((r_cta / o_lora) * g_cols) : 0;
    const uint8_t * __restrict__ w_u8 = reinterpret_cast<const uint8_t *>(w_u16);
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    if (qtype == 101) {
        size_t s_row0 = (size_t)(r_cta >> 5) * (size_t)(g_cols >> 5);
        for (int k_base = 0; k_base < g_cols; k_base += 256) {
            #pragma unroll
            for (int p = 0; p < 2; p++) {
                int lidx = p * 128 + tid, rs = lidx >> 4, c16 = (lidx & 15) << 4, gr = r_cta + rs;
                ds_cp_async16(&sm.w[rs][c16], w_u8 + (size_t)gr * g_cols + k_base + c16, gr < rows);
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
                float sc = ds_fast_ue8m0(__ldg(&scales[s_row0 + (size_t)((k_base + ko) >> 5)]));
                uint32_t b0 = (gid < nt) ? sm.x[gid][xb] : 0u, b1 = (gid < nt) ? sm.x[gid][xb + 4] : 0u;
                uint32_t a0 = ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sm.w[r0_s][ko + t4 * 2]), sc);
                uint32_t a2 = ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sm.w[r0_s][ko + t4 * 2 + 8]), sc);
                uint32_t a1 = ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sm.w[r1_s][ko + t4 * 2]), sc);
                uint32_t a3 = ds_fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(&sm.w[r1_s][ko + t4 * 2 + 8]), sc);
                ds_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            __syncthreads();
        }
    } else {
        for (int k_base = 0; k_base < g_cols; k_base += 256) {
            #pragma unroll
            for (int r_sub = 0; r_sub < 4; r_sub++) {
                int rs = sg * 4 + r_sub, gr = r_cta + rs, c16 = lane << 4;
                ds_cp_async16(&sm.w[rs][c16], w_u8 + ((size_t)gr * g_cols + k_base) * 2u + c16, gr < rows);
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
        int r0 = r_cta + r0_s, r1 = r_cta + r1_s;
        if (r0 < rows) { if (tk0 < nt) out[(size_t)(tb + tk0) * rows + r0] = s0; if (tk1 < nt) out[(size_t)(tb + tk1) * rows + r0] = s1; }
        if (r1 < rows) { if (tk0 < nt) out[(size_t)(tb + tk0) * rows + r1] = s2; if (tk1 < nt) out[(size_t)(tb + tk1) * rows + r1] = s3; }
    }
}

static __device__ __forceinline__ uint32_t ds_fp4byte_to_f16x2_sub(uint32_t byte_val) {
    uint32_t u = byte_val | (byte_val << 12);
    return ((u << 12) & 0x80008000u) | ((u << 9) & 0x0e000e00u);
}
static __device__ __forceinline__ uint32_t ds_f32x2_pack_f16(float x0, float x1) {
    __half2 h = __floats2half2_rn(x0, x1);
    return *reinterpret_cast<const uint32_t *>(&h);
}
static __device__ __forceinline__ void ds_mma_m16n8k16_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct DsMoeGuSmem {
    uint8_t g[16][272]; uint8_t u[16][272];
    uint8_t gs[16][16]; uint8_t us[16][16];
    uint32_t x[8][256]; float xsc[8][16];
    float red[4][16][8]; int md[8]; int mt[8]; int nm;
};

static __device__ __forceinline__ void ds_smem_tc_moe_gu_fp4(
    int item, int n_dispatches, int dim, int inter, float clamp_limit,
    const int32_t * __restrict__ disp_tok, const float * __restrict__ disp_weight,
    const int32_t * __restrict__ disp_slot, const uint16_t * __restrict__ vram_w,
    const uint8_t * __restrict__ vram_scales, const uint16_t * __restrict__ miss_w,
    const uint8_t * __restrict__ miss_scales, int64_t esb, int64_t ess, int64_t w3b, int64_t w3s,
    const float * __restrict__ x_in, float * __restrict__ act_out, DsMoeGuSmem &sm
) {
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int inter_groups = (inter + 15) >> 4;
    int disp = item / inter_groups, ig = item % inter_groups;
    int r_cta = ig * 16;
    if (disp >= n_dispatches || r_cta >= inter) return;
    if (tid == 0) {
        int slot = __ldg(&disp_slot[disp]), rank = 0;
        for (int d2 = 0; d2 < disp; d2++) if (__ldg(&disp_slot[d2]) == slot) rank++;
        if ((rank & 7) != 0) sm.nm = 0;
        else {
            int nm = 1; sm.md[0] = disp; sm.mt[0] = __ldg(&disp_tok[disp]);
            for (int d2 = disp + 1; d2 < n_dispatches && nm < 8; d2++) {
                if (__ldg(&disp_slot[d2]) == slot) { sm.md[nm] = d2; sm.mt[nm] = __ldg(&disp_tok[d2]); nm++; }
            }
            sm.nm = nm;
        }
    }
    __syncthreads();
    int n_match = sm.nm;
    if (n_match == 0) return;
    int slot = __ldg(&disp_slot[disp]);
    bool use_vram = slot >= 0; int idx = use_vram ? slot : (-1 - slot);
    const uint8_t * __restrict__ wb = reinterpret_cast<const uint8_t *>(use_vram ? vram_w : miss_w);
    const uint8_t * __restrict__ sb = use_vram ? vram_scales : miss_scales;
    size_t rb = (size_t)(dim >> 1), sb_row = (size_t)(dim >> 5);
    size_t e_bo = (size_t)idx * (size_t)esb, e_so = (size_t)idx * (size_t)ess;
    int gid = lane >> 2, t4 = lane & 3, r0_s = gid, r1_s = gid + 8;
    float gd0 = 0.f, gd1 = 0.f, gd2 = 0.f, gd3 = 0.f, ud0 = 0.f, ud1 = 0.f, ud2 = 0.f, ud3 = 0.f;

    for (int k_base = 0; k_base < dim; k_base += 512) {
        size_t bo_base = (size_t)(k_base >> 1), so_base = (size_t)(k_base >> 5);
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            int lidx = p * 128 + tid, rs = lidx >> 4, c16 = (lidx & 15) << 4, gr = r_cta + rs;
            ds_cp_async16(&sm.g[rs][c16], wb + e_bo + (size_t)gr * rb + bo_base + (size_t)c16, gr < inter);
            ds_cp_async16(&sm.u[rs][c16], wb + e_bo + (size_t)w3b + (size_t)gr * rb + bo_base + (size_t)c16, gr < inter);
        }
        if (tid < 16) {
            int gr = r_cta + tid;
            ds_cp_async16(&sm.gs[tid][0], sb + e_so + (size_t)gr * sb_row + so_base, gr < inter);
            ds_cp_async16(&sm.us[tid][0], sb + e_so + (size_t)w3s + (size_t)gr * sb_row + so_base, gr < inter);
        }
        asm volatile("cp.async.commit_group;\n");

        int sub_t = tid & 7, blk_id = tid >> 3;
        for (int mi = 0; mi < n_match; mi++) {
            const float *xp = x_in + (size_t)sm.mt[mi] * (size_t)dim + (size_t)(k_base + blk_id * 32 + sub_t * 4);
            float4 fv = __ldg(reinterpret_cast<const float4 *>(xp));
            float am = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            uint32_t ebits = __float_as_uint(am) & 0x7f800000u;
            float xsc = (ebits == 0u) ? 1.0f : __uint_as_float(ebits);
            float inv = (ebits == 0u) ? 0.0f : __uint_as_float(0x7f000000u - ebits);
            sm.x[mi][blk_id * 16 + sub_t * 2 + 0] = ds_f32x2_pack_f16(fv.x * inv, fv.y * inv);
            sm.x[mi][blk_id * 16 + sub_t * 2 + 1] = ds_f32x2_pack_f16(fv.z * inv, fv.w * inv);
            if (sub_t == 0) sm.xsc[mi][blk_id] = xsc * 16384.0f;
        }
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        #pragma unroll
        for (int b_sub = 0; b_sub < 4; b_sub++) {
            int b32 = sg * 4 + b_sub;
            float gsc0 = ds_fast_ue8m0(sm.gs[r0_s][b32]), gsc1 = ds_fast_ue8m0(sm.gs[r1_s][b32]);
            float usc0 = ds_fast_ue8m0(sm.us[r0_s][b32]), usc1 = ds_fast_ue8m0(sm.us[r1_s][b32]);
            float sg0 = 0.f, sg1 = 0.f, sg2 = 0.f, sg3 = 0.f, su0 = 0.f, su1 = 0.f, su2 = 0.f, su3 = 0.f;
            #pragma unroll
            for (int sub = 0; sub < 2; sub++) {
                int s = b32 * 2 + sub, sb_o = s * 8 + t4;
                uint32_t b0 = (gid < n_match) ? sm.x[gid][sb_o] : 0u;
                uint32_t b1 = (gid < n_match) ? sm.x[gid][sb_o + 4] : 0u;
                ds_mma_m16n8k16_f16(sg0, sg1, sg2, sg3,
                    ds_fp4byte_to_f16x2_sub(sm.g[r0_s][sb_o]), ds_fp4byte_to_f16x2_sub(sm.g[r1_s][sb_o]),
                    ds_fp4byte_to_f16x2_sub(sm.g[r0_s][sb_o + 4]), ds_fp4byte_to_f16x2_sub(sm.g[r1_s][sb_o + 4]), b0, b1);
                ds_mma_m16n8k16_f16(su0, su1, su2, su3,
                    ds_fp4byte_to_f16x2_sub(sm.u[r0_s][sb_o]), ds_fp4byte_to_f16x2_sub(sm.u[r1_s][sb_o]),
                    ds_fp4byte_to_f16x2_sub(sm.u[r0_s][sb_o + 4]), ds_fp4byte_to_f16x2_sub(sm.u[r1_s][sb_o + 4]), b0, b1);
            }
            int m0 = t4 * 2, m1 = m0 + 1;
            float xs0 = (m0 < n_match) ? sm.xsc[m0][b32] : 0.f, xs1 = (m1 < n_match) ? sm.xsc[m1][b32] : 0.f;
            gd0 += sg0 * (gsc0 * xs0); gd1 += sg1 * (gsc0 * xs1); gd2 += sg2 * (gsc1 * xs0); gd3 += sg3 * (gsc1 * xs1);
            ud0 += su0 * (usc0 * xs0); ud1 += su1 * (usc0 * xs1); ud2 += su2 * (usc1 * xs0); ud3 += su3 * (usc1 * xs1);
        }
        __syncthreads();
    }
    int m0 = t4 * 2, m1 = m0 + 1;
    sm.red[sg][r0_s][m0] = gd0; sm.red[sg][r0_s][m1] = gd1; sm.red[sg][r1_s][m0] = gd2; sm.red[sg][r1_s][m1] = gd3;
    __syncthreads();
    float fg0 = 0.f, fg1 = 0.f, fg2 = 0.f, fg3 = 0.f;
    if (sg == 0) {
        fg0 = sm.red[0][r0_s][m0] + sm.red[1][r0_s][m0] + sm.red[2][r0_s][m0] + sm.red[3][r0_s][m0];
        fg1 = sm.red[0][r0_s][m1] + sm.red[1][r0_s][m1] + sm.red[2][r0_s][m1] + sm.red[3][r0_s][m1];
        fg2 = sm.red[0][r1_s][m0] + sm.red[1][r1_s][m0] + sm.red[2][r1_s][m0] + sm.red[3][r1_s][m0];
        fg3 = sm.red[0][r1_s][m1] + sm.red[1][r1_s][m1] + sm.red[2][r1_s][m1] + sm.red[3][r1_s][m1];
    }
    __syncthreads();
    sm.red[sg][r0_s][m0] = ud0; sm.red[sg][r0_s][m1] = ud1; sm.red[sg][r1_s][m0] = ud2; sm.red[sg][r1_s][m1] = ud3;
    __syncthreads();
    if (sg == 0) {
        float fu0 = sm.red[0][r0_s][m0] + sm.red[1][r0_s][m0] + sm.red[2][r0_s][m0] + sm.red[3][r0_s][m0];
        float fu1 = sm.red[0][r0_s][m1] + sm.red[1][r0_s][m1] + sm.red[2][r0_s][m1] + sm.red[3][r0_s][m1];
        float fu2 = sm.red[0][r1_s][m0] + sm.red[1][r1_s][m0] + sm.red[2][r1_s][m0] + sm.red[3][r1_s][m0];
        float fu3 = sm.red[0][r1_s][m1] + sm.red[1][r1_s][m1] + sm.red[2][r1_s][m1] + sm.red[3][r1_s][m1];
        auto emit = [&](float g, float u, int mi, int gr) {
            if (gr >= inter || mi >= n_match) return;
            if (clamp_limit > 0.0f) {
                if (g > clamp_limit) g = clamp_limit;
                if (u > clamp_limit) u = clamp_limit; else if (u < -clamp_limit) u = -clamp_limit;
            }
            float sig = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
            int d_id = sm.md[mi];
            act_out[(size_t)d_id * (size_t)inter + (size_t)gr] = (g * sig * u) * __ldg(&disp_weight[d_id]);
        };
        emit(fg0, fu0, m0, r_cta + r0_s); emit(fg1, fu1, m1, r_cta + r0_s);
        emit(fg2, fu2, m0, r_cta + r1_s); emit(fg3, fu3, m1, r_cta + r1_s);
    }
}

struct DsMoeDnSmem {
    uint8_t w[64][144]; uint8_t s[64][8];
    uint32_t x[8][128]; float xsc[8][8];
    int md[8]; int nm;
};

static __device__ __forceinline__ void ds_smem_tc_moe_dn_fp4(
    int item, int n_dispatches, int dim, int inter,
    const int32_t * __restrict__ disp_slot, const uint16_t * __restrict__ vram_w,
    const uint8_t * __restrict__ vram_scales, const uint16_t * __restrict__ miss_w,
    const uint8_t * __restrict__ miss_scales, int64_t esb, int64_t ess, int64_t w2b, int64_t w2s,
    const float * __restrict__ act_in, float * __restrict__ part_out, DsMoeDnSmem &sm
) {
    int tid = (int)threadIdx.x, sg = tid >> 5, lane = tid & 31;
    int dim_groups = (dim + 63) >> 6;
    int disp = item / dim_groups, dg = item % dim_groups;
    int r_cta = dg * 64;
    if (disp >= n_dispatches || r_cta >= dim) return;
    if (tid == 0) {
        int slot = __ldg(&disp_slot[disp]), rank = 0;
        for (int d2 = 0; d2 < disp; d2++) if (__ldg(&disp_slot[d2]) == slot) rank++;
        if ((rank & 7) != 0) sm.nm = 0;
        else {
            int nm = 1; sm.md[0] = disp;
            for (int d2 = disp + 1; d2 < n_dispatches && nm < 8; d2++) {
                if (__ldg(&disp_slot[d2]) == slot) sm.md[nm++] = d2;
            }
            sm.nm = nm;
        }
    }
    __syncthreads();
    int n_match = sm.nm;
    if (n_match == 0) return;
    int slot = __ldg(&disp_slot[disp]);
    bool use_vram = slot >= 0; int idx = use_vram ? slot : (-1 - slot);
    const uint8_t * __restrict__ wb = reinterpret_cast<const uint8_t *>(use_vram ? vram_w : miss_w);
    const uint8_t * __restrict__ sb = use_vram ? vram_scales : miss_scales;
    size_t rb = (size_t)(inter >> 1), sb_row = (size_t)(inter >> 5);
    size_t e_bo = (size_t)idx * (size_t)esb + (size_t)w2b, e_so = (size_t)idx * (size_t)ess + (size_t)w2s;
    int r_warp = r_cta + sg * 16, gid = lane >> 2, t4 = lane & 3;
    int r0 = r_warp + gid, r1 = r0 + 8, r0_s = sg * 16 + gid, r1_s = r0_s + 8;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    for (int k_base = 0; k_base < inter; k_base += 256) {
        size_t bo_base = (size_t)(k_base >> 1), so_base = (size_t)(k_base >> 5);
        #pragma unroll
        for (int p = 0; p < 4; p++) {
            int lidx = p * 128 + tid, rs = lidx >> 3, c16 = (lidx & 7) << 4, gr = r_cta + rs;
            ds_cp_async16(&sm.w[rs][c16], wb + e_bo + (size_t)gr * rb + bo_base + (size_t)c16, gr < dim);
        }
        if (tid < 64) {
            int gr = r_cta + tid;
            ds_cp_async8(&sm.s[tid][0], sb + e_so + (size_t)gr * sb_row + so_base, gr < dim);
        }
        asm volatile("cp.async.commit_group;\n");

        int sub_t = tid & 15, blk_id = tid >> 4;
        for (int mi = 0; mi < n_match; mi++) {
            const float *xp = act_in + (size_t)sm.md[mi] * (size_t)inter + (size_t)(k_base + blk_id * 32 + sub_t * 2);
            float2 fv = __ldg(reinterpret_cast<const float2 *>(xp));
            float am = fmaxf(fabsf(fv.x), fabsf(fv.y));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
            uint32_t ebits = __float_as_uint(am) & 0x7f800000u;
            float xsc = (ebits == 0u) ? 1.0f : __uint_as_float(ebits);
            float inv = (ebits == 0u) ? 0.0f : __uint_as_float(0x7f000000u - ebits);
            sm.x[mi][blk_id * 16 + sub_t] = ds_f32x2_pack_f16(fv.x * inv, fv.y * inv);
            if (sub_t == 0) sm.xsc[mi][blk_id] = xsc * 16384.0f;
        }
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        if (r_warp < dim) {
            #pragma unroll
            for (int b32 = 0; b32 < 8; b32++) {
                float sc0 = ds_fast_ue8m0(sm.s[r0_s][b32]), sc1 = ds_fast_ue8m0(sm.s[r1_s][b32]);
                float sd0 = 0.f, sd1 = 0.f, sd2 = 0.f, sd3 = 0.f;
                #pragma unroll
                for (int sub = 0; sub < 2; sub++) {
                    int s = b32 * 2 + sub, sb_o = s * 8 + t4;
                    uint32_t b0 = (gid < n_match) ? sm.x[gid][sb_o] : 0u;
                    uint32_t b1 = (gid < n_match) ? sm.x[gid][sb_o + 4] : 0u;
                    ds_mma_m16n8k16_f16(sd0, sd1, sd2, sd3,
                        ds_fp4byte_to_f16x2_sub(sm.w[r0_s][sb_o]), ds_fp4byte_to_f16x2_sub(sm.w[r1_s][sb_o]),
                        ds_fp4byte_to_f16x2_sub(sm.w[r0_s][sb_o + 4]), ds_fp4byte_to_f16x2_sub(sm.w[r1_s][sb_o + 4]), b0, b1);
                }
                int m0 = t4 * 2, m1 = m0 + 1;
                float xs0 = (m0 < n_match) ? sm.xsc[m0][b32] : 0.f, xs1 = (m1 < n_match) ? sm.xsc[m1][b32] : 0.f;
                d0 += sd0 * (sc0 * xs0); d1 += sd1 * (sc0 * xs1); d2 += sd2 * (sc1 * xs0); d3 += sd3 * (sc1 * xs1);
            }
        }
        __syncthreads();
    }
    int m0 = t4 * 2, m1 = m0 + 1;
    if (r0 < dim) {
        if (m0 < n_match) part_out[(size_t)sm.md[m0] * (size_t)dim + (size_t)r0] = d0;
        if (m1 < n_match) part_out[(size_t)sm.md[m1] * (size_t)dim + (size_t)r0] = d1;
    }
    if (r1 < dim) {
        if (m0 < n_match) part_out[(size_t)sm.md[m0] * (size_t)dim + (size_t)r1] = d2;
        if (m1 < n_match) part_out[(size_t)sm.md[m1] * (size_t)dim + (size_t)r1] = d3;
    }
}

#endif /* __CUDA_ARCH__ >= 800 */
#endif /* PSIONIC_DEEPSEEK_CUDA_TC_CUH */
