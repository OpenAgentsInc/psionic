/* Firm reason: 5 (AVX-512 VNNI host C11 cold-expert IQ3_S execution specialization for TDX guest DDR5; canonical IQ3_S grid and math live in psionic/lib/deepseek/quant-recipe.coax and gpu-kernels-common.coax) */
#ifndef PSIONIC_DEEPSEEK_CPU_MOE_AVX512_H
#define PSIONIC_DEEPSEEK_CPU_MOE_AVX512_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>

static inline int ds_cpu_moe_has_avx512_vnni(void) {
    return (__builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512vl") &&
            __builtin_cpu_supports("avx512vnni") &&
            __builtin_cpu_supports("f16c")) ? 1 : 0;
}

__attribute__((noinline, target("avx512f,avx512bw,avx512vl,avx512vnni,f16c")))
static void ds_cpu_quant_q8_avx512(const float *x, int n_blocks32, int8_t *xq, float *xs) {
    for (int g = 0; g < n_blocks32; g++) {
        const float *p = x + (size_t)g * 32u;
        __m512 v0 = _mm512_loadu_ps(p), v1 = _mm512_loadu_ps(p + 16);
        float am = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
        if (am < 1e-12f) {
            xs[g] = 0.0f;
            memset(xq + (size_t)g * 32u, 0, 32u);
            continue;
        }
        xs[g] = am / 127.0f;
        __m512 inv = _mm512_set1_ps(127.0f / am);
        _mm_storeu_si128((__m128i *)(xq + (size_t)g * 32u), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v0, inv))));
        _mm_storeu_si128((__m128i *)(xq + (size_t)g * 32u + 16u), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v1, inv))));
    }
}

typedef struct {
    const uint8_t *ew;
    int n_m;
    int tok_ids[8];
    int disp_slots[8];
    float disp_wts[8];
} DsCpuColdGroup;

__attribute__((noinline, target("avx512f,avx512bw,avx512vl,avx512vnni,f16c")))
static void ds_cpu_iq3s_gu_chunk_avx512(
    int ci_begin, int ci_end, int dim, int inter, float clamp_lim,
    const int32_t *grid512, const DsCpuColdGroup *grps,
    const int8_t *xq_all, const float *xs_all, float *act_all
) {
    const int n_sb = dim / 256;
    const size_t rb = (size_t)n_sb * 110u, w3_off = (size_t)inter * rb;
    const __m512i v_zero = _mm512_setzero_si512(), v_256 = _mm512_set1_epi32(256);
    for (int ci = ci_begin; ci < ci_end; ci++) {
        int u = ci / inter, r = ci % inter;
        const DsCpuColdGroup *gp = &grps[u];
        const uint8_t *rg = gp->ew + (size_t)r * rb, *ru = gp->ew + w3_off + (size_t)r * rb;
        __m512 fg[8], fu[8];
        int nm = gp->n_m;
        for (int mi = 0; mi < nm; mi++) { fg[mi] = _mm512_setzero_ps(); fu[mi] = _mm512_setzero_ps(); }
        for (int sb = 0; sb < n_sb; sb++) {
            const uint8_t *bg = rg + (size_t)sb * 110u, *bu = ru + (size_t)sb * 110u;
            uint16_t dhg, dhu; memcpy(&dhg, bg, 2); memcpy(&dhu, bu, 2);
            float dg = _cvtsh_ss(dhg), du = _cvtsh_ss(dhu);
            for (int h = 0; h < 4; h++) {
                uint16_t qhg, qhu; uint64_t sng, snu;
                memcpy(&qhg, bg + 66 + h * 2, 2); memcpy(&qhu, bu + 66 + h * 2, 2);
                memcpy(&sng, bg + 74 + h * 8, 8); memcpy(&snu, bu + 74 + h * 8, 8);
                __m512i lo_g = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(bg + 2 + h * 16)));
                __m512i lo_u = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(bu + 2 + h * 16)));
                __m512i w4_g = _mm512_i32gather_epi32(_mm512_mask_add_epi32(lo_g, (__mmask16)qhg, lo_g, v_256), grid512, 4);
                __m512i w4_u = _mm512_i32gather_epi32(_mm512_mask_add_epi32(lo_u, (__mmask16)qhu, lo_u, v_256), grid512, 4);
                uint8_t scb_g = bg[106 + h], scb_u = bu[106 + h];
                float mg0 = dg * (float)(1 + 2 * (scb_g & 15)), mg1 = dg * (float)(1 + 2 * (scb_g >> 4));
                float mu0 = du * (float)(1 + 2 * (scb_u & 15)), mu1 = du * (float)(1 + 2 * (scb_u >> 4));
                for (int mi = 0; mi < nm; mi++) {
                    int tk = gp->tok_ids[mi];
                    const int8_t *xp = xq_all + (size_t)tk * (size_t)dim + (size_t)sb * 256u + (size_t)h * 64u;
                    const float *xsp = xs_all + (size_t)tk * (size_t)(dim / 32) + (size_t)sb * 8u + (size_t)h * 2u;
                    __m512i vx = _mm512_loadu_si512((const void *)xp);
                    __m512i acc_g = _mm512_dpbusd_epi32(v_zero, w4_g, _mm512_mask_sub_epi8(vx, (__mmask64)sng, v_zero, vx));
                    __m512i acc_u = _mm512_dpbusd_epi32(v_zero, w4_u, _mm512_mask_sub_epi8(vx, (__mmask64)snu, v_zero, vx));
                    __m512 sc_g = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(mg0 * xsp[0]), _mm512_set1_ps(mg1 * xsp[1]));
                    __m512 sc_u = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(mu0 * xsp[0]), _mm512_set1_ps(mu1 * xsp[1]));
                    fg[mi] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc_g), sc_g, fg[mi]);
                    fu[mi] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc_u), sc_u, fu[mi]);
                }
            }
        }
        for (int mi = 0; mi < nm; mi++) {
            float g = _mm512_reduce_add_ps(fg[mi]), u_v = _mm512_reduce_add_ps(fu[mi]);
            if (clamp_lim > 0.0f) {
                if (g > clamp_lim) g = clamp_lim;
                if (u_v > clamp_lim) u_v = clamp_lim; else if (u_v < -clamp_lim) u_v = -clamp_lim;
            }
            float sig = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
            act_all[(size_t)gp->disp_slots[mi] * (size_t)inter + (size_t)r] = (g * sig * u_v) * gp->disp_wts[mi];
        }
    }
}

__attribute__((noinline, target("avx512f,avx512bw,avx512vl,avx512vnni,f16c")))
static void ds_cpu_iq3s_dn_chunk_avx512(
    int di_begin, int di_end, int dim, int inter, size_t w2_off,
    const int32_t *grid512, const DsCpuColdGroup *grps,
    const int8_t *mq_all, const float *ms_all, float *part_out
) {
    const int n_sb = inter / 256;
    const size_t rb = (size_t)n_sb * 110u;
    const __m512i v_zero = _mm512_setzero_si512(), v_256 = _mm512_set1_epi32(256);
    for (int di = di_begin; di < di_end; di++) {
        int u = di / dim, r = di % dim;
        const DsCpuColdGroup *gp = &grps[u];
        const uint8_t *rd = gp->ew + w2_off + (size_t)r * rb;
        __m512 fd[8];
        int nm = gp->n_m;
        for (int mi = 0; mi < nm; mi++) fd[mi] = _mm512_setzero_ps();
        for (int sb = 0; sb < n_sb; sb++) {
            const uint8_t *bd = rd + (size_t)sb * 110u;
            uint16_t dhd; memcpy(&dhd, bd, 2);
            float dd = _cvtsh_ss(dhd);
            for (int h = 0; h < 4; h++) {
                uint16_t qhd; uint64_t snd;
                memcpy(&qhd, bd + 66 + h * 2, 2); memcpy(&snd, bd + 74 + h * 8, 8);
                __m512i lo_d = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(bd + 2 + h * 16)));
                __m512i w4_d = _mm512_i32gather_epi32(_mm512_mask_add_epi32(lo_d, (__mmask16)qhd, lo_d, v_256), grid512, 4);
                uint8_t scb_d = bd[106 + h];
                float md0 = dd * (float)(1 + 2 * (scb_d & 15)), md1 = dd * (float)(1 + 2 * (scb_d >> 4));
                for (int mi = 0; mi < nm; mi++) {
                    int sl = gp->disp_slots[mi];
                    const int8_t *mp = mq_all + (size_t)sl * (size_t)inter + (size_t)sb * 256u + (size_t)h * 64u;
                    const float *msp = ms_all + (size_t)sl * (size_t)(inter / 32) + (size_t)sb * 8u + (size_t)h * 2u;
                    __m512i vm = _mm512_loadu_si512((const void *)mp);
                    __m512i acc_d = _mm512_dpbusd_epi32(v_zero, w4_d, _mm512_mask_sub_epi8(vm, (__mmask64)snd, v_zero, vm));
                    __m512 sc_d = _mm512_mask_blend_ps(0xff00, _mm512_set1_ps(md0 * msp[0]), _mm512_set1_ps(md1 * msp[1]));
                    fd[mi] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc_d), sc_d, fd[mi]);
                }
            }
        }
        for (int mi = 0; mi < nm; mi++) {
            part_out[(size_t)gp->disp_slots[mi] * (size_t)dim + (size_t)r] = _mm512_reduce_add_ps(fd[mi]);
        }
    }
}

static void ds_cpu_moe_run_iq3s(
    const uint8_t *host_experts_w, size_t esz, size_t w2_off,
    const uint32_t *iq3s_grid, int dim, int inter, float clamp_lim, int n_sub,
    const float *x_norm, int n_cpu_disp, const int *cpu_eid, const int *cpu_tok, const float *cpu_wt,
    float *work_act, float *part_out
) {
    DsCpuColdGroup grps[64];
    int grp_of_eid[384], n_uniq = 0;
    int8_t xq[8 * 5120] __attribute__((aligned(64)));
    float xs[8 * 160] __attribute__((aligned(64)));
    int8_t mq[64 * 2304] __attribute__((aligned(64)));
    float ms[64 * 72] __attribute__((aligned(64)));
    if (n_cpu_disp <= 0 || n_sub <= 0 || n_sub > 8 || n_cpu_disp > 64) return;
    for (int e = 0; e < 384; e++) grp_of_eid[e] = -1;
    for (int c = 0; c < n_cpu_disp; c++) {
        int eid = cpu_eid[c];
        int g = (eid >= 0 && eid < 384) ? grp_of_eid[eid] : -1;
        if (g < 0 || grps[g].n_m >= 8) {
            g = n_uniq++;
            grps[g].ew = host_experts_w + (size_t)eid * esz;
            grps[g].n_m = 0;
            if (eid >= 0 && eid < 384) grp_of_eid[eid] = g;
        }
        int m = grps[g].n_m++;
        grps[g].tok_ids[m] = cpu_tok[c];
        grps[g].disp_slots[m] = c;
        grps[g].disp_wts[m] = cpu_wt[c];
    }
    ds_cpu_quant_q8_avx512(x_norm, n_sub * (dim / 32), xq, xs);
    {
        int tot_gu = n_uniq * inter, tot_dn = n_uniq * dim, n_blk_m = n_cpu_disp * (inter / 32);
#if defined(_OPENMP)
        #pragma omp parallel num_threads(24)
        {
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
            int c0 = (int)(((int64_t)tid * tot_gu) / nth), c1 = (int)(((int64_t)(tid + 1) * tot_gu) / nth);
            if (c0 < c1) ds_cpu_iq3s_gu_chunk_avx512(c0, c1, dim, inter, clamp_lim, (const int32_t *)iq3s_grid, grps, xq, xs, work_act);
            #pragma omp barrier
            int q0 = (int)(((int64_t)tid * n_blk_m) / nth), q1 = (int)(((int64_t)(tid + 1) * n_blk_m) / nth);
            if (q0 < q1) ds_cpu_quant_q8_avx512(work_act + (size_t)q0 * 32u, q1 - q0, mq + (size_t)q0 * 32u, ms + q0);
            #pragma omp barrier
            int d0 = (int)(((int64_t)tid * tot_dn) / nth), d1 = (int)(((int64_t)(tid + 1) * tot_dn) / nth);
            if (d0 < d1) ds_cpu_iq3s_dn_chunk_avx512(d0, d1, dim, inter, w2_off, (const int32_t *)iq3s_grid, grps, mq, ms, part_out);
        }
#else
        ds_cpu_iq3s_gu_chunk_avx512(0, tot_gu, dim, inter, clamp_lim, (const int32_t *)iq3s_grid, grps, xq, xs, work_act);
        ds_cpu_quant_q8_avx512(work_act, n_blk_m, mq, ms);
        ds_cpu_iq3s_dn_chunk_avx512(0, tot_dn, dim, inter, w2_off, (const int32_t *)iq3s_grid, grps, mq, ms, part_out);
#endif
    }
}

#else
static inline int ds_cpu_moe_has_avx512_vnni(void) { return 0; }
static inline void ds_cpu_moe_run_iq3s(
    const uint8_t *w, size_t esz, size_t w2o, const uint32_t *g, int d, int it, float cl, int ns,
    const float *xn, int nc, const int *ce, const int *ct, const float *cw, float *wa, float *po
) {
    (void)w; (void)esz; (void)w2o; (void)g; (void)d; (void)it; (void)cl; (void)ns;
    (void)xn; (void)nc; (void)ce; (void)ct; (void)cw; (void)wa; (void)po;
}
#endif
#endif
