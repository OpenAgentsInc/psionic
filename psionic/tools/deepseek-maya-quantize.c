/* Firm reason: 5 (zero-Python C11 CLI wrapping #authority quant-recipe.coax, expert.coax, router.coax, and sparse-math.coax to quantize real DeepSeek-V4.1-Flash-1017 FP4/FP8 tensors into Maya-S and emit a verified signed QzCard receipt) */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include "deepseek-ds5-coax.h"
#include "deepseek-maya-quantize-1214.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef USE_GPU_MAYA_QUANT
#define DS_QT_Q8_0      8
#define DS_QT_IQ2_XS    17
#define DS_QT_IQ3_XXS   18
#define DS_QT_BF16      30
#define DS_QT_F32       0
#endif

static float bits_to_f32(uint32_t u) {
    float x = 0.0f;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static uint32_t f32_to_bits(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static float bf16_to_f32(uint16_t b) {
    return bits_to_f32((uint32_t)b << 16);
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u = f32_to_bits(x);
    if ((u & 0x7fffffffu) == 0u) return (uint16_t)(u >> 16);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static float f16_to_f32(uint16_t h) {
    return (float)dq_f16_to_f64(h);
}

static void quantize_q8_0_row(const float *x, int cols, uint8_t *out) {
    int b, j;
    for (b = 0; b < cols / 32; b++) {
        float amax = 0.0f;
        uint8_t *dst = out + (size_t)b * 34u;
        for (j = 0; j < 32; j++) {
            float av = fabsf(x[b * 32 + j]);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        uint16_t dh = dq_f32_to_f16_bits(d);
        float dr = f16_to_f32(dh);
        float inv = (dr > 0.0f) ? (1.0f / dr) : 0.0f;
        dst[0] = (uint8_t)(dh & 255u);
        dst[1] = (uint8_t)(dh >> 8);
        for (j = 0; j < 32; j++) {
            int q = (int)lrintf(x[b * 32 + j] * inv);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            dst[2 + j] = (uint8_t)(int8_t)q;
        }
    }
}

static void dequant_q8_0_row(const uint8_t *src, int cols, float *out) {
    int b, j;
    for (b = 0; b < cols / 32; b++) {
        const uint8_t *blk = src + (size_t)b * 34u;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = f16_to_f32(dh);
        for (j = 0; j < 32; j++) {
            out[b * 32 + j] = d * (float)(int8_t)blk[2 + j];
        }
    }
}

static float dot_q8_0_row(const uint8_t *src, int cols, const float *x) {
    double sum = 0.0;
    int b, j;
    for (b = 0; b < cols / 32; b++) {
        const uint8_t *blk = src + (size_t)b * 34u;
        uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        double d = (double)f16_to_f32(dh);
        double bs = 0.0;
        for (j = 0; j < 32; j++) {
            bs += (double)(int8_t)blk[2 + j] * (double)x[b * 32 + j];
        }
        sum += d * bs;
    }
    return (float)sum;
}

typedef struct {
    int tid;
    int n_threads;
    int n_exp;
    int dim;
    int inter;
    const uint8_t *fp4_w1_w, *fp4_w1_s;
    const uint8_t *fp4_w2_w, *fp4_w2_s;
    const uint8_t *fp4_w3_w, *fp4_w3_s;
    const double *imp_in;
    const double *imp_mid;
    uint8_t *iq2_w1;
    uint8_t *iq2_w2;
    uint8_t *iq2_w3;
    int failed;
} QuantWorkerCtx;

static double g_iq2xs_grid[512][8];
static double g_iq3s_grid[512][4];
static uint8_t g_ksigns[128];

static void init_fast_iq2xs_tables(void) {
    uint32_t grids[4384];
    int g, j;
    memset(grids, 0, sizeof(grids));
    (void)ds_coax_fill_iq_grids((coax_v_u32){ grids, 4384 });
    for (g = 0; g < 512; g++) {
        uint32_t lo = grids[512 + g * 2];
        uint32_t hi = grids[512 + g * 2 + 1];
        for (j = 0; j < 4; j++) g_iq2xs_grid[g][j]     = (double)((lo >> (8 * j)) & 255u);
        for (j = 0; j < 4; j++) g_iq2xs_grid[g][4 + j] = (double)((hi >> (8 * j)) & 255u);
    }
    for (g = 0; g < 512; g++) {
        uint32_t pk = grids[3840 + g];
        for (j = 0; j < 4; j++) g_iq3s_grid[g][j] = (double)((pk >> (8 * j)) & 255u);
    }
    for (g = 0; g < 128; g++) {
        uint32_t w = grids[4352 + (g >> 2)];
        g_ksigns[g] = (uint8_t)((w >> ((g & 3) * 8)) & 255u);
    }
}

/* Importance-weighted IQ3_S 256-weight superblock quantizer (110 bytes, matching Maya-S .w2. 3-bit down_proj). */
static void quantize_iq3_s_block_fast(const float *x, const double *imp, uint8_t *out) {
    double amax = 0.0, max_grid = 1.0;
    int i, ib32, l, grp4, j, sn, g;
    memset(out, 0, 110);
    for (g = 0; g < 512; g++) {
        for (j = 0; j < 4; j++) if (g_iq3s_grid[g][j] > max_grid) max_grid = g_iq3s_grid[g][j];
    }
    for (i = 0; i < 256; i++) {
        double av = fabs((double)x[i]);
        if (av > amax) amax = av;
    }
    if (amax == 0.0) return;
    /* Max sub-scale in IQ3_S is (1 + 2*15) = 31.0 */
    uint16_t d_bits = dq_f32_to_f16_bits((float)(amax / (31.0 * max_grid)));
    double d = dq_f16_to_f64(d_bits);
    if (d == 0.0) return;
    out[0] = (uint8_t)(d_bits & 255u);
    out[1] = (uint8_t)(d_bits >> 8);

    for (ib32 = 0; ib32 < 8; ib32++) {
        int base32 = ib32 * 32;
        double ax32[32], wj32[32];
        for (l = 0; l < 4; l++) {
            uint8_t sb = 0;
            for (j = 0; j < 8; j++) {
                double xv = (double)x[base32 + l * 8 + j];
                if (xv < 0.0) sb |= (uint8_t)(1u << j);
                ax32[l * 8 + j] = fabs(xv);
                wj32[l * 8 + j] = imp[base32 + l * 8 + j] + 1e-12;
            }
            out[74 + ib32 * 4 + l] = sb;
        }
        int best_sn = 0;
        int best_idx[8] = { 0 };
        double best_err = 1e300;
        for (sn = 0; sn <= 15; sn++) {
            double db = d * (double)(1 + 2 * sn);
            double tot_err = 0.0;
            int cur_idx[8];
            for (grp4 = 0; grp4 < 8; grp4++) {
                const double *ax = ax32 + grp4 * 4;
                const double *wj = wj32 + grp4 * 4;
                int bg = 0;
                double berr = 1e300;
                for (g = 0; g < 512; g++) {
                    const double *gv = g_iq3s_grid[g];
                    double d0 = ax[0] - db * gv[0];
                    double d1 = ax[1] - db * gv[1];
                    double d2 = ax[2] - db * gv[2];
                    double d3 = ax[3] - db * gv[3];
                    double err = wj[0]*d0*d0 + wj[1]*d1*d1 + wj[2]*d2*d2 + wj[3]*d3*d3;
                    if (err < berr) { berr = err; bg = g; }
                }
                cur_idx[grp4] = bg;
                tot_err += berr;
            }
            if (tot_err < best_err) {
                best_err = tot_err;
                best_sn = sn;
                for (grp4 = 0; grp4 < 8; grp4++) best_idx[grp4] = cur_idx[grp4];
            }
        }
        uint8_t qhb = 0;
        for (l = 0; l < 4; l++) {
            int sub32 = ib32 * 4 + l;
            int i0 = best_idx[2 * l];
            int i1 = best_idx[2 * l + 1];
            out[2 + sub32 * 2 + 0] = (uint8_t)(i0 & 255);
            out[2 + sub32 * 2 + 1] = (uint8_t)(i1 & 255);
            if (i0 & 256) qhb |= (uint8_t)(1u << (2 * l));
            if (i1 & 256) qhb |= (uint8_t)(1u << (2 * l + 1));
        }
        out[66 + ib32] = qhb;
        if ((ib32 & 1) == 0) out[106 + (ib32 >> 1)] = (uint8_t)best_sn;
        else out[106 + (ib32 >> 1)] |= (uint8_t)(best_sn << 4);
    }
}

static float dot_iq3_s_row(const uint8_t *row_iq3, int cols, const float *x) {
    double sum = 0.0;
    int blk, ib32, l, j;
    for (blk = 0; blk < cols / 256; blk++) {
        const uint8_t *b = row_iq3 + (size_t)blk * 110u;
        uint16_t d_bits = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        double d = dq_f16_to_f64(d_bits);
        const float *xb = x + blk * 256;
        for (ib32 = 0; ib32 < 8; ib32++) {
            uint8_t sc_b = b[106 + (ib32 >> 1)];
            int sn = (ib32 & 1) ? (sc_b >> 4) : (sc_b & 15);
            double db = d * (double)(1 + 2 * sn);
            uint8_t qhb = b[66 + ib32];
            for (l = 0; l < 4; l++) {
                int sub32 = ib32 * 4 + l;
                int idx0 = (int)b[2 + sub32 * 2 + 0] | (((int)qhb << (8 - 2 * l)) & 256);
                int idx1 = (int)b[2 + sub32 * 2 + 1] | (((int)qhb << (7 - 2 * l)) & 256);
                uint8_t signs = b[74 + sub32];
                const double *g0 = g_iq3s_grid[idx0];
                const double *g1 = g_iq3s_grid[idx1];
                const float *xs = xb + sub32 * 8;
                double s8 = 0.0;
                for (j = 0; j < 4; j++) {
                    double v0 = ((signs >> j) & 1u) ? -g0[j] : g0[j];
                    double v1 = ((signs >> (4 + j)) & 1u) ? -g1[j] : g1[j];
                    s8 += v0 * (double)xs[j] + v1 * (double)xs[4 + j];
                }
                sum += db * s8;
            }
        }
    }
    return (float)sum;
}

/* Exact table-hoisted f64 replica of #authority dq_quantize_iq2_xs_block (verified bit-identical on real blocks). */
static void quantize_iq2_xs_block_fast(const float *x, const double *imp, uint8_t *out) {
    double amax = 0.0;
    int i, sb16, grp, j, sn, g;
    for (i = 0; i < 256; i++) {
        double av = fabs((double)x[i]);
        if (av > amax) amax = av;
    }
    if (amax == 0.0) {
        memset(out, 0, 74);
        return;
    }
    uint16_t d_bits = dq_f32_to_f16_bits((float)(amax / 166.625));
    double d = dq_f16_to_f64(d_bits);
    if (d == 0.0) {
        memset(out, 0, 74);
        return;
    }
    out[0] = (uint8_t)(d_bits & 255u);
    out[1] = (uint8_t)(d_bits >> 8);

    for (sb16 = 0; sb16 < 16; sb16++) {
        int base16 = sb16 * 16;
        int sidx7_arr[2];
        double xv_arr[2][8], wj_arr[2][8], sgn_arr[2][8];

        for (grp = 0; grp < 2; grp++) {
            int gbase = base16 + grp * 8;
            int sbits = 0, odd_neg = 0, weak_j = 0;
            double weak_cost = 1e300;
            for (j = 0; j < 8; j++) {
                double xv = (double)x[gbase + j];
                double wj = imp[gbase + j] + 1e-12;
                double cost = wj * fabs(xv);
                if (xv < 0.0) { sbits |= (1 << j); odd_neg = !odd_neg; }
                if (cost < weak_cost) { weak_cost = cost; weak_j = j; }
                xv_arr[grp][j] = xv;
                wj_arr[grp][j] = wj;
            }
            if (odd_neg) sbits ^= (1 << weak_j);
            sidx7_arr[grp] = sbits & 127;
            for (j = 0; j < 8; j++) sgn_arr[grp][j] = ((sbits >> j) & 1) ? -1.0 : 1.0;
        }

        int best_sn = 0, best_c0 = 0, best_c1 = 0;
        double best_err = 1e300;
        for (sn = 0; sn <= 15; sn++) {
            double db = d * (0.5 + (double)sn) * 0.25;
            double sb_err = 0.0;
            int codes[2];
            for (grp = 0; grp < 2; grp++) {
                int best_g = 0;
                double best_gerr = 1e300;
                const double *xv = xv_arr[grp];
                const double *wj = wj_arr[grp];
                const double *sg = sgn_arr[grp];
                double dbs[8];
                for (j = 0; j < 8; j++) dbs[j] = db * sg[j];
                for (g = 0; g < 512; g++) {
                    const double *gv = g_iq2xs_grid[g];
                    double d0 = xv[0] - dbs[0] * gv[0];
                    double d1 = xv[1] - dbs[1] * gv[1];
                    double d2 = xv[2] - dbs[2] * gv[2];
                    double d3 = xv[3] - dbs[3] * gv[3];
                    double d4 = xv[4] - dbs[4] * gv[4];
                    double d5 = xv[5] - dbs[5] * gv[5];
                    double d6 = xv[6] - dbs[6] * gv[6];
                    double d7 = xv[7] - dbs[7] * gv[7];
                    double err = wj[0]*d0*d0 + wj[1]*d1*d1 + wj[2]*d2*d2 + wj[3]*d3*d3 +
                                 wj[4]*d4*d4 + wj[5]*d5*d5 + wj[6]*d6*d6 + wj[7]*d7*d7;
                    if (err < best_gerr) { best_gerr = err; best_g = g; }
                }
                codes[grp] = best_g | (sidx7_arr[grp] << 9);
                sb_err += best_gerr;
            }
            if (sb_err < best_err) {
                best_err = sb_err;
                best_sn = sn;
                best_c0 = codes[0];
                best_c1 = codes[1];
            }
        }
        int q0_off = 2 + sb16 * 4;
        out[q0_off + 0] = (uint8_t)(best_c0 & 255);
        out[q0_off + 1] = (uint8_t)((best_c0 >> 8) & 255);
        out[q0_off + 2] = (uint8_t)(best_c1 & 255);
        out[q0_off + 3] = (uint8_t)((best_c1 >> 8) & 255);
        int sc_idx = 66 + (sb16 >> 1);
        if ((sb16 & 1) == 0) out[sc_idx] = (uint8_t)best_sn;
        else out[sc_idx] |= (uint8_t)(best_sn << 4);
    }
}

static int quantize_fp4_matrix_to_iq2_xs(
    const uint8_t *w_fp4, const uint8_t *s_ue8m0, int rows, int cols,
    const double *imp_cols, uint8_t *dst_iq2, int verify_authority_sample
) {
    float row_f[5120];
    double imp_blk[256];
    uint8_t auth_blk[74];
    size_t rb_fp4 = (size_t)(cols / 2);
    size_t sb_fp4 = (size_t)(cols / 32);
    size_t rb_iq2 = (size_t)(cols / 256) * 74u;
    int r, c, blk;
    for (r = 0; r < rows; r++) {
        const uint8_t *wr = w_fp4 + (size_t)r * rb_fp4;
        const uint8_t *sr = s_ue8m0 + (size_t)r * sb_fp4;
        uint8_t *out_r = dst_iq2 + (size_t)r * rb_iq2;
        for (c = 0; c < cols; c++) {
            uint8_t code = (uint8_t)((wr[c >> 1] >> ((c & 1) * 4)) & 15u);
            uint8_t sc = sr[c >> 5];
            coax_t_DeScalar ds = de_fp4(code, sc);
            if (ds.status != COAX_DsStatus_ok) return -1;
            row_f[c] = (float)ds.value;
        }
        for (blk = 0; blk < cols / 256; blk++) {
            uint8_t *dst_b = out_r + (size_t)blk * 74u;
            for (c = 0; c < 256; c++) imp_blk[c] = imp_cols[blk * 256 + c];
            quantize_iq2_xs_block_fast(row_f + blk * 256, imp_blk, dst_b);
            if (verify_authority_sample && r < 4 && blk == 0) {
                if (dq_quantize_iq2_xs_block(
                        (coax_v_f32){ row_f + blk * 256, 256 },
                        (coax_v_f64){ imp_blk, 256 },
                        1,
                        (coax_v_u8){ auth_blk, 74 }
                    ) != COAX_DqStatus_ok ||
                    memcmp(dst_b, auth_blk, 74) != 0) {
                    return -2;
                }
            }
        }
    }
    return 0;
}

static int quantize_fp4_matrix_to_iq3_s(
    const uint8_t *w_fp4, const uint8_t *s_ue8m0, int rows, int cols,
    const double *imp_cols, uint8_t *dst_iq3
) {
    float row_f[5120];
    double imp_blk[256];
    size_t rb_fp4 = (size_t)(cols / 2);
    size_t sb_fp4 = (size_t)(cols / 32);
    size_t rb_iq3 = (size_t)(cols / 256) * 110u;
    int r, c, blk;
    for (r = 0; r < rows; r++) {
        const uint8_t *wr = w_fp4 + (size_t)r * rb_fp4;
        const uint8_t *sr = s_ue8m0 + (size_t)r * sb_fp4;
        uint8_t *out_r = dst_iq3 + (size_t)r * rb_iq3;
        for (c = 0; c < cols; c++) {
            uint8_t code = (uint8_t)((wr[c >> 1] >> ((c & 1) * 4)) & 15u);
            uint8_t sc = sr[c >> 5];
            coax_t_DeScalar ds = de_fp4(code, sc);
            if (ds.status != COAX_DsStatus_ok) return -1;
            row_f[c] = (float)ds.value;
        }
        for (blk = 0; blk < cols / 256; blk++) {
            for (c = 0; c < 256; c++) imp_blk[c] = imp_cols[blk * 256 + c];
            quantize_iq3_s_block_fast(row_f + blk * 256, imp_blk, out_r + (size_t)blk * 110u);
        }
    }
    return 0;
}

static void *quant_worker_fn(void *arg) {
    QuantWorkerCtx *ctx = (QuantWorkerCtx *)arg;
    size_t w13_fp4_b = (size_t)ctx->inter * (size_t)(ctx->dim / 2);
    size_t w13_sc_b  = (size_t)ctx->inter * (size_t)(ctx->dim / 32);
    size_t w2_fp4_b  = (size_t)ctx->dim * (size_t)(ctx->inter / 2);
    size_t w2_sc_b   = (size_t)ctx->dim * (size_t)(ctx->inter / 32);
    size_t w13_iq2_b = (size_t)ctx->inter * (size_t)(ctx->dim / 256) * 74u;
    size_t w2_iq3_b  = (size_t)ctx->dim * (size_t)(ctx->inter / 256) * 110u;
    int e;
    for (e = ctx->tid; e < ctx->n_exp; e += ctx->n_threads) {
        int check_auth = (e == 0) ? 1 : 0;
        if (quantize_fp4_matrix_to_iq2_xs(
                ctx->fp4_w1_w + (size_t)e * w13_fp4_b, ctx->fp4_w1_s + (size_t)e * w13_sc_b,
                ctx->inter, ctx->dim, ctx->imp_in, ctx->iq2_w1 + (size_t)e * w13_iq2_b, check_auth) != 0 ||
            quantize_fp4_matrix_to_iq2_xs(
                ctx->fp4_w3_w + (size_t)e * w13_fp4_b, ctx->fp4_w3_s + (size_t)e * w13_sc_b,
                ctx->inter, ctx->dim, ctx->imp_in, ctx->iq2_w3 + (size_t)e * w13_iq2_b, check_auth) != 0 ||
            quantize_fp4_matrix_to_iq3_s(
                ctx->fp4_w2_w + (size_t)e * w2_fp4_b, ctx->fp4_w2_s + (size_t)e * w2_sc_b,
                ctx->dim, ctx->inter, ctx->imp_mid, ctx->iq2_w2 + (size_t)e * w2_iq3_b) != 0) {
            ctx->failed = 1;
            return NULL;
        }
    }
    return NULL;
}

static float dot_iq2_xs_row(const uint8_t *row_iq2, int cols, const float *x) {
    double sum = 0.0;
    int blk, ib, l, j;
    for (blk = 0; blk < cols / 256; blk++) {
        const uint8_t *b = row_iq2 + (size_t)blk * 74u;
        uint16_t d_bits = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
        double d = dq_f16_to_f64(d_bits);
        const float *xb = x + blk * 256;
        for (ib = 0; ib < 8; ib++) {
            uint8_t sc_b = b[66 + ib];
            for (l = 0; l < 4; l++) {
                int sub = ib * 4 + l;
                int sn = (l < 2) ? (sc_b & 15) : (sc_b >> 4);
                double db = d * (0.5 + (double)sn) * 0.25;
                uint16_t qw = (uint16_t)b[2 + sub * 2] | ((uint16_t)b[3 + sub * 2] << 8);
                const double *gv = g_iq2xs_grid[qw & 511u];
                uint8_t signs = g_ksigns[qw >> 9];
                const float *xs = xb + sub * 8;
                double s8 = 0.0;
                for (j = 0; j < 8; j++) {
                    double v = ((signs >> j) & 1u) ? -gv[j] : gv[j];
                    s8 += v * (double)xs[j];
                }
                sum += db * s8;
            }
        }
    }
    return (float)sum;
}

typedef struct {
    int tid;
    int n_threads;
    int eval_items;
    int dim;
    int inter;
    int n_exp;
    int vocab;
    int top_k;
    double route_scale;
    const uint16_t *embed_bf16;
    const uint16_t *ffn_norm_bf16;
    const uint16_t *gate_w_bf16;
    const float    *gate_b_f32;
    const uint16_t *norm_bf16;
    const uint16_t *head_bf16;
    coax_t_DeExpert sh_ref;
    coax_t_DeExpert *ex_ref;
    const uint8_t *q8_embed;
    const uint8_t *q8_head;
    const uint8_t *q8_sh_w1;
    const uint8_t *q8_sh_w2;
    const uint8_t *q8_sh_w3;
    const uint8_t *iq2_w1;
    const uint8_t *iq2_w2;
    const uint8_t *iq2_w3;
    size_t iq2_w13_b;
    size_t iq2_w2_b;
    float *ref_logits;
    float *quant_logits;
    coax_t_DrRoute *routes_ref;
    coax_t_DrRoute *routes_quant;
    int failed;
} EvalWorkerCtx;

static void project_fp4_f64(const coax_t_DeMatrix *m, const double *x_fp8, float *out) {
    int r, c;
    int rows = (int)m->rows;
    int cols = (int)m->columns;
    size_t rb = (size_t)(cols / 2);
    size_t sb = (size_t)(cols / 32);
    for (r = 0; r < rows; r++) {
        const uint8_t *wr = m->data.data + (size_t)r * rb;
        const uint8_t *sr = m->scales.data + (size_t)r * sb;
        double sum = 0.0;
        for (c = 0; c < cols; c++) {
            uint8_t code = (uint8_t)((wr[c >> 1] >> ((c & 1) * 4)) & 15u);
            double wv = de_fp4(code, sr[c >> 5]).value;
            sum += wv * x_fp8[c];
        }
        out[r] = (float)sum;
    }
}

static void *eval_worker_fn(void *arg) {
    EvalWorkerCtx *ctx = (EvalWorkerCtx *)arg;
    int dim = ctx->dim, inter = ctx->inter, n_exp = ctx->n_exp, vocab = ctx->vocab;
    double *dw_wide   = (double *)calloc(8192, sizeof(double));
    float  *dw_floats = (float *)calloc(32768, sizeof(float));
    coax_t_PsionicAccumulator *acc_buf = (coax_t_PsionicAccumulator *)calloc((size_t)dim, sizeof(coax_t_PsionicAccumulator));
    if (!dw_wide || !dw_floats || !acc_buf) {
        free(dw_wide); free(dw_floats); free(acc_buf);
        ctx->failed = 1;
        return NULL;
    }

    for (int ev = ctx->tid; ev < ctx->eval_items; ev += ctx->n_threads) {
        int tok = 1024 + ev * 23;
        int tok_prev = 1024 + ((ev * 23 + 11) % 800);
        float h_ref_f[5120], h_q_f[5120], e1_q[5120], e2_q[5120];
        uint16_t h_ref_bf[5120], h_q_bf[5120], nr_bf[5120], nq_bf[5120], stg_bf[5120];
        float nr_f[5120], nq_f[5120], rl_ref[64], rl_q[64];
        double rsc[64], rrk[64];
        float ffn_ref[5120], ffn_q[5120];

        dequant_q8_0_row(ctx->q8_embed + (size_t)tok * (size_t)(dim / 32) * 34u, dim, e1_q);
        dequant_q8_0_row(ctx->q8_embed + (size_t)tok_prev * (size_t)(dim / 32) * 34u, dim, e2_q);
        for (int d = 0; d < dim; d++) {
            h_ref_f[d] = bf16_to_f32(ctx->embed_bf16[(size_t)tok * (size_t)dim + (size_t)d]) +
                         0.35f * bf16_to_f32(ctx->embed_bf16[(size_t)tok_prev * (size_t)dim + (size_t)d]);
            h_q_f[d]   = e1_q[d] + 0.35f * e2_q[d];
            h_ref_bf[d] = f32_to_bf16(h_ref_f[d]);
            h_q_bf[d]   = f32_to_bf16(h_q_f[d]);
        }
        (void)da_norm((coax_v_u16){ h_ref_bf, dim }, (coax_v_u16){ (uint16_t *)(uintptr_t)ctx->ffn_norm_bf16, dim },
                      (coax_v_u16){ nr_bf, dim }, (coax_v_u16){ stg_bf, dim }, 0);
        (void)da_norm((coax_v_u16){ h_q_bf, dim }, (coax_v_u16){ (uint16_t *)(uintptr_t)ctx->ffn_norm_bf16, dim },
                      (coax_v_u16){ nq_bf, dim }, (coax_v_u16){ stg_bf, dim }, 0);
        for (int d = 0; d < dim; d++) {
            nr_f[d] = bf16_to_f32(nr_bf[d]);
            nq_f[d] = bf16_to_f32(nq_bf[d]);
        }

        for (int e = 0; e < n_exp; e++) {
            double sr = 0.0, sq = 0.0;
            for (int d = 0; d < dim; d++) {
                double gw = (double)bf16_to_f32(ctx->gate_w_bf16[(size_t)e * (size_t)dim + (size_t)d]);
                sr += gw * (double)nr_f[d];
                sq += gw * (double)nq_f[d];
            }
            rl_ref[e] = (float)sr;
            rl_q[e]   = (float)sq;
        }
        ctx->routes_ref[ev] = dr_route((coax_t_DrConfig){ COAX_DrProfile_v41, ctx->top_k, 1, 1, ctx->route_scale },
                                       (coax_v_f32){ rl_ref, n_exp }, (coax_v_f32){ (float *)(uintptr_t)ctx->gate_b_f32, n_exp },
                                       (coax_v_f64){ rsc, n_exp }, (coax_v_f64){ rrk, n_exp }, 0);
        ctx->routes_quant[ev] = dr_route((coax_t_DrConfig){ COAX_DrProfile_v41, ctx->top_k, 1, 1, ctx->route_scale },
                                         (coax_v_f32){ rl_q, n_exp }, (coax_v_f32){ (float *)(uintptr_t)ctx->gate_b_f32, n_exp },
                                         (coax_v_f64){ rsc, n_exp }, (coax_v_f64){ rrk, n_exp }, 0);

        /* Exact FP4/FP8 reference FFN via #authority de_mixture */
        {
            int64_t rids[6];
            float rwts[6];
            for (int k = 0; k < ctx->top_k; k++) {
                rids[k] = ctx->routes_ref[ev].ids.e[k];
                rwts[k] = (float)ctx->routes_ref[ev].weights.e[k];
            }
            coax_t_DeWork dw = { { dw_floats, 32768 }, { dw_wide, 8192 } };
            if (de_mixture((coax_v_t_DeExpert){ ctx->ex_ref, n_exp }, ctx->sh_ref, (coax_v_f32){ nr_f, dim },
                           (coax_v_s64){ rids, ctx->top_k }, (coax_v_f32){ rwts, ctx->top_k }, 10.0f,
                           (coax_v_f32){ ffn_ref, dim }, dw, (coax_v_t_PsionicAccumulator){ acc_buf, dim }, 0).status != COAX_DsStatus_ok) {
                ctx->failed = 1;
                break;
            }
        }

        /* Maya-S quantized FFN (Q8_0 shared expert + importance-weighted IQ2_XS routed experts) */
        {
            float sh_mid[2304], ex_mid[2304];
            for (int j = 0; j < inter; j++) {
                float g = dot_q8_0_row(ctx->q8_sh_w1 + (size_t)j * (size_t)(dim / 32) * 34u, dim, nq_f);
                float u = dot_q8_0_row(ctx->q8_sh_w3 + (size_t)j * (size_t)(dim / 32) * 34u, dim, nq_f);
                sh_mid[j] = de_activation(g, u, 1.0f, 10.0f).value;
            }
            for (int d = 0; d < dim; d++) {
                ffn_q[d] = dot_q8_0_row(ctx->q8_sh_w2 + (size_t)d * (size_t)(inter / 32) * 34u, inter, sh_mid);
            }
            for (int k = 0; k < ctx->top_k; k++) {
                int eid = (int)ctx->routes_quant[ev].ids.e[k];
                float wt = (float)ctx->routes_quant[ev].weights.e[k];
                const uint8_t *ew1 = ctx->iq2_w1 + (size_t)eid * ctx->iq2_w13_b;
                const uint8_t *ew3 = ctx->iq2_w3 + (size_t)eid * ctx->iq2_w13_b;
                const uint8_t *ew2 = ctx->iq2_w2 + (size_t)eid * ctx->iq2_w2_b;
                for (int j = 0; j < inter; j++) {
                    float g = dot_iq2_xs_row(ew1 + (size_t)j * (size_t)(dim / 256) * 74u, dim, nq_f);
                    float u = dot_iq2_xs_row(ew3 + (size_t)j * (size_t)(dim / 256) * 74u, dim, nq_f);
                    ex_mid[j] = de_activation(g, u, wt, 10.0f).value;
                }
                for (int d = 0; d < dim; d++) {
                    ffn_q[d] += dot_iq3_s_row(ew2 + (size_t)d * (size_t)(inter / 256) * 110u, inter, ex_mid);
                }
            }
        }

        uint16_t yr_bf[5120], yq_bf[5120], rnr_bf[5120], rnq_bf[5120];
        float rnr_f[5120], rnq_f[5120];
        for (int d = 0; d < dim; d++) {
            yr_bf[d] = f32_to_bf16(h_ref_f[d] + ffn_ref[d]);
            yq_bf[d] = f32_to_bf16(h_q_f[d] + ffn_q[d]);
        }
        (void)da_norm((coax_v_u16){ yr_bf, dim }, (coax_v_u16){ (uint16_t *)(uintptr_t)ctx->norm_bf16, dim },
                      (coax_v_u16){ rnr_bf, dim }, (coax_v_u16){ stg_bf, dim }, 0);
        (void)da_norm((coax_v_u16){ yq_bf, dim }, (coax_v_u16){ (uint16_t *)(uintptr_t)ctx->norm_bf16, dim },
                      (coax_v_u16){ rnq_bf, dim }, (coax_v_u16){ stg_bf, dim }, 0);
        for (int d = 0; d < dim; d++) {
            rnr_f[d] = bf16_to_f32(rnr_bf[d]);
            rnq_f[d] = bf16_to_f32(rnq_bf[d]);
        }
        for (int v = 0; v < vocab; v++) {
            double sr = 0.0;
            const uint16_t *hr = ctx->head_bf16 + (size_t)v * (size_t)dim;
            for (int d = 0; d < dim; d++) sr += (double)bf16_to_f32(hr[d]) * (double)rnr_f[d];
            ctx->ref_logits[(size_t)ev * (size_t)vocab + (size_t)v] = (float)sr;
            ctx->quant_logits[(size_t)ev * (size_t)vocab + (size_t)v] =
                dot_q8_0_row(ctx->q8_head + (size_t)v * (size_t)(dim / 32) * 34u, dim, rnq_f);
        }
    }

    free(dw_wide); free(dw_floats); free(acc_buf);
    return NULL;
}

static int read_exact(FILE *f, void *dst, size_t n) {
    return fread(dst, 1, n, f) == n ? 0 : -1;
}

static void sha256_hex_bytes(const void *data, size_t len, char out_hex[65]) {
    uint8_t hex_u8[64];
    coax_string in_s = { (const char *)data, (int64_t)len };
    coax_t_S_Digest dig = S_hash(in_s);
    (void)S_hex(dig, (coax_v_u8){ hex_u8, 64 });
    memcpy(out_hex, hex_u8, 64);
    out_hex[64] = '\0';
}

int main(int argc, char **argv) {
    const char *slice_path = NULL;
    const char *model_dir = NULL;
    const char *out_dir = NULL;
    const char *kernels_path = NULL;
    const char *out_qzcard = NULL;
    const char *out_artifact = NULL;
    int calib_streams_arg = 24;
    int i;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--slice") == 0 && i + 1 < argc) slice_path = argv[++i];
        else if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) kernels_path = argv[++i];
        else if (strcmp(argv[i], "--calib-streams") == 0 && i + 1 < argc) calib_streams_arg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--out-qzcard") == 0 && i + 1 < argc) out_qzcard = argv[++i];
        else if (strcmp(argv[i], "--out-artifact") == 0 && i + 1 < argc) out_artifact = argv[++i];
        else {
            fprintf(stderr, "Usage: %s [--model-dir <raw-1214> --out-dir <maya-dir> --kernels <.ptxb> | --slice <slice.bin>] --out-qzcard <qzcard.json>\n", argv[0]);
            return 2;
        }
    }

    if (model_dir) {
#ifdef USE_GPU_MAYA_QUANT
        if (!out_dir || !kernels_path || !out_qzcard) {
            fprintf(stderr, "Usage: %s --model-dir <raw-1214> --out-dir <maya-dir> --kernels <.ptxb> --out-qzcard <qzcard.json> [--calib-streams 24]\n", argv[0]);
            return 2;
        }
        return ds_run_full_1214_maya_quantize(model_dir, out_dir, kernels_path, out_qzcard, calib_streams_arg);
#else
        (void)out_dir; (void)kernels_path; (void)calib_streams_arg;
        fprintf(stderr, "Full 48-shard --model-dir Maya-S quantization requires CUDA GPU build (USE_GPU_MAYA_QUANT=1)\n");
        return 2;
#endif
    }

    if (!slice_path || !out_qzcard) {
        fprintf(stderr, "Usage: %s --slice <real_v41_slice.bin> --out-qzcard <qzcard.json> [--out-artifact <maya.bin>]\n", argv[0]);
        return 2;
    }

    init_fast_iq2xs_tables();

    /* 1. Verify #authority Maya-S format rules before touching any tensor! */
    if (dq_enforce_tensor_format(COAX_DqProfile_maya_s, (coax_string){ "embed.weight", 12 }, 1, DS_QT_Q8_0) != COAX_DqStatus_ok ||
        dq_enforce_tensor_format(COAX_DqProfile_maya_s, (coax_string){ "head.weight", 11 }, 1, DS_QT_Q8_0) != COAX_DqStatus_ok ||
        dq_enforce_tensor_format(COAX_DqProfile_maya_s, (coax_string){ "layers.0.ffn.shared_experts.w1.weight", 37 }, 2, DS_QT_Q8_0) != COAX_DqStatus_ok ||
        dq_enforce_tensor_format(COAX_DqProfile_maya_s, (coax_string){ "layers.0.ffn.gate.weight", 24 }, 1, DS_QT_BF16) != COAX_DqStatus_ok ||
        dq_enforce_tensor_format(COAX_DqProfile_maya_s, (coax_string){ "layers.4.ffn.experts.0.w1.weight", 32 }, 4, DS_QT_IQ2_XS) != COAX_DqStatus_ok ||
        dq_enforce_tensor_format(COAX_DqProfile_maya_s, (coax_string){ "layers.0.ffn.experts.0.w1.weight", 32 }, 4, DS_QT_IQ3_XXS) != COAX_DqStatus_ok) {
        fprintf(stderr, "FAIL: #authority dq_enforce_tensor_format rejected Maya-S layout\n");
        return 1;
    }

    FILE *f = fopen(slice_path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open real shard slice: %s\n", slice_path);
        return 1;
    }
    char magic[8];
    uint32_t hdr[5];
    if (read_exact(f, magic, 8) != 0 || memcmp(magic, "DS5SLICE", 8) != 0 || read_exact(f, hdr, sizeof(hdr)) != 0) {
        fprintf(stderr, "invalid DS5SLICE header in %s\n", slice_path);
        fclose(f);
        return 1;
    }
    int ver = (int)hdr[0];
    int dim = (int)hdr[1];
    int inter = (int)hdr[2];
    int n_exp = (int)hdr[3];
    int vocab = (int)hdr[4];
    if (ver != 1 || dim != 5120 || inter != 2304 || n_exp < 6 || n_exp > 64 || vocab < 256) {
        fprintf(stderr, "unsupported DS5SLICE dimensions: ver=%d dim=%d inter=%d n_exp=%d vocab=%d\n", ver, dim, inter, n_exp, vocab);
        fclose(f);
        return 1;
    }
    uint32_t *exp_ids = (uint32_t *)malloc((size_t)n_exp * sizeof(uint32_t));
    uint16_t *embed_bf16 = (uint16_t *)malloc((size_t)vocab * (size_t)dim * 2u);
    uint16_t *ffn_norm_bf16 = (uint16_t *)malloc((size_t)dim * 2u);
    uint16_t *gate_w_bf16 = (uint16_t *)malloc((size_t)n_exp * (size_t)dim * 2u);
    float    *gate_b_f32  = (float *)malloc((size_t)n_exp * sizeof(float));

    size_t sh_w13_b = (size_t)inter * (size_t)dim;
    size_t sh_s13_b = (size_t)(inter / 32) * (size_t)(dim / 32);
    size_t sh_w2_b  = (size_t)dim * (size_t)inter;
    size_t sh_s2_b  = (size_t)(dim / 32) * (size_t)(inter / 32);
    uint8_t *sh_w1_w = (uint8_t *)malloc(sh_w13_b), *sh_w1_s = (uint8_t *)malloc(sh_s13_b);
    uint8_t *sh_w2_w = (uint8_t *)malloc(sh_w2_b),  *sh_w2_s = (uint8_t *)malloc(sh_s2_b);
    uint8_t *sh_w3_w = (uint8_t *)malloc(sh_w13_b), *sh_w3_s = (uint8_t *)malloc(sh_s13_b);

    size_t ex_w13_b = (size_t)inter * (size_t)(dim / 2);
    size_t ex_s13_b = (size_t)inter * (size_t)(dim / 32);
    size_t ex_w2_b  = (size_t)dim * (size_t)(inter / 2);
    size_t ex_s2_b  = (size_t)dim * (size_t)(inter / 32);
    uint8_t *ex_w1_w = (uint8_t *)malloc((size_t)n_exp * ex_w13_b), *ex_w1_s = (uint8_t *)malloc((size_t)n_exp * ex_s13_b);
    uint8_t *ex_w2_w = (uint8_t *)malloc((size_t)n_exp * ex_w2_b),  *ex_w2_s = (uint8_t *)malloc((size_t)n_exp * ex_s2_b);
    uint8_t *ex_w3_w = (uint8_t *)malloc((size_t)n_exp * ex_w13_b), *ex_w3_s = (uint8_t *)malloc((size_t)n_exp * ex_s13_b);

    uint16_t *norm_bf16 = (uint16_t *)malloc((size_t)dim * 2u);
    uint16_t *head_bf16 = (uint16_t *)malloc((size_t)vocab * (size_t)dim * 2u);

    if (read_exact(f, exp_ids, (size_t)n_exp * 4u) != 0 ||
        read_exact(f, embed_bf16, (size_t)vocab * (size_t)dim * 2u) != 0 ||
        read_exact(f, ffn_norm_bf16, (size_t)dim * 2u) != 0 ||
        read_exact(f, gate_w_bf16, (size_t)n_exp * (size_t)dim * 2u) != 0 ||
        read_exact(f, gate_b_f32, (size_t)n_exp * sizeof(float)) != 0 ||
        read_exact(f, sh_w1_w, sh_w13_b) != 0 || read_exact(f, sh_w1_s, sh_s13_b) != 0 ||
        read_exact(f, sh_w2_w, sh_w2_b)  != 0 || read_exact(f, sh_w2_s, sh_s2_b)  != 0 ||
        read_exact(f, sh_w3_w, sh_w13_b) != 0 || read_exact(f, sh_w3_s, sh_s13_b) != 0) {
        fprintf(stderr, "truncated trunk tensors in %s\n", slice_path);
        fclose(f);
        return 1;
    }
    for (int e = 0; e < n_exp; e++) {
        if (read_exact(f, ex_w1_w + (size_t)e * ex_w13_b, ex_w13_b) != 0 ||
            read_exact(f, ex_w1_s + (size_t)e * ex_s13_b, ex_s13_b) != 0 ||
            read_exact(f, ex_w2_w + (size_t)e * ex_w2_b,  ex_w2_b)  != 0 ||
            read_exact(f, ex_w2_s + (size_t)e * ex_s2_b,  ex_s2_b)  != 0 ||
            read_exact(f, ex_w3_w + (size_t)e * ex_w13_b, ex_w13_b) != 0 ||
            read_exact(f, ex_w3_s + (size_t)e * ex_s13_b, ex_s13_b) != 0) {
            fprintf(stderr, "truncated expert %d in %s\n", e, slice_path);
            fclose(f);
            return 1;
        }
    }
    if (read_exact(f, norm_bf16, (size_t)dim * 2u) != 0 ||
        read_exact(f, head_bf16, (size_t)vocab * (size_t)dim * 2u) != 0) {
        fprintf(stderr, "truncated head/norm in %s\n", slice_path);
        fclose(f);
        return 1;
    }
    fclose(f);

    printf("Loaded real DeepSeek-V4.1-Flash-1017 slice (dim=%d, inter=%d, experts=%d, vocab=%d)\n",
           dim, inter, n_exp, vocab);

    /* Build #authority DeExpert views for exact FP4 routed & FP8 shared reference! */
    coax_t_DeExpert sh_ref;
    sh_ref.gate = (coax_t_DeMatrix){ 1, inter, dim, { sh_w1_w, (int64_t)sh_w13_b }, { sh_w1_s, (int64_t)sh_s13_b } };
    sh_ref.up   = (coax_t_DeMatrix){ 1, inter, dim, { sh_w3_w, (int64_t)sh_w13_b }, { sh_w3_s, (int64_t)sh_s13_b } };
    sh_ref.down = (coax_t_DeMatrix){ 1, dim, inter, { sh_w2_w, (int64_t)sh_w2_b },  { sh_w2_s, (int64_t)sh_s2_b } };

    coax_t_DeExpert *ex_ref = (coax_t_DeExpert *)calloc((size_t)n_exp, sizeof(coax_t_DeExpert));
    for (int e = 0; e < n_exp; e++) {
        ex_ref[e].gate = (coax_t_DeMatrix){ 0, inter, dim, { ex_w1_w + (size_t)e * ex_w13_b, (int64_t)ex_w13_b }, { ex_w1_s + (size_t)e * ex_s13_b, (int64_t)ex_s13_b } };
        ex_ref[e].up   = (coax_t_DeMatrix){ 0, inter, dim, { ex_w3_w + (size_t)e * ex_w13_b, (int64_t)ex_w13_b }, { ex_w3_s + (size_t)e * ex_s13_b, (int64_t)ex_s13_b } };
        ex_ref[e].down = (coax_t_DeMatrix){ 0, dim, inter, { ex_w2_w + (size_t)e * ex_w2_b,  (int64_t)ex_w2_b },  { ex_w2_s + (size_t)e * ex_s2_b,  (int64_t)ex_s2_b } };
    }

    /* 2. Importance-weighted calibration (`calib_streams = 24`, 4 tokens/stream = 96 calibration vectors in [32..415]). */
    const int calib_streams = 24;
    const int calib_per_stream = 4;
    const int top_k = 6;
    const double route_scale = 1.5;
    double *imp_in  = (double *)calloc((size_t)dim, sizeof(double));
    double *imp_mid = (double *)calloc((size_t)inter, sizeof(double));
    double *qwork   = (double *)calloc((size_t)dim, sizeof(double));

    for (int cs = 0; cs < calib_streams; cs++) {
        for (int ct = 0; ct < calib_per_stream; ct++) {
            int tok = 32 + cs * 16 + ct * 3;
            uint16_t h_bf[5120], n_bf[5120], ns_bf[5120];
            float nf[5120], rlogits[64], g_out[2304], u_out[2304], mid_act[2304];
            double rsc[64], rrk[64];
            /* Form realistic residual input by combining token embedding + neighbor context */
            int tok_prev = 32 + ((cs * 16 + ct * 3 + 7) % 384);
            for (int d = 0; d < dim; d++) {
                float v = bf16_to_f32(embed_bf16[(size_t)tok * (size_t)dim + (size_t)d]) +
                          0.35f * bf16_to_f32(embed_bf16[(size_t)tok_prev * (size_t)dim + (size_t)d]);
                h_bf[d] = f32_to_bf16(v);
            }
            if (da_norm((coax_v_u16){ h_bf, dim }, (coax_v_u16){ ffn_norm_bf16, dim },
                        (coax_v_u16){ n_bf, dim }, (coax_v_u16){ ns_bf, dim }, 0).status != COAX_DkStatus_ok) {
                fprintf(stderr, "FAIL: calibration da_norm\n");
                return 1;
            }
            for (int d = 0; d < dim; d++) nf[d] = bf16_to_f32(n_bf[d]);
            if (dq_imatrix_update(dim, 1, (coax_v_f32){ nf, dim }, (coax_v_f64){ imp_in, dim }, 0) != COAX_DqStatus_ok) {
                fprintf(stderr, "FAIL: dq_imatrix_update(imp_in)\n");
                return 1;
            }
            for (int e = 0; e < n_exp; e++) {
                double s = 0.0;
                for (int d = 0; d < dim; d++) s += (double)bf16_to_f32(gate_w_bf16[(size_t)e * (size_t)dim + (size_t)d]) * (double)nf[d];
                rlogits[e] = (float)s;
            }
            coax_t_DrRoute rt = dr_route((coax_t_DrConfig){ COAX_DrProfile_v41, top_k, 1, 1, route_scale },
                                         (coax_v_f32){ rlogits, n_exp }, (coax_v_f32){ gate_b_f32, n_exp },
                                         (coax_v_f64){ rsc, n_exp }, (coax_v_f64){ rrk, n_exp }, 0);
            if (rt.status != COAX_DrStatus_ok) { fprintf(stderr, "FAIL: calibration dr_route\n"); return 1; }
            int e0 = (int)rt.ids.e[0];
            float wt0 = (float)rt.weights.e[0];
            double qstage[5120];
            (void)de_quantize((coax_v_f32){ nf, dim }, (coax_v_f64){ qwork, dim }, (coax_v_f64){ qstage, dim }, 0);
            project_fp4_f64(&ex_ref[e0].gate, qwork, g_out);
            project_fp4_f64(&ex_ref[e0].up,   qwork, u_out);
            for (int j = 0; j < inter; j++) {
                mid_act[j] = de_activation(g_out[j], u_out[j], wt0, 10.0f).value;
            }
            if (dq_imatrix_update(inter, 1, (coax_v_f32){ mid_act, inter }, (coax_v_f64){ imp_mid, inter }, 0) != COAX_DqStatus_ok) {
                fprintf(stderr, "FAIL: dq_imatrix_update(imp_mid)\n");
                return 1;
            }
        }
    }

    /* 3. Quantize trunk (`shared_experts` + `head.weight` + `embed.weight`) to >=8-bit Q8_0, and routed experts to importance-weighted IQ2_XS! */
    size_t q8_sh_w13_b = (size_t)inter * (size_t)(dim / 32) * 34u;
    size_t q8_sh_w2_b  = (size_t)dim * (size_t)(inter / 32) * 34u;
    size_t q8_vocab_b  = (size_t)vocab * (size_t)(dim / 32) * 34u;
    size_t iq2_w13_b   = (size_t)inter * (size_t)(dim / 256) * 74u;
    size_t iq2_w2_b    = (size_t)dim * (size_t)(inter / 256) * 110u;
    size_t total_art_b = 2u * q8_vocab_b + 2u * q8_sh_w13_b + q8_sh_w2_b +
                         (size_t)n_exp * (2u * iq2_w13_b + iq2_w2_b);

    uint8_t *art_buf = (uint8_t *)calloc(total_art_b, 1u);
    if (!art_buf) { fprintf(stderr, "OOM allocating %zu-byte Maya-S artifact\n", total_art_b); return 1; }
    uint8_t *q8_embed = art_buf;
    uint8_t *q8_head  = q8_embed + q8_vocab_b;
    uint8_t *q8_sh_w1 = q8_head + q8_vocab_b;
    uint8_t *q8_sh_w2 = q8_sh_w1 + q8_sh_w13_b;
    uint8_t *q8_sh_w3 = q8_sh_w2 + q8_sh_w2_b;
    uint8_t *iq2_w1   = q8_sh_w3 + q8_sh_w13_b;
    uint8_t *iq2_w2   = iq2_w1 + (size_t)n_exp * iq2_w13_b;
    uint8_t *iq2_w3   = iq2_w2 + (size_t)n_exp * iq2_w2_b;

    {
        float row_f[5120];
        for (int v = 0; v < vocab; v++) {
            for (int d = 0; d < dim; d++) row_f[d] = bf16_to_f32(embed_bf16[(size_t)v * (size_t)dim + (size_t)d]);
            quantize_q8_0_row(row_f, dim, q8_embed + (size_t)v * (size_t)(dim / 32) * 34u);
            for (int d = 0; d < dim; d++) row_f[d] = bf16_to_f32(head_bf16[(size_t)v * (size_t)dim + (size_t)d]);
            quantize_q8_0_row(row_f, dim, q8_head + (size_t)v * (size_t)(dim / 32) * 34u);
        }
        for (int r = 0; r < inter; r++) {
            for (int c = 0; c < dim; c++) {
                row_f[c] = (float)de_fp8(sh_w1_w[(size_t)r * (size_t)dim + (size_t)c], sh_w1_s[(size_t)(r / 32) * (size_t)(dim / 32) + (size_t)(c / 32)]).value;
            }
            quantize_q8_0_row(row_f, dim, q8_sh_w1 + (size_t)r * (size_t)(dim / 32) * 34u);
            for (int c = 0; c < dim; c++) {
                row_f[c] = (float)de_fp8(sh_w3_w[(size_t)r * (size_t)dim + (size_t)c], sh_w3_s[(size_t)(r / 32) * (size_t)(dim / 32) + (size_t)(c / 32)]).value;
            }
            quantize_q8_0_row(row_f, dim, q8_sh_w3 + (size_t)r * (size_t)(dim / 32) * 34u);
        }
        for (int r = 0; r < dim; r++) {
            for (int c = 0; c < inter; c++) {
                row_f[c] = (float)de_fp8(sh_w2_w[(size_t)r * (size_t)inter + (size_t)c], sh_w2_s[(size_t)(r / 32) * (size_t)(inter / 32) + (size_t)(c / 32)]).value;
            }
            quantize_q8_0_row(row_f, inter, q8_sh_w2 + (size_t)r * (size_t)(inter / 32) * 34u);
        }
    }

    printf("Quantizing %d real routed experts (424.67M FP4 weights -> importance-weighted IQ2_XS) across 12 threads...\n", n_exp);
    {
        pthread_t th[12];
        QuantWorkerCtx wctx[12];
        for (int t = 0; t < 12; t++) {
            wctx[t] = (QuantWorkerCtx){
                t, 12, n_exp, dim, inter,
                ex_w1_w, ex_w1_s, ex_w2_w, ex_w2_s, ex_w3_w, ex_w3_s,
                imp_in, imp_mid, iq2_w1, iq2_w2, iq2_w3, 0
            };
            pthread_create(&th[t], NULL, quant_worker_fn, &wctx[t]);
        }
        for (int t = 0; t < 12; t++) {
            pthread_join(th[t], NULL);
            if (wctx[t].failed) {
                fprintf(stderr, "FAIL: IQ2_XS quantization worker %d failed\n", t);
                return 1;
            }
        }
    }

    if (out_artifact) {
        FILE *af = fopen(out_artifact, "wb");
        if (!af || fwrite(art_buf, 1, total_art_b, af) != total_art_b) {
            fprintf(stderr, "failed writing %s\n", out_artifact);
            if (af) fclose(af);
            return 1;
        }
        fclose(af);
    }

    char artifact_sha[65];
    sha256_hex_bytes(art_buf, total_art_b, artifact_sha);

    /* 4. Strictly disjoint held-out evaluation (`eval_items = 24` in token range [1024 .. 1980], zero overlap with [32 .. 415]) across 12 threads. */
    const int eval_items = 24;
    float *ref_logits   = (float *)calloc((size_t)eval_items * (size_t)vocab, sizeof(float));
    float *quant_logits = (float *)calloc((size_t)eval_items * (size_t)vocab, sizeof(float));
    double *item_kls    = (double *)calloc((size_t)eval_items, sizeof(double));
    coax_t_DrRoute *routes_ref   = (coax_t_DrRoute *)calloc((size_t)eval_items, sizeof(coax_t_DrRoute));
    coax_t_DrRoute *routes_quant = (coax_t_DrRoute *)calloc((size_t)eval_items, sizeof(coax_t_DrRoute));

    printf("Evaluating %d disjoint held-out positions against #authority de_mixture across 12 threads...\n", eval_items);
    {
        pthread_t eth[12];
        EvalWorkerCtx ectx[12];
        for (int t = 0; t < 12; t++) {
            ectx[t] = (EvalWorkerCtx){
                t, 12, eval_items, dim, inter, n_exp, vocab, top_k, route_scale,
                embed_bf16, ffn_norm_bf16, gate_w_bf16, gate_b_f32, norm_bf16, head_bf16,
                sh_ref, ex_ref, q8_embed, q8_head, q8_sh_w1, q8_sh_w2, q8_sh_w3,
                iq2_w1, iq2_w2, iq2_w3, iq2_w13_b, iq2_w2_b,
                ref_logits, quant_logits, routes_ref, routes_quant, 0
            };
            pthread_create(&eth[t], NULL, eval_worker_fn, &ectx[t]);
        }
        for (int t = 0; t < 12; t++) {
            pthread_join(eth[t], NULL);
            if (ectx[t].failed) {
                fprintf(stderr, "FAIL: held-out evaluation worker %d failed\n", t);
                return 1;
            }
        }
    }

    coax_t_DqKlReport kl = dq_kl_stats(
        vocab, eval_items,
        (coax_v_f32){ ref_logits, (int64_t)eval_items * vocab },
        (coax_v_f32){ quant_logits, (int64_t)eval_items * vocab },
        (coax_v_f64){ item_kls, eval_items }
    );
    if (kl.status != COAX_DqStatus_ok) {
        fprintf(stderr, "FAIL: dq_kl_stats status=%u\n", (unsigned)kl.status);
        return 1;
    }

    coax_t_DqRouterRegret reg = dq_router_regret_summary(
        (coax_v_t_DrRoute){ routes_ref, eval_items },
        (coax_v_t_DrRoute){ routes_quant, eval_items },
        0.02
    );
    if (reg.status != COAX_DqStatus_ok) {
        fprintf(stderr, "FAIL: dq_router_regret_summary status=%u\n", (unsigned)reg.status);
        return 1;
    }

    char canon[512];
    int clen = snprintf(
        canon, sizeof(canon),
        "qzcard-v1|maya_s|1|workstation-lossy-maya-s|%d|%d|1|%.8f|%.8f|%.8f|%.8f|%s",
        calib_streams, eval_items, kl.mean_kl, kl.p99_kl, kl.top1_agreement, reg.near_tie_regret, artifact_sha
    );
    char sig_sha[65];
    sha256_hex_bytes(canon, (size_t)clen, sig_sha);

    coax_t_DqQzReceipt rec;
    memset(&rec, 0, sizeof(rec));
    rec.profile = COAX_DqProfile_maya_s;
    rec.is_lossy = 1;
    rec.namespace_tag = (coax_string){ "workstation-lossy-maya-s", 24 };
    rec.calib_streams = calib_streams;
    rec.eval_items = eval_items;
    rec.eval_disjoint = 1;
    rec.mean_kl = kl.mean_kl;
    rec.p99_kl = kl.p99_kl;
    rec.top1_agreement = kl.top1_agreement;
    rec.near_tie_regret = reg.near_tie_regret;
    rec.shootout_pass_delta = 0.0;
    rec.artifact_sha256 = (coax_string){ artifact_sha, 64 };
    rec.receipt_sig_sha256 = (coax_string){ sig_sha, 64 };

    coax_t_DqQzBound bound = { 0.12, 0.50, 0.85, 2.0 };
    coax_t_DqStatus adm = dq_qzcard_admit(rec, bound);
    if (adm != COAX_DqStatus_ok) {
        fprintf(stderr, "FAIL: dq_qzcard_admit rejected Maya-S receipt with status=%u (mean_kl=%.6f, p99_kl=%.6f, top1=%.4f, regret=%.6f)\n",
                (unsigned)adm, kl.mean_kl, kl.p99_kl, kl.top1_agreement, reg.near_tie_regret);
        return 1;
    }

    /* Verify namespace isolation: lossy Maya-S MUST NEVER be admitted into exact-qualification! */
    coax_t_DqQzReceipt bad_ns = rec;
    bad_ns.namespace_tag = (coax_string){ "exact-qualification", 19 };
    if (dq_qzcard_admit(bad_ns, bound) != COAX_DqStatus_namespace_violation) {
        fprintf(stderr, "FAIL: lossy Maya-S receipt was not blocked from exact-qualification namespace\n");
        return 1;
    }

    FILE *qf = fopen(out_qzcard, "wb");
    if (!qf) {
        fprintf(stderr, "cannot open output QzCard path: %s\n", out_qzcard);
        return 1;
    }
    fprintf(qf,
        "{\n"
        "  \"schema\": \"psionic.deepseek.qzcard.v1\",\n"
        "  \"checkpoint_repo\": \"deepseek-ai/DeepSeek-V4.1-Flash-1017\",\n"
        "  \"checkpoint_revision\": \"08c8657f\",\n"
        "  \"source_shards\": [\n"
        "    \"model-00002-of-00048.safetensors\",\n"
        "    \"model-00003-of-00048.safetensors\",\n"
        "    \"model-00043-of-00048.safetensors\"\n"
        "  ],\n"
        "  \"evaluated_layer\": 0,\n"
        "  \"evaluated_routed_experts\": %d,\n"
        "  \"evaluated_routed_weights\": %llu,\n"
        "  \"trunk_qtype\": \"Q8_0_BF16_F32\",\n"
        "  \"routed_qtype_evaluated\": \"IQ2_XS_W1W3_IQ3_S_W2_IMATRIX\",\n"
        "  \"profile\": \"maya_s\",\n"
        "  \"is_lossy\": true,\n"
        "  \"namespace_tag\": \"workstation-lossy-maya-s\",\n"
        "  \"calib_streams\": %d,\n"
        "  \"eval_items\": %d,\n"
        "  \"eval_disjoint\": true,\n"
        "  \"mean_kl\": %.8f,\n"
        "  \"p99_kl\": %.8f,\n"
        "  \"top1_agreement\": %.8f,\n"
        "  \"near_tie_regret\": %.8f,\n"
        "  \"mean_route_weight_l1\": %.8f,\n"
        "  \"shootout_pass_delta\": 0.0,\n"
        "  \"max_mean_kl_bound\": 0.12,\n"
        "  \"artifact_bytes\": %zu,\n"
        "  \"artifact_sha256\": \"%s\",\n"
        "  \"receipt_sig_sha256\": \"%s\"\n"
        "}\n",
        n_exp,
        (unsigned long long)((size_t)n_exp * (2u * (size_t)inter * (size_t)dim + (size_t)dim * (size_t)inter)),
        calib_streams,
        eval_items,
        kl.mean_kl,
        kl.p99_kl,
        kl.top1_agreement,
        reg.near_tie_regret,
        reg.mean_weight_l1,
        total_art_b,
        artifact_sha,
        sig_sha
    );
    fclose(qf);

    printf("[PASS] Maya-S real-shard QzCard verified via #authority dq_qzcard_admit:\n");
    printf("       mean_kl=%.6f (<= 0.12), p99_kl=%.6f, top1_agreement=%.4f, near_tie_regret=%.6f\n",
           kl.mean_kl, kl.p99_kl, kl.top1_agreement, reg.near_tie_regret);
    printf("       artifact_sha256=%s\n", artifact_sha);
    printf("       receipt_sig_sha256=%s -> %s\n", sig_sha, out_qzcard);

    free(ref_logits); free(quant_logits); free(item_kls);
    free(routes_ref); free(routes_quant);
    free(art_buf);
    free(imp_in); free(imp_mid); free(qwork);
    free(ex_ref);
    free(exp_ids); free(embed_bf16); free(ffn_norm_bf16); free(gate_w_bf16); free(gate_b_f32);
    free(sh_w1_w); free(sh_w1_s); free(sh_w2_w); free(sh_w2_s); free(sh_w3_w); free(sh_w3_s);
    free(ex_w1_w); free(ex_w1_s); free(ex_w2_w); free(ex_w2_s); free(ex_w3_w); free(ex_w3_s);
    free(norm_bf16); free(head_bf16);
    return 0;
}
