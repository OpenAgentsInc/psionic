/* Firm reason: 5 (C11 live Metal 4 and optional CUDA GPU-vs-#ref_of scalar-twin differential harness across DeepSeek, Ergo, Inkling, Parakeet, and CSM with ragged tail shapes and poison canary guards) */
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(PSIONIC_TEST_METAL)
#include "metal-host.h"
#endif
#if defined(PSIONIC_TEST_CUDA)
#include "cuda-host.h"
#endif

#include "deepseek-ref.h"
#include "ergo-ref.h"
#if defined(PSIONIC_TEST_METAL)
#include "inkling-ref.h"
#endif
#if defined(PSIONIC_TEST_CUDA)
#include "inkling-cuda-ref.h"
#endif
#include "parakeet-ref.h"
#include "csm-ref.h"

#define CANARY_PAD 16

static uint32_t f32_to_bits(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u = f32_to_bits(x);
    if ((u & 0x7fffffffu) == 0u) return (uint16_t)(u >> 16);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static uint16_t f32_to_f16(float x) {
    uint32_t b = f32_to_bits(x);
    uint32_t sign = (b >> 16) & 0x8000u;
    int ex = (int)((b >> 23) & 255u) - 127;
    uint32_t m = b & 0x7fffffu;
    uint32_t h;
    if (ex >= 16) return (uint16_t)(sign | 0x7bffu);
    if (ex < -14) return (uint16_t)sign;
    h = ((uint32_t)(ex + 15) << 10) | (m >> 13);
    if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (h & 1u) != 0u)) {
        h++;
        if (h >= 0x7c00u) h = 0x7bffu;
    }
    return (uint16_t)(sign | h);
}

static float adv_f32(int seed, int idx) {
    static const float corners[8] = {
        -0.0f, 0.0f, 1.0f, -1.0f, 0.03125f, -0.0625f, 3.75f, -5.5f
    };
    int k = (seed * 31 + idx * 17) & 31;
    if (k < 8) return corners[k];
    return (float)(((seed * 73 + idx * 41) % 63) - 31) * 0.0625f;
}

static int8_t adv_s8(int seed, int idx) {
    static const int8_t corners[6] = { -128, 127, -1, 0, 1, -64 };
    int k = (seed * 19 + idx * 29) & 15;
    if (k < 6) return corners[k];
    return (int8_t)(((seed * 53 + idx * 37) % 255) - 127);
}

static char *read_text_file(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    long sz;
    char *buf;
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    buf = (char *)malloc((size_t)sz + 1u);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    buf[sz] = '\0';
    fclose(f);
    *len_out = (size_t)sz;
    return buf;
}

static void pack_q8_0_u16(int rows, int cols, int seed, uint16_t *w_out) {
    int blocks = cols / 32;
    int rhw = blocks * 17;
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < blocks; b++) {
            int hw = r * rhw + b * 17;
            float sc = 0.03125f + 0.0078125f * (float)((r + b) % 7);
            w_out[hw] = f32_to_f16(sc);
            for (int k = 0; k < 16; k++) {
                uint8_t q0 = (uint8_t)adv_s8(seed, r * cols + b * 32 + 2 * k);
                uint8_t q1 = (uint8_t)adv_s8(seed, r * cols + b * 32 + 2 * k + 1);
                w_out[hw + 1 + k] = (uint16_t)q0 | ((uint16_t)q1 << 8);
            }
        }
    }
}

static void pack_mxfp4_u16(int rows, int cols, int seed, uint16_t *w_out, uint8_t *sc_out) {
    int ng = cols / 32;
    uint8_t *wb = (uint8_t *)w_out;
    for (int r = 0; r < rows; r++) {
        for (int g = 0; g < ng; g++) {
            sc_out[r * ng + g] = (uint8_t)(124 + ((r + g) % 5));
            for (int j = 0; j < 16; j++) {
                uint8_t lo = (uint8_t)((seed + r * 13 + g * 7 + j * 3) & 15);
                uint8_t hi = (uint8_t)((seed + r * 17 + g * 11 + j * 5 + 8) & 15);
                wb[r * (cols / 2) + g * 16 + j] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
    /* Inject explicit FP4 saturation/zero corners at row 0 */
    wb[0] = 0x00u;
    wb[1] = 0xffu;
    wb[2] = 0x87u;
    wb[3] = 0x78u;
}

static int verify_canary_and_tol(
    const char *label,
    int shape_arg,
    int n_tok,
    float *gpu_padded,
    int total_len,
    const float *ref_active,
    int active_len,
    uint64_t max_ulp,
    float abs_tol,
    float rel_tol
) {
    coax_v_f32 v_pad = { gpu_padded, total_len };
    int64_t bad_idx = ref_rt_canary_check_f32(v_pad, CANARY_PAD, active_len);
    if (bad_idx != -1) {
        fprintf(stderr, "FAIL [%s] canary corrupted at padded index %lld (shape=%d n_tok=%d active=%d)\n",
                label, (long long)bad_idx, shape_arg, n_tok, active_len);
        return 0;
    }
    for (int i = 0; i < active_len; i++) {
        float ga = gpu_padded[CANARY_PAD + i];
        float re = ref_active[i];
        uint64_t u = ref_rt_ulp_diff_f32(ga, re);
        float ae = fabsf(ga - re);
        float lim = fmaxf(abs_tol, rel_tol * fabsf(re));
        if (isnan(ga) != isnan(re) || !(u <= max_ulp || ae <= lim)) {
            fprintf(stderr,
                    "FAIL [%s] GPU/ref mismatch shape=%d n_tok=%d idx=%d: gpu=%.8g (0x%08x) ref=%.8g (0x%08x) abs_err=%.4g ulp=%llu (max_ulp=%llu abs_tol=%g rel_tol=%g)\n",
                    label, shape_arg, n_tok, i,
                    ga, f32_to_bits(ga), re, f32_to_bits(re),
                    ae, (unsigned long long)u, (unsigned long long)max_ulp, abs_tol, rel_tol);
            return 0;
        }
    }
    return 1;
}

#if defined(PSIONIC_TEST_METAL)
static PmArg arg_int(int64_t v) {
    PmArg a;
    memset(&a, 0, sizeof(a));
    a.kind = PM_ARG_INT;
    a.i = v;
    return a;
}

static PmArg arg_f32(float v) {
    PmArg a;
    memset(&a, 0, sizeof(a));
    a.kind = PM_ARG_F32;
    a.f = (double)v;
    return a;
}

static PmArg arg_view(PmBuffer buf, int64_t byte_off, int64_t elem_count) {
    PmArg a;
    memset(&a, 0, sizeof(a));
    a.kind = PM_ARG_VIEW;
    a.buffer = buf;
    a.offset = byte_off;
    a.count = elem_count;
    return a;
}

static int run_one_metal(PmKernel kern, int64_t items, int lanes, int block, const PmArg *args, int argc, const char *label) {
    PmBatch batch = NULL;
    double gpu_s = 0.0;
    PmStatus st = pm_begin(&batch);
    if (st != PM_OK) {
        fprintf(stderr, "FAIL [%s] pm_begin status=%d log=%s\n", label, (int)st, pm_log());
        return 0;
    }
    st = pm_launch(batch, kern, items, lanes, block, args, argc);
    if (st != PM_OK) {
        pm_abort(batch);
        fprintf(stderr, "FAIL [%s] pm_launch status=%d log=%s\n", label, (int)st, pm_log());
        return 0;
    }
    st = pm_wait(batch, &gpu_s);
    if (st != PM_OK) {
        fprintf(stderr, "FAIL [%s] pm_wait status=%d log=%s\n", label, (int)st, pm_log());
        return 0;
    }
    return 1;
}

static PmModule load_metal_module(const char *path, const char *tag) {
    size_t len = 0;
    char *src = read_text_file(path, &len);
    PmModule mod = NULL;
    double sec = 0.0;
    PmStatus st;
    if (!src) {
        fprintf(stderr, "FAIL [%s] cannot read %s\n", tag, path);
        return NULL;
    }
    st = pm_compile(src, len, tag, &mod, &sec);
    free(src);
    if (st != PM_OK) {
        fprintf(stderr, "FAIL [%s] pm_compile(%s) status=%d: %s\n", tag, path, (int)st, pm_log());
        return NULL;
    }
    printf("  [compile] %-10s Metal 4 library ready in %.3f s\n", tag, sec);
    return mod;
}

static int test_deepseek_metal(const char *metal_path) {
    static const int shapes[5] = { 1, 7, 8, 65, 195 };
    static const int tok_modes[2] = { 1, 3 };
    static const int qtypes[2] = { 8, 100 }; /* Q8_0 and MXFP4 UE8M0 */
    const int cols = 64, max_rows = 195, max_tok = 3;
    PmModule mod = load_metal_module(metal_path, "deepseek");
    PmKernel k_rms = NULL, k_mv = NULL, k_wo = NULL, k_idx = NULL;
    PmBuffer b_w = NULL, b_sc = NULL, b_gr = NULL, b_x = NULL, b_nw = NULL, b_out = NULL;
    PmBuffer b_cs = NULL, b_iq = NULL, b_iw = NULL, b_kd = NULL, b_ks = NULL, b_sp = NULL;
    float ref_out[max_tok * 260];
    int ok = 0;

    if (!mod) return 0;
    if (pm_kernel(mod, "ds_rmsnorm_bf16", &k_rms) != PM_OK ||
        pm_kernel(mod, "ds_matvec_any", &k_mv) != PM_OK ||
        pm_kernel(mod, "ds_grouped_wo_a", &k_wo) != PM_OK ||
        pm_kernel(mod, "ds_indexer_score_grouped", &k_idx) != PM_OK) {
        fprintf(stderr, "FAIL [deepseek] pm_kernel: %s\n", pm_log());
        goto cleanup;
    }

    if (pm_alloc((size_t)(max_rows * 4 * 34 * 2), &b_w) != PM_OK ||
        pm_alloc((size_t)(max_rows * 4 * 8), &b_sc) != PM_OK ||
        pm_alloc(64 * sizeof(uint32_t), &b_gr) != PM_OK ||
        pm_alloc((size_t)(max_tok * 256) * sizeof(float), &b_x) != PM_OK ||
        pm_alloc(256 * sizeof(uint16_t), &b_nw) != PM_OK ||
        pm_alloc((size_t)(max_tok * 260 + 2 * CANARY_PAD) * sizeof(float), &b_out) != PM_OK ||
        pm_alloc(512 * sizeof(float), &b_cs) != PM_OK ||
        pm_alloc((size_t)(max_tok * 2 * 64) * sizeof(float), &b_iq) != PM_OK ||
        pm_alloc((size_t)(max_tok * 2) * sizeof(float), &b_iw) != PM_OK ||
        pm_alloc(16 * 32, &b_kd) != PM_OK ||
        pm_alloc(16 * 4, &b_ks) != PM_OK ||
        pm_alloc(4 * sizeof(int32_t), &b_sp) != PM_OK) {
        fprintf(stderr, "FAIL [deepseek] pm_alloc\n");
        goto cleanup;
    }

    {
        float *xp = (float *)pm_contents(b_x);
        uint16_t *nw = (uint16_t *)pm_contents(b_nw);
        float *outp = (float *)pm_contents(b_out);
        for (int i = 0; i < max_tok * 256; i++) xp[i] = adv_f32(11, i);
        for (int i = 0; i < 256; i++) nw[i] = f32_to_bf16(0.75f + 0.125f * (float)(i % 5));

        /* 1. ds_rmsnorm_bf16 across ragged dims (65, 195) and T=1/T=3 */
        for (int si = 3; si < 5; si++) {
            int dim = shapes[si];
            for (int ti = 0; ti < 2; ti++) {
                int nt = tok_modes[ti];
                int active = nt * dim;
                int tot = active + 2 * CANARY_PAD;
                PmArg args[4] = {
                    arg_int(dim),
                    arg_view(b_x, 0, active),
                    arg_view(b_nw, 0, dim),
                    arg_view(b_out, CANARY_PAD * 4, active)
                };
                ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                if (!run_one_metal(k_rms, nt, 256, 256, args, 4, "ds_rmsnorm_bf16")) goto cleanup;
                for (int it = 0; it < nt; it++) {
                    ref_ds_rmsnorm_bf16(it, dim, (coax_v_f32){ xp, active }, (coax_v_u16){ nw, dim }, (coax_v_f32){ ref_out, active });
                }
                if (!verify_canary_and_tol("ds_rmsnorm_bf16", dim, nt, outp, tot, ref_out, active, 65536, 1e-2f, 1e-2f)) goto cleanup;
            }
        }

        /* 2. ds_matvec_any across Q8_0 & MXFP4, M={1,7,8,65,195}, T={1,3} */
        for (int qi = 0; qi < 2; qi++) {
            int qt = qtypes[qi];
            uint16_t *wp = (uint16_t *)pm_contents(b_w);
            uint8_t *scp = (uint8_t *)pm_contents(b_sc);
            uint32_t *grp = (uint32_t *)pm_contents(b_gr);
            int w_u16_per_row = (qt == 8) ? ((cols / 32) * 17) : (cols / 4);
            if (qt == 8) pack_q8_0_u16(max_rows, cols, 23, wp);
            else pack_mxfp4_u16(max_rows, cols, 29, wp, scp);

            for (int si = 0; si < 5; si++) {
                int rows = shapes[si];
                int rg = (rows + 3) / 4;
                int w_cnt = rows * w_u16_per_row;
                int sc_cnt = (qt == 100) ? (rows * (cols / 32)) : 1;
                for (int ti = 0; ti < 2; ti++) {
                    int nt = tok_modes[ti];
                    int active = nt * rows;
                    int tot = active + 2 * CANARY_PAD;
                    int items = nt * rg;
                    PmArg args[9] = {
                        arg_int(rows), arg_int(cols), arg_int(nt), arg_int(qt),
                        arg_view(b_w, 0, w_cnt),
                        arg_view(b_sc, 0, sc_cnt),
                        arg_view(b_gr, 0, 16),
                        arg_view(b_x, 0, nt * cols),
                        arg_view(b_out, CANARY_PAD * 4, active)
                    };
                    ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                    if (!run_one_metal(k_mv, items, 128, 128, args, 9, "ds_matvec_any")) goto cleanup;
                    for (int it = 0; it < items; it++) {
                        ref_ds_matvec_any(it, rows, cols, nt, qt,
                                          (coax_v_u16){ wp, w_cnt },
                                          (coax_v_u8){ scp, sc_cnt },
                                          (coax_v_u32){ grp, 16 },
                                          (coax_v_f32){ xp, nt * cols },
                                          (coax_v_f32){ ref_out, active });
                    }
                    if (!verify_canary_and_tol("ds_matvec_any", rows, nt, outp, tot, ref_out, active, 32, 1e-4f, 1e-4f)) goto cleanup;
                }
            }
        }

        /* 3. ds_grouped_wo_a across ragged o_lora={1,7,8,65}, o_groups=2, T={1,3} */
        {
            uint16_t *wp = (uint16_t *)pm_contents(b_w);
            uint8_t *scp = (uint8_t *)pm_contents(b_sc);
            uint32_t *grp = (uint32_t *)pm_contents(b_gr);
            const int o_groups = 2, g_dim = 32;
            pack_mxfp4_u16(o_groups * 65, g_dim, 41, wp, scp);
            for (int si = 0; si < 4; si++) {
                int o_lora = shapes[si];
                int rows = o_groups * o_lora;
                int rg_per_grp = (o_lora + 3) / 4;
                int w_cnt = rows * (g_dim / 4);
                int sc_cnt = rows * (g_dim / 32);
                for (int ti = 0; ti < 2; ti++) {
                    int nt = tok_modes[ti];
                    int active = nt * rows;
                    int tot = active + 2 * CANARY_PAD;
                    int items = ((nt + 7) / 8) * o_groups * rg_per_grp;
                    PmArg args[11] = {
                        arg_int(o_groups), arg_int(o_lora), arg_int(g_dim), arg_int(nt), arg_int(0), arg_int(100),
                        arg_view(b_w, 0, w_cnt),
                        arg_view(b_sc, 0, sc_cnt),
                        arg_view(b_gr, 0, 16),
                        arg_view(b_x, 0, nt * o_groups * g_dim),
                        arg_view(b_out, CANARY_PAD * 4, active)
                    };
                    ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                    if (!run_one_metal(k_wo, items, 128, 128, args, 11, "ds_grouped_wo_a")) goto cleanup;
                    for (int it = 0; it < items; it++) {
                        ref_ds_grouped_wo_a(it, o_groups, o_lora, g_dim, nt, 0, 100,
                                            (coax_v_u16){ wp, w_cnt },
                                            (coax_v_u8){ scp, sc_cnt },
                                            (coax_v_u32){ grp, 16 },
                                            (coax_v_f32){ xp, nt * o_groups * g_dim },
                                            (coax_v_f32){ ref_out, active });
                    }
                    if (!verify_canary_and_tol("ds_grouped_wo_a", o_lora, nt, outp, tot, ref_out, active, 32, 1e-4f, 1e-4f)) goto cleanup;
                }
            }
        }

        /* 4. ds_indexer_score_grouped across T={1,3} (partial vis_q < comp_cap + canary guards) */
        {
            const int idx_heads = 2, idx_dim = 64, rope_dim = 32, comp_cap = 8, pos_base = 11;
            float *cs = (float *)pm_contents(b_cs);
            float *iq = (float *)pm_contents(b_iq);
            float *iw = (float *)pm_contents(b_iw);
            uint8_t *kd = (uint8_t *)pm_contents(b_kd);
            uint8_t *ks = (uint8_t *)pm_contents(b_ks);
            int32_t *sp = (int32_t *)pm_contents(b_sp);
            sp[0] = pos_base;
            for (int p = 0; p < 16; p++) {
                for (int j = 0; j < 16; j++) {
                    cs[p * 32 + 2 * j] = cosf(0.1f * (float)(p + j));
                    cs[p * 32 + 2 * j + 1] = sinf(0.1f * (float)(p + j));
                }
            }
            for (int i = 0; i < max_tok * idx_heads * idx_dim; i++) iq[i] = adv_f32(53, i);
            for (int i = 0; i < max_tok * idx_heads; i++) iw[i] = 0.5f + 0.25f * (float)(i % 3);
            for (int i = 0; i < comp_cap * (idx_dim / 2); i++) kd[i] = (uint8_t)((i * 37 + 0x21) & 255);
            for (int i = 0; i < comp_cap * (idx_dim / 32); i++) ks[i] = (uint8_t)(125 + (i % 3));

            for (int ti = 0; ti < 2; ti++) {
                int nt = tok_modes[ti];
                int active = nt * comp_cap;
                int tot = active + 2 * CANARY_PAD;
                PmArg args[14] = {
                    arg_int(nt), arg_int(pos_base), arg_int(2),
                    arg_int(idx_heads), arg_int(idx_dim), arg_int(rope_dim), arg_int(comp_cap),
                    arg_view(b_cs, 0, 512),
                    arg_view(b_iq, 0, nt * idx_heads * idx_dim),
                    arg_view(b_iw, 0, nt * idx_heads),
                    arg_view(b_kd, 0, comp_cap * 32),
                    arg_view(b_ks, 0, comp_cap * 2),
                    arg_view(b_out, CANARY_PAD * 4, active),
                    arg_view(b_sp, 0, 4)
                };
                ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                for (int i = 0; i < active; i++) {
                    outp[CANARY_PAD + i] = -1234.5f;
                    ref_out[i] = -1234.5f;
                }
                if (!run_one_metal(k_idx, 1, 256, 256, args, 14, "ds_indexer_score_grouped")) goto cleanup;
                ref_ds_indexer_score_grouped(0, nt, pos_base, 2, idx_heads, idx_dim, rope_dim, comp_cap,
                                             (coax_v_f32){ cs, 512 },
                                             (coax_v_f32){ iq, nt * idx_heads * idx_dim },
                                             (coax_v_f32){ iw, nt * idx_heads },
                                             (coax_v_u8){ kd, comp_cap * 32 },
                                             (coax_v_u8){ ks, comp_cap * 2 },
                                             (coax_v_f32){ ref_out, active },
                                             (coax_v_s32){ sp, 4 });
                if (!verify_canary_and_tol("ds_indexer_score_grouped", comp_cap, nt, outp, tot, ref_out, active, 65536, 1e-2f, 1e-2f)) goto cleanup;
            }
        }
    }

    printf("  [PASS] DeepSeek Metal 4 GPU vs #ref_of twins (ds_rmsnorm_bf16, ds_matvec_any Q8_0/MXFP4, ds_grouped_wo_a, ds_indexer_score_grouped)\n");
    ok = 1;

cleanup:
    if (b_sp) pm_free(b_sp);
    if (b_ks) pm_free(b_ks);
    if (b_kd) pm_free(b_kd);
    if (b_iw) pm_free(b_iw);
    if (b_iq) pm_free(b_iq);
    if (b_cs) pm_free(b_cs);
    if (b_out) pm_free(b_out);
    if (b_nw) pm_free(b_nw);
    if (b_x) pm_free(b_x);
    if (b_gr) pm_free(b_gr);
    if (b_sc) pm_free(b_sc);
    if (b_w) pm_free(b_w);
    if (k_idx) pm_kernel_free(k_idx);
    if (k_wo) pm_kernel_free(k_wo);
    if (k_mv) pm_kernel_free(k_mv);
    if (k_rms) pm_kernel_free(k_rms);
    if (mod) pm_unload(mod);
    return ok;
}

static int test_ergo_metal(const char *metal_path) {
    static const int shapes[5] = { 1, 7, 8, 65, 195 };
    static const int tok_modes[2] = { 1, 3 };
    const int cols = 64, max_rows = 195, max_tok = 3;
    PmModule mod = load_metal_module(metal_path, "ergo");
    PmKernel k_mm = NULL, k_q8 = NULL, k_any = NULL, k_rg = NULL;
    PmBuffer b_wbf = NULL, b_wq8 = NULL, b_wmx = NULL, b_sc = NULL, b_gr = NULL;
    PmBuffer b_x = NULL, b_nw = NULL, b_rs = NULL, b_out = NULL;
    float ref_out[max_tok * max_rows];
    int ok = 0;

    if (!mod) return 0;
    if (pm_kernel(mod, "er_mm_bf16_64x128", &k_mm) != PM_OK ||
        pm_kernel(mod, "er_q8_matvec_nb", &k_q8) != PM_OK ||
        pm_kernel(mod, "er_any_matvec_nb", &k_any) != PM_OK ||
        pm_kernel(mod, "er_rmsnorm_gate_batch", &k_rg) != PM_OK) {
        fprintf(stderr, "FAIL [ergo] pm_kernel: %s\n", pm_log());
        goto cleanup;
    }

    if (pm_alloc((size_t)(max_rows * (cols / 2)) * sizeof(uint32_t), &b_wbf) != PM_OK ||
        pm_alloc((size_t)(max_rows * (cols / 32) * 17) * sizeof(uint16_t), &b_wq8) != PM_OK ||
        pm_alloc((size_t)(max_rows * (cols / 4)) * sizeof(uint16_t), &b_wmx) != PM_OK ||
        pm_alloc((size_t)(max_rows * (cols / 32) + 2) * sizeof(uint16_t), &b_sc) != PM_OK ||
        pm_alloc(16 * sizeof(uint32_t), &b_gr) != PM_OK ||
        pm_alloc((size_t)(max_tok * max_rows) * sizeof(float), &b_x) != PM_OK ||
        pm_alloc(max_rows * sizeof(float), &b_nw) != PM_OK ||
        pm_alloc(max_rows * sizeof(float), &b_rs) != PM_OK ||
        pm_alloc((size_t)(max_tok * max_rows + 2 * CANARY_PAD) * sizeof(float), &b_out) != PM_OK) {
        fprintf(stderr, "FAIL [ergo] pm_alloc\n");
        goto cleanup;
    }

    {
        uint32_t *wbf = (uint32_t *)pm_contents(b_wbf);
        uint16_t *wq8 = (uint16_t *)pm_contents(b_wq8);
        uint16_t *wmx = (uint16_t *)pm_contents(b_wmx);
        uint16_t *sc16 = (uint16_t *)pm_contents(b_sc);
        uint32_t *grp = (uint32_t *)pm_contents(b_gr);
        float *xp = (float *)pm_contents(b_x);
        float *nw = (float *)pm_contents(b_nw);
        float *rs = (float *)pm_contents(b_rs);
        float *outp = (float *)pm_contents(b_out);

        for (int i = 0; i < max_rows * (cols / 2); i++) {
            uint16_t lo = f32_to_bf16(adv_f32(61, 2 * i));
            uint16_t hi = f32_to_bf16(adv_f32(61, 2 * i + 1));
            wbf[i] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        pack_q8_0_u16(max_rows, cols, 67, wq8);
        pack_mxfp4_u16(max_rows, cols, 71, wmx, (uint8_t *)sc16);
        for (int i = 0; i < max_tok * max_rows; i++) xp[i] = adv_f32(73, i);
        for (int i = 0; i < max_rows; i++) {
            nw[i] = 0.875f + 0.125f * (float)(i % 4);
            rs[i] = 0.25f * (float)((i % 5) - 2);
        }

        for (int si = 0; si < 5; si++) {
            int rows = shapes[si];
            for (int ti = 0; ti < 2; ti++) {
                int nt = tok_modes[ti];
                int active = nt * rows;
                int tot = active + 2 * CANARY_PAD;

                /* 1. er_mm_bf16_64x128 (Metal 4 MPPTensorOpsMatMul2d) */
                {
                    int r_tiles = (rows + 127) / 128;
                    int items = ((nt + 63) / 64) * r_tiles;
                    int w_cnt = rows * (cols / 2);
                    PmArg args[6] = {
                        arg_int(rows), arg_int(cols), arg_int(nt),
                        arg_view(b_wbf, 0, w_cnt),
                        arg_view(b_x, 0, nt * cols),
                        arg_view(b_out, CANARY_PAD * 4, active)
                    };
                    ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                    if (!run_one_metal(k_mm, items, 256, 256, args, 6, "er_mm_bf16_64x128")) goto cleanup;
                    for (int it = 0; it < items; it++) {
                        ref_er_mm_bf16_64x128(it, rows, cols, nt,
                                              (coax_v_u32){ wbf, w_cnt },
                                              (coax_v_f32){ xp, nt * cols },
                                              (coax_v_f32){ ref_out, active });
                    }
                    if (!verify_canary_and_tol("er_mm_bf16_64x128", rows, nt, outp, tot, ref_out, active, 32, 1e-3f, 1e-3f)) goto cleanup;
                }

                /* 2. er_q8_matvec_nb */
                {
                    int items = (rows + 7) / 8;
                    int w_cnt = rows * (cols / 32) * 17;
                    PmArg args[9] = {
                        arg_int(rows), arg_int(cols), arg_int(0), arg_int(cols), arg_int(nt), arg_int(0),
                        arg_view(b_wq8, 0, w_cnt),
                        arg_view(b_x, 0, nt * cols),
                        arg_view(b_out, CANARY_PAD * 4, active)
                    };
                    ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                    if (!run_one_metal(k_q8, items, 128, 128, args, 9, "er_q8_matvec_nb")) goto cleanup;
                    for (int it = 0; it < items; it++) {
                        ref_er_q8_matvec_nb(it, rows, cols, 0, cols, nt, 0,
                                            (coax_v_u16){ wq8, w_cnt },
                                            (coax_v_f32){ xp, nt * cols },
                                            (coax_v_f32){ ref_out, active });
                    }
                    if (!verify_canary_and_tol("er_q8_matvec_nb", rows, nt, outp, tot, ref_out, active, 32, 1e-3f, 1e-3f)) goto cleanup;
                }

                /* 3. er_any_matvec_nb (MXFP4 qtype=100) */
                {
                    int items = (rows + 3) / 4;
                    int w_cnt = rows * (cols / 4);
                    int sc_cnt = (rows * (cols / 32) + 1) / 2;
                    PmArg args[9] = {
                        arg_int(rows), arg_int(cols), arg_int(nt), arg_int(100),
                        arg_view(b_wmx, 0, w_cnt),
                        arg_view(b_sc, 0, sc_cnt),
                        arg_view(b_gr, 0, 16),
                        arg_view(b_x, 0, nt * cols),
                        arg_view(b_out, CANARY_PAD * 4, active)
                    };
                    ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                    if (!run_one_metal(k_any, items, 128, 128, args, 9, "er_any_matvec_nb")) goto cleanup;
                    for (int it = 0; it < items; it++) {
                        ref_er_any_matvec_nb(it, rows, cols, nt, 100,
                                             (coax_v_u16){ wmx, w_cnt },
                                             (coax_v_u16){ sc16, sc_cnt },
                                             (coax_v_u32){ grp, 16 },
                                             (coax_v_f32){ xp, nt * cols },
                                             (coax_v_f32){ ref_out, active });
                    }
                    if (!verify_canary_and_tol("er_any_matvec_nb", rows, nt, outp, tot, ref_out, active, 32, 1e-3f, 1e-3f)) goto cleanup;
                }
            }
        }

        /* 4. er_rmsnorm_gate_batch on ragged dims (65, 195) */
        for (int si = 3; si < 5; si++) {
            int dim = shapes[si];
            for (int ti = 0; ti < 2; ti++) {
                int nt = tok_modes[ti];
                int active = nt * dim;
                int tot = active + 2 * CANARY_PAD;
                PmArg args[6] = {
                    arg_int(dim), arg_f32(1e-6f),
                    arg_view(b_x, 0, active),
                    arg_view(b_nw, 0, dim),
                    arg_view(b_rs, 0, dim),
                    arg_view(b_out, CANARY_PAD * 4, active)
                };
                ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                for (int i = 0; i < active; i++) {
                    float init_v = adv_f32(79, i);
                    outp[CANARY_PAD + i] = init_v;
                    ref_out[i] = init_v;
                }
                if (!run_one_metal(k_rg, nt, 256, 256, args, 6, "er_rmsnorm_gate_batch")) goto cleanup;
                for (int it = 0; it < nt; it++) {
                    ref_er_rmsnorm_gate_batch(it, dim, 1e-6f,
                                              (coax_v_f32){ xp, active },
                                              (coax_v_f32){ nw, dim },
                                              (coax_v_f32){ rs, dim },
                                              (coax_v_f32){ ref_out, active });
                }
                if (!verify_canary_and_tol("er_rmsnorm_gate_batch", dim, nt, outp, tot, ref_out, active, 16, 1e-4f, 1e-4f)) goto cleanup;
            }
        }
    }

    printf("  [PASS] Ergo Metal 4 GPU vs #ref_of twins (er_mm_bf16_64x128, er_q8_matvec_nb, er_any_matvec_nb MXFP4, er_rmsnorm_gate_batch)\n");
    ok = 1;

cleanup:
    if (b_out) pm_free(b_out);
    if (b_rs) pm_free(b_rs);
    if (b_nw) pm_free(b_nw);
    if (b_x) pm_free(b_x);
    if (b_gr) pm_free(b_gr);
    if (b_sc) pm_free(b_sc);
    if (b_wmx) pm_free(b_wmx);
    if (b_wq8) pm_free(b_wq8);
    if (b_wbf) pm_free(b_wbf);
    if (k_rg) pm_kernel_free(k_rg);
    if (k_any) pm_kernel_free(k_any);
    if (k_q8) pm_kernel_free(k_q8);
    if (k_mm) pm_kernel_free(k_mm);
    if (mod) pm_unload(mod);
    return ok;
}

static int test_inkling_metal(const char *metal_path) {
    static const int shapes[5] = { 1, 7, 8, 65, 195 };
    static const int tok_modes[2] = { 1, 3 };
    const int cols = 64, max_rows = 195, max_tok = 3, rank = 8;
    PmModule mod = load_metal_module(metal_path, "inkling");
    PmKernel k_mm = NULL, k_q8 = NULL, k_q4s = NULL, k_gf = NULL;
    PmBuffer b_wbf = NULL, b_wq8 = NULL, b_qs = NULL, b_ds = NULL, b_wgf = NULL;
    PmBuffer b_xbf = NULL, b_xf = NULL, b_gate = NULL, b_cur = NULL, b_msg = NULL, b_out = NULL;
    float ref_out[max_tok * max_rows];
    int ok = 0;

    if (!mod) return 0;
    if (pm_kernel(mod, "ink_mm_bf16", &k_mm) != PM_OK ||
        pm_kernel(mod, "ink_dv_q8", &k_q8) != PM_OK ||
        pm_kernel(mod, "ink_dv_q4s_nb", &k_q4s) != PM_OK ||
        pm_kernel(mod, "ink_ctrl_up_apply_gf", &k_gf) != PM_OK) {
        fprintf(stderr, "FAIL [inkling] pm_kernel: %s\n", pm_log());
        goto cleanup;
    }

    if (pm_alloc((size_t)(max_rows * (cols / 2)) * sizeof(uint32_t), &b_wbf) != PM_OK ||
        pm_alloc((size_t)(max_rows * (cols / 32) * 17) * sizeof(uint16_t), &b_wq8) != PM_OK ||
        pm_alloc((size_t)(max_rows * (cols / 32) * 4) * sizeof(uint32_t), &b_qs) != PM_OK ||
        pm_alloc((size_t)(max_rows * (cols / 32)) * sizeof(uint16_t), &b_ds) != PM_OK ||
        pm_alloc((size_t)(rank * max_rows) * sizeof(uint32_t), &b_wgf) != PM_OK ||
        pm_alloc((size_t)(max_tok * cols) * sizeof(uint16_t), &b_xbf) != PM_OK ||
        pm_alloc((size_t)(max_tok * cols) * sizeof(float), &b_xf) != PM_OK ||
        pm_alloc(rank * sizeof(float), &b_gate) != PM_OK ||
        pm_alloc(max_rows * sizeof(float), &b_cur) != PM_OK ||
        pm_alloc(max_rows * sizeof(float), &b_msg) != PM_OK ||
        pm_alloc((size_t)(max_tok * max_rows + 2 * CANARY_PAD) * sizeof(float), &b_out) != PM_OK) {
        fprintf(stderr, "FAIL [inkling] pm_alloc\n");
        goto cleanup;
    }

    {
        uint32_t *wbf = (uint32_t *)pm_contents(b_wbf);
        uint16_t *wq8 = (uint16_t *)pm_contents(b_wq8);
        uint32_t *qs = (uint32_t *)pm_contents(b_qs);
        uint16_t *ds = (uint16_t *)pm_contents(b_ds);
        uint32_t *wgf = (uint32_t *)pm_contents(b_wgf);
        uint16_t *xbf = (uint16_t *)pm_contents(b_xbf);
        float *xf = (float *)pm_contents(b_xf);
        float *gate = (float *)pm_contents(b_gate);
        float *cur = (float *)pm_contents(b_cur);
        float *msg = (float *)pm_contents(b_msg);
        float *outp = (float *)pm_contents(b_out);

        for (int i = 0; i < max_rows * (cols / 2); i++) {
            uint16_t lo = f32_to_bf16(adv_f32(83, 2 * i));
            uint16_t hi = f32_to_bf16(adv_f32(83, 2 * i + 1));
            wbf[i] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        pack_q8_0_u16(max_rows, cols, 89, wq8);
        for (int i = 0; i < max_rows * (cols / 32) * 4; i++) {
            qs[i] = ((uint32_t)(i * 0x13579bdfu)) ^ 0x877800ffu;
        }
        for (int i = 0; i < max_rows * (cols / 32); i++) {
            ds[i] = f32_to_f16(0.03125f + 0.015625f * (float)(i % 5));
        }
        for (int i = 0; i < rank * max_rows; i++) {
            uint16_t g16 = f32_to_f16(adv_f32(97, 2 * i) * 0.25f);
            uint16_t f16 = f32_to_f16(adv_f32(97, 2 * i + 1) * 0.25f);
            wgf[i] = (uint32_t)g16 | ((uint32_t)f16 << 16);
        }
        for (int i = 0; i < max_tok * cols; i++) {
            xf[i] = adv_f32(101, i);
            xbf[i] = f32_to_bf16(xf[i]);
        }
        for (int i = 0; i < rank; i++) gate[i] = adv_f32(103, i) * 0.25f;
        for (int i = 0; i < max_rows; i++) {
            cur[i] = adv_f32(107, i);
            msg[i] = adv_f32(109, i);
        }

        for (int si = 0; si < 5; si++) {
            int rows = shapes[si];
            for (int ti = 0; ti < 2; ti++) {
                int nt = tok_modes[ti];
                int active = nt * rows;
                int tot = active + 2 * CANARY_PAD;

                /* 1. ink_mm_bf16 (Metal 4 MPPTensorOpsMatMul2d) */
                {
                    int r_tiles = (rows + 127) / 128;
                    int items = ((nt + 63) / 64) * r_tiles;
                    int w_cnt = rows * (cols / 2);
                    PmArg args[6] = {
                        arg_int(rows), arg_int(cols), arg_int(nt),
                        arg_view(b_wbf, 0, w_cnt),
                        arg_view(b_xbf, 0, nt * cols),
                        arg_view(b_out, CANARY_PAD * 4, active)
                    };
                    ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                    if (!run_one_metal(k_mm, items, 256, 256, args, 6, "ink_mm_bf16")) goto cleanup;
                    for (int it = 0; it < items; it++) {
                        ref_ink_mm_bf16(it, rows, cols, nt,
                                        (coax_v_u32){ wbf, w_cnt },
                                        (coax_v_u16){ xbf, nt * cols },
                                        (coax_v_f32){ ref_out, active });
                    }
                    if (!verify_canary_and_tol("ink_mm_bf16", rows, nt, outp, tot, ref_out, active, 16, 1e-3f, 1e-3f)) goto cleanup;
                }

                /* 2. ink_dv_q4s_nb */
                {
                    int items = (rows + 7) / 8;
                    int qs_cnt = rows * (cols / 32) * 4;
                    int ds_cnt = rows * (cols / 32);
                    PmArg args[11] = {
                        arg_int(rows), arg_int(cols), arg_int(nt),
                        arg_int(0), arg_int(0), arg_int(0), arg_f32(0.0f),
                        arg_view(b_qs, 0, qs_cnt),
                        arg_view(b_ds, 0, ds_cnt),
                        arg_view(b_xf, 0, nt * cols),
                        arg_view(b_out, CANARY_PAD * 4, active)
                    };
                    ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                    if (!run_one_metal(k_q4s, items, 128, 128, args, 11, "ink_dv_q4s_nb")) goto cleanup;
                    for (int it = 0; it < items; it++) {
                        ref_ink_dv_q4s_nb(it, rows, cols, nt, 0, 0, 0, 0.0f,
                                          (coax_v_u32){ qs, qs_cnt },
                                          (coax_v_u16){ ds, ds_cnt },
                                          (coax_v_f32){ xf, nt * cols },
                                          (coax_v_f32){ ref_out, active });
                    }
                    if (!verify_canary_and_tol("ink_dv_q4s_nb", rows, nt, outp, tot, ref_out, active, 16384, 5e-3f, 5e-3f)) goto cleanup;
                }
            }

            /* 3. ink_dv_q8 (single-token Warp-32 simd_sum) */
            {
                int items = (rows + 1) / 2;
                int w_cnt = rows * (cols / 32) * 17;
                int tot = rows + 2 * CANARY_PAD;
                PmArg args[6] = {
                    arg_int(rows), arg_int(cols), arg_int(0),
                    arg_view(b_wq8, 0, w_cnt),
                    arg_view(b_xf, 0, cols),
                    arg_view(b_out, CANARY_PAD * 4, rows)
                };
                ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                if (!run_one_metal(k_q8, items, 32, 32, args, 6, "ink_dv_q8")) goto cleanup;
                for (int it = 0; it < items; it++) {
                    ref_ink_dv_q8(it, rows, cols, 0,
                                  (coax_v_u16){ wq8, w_cnt },
                                  (coax_v_f32){ xf, cols },
                                  (coax_v_f32){ ref_out, rows });
                }
                if (!verify_canary_and_tol("ink_dv_q8", rows, 1, outp, tot, ref_out, rows, 32, 1e-3f, 1e-3f)) goto cleanup;
            }

            /* 4. ink_ctrl_up_apply_gf across ragged dim={1,7,8,65,195} */
            {
                int items = (rows + 63) / 64;
                int w_cnt = rank * rows;
                int tot = rows + 2 * CANARY_PAD;
                PmArg args[7] = {
                    arg_int(rows), arg_int(rank),
                    arg_view(b_wgf, 0, w_cnt),
                    arg_view(b_gate, 0, rank),
                    arg_view(b_cur, 0, rows),
                    arg_view(b_msg, 0, rows),
                    arg_view(b_out, CANARY_PAD * 4, rows)
                };
                ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                if (!run_one_metal(k_gf, items, 32, 32, args, 7, "ink_ctrl_up_apply_gf")) goto cleanup;
                for (int it = 0; it < items; it++) {
                    ref_ink_ctrl_up_apply_gf(it, rows, rank,
                                             (coax_v_u32){ wgf, w_cnt },
                                             (coax_v_f32){ gate, rank },
                                             (coax_v_f32){ cur, rows },
                                             (coax_v_f32){ msg, rows },
                                             (coax_v_f32){ ref_out, rows });
                }
                if (!verify_canary_and_tol("ink_ctrl_up_apply_gf", rows, 1, outp, tot, ref_out, rows, 32, 1e-3f, 1e-3f)) goto cleanup;
            }
        }
    }

    printf("  [PASS] Inkling Metal 4 GPU vs #ref_of twins (ink_mm_bf16, ink_dv_q4s_nb, ink_dv_q8, ink_ctrl_up_apply_gf)\n");
    ok = 1;

cleanup:
    if (b_out) pm_free(b_out);
    if (b_msg) pm_free(b_msg);
    if (b_cur) pm_free(b_cur);
    if (b_gate) pm_free(b_gate);
    if (b_xf) pm_free(b_xf);
    if (b_xbf) pm_free(b_xbf);
    if (b_wgf) pm_free(b_wgf);
    if (b_ds) pm_free(b_ds);
    if (b_qs) pm_free(b_qs);
    if (b_wq8) pm_free(b_wq8);
    if (b_wbf) pm_free(b_wbf);
    if (k_gf) pm_kernel_free(k_gf);
    if (k_q4s) pm_kernel_free(k_q4s);
    if (k_q8) pm_kernel_free(k_q8);
    if (k_mm) pm_kernel_free(k_mm);
    if (mod) pm_unload(mod);
    return ok;
}

static int test_parakeet_metal(const char *metal_path) {
    static const int shapes[5] = { 1, 7, 8, 65, 195 };
    PmModule mod = load_metal_module(metal_path, "parakeet");
    PmKernel k_dwbn = NULL, k_glu = NULL, k_att = NULL;
    PmBuffer b_x = NULL, b_w = NULL, b_b = NULL, b_bn = NULL;
    PmBuffer b_q = NULL, b_k = NULL, b_v = NULL, b_p = NULL, b_out = NULL;
    float ref_out[4096];
    int ok = 0;

    if (!mod) return 0;
    if (pm_kernel(mod, "pkd_dwbn", &k_dwbn) != PM_OK ||
        pm_kernel(mod, "pkd_glu", &k_glu) != PM_OK ||
        pm_kernel(mod, "pkd_attend", &k_att) != PM_OK) {
        fprintf(stderr, "FAIL [parakeet] pm_kernel: %s\n", pm_log());
        goto cleanup;
    }

    if (pm_alloc(4096 * sizeof(float), &b_x) != PM_OK ||
        pm_alloc(2048 * sizeof(float), &b_w) != PM_OK ||
        pm_alloc(512 * sizeof(float), &b_b) != PM_OK ||
        pm_alloc(1024 * sizeof(float), &b_bn) != PM_OK ||
        pm_alloc(2048 * sizeof(float), &b_q) != PM_OK ||
        pm_alloc(2048 * sizeof(float), &b_k) != PM_OK ||
        pm_alloc(2048 * sizeof(float), &b_v) != PM_OK ||
        pm_alloc(4096 * sizeof(float), &b_p) != PM_OK ||
        pm_alloc((4096 + 2 * CANARY_PAD) * sizeof(float), &b_out) != PM_OK) {
        fprintf(stderr, "FAIL [parakeet] pm_alloc\n");
        goto cleanup;
    }

    {
        float *xp = (float *)pm_contents(b_x);
        float *wp = (float *)pm_contents(b_w);
        float *bp = (float *)pm_contents(b_b);
        float *bnp = (float *)pm_contents(b_bn);
        float *qp = (float *)pm_contents(b_q);
        float *kp = (float *)pm_contents(b_k);
        float *vp = (float *)pm_contents(b_v);
        float *pp = (float *)pm_contents(b_p);
        float *outp = (float *)pm_contents(b_out);

        for (int i = 0; i < 4096; i++) {
            xp[i] = adv_f32(113, i) * 0.5f;
            pp[i] = adv_f32(127, i) * 0.25f;
        }
        for (int i = 0; i < 2048; i++) {
            wp[i] = adv_f32(131, i) * 0.25f;
            qp[i] = adv_f32(137, i) * 0.25f;
            kp[i] = adv_f32(139, i) * 0.25f;
            vp[i] = adv_f32(149, i) * 0.25f;
        }
        for (int i = 0; i < 256; i++) {
            bp[i] = adv_f32(151, i) * 0.125f;
            bnp[i] = 0.1f * (float)((i % 5) - 2);
            bnp[256 + i] = 0.5f + 0.25f * (float)(i % 4);
            bnp[512 + i] = 0.75f + 0.125f * (float)(i % 3);
            bnp[768 + i] = -0.05f * (float)(i % 4);
        }

        /* 1. pkd_dwbn & pkd_glu across ragged channels d={1,7,8,65,195} and tokens={1,3} */
        for (int si = 0; si < 5; si++) {
            int d = shapes[si];
            for (int ti = 0; ti < 2; ti++) {
                int tok = (ti == 0) ? 1 : 3;
                int active = tok * d;
                int tot = active + 2 * CANARY_PAD;
                const int kw = 5;

                /* Set per-d bn slices cleanly [mean(d), var(d), gamma(d), beta(d)] */
                for (int c = 0; c < d; c++) {
                    bnp[c] = 0.1f * (float)((c % 5) - 2);
                    bnp[d + c] = 0.5f + 0.25f * (float)(c % 4);
                    bnp[2 * d + c] = 0.75f + 0.125f * (float)(c % 3);
                    bnp[3 * d + c] = -0.05f * (float)(c % 4);
                }

                {
                    PmArg args[8] = {
                        arg_int(tok), arg_int(d), arg_int(kw),
                        arg_view(b_x, 0, active),
                        arg_view(b_w, 0, d * kw),
                        arg_view(b_b, 0, d),
                        arg_view(b_bn, 0, 4 * d),
                        arg_view(b_out, CANARY_PAD * 4, active)
                    };
                    ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                    if (!run_one_metal(k_dwbn, active, 1, 64, args, 8, "pkd_dwbn")) goto cleanup;
                    for (int it = 0; it < active; it++) {
                        ref_pkd_dwbn(it, tok, d, kw,
                                     (coax_v_f32){ xp, active },
                                     (coax_v_f32){ wp, d * kw },
                                     (coax_v_f32){ bp, d },
                                     (coax_v_f32){ bnp, 4 * d },
                                     (coax_v_f32){ ref_out, active });
                    }
                    if (!verify_canary_and_tol("pkd_dwbn", d, tok, outp, tot, ref_out, active, 16, 1e-4f, 1e-4f)) goto cleanup;
                }

                {
                    PmArg args[3] = {
                        arg_int(d),
                        arg_view(b_x, 0, 2 * active),
                        arg_view(b_out, CANARY_PAD * 4, active)
                    };
                    ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                    if (!run_one_metal(k_glu, active, 1, 64, args, 3, "pkd_glu")) goto cleanup;
                    for (int it = 0; it < active; it++) {
                        ref_pkd_glu(it, d, (coax_v_f32){ xp, 2 * active }, (coax_v_f32){ ref_out, active });
                    }
                    if (!verify_canary_and_tol("pkd_glu", d, tok, outp, tot, ref_out, active, 8, 1e-5f, 1e-5f)) goto cleanup;
                }
            }
        }

        /* 2. pkd_attend across ragged frame counts n={1,7,8} */
        {
            static const int n_list[3] = { 1, 7, 8 };
            const int heads = 2, d = 32;
            for (int ni = 0; ni < 3; ni++) {
                int n = n_list[ni];
                int items = heads * n;
                int active = n * d;
                int tot = active + 2 * CANARY_PAD;
                int plen = (2 * n - 1) * d;
                PmArg args[11] = {
                    arg_int(n), arg_int(d), arg_int(heads), arg_int(0), arg_int(d),
                    arg_view(b_q, 0, active),
                    arg_view(b_k, 0, active),
                    arg_view(b_v, 0, active),
                    arg_view(b_p, 0, plen),
                    arg_view(b_w, 0, 2 * d),
                    arg_view(b_out, CANARY_PAD * 4, active)
                };
                ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                if (!run_one_metal(k_att, items, 1, 64, args, 11, "pkd_attend")) goto cleanup;
                for (int it = 0; it < items; it++) {
                    ref_pkd_attend(it, n, d, heads, 0, d,
                                   (coax_v_f32){ qp, active },
                                   (coax_v_f32){ kp, active },
                                   (coax_v_f32){ vp, active },
                                   (coax_v_f32){ pp, plen },
                                   (coax_v_f32){ wp, 2 * d },
                                   (coax_v_f32){ ref_out, active });
                }
                if (!verify_canary_and_tol("pkd_attend", n, 1, outp, tot, ref_out, active, 32, 1e-4f, 1e-4f)) goto cleanup;
            }
        }
    }

    printf("  [PASS] Parakeet Metal 4 GPU vs #ref_of twins (pkd_dwbn, pkd_glu, pkd_attend)\n");
    ok = 1;

cleanup:
    if (b_out) pm_free(b_out);
    if (b_p) pm_free(b_p);
    if (b_v) pm_free(b_v);
    if (b_k) pm_free(b_k);
    if (b_q) pm_free(b_q);
    if (b_bn) pm_free(b_bn);
    if (b_b) pm_free(b_b);
    if (b_w) pm_free(b_w);
    if (b_x) pm_free(b_x);
    if (k_att) pm_kernel_free(k_att);
    if (k_glu) pm_kernel_free(k_glu);
    if (k_dwbn) pm_kernel_free(k_dwbn);
    if (mod) pm_unload(mod);
    return ok;
}

static int test_csm_metal(const char *metal_path) {
    static const int shapes[5] = { 1, 7, 8, 65, 195 };
    static const int tok_modes[2] = { 1, 3 };
    const int cols = 64, max_rows = 195, max_tok = 3;
    PmModule mod = load_metal_module(metal_path, "csm");
    PmKernel k_gemm = NULL, k_mvbf = NULL, k_mvq8 = NULL, k_gqa = NULL, k_c1d = NULL, k_ct1d = NULL;
    PmBuffer b_wbf = NULL, b_wq8 = NULL, b_x = NULL, b_wf = NULL, b_bf = NULL;
    PmBuffer b_q = NULL, b_kc = NULL, b_vc = NULL, b_ctx = NULL, b_out = NULL;
    float ref_out[max_tok * max_rows + 512];
    int ok = 0;

    if (!mod) return 0;
    if (pm_kernel(mod, "csm_gemm_bf16", &k_gemm) != PM_OK ||
        pm_kernel(mod, "csm_matvec_bf16", &k_mvbf) != PM_OK ||
        pm_kernel(mod, "csm_matvec_q8_0", &k_mvq8) != PM_OK ||
        pm_kernel(mod, "csm_gqa_decode", &k_gqa) != PM_OK ||
        pm_kernel(mod, "mimi_conv1d_causal", &k_c1d) != PM_OK ||
        pm_kernel(mod, "mimi_conv_transpose1d_causal", &k_ct1d) != PM_OK) {
        fprintf(stderr, "FAIL [csm] pm_kernel: %s\n", pm_log());
        goto cleanup;
    }

    if (pm_alloc((size_t)(max_rows * cols) * sizeof(uint16_t), &b_wbf) != PM_OK ||
        pm_alloc((size_t)(max_rows * (cols / 32) * 17) * sizeof(uint16_t), &b_wq8) != PM_OK ||
        pm_alloc((size_t)(max_tok * cols + 256) * sizeof(float), &b_x) != PM_OK ||
        pm_alloc(1024 * sizeof(float), &b_wf) != PM_OK ||
        pm_alloc(128 * sizeof(float), &b_bf) != PM_OK ||
        pm_alloc(4 * 64 * sizeof(float), &b_q) != PM_OK ||
        pm_alloc(8 * 2 * 64 * sizeof(float), &b_kc) != PM_OK ||
        pm_alloc(8 * 2 * 64 * sizeof(float), &b_vc) != PM_OK ||
        pm_alloc(128 * sizeof(float), &b_ctx) != PM_OK ||
        pm_alloc((size_t)(max_tok * max_rows + 512 + 2 * CANARY_PAD) * sizeof(float), &b_out) != PM_OK) {
        fprintf(stderr, "FAIL [csm] pm_alloc\n");
        goto cleanup;
    }

    {
        uint16_t *wbf = (uint16_t *)pm_contents(b_wbf);
        uint16_t *wq8 = (uint16_t *)pm_contents(b_wq8);
        float *xp = (float *)pm_contents(b_x);
        float *wf = (float *)pm_contents(b_wf);
        float *bf = (float *)pm_contents(b_bf);
        float *qp = (float *)pm_contents(b_q);
        float *kc = (float *)pm_contents(b_kc);
        float *vc = (float *)pm_contents(b_vc);
        float *ctx = (float *)pm_contents(b_ctx);
        float *outp = (float *)pm_contents(b_out);

        for (int i = 0; i < max_rows * cols; i++) wbf[i] = f32_to_bf16(adv_f32(157, i));
        pack_q8_0_u16(max_rows, cols, 163, wq8);
        for (int i = 0; i < max_tok * cols + 256; i++) xp[i] = adv_f32(167, i);
        for (int i = 0; i < 1024; i++) wf[i] = adv_f32(173, i) * 0.25f;
        for (int i = 0; i < 128; i++) {
            bf[i] = adv_f32(179, i) * 0.125f;
            ctx[i] = adv_f32(181, i) * 0.5f;
        }
        for (int i = 0; i < 4 * 64; i++) qp[i] = adv_f32(191, i) * 0.25f;
        for (int i = 0; i < 8 * 2 * 64; i++) {
            kc[i] = adv_f32(193, i) * 0.25f;
            vc[i] = adv_f32(197, i) * 0.25f;
        }

        for (int si = 0; si < 5; si++) {
            int rows = shapes[si];
            for (int ti = 0; ti < 2; ti++) {
                int nt = tok_modes[ti];
                int active = nt * rows;
                int tot = active + 2 * CANARY_PAD;
                int r_tiles = (rows + 31) / 32;
                int items = ((nt + 63) / 64) * r_tiles;
                PmArg args[7] = {
                    arg_int(rows), arg_int(cols), arg_int(nt), arg_int(0),
                    arg_view(b_wbf, 0, rows * cols),
                    arg_view(b_x, 0, nt * cols),
                    arg_view(b_out, CANARY_PAD * 4, active)
                };
                ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                if (!run_one_metal(k_gemm, items, 128, 128, args, 7, "csm_gemm_bf16")) goto cleanup;
                for (int it = 0; it < items; it++) {
                    ref_csm_gemm_bf16(it, rows, cols, nt, 0,
                                      (coax_v_u16){ wbf, rows * cols },
                                      (coax_v_f32){ xp, nt * cols },
                                      (coax_v_f32){ ref_out, active });
                }
                if (!verify_canary_and_tol("csm_gemm_bf16", rows, nt, outp, tot, ref_out, active, 32, 1e-3f, 1e-3f)) goto cleanup;
            }

            /* Single-token simd_sum MatVecs: csm_matvec_bf16 and csm_matvec_q8_0 */
            {
                int items = (rows + 7) / 8;
                int tot = rows + 2 * CANARY_PAD;
                PmArg args_bf[6] = {
                    arg_int(rows), arg_int(cols), arg_int(0),
                    arg_view(b_wbf, 0, rows * cols),
                    arg_view(b_x, 0, cols),
                    arg_view(b_out, CANARY_PAD * 4, rows)
                };
                ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                if (!run_one_metal(k_mvbf, items, 128, 128, args_bf, 6, "csm_matvec_bf16")) goto cleanup;
                for (int it = 0; it < items; it++) {
                    ref_csm_matvec_bf16(it, rows, cols, 0,
                                        (coax_v_u16){ wbf, rows * cols },
                                        (coax_v_f32){ xp, cols },
                                        (coax_v_f32){ ref_out, rows });
                }
                if (!verify_canary_and_tol("csm_matvec_bf16", rows, 1, outp, tot, ref_out, rows, 32, 1e-3f, 1e-3f)) goto cleanup;

                {
                    int w_cnt = rows * (cols / 32) * 17;
                    PmArg args_q8[6] = {
                        arg_int(rows), arg_int(cols), arg_int(0),
                        arg_view(b_wq8, 0, w_cnt),
                        arg_view(b_x, 0, cols),
                        arg_view(b_out, CANARY_PAD * 4, rows)
                    };
                    ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                    if (!run_one_metal(k_mvq8, items, 128, 128, args_q8, 6, "csm_matvec_q8_0")) goto cleanup;
                    for (int it = 0; it < items; it++) {
                        ref_csm_matvec_q8_0(it, rows, cols, 0,
                                            (coax_v_u16){ wq8, w_cnt },
                                            (coax_v_f32){ xp, cols },
                                            (coax_v_f32){ ref_out, rows });
                    }
                    if (!verify_canary_and_tol("csm_matvec_q8_0", rows, 1, outp, tot, ref_out, rows, 32, 1e-3f, 1e-3f)) goto cleanup;
                }
            }
        }

        /* csm_gqa_decode (Warp-32 simd_sum, pos=0 and pos=6) */
        for (int pos_i = 0; pos_i < 2; pos_i++) {
            int pos = (pos_i == 0) ? 0 : 6;
            const int qh = 4, kvh = 2, hd = 64;
            int active = qh * hd;
            int tot = active + 2 * CANARY_PAD;
            int kv_cnt = (pos + 1) * kvh * hd;
            PmArg args[8] = {
                arg_int(pos), arg_int(qh), arg_int(kvh), arg_int(hd),
                arg_view(b_q, 0, active),
                arg_view(b_kc, 0, kv_cnt),
                arg_view(b_vc, 0, kv_cnt),
                arg_view(b_out, CANARY_PAD * 4, active)
            };
            ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
            if (!run_one_metal(k_gqa, qh, 32, 32, args, 8, "csm_gqa_decode")) goto cleanup;
            for (int it = 0; it < qh; it++) {
                ref_csm_gqa_decode(it, pos, qh, kvh, hd,
                                   (coax_v_f32){ qp, active },
                                   (coax_v_f32){ kc, kv_cnt },
                                   (coax_v_f32){ vc, kv_cnt },
                                   (coax_v_f32){ ref_out, active });
            }
            if (!verify_canary_and_tol("csm_gqa_decode", pos + 1, 1, outp, tot, ref_out, active, 32, 1e-4f, 1e-4f)) goto cleanup;
        }

        /* Mimi causal Conv1d & ConvTranspose1d across ragged frame lengths {1, 7, 8} */
        {
            static const int flens[3] = { 1, 7, 8 };
            for (int fi = 0; fi < 3; fi++) {
                int fl = flens[fi];
                const int in_ch = 3, out_ch = 5, ctx_len = 2, kw = 3;
                int active = out_ch * fl;
                int tot = active + 2 * CANARY_PAD;
                PmArg args1[14] = {
                    arg_int(in_ch), arg_int(out_ch), arg_int(fl), arg_int(fl),
                    arg_int(ctx_len), arg_int(kw), arg_int(1), arg_int(1), arg_int(0),
                    arg_view(b_ctx, 0, in_ch * ctx_len),
                    arg_view(b_x, 0, in_ch * fl),
                    arg_view(b_wf, 0, out_ch * in_ch * kw),
                    arg_view(b_bf, 0, out_ch),
                    arg_view(b_out, CANARY_PAD * 4, active)
                };
                ref_rt_canary_fill_f32((coax_v_f32){ outp, tot });
                if (!run_one_metal(k_c1d, active, 1, 64, args1, 14, "mimi_conv1d_causal")) goto cleanup;
                for (int it = 0; it < active; it++) {
                    ref_mimi_conv1d_causal(it, in_ch, out_ch, fl, fl, ctx_len, kw, 1, 1, 0,
                                           (coax_v_f32){ ctx, in_ch * ctx_len },
                                           (coax_v_f32){ xp, in_ch * fl },
                                           (coax_v_f32){ wf, out_ch * in_ch * kw },
                                           (coax_v_f32){ bf, out_ch },
                                           (coax_v_f32){ ref_out, active });
                }
                if (!verify_canary_and_tol("mimi_conv1d_causal", fl, 1, outp, tot, ref_out, active, 16, 1e-4f, 1e-4f)) goto cleanup;

                {
                    const int tch = 4, stride = 2;
                    int t_active = tch * fl * stride;
                    int t_tot = t_active + 2 * CANARY_PAD;
                    PmArg args2[11] = {
                        arg_int(tch), arg_int(tch), arg_int(fl), arg_int(stride), arg_int(tch), arg_int(1),
                        arg_view(b_ctx, 0, tch),
                        arg_view(b_x, 0, tch * fl),
                        arg_view(b_wf, 0, tch * 4),
                        arg_view(b_bf, 0, tch),
                        arg_view(b_out, CANARY_PAD * 4, t_active)
                    };
                    ref_rt_canary_fill_f32((coax_v_f32){ outp, t_tot });
                    if (!run_one_metal(k_ct1d, t_active, 1, 64, args2, 11, "mimi_conv_transpose1d_causal")) goto cleanup;
                    for (int it = 0; it < t_active; it++) {
                        ref_mimi_conv_transpose1d_causal(it, tch, tch, fl, stride, tch, 1,
                                                         (coax_v_f32){ ctx, tch },
                                                         (coax_v_f32){ xp, tch * fl },
                                                         (coax_v_f32){ wf, tch * 4 },
                                                         (coax_v_f32){ bf, tch },
                                                         (coax_v_f32){ ref_out, t_active });
                    }
                    if (!verify_canary_and_tol("mimi_conv_transpose1d_causal", fl, 1, outp, t_tot, ref_out, t_active, 16, 1e-4f, 1e-4f)) goto cleanup;
                }
            }
        }
    }

    printf("  [PASS] CSM-1B & Mimi Metal 4 GPU vs #ref_of twins (csm_gemm_bf16, csm_matvec_bf16, csm_matvec_q8_0, csm_gqa_decode, mimi_conv1d_causal, mimi_conv_transpose1d_causal)\n");
    ok = 1;

cleanup:
    if (b_out) pm_free(b_out);
    if (b_ctx) pm_free(b_ctx);
    if (b_vc) pm_free(b_vc);
    if (b_kc) pm_free(b_kc);
    if (b_q) pm_free(b_q);
    if (b_bf) pm_free(b_bf);
    if (b_wf) pm_free(b_wf);
    if (b_x) pm_free(b_x);
    if (b_wq8) pm_free(b_wq8);
    if (b_wbf) pm_free(b_wbf);
    if (k_ct1d) pm_kernel_free(k_ct1d);
    if (k_c1d) pm_kernel_free(k_c1d);
    if (k_gqa) pm_kernel_free(k_gqa);
    if (k_mvq8) pm_kernel_free(k_mvq8);
    if (k_mvbf) pm_kernel_free(k_mvbf);
    if (k_gemm) pm_kernel_free(k_gemm);
    if (mod) pm_unload(mod);
    return ok;
}
#endif /* PSIONIC_TEST_METAL */

#if defined(PSIONIC_TEST_CUDA)
static int test_deepseek_cuda(const char *cu_path, PcStream stream) {
    static const int shapes[5] = { 1, 7, 8, 65, 195 };
    static const int tok_modes[2] = { 1, 3 };
    static const int qtypes[2] = { 8, 100 };
    const int cols = 64, max_rows = 195, max_tok = 3;
    size_t len = 0;
    char *src = read_text_file(cu_path, &len);
    PcModule mod = NULL;
    PcKernel k_rms = NULL, k_mv = NULL;
    PcBuffer d_w = 0, d_sc = 0, d_gr = 0, d_x = 0, d_nw = 0, d_out = 0;
    double sec = 0.0;
    uint16_t h_w[195 * 4 * 34], h_nw[256];
    uint8_t h_sc[195 * 4 * 8];
    uint32_t h_gr[64];
    float h_x[3 * 256], h_out[3 * 260 + 2 * CANARY_PAD], ref_out[3 * 260];
    int ok = 0;

    memset(h_w, 0, sizeof(h_w));
    memset(h_sc, 0, sizeof(h_sc));
    memset(h_gr, 0, sizeof(h_gr));
    if (!src) return 0;
    if (pc_compile(src, len, "deepseek-cuda", &mod, &sec) != PC_OK) {
        free(src);
        fprintf(stderr, "FAIL [cuda] deepseek pc_compile: %s\n", pc_log());
        return 0;
    }
    free(src);
    printf("  [compile] deepseek   CUDA PTX ready in %.3f s\n", sec);

    if (pc_kernel(mod, "ds_rmsnorm_bf16", &k_rms) != PC_OK ||
        pc_kernel(mod, "ds_matvec_any", &k_mv) != PC_OK ||
        pc_alloc(sizeof(h_w), &d_w) != PC_OK ||
        pc_alloc(sizeof(h_sc), &d_sc) != PC_OK ||
        pc_alloc(sizeof(h_gr), &d_gr) != PC_OK ||
        pc_alloc(sizeof(h_x), &d_x) != PC_OK ||
        pc_alloc(sizeof(h_nw), &d_nw) != PC_OK ||
        pc_alloc(sizeof(h_out), &d_out) != PC_OK) {
        fprintf(stderr, "FAIL [cuda] deepseek setup: %s\n", pc_log());
        goto ds_cu_cleanup;
    }
    for (int i = 0; i < max_tok * 256; i++) h_x[i] = adv_f32(11, i);
    for (int i = 0; i < 256; i++) h_nw[i] = f32_to_bf16(0.75f + 0.125f * (float)(i % 5));
    pc_upload(d_x, h_x, sizeof(h_x), stream);
    pc_upload(d_nw, h_nw, sizeof(h_nw), stream);
    pc_upload(d_gr, h_gr, sizeof(h_gr), stream);

    for (int si = 3; si < 5; si++) {
        int dim = shapes[si];
        for (int ti = 0; ti < 2; ti++) {
            int nt = tok_modes[ti];
            int active = nt * dim;
            int tot = active + 2 * CANARY_PAD;
            PcArg args[4] = {
                { PC_ARG_INT, dim, 0.0, 0, 0 },
                { PC_ARG_VIEW, 0, 0.0, d_x, active },
                { PC_ARG_VIEW, 0, 0.0, d_nw, dim },
                { PC_ARG_VIEW, 0, 0.0, d_out + (PcBuffer)(CANARY_PAD * 4), active }
            };
            ref_rt_canary_fill_f32((coax_v_f32){ h_out, tot });
            pc_upload(d_out, h_out, (size_t)tot * sizeof(float), stream);
            if (pc_launch_groups(k_rms, nt, 256, args, 4, stream) != PC_OK ||
                pc_download(h_out, d_out, (size_t)tot * sizeof(float), stream) != PC_OK ||
                pc_sync_stream(stream) != PC_OK) {
                fprintf(stderr, "FAIL [cuda] ds_rmsnorm_bf16 launch: %s\n", pc_log());
                goto ds_cu_cleanup;
            }
            for (int it = 0; it < nt; it++) {
                ref_ds_rmsnorm_bf16(it, dim, (coax_v_f32){ h_x, active }, (coax_v_u16){ h_nw, dim }, (coax_v_f32){ ref_out, active });
            }
            if (!verify_canary_and_tol("ds_rmsnorm_bf16(cuda)", dim, nt, h_out, tot, ref_out, active, 65536, 1e-2f, 1e-2f)) goto ds_cu_cleanup;
        }
    }

    for (int qi = 0; qi < 2; qi++) {
        int qt = qtypes[qi];
        int w_u16_per_row = (qt == 8) ? ((cols / 32) * 17) : (cols / 4);
        if (qt == 8) pack_q8_0_u16(max_rows, cols, 23, h_w);
        else pack_mxfp4_u16(max_rows, cols, 29, h_w, h_sc);
        pc_upload(d_w, h_w, sizeof(h_w), stream);
        pc_upload(d_sc, h_sc, sizeof(h_sc), stream);
        for (int si = 0; si < 5; si++) {
            int rows = shapes[si];
            int rg = (rows + 3) / 4;
            for (int ti = 0; ti < 2; ti++) {
                int nt = tok_modes[ti];
                int active = nt * rows;
                int tot = active + 2 * CANARY_PAD;
                int items = nt * rg;
                PcArg args[9] = {
                    { PC_ARG_INT, rows, 0.0, 0, 0 },
                    { PC_ARG_INT, cols, 0.0, 0, 0 },
                    { PC_ARG_INT, nt,   0.0, 0, 0 },
                    { PC_ARG_INT, qt,   0.0, 0, 0 },
                    { PC_ARG_VIEW, 0, 0.0, d_w, rows * w_u16_per_row },
                    { PC_ARG_VIEW, 0, 0.0, d_sc, rows * (cols / 32) },
                    { PC_ARG_VIEW, 0, 0.0, d_gr, 64 },
                    { PC_ARG_VIEW, 0, 0.0, d_x, nt * cols },
                    { PC_ARG_VIEW, 0, 0.0, d_out + (PcBuffer)(CANARY_PAD * 4), active }
                };
                ref_rt_canary_fill_f32((coax_v_f32){ h_out, tot });
                pc_upload(d_out, h_out, (size_t)tot * sizeof(float), stream);
                if (pc_launch_groups(k_mv, items, 128, args, 9, stream) != PC_OK ||
                    pc_download(h_out, d_out, (size_t)tot * sizeof(float), stream) != PC_OK ||
                    pc_sync_stream(stream) != PC_OK) {
                    fprintf(stderr, "FAIL [cuda] ds_matvec_any launch: %s\n", pc_log());
                    goto ds_cu_cleanup;
                }
                for (int it = 0; it < items; it++) {
                    ref_ds_matvec_any(it, rows, cols, nt, qt,
                                      (coax_v_u16){ h_w, rows * w_u16_per_row },
                                      (coax_v_u8){ h_sc, rows * (cols / 32) },
                                      (coax_v_u32){ h_gr, 64 },
                                      (coax_v_f32){ h_x, nt * cols },
                                      (coax_v_f32){ ref_out, active });
                }
                if (!verify_canary_and_tol("ds_matvec_any(cuda)", rows, nt, h_out, tot, ref_out, active, 32, 1e-3f, 1e-3f)) goto ds_cu_cleanup;
            }
        }
    }
    printf("  [PASS] DeepSeek CUDA GPU vs #ref_of twins (ds_rmsnorm_bf16, ds_matvec_any Q8_0/MXFP4)\n");
    ok = 1;
ds_cu_cleanup:
    if (d_out) pc_free(d_out);
    if (d_nw) pc_free(d_nw);
    if (d_x) pc_free(d_x);
    if (d_gr) pc_free(d_gr);
    if (d_sc) pc_free(d_sc);
    if (d_w) pc_free(d_w);
    if (mod) pc_unload(mod);
    return ok;
}

static int test_inkling_cuda(const char *cu_path, PcStream stream) {
    static const int shapes[5] = { 1, 7, 8, 65, 195 };
    static const int tok_modes[2] = { 1, 3 };
    size_t len = 0;
    char *src = read_text_file(cu_path, &len);
    PcModule mod = NULL;
    PcKernel k_rms = NULL;
    PcBuffer d_x = 0, d_w = 0, d_out = 0;
    double sec = 0.0;
    float h_x[3 * 256], h_w[256], h_out[3 * 256 + 2 * CANARY_PAD], ref_out[3 * 256];
    int ok = 0;

    if (!src) return 0;
    if (pc_compile(src, len, "inkling-cuda", &mod, &sec) != PC_OK) {
        free(src);
        fprintf(stderr, "FAIL [cuda] inkling pc_compile: %s\n", pc_log());
        return 0;
    }
    free(src);
    printf("  [compile] inkling    CUDA PTX ready in %.3f s\n", sec);

    if (pc_kernel(mod, "ink_rmsnorm", &k_rms) != PC_OK ||
        pc_alloc(sizeof(h_x), &d_x) != PC_OK ||
        pc_alloc(sizeof(h_w), &d_w) != PC_OK ||
        pc_alloc(sizeof(h_out), &d_out) != PC_OK) {
        fprintf(stderr, "FAIL [cuda] inkling setup: %s\n", pc_log());
        goto ink_cu_cleanup;
    }
    for (int i = 0; i < 3 * 256; i++) h_x[i] = adv_f32(131, i);
    for (int i = 0; i < 256; i++) h_w[i] = 0.75f + 0.0625f * (float)(i % 7);
    pc_upload(d_x, h_x, sizeof(h_x), stream);
    pc_upload(d_w, h_w, sizeof(h_w), stream);

    for (int si = 0; si < 5; si++) {
        int dim = shapes[si];
        for (int ti = 0; ti < 2; ti++) {
            int nt = tok_modes[ti];
            int active = nt * dim;
            int tot = active + 2 * CANARY_PAD;
            PcArg args[6] = {
                { PC_ARG_INT, dim, 0.0, 0, 0 },
                { PC_ARG_INT, 1,   0.0, 0, 0 },
                { PC_ARG_F32, 0,   1e-6, 0, 0 },
                { PC_ARG_VIEW, 0, 0.0, d_x, active },
                { PC_ARG_VIEW, 0, 0.0, d_w, dim },
                { PC_ARG_VIEW, 0, 0.0, d_out + (PcBuffer)(CANARY_PAD * 4), active }
            };
            ref_rt_canary_fill_f32((coax_v_f32){ h_out, tot });
            pc_upload(d_out, h_out, (size_t)tot * sizeof(float), stream);
            if (pc_launch_groups(k_rms, nt, 256, args, 6, stream) != PC_OK ||
                pc_download(h_out, d_out, (size_t)tot * sizeof(float), stream) != PC_OK ||
                pc_sync_stream(stream) != PC_OK) {
                fprintf(stderr, "FAIL [cuda] ink_rmsnorm launch: %s\n", pc_log());
                goto ink_cu_cleanup;
            }
            for (int it = 0; it < nt; it++) {
                ref_ink_cuda_rmsnorm(it, dim, 1, 1e-6f, (coax_v_f32){ h_x, active }, (coax_v_f32){ h_w, dim }, (coax_v_f32){ ref_out, active });
            }
            if (!verify_canary_and_tol("ink_rmsnorm(cuda)", dim, nt, h_out, tot, ref_out, active, 16, 1e-4f, 1e-4f)) goto ink_cu_cleanup;
        }
    }
    printf("  [PASS] Inkling CUDA GPU vs #ref_of twin (ink_rmsnorm)\n");
    ok = 1;
ink_cu_cleanup:
    if (d_out) pc_free(d_out);
    if (d_w) pc_free(d_w);
    if (d_x) pc_free(d_x);
    if (mod) pc_unload(mod);
    return ok;
}

static int test_models_cuda(const char *ds_cu_path, const char *ink_cu_path, const char *pk_cu_path) {
    PcDeviceInfo info;
    PcStatus st = pc_open(&info);
    if (st == PC_ABSENT) {
        printf("  [SKIP] CUDA device absent on this host\n");
        return 1;
    }
    if (st != PC_OK) {
        fprintf(stderr, "FAIL [cuda] pc_open status=%d: %s\n", (int)st, pc_log());
        return 0;
    }
    if (!pc_has_nvrtc()) {
        printf("  [SKIP] CUDA device '%s' present, NVRTC absent\n", info.name);
        return 1;
    }
    printf("  [device] %s (sm_%d%d)\n", info.name, info.major, info.minor);
    {
        size_t len = 0;
        char *src = NULL;
        PcModule mod = NULL;
        PcKernel k_rows = NULL;
        PcStream stream = NULL;
        PcBuffer d_w = 0, d_b = 0, d_x = 0, d_h = 0, d_y = 0;
        double sec = 0.0;
        static const int shapes[5] = { 1, 7, 8, 65, 195 };
        const int cols = 32, max_rows = 195;
        float h_w[2 * 195 * 32], h_b[2 * 195], h_x[32], h_h[32];
        float h_y[195 + 2 * CANARY_PAD], ref_y[195];
        int ok = 0;

        if (pc_stream(&stream) != PC_OK) {
            fprintf(stderr, "FAIL [cuda] pc_stream: %s\n", pc_log());
            return 0;
        }
        if (!test_deepseek_cuda(ds_cu_path, stream) || !test_inkling_cuda(ink_cu_path, stream)) {
            pc_destroy_stream(stream);
            return 0;
        }

        src = read_text_file(pk_cu_path, &len);
        if (!src) {
            pc_destroy_stream(stream);
            return 0;
        }
        st = pc_compile(src, len, "parakeet-cuda", &mod, &sec);
        free(src);
        if (st != PC_OK) {
            fprintf(stderr, "FAIL [cuda] pc_compile: %s\n", pc_log());
            pc_destroy_stream(stream);
            return 0;
        }
        printf("  [compile] parakeet   CUDA PTX ready in %.3f s\n", sec);
        if (pc_kernel(mod, "pkc_rows", &k_rows) != PC_OK ||
            pc_alloc(sizeof(h_w), &d_w) != PC_OK ||
            pc_alloc(sizeof(h_b), &d_b) != PC_OK ||
            pc_alloc(sizeof(h_x), &d_x) != PC_OK ||
            pc_alloc(sizeof(h_h), &d_h) != PC_OK ||
            pc_alloc(sizeof(h_y), &d_y) != PC_OK) {
            fprintf(stderr, "FAIL [cuda] setup: %s\n", pc_log());
            goto cu_cleanup;
        }
        for (int i = 0; i < 2 * max_rows * cols; i++) h_w[i] = adv_f32(211, i) * 0.25f;
        for (int i = 0; i < 2 * max_rows; i++) h_b[i] = adv_f32(223, i) * 0.125f;
        for (int i = 0; i < cols; i++) { h_x[i] = adv_f32(227, i); h_h[i] = adv_f32(229, i); }
        pc_upload(d_w, h_w, sizeof(h_w), stream);
        pc_upload(d_b, h_b, sizeof(h_b), stream);
        pc_upload(d_x, h_x, sizeof(h_x), stream);
        pc_upload(d_h, h_h, sizeof(h_h), stream);

        for (int si = 0; si < 5; si++) {
            int rows = shapes[si];
            int items = (rows + 3) / 4;
            int tot = rows + 2 * CANARY_PAD;
            PcArg args[8] = {
                { PC_ARG_INT, rows, 0.0, 0, 0 },
                { PC_ARG_INT, cols, 0.0, 0, 0 },
                { PC_ARG_INT, 1,    0.0, 0, 0 },
                { PC_ARG_VIEW, 0, 0.0, d_w, 2 * rows * cols },
                { PC_ARG_VIEW, 0, 0.0, d_b, 2 * rows },
                { PC_ARG_VIEW, 0, 0.0, d_x, cols },
                { PC_ARG_VIEW, 0, 0.0, d_h, cols },
                { PC_ARG_VIEW, 0, 0.0, d_y + (uint64_t)(CANARY_PAD * 4), rows }
            };
            ref_rt_canary_fill_f32((coax_v_f32){ h_y, tot });
            pc_upload(d_y, h_y, (size_t)tot * sizeof(float), stream);
            if (pc_launch_groups(k_rows, items, 128, args, 8, stream) != PC_OK ||
                pc_download(h_y, d_y, (size_t)tot * sizeof(float), stream) != PC_OK ||
                pc_sync_stream(stream) != PC_OK) {
                fprintf(stderr, "FAIL [cuda] pkc_rows launch: %s\n", pc_log());
                goto cu_cleanup;
            }
            for (int it = 0; it < items; it++) {
                ref_pkc_rows(it, rows, cols, 1,
                             (coax_v_f32){ h_w, 2 * rows * cols },
                             (coax_v_f32){ h_b, 2 * rows },
                             (coax_v_f32){ h_x, cols },
                             (coax_v_f32){ h_h, cols },
                             (coax_v_f32){ ref_y, rows });
            }
            if (!verify_canary_and_tol("pkc_rows(cuda)", rows, 1, h_y, tot, ref_y, rows, 32, 1e-3f, 1e-3f)) goto cu_cleanup;
        }
        printf("  [PASS] Parakeet CUDA GPU vs #ref_of twin (pkc_rows)\n");
        ok = 1;
    cu_cleanup:
        if (d_y) pc_free(d_y);
        if (d_h) pc_free(d_h);
        if (d_x) pc_free(d_x);
        if (d_b) pc_free(d_b);
        if (d_w) pc_free(d_w);
        if (stream) pc_destroy_stream(stream);
        if (mod) pc_unload(mod);
        return ok;
    }
}
#endif /* PSIONIC_TEST_CUDA */

int main(int argc, char **argv) {
#if defined(PSIONIC_TEST_METAL)
    PmDeviceInfo info;
    PmStatus st;
    if (argc < 6) {
        fprintf(stderr, "usage: %s <deepseek.metal> <ergo.metal> <inkling.metal> <parakeet.metal> <csm.metal>\n", argv[0]);
        return 2;
    }
    st = pm_open(&info);
    if (st == PM_ABSENT) {
        printf("  [SKIP] No Metal GPU present on this host\n");
        return 0;
    }
    if (st != PM_OK) {
        fprintf(stderr, "FAIL pm_open status=%d: %s\n", (int)st, pm_log());
        return 1;
    }
    printf("  [device] %s (Apple GPU family %d, unified=%d)\n", info.name, info.apple_family, info.unified_memory);
    if (!test_deepseek_metal(argv[1])) return 1;
    if (!test_ergo_metal(argv[2])) return 1;
    if (!test_inkling_metal(argv[3])) return 1;
    if (!test_parakeet_metal(argv[4])) return 1;
    if (!test_csm_metal(argv[5])) return 1;
    printf("  [PASS] All 5 model families verified on live Apple Silicon Metal 4 GPU against #ref_of scalar twins!\n");
    return 0;
#elif defined(PSIONIC_TEST_CUDA)
    if (argc < 4) {
        fprintf(stderr, "usage: %s <deepseek.cu> <inkling.cu> <parakeet.cu>\n", argv[0]);
        return 2;
    }
    return test_models_cuda(argv[1], argv[2], argv[3]) ? 0 : 1;
#else
    (void)argc;
    (void)argv;
    return 0;
#endif
}
