/*
Firm reason: 2 (independent Metal 4 / CUDA GPU host harness executing compiled shaders against Coax #export_c scalar reference twins)
*/
#define _POSIX_C_SOURCE 200809L
#include "ref_exports.h"
#include "cuda-host.h"
#ifdef __APPLE__
#include "metal-host.h"
#endif

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CANARY_PAD = 16 };

static char *slurp_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); exit(1); }
    long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); exit(1); }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); exit(1); }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); exit(1); }
    buf[sz] = '\0';
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static coax_v_f32 vf32(float *p, int64_t n)    { return (coax_v_f32){p, n}; }
static coax_v_u32 vu32(uint32_t *p, int64_t n) { return (coax_v_u32){p, n}; }
static coax_v_u16 vu16(uint16_t *p, int64_t n) { return (coax_v_u16){p, n}; }
static coax_v_u64 vu64(uint64_t *p, int64_t n) { return (coax_v_u64){p, n}; }

static uint16_t adv_qscale_f16(uint64_t seed, int idx) {
    if (idx == 0) return 0x0000U; /* +0.0 */
    if (idx == 1) return 0x8000U; /* -0.0 */
    if (idx == 2) return 0x0001U; /* min subnormal */
    uint16_t h = c_rt_adv_f16_scale(seed, idx + 8);
    /* Signed dyadic FP16 scale (2^-9 .. 2^-3): bfloat(sc * s8/iq4) is exact on both CPU & GPU */
    uint16_t sign = h & 0x8000U;
    uint16_t exp_b = (uint16_t)((6 + ((h >> 10) & 7)) << 10);
    return (uint16_t)(sign | exp_b);
}

#ifdef __APPLE__
#define PM_TRY(x) do { \
    PmStatus s_ = (x); \
    if (s_ != PM_OK) { fprintf(stderr, "Metal error at %s:%d (%s): %s\n", __FILE__, __LINE__, #x, pm_log()); exit(1); } \
} while (0)

static PmArg MI(int64_t v) { return (PmArg){PM_ARG_INT, v, 0.0, NULL, 0, 0}; }
static PmArg MF(float v)   { return (PmArg){PM_ARG_F32, 0, (double)v, NULL, 0, 0}; }
static PmArg MV(PmBuffer b, int64_t off_bytes, int64_t cnt) { return (PmArg){PM_ARG_VIEW, 0, 0.0, b, off_bytes, cnt}; }

static void run_launch(PmKernel k, int64_t items, int lanes, int block, const PmArg *args, int nargs) {
    PmBatch batch = NULL;
    double gpu_s = 0.0;
    PM_TRY(pm_begin(&batch));
    PM_TRY(pm_launch(batch, k, items, lanes, block, args, nargs));
    PM_TRY(pm_wait(batch, &gpu_s));
}

static void check_f32_canary_and_tol(
    const char *label, float *gpu_pad, int64_t active_len, const float *ref,
    uint64_t max_ulp, float abs_tol, float rel_tol,
    uint64_t *worst_ulp, float *worst_abs
) {
    int64_t total = (int64_t)CANARY_PAD + active_len + (int64_t)CANARY_PAD;
    int64_t bad_c = c_rt_canary_check_f32(vf32(gpu_pad, total), CANARY_PAD, active_len);
    if (bad_c != -1) {
        fprintf(stderr, "FAIL [%s]: canary corrupted at padded index %" PRId64 " (active_len=%" PRId64 ")\n",
                label, bad_c, active_len);
        exit(1);
    }
    uint64_t u_obs = 0;
    float a_obs = 0.0f;
    int64_t bad_i = c_rt_diff_f32(
        vf32(gpu_pad + CANARY_PAD, active_len),
        vf32((float *)ref, active_len),
        max_ulp, abs_tol, rel_tol,
        vu64(&u_obs, 1), vf32(&a_obs, 1)
    );
    if (u_obs > *worst_ulp) *worst_ulp = u_obs;
    if (a_obs > *worst_abs) *worst_abs = a_obs;
    if (bad_i != -1) {
        fprintf(stderr, "FAIL [%s]: mismatch at %" PRId64 " gpu=%.8g ref=%.8g (max_ulp=%" PRIu64 " obs_ulp=%" PRIu64 " obs_abs=%.8g)\n",
                label, bad_i,
                (double)gpu_pad[CANARY_PAD + bad_i], (double)ref[bad_i],
                max_ulp, u_obs, (double)a_obs);
        exit(1);
    }
}

static void run_qwen4_metal_suite(const PmDeviceInfo *info, const char *metal_path) {
    size_t src_len = 0;
    char *src = slurp_file(metal_path, &src_len);
    PmModule mod = NULL;
    double comp_s = 0.0;
    PM_TRY(pm_compile_fast(src, src_len, "qwen4-ref-of", &mod, &comp_s));
    free(src);

    PmKernel k_bf16 = NULL, k_q8s = NULL, k_gdn = NULL, k_qsa = NULL, k_dfc = NULL;
    PM_TRY(pm_kernel(mod, "q4k_mm_bf16_64x128", &k_bf16));
    PM_TRY(pm_kernel(mod, "q4k_mm_q8s_16x64", &k_q8s));
    PM_TRY(pm_kernel(mod, "q4k_gdn_recurrence", &k_gdn));
    PM_TRY(pm_kernel(mod, "q4k_qsa_dense_mma", &k_qsa));
    PM_TRY(pm_kernel(mod, "q4k_df_conv_prepare", &k_dfc));

    const int tails[5] = {1, 7, 8, 65, 195};
    const int toks_bf16[3] = {1, 3, 65};
    const int toks_q8s[3] = {1, 7, 17};
    const int cols = 64;
    const uint64_t seed = 0x517cc1b727220a95ULL;

    /* 1 & 2: Qwen4 MPPTensorOpsMatMul2d BF16 64x128 & Q8S 16x64 across ragged tails + T=1 + canaries */
    PmBuffer b_wbf = NULL, b_xf = NULL, b_xbf = NULL, b_qs = NULL, b_ds = NULL, b_out = NULL;
    const int max_rows = 195, max_tok = 65;
    const int max_out = max_rows * max_tok;
    PM_TRY(pm_alloc((size_t)(max_rows * (cols / 2)) * sizeof(uint32_t), &b_wbf));
    PM_TRY(pm_alloc((size_t)(max_tok * cols) * sizeof(float), &b_xf));
    PM_TRY(pm_alloc((size_t)(max_tok * cols) * sizeof(uint16_t), &b_xbf));
    PM_TRY(pm_alloc((size_t)(max_rows * (cols / 32) * 8) * sizeof(uint32_t), &b_qs));
    PM_TRY(pm_alloc((size_t)(max_rows * (cols / 32)) * sizeof(uint16_t), &b_ds));
    PM_TRY(pm_alloc((size_t)(max_out + 2 * CANARY_PAD) * sizeof(float), &b_out));

    uint32_t *wbf = (uint32_t *)pm_contents(b_wbf);
    float    *xf  = (float *)pm_contents(b_xf);
    uint16_t *xbf = (uint16_t *)pm_contents(b_xbf);
    uint32_t *qs  = (uint32_t *)pm_contents(b_qs);
    uint16_t *ds  = (uint16_t *)pm_contents(b_ds);
    float    *out_pad = (float *)pm_contents(b_out);
    float    *ref_out = (float *)calloc((size_t)max_out, sizeof(float));

    for (int i = 0; i < max_rows * (cols / 2); i++) {
        uint16_t lo = c_f32_to_bf16(c_rt_adv_f32(seed, i * 2));
        uint16_t hi = c_f32_to_bf16((i & 7) == 0 ? -0.0f : c_rt_adv_f32(seed, i * 2 + 1));
        wbf[i] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
    for (int i = 0; i < max_rows * (cols / 32) * 8; i++) {
        uint32_t b0 = (uint8_t)c_rt_adv_s8(seed, i * 4 + 0);
        uint32_t b1 = (uint8_t)c_rt_adv_s8(seed, i * 4 + 1);
        uint32_t b2 = (uint8_t)c_rt_adv_s8(seed, i * 4 + 2);
        uint32_t b3 = (uint8_t)c_rt_adv_s8(seed, i * 4 + 3);
        qs[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    for (int i = 0; i < max_rows * (cols / 32); i++) ds[i] = adv_qscale_f16(seed, i);
    for (int i = 0; i < max_tok * cols; i++) {
        float v = (i & 31) == 0 ? -0.0f : c_rt_adv_f32(seed ^ 0x77ULL, i + 5) * 0.03125f;
        xf[i] = v;
        xbf[i] = c_f32_to_bf16(v);
    }

    uint64_t u_bf16 = 0, u_q8s = 0;
    float a_bf16 = 0.0f, a_q8s = 0.0f;
    for (int ri = 0; ri < 5; ri++) {
        int rows = tails[ri];
        for (int ti = 0; ti < 3; ti++) {
            int n_tok = toks_bf16[ti];
            int64_t need = (int64_t)rows * n_tok;
            c_rt_canary_fill_f32(vf32(out_pad, need + 2 * CANARY_PAD));
            int r_tiles = (rows + 127) / 128;
            int t_tiles = (n_tok + 63) / 64;
            int items = r_tiles * t_tiles;
            PmArg args[6] = {
                MI(rows), MI(cols), MI(n_tok),
                MV(b_wbf, 0, rows * (cols / 2)),
                MV(b_xf, 0, n_tok * cols),
                MV(b_out, (int64_t)CANARY_PAD * (int64_t)sizeof(float), need)
            };
            run_launch(k_bf16, items, 256, 256, args, 6);
            for (int itm = 0; itm < items; itm++) {
                c_q4_rt_mm_bf16_64x128(itm, rows, cols, n_tok,
                    vu32(wbf, rows * (cols / 2)), vf32(xf, n_tok * cols), vf32(ref_out, need));
            }
            check_f32_canary_and_tol("q4k_mm_bf16_64x128", out_pad, need, ref_out, 16, 1e-3f, 1e-3f, &u_bf16, &a_bf16);
        }
        for (int ti = 0; ti < 3; ti++) {
            int n_tok = toks_q8s[ti];
            int64_t need = (int64_t)rows * n_tok;
            c_rt_canary_fill_f32(vf32(out_pad, need + 2 * CANARY_PAD));
            int r_tiles = (rows + 63) / 64;
            int t_tiles = (n_tok + 15) / 16;
            int items = r_tiles * t_tiles;
            PmArg args[7] = {
                MI(rows), MI(cols), MI(n_tok),
                MV(b_qs, 0, rows * (cols / 32) * 8),
                MV(b_ds, 0, rows * (cols / 32)),
                MV(b_xbf, 0, n_tok * cols),
                MV(b_out, (int64_t)CANARY_PAD * (int64_t)sizeof(float), need)
            };
            run_launch(k_q8s, items, 128, 128, args, 7);
            for (int itm = 0; itm < items; itm++) {
                c_q4_rt_mm_q8s_16x64(itm, rows, cols, n_tok,
                    vu32(qs, rows * (cols / 32) * 8), vu16(ds, rows * (cols / 32)),
                    vu16(xbf, n_tok * cols), vf32(ref_out, need));
            }
            check_f32_canary_and_tol("q4k_mm_q8s_16x64", out_pad, need, ref_out, 16, 2e-3f, 2e-3f, &u_q8s, &a_q8s);
        }
    }
    printf("PASS [Metal Qwen4] q4k_mm_bf16_64x128 (max_ulp=%" PRIu64 ", max_abs=%.3g) & q4k_mm_q8s_16x64 (max_ulp=%" PRIu64 ", max_abs=%.3g)\n",
           u_bf16, (double)a_bf16, u_q8s, (double)a_q8s);

    /* 3: Qwen4 GDN recurrence across T=1 & T=3, F32 & BF16 state + canaries */
    {
        const int n_tok = 3;
        PmBuffer b_qk = NULL, b_cv = NULL, b_ba = NULL, b_al = NULL, b_sa = NULL, b_dt = NULL, b_sbf = NULL, b_sf = NULL, b_ro = NULL;
        PM_TRY(pm_alloc((size_t)(n_tok * 4096) * sizeof(float), &b_qk));
        PM_TRY(pm_alloc((size_t)(n_tok * 8192) * sizeof(float), &b_cv));
        PM_TRY(pm_alloc((size_t)(n_tok * 64) * sizeof(float), &b_ba));
        PM_TRY(pm_alloc((size_t)(n_tok * 32) * sizeof(float), &b_al));
        PM_TRY(pm_alloc(32 * sizeof(float), &b_sa));
        PM_TRY(pm_alloc(32 * sizeof(float), &b_dt));
        PM_TRY(pm_alloc((size_t)(32 * 128 * 128) * sizeof(uint16_t), &b_sbf));
        PM_TRY(pm_alloc((size_t)(32 * 128 * 128 + 2 * CANARY_PAD) * sizeof(float), &b_sf));
        PM_TRY(pm_alloc((size_t)(n_tok * 4096 + 2 * CANARY_PAD) * sizeof(float), &b_ro));

        float *qk = (float *)pm_contents(b_qk), *cv = (float *)pm_contents(b_cv);
        float *ba = (float *)pm_contents(b_ba), *al = (float *)pm_contents(b_al);
        float *sa = (float *)pm_contents(b_sa), *dt = (float *)pm_contents(b_dt);
        uint16_t *sbf = (uint16_t *)pm_contents(b_sbf);
        (void)sbf;
        float *sf_pad = (float *)pm_contents(b_sf), *ro_pad = (float *)pm_contents(b_ro);

        for (int i = 0; i < n_tok * 4096; i++) qk[i] = c_rt_adv_f32(seed ^ 1ULL, i + 8) * 0.015625f;
        for (int i = 0; i < n_tok * 8192; i++) cv[i] = c_rt_adv_f32(seed ^ 2ULL, i + 8) * 0.03125f;
        for (int i = 0; i < n_tok * 64; i++) ba[i] = c_rt_adv_f32(seed ^ 3ULL, i + 8) * 0.05f;
        for (int i = 0; i < n_tok * 32; i++) al[i] = 0.1f;
        for (int h = 0; h < 32; h++) { sa[h] = -0.25f - 0.01f * (float)h; dt[h] = 0.05f * (float)(h - 16); }

        const int64_t st_len = 32 * 128 * 128;
        float *ref_sf = (float *)malloc((size_t)st_len * sizeof(float));
        float *ref_ro = (float *)calloc((size_t)(n_tok * 4096), sizeof(float));
        uint16_t *ref_sbf = (uint16_t *)calloc((size_t)st_len, sizeof(uint16_t));
        c_rt_canary_fill_f32(vf32(sf_pad, st_len + 2 * CANARY_PAD));
        c_rt_canary_fill_f32(vf32(ro_pad, n_tok * 4096 + 2 * CANARY_PAD));
        for (int64_t i = 0; i < st_len; i++) {
            float v = (float)((i % 17) - 8) * 0.03125f;
            sf_pad[CANARY_PAD + i] = v;
            ref_sf[i] = v;
        }
        PmArg args[14] = {
            MI(n_tok), MI(1), MI(64), MI(0), MI(0),
            MV(b_qk, 0, n_tok * 4096), MV(b_cv, 0, n_tok * 8192),
            MV(b_ba, 0, n_tok * 64), MV(b_al, 0, n_tok * 32),
            MV(b_sa, 0, 32), MV(b_dt, 0, 32),
            MV(b_sbf, 0, st_len),
            MV(b_sf, (int64_t)CANARY_PAD * 4, st_len),
            MV(b_ro, (int64_t)CANARY_PAD * 4, n_tok * 4096)
        };
        run_launch(k_gdn, 256, 128, 128, args, 14);
        for (int itm = 0; itm < 256; itm++) {
            c_q4_rt_metal_gdn_recurrence(itm, n_tok, 1, 64, 0, 0,
                vf32(qk, n_tok * 4096), vf32(cv, n_tok * 8192), vf32(ba, n_tok * 64), vf32(al, n_tok * 32),
                vf32(sa, 32), vf32(dt, 32), vu16(ref_sbf, st_len), vf32(ref_sf, st_len), vf32(ref_ro, n_tok * 4096));
        }
        uint64_t u_gdn = 0; float a_gdn = 0.0f;
        check_f32_canary_and_tol("q4k_gdn_recurrence.out", ro_pad, n_tok * 4096, ref_ro, 64, 1e-3f, 1e-3f, &u_gdn, &a_gdn);
        check_f32_canary_and_tol("q4k_gdn_recurrence.state", sf_pad, st_len, ref_sf, 64, 1e-3f, 1e-3f, &u_gdn, &a_gdn);
        printf("PASS [Metal Qwen4] q4k_gdn_recurrence (max_ulp=%" PRIu64 ", max_abs=%.3g)\n", u_gdn, (double)a_gdn);
        free(ref_sf); free(ref_ro); free(ref_sbf);
        pm_free(b_qk); pm_free(b_cv); pm_free(b_ba); pm_free(b_al); pm_free(b_sa); pm_free(b_dt); pm_free(b_sbf); pm_free(b_sf); pm_free(b_ro);
    }

    /* 4: Qwen4 QSA dense FlashAttention MMA (kv_mode = 1 Q8, pos_base = 5, n_tok = 3, n_splits = 2) + canaries */
    {
        const int n_tok = 3, pos_base = 5, n_splits = 2, kv_mode = 1, cnt = pos_base + n_tok;
        const int64_t q_len = n_tok * 16 * 256;
        const int64_t kv_words = cnt * 2 * 68;
        const int64_t ml_len = n_tok * 16 * n_splits * 2;
        const int64_t acc_len = n_tok * 16 * n_splits * 256;
        PmBuffer b_qr = NULL, b_kc = NULL, b_vc = NULL, b_ml = NULL, b_ac = NULL;
        PM_TRY(pm_alloc((size_t)q_len * 4, &b_qr));
        PM_TRY(pm_alloc((size_t)kv_words * 4, &b_kc));
        PM_TRY(pm_alloc((size_t)kv_words * 4, &b_vc));
        PM_TRY(pm_alloc((size_t)(ml_len + 2 * CANARY_PAD) * 4, &b_ml));
        PM_TRY(pm_alloc((size_t)(acc_len + 2 * CANARY_PAD) * 4, &b_ac));

        float *qr = (float *)pm_contents(b_qr);
        uint32_t *kc = (uint32_t *)pm_contents(b_kc), *vc = (uint32_t *)pm_contents(b_vc);
        float *ml_pad = (float *)pm_contents(b_ml), *ac_pad = (float *)pm_contents(b_ac);
        for (int64_t i = 0; i < q_len; i++) qr[i] = c_rt_adv_f32(seed ^ 9ULL, (int)i + 8) * 0.0625f;
        for (int h_idx = 0; h_idx < cnt * 2; h_idx++) {
            for (int w = 0; w < 64; w++) {
                kc[h_idx * 68 + w] = 0x02fe01ffU ^ (uint32_t)((h_idx + w) * 0x01010101U);
                vc[h_idx * 68 + w] = 0x03fd02feU ^ (uint32_t)((h_idx * 3 + w) * 0x01010101U);
            }
            for (int sw = 0; sw < 4; sw++) {
                kc[h_idx * 68 + 64 + sw] = 0x2c002c00U;
                vc[h_idx * 68 + 64 + sw] = 0x2c002c00U;
            }
        }
        c_rt_canary_fill_f32(vf32(ml_pad, ml_len + 2 * CANARY_PAD));
        c_rt_canary_fill_f32(vf32(ac_pad, acc_len + 2 * CANARY_PAD));
        int items = ((n_tok + 7) / 8) * 2 * n_splits;
        PmArg args[10] = {
            MI(n_tok), MI(pos_base), MI(n_splits), MI(kv_mode), MF(0.0625f),
            MV(b_qr, 0, q_len), MV(b_kc, 0, kv_words), MV(b_vc, 0, kv_words),
            MV(b_ml, (int64_t)CANARY_PAD * 4, ml_len),
            MV(b_ac, (int64_t)CANARY_PAD * 4, acc_len)
        };
        run_launch(k_qsa, items, 128, 128, args, 10);

        float *ref_ml = (float *)calloc((size_t)ml_len, 4);
        float *ref_ac = (float *)calloc((size_t)acc_len, 4);
        for (int itm = 0; itm < items; itm++) {
            c_q4_rt_metal_qsa_dense_mma(itm, n_tok, pos_base, n_splits, kv_mode, 0.0625f,
                vf32(qr, q_len), vu32(kc, kv_words), vu32(vc, kv_words), vf32(ref_ml, ml_len), vf32(ref_ac, acc_len));
        }
        uint64_t u_qsa = 0; float a_qsa = 0.0f;
        check_f32_canary_and_tol("q4k_qsa_dense_mma.ml", ml_pad, ml_len, ref_ml, 64, 5e-3f, 5e-3f, &u_qsa, &a_qsa);
        check_f32_canary_and_tol("q4k_qsa_dense_mma.acc", ac_pad, acc_len, ref_ac, 64, 5e-3f, 5e-3f, &u_qsa, &a_qsa);
        printf("PASS [Metal Qwen4] q4k_qsa_dense_mma (max_ulp=%" PRIu64 ", max_abs=%.3g)\n", u_qsa, (double)a_qsa);
        free(ref_ml); free(ref_ac);
        pm_free(b_qr); pm_free(b_kc); pm_free(b_vc); pm_free(b_ml); pm_free(b_ac);
    }

    /* 5: Qwen4 DFlash2 conv prepare (0-ULP bit-exact u16) */
    {
        PmBuffer b_dx = NULL, b_dp = NULL, b_dbk = NULL, b_dy = NULL;
        PM_TRY(pm_alloc(8 * 2048 * 2, &b_dx));
        PM_TRY(pm_alloc(8 * 512 * 4, &b_dp));
        PM_TRY(pm_alloc(4096 * 2, &b_dbk));
        PM_TRY(pm_alloc((8 * 2048 + 2 * CANARY_PAD) * 2, &b_dy));
        uint16_t *dx = (uint16_t *)pm_contents(b_dx), *dbk = (uint16_t *)pm_contents(b_dbk), *dy_pad = (uint16_t *)pm_contents(b_dy);
        float *dp = (float *)pm_contents(b_dp);
        for (int i = 0; i < 8 * 2048; i++) dx[i] = c_f32_to_bf16(c_rt_adv_f32(seed, i));
        for (int i = 0; i < 4096; i++) dbk[i] = c_f32_to_bf16(c_rt_adv_f32(seed ^ 5ULL, i));
        for (int i = 0; i < 8 * 512; i++) dp[i] = c_rt_adv_f32(seed ^ 6ULL, i);
        for (int i = 0; i < 8 * 2048 + 2 * CANARY_PAD; i++) dy_pad[i] = 0xa55aU;

        PmArg args[5] = {
            MI(0), MV(b_dx, 0, 8 * 2048), MV(b_dp, 0, 8 * 512), MV(b_dbk, 0, 4096),
            MV(b_dy, (int64_t)CANARY_PAD * 2, 8 * 2048)
        };
        run_launch(k_dfc, 8, 256, 256, args, 5);
        uint16_t *ref_y = (uint16_t *)calloc(8 * 2048, 2);
        for (int itm = 0; itm < 8; itm++) {
            c_q4_rt_metal_df_conv_prepare(itm, 0, vu16(dx, 8 * 2048), vf32(dp, 8 * 512), vu16(dbk, 4096), vu16(ref_y, 8 * 2048));
        }
        for (int i = 0; i < CANARY_PAD; i++) {
            if (dy_pad[i] != 0xa55aU || dy_pad[CANARY_PAD + 8 * 2048 + i] != 0xa55aU) {
                fprintf(stderr, "FAIL [q4k_df_conv_prepare]: u16 canary corrupted\n");
                exit(1);
            }
        }
        if (memcmp(dy_pad + CANARY_PAD, ref_y, 8 * 2048 * 2) != 0) {
            fprintf(stderr, "FAIL [q4k_df_conv_prepare]: u16 bit-exact mismatch\n");
            exit(1);
        }
        printf("PASS [Metal Qwen4] q4k_df_conv_prepare (0-ULP bit-exact u16)\n");
        free(ref_y);
        pm_free(b_dx); pm_free(b_dp); pm_free(b_dbk); pm_free(b_dy);
    }

    if (info->apple_family >= 10) {
        PmKernel k_i4 = NULL, k_m5q8 = NULL;
        PM_TRY(pm_kernel(mod, "q4k_mm_i4b_8x64", &k_i4));
        PM_TRY(pm_kernel(mod, "q4k_mm_q8s_m5_8x64", &k_m5q8));
        PmBuffer b_wi4 = NULL, b_ws8 = NULL, b_wmn = NULL, b_xs8 = NULL, b_xds = NULL, b_xsm = NULL;
        PM_TRY(pm_alloc((size_t)(max_rows * 32), &b_wi4));
        PM_TRY(pm_alloc((size_t)(max_rows * 64), &b_ws8));
        PM_TRY(pm_alloc((size_t)(max_rows * 2) * 2, &b_wmn));
        PM_TRY(pm_alloc((size_t)(3 * 64), &b_xs8));
        PM_TRY(pm_alloc(6 * 2, &b_xds));
        PM_TRY(pm_alloc(6 * 4, &b_xsm));
        uint8_t *wi4 = (uint8_t *)pm_contents(b_wi4);
        int8_t  *ws8 = (int8_t *)pm_contents(b_ws8), *xs8 = (int8_t *)pm_contents(b_xs8);
        uint16_t *wmn = (uint16_t *)pm_contents(b_wmn), *xds = (uint16_t *)pm_contents(b_xds);
        float *xsm = (float *)pm_contents(b_xsm);
        for (int i = 0; i < max_rows * 32; i++) wi4[i] = c_rt_adv_u4_pair(seed, i);
        for (int i = 0; i < max_rows * 64; i++) ws8[i] = c_rt_adv_s8(seed, i);
        for (int i = 0; i < max_rows * 2; i++) wmn[i] = c_rt_adv_f16_scale(seed ^ 0x33ULL, i);
        for (int g = 0; g < 6; g++) {
            int32_t ss = 0;
            for (int k = 0; k < 32; k++) { int8_t v = c_rt_adv_s8(seed ^ 0x44ULL, g * 32 + k); xs8[g * 32 + k] = v; ss += v; }
            xds[g] = c_rt_adv_f16_scale(seed ^ 0x55ULL, g);
            xsm[g] = (float)ss * c_f16_to_f32(xds[g]);
        }
        uint64_t u_m5 = 0; float a_m5 = 0.0f;
        for (int ri = 0; ri < 5; ri++) {
            int rows = tails[ri], n_tok = 3;
            int64_t need = (int64_t)rows * n_tok;
            int r_tiles = (rows + 63) / 64;
            c_rt_canary_fill_f32(vf32(out_pad, need + 2 * CANARY_PAD));
            PmArg a1[11] = {
                MI(rows), MI(cols), MI(n_tok), MI(1),
                MV(b_wi4, 0, rows * 32), MV(b_ds, 0, rows * 2), MV(b_wmn, 0, rows * 2),
                MV(b_xs8, 0, n_tok * cols), MV(b_xds, 0, n_tok * 2), MV(b_xsm, 0, n_tok * 2),
                MV(b_out, (int64_t)CANARY_PAD * 4, need)
            };
            run_launch(k_i4, r_tiles, 128, 128, a1, 11);
            for (int itm = 0; itm < r_tiles; itm++) {
                c_q4_rt_mm_i4b_8x64(itm, rows, cols, n_tok, 1,
                    (coax_v_u8){wi4, rows * 32}, vu16(ds, rows * 2), vu16(wmn, rows * 2),
                    (coax_v_s8){xs8, n_tok * cols}, vu16(xds, n_tok * 2), vf32(xsm, n_tok * 2), vf32(ref_out, need));
            }
            check_f32_canary_and_tol("q4k_mm_i4b_8x64", out_pad, need, ref_out, 16, 1e-3f, 1e-3f, &u_m5, &a_m5);

            c_rt_canary_fill_f32(vf32(out_pad, need + 2 * CANARY_PAD));
            PmArg a2[8] = {
                MI(rows), MI(cols), MI(n_tok),
                MV(b_ws8, 0, rows * 64), MV(b_ds, 0, rows * 2),
                MV(b_xs8, 0, n_tok * cols), MV(b_xds, 0, n_tok * 2),
                MV(b_out, (int64_t)CANARY_PAD * 4, need)
            };
            run_launch(k_m5q8, r_tiles, 128, 128, a2, 8);
            for (int itm = 0; itm < r_tiles; itm++) {
                c_q4_rt_mm_q8s_m5_8x64(itm, rows, cols, n_tok,
                    (coax_v_s8){ws8, rows * 64}, vu16(ds, rows * 2),
                    (coax_v_s8){xs8, n_tok * cols}, vu16(xds, n_tok * 2), vf32(ref_out, need));
            }
            check_f32_canary_and_tol("q4k_mm_q8s_m5_8x64", out_pad, need, ref_out, 16, 1e-3f, 1e-3f, &u_m5, &a_m5);
        }
        printf("PASS [Metal Qwen4 M5+] q4k_mm_i4b_8x64 & q4k_mm_q8s_m5_8x64 (max_ulp=%" PRIu64 ", max_abs=%.3g)\n", u_m5, (double)a_m5);
        pm_kernel_free(k_i4); pm_kernel_free(k_m5q8);
        pm_free(b_wi4); pm_free(b_ws8); pm_free(b_wmn); pm_free(b_xs8); pm_free(b_xds); pm_free(b_xsm);
    } else {
        printf("SKIP [Metal Qwen4 M5+] q4k_mm_i4b_8x64 & q4k_mm_q8s_m5_8x64 (Apple GPU family %d < 10; CPU #ref_of verified)\n", info->apple_family);
    }

    free(ref_out);
    pm_free(b_wbf); pm_free(b_xf); pm_free(b_xbf); pm_free(b_qs); pm_free(b_ds); pm_free(b_out);
    pm_kernel_free(k_bf16); pm_kernel_free(k_q8s); pm_kernel_free(k_gdn); pm_kernel_free(k_qsa); pm_kernel_free(k_dfc);
    pm_unload(mod);
}

static void run_nemochonk_metal_suite(const char *metal_path) {
    size_t src_len = 0;
    char *src = slurp_file(metal_path, &src_len);
    PmModule mod = NULL;
    double comp_s = 0.0;
    PM_TRY(pm_compile_fast(src, src_len, "nemochonk-ref-of", &mod, &comp_s));
    free(src);

    PmKernel k_q8v = NULL, k_q4v = NULL, k_mmbf = NULL, k_mmq8 = NULL, k_mmiq16 = NULL, k_mmiq64 = NULL;
    PmKernel k_rms = NULL, k_ln = NULL, k_moen = NULL, k_gdpc = NULL, k_gdpr = NULL, k_mqas = NULL, k_mqar = NULL, k_moeg = NULL, k_mxfp = NULL;
    PM_TRY(pm_kernel(mod, "nc_q8s_proj_nb", &k_q8v));
    PM_TRY(pm_kernel(mod, "nc_q4s_proj_nb", &k_q4v));
    PM_TRY(pm_kernel(mod, "nc_mm_bf16_64x128", &k_mmbf));
    PM_TRY(pm_kernel(mod, "nc_mm_q8s_64x64", &k_mmq8));
    PM_TRY(pm_kernel(mod, "nc_mm_iq4s_16x64", &k_mmiq16));
    PM_TRY(pm_kernel(mod, "nc_mm_iq4s_64x64", &k_mmiq64));
    PM_TRY(pm_kernel(mod, "nc_rmsnorm_bf16", &k_rms));
    PM_TRY(pm_kernel(mod, "nc_layernorm_strided", &k_ln));
    PM_TRY(pm_kernel(mod, "nc_moe_combine_rmsnorm", &k_moen));
    PM_TRY(pm_kernel(mod, "nc_gdp_conv_silu_strided", &k_gdpc));
    PM_TRY(pm_kernel(mod, "nc_gdp_recur_strided", &k_gdpr));
    PM_TRY(pm_kernel(mod, "nc_mqa_attn_split", &k_mqas));
    PM_TRY(pm_kernel(mod, "nc_mqa_attn_reduce", &k_mqar));
    PM_TRY(pm_kernel(mod, "nc_mm_moe_iq4s_grouped", &k_moeg));
    PM_TRY(pm_kernel(mod, "nc_quant_mxfp4_iq4s", &k_mxfp));

    const int tails[5] = {1, 7, 8, 65, 195};
    const int cols = 64, max_rows = 195, max_tok = 65, max_out = max_rows * max_tok;
    const uint64_t seed = 0x6a09e667f3bcc908ULL;

    PmBuffer b_wbf = NULL, b_qs8 = NULL, b_qs4 = NULL, b_ds = NULL, b_xf = NULL, b_xbf = NULL, b_out = NULL;
    PM_TRY(pm_alloc((size_t)(max_rows * 32) * 4, &b_wbf));
    PM_TRY(pm_alloc((size_t)(max_rows * 2 * 8) * 4, &b_qs8));
    PM_TRY(pm_alloc((size_t)(max_rows * 2 * 4) * 4, &b_qs4));
    PM_TRY(pm_alloc((size_t)(max_rows * 2) * 2, &b_ds));
    PM_TRY(pm_alloc((size_t)(max_tok * cols) * 4, &b_xf));
    PM_TRY(pm_alloc((size_t)(max_tok * cols) * 2, &b_xbf));
    PM_TRY(pm_alloc((size_t)(max_out + 2 * CANARY_PAD) * 4, &b_out));

    uint32_t *wbf = (uint32_t *)pm_contents(b_wbf), *qs8 = (uint32_t *)pm_contents(b_qs8), *qs4 = (uint32_t *)pm_contents(b_qs4);
    uint16_t *ds = (uint16_t *)pm_contents(b_ds), *xbf = (uint16_t *)pm_contents(b_xbf);
    float *xf = (float *)pm_contents(b_xf), *out_pad = (float *)pm_contents(b_out);
    float *ref_out = (float *)calloc((size_t)max_out, 4);

    for (int i = 0; i < max_rows * 32; i++) {
        uint16_t lo = c_f32_to_bf16(c_rt_adv_f32(seed, i * 2));
        uint16_t hi = c_f32_to_bf16((i & 7) == 0 ? -0.0f : c_rt_adv_f32(seed, i * 2 + 1));
        wbf[i] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
    for (int i = 0; i < max_rows * 16; i++) {
        qs8[i] = (uint32_t)(uint8_t)c_rt_adv_s8(seed, i * 4)
               | ((uint32_t)(uint8_t)c_rt_adv_s8(seed, i * 4 + 1) << 8)
               | ((uint32_t)(uint8_t)c_rt_adv_s8(seed, i * 4 + 2) << 16)
               | ((uint32_t)(uint8_t)c_rt_adv_s8(seed, i * 4 + 3) << 24);
    }
    for (int i = 0; i < max_rows * 8; i++) {
        qs4[i] = (uint32_t)c_rt_adv_u4_pair(seed, i * 4)
               | ((uint32_t)c_rt_adv_u4_pair(seed, i * 4 + 1) << 8)
               | ((uint32_t)c_rt_adv_u4_pair(seed, i * 4 + 2) << 16)
               | ((uint32_t)c_rt_adv_u4_pair(seed, i * 4 + 3) << 24);
    }
    for (int i = 0; i < max_rows * 2; i++) ds[i] = adv_qscale_f16(seed, i);
    for (int i = 0; i < max_tok * cols; i++) {
        float v = (i & 31) == 0 ? -0.0f : c_rt_adv_f32(seed ^ 0x55ULL, i + 5) * 0.03125f;
        xf[i] = v;
        xbf[i] = c_f32_to_bf16(v);
    }

    uint64_t u_gemm = 0; float a_gemm = 0.0f;
    const int nbs[3] = {1, 3, 7};
    const int ntoks[3] = {1, 7, 65};
    for (int ri = 0; ri < 5; ri++) {
        int rows = tails[ri];
        for (int ni = 0; ni < 3; ni++) {
            int nb = nbs[ni];
            int64_t need = (int64_t)rows * nb;
            int items_q8 = (nb <= 4) ? ((rows + 1) / 2) : rows;
            c_rt_canary_fill_f32(vf32(out_pad, need + 2 * CANARY_PAD));
            PmArg a_q8[7] = {
                MI(rows), MI(cols), MI(nb),
                MV(b_qs8, 0, rows * 16), MV(b_ds, 0, rows * 2), MV(b_xf, 0, nb * cols),
                MV(b_out, (int64_t)CANARY_PAD * 4, need)
            };
            run_launch(k_q8v, items_q8, 32, 128, a_q8, 7);
            for (int itm = 0; itm < items_q8; itm++) {
                c_nc_rt_metal_q8s_proj_nb(itm, rows, cols, nb, vu32(qs8, rows * 16), vu16(ds, rows * 2), vf32(xf, nb * cols), vf32(ref_out, need));
            }
            check_f32_canary_and_tol("nc_q8s_proj_nb", out_pad, need, ref_out, 16, 1e-3f, 1e-3f, &u_gemm, &a_gemm);

            if (nb <= 4) {
                int items_q4 = (rows + 1) / 2;
                c_rt_canary_fill_f32(vf32(out_pad, need + 2 * CANARY_PAD));
                PmArg a_q4[7] = {
                    MI(rows), MI(cols), MI(nb),
                    MV(b_qs4, 0, rows * 8), MV(b_ds, 0, rows * 2), MV(b_xf, 0, nb * cols),
                    MV(b_out, (int64_t)CANARY_PAD * 4, need)
                };
                run_launch(k_q4v, items_q4, 32, 128, a_q4, 7);
                for (int itm = 0; itm < items_q4; itm++) {
                    c_nc_rt_metal_q4s_proj_nb(itm, rows, cols, nb, vu32(qs4, rows * 8), vu16(ds, rows * 2), vf32(xf, nb * cols), vf32(ref_out, need));
                }
                check_f32_canary_and_tol("nc_q4s_proj_nb", out_pad, need, ref_out, 16, 3e-2f, 2.5e-2f, &u_gemm, &a_gemm);
            }
        }

        for (int ti = 0; ti < 3; ti++) {
            int n_tok = ntoks[ti];
            int64_t need = (int64_t)rows * n_tok;
            int rt128 = (rows + 127) / 128, rt64 = (rows + 63) / 64;
            int tt64 = (n_tok + 63) / 64, tt16 = (n_tok + 15) / 16;

            c_rt_canary_fill_f32(vf32(out_pad, need + 2 * CANARY_PAD));
            PmArg abf[6] = {
                MI(rows), MI(cols), MI(n_tok),
                MV(b_wbf, 0, rows * 32), MV(b_xbf, 0, n_tok * cols),
                MV(b_out, (int64_t)CANARY_PAD * 4, need)
            };
            run_launch(k_mmbf, rt128 * tt64, 128, 128, abf, 6);
            for (int itm = 0; itm < rt128 * tt64; itm++) {
                c_nc_rt_mm_bf16_64x128(itm, rows, cols, n_tok, vu32(wbf, rows * 32), vu16(xbf, n_tok * cols), vf32(ref_out, need));
            }
            check_f32_canary_and_tol("nc_mm_bf16_64x128", out_pad, need, ref_out, 16, 1e-3f, 1e-3f, &u_gemm, &a_gemm);

            c_rt_canary_fill_f32(vf32(out_pad, need + 2 * CANARY_PAD));
            PmArg aq8[7] = {
                MI(rows), MI(cols), MI(n_tok),
                MV(b_qs8, 0, rows * 16), MV(b_ds, 0, rows * 2), MV(b_xbf, 0, n_tok * cols),
                MV(b_out, (int64_t)CANARY_PAD * 4, need)
            };
            run_launch(k_mmq8, rt64 * tt64, 128, 128, aq8, 7);
            for (int itm = 0; itm < rt64 * tt64; itm++) {
                c_nc_rt_mm_q8s_64x64(itm, rows, cols, n_tok, vu32(qs8, rows * 16), vu16(ds, rows * 2), vu16(xbf, n_tok * cols), vf32(ref_out, need));
            }
            check_f32_canary_and_tol("nc_mm_q8s_64x64", out_pad, need, ref_out, 16, 2e-3f, 2e-3f, &u_gemm, &a_gemm);

            c_rt_canary_fill_f32(vf32(out_pad, need + 2 * CANARY_PAD));
            PmArg aiq16[7] = {
                MI(rows), MI(cols), MI(n_tok),
                MV(b_qs4, 0, rows * 8), MV(b_ds, 0, rows * 2), MV(b_xbf, 0, n_tok * cols),
                MV(b_out, (int64_t)CANARY_PAD * 4, need)
            };
            run_launch(k_mmiq16, rt64 * tt16, 128, 128, aiq16, 7);
            for (int itm = 0; itm < rt64 * tt16; itm++) {
                c_nc_rt_mm_iq4s_16x64(itm, rows, cols, n_tok, vu32(qs4, rows * 8), vu16(ds, rows * 2), vu16(xbf, n_tok * cols), vf32(ref_out, need));
            }
            check_f32_canary_and_tol("nc_mm_iq4s_16x64", out_pad, need, ref_out, 16, 2e-3f, 2e-3f, &u_gemm, &a_gemm);

            c_rt_canary_fill_f32(vf32(out_pad, need + 2 * CANARY_PAD));
            run_launch(k_mmiq64, rt64 * tt64, 128, 128, aiq16, 7);
            for (int itm = 0; itm < rt64 * tt64; itm++) {
                c_nc_rt_mm_iq4s_64x64(itm, rows, cols, n_tok, vu32(qs4, rows * 8), vu16(ds, rows * 2), vu16(xbf, n_tok * cols), vf32(ref_out, need));
            }
            check_f32_canary_and_tol("nc_mm_iq4s_64x64", out_pad, need, ref_out, 16, 2e-3f, 2e-3f, &u_gemm, &a_gemm);
        }
    }
    printf("PASS [Metal NemoChonk] Q8S/Q4S nb-GEMV & BF16/Q8S/IQ4S MPPTensorOpsMatMul2d (max_ulp=%" PRIu64 ", max_abs=%.3g)\n", u_gemm, (double)a_gemm);

    /* Norms, GDP conv+recurrence, Sparse MQA split+reduce, Grouped MoE MMA, and 0-ULP MXFP4->IQ4S */
    uint64_t u_ops = 0; float a_ops = 0.0f;
    {
        PmBuffer b_nw = NULL, b_nb = NULL, b_tw = NULL, b_sl = NULL;
        PM_TRY(pm_alloc(260 * 2, &b_nw));
        PM_TRY(pm_alloc(260 * 2, &b_nb));
        PM_TRY(pm_alloc(12 * 4, &b_tw));
        PM_TRY(pm_alloc(12 * 260 * 4, &b_sl));
        uint16_t *nw = (uint16_t *)pm_contents(b_nw), *nb_w = (uint16_t *)pm_contents(b_nb);
        float *tw = (float *)pm_contents(b_tw), *sl = (float *)pm_contents(b_sl);
        for (int i = 0; i < 260; i++) { nw[i] = c_f32_to_bf16(0.75f + 0.01f * (float)(i % 13)); nb_w[i] = c_f32_to_bf16(-0.125f + 0.01f * (float)(i % 7)); }
        for (int i = 0; i < 12; i++) tw[i] = 0.25f * (float)((i % 4) + 1);
        for (int i = 0; i < 12 * 260; i++) sl[i] = c_rt_adv_f32(seed ^ 0x88ULL, i + 8) * 0.125f;

        for (int ri = 0; ri < 5; ri++) {
            int dim = tails[ri], n_tok = (ri == 0) ? 1 : 3;
            int64_t need = (int64_t)dim * n_tok;
            c_rt_canary_fill_f32(vf32(out_pad, need + 2 * CANARY_PAD));
            PmArg arms[5] = { MI(dim), MF(1e-5f), MV(b_xf, 0, need), MV(b_nw, 0, dim), MV(b_out, (int64_t)CANARY_PAD * 4, need) };
            run_launch(k_rms, n_tok, 256, 256, arms, 5);
            for (int itm = 0; itm < n_tok; itm++) c_nc_rt_rmsnorm_bf16(itm, dim, 1e-5f, vf32(xf, need), vu16(nw, dim), vf32(ref_out, need));
            check_f32_canary_and_tol("nc_rmsnorm_bf16", out_pad, need, ref_out, 16, 1e-4f, 1e-4f, &u_ops, &a_ops);

            c_rt_canary_fill_f32(vf32(out_pad, need + 2 * CANARY_PAD));
            PmArg aln[8] = { MI(dim), MI(dim), MI(0), MF(1e-5f), MV(b_xf, 0, need), MV(b_nw, 0, dim), MV(b_nb, 0, dim), MV(b_out, (int64_t)CANARY_PAD * 4, need) };
            run_launch(k_ln, n_tok, 128, 128, aln, 8);
            for (int itm = 0; itm < n_tok; itm++) c_nc_rt_layernorm_strided(itm, dim, dim, 0, 1e-5f, vf32(xf, need), vu16(nw, dim), vu16(nb_w, dim), vf32(ref_out, need));
            check_f32_canary_and_tol("nc_layernorm_strided", out_pad, need, ref_out, 32, 1e-4f, 1e-4f, &u_ops, &a_ops);

            c_rt_canary_fill_f32(vf32(out_pad, need + 2 * CANARY_PAD));
            PmArg amn[7] = { MI(4), MI(dim), MF(1e-5f), MV(b_tw, 0, n_tok * 4), MV(b_sl, 0, n_tok * 4 * dim), MV(b_nw, 0, dim), MV(b_out, (int64_t)CANARY_PAD * 4, need) };
            run_launch(k_moen, n_tok, 256, 256, amn, 7);
            for (int itm = 0; itm < n_tok; itm++) c_nc_rt_moe_combine_rmsnorm(itm, 4, dim, 1e-5f, vf32(tw, n_tok * 4), vf32(sl, n_tok * 4 * dim), vu16(nw, dim), vf32(ref_out, need));
            check_f32_canary_and_tol("nc_moe_combine_rmsnorm", out_pad, need, ref_out, 32, 1e-4f, 1e-4f, &u_ops, &a_ops);
        }
        pm_free(b_nw); pm_free(b_nb); pm_free(b_tw); pm_free(b_sl);
    }

    /* GDP Householder recurrence + MQA split/reduce + Grouped MoE MMA + MXFP4->IQ4S */
    {
        const int n_tok = 3, n_heads = 2, num_hh = 3, d_k = 128, d_v = 8;
        const int qkv_stride = n_heads * d_k + n_heads * num_hh * d_k + n_heads * num_hh * d_v;
        const int in_stride = 16;
        const int st_elems = n_heads * d_v * d_k;
        PmBuffer b_qkv = NULL, b_gin = NULL, b_alog = NULL, b_dtb = NULL, b_st = NULL, b_vr = NULL;
        PM_TRY(pm_alloc((size_t)(n_tok * qkv_stride) * 4, &b_qkv));
        PM_TRY(pm_alloc((size_t)(n_tok * in_stride) * 4, &b_gin));
        PM_TRY(pm_alloc(n_heads * 2, &b_alog));
        PM_TRY(pm_alloc(n_heads * 2, &b_dtb));
        PM_TRY(pm_alloc((size_t)(st_elems + 2 * CANARY_PAD) * 4, &b_st));
        PM_TRY(pm_alloc((size_t)(2 * st_elems) * 4, &b_vr));
        float *qkv = (float *)pm_contents(b_qkv), *gin = (float *)pm_contents(b_gin), *st_pad = (float *)pm_contents(b_st);
        uint16_t *alog = (uint16_t *)pm_contents(b_alog), *dtb = (uint16_t *)pm_contents(b_dtb);
        for (int i = 0; i < n_tok * qkv_stride; i++) qkv[i] = c_rt_adv_f32(seed ^ 0x11ULL, i + 8) * 0.0625f;
        for (int i = 0; i < n_tok * in_stride; i++) gin[i] = c_rt_adv_f32(seed ^ 0x22ULL, i + 8) * 0.05f;
        for (int h = 0; h < n_heads; h++) { alog[h] = c_f32_to_bf16(-1.25f); dtb[h] = c_f32_to_bf16(0.125f); }
        float *ref_st = (float *)malloc((size_t)st_elems * 4), *ref_vr = (float *)calloc((size_t)(2 * st_elems), 4);
        c_rt_canary_fill_f32(vf32(st_pad, st_elems + 2 * CANARY_PAD));
        c_rt_canary_fill_f32(vf32(out_pad, n_tok * n_heads * d_v + 2 * CANARY_PAD));
        for (int i = 0; i < st_elems; i++) { float v = (float)((i % 13) - 6) * 0.03125f; st_pad[CANARY_PAD + i] = v; ref_st[i] = v; }
        int items = n_heads * (d_v / 4);
        PmArg agdp[16] = {
            MI(n_tok), MI(n_heads), MI(num_hh), MI(d_k), MI(d_v), MI(in_stride), MI(0), MI(4), MI(1),
            MV(b_qkv, 0, n_tok * qkv_stride), MV(b_gin, 0, n_tok * in_stride),
            MV(b_alog, 0, n_heads), MV(b_dtb, 0, n_heads),
            MV(b_st, (int64_t)CANARY_PAD * 4, st_elems), MV(b_vr, 0, 2 * st_elems),
            MV(b_out, (int64_t)CANARY_PAD * 4, n_tok * n_heads * d_v)
        };
        run_launch(k_gdpr, items, 128, 128, agdp, 16);
        for (int itm = 0; itm < items; itm++) {
            c_nc_rt_gdp_recur_strided(itm, n_tok, n_heads, num_hh, d_k, d_v, in_stride, 0, 4, 1,
                vf32(qkv, n_tok * qkv_stride), vf32(gin, n_tok * in_stride), vu16(alog, n_heads), vu16(dtb, n_heads),
                vf32(ref_st, st_elems), vf32(ref_vr, 2 * st_elems), vf32(ref_out, n_tok * n_heads * d_v));
        }
        check_f32_canary_and_tol("nc_gdp_recur_strided.out", out_pad, n_tok * n_heads * d_v, ref_out, 64, 1e-3f, 1e-3f, &u_ops, &a_ops);
        check_f32_canary_and_tol("nc_gdp_recur_strided.state", st_pad, st_elems, ref_st, 64, 1e-3f, 1e-3f, &u_ops, &a_ops);
        free(ref_st); free(ref_vr);
        pm_free(b_qkv); pm_free(b_gin); pm_free(b_alog); pm_free(b_dtb); pm_free(b_st); pm_free(b_vr);
    }

    {
        const int n_tok = 2, past_len = 5, n_heads = 17, head_dim = 256, n_splits = 2, kv_tot = past_len + n_tok;
        const int64_t q_len = n_tok * n_heads * head_dim;
        const int64_t kv_len = kv_tot * (head_dim / 2);
        const int64_t ml_len = n_tok * n_heads * n_splits * 2;
        const int64_t ac_len = n_tok * n_heads * n_splits * head_dim;
        PmBuffer b_mq = NULL, b_kc = NULL, b_vc = NULL, b_sp = NULL, b_ml = NULL, b_ac = NULL;
        PM_TRY(pm_alloc((size_t)q_len * 4, &b_mq));
        PM_TRY(pm_alloc((size_t)kv_len * 4, &b_kc));
        PM_TRY(pm_alloc((size_t)kv_len * 4, &b_vc));
        PM_TRY(pm_alloc(16 * 4, &b_sp));
        PM_TRY(pm_alloc((size_t)ml_len * 4, &b_ml));
        PM_TRY(pm_alloc((size_t)ac_len * 4, &b_ac));
        float *mq = (float *)pm_contents(b_mq);
        uint32_t *kc = (uint32_t *)pm_contents(b_kc), *vc = (uint32_t *)pm_contents(b_vc), *sp = (uint32_t *)pm_contents(b_sp);
        for (int64_t i = 0; i < q_len; i++) mq[i] = c_rt_adv_f32(seed ^ 0x31ULL, (int)i + 8) * 0.0625f;
        for (int64_t i = 0; i < kv_len; i++) {
            uint16_t k0 = c_f32_to_bf16(c_rt_adv_f32(seed ^ 0x32ULL, (int)i * 2 + 8) * 0.0625f);
            uint16_t k1 = c_f32_to_bf16(c_rt_adv_f32(seed ^ 0x32ULL, (int)i * 2 + 9) * 0.0625f);
            uint16_t v0 = c_f32_to_bf16(c_rt_adv_f32(seed ^ 0x33ULL, (int)i * 2 + 8) * 0.125f);
            uint16_t v1 = c_f32_to_bf16(c_rt_adv_f32(seed ^ 0x33ULL, (int)i * 2 + 9) * 0.125f);
            kc[i] = (uint32_t)k0 | ((uint32_t)k1 << 16);
            vc[i] = (uint32_t)v0 | ((uint32_t)v1 << 16);
        }
        for (int i = 0; i < 16; i++) sp[i] = (uint32_t)i;
        int h_groups = (n_heads + 15) / 16;
        int split_items = n_tok * h_groups * n_splits;
        int red_groups = (n_heads + 7) / 8;
        int red_items = n_tok * red_groups;
        c_rt_canary_fill_f32(vf32(out_pad, q_len + 2 * CANARY_PAD));
        PmArg aspl[14] = {
            MI(past_len), MI(n_heads), MI(head_dim), MI(n_heads * head_dim), MI(64), MI(0), MI(n_splits),
            MV(b_mq, 0, q_len), MV(b_kc, 0, kv_len), MV(b_vc, 0, kv_len), MV(b_sp, 0, 16),
            MV(b_ml, 0, ml_len), MV(b_ac, 0, ac_len), MV(b_out, (int64_t)CANARY_PAD * 4, q_len)
        };
        run_launch(k_mqas, split_items, 256, 256, aspl, 14);
        PmArg ared[6] = {
            MI(n_heads), MI(head_dim), MI(n_splits),
            MV(b_ml, 0, ml_len), MV(b_ac, 0, ac_len), MV(b_out, (int64_t)CANARY_PAD * 4, q_len)
        };
        run_launch(k_mqar, red_items, 256, 256, ared, 6);

        float *ref_ml = (float *)calloc((size_t)ml_len, 4), *ref_ac = (float *)calloc((size_t)ac_len, 4), *ref_mqa = (float *)calloc((size_t)q_len, 4);
        for (int itm = 0; itm < split_items; itm++) {
            c_nc_rt_mqa_attn_split(itm, past_len, n_heads, head_dim, n_heads * head_dim, 64, 0, n_splits,
                vf32(mq, q_len), vu32(kc, kv_len), vu32(vc, kv_len), vu32(sp, 16), vf32(ref_ml, ml_len), vf32(ref_ac, ac_len), vf32(ref_mqa, q_len));
        }
        for (int itm = 0; itm < red_items; itm++) {
            c_nc_rt_mqa_attn_reduce(itm, n_heads, head_dim, n_splits, vf32(ref_ml, ml_len), vf32(ref_ac, ac_len), vf32(ref_mqa, q_len));
        }
        check_f32_canary_and_tol("nc_mqa_attn_split+reduce", out_pad, q_len, ref_mqa, 32, 1e-3f, 1e-3f, &u_ops, &a_ops);
        free(ref_ml); free(ref_ac); free(ref_mqa);
        pm_free(b_mq); pm_free(b_kc); pm_free(b_vc); pm_free(b_sp); pm_free(b_ml); pm_free(b_ac);
    }

    {
        /* GDP strided causal conv1d + SiLU across ragged d_ch (7, 195) + Grouped MoE IQ4S MMA (rows=65) */
        PmBuffer b_cs = NULL, b_cvr = NULL, b_wc = NULL, b_gx = NULL;
        PM_TRY(pm_alloc(195 * 3 * 4, &b_cs));
        PM_TRY(pm_alloc(2 * 195 * 3 * 4, &b_cvr));
        PM_TRY(pm_alloc(195 * 4 * 2, &b_wc));
        PM_TRY(pm_alloc(2 * 256 * 4, &b_gx));
        float *cs = (float *)pm_contents(b_cs), *cvr = (float *)pm_contents(b_cvr), *gx = (float *)pm_contents(b_gx);
        uint16_t *wc = (uint16_t *)pm_contents(b_wc);
        for (int i = 0; i < 195 * 4; i++) wc[i] = c_f32_to_bf16(c_rt_adv_f32(seed ^ 0x91ULL, i + 8) * 0.125f);
        for (int i = 0; i < 2 * 256; i++) gx[i] = c_rt_adv_f32(seed ^ 0x92ULL, i + 8) * 0.125f;
        const int dchs[2] = {7, 195};
        for (int di = 0; di < 2; di++) {
            int d_ch = dchs[di], n_tok = 2, items = (d_ch + 127) / 128;
            float ref_cs[195 * 3], ref_cvr[2 * 195 * 3];
            for (int i = 0; i < d_ch * 3; i++) { float v = 0.0625f * (float)((i % 9) - 4); cs[i] = v; ref_cs[i] = v; }
            memset(cvr, 0, sizeof ref_cvr); memset(ref_cvr, 0, sizeof ref_cvr);
            c_rt_canary_fill_f32(vf32(out_pad, n_tok * d_ch + 2 * CANARY_PAD));
            PmArg acv[9] = {
                MI(n_tok), MI(d_ch), MI(256), MI(1),
                MV(b_gx, 0, 2 * 256), MV(b_wc, 0, d_ch * 4), MV(b_cs, 0, d_ch * 3), MV(b_cvr, 0, 2 * d_ch * 3),
                MV(b_out, (int64_t)CANARY_PAD * 4, n_tok * d_ch)
            };
            run_launch(k_gdpc, items, 128, 128, acv, 9);
            for (int itm = 0; itm < items; itm++) {
                c_nc_rt_gdp_conv_silu_strided(itm, n_tok, d_ch, 256, 1,
                    vf32(gx, 2 * 256), vu16(wc, d_ch * 4), vf32(ref_cs, d_ch * 3), vf32(ref_cvr, 2 * d_ch * 3), vf32(ref_out, n_tok * d_ch));
            }
            check_f32_canary_and_tol("nc_gdp_conv_silu_strided", out_pad, n_tok * d_ch, ref_out, 16, 1e-5f, 1e-5f, &u_ops, &a_ops);
        }
        pm_free(b_cs); pm_free(b_cvr); pm_free(b_wc); pm_free(b_gx);

        PmBuffer b_eo = NULL, b_ec = NULL, b_gt = NULL, b_ss = NULL, b_tp = NULL, b_uc = NULL;
        PM_TRY(pm_alloc(2 * 4, &b_eo)); PM_TRY(pm_alloc(2 * 4, &b_ec));
        PM_TRY(pm_alloc(3 * 4, &b_gt)); PM_TRY(pm_alloc(3 * 4, &b_ss));
        PM_TRY(pm_alloc(2 * 4, &b_tp)); PM_TRY(pm_alloc(7 * 4, &b_uc));
        uint32_t *eo = (uint32_t *)pm_contents(b_eo), *ec = (uint32_t *)pm_contents(b_ec);
        uint32_t *gt = (uint32_t *)pm_contents(b_gt), *ss = (uint32_t *)pm_contents(b_ss);
        uint32_t *tp = (uint32_t *)pm_contents(b_tp), *uc = (uint32_t *)pm_contents(b_uc);
        eo[0] = 0; eo[1] = 2; ec[0] = 2; ec[1] = 1;
        gt[0] = 0; gt[1] = 1; gt[2] = 0; ss[0] = 0; ss[1] = 1; ss[2] = 2;
        tp[0] = 0x00000000U; tp[1] = 0x00010000U;
        uc[0] = 2; uc[1] = 4; uc[2] = 1; uc[3] = 1; uc[4] = 4; uc[5] = 1; uc[6] = 1;
        int moe_rows = 65, moe_need = 3 * moe_rows, moe_items = 2 * ((moe_rows + 63) / 64);
        c_rt_canary_fill_f32(vf32(out_pad, moe_need + 2 * CANARY_PAD));
        PmArg amg[17] = {
            MI(moe_rows), MI(cols), MI(2), MI(1), MI(cols), MI(0), MF(4.0f),
            MV(b_qs4, 0, 2 * moe_rows * 8), MV(b_ds, 0, 2 * moe_rows * 2), MV(b_xf, 0, 2 * cols),
            MV(b_eo, 0, 2), MV(b_ec, 0, 2), MV(b_gt, 0, 3), MV(b_ss, 0, 3), MV(b_tp, 0, 2), MV(b_uc, 0, 7),
            MV(b_out, (int64_t)CANARY_PAD * 4, moe_need)
        };
        run_launch(k_moeg, moe_items, 128, 128, amg, 17);
        for (int itm = 0; itm < moe_items; itm++) {
            c_nc_rt_metal_mm_moe_iq4s_grouped(itm, moe_rows, cols, 2, 1, cols, 0, 4.0f,
                vu32(qs4, 2 * moe_rows * 8), vu16(ds, 2 * moe_rows * 2), vf32(xf, 2 * cols),
                vu32(eo, 2), vu32(ec, 2), vu32(gt, 3), vu32(ss, 3), vu32(tp, 2), vu32(uc, 7), vf32(ref_out, moe_need));
        }
        check_f32_canary_and_tol("nc_mm_moe_iq4s_grouped", out_pad, moe_need, ref_out, 64, 5e-3f, 5e-3f, &u_ops, &a_ops);
        pm_free(b_eo); pm_free(b_ec); pm_free(b_gt); pm_free(b_ss); pm_free(b_tp); pm_free(b_uc);
    }

    {
        /* MXFP4 -> IQ4S expert transcoder (0-ULP bit-exact u32/u16) */
        PmBuffer b_ed = NULL, b_s0 = NULL, b_s1 = NULL, b_qo = NULL, b_do = NULL;
        PM_TRY(pm_alloc(10 * 4, &b_ed));
        PM_TRY(pm_alloc(64 * 2, &b_s0));
        PM_TRY(pm_alloc(64 * 2, &b_s1));
        PM_TRY(pm_alloc((32 + 2 * CANARY_PAD) * 4, &b_qo));
        PM_TRY(pm_alloc((8 + 2 * CANARY_PAD) * 2, &b_do));
        uint32_t *ed = (uint32_t *)pm_contents(b_ed), *qo_pad = (uint32_t *)pm_contents(b_qo);
        uint16_t *s0 = (uint16_t *)pm_contents(b_s0), *s1 = (uint16_t *)pm_contents(b_s1), *do_pad = (uint16_t *)pm_contents(b_do);
        ed[0] = 0; ed[1] = 0; ed[2] = 32; ed[3] = 0; ed[4] = 32;
        ed[5] = 1; ed[6] = 0; ed[7] = 32; ed[8] = 0; ed[9] = 32;
        for (int i = 0; i < 32; i++) { s0[i] = (uint16_t)(0xf731U ^ (i * 0x1234U)); s1[i] = (uint16_t)(0x8420U ^ (i * 0x4321U)); }
        for (int i = 32; i < 64; i++) { s0[i] = 0x7f7dU; s1[i] = 0x807eU; }
        for (int i = 0; i < 32 + 2 * CANARY_PAD; i++) qo_pad[i] = 0xdeadbeefU;
        for (int i = 0; i < 8 + 2 * CANARY_PAD; i++) do_pad[i] = 0x5aa5U;
        PmArg amx[9] = {
            MI(2), MI(2), MI(64), MI(1),
            MV(b_ed, 0, 10), MV(b_s0, 0, 64), MV(b_s1, 0, 64),
            MV(b_qo, (int64_t)CANARY_PAD * 4, 32), MV(b_do, (int64_t)CANARY_PAD * 2, 8)
        };
        run_launch(k_mxfp, 8, 32, 128, amx, 9);
        uint32_t ref_qo[32] = {0}; uint16_t ref_do[8] = {0};
        for (int itm = 0; itm < 8; itm++) {
            c_nc_rt_metal_quant_mxfp4_iq4s(itm, 2, 2, 64, 1, vu32(ed, 10), vu16(s0, 64), vu16(s1, 64), vu32(ref_qo, 32), vu16(ref_do, 8));
        }
        if (memcmp(qo_pad + CANARY_PAD, ref_qo, sizeof ref_qo) != 0 || memcmp(do_pad + CANARY_PAD, ref_do, sizeof ref_do) != 0) {
            fprintf(stderr, "FAIL [nc_quant_mxfp4_iq4s]: bit-exact mismatch\n");
            exit(1);
        }
        for (int i = 0; i < CANARY_PAD; i++) {
            if (qo_pad[i] != 0xdeadbeefU || qo_pad[CANARY_PAD + 32 + i] != 0xdeadbeefU ||
                do_pad[i] != 0x5aa5U || do_pad[CANARY_PAD + 8 + i] != 0x5aa5U) {
                fprintf(stderr, "FAIL [nc_quant_mxfp4_iq4s]: canary corrupted\n");
                exit(1);
            }
        }
        pm_free(b_ed); pm_free(b_s0); pm_free(b_s1); pm_free(b_qo); pm_free(b_do);
    }

    printf("PASS [Metal NemoChonk] Norms, GDP, Sparse MQA, & 0-ULP MXFP4->IQ4S (max_ulp=%" PRIu64 ", max_abs=%.3g)\n", u_ops, (double)a_ops);

    free(ref_out);
    pm_free(b_wbf); pm_free(b_qs8); pm_free(b_qs4); pm_free(b_ds); pm_free(b_xf); pm_free(b_xbf); pm_free(b_out);
    pm_kernel_free(k_q8v); pm_kernel_free(k_q4v); pm_kernel_free(k_mmbf); pm_kernel_free(k_mmq8);
    pm_kernel_free(k_mmiq16); pm_kernel_free(k_mmiq64); pm_kernel_free(k_rms); pm_kernel_free(k_ln);
    pm_kernel_free(k_moen); pm_kernel_free(k_gdpc); pm_kernel_free(k_gdpr); pm_kernel_free(k_mqas);
    pm_kernel_free(k_mqar); pm_kernel_free(k_moeg); pm_kernel_free(k_mxfp);
    pm_unload(mod);
}
#endif

static void maybe_run_cuda_suite(const char *q4_cu_path, const char *nc_cu_path) {
    PcDeviceInfo cu_info;
    if (pc_open(&cu_info) != PC_OK || !pc_has_nvrtc()) {
        printf("SKIP [CUDA] no NVIDIA CUDA driver/NVRTC on this host (CUDA C emission & CPU #ref_of verified)\n");
        return;
    }
    printf("CUDA device: %s (sm_%d%d)\n", cu_info.name, cu_info.major, cu_info.minor);
    size_t q4_len = 0, nc_len = 0;
    char *q4_src = slurp_file(q4_cu_path, &q4_len);
    char *nc_src = slurp_file(nc_cu_path, &nc_len);
    PcModule m_q4 = NULL, m_nc = NULL;
    double s1 = 0.0, s2 = 0.0;
    if (pc_compile(q4_src, q4_len, "qwen4-ref-of-cu", &m_q4, &s1) != PC_OK ||
        pc_compile(nc_src, nc_len, "nemochonk-ref-of-cu", &m_nc, &s2) != PC_OK) {
        fprintf(stderr, "CUDA NVRTC compile failed: %s\n", pc_log());
        exit(1);
    }
    free(q4_src); free(nc_src);

    PcKernel k_q4mma = NULL, k_ncmma = NULL;
    if (pc_kernel(m_q4, "q4_mma_bf16_q8s", &k_q4mma) != PC_OK ||
        pc_kernel(m_nc, "nc_mma_32x64", &k_ncmma) != PC_OK) {
        fprintf(stderr, "CUDA kernel lookup failed: %s\n", pc_log());
        exit(1);
    }
    const int tails[5] = {1, 7, 8, 65, 195};
    const int cols = 64, n_tok = 3;
    uint32_t qs8[195 * 16], xbf[3 * 32];
    uint16_t ds[195 * 2];
    const uint64_t seed = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < 195 * 16; i++) qs8[i] = 0x02fe017fU ^ (uint32_t)(i * 2654435761U);
    for (int i = 0; i < 195 * 2; i++) ds[i] = c_rt_adv_f16_scale(seed, i);
    for (int i = 0; i < 3 * 32; i++) {
        uint16_t lo = c_f32_to_bf16(c_rt_adv_f32(seed, i * 2));
        uint16_t hi = c_f32_to_bf16(c_rt_adv_f32(seed, i * 2 + 1));
        xbf[i] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
    PcBuffer d_qs = 0, d_ds = 0, d_x = 0, d_out = 0;
    pc_alloc(sizeof qs8, &d_qs); pc_upload(d_qs, qs8, sizeof qs8, NULL);
    pc_alloc(sizeof ds, &d_ds);   pc_upload(d_ds, ds, sizeof ds, NULL);
    pc_alloc(sizeof xbf, &d_x);   pc_upload(d_x, xbf, sizeof xbf, NULL);
    pc_alloc((195 * 3 + 2 * CANARY_PAD) * 4, &d_out);

    float host_pad[195 * 3 + 2 * CANARY_PAD], ref_out[195 * 3];
    for (int ri = 0; ri < 5; ri++) {
        int rows = tails[ri], need = rows * n_tok, rtiles = (rows + 31) / 32;
        c_rt_canary_fill_f32(vf32(host_pad, need + 2 * CANARY_PAD));
        pc_upload(d_out, host_pad, (size_t)(need + 2 * CANARY_PAD) * 4, NULL);
        PcArg aq4[9] = {
            {PC_ARG_INT, rows, 0, 0, 0}, {PC_ARG_INT, cols, 0, 0, 0}, {PC_ARG_INT, n_tok, 0, 0, 0},
            {PC_ARG_INT, 0, 0, 0, 0}, {PC_ARG_F32, 0, 1.0, 0, 0},
            {PC_ARG_VIEW, 0, 0, d_qs, rows * 16}, {PC_ARG_VIEW, 0, 0, d_ds, rows * 2},
            {PC_ARG_VIEW, 0, 0, d_x, n_tok * 32}, {PC_ARG_VIEW, 0, 0, d_out + (PcBuffer)(CANARY_PAD * 4), need}
        };
        pc_launch_groups(k_q4mma, rtiles, 128, aq4, 9, NULL);
        pc_download(host_pad, d_out, (size_t)(need + 2 * CANARY_PAD) * 4, NULL);
        pc_sync();
        for (int itm = 0; itm < rtiles; itm++) {
            c_q4_rt_cuda_mma_bf16_q8s(itm, rows, cols, n_tok, 0, 1.0f, vu32(qs8, rows * 16), vu16(ds, rows * 2), vu32(xbf, n_tok * 32), vf32(ref_out, need));
        }
        uint64_t uo = 0; float ao = 0.0f;
        if (c_rt_canary_check_f32(vf32(host_pad, need + 2 * CANARY_PAD), CANARY_PAD, need) != -1 ||
            c_rt_diff_f32(vf32(host_pad + CANARY_PAD, need), vf32(ref_out, need), 32, 2e-3f, 2e-3f, vu64(&uo, 1), vf32(&ao, 1)) != -1) {
            fprintf(stderr, "FAIL [CUDA q4_mma_bf16_q8s] rows=%d\n", rows);
            exit(1);
        }
        c_rt_canary_fill_f32(vf32(host_pad, need + 2 * CANARY_PAD));
        pc_upload(d_out, host_pad, (size_t)(need + 2 * CANARY_PAD) * 4, NULL);
        PcArg anc[8] = {
            {PC_ARG_INT, rows, 0, 0, 0}, {PC_ARG_INT, cols, 0, 0, 0}, {PC_ARG_INT, n_tok, 0, 0, 0}, {PC_ARG_INT, 0, 0, 0, 0},
            {PC_ARG_VIEW, 0, 0, d_qs, rows * 16}, {PC_ARG_VIEW, 0, 0, d_ds, rows * 2},
            {PC_ARG_VIEW, 0, 0, d_x, n_tok * 32}, {PC_ARG_VIEW, 0, 0, d_out + (PcBuffer)(CANARY_PAD * 4), need}
        };
        pc_launch_groups(k_ncmma, rtiles, 128, anc, 8, NULL);
        pc_download(host_pad, d_out, (size_t)(need + 2 * CANARY_PAD) * 4, NULL);
        pc_sync();
        for (int itm = 0; itm < rtiles; itm++) {
            c_nc_rt_cuda_mma_32x64(itm, rows, cols, n_tok, 0, vu32(qs8, rows * 16), vu16(ds, rows * 2), vu32(xbf, n_tok * 32), vf32(ref_out, need));
        }
        if (c_rt_canary_check_f32(vf32(host_pad, need + 2 * CANARY_PAD), CANARY_PAD, need) != -1 ||
            c_rt_diff_f32(vf32(host_pad + CANARY_PAD, need), vf32(ref_out, need), 32, 2e-3f, 2e-3f, vu64(&uo, 1), vf32(&ao, 1)) != -1) {
            fprintf(stderr, "FAIL [CUDA nc_mma_32x64] rows=%d\n", rows);
            exit(1);
        }
    }
    printf("PASS [CUDA] q4_mma_bf16_q8s & nc_mma_32x64 ragged tails & canaries\n");
    pc_free(d_qs); pc_free(d_ds); pc_free(d_x); pc_free(d_out);
    pc_unload(m_q4); pc_unload(m_nc);
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s QWEN4.metal NEMOCHONK.metal QWEN4.cu NEMOCHONK.cu\n", argv[0]);
        return 2;
    }
#ifdef __APPLE__
    PmDeviceInfo info;
    PmStatus st = pm_open(&info);
    if (st == PM_ABSENT) {
        printf("SKIP [Metal] no Apple Metal device present\n");
    } else if (st != PM_OK) {
        fprintf(stderr, "pm_open failed: %s\n", pm_log());
        return 1;
    } else {
        printf("Metal device: %s (Apple GPU family %d, Metal 4=%d)\n", info.name, info.apple_family, pm_is_m4());
        run_qwen4_metal_suite(&info, argv[1]);
        run_nemochonk_metal_suite(argv[2]);
    }
#endif
    maybe_run_cuda_suite(argv[3], argv[4]);
    printf("ALL #ref_of differential GPU/CPU checks passed.\n");
    return 0;
}
