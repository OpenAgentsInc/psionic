/* Firm reason: 5 (C++14 unit test suite for psionic/platform/qwen4-tpu-serve.cc:
   verifies ModelOpt 0.48 NVFP4 E2M1 RNE tie-to-even + FP8 E4M3FN/16 micro-block +
   per-matrix FP32 global scale QDQ, clean-room STEM activation-calibrated NVFP4 +
   AWQ SwiGLU equivalence, ModelOpt scaled F8_E4M3 PLE quantization, and CLI parsing). */
#define PSIONIC_QWEN4_TPU_SERVE_NO_MAIN 1
#include "../platform/qwen4-tpu-serve.cc"

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        return 1; \
    } \
} while (0)

static int test_fp8_e4m3_table_and_rne(void) {
    Qwen4TpuEngine eng;
    eng.init_e4m3_table();

    CHECK(eng.e4m3_pos_tab[0] == 0.0f, "code 0 must be 0.0");
    CHECK(fabsf(eng.e4m3_pos_tab[1] - ldexpf(1.0f, -9)) < 1e-12f, "code 1 smallest subnormal 2^-9");
    CHECK(fabsf(eng.e4m3_pos_tab[7] - 7.0f * ldexpf(1.0f, -9)) < 1e-12f, "code 7 largest subnormal");
    CHECK(fabsf(eng.e4m3_pos_tab[8] - ldexpf(1.0f, -6)) < 1e-12f, "code 8 smallest normal 2^-6");
    CHECK(fabsf(eng.e4m3_pos_tab[126] - 448.0f) < 1e-6f, "code 126 max finite E4M3FN = 448.0");

    CHECK(eng.quant_dequant_e4m3_pos(0.0f) == 0.0f, "zero -> 0");
    CHECK(eng.quant_dequant_e4m3_pos(-3.0f) == 0.0f, "negative -> 0");
    CHECK(eng.quant_dequant_e4m3_pos(500.0f) == 448.0f, "saturate > 448 -> 448");
    CHECK(eng.quant_dequant_e4m3_pos(1.0f) == 1.0f, "exact 1.0 preserved");

    /* Exact RNE tie-to-even between 1.0 (code 56, even) and 1.125 (code 57, odd): midpoint 1.0625 -> 1.0 */
    CHECK(eng.quant_dequant_e4m3_pos(1.0625f) == 1.0f, "midpoint 1.0625 rounds to even code 56 (1.0)");
    /* Midpoint between 1.125 (code 57, odd) and 1.25 (code 58, even): 1.1875 -> 1.25 */
    CHECK(eng.quant_dequant_e4m3_pos(1.1875f) == 1.25f, "midpoint 1.1875 rounds to even code 58 (1.25)");
    return 0;
}

static int test_nvfp4_qdq_rne_and_blocks(void) {
    Qwen4TpuEngine eng;
    eng.init_e4m3_table();

    /* 1. Zero matrix -> exact zero */
    uint16_t z_in[32] = {0}, z_out[32];
    memset(z_out, 0xFF, sizeof(z_out));
    eng.nvfp4_qdq_matrix(z_in, z_out, 2, 16);
    for (int i = 0; i < 32; i++) {
        CHECK(z_out[i] == 0, "zero input must yield 0x0000 at %d", i);
    }

    /* 2. Exact E2M1 RNE tie-to-even midpoints at unit effective scale (amax = 6.0 -> global_scale = 1/448, sb = 448, eff = 1.0) */
    const float test_vals[16] = {
        6.0f,    /* anchor amax = 6.0 -> 6.0 */
        0.25f,   /* tie between 0 (code 0, even) and 0.5 (code 1, odd) -> 0.0 */
        0.75f,   /* tie between 0.5 (code 1, odd) and 1.0 (code 2, even) -> 1.0 */
        1.25f,   /* tie between 1.0 (code 2, even) and 1.5 (code 3, odd) -> 1.0 */
        1.75f,   /* tie between 1.5 (code 3, odd) and 2.0 (code 4, even) -> 2.0 */
        2.50f,   /* tie between 2.0 (code 4, even) and 3.0 (code 5, odd) -> 2.0 */
        3.50f,   /* tie between 3.0 (code 5, odd) and 4.0 (code 6, even) -> 4.0 */
        5.00f,   /* tie between 4.0 (code 6, even) and 6.0 (code 7, odd) -> 4.0 */
        -0.5f,   /* exact negative -0.5 */
        -1.5f,   /* exact negative -1.5 */
        -3.0f,   /* exact negative -3.0 */
        -6.0f,   /* exact negative -6.0 */
        5.125f,  /* > 5.0 -> 6.0 */
        2.625f,  /* > 2.5 -> 3.0 */
        0.3125f, /* > 0.25 -> 0.5 */
        0.0f
    };
    const float expected[16] = {
        6.0f, 0.0f, 1.0f, 1.0f, 2.0f, 2.0f, 4.0f, 4.0f,
        -0.5f, -1.5f, -3.0f, -6.0f, 6.0f, 3.0f, 0.5f, 0.0f
    };
    uint16_t b_in[16], b_out[16];
    for (int i = 0; i < 16; i++) b_in[i] = q4_f32_to_bf16(test_vals[i]);
    eng.nvfp4_qdq_matrix(b_in, b_out, 1, 16);
    for (int i = 0; i < 16; i++) {
        float got = q4_bf16_to_f32(b_out[i]);
        CHECK(fabsf(got - expected[i]) < 1e-5f, "E2M1 RNE mismatch at %d: in=%g got=%g exp=%g",
              i, test_vals[i], got, expected[i]);
    }

    /* 3. Multi-block dynamic range & low relative Frobenius error on realistic expert weights */
    const int rows = 8, cols = 64;
    std::vector<uint16_t> w_in((size_t)(rows * cols)), w_out((size_t)(rows * cols));
    uint32_t st = 0x12345678u;
    for (int i = 0; i < rows * cols; i++) {
        st = st * 1664525u + 1013904223u;
        float u = ((float)(st >> 8) / 16777216.0f) * 2.0f - 1.0f;
        float scale = ((i / 16) % 2 == 0) ? 0.08f : 0.012f;
        w_in[(size_t)i] = q4_f32_to_bf16(u * scale);
    }
    eng.nvfp4_qdq_matrix(w_in.data(), w_out.data(), rows, cols);
    double diff_sq = 0.0, ref_sq = 0.0;
    for (int i = 0; i < rows * cols; i++) {
        double r = (double)q4_bf16_to_f32(w_in[(size_t)i]);
        double q = (double)q4_bf16_to_f32(w_out[(size_t)i]);
        diff_sq += (q - r) * (q - r);
        ref_sq += r * r;
    }
    double rel_err = sqrt(diff_sq / ref_sq);
    CHECK(rel_err < 0.12, "NVFP4 multi-block relative error too high: %.4f", rel_err);
    return 0;
}

static int test_ple_fp8_scaled_and_calibrated_nvfp4(void) {
    Qwen4TpuEngine eng;
    eng.init_e4m3_table();
    /* Exact RadixArk / ModelOpt 0.48 Qwen4-35B-A3B PLE tensor scale = 2.296875 / 448.0 = 0.005126953125 */
    eng.ple_fp8_scale = 2.296875f / 448.0f;

    /* Sub-1e-3 PLE features that unscaled E4M3 (min subnormal 2^-9 = 0.001953) flushed to 0 must survive! */
    float tiny_v = 0.00085f;
    float q_scaled = eng.qdq_ple_fp8_val(tiny_v);
    float q_unscaled = eng.quant_dequant_e4m3_pos(fabsf(tiny_v));
    CHECK(q_unscaled == 0.0f, "unscaled E4M3 flushes 0.00085 to 0");
    CHECK(fabsf(q_scaled - tiny_v) < 0.00015f && q_scaled > 0.0007f,
          "scaled ModelOpt PLE FP8 preserves sub-1e-3 feature: got=%g", q_scaled);

    /* Across small-magnitude [-0.004, +0.004] PLE channels (below E4M3 normal floor 2^-6 = 0.015625),
       scaled ModelOpt FP8 stays in full 3-bit normal mantissa while unscaled collapses into subnormals/zero */
    double err_sc = 0.0, err_un = 0.0, ref_sq = 0.0;
    uint32_t rng = 0x9E3779B9u;
    for (int i = 0; i < 2048; i++) {
        rng = rng * 1664525u + 1013904223u;
        float u = ((float)(rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
        float v = u * 0.004f;
        double qs = (double)eng.qdq_ple_fp8_val(v);
        double qu = (double)copysignf(eng.quant_dequant_e4m3_pos(fabsf(v)), v);
        err_sc += (qs - (double)v) * (qs - (double)v);
        err_un += (qu - (double)v) * (qu - (double)v);
        ref_sq += (double)v * (double)v;
    }
    CHECK(sqrt(err_sc / ref_sq) < 0.05 && err_sc * 16.0 < err_un,
          "scaled PLE FP8 must beat unscaled by >4x L2 (sc=%g un=%g)", sqrt(err_sc / ref_sq), sqrt(err_un / ref_sq));

    /* Activation-calibrated NVFP4 + AWQ SwiGLU per-channel scaling beats uncalibrated RTN on outlier channels */
    const int FF = 32, D = 64;
    std::vector<uint16_t> s_gu((size_t)(2 * FF * D)), s_dn((size_t)(D * FF));
    std::vector<uint16_t> rtn_gu((size_t)(2 * FF * D)), rtn_dn((size_t)(D * FF));
    std::vector<uint16_t> cal_gu((size_t)(2 * FF * D)), cal_dn((size_t)(D * FF));
    std::vector<float> in_rms((size_t)D, 1.0f), mid_rms((size_t)FF, 1.0f);
    for (int c = 0; c < D; c++) in_rms[(size_t)c] = (c % 16 == 0) ? 8.0f : 0.6f;
    for (int f = 0; f < FF; f++) mid_rms[(size_t)f] = (f % 8 == 0) ? 6.0f : 0.7f;

    for (int i = 0; i < 2 * FF * D; i++) {
        rng = rng * 1664525u + 1013904223u;
        float u = ((float)(rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
        /* Include values near 0.82 * bmax (the 4.0<->6.0 E2M1 cliff) */
        float mag = ((i % 16) < 4) ? (0.068f * (u >= 0.0f ? 1.0f : -1.0f)) : (0.082f * u);
        s_gu[(size_t)i] = q4_f32_to_bf16(mag);
    }
    for (int i = 0; i < D * FF; i++) {
        rng = rng * 1664525u + 1013904223u;
        float u = ((float)(rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
        s_dn[(size_t)i] = q4_f32_to_bf16(0.075f * u);
    }

    eng.nvfp4_qdq_matrix(s_gu.data(), rtn_gu.data(), FF, D);
    eng.nvfp4_qdq_matrix(s_gu.data() + (size_t)FF * D, rtn_gu.data() + (size_t)FF * D, FF, D);
    eng.nvfp4_qdq_matrix(s_dn.data(), rtn_dn.data(), D, FF);

    eng.nvfp4_quantize_expert_pair_calibrated(
        s_gu.data(), cal_gu.data(), s_dn.data(), cal_dn.data(),
        FF, D, in_rms.data(), mid_rms.data());

    /* Evaluate full SwiGLU expert output MSE over 64 synthetic input vectors drawn from in_rms */
    auto eval_expert = [&](const std::vector<uint16_t> &wgu, const std::vector<uint16_t> &wdn,
                           const std::vector<float> &x, std::vector<float> &y) {
        std::vector<float> h((size_t)FF);
        for (int f = 0; f < FF; f++) {
            float g = 0.0f, u = 0.0f;
            for (int c = 0; c < D; c++) {
                g += q4_bf16_to_f32(wgu[(size_t)f * D + (size_t)c]) * x[(size_t)c];
                u += q4_bf16_to_f32(wgu[(size_t)(FF + f) * D + (size_t)c]) * x[(size_t)c];
            }
            h[(size_t)f] = (g / (1.0f + expf(-g))) * u;
        }
        y.assign((size_t)D, 0.0f);
        for (int r = 0; r < D; r++) {
            float s = 0.0f;
            for (int f = 0; f < FF; f++) s += q4_bf16_to_f32(wdn[(size_t)r * FF + (size_t)f]) * h[(size_t)f];
            y[(size_t)r] = s;
        }
    };

    double mse_rtn = 0.0, mse_cal = 0.0;
    for (int t = 0; t < 64; t++) {
        std::vector<float> x((size_t)D), y_ref, y_rtn, y_cal;
        for (int c = 0; c < D; c++) {
            rng = rng * 1664525u + 1013904223u;
            float z = ((float)(rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
            x[(size_t)c] = z * in_rms[(size_t)c];
        }
        eval_expert(s_gu, s_dn, x, y_ref);
        eval_expert(rtn_gu, rtn_dn, x, y_rtn);
        eval_expert(cal_gu, cal_dn, x, y_cal);
        for (int r = 0; r < D; r++) {
            double dr = (double)y_rtn[(size_t)r] - (double)y_ref[(size_t)r];
            double dc = (double)y_cal[(size_t)r] - (double)y_ref[(size_t)r];
            mse_rtn += dr * dr;
            mse_cal += dc * dc;
        }
    }
    CHECK(mse_cal < mse_rtn, "calibrated NVFP4 expert MSE (%.6f) must beat uncalibrated RTN (%.6f)", mse_cal, mse_rtn);

    /* Block-16 Actorder Cholesky GPTQ beats diagonal calibrated NVFP4 & RTN on low-rank hyper-connection covariance */
    {
        const int LR = 8, NT = 256;
        std::vector<float> basis((size_t)(LR * D));
        for (int i = 0; i < LR * D; i++) {
            rng = rng * 1664525u + 1013904223u;
            basis[(size_t)i] = ((float)(rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
        }
        std::vector<std::vector<float>> xs((size_t)NT, std::vector<float>((size_t)D, 0.0f));
        std::vector<double> H((size_t)(D * D), 0.0);
        std::vector<float> lr_rms((size_t)D, 0.0f);
        for (int t = 0; t < NT; t++) {
            float z_lat[LR];
            for (int k = 0; k < LR; k++) {
                rng = rng * 1664525u + 1013904223u;
                z_lat[k] = (((float)(rng >> 8) / 16777216.0f) * 2.0f - 1.0f) * 3.0f;
            }
            for (int c = 0; c < D; c++) {
                float v = 0.0f;
                for (int k = 0; k < LR; k++) v += z_lat[k] * basis[(size_t)k * D + (size_t)c];
                rng = rng * 1664525u + 1013904223u;
                v += (((float)(rng >> 8) / 16777216.0f) * 2.0f - 1.0f) * 0.08f;
                /* Amplify block 2 so block-16 actorder reorders blocks non-trivially */
                if ((c / 16) == 2) v *= 4.0f;
                xs[(size_t)t][(size_t)c] = v;
            }
            for (int i = 0; i < D; i++) {
                for (int j = 0; j < D; j++) {
                    H[(size_t)i * D + (size_t)j] += (double)xs[(size_t)t][(size_t)i] * (double)xs[(size_t)t][(size_t)j];
                }
            }
        }
        for (int i = 0; i < D * D; i++) H[(size_t)i] /= (double)NT;
        for (int c = 0; c < D; c++) lr_rms[(size_t)c] = (float)sqrt(H[(size_t)c * D + (size_t)c]);

        std::vector<int32_t> perm((size_t)D, 0);
        std::vector<float> gptq_g((size_t)(D * D), 0.0f);
        CHECK(q4_compute_gptq_actorder_prop_f64(H.data(), D, 0.01, perm.data(), gptq_g.data()),
              "q4_compute_gptq_actorder_prop_f64 must succeed");
        CHECK(perm[0] >= 32 && perm[0] < 48, "block 2 (highest energy) must be ordered first: perm[0]=%d", perm[0]);

        std::vector<uint16_t> diag_gu((size_t)(FF * D)), gptq_gu((size_t)(FF * D)), rtn_mat((size_t)(FF * D));
        eng.nvfp4_qdq_matrix(s_gu.data(), rtn_mat.data(), FF, D);
        eng.nvfp4_qdq_matrix_gptq_actorder(s_gu.data(), diag_gu.data(), FF, D, lr_rms.data(), nullptr, nullptr);
        eng.nvfp4_qdq_matrix_gptq_actorder(s_gu.data(), gptq_gu.data(), FF, D, lr_rms.data(), perm.data(), gptq_g.data());

        double l_rtn = 0.0, l_diag = 0.0, l_gptq = 0.0;
        for (int t = 0; t < NT; t++) {
            for (int r = 0; r < FF; r++) {
                double y0 = 0.0, yr = 0.0, yd = 0.0, yg = 0.0;
                for (int c = 0; c < D; c++) {
                    double x = (double)xs[(size_t)t][(size_t)c];
                    y0 += (double)q4_bf16_to_f32(s_gu[(size_t)r * D + (size_t)c]) * x;
                    yr += (double)q4_bf16_to_f32(rtn_mat[(size_t)r * D + (size_t)c]) * x;
                    yd += (double)q4_bf16_to_f32(diag_gu[(size_t)r * D + (size_t)c]) * x;
                    yg += (double)q4_bf16_to_f32(gptq_gu[(size_t)r * D + (size_t)c]) * x;
                }
                l_rtn  += (yr - y0) * (yr - y0);
                l_diag += (yd - y0) * (yd - y0);
                l_gptq += (yg - y0) * (yg - y0);
            }
        }
        CHECK(l_gptq < 0.35 * l_rtn && l_gptq < 0.40 * l_diag,
              "Block-16 Actorder GPTQ MSE (%.6f) must beat diagonal (%.6f) and RTN (%.6f) by >2.5x",
              l_gptq, l_diag, l_rtn);

        /* Version-2 & Version-3 Nvfp4StemScales save/load roundtrip with full gu+dn GPTQ factors */
        Nvfp4StemScales v2_out, v2_in;
        v2_out.version = 3;
        v2_out.n_layers = 1; v2_out.n_experts = 2; v2_out.d_model = D; v2_out.d_ff = FF;
        v2_out.n_seqs = 325; v2_out.n_tokens = 166400; v2_out.ple_fp8_scale = 0.005126953125f;
        snprintf(v2_out.corpus_sha256, sizeof(v2_out.corpus_sha256), "%s",
                 "bc67b8d70123456789abcdef0123456789abcdef0123456789abcdef01234567");
        v2_out.in_rms = lr_rms;
        v2_out.mid_rms.assign((size_t)(2 * FF), 0.75f);
        v2_out.act_perm = perm;
        v2_out.gptq_g = gptq_g;
        const size_t ut_len = (size_t)FF * (size_t)(FF - 1) / 2u;
        v2_out.dn_act_perm.resize((size_t)(2 * FF));
        v2_out.dn_schur_wt.assign((size_t)(2 * FF), 1.5f);
        v2_out.dn_gptq_ut.assign(2u * ut_len, q4_f32_to_bf16(-0.125f));
        for (int e = 0; e < 2; e++) {
            for (int f = 0; f < FF; f++) v2_out.dn_act_perm[(size_t)(e * FF + f)] = (int16_t)((FF - 1) - f);
        }
        mkdir_p("/tmp/oa-r13-test");
        std::string sp2 = "/tmp/oa-r13-test/nvfp4_scales_v3_test.bin";
        CHECK(v2_out.save(sp2), "save v3 Nvfp4StemScales");
        CHECK(v2_in.load(sp2) && v2_in.valid_for(1, 2, D, FF) && v2_in.has_gptq() && v2_in.has_dn_gptq(),
              "load v3 Nvfp4StemScales");
        CHECK(v2_in.act_perm == perm && v2_in.gptq_g.size() == gptq_g.size(), "v3 GPTQ roundtrip");
        std::vector<int32_t> up_perm((size_t)FF);
        std::vector<float> up_g((size_t)(FF * FF));
        v2_in.unpack_dn_gptq(0, 1, up_perm.data(), up_g.data());
        CHECK(up_perm[0] == FF - 1 && fabsf(up_g[0] - 1.5f) < 1e-6f && fabsf(up_g[1] + 0.125f) < 1e-3f,
              "v3 unpack_dn_gptq exact");
        (void)unlink(sp2.c_str());
    }

    /* Nvfp4StemScales binary save/load round-trip & corrupt header fail-closed */
    Nvfp4StemScales sc_out, sc_in;
    sc_out.n_layers = 2; sc_out.n_experts = 4; sc_out.d_model = 16; sc_out.d_ff = 8;
    sc_out.n_seqs = 325; sc_out.n_tokens = 166400; sc_out.ple_fp8_scale = 0.005126953125f;
    snprintf(sc_out.corpus_sha256, sizeof(sc_out.corpus_sha256), "%s",
             "bc67b8d70123456789abcdef0123456789abcdef0123456789abcdef01234567");
    sc_out.in_rms.assign(2 * 16, 1.25f);
    sc_out.mid_rms.assign(2 * 4 * 8, 0.75f);
    mkdir_p("/tmp/oa-r13-test");
    std::string sp = "/tmp/oa-r13-test/nvfp4_scales_test.bin";
    CHECK(sc_out.save(sp), "save Nvfp4StemScales");
    CHECK(sc_in.load(sp) && sc_in.valid_for(2, 4, 16, 8), "load Nvfp4StemScales");
    CHECK(fabsf(sc_in.ple_fp8_scale - 0.005126953125f) < 1e-12f, "roundtrip ple_fp8_scale");
    CHECK(sc_in.n_seqs == 325 && sc_in.in_rms[0] == 1.25f && sc_in.mid_rms[0] == 0.75f, "roundtrip payloads");
    /* Corrupt magic -> fail closed */
    FILE *cf = fopen(sp.c_str(), "r+b");
    CHECK(cf != nullptr, "open scales for corruption test");
    uint64_t bad = 0xDEADBEEFULL;
    fwrite(&bad, 8, 1, cf);
    fclose(cf);
    Nvfp4StemScales sc_bad;
    CHECK(!sc_bad.load(sp), "corrupt magic must fail closed");
    (void)unlink(sp.c_str());
    return 0;
}

static int test_cli_weight_quant_and_think_budget(void) {
    {
        const char *argv[] = {
            "psionic-qwen4-tpu-serve", "--model-dir", "/mnt/q4/model",
            "--weight-quant", "nvfp4", "--nvfp4-scales", "/mnt/q4/data/nvfp4_stem_scales.bin",
            "--nvfp4-model-dir", "/mnt/q4/radixark_nvfp4",
            "--think-budget", "23500", "--think-budget-wrapup",
            "--think-budget-low", "1024", "--think-budget-high", "24000"
        };
        ServeCliConfig cli;
        bool help = false;
        CHECK(parse_serve_cli((int)(sizeof(argv) / sizeof(argv[0])), (char **)argv, cli, help) && !help,
              "parse nvfp4 CLI");
        CHECK(cli.weight_quant == "nvfp4" && !cli.moe_int8, "nvfp4 disables moe_int8");
        CHECK(cli.nvfp4_scales_path == "/mnt/q4/data/nvfp4_stem_scales.bin", "parsed --nvfp4-scales");
        CHECK(cli.nvfp4_model_dir == "/mnt/q4/radixark_nvfp4", "parsed --nvfp4-model-dir");
        CHECK(cli.think_budget_wrapup, "parsed --think-budget-wrapup");
        CHECK(cli.think_budget == 23500 && cli.think_budget_low == 1024 && cli.think_budget_high == 24000,
              "parsed think_budget flags");
    }
    {
        const char *argv_bad[] = {
            "psionic-qwen4-tpu-serve", "--model-dir", "/mnt/q4/model", "--weight-quant", "fp2"
        };
        ServeCliConfig cli;
        bool help = false;
        CHECK(!parse_serve_cli((int)(sizeof(argv_bad) / sizeof(argv_bad[0])), (char **)argv_bad, cli, help),
              "invalid --weight-quant must fail closed");
    }
    {
        const char *argv_r2[] = {
            "psionic-qwen4-tpu-serve", "--model-dir", "/mnt/q4/model",
            "--prefix-g1-slots", "12", "--prefix-g2-mb", "65536",
            "--prefix-ttl-sec", "600", "--zdr",
            "--lora-bank-k", "8", "--lora-bank-rank", "64",
            "--lora-cartridge", "v16=/mnt/q4/lora/v16_L11_24",
            "--lora-cartridge", "base=base",
            "--metrics-token", "secret-tok",
            "--enable-exec-vm", "--exec-vm-fuel-max", "256",
            "--exec-modules-dir", "/tmp/exec_mods"
        };
        ServeCliConfig cli;
        bool help = false;
        CHECK(parse_serve_cli((int)(sizeof(argv_r2) / sizeof(argv_r2[0])), (char **)argv_r2, cli, help) && !help,
              "parse R2-L1 prefix/lora/metrics/exec-vm CLI");
        CHECK(cli.prefix_g1_slots == 12 && cli.prefix_g2_mb == 65536 && cli.prefix_ttl_sec == 600 && cli.zdr_mode,
              "prefix + zdr flags");
        CHECK(cli.lora_bank_k == 8 && cli.lora_bank_rank == 64 && cli.lora_cartridges.size() == 2,
              "lora bank flags");
        CHECK(cli.lora_cartridges[0].first == "v16" && cli.lora_cartridges[1].first == "base",
              "lora cartridges parsed");
        CHECK(cli.metrics_token == "secret-tok", "metrics token parsed");
        CHECK(cli.enable_exec_vm && cli.exec_vm_fuel_max == 256 && cli.exec_modules_dir == "/tmp/exec_mods",
              "exec-vm flags parsed");
    }
    {
        const char *argv_bad_lc[] = {
            "psionic-qwen4-tpu-serve", "--model-dir", "/mnt/q4/model", "--lora-cartridge", "missing_equals"
        };
        ServeCliConfig cli;
        bool help = false;
        CHECK(!parse_serve_cli((int)(sizeof(argv_bad_lc) / sizeof(argv_bad_lc[0])), (char **)argv_bad_lc, cli, help),
              "malformed --lora-cartridge must fail closed");
    }
    return 0;
}

static int test_salted_prefix_pool_c16_isolation_and_zdr_zeroing(void) {
    TpuPrefixPool pool;
    pool.configure(4, 1024, 16, true /* zdr */, 10 /* 10s TTL */);
    CHECK(pool.effective_ttl_ms() == 10000, "10s TTL in ms");

    /* Shared identical 200-token prompt across C=16 distinct tenants */
    std::vector<int32_t> prompt(200);
    for (int i = 0; i < 200; i++) prompt[(size_t)i] = 1000 + i;

    const int n_al = (int)tpu_q4_prefix_align(200, 64, 64).aligned_tokens;
    CHECK(n_al == 192, "200 aligns down to 192");

    std::vector<uint8_t *> raw_blob_ptrs;
    std::vector<std::shared_ptr<TpuPrefixG2Blob>> keep_alive_ptrs;

    /* Insert tenant-0..tenant-15 directly into G2 with non-zero sentinel bytes */
    for (int t = 0; t < 16; t++) {
        std::string salt = "tenant-salt-" + std::to_string(t);
        uint64_t slo = 0, shi = 0;
        tpu_derive_salt_ids(salt, slo, shi);
        uint8_t hmac[32];
        tpu_compute_prefix_hmac(salt, 0, 1000, prompt.data(), n_al, hmac);

        auto blob = std::make_shared<TpuPrefixG2Blob>();
        blob->kv_bucket = 4096;
        blob->opaque_test_blob.assign(4096, (uint8_t)(0xA0u + (unsigned)t));
        blob->total_bytes = blob->opaque_test_blob.size();
        keep_alive_ptrs.push_back(blob);
        raw_blob_ptrs.push_back(blob->opaque_test_blob.data());

        int ei = pool.alloc_entry_slot();
        TpuPrefixEntry &e = pool.entries[(size_t)ei];
        e.valid = true;
        e.tier = TPU_PFX_G2;
        e.g1_idx = -1;
        e.salt_lo = slo;
        e.salt_hi = shi;
        memcpy(e.hmac32, hmac, 32);
        e.lora_id = 0;
        e.lora_scale_milli = 1000;
        e.n_tokens = n_al;
        e.tokens.assign(prompt.begin(), prompt.begin() + n_al);
        e.entry_bytes = (int64_t)blob->total_bytes;
        e.created_ms = 1000;
        e.last_access_ms = 1000 + t;
        e.expires_ms = 11000;
        e.g2 = blob;
        pool.g2_used_bytes += e.entry_bytes;
    }

    /* 1. Every tenant hits ONLY its own entry; unseen tenant-99 and different lora_id=1 get 0 hits! */
    for (int t = 0; t < 16; t++) {
        std::string salt = "tenant-salt-" + std::to_string(t);
        int matched = 0;
        int idx = pool.lookup_index(salt, 0, 1000, prompt.data(), 200, 5000, matched);
        CHECK(idx >= 0 && matched == 192, "tenant %d must hit 192 tokens", t);
        CHECK(pool.entries[(size_t)idx].g2->opaque_test_blob[0] == (uint8_t)(0xA0u + (unsigned)t),
              "tenant %d must receive ONLY its own blob (zero cross-tenant leak)", t);

        /* Different lora_id must NOT reuse lora_id=0 snapshot */
        int m_lora = 0;
        int idx_l = pool.lookup_index(salt, 1, 1000, prompt.data(), 200, 5000, m_lora);
        CHECK(idx_l < 0 && m_lora == 0, "different lora_id must miss");
    }
    int m_other = 0;
    CHECK(pool.lookup_index("tenant-salt-unseen", 0, 1000, prompt.data(), 200, 5000, m_other) < 0 && m_other == 0,
          "unseen tenant salt must have 0 cross-tenant hits");

    /* 2. Sweep at exact TTL expiry (now_ms == 11000): all 16 entries evicted & zeroed via tpu_secure_bzero! */
    int swept = pool.sweep_expired(11000);
    CHECK(swept == 16, "expected 16 expired entries swept, got %d", swept);
    CHECK(pool.g2_used_bytes == 0, "g2_used_bytes must return to 0 after sweep");
    CHECK(pool.zdr_zeroings == 16, "expected 16 ZDR zeroings, got %llu", (unsigned long long)pool.zdr_zeroings);
    for (int t = 0; t < 16; t++) {
        /* Because keep_alive_ptrs held a shared_ptr, zero_and_clear() zeroed the vector buffer before clear() */
        CHECK(keep_alive_ptrs[(size_t)t]->opaque_test_blob.empty(), "blob cleared on ZDR expiry");
    }
    /* Direct test of tpu_secure_bzero on a live stack buffer */
    uint8_t secret[64];
    memset(secret, 0x5A, sizeof(secret));
    tpu_secure_bzero(secret, sizeof(secret));
    for (size_t i = 0; i < sizeof(secret); i++) CHECK(secret[i] == 0, "tpu_secure_bzero failed at %zu", i);
    return 0;
}

static int test_prometheus_metrics_and_supervisor_status(void) {
    TpuPromMetrics prom;
    prom.inc_req(0);
    prom.inc_req(0);
    prom.inc_req(1);
    prom.inc_req(3);
    prom.obs_isl(16384);
    prom.obs_osl(128);
    prom.obs_ttft_ms(22.5);
    prom.obs_itl_ms(11.2);
    prom.obs_e2e_ms(1450.0);
    prom.prefix_toks_g1.store(16000);
    prom.prefix_toks_g2.store(32000);
    prom.prefix_toks_miss.store(384);
    prom.g1_used_bytes.store(268435456LL);
    prom.g2_used_bytes.store(1073741824LL);
    prom.hbm_used_bytes_snap.store(11264000000LL);
    prom.zdr_zeroings_total.store(7);

    const char *st_path = "/tmp/oa-r2-lane1/test_sup_status.json";
    mkdir_p("/tmp/oa-r2-lane1");
    FILE *f = fopen(st_path, "wb");
    CHECK(f != nullptr, "open temp supervisor status json");
    fprintf(f, "{\"mode\":\"SERVE_SPILLOVER\",\"transitions\":4}\n");
    fclose(f);
    prom.refresh_supervisor_status(st_path);
    (void)unlink(st_path);

    std::string body = prom.format_prometheus("qwen4-35b-a3b-v15-L11-24", "tpu", 3, 32, 1);
    CHECK(body.find("psionic_requests_total{status=\"2xx\",model=\"qwen4-35b-a3b-v15-L11-24\",backend=\"tpu\"} 2\n") != std::string::npos, "2xx counter");
    CHECK(body.find("psionic_requests_total{status=\"4xx\",model=\"qwen4-35b-a3b-v15-L11-24\",backend=\"tpu\"} 1\n") != std::string::npos, "4xx counter");
    CHECK(body.find("psionic_requests_total{status=\"aborted\",model=\"qwen4-35b-a3b-v15-L11-24\",backend=\"tpu\"} 1\n") != std::string::npos, "aborted counter");
    CHECK(body.find("psionic_isl_tokens_bucket{le=\"16384\"} 1\n") != std::string::npos, "ISL histogram");
    CHECK(body.find("psionic_osl_tokens_bucket{le=\"128\"} 1\n") != std::string::npos, "OSL histogram");
    CHECK(body.find("psionic_ttft_ms_bucket{le=\"25\"} 1\n") != std::string::npos, "TTFT histogram");
    CHECK(body.find("psionic_itl_ms_bucket{le=\"15\"} 1\n") != std::string::npos, "ITL histogram");
    CHECK(body.find("psionic_e2e_ms_bucket{le=\"2500\"} 1\n") != std::string::npos, "E2E histogram");
    CHECK(body.find("psionic_prefix_cache_tokens_total{tier=\"g1\"} 16000\n") != std::string::npos, "prefix g1");
    CHECK(body.find("psionic_prefix_cache_tokens_total{tier=\"g2\"} 32000\n") != std::string::npos, "prefix g2");
    CHECK(body.find("psionic_prefix_cache_tokens_total{tier=\"miss\"} 384\n") != std::string::npos, "prefix miss");
    CHECK(body.find("psionic_active_slots 3\n") != std::string::npos, "active_slots");
    CHECK(body.find("psionic_queue_depth 1\n") != std::string::npos, "queue_depth");
    CHECK(body.find("psionic_accelerator_mem_used_bytes 11264000000\n") != std::string::npos, "hbm bytes");
    CHECK(body.find("psionic_g2_ram_used_bytes 1073741824\n") != std::string::npos, "g2 ram bytes");
    CHECK(body.find("psionic_tpu_supervisor_mode{state=\"SERVE_SPILLOVER\"} 1\n") != std::string::npos, "supervisor mode");
    CHECK(body.find("psionic_tpu_mode_flips_total 4\n") != std::string::npos, "supervisor flips");
    CHECK(body.find("tenant-salt") == std::string::npos && body.find("secret-tok") == std::string::npos, "zero PII/salt/token leakage");
    return 0;
}

static int test_oo06_exec_vm_tpu_hook_and_span_digest(void) {
    PsExecPolicy pol = ps_exec_default_policy(true, nullptr);
    pol.fuel_max = 128;
    PsExecSlotCtx ctx{};
    ps_exec_slot_init(&ctx, 0, 42, &pol);

    const char *call_xml = "<exec_call fuel=\"32\">push 12; push 30; add; out; ret</exec_call>";
    PsExecScanEvent ev = ps_exec_slot_feed(&ctx, call_xml, strlen(call_xml));
    CHECK(ev == PS_EXEC_EV_EXEC_CALL_READY, "scanner must detect </exec_call>");

    PsExecCallPool *pool = nullptr;
    CHECK(ps_exec_pool_create(2, &pool) == 0 && pool != nullptr, "create exec pool");
    CHECK(ps_exec_pool_submit(pool, &ctx, 29, 10, PS_EXEC_TRAP_OK) == 0, "submit exec call");
    int spins = 0;
    while (ps_exec_slot_poll(pool, &ctx) == PS_EXEC_SLOT_WAIT && spins < 5000) {
        struct timespec ts{}; ts.tv_nsec = 200000L; nanosleep(&ts, nullptr);
        spins++;
    }
    CHECK(ps_exec_slot_poll(pool, &ctx) == PS_EXEC_SLOT_RESULT_READY, "exec job must complete");
    CHECK(ctx.last_result.trap == PS_EXEC_TRAP_OK && ctx.last_result.exit_code == 0, "exec ok");
    CHECK(strstr(ctx.last_result.result_xml, ">42</exec_result>") != nullptr, "result must be 42");
    CHECK(ps_exec_slot_finish_inject(&ctx, 10, 22), "finish inject records Ch 234 span");
    CHECK(ctx.n_spans == 1 && ctx.spans[0].loss_mask == 0, "loss_mask must be 0");

    /* Cross-platform Ch 234 span_sha256 digest verification */
    int vrc = ps_exec_verify_span(&ctx.spans[0],
        (const uint8_t *)call_xml, strlen(call_xml),
        (const uint8_t *)ctx.last_result.result_xml, ctx.last_result.result_xml_len);
    CHECK(vrc == 1, "Ch 234 span_sha256 must verify PASS (1), got %d", vrc);
    char hex_span[65] = {0};
    ps_exec_hex32(ctx.spans[0].span_sha256, hex_span);
    /* Must match Metal/CUDA be8eb684... exact cross-platform digest from psionic#1241! */
    CHECK(strncmp(hex_span, "be8eb684", 8) == 0, "expected cross-platform span_sha256 be8eb684..., got %s", hex_span);

    char jbuf[4096];
    int jn = ps_exec_format_spans_json(ctx.spans, ctx.n_spans, jbuf, sizeof(jbuf));
    CHECK(jn > 0 && strstr(jbuf, "\"span_sha256\"") != nullptr && strstr(jbuf, "\"loss_mask\":0") != nullptr,
          "exec_spans JSON formatted cleanly");

    /* Infinite loop trap test */
    const char *loop_xml = "<exec_call fuel=\"64\">push 1; brif 0; ret</exec_call>";
    PsExecEvalResult lres{};
    ps_exec_eval_call_sync(&pol, loop_xml, strlen(loop_xml), PS_EXEC_TRAP_OK, &lres);
    CHECK(lres.trap == PS_EXEC_TRAP_OUT_OF_FUEL && lres.exit_code == 2, "infinite loop must trap out_of_fuel");

    ps_exec_pool_destroy(pool);
    return 0;
}

static int test_rc07_token_compacted_moe_and_adversarial_overflow(void) {
    CHECK(tpu_q4_moe_bucket_cap(128, 8, 256) == 16, "N=128 -> Cap=16 (8x FLOP reduction)");
    CHECK(tpu_q4_moe_bucket_cap(1024, 8, 256) == 56, "N=1024 -> Cap=56 (18.3x FLOP reduction)");
    CHECK(tpu_q4_moe_bucket_cap(2048, 8, 256) == 112, "N=2048 -> Cap=112 (18.3x FLOP reduction)");

    /* Adversarial 100% single-expert routing: all N=64 tokens route to expert 7 with Cap=16 (3 overflow passes!) */
    const int N = 64, EL = 32, CAP = 16;
    std::vector<float> mw((size_t)(N * EL), 0.0f), tv((size_t)N), es((size_t)EL), out_b((size_t)N, 0.0f), out_d((size_t)N, 0.0f);
    for (int i = 0; i < N; i++) {
        tv[(size_t)i] = 0.25f * (float)(i + 1);
        mw[(size_t)(7 * N + i)] = 0.6f;
        mw[(size_t)((i % EL) * N + i)] += 0.4f;
    }
    for (int e = 0; e < EL; e++) es[(size_t)e] = 1.1f + 0.05f * (float)e;
    for (int i = 0; i < N; i++) {
        float acc = 0.0f;
        for (int e = 0; e < EL; e++) acc += mw[(size_t)(e * N + i)] * (tv[(size_t)i] * es[(size_t)e]);
        out_d[(size_t)i] = acc;
    }
    coax_v_f32 c_mw{ mw.data(), (int64_t)mw.size() };
    coax_v_f32 c_tv{ tv.data(), (int64_t)tv.size() };
    coax_v_f32 c_es{ es.data(), (int64_t)es.size() };
    coax_v_f32 c_ob{ out_b.data(), (int64_t)out_b.size() };
    int64_t ov = tpu_q4_moe_bucket_eval_ref(N, EL, CAP, c_mw, c_tv, c_es, c_ob);
    CHECK(ov == 3, "expected 3 overflow passes (64 tokens / Cap=16 - 1), got %lld", (long long)ov);
    for (int i = 0; i < N; i++) {
        CHECK(fabsf(out_b[(size_t)i] - out_d[(size_t)i]) < 1e-4f,
              "overflow parity mismatch at tok %d: bucket=%g dense=%g", i, out_b[(size_t)i], out_d[(size_t)i]);
    }
    int64_t rcap = tpu_q4_moe_ragged_cap(N, 8, 8);
    CHECK(rcap == 2 * N, "expected N=%d ragged_cap=%d, got %lld", N, 2 * N, (long long)rcap);
    CHECK(tpu_q4_moe_ragged_cap(128, 8, 8) == 256, "expected B=128 ragged_cap=256");
    std::vector<int64_t> p_exp;
    std::vector<int64_t> p_tok;
    std::vector<float> p_w;
    for (int e = 0; e < EL; e++) {
        for (int i = 0; i < N; i++) {
            float w = mw[(size_t)(e * N + i)];
            if (w > 0.0f) {
                p_exp.push_back((int64_t)e);
                p_tok.push_back((int64_t)i);
                p_w.push_back(w);
            }
        }
    }
    std::vector<float> out_r((size_t)N, 0.0f);
    coax_v_s64 c_pe{ p_exp.data(), (int64_t)p_exp.size() };
    coax_v_s64 c_pt{ p_tok.data(), (int64_t)p_tok.size() };
    coax_v_f32 c_pw{ p_w.data(), (int64_t)p_w.size() };
    coax_v_f32 c_or{ out_r.data(), (int64_t)out_r.size() };
    int64_t rov = tpu_q4_moe_ragged_eval_ref(N, EL, rcap, c_pe, c_pt, c_pw, c_tv, c_es, c_or);
    CHECK(rov == 0, "expected 0 ragged overflow passes for <= 256 local assignments, got %lld", (long long)rov);
    for (int i = 0; i < N; i++) {
        CHECK(fabsf(out_r[(size_t)i] - out_d[(size_t)i]) < 1e-4f,
              "ragged parity mismatch at tok %d: ragged=%g dense=%g", i, out_r[(size_t)i], out_d[(size_t)i]);
    }
    return 0;
}

static int test_rc08_s4_fp8_quant_and_authority_admit(void) {
    /* 1. #authority tpu_q4_weight_quant_admit hardware/precision matrix */
    CHECK(tpu_q4_weight_quant_admit(COAX_TpuWeightQuant_moe_int8, COAX_TpuAccelGen_v5e, 8, 2048, 1024, 128), "v5e admits moe-int8");
    CHECK(tpu_q4_weight_quant_admit(COAX_TpuWeightQuant_moe_int4, COAX_TpuAccelGen_v5e, 8, 2048, 1024, 128), "v5e admits native s4 moe-int4");
    CHECK(!tpu_q4_weight_quant_admit(COAX_TpuWeightQuant_moe_int4, COAX_TpuAccelGen_v5e, 8, 2048, 1024, 64), "v5e rejects bad group_size=64");
    CHECK(tpu_q4_weight_quant_admit(COAX_TpuWeightQuant_moe_int4, COAX_TpuAccelGen_v6e, 8, 2048, 1024, 128), "v6e admits native s4 moe-int4");
    CHECK(tpu_q4_weight_quant_admit(COAX_TpuWeightQuant_fp8, COAX_TpuAccelGen_v6e, 8, 2048, 1024, 128), "v6e admits fp8");
    CHECK(!tpu_q4_weight_quant_admit(COAX_TpuWeightQuant_nvfp4, COAX_TpuAccelGen_v6e, 8, 2048, 1024, 128), "TPU rejects CUDA nvfp4");
    CHECK(tpu_q4_default_long_prefill_chunk(COAX_TpuAccelGen_v5e, 32768) == 4096, "v5e default WY long_T=4096");
    CHECK(tpu_q4_default_long_prefill_chunk(COAX_TpuAccelGen_v6e, 32768) == 4096, "v6e default WY long_T=4096");

    /* 2. Native S4 (2-nibble [-7, +7] + group-128 f32 scales) & FP8 E4M3FN row packing accuracy */
    Qwen4TpuEngine eng;
    eng.init_e4m3_table();
    const int K = 2048, NG = K / 128;
    std::vector<uint16_t> row_bf16((size_t)K);
    uint32_t st = 0xCAFEBABEu;
    for (int j = 0; j < K; j++) {
        st = st * 1664525u + 1013904223u;
        float u = ((float)(st >> 8) / 16777216.0f) * 2.0f - 1.0f;
        row_bf16[(size_t)j] = q4_f32_to_bf16(u * ((j & 128) ? 0.06f : 0.015f));
    }
    std::vector<uint8_t> s4_packed((size_t)(K / 2), 0);
    std::vector<float> s4_sc((size_t)NG, 0.0f);
    Qwen4TpuEngine::pack_moe_s4_row_g128(row_bf16.data(), K, s4_packed.data(), s4_sc.data());
    double s4_err2 = 0.0, ref2 = 0.0;
    for (int j = 0; j < K; j++) {
        uint8_t byte = s4_packed[(size_t)(j >> 1)];
        uint8_t nib = (j & 1) ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu);
        int q = (nib & 8u) ? ((int)nib - 16) : (int)nib;
        float dq = (float)q * s4_sc[(size_t)(j / 128)];
        float rf = q4_bf16_to_f32(row_bf16[(size_t)j]);
        s4_err2 += (double)(dq - rf) * (double)(dq - rf);
        ref2 += (double)rf * (double)rf;
    }
    CHECK(sqrt(s4_err2 / ref2) < 0.09, "S4 group-128 relative error too high: %.4f", sqrt(s4_err2 / ref2));

    std::vector<uint8_t> fp8_row((size_t)K, 0);
    float fp8_sc = 0.0f;
    eng.pack_moe_fp8_row(row_bf16.data(), K, fp8_row.data(), fp8_sc);
    double fp8_err2 = 0.0;
    for (int j = 0; j < K; j++) {
        float dq = eng.decode_e4m3fn_u8(fp8_row[(size_t)j]) * fp8_sc;
        float rf = q4_bf16_to_f32(row_bf16[(size_t)j]);
        fp8_err2 += (double)(dq - rf) * (double)(dq - rf);
    }
    CHECK(sqrt(fp8_err2 / ref2) < 0.04, "FP8 E4M3FN relative error too high: %.4f", sqrt(fp8_err2 / ref2));

    /* 3. CLI flags: --weight-quant moe-int4 | fp8, --drafter dflash2, --dflash-dir, --no-dflash */
    const char *argv_rc8[] = {
        "psionic-qwen4-tpu-serve", "--model-dir", "/mnt/q4/model",
        "--weight-quant", "moe-int4", "--drafter", "dflash2",
        "--dflash-dir", "/mnt/q4/dflash2", "--max-slots", "256"
    };
    ServeCliConfig cli;
    bool help = false;
    CHECK(parse_serve_cli((int)(sizeof(argv_rc8) / sizeof(argv_rc8[0])), (char **)argv_rc8, cli, help) && !help,
          "parse RC-08 CLI flags");
    CHECK(cli.weight_quant == "moe-int4" && !cli.moe_int8 && cli.spec_mode == "dflash2" &&
          cli.dflash_dir == "/mnt/q4/dflash2" && cli.max_slots == 256, "RC-08 CLI values");
    return 0;
}

static bool check_mlir_func_unique_ssa_defs(const std::string &mlir, const char *mod_name) {
    size_t pos = 0;
    while (true) {
        size_t f0 = mlir.find("func.func ", pos);
        if (f0 == std::string::npos) break;
        size_t f1 = mlir.find("func.func ", f0 + 10);
        if (f1 == std::string::npos) f1 = mlir.size();
        std::string fn = mlir.substr(f0, f1 - f0);
        size_t at = fn.find('@');
        std::string fname = (at != std::string::npos) ? fn.substr(at, fn.find('(', at) - at) : "@unknown";

        std::vector<std::map<std::string, int>> scopes(1);
        auto check_def = [&](const std::string &nm, int lno) -> bool {
            for (const auto &sc : scopes) {
                auto it = sc.find(nm);
                if (it != sc.end()) {
                    fprintf(stderr, "SSA SHADOW/REDEF in %s %s: %s at line %d (in-scope from line %d)\n",
                            mod_name, fname.c_str(), nm.c_str(), lno, it->second);
                    return false;
                }
            }
            scopes.back()[nm] = lno;
            return true;
        };

        int line_no = 1;
        size_t lp = 0;
        while (lp < fn.size()) {
            size_t nl = fn.find('\n', lp);
            if (nl == std::string::npos) nl = fn.size();
            std::string ln = fn.substr(lp, nl - lp);
            lp = nl + 1;

            /* 1. LHS SSA def: whitespace + %name (:N)? = */
            size_t i = 0;
            while (i < ln.size() && (ln[i] == ' ' || ln[i] == '\t')) i++;
            if (i < ln.size() && ln[i] == '%') {
                size_t j = i + 1;
                while (j < ln.size() && (isalnum((unsigned char)ln[j]) || ln[j] == '_')) j++;
                size_t k = j;
                if (k < ln.size() && ln[k] == ':') { k++; while (k < ln.size() && isdigit((unsigned char)ln[k])) k++; }
                while (k < ln.size() && ln[k] == ' ') k++;
                if (k < ln.size() && ln[k] == '=' && (k + 1 >= ln.size() || ln[k + 1] != '=')) {
                    if (!check_def(ln.substr(i, j - i), line_no)) return false;
                }
            }
            /* 2. Function signature or ^bb0 block arguments: %name: tensor< */
            size_t p = 0;
            while ((p = ln.find('%', p)) != std::string::npos) {
                size_t j = p + 1;
                while (j < ln.size() && (isalnum((unsigned char)ln[j]) || ln[j] == '_')) j++;
                if (j < ln.size() && ln[j] == ':' && j + 1 < ln.size() && ln[j + 1] == ' ') {
                    if (!check_def(ln.substr(p, j - p), line_no)) return false;
                }
                p = j;
            }
            /* 3. Track region braces { ... } outside quotes */
            bool in_q = false;
            for (size_t bi = 0; bi < ln.size(); bi++) {
                char ch = ln[bi];
                if (ch == '"') in_q = !in_q;
                else if (!in_q && ch == '{') scopes.emplace_back();
                else if (!in_q && ch == '}' && scopes.size() > 1) scopes.pop_back();
            }
            line_no++;
        }
        pos = f1;
    }
    return true;
}

static int test_rc08_dflash2_wy_mlir_and_ir7_oaci_commit(void) {
    /* 1. Emit & verify StableHLO modules for WY prefill (T=1024 + moe_int4), DFlash2 ctx_kv + draft, K=7 verify, stride-8 commit */
    std::vector<uint8_t> mlir(4 * 1024 * 1024, 0);
    coax_v_u8 out{ mlir.data(), (int64_t)mlir.size() };

    coax_t_TpuQ4ServeCfg cfg = tpu_q4_serve_default_cfg();
    cfg.max_slots = 16;
    cfg.prefill_chunk = 1024;
    cfg.moe_int8 = false;
    cfg.moe_quant = 2; /* moe_int4 */
    cfg.moe_group_size = 128;
    cfg.enable_wy_prefill = true;
    cfg.emit_dflash_taps = true;
    cfg.moe_dense_min_n = 8;
    CHECK(tpu_q4_serve_cfg_valid(cfg), "WY + moe_int4 + DFlash2 config valid");

    CHECK(tpu_q4_serve_prefill_sp_ways(cfg) == 8, "T=1024 TP=8 8-replica prefill enables SP=8");
    coax_t_TpuEmitResult r_pf = tpu_q4_emit_serve_prefill_module(out, cfg);
    CHECK(r_pf.status == COAX_TpuEmitStatus_ok && r_pf.written > 10000, "emit WY T=1024 moe_int4 prefill");
    std::string pf_s((const char *)mlir.data(), (size_t)r_pf.written);
    CHECK(pf_s.find("i4>") != std::string::npos &&
          pf_s.find("@q4s_moe_bkt") != std::string::npos &&
          pf_s.find("%ovlp") != std::string::npos &&
          pf_s.find("stablehlo.reduce_scatter") != std::string::npos &&
          pf_s.find("tensor<8x4x128x128xf32>") != std::string::npos,
          "SP=8 reduce_scatter + WY 8x4x128x128 chunk tensor + @q4s_moe_bkt/%%ovlp + i4 weights present in StableHLO");
    CHECK(check_mlir_func_unique_ssa_defs(pf_s, "prefill_wy_t1024_int4"), "unique SSA in WY T=1024 prefill");

    coax_t_TpuEmitResult r_df_ver8 = tpu_q4_emit_dflash_ctx_kv_ver8_module(out, 8, 4);
    CHECK(r_df_ver8.status == COAX_TpuEmitStatus_ok && r_df_ver8.written > 1000 &&
          check_mlir_func_unique_ssa_defs(std::string((const char *)mlir.data(), (size_t)r_df_ver8.written), "dflash_ctx_kv_ver8"),
          "emit pipelined DFlash2 ctx_kv_ver8 module");

    cfg.prefill_chunk = 4096;
    coax_t_TpuEmitResult r_pf4k = tpu_q4_emit_serve_prefill_module(out, cfg);
    CHECK(r_pf4k.status == COAX_TpuEmitStatus_ok && check_mlir_func_unique_ssa_defs(std::string((const char *)mlir.data(), (size_t)r_pf4k.written), "prefill_wy_t4096_int4"),
          "unique SSA in WY T=4096 prefill");

    cfg.prefill_chunk = 32;
    cfg.moe_int8 = true;
    cfg.moe_quant = 1;
    coax_t_TpuEmitResult r_pfh = tpu_q4_emit_serve_prefill_h_module(out, cfg);
    CHECK(r_pfh.status == COAX_TpuEmitStatus_ok && check_mlir_func_unique_ssa_defs(std::string((const char *)mlir.data(), (size_t)r_pfh.written), "prefill_h_t32_df"),
          "unique SSA in prefill_h_t32_df");

    cfg.batch_size = 16;
    coax_t_TpuEmitResult r_dec = tpu_q4_emit_serve_decode_module(out, cfg);
    CHECK(r_dec.status == COAX_TpuEmitStatus_ok && check_mlir_func_unique_ssa_defs(std::string((const char *)mlir.data(), (size_t)r_dec.written), "decode_b16_df"),
          "unique SSA in decode_b16_df");

    coax_t_TpuEmitResult r_df_kv = tpu_q4_emit_dflash_ctx_kv_module(out, 8, 4, 1024);
    CHECK(r_df_kv.status == COAX_TpuEmitStatus_ok && r_df_kv.written > 1000 &&
          check_mlir_func_unique_ssa_defs(std::string((const char *)mlir.data(), (size_t)r_df_kv.written), "dflash_ctx_kv"), "emit DFlash2 ctx_kv module");

    coax_t_TpuEmitResult r_df = tpu_q4_emit_dflash_draft_module(out, 8, 248320, 4);
    CHECK(r_df.status == COAX_TpuEmitStatus_ok && r_df.written > 5000 &&
          check_mlir_func_unique_ssa_defs(std::string((const char *)mlir.data(), (size_t)r_df.written), "dflash_draft"), "emit DFlash2 5-layer TP=8 draft module");

    cfg.batch_size = 1;
    cfg.prefill_chunk = 64;
    coax_t_TpuEmitResult r_v7 = tpu_q4_emit_serve_verify_module(out, cfg, 7, 4);
    CHECK(r_v7.status == COAX_TpuEmitStatus_ok && r_v7.written > 10000 &&
          check_mlir_func_unique_ssa_defs(std::string((const char *)mlir.data(), (size_t)r_v7.written), "verify_k7"), "emit K=7 verify module");

    coax_t_TpuEmitResult r_sc8 = tpu_q4_emit_spec_commit_ex_module(out, cfg, 4, 8);
    CHECK(r_sc8.status == COAX_TpuEmitStatus_ok && r_sc8.written > 500 &&
          check_mlir_func_unique_ssa_defs(std::string((const char *)mlir.data(), (size_t)r_sc8.written), "spec_commit_8"), "emit stride-8 spec_commit module");

    /* 2. IR7 top-128 record packing + Merkle root + OACI v1 SHRINCS blind_usage roundtrip */
    int32_t tids[128];
    float tlogs[128];
    for (int k = 0; k < 128; k++) { tids[k] = 100 + k; tlogs[k] = 18.5f - 0.125f * (float)k; }
    InferRequest req;
    req.collect_ir7 = true;
    req.append_ir7_step(tids, tlogs, 128);
    req.append_ir7_step(tids, tlogs, 128);
    CHECK(req.ir7_count == 2 && req.ir7_recs.size() == 2u * 768u, "2 IR7 768-byte records packed");

    uint8_t jctx[32], root32[32] = {0}, mmr[32];
    memset(jctx, 0x42, 32);
    memset(mmr, 0x77, 32);
    coax_v_u8 c_jc{ jctx, 32 }, c_rc{ req.ir7_recs.data(), (int64_t)req.ir7_recs.size() }, c_rt{ root32, 32 };
    CHECK(pqp_top128_cpu_commit(2, 16u, c_jc, c_rc, c_rt), "pqp_top128_cpu_commit succeeded");
    bool non_zero = false;
    for (int i = 0; i < 32; i++) if (root32[i] != 0) non_zero = true;
    CHECK(non_zero, "logit_commit_sha256 must be non-zero");

    PsionicOaciCtx oaci{};
    CHECK(psionic_oaci_init_ex(&oaci, 1, 0x0201u, mmr, nullptr, nullptr, nullptr, 4096, 32768) == 0, "psionic_oaci_init_ex");
    coax_t_OaciBlindUsage bu{};
    bu.request_id_len = 8;
    memcpy(bu.request_id.e, "req-ir71", 8);
    memcpy(bu.routing_aad_sha256.e, jctx, 32);
    bu.at_level = 1;
    memcpy(bu.model_merkle_root.e, mmr, 32);
    bu.prompt_tokens = 16;
    bu.completion_tokens = 2;
    bu.chunk_count = 1;
    bu.has_logit_commit = 1;
    memcpy(bu.logit_commit_sha256.e, root32, 32);
    bu.issued_at_ms = 1700000000000ULL;

    std::vector<uint8_t> sh_sig(4321, 0);
    coax_v_t_SlhDsaWork c_ws{ &oaci.slh_ws, 1 };
    coax_v_t_ShrincsState c_st{ &oaci.shrincs_st, 1 };
    coax_rv_u8 c_sk{ oaci.shrincs_sk, 80 }, c_pk{ oaci.shrincs_pk, 32 };
    coax_v_u8 c_out{ sh_sig.data(), (int64_t)sh_sig.size() };
    int64_t slen = oaci_sign_blind_usage_shrincs(bu, c_ws, c_st, c_sk, c_out);
    CHECK(slen > 0, "SHRINCS blind_usage signed");
    coax_rv_u8 c_sig{ sh_sig.data(), slen };
    CHECK(oaci_verify_blind_usage_shrincs(bu, c_ws, c_pk, c_sig), "SHRINCS blind_usage verified with IR7 logit_commit_sha256");
    psionic_oaci_destroy(&oaci);
    return 0;
}

static int test_early_stop_inside_think_forces_close_once(void) {
    CHECK(tpu_q4_should_force_close_think_on_early_stop(true, false, true, 12, 2048, 128, 32768, 3),
          "early stop inside unclosed <think> must trigger think_close_seq");
    CHECK(!tpu_q4_should_force_close_think_on_early_stop(true, true, true, 15, 2048, 131, 32768, 3),
          "think_close_forced=true must prevent re-triggering");
    CHECK(!tpu_q4_should_force_close_think_on_early_stop(false, false, true, 15, 2048, 131, 32768, 3),
          "stop token after </think> must finish normally");
    CHECK(!tpu_q4_should_force_close_think_on_early_stop(true, false, false, 12, 2048, 128, 32768, 3),
          "ordinary reasoning token must not force close");
    CHECK(!tpu_q4_should_force_close_think_on_early_stop(true, false, true, 2046, 2048, 128, 32768, 3),
          "insufficient max_tokens headroom must not overflow close_seq");
    CHECK(!tpu_q4_should_force_close_think_on_early_stop(true, false, true, 12, 2048, 32765, 32768, 3),
          "insufficient max_ctx headroom must not overflow close_seq");
    return 0;
}

static int test_nvfp4_awq_lite_super_outlier_mse(void) {
    Qwen4TpuEngine eng;
    eng.init_e4m3_table();
    const int rows = 128, cols = 64;
    std::vector<float> wf((size_t)(rows * cols));
    std::vector<float> mid_rms((size_t)cols, 0.08f);
    /* Realistic L11/L39 300x SwiGLU super-outlier channel with smaller weight magnitude than neighbors */
    mid_rms[3] = 24.0f;
    mid_rms[37] = 18.0f;
    uint32_t rng = 0xCAFEBABEu;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            rng = rng * 1664525u + 1013904223u;
            float u = ((float)(rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
            float mag = (c == 3 || c == 37) ? 0.009f : 0.075f;
            wf[(size_t)r * (size_t)cols + (size_t)c] = u * mag;
        }
    }
    std::vector<uint16_t> dst_a0((size_t)(rows * cols)), dst_awq((size_t)(rows * cols));
    double err_a0 = eng.nvfp4_qdq_matrix_calibrated(wf.data(), dst_a0.data(), rows, cols, mid_rms.data(), nullptr);
    eng.nvfp4_qdq_matrix_awq_lite(wf.data(), dst_awq.data(), rows, cols, mid_rms.data());
    double err_awq = 0.0;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            double d = (double)q4_bf16_to_f32(dst_awq[(size_t)r * (size_t)cols + (size_t)c]) -
                       (double)wf[(size_t)r * (size_t)cols + (size_t)c];
            double wt = (double)mid_rms[(size_t)c];
            err_awq += wt * wt * d * d;
        }
    }
    CHECK(err_awq * 3.0 < err_a0, "AWQ-Lite must beat alpha=0 weighted MSE by >3x on 300x SwiGLU outliers (awq=%g a0=%g)", err_awq, err_a0);

    /* Intra-block neighbor preservation: unpermuted fallback must never wipe out 15 neighbor channels
       sharing a 16-col block with a 300x mid_rms super-outlier. */
    std::vector<uint16_t> src_blk(16), dst_blk(16);
    std::vector<float> blk_rms(16, 0.08f);
    blk_rms[0] = 28.8f; /* 360x super-outlier in col 0 */
    for (int j = 0; j < 16; j++) src_blk[(size_t)j] = q4_f32_to_bf16((j & 1) ? -0.045f : 0.045f);
    eng.nvfp4_qdq_matrix_gptq_actorder(src_blk.data(), dst_blk.data(), 1, 16, blk_rms.data(), nullptr, nullptr, 0.0f);
    for (int j = 0; j < 16; j++) {
        CHECK(fabsf(q4_bf16_to_f32(dst_blk[(size_t)j])) > 0.02f,
              "neighbor channel %d in 360x super-outlier block must not underflow to 0 (got %g)",
              j, (double)q4_bf16_to_f32(dst_blk[(size_t)j]));
    }
    return 0;
}

static int test_modelopt_nvfp4_safetensors_unpack(void) {
    /* Verify exact RadixArk/ModelOpt E2M1 + F8_E4M3FN + FP32 weight_scale_2 safetensors unpack */
    const char *dir = "/tmp/oa-r13-test/modelopt_nvfp4_unit";
    mkdir_p(dir);
    std::string sh_path = std::string(dir) + "/model-00001-of-00001.safetensors";

    /* 1 layer, 1 expert, n_embd=16, n_ff_exp=16 */
    const int L = 1, E = 1, D = 16, FF = 16;
    const size_t w_bytes = (size_t)FF * (size_t)(D / 2);     /* 128 B */
    const size_t sc_bytes = (size_t)FF * (size_t)(D / 16);   /* 16 B */
    std::vector<uint8_t> data;
    auto push_bytes = [&](const void *p, size_t n) -> std::pair<size_t, size_t> {
        size_t s = data.size();
        const uint8_t *bp = (const uint8_t *)p;
        data.insert(data.end(), bp, bp + n);
        return { s, data.size() };
    };

    /* Row 0 of gate_proj: ws2 = 0.25, sc_e4m3 = 0x38 (e=7,m=0 => 1.0) => eff = 0.25
       byte 0 = 0x97 (lo=7 => +6.0 * 0.25 = +1.5; hi=9 => -0.5 * 0.25 = -0.125) */
    std::vector<uint8_t> gw(w_bytes, 0), gsc(sc_bytes, 0x38u);
    gw[0] = 0x97u;
    float gws2 = 0.25f;
    std::vector<uint8_t> uw(w_bytes, 0x24u), usc(sc_bytes, 0x40u); /* 0x40: e=8,m=0 => 2.0; lo=4=>2.0, hi=2=>1.0 */
    float uws2 = 0.5f; /* eff = 1.0 => +2.0, +1.0 */
    std::vector<uint8_t> dw(w_bytes, 0xF5u), dsc(sc_bytes, 0x30u); /* 0x30: e=6,m=0 => 0.5; lo=5=>3.0, hi=15=>-6.0 */
    float dws2 = 0.5f; /* eff = 0.25 => +0.75, -1.5 */
    float ple_sc = 0.005126953125f;

    auto o_gw = push_bytes(gw.data(), gw.size());
    auto o_gsc = push_bytes(gsc.data(), gsc.size());
    auto o_gws2 = push_bytes(&gws2, 4);
    auto o_uw = push_bytes(uw.data(), uw.size());
    auto o_usc = push_bytes(usc.data(), usc.size());
    auto o_uws2 = push_bytes(&uws2, 4);
    auto o_dw = push_bytes(dw.data(), dw.size());
    auto o_dsc = push_bytes(dsc.data(), dsc.size());
    auto o_dws2 = push_bytes(&dws2, 4);
    auto o_ple = push_bytes(&ple_sc, 4);

    char hdr_buf[4096];
    int hlen_i = snprintf(hdr_buf, sizeof(hdr_buf),
        "{"
        "\"__metadata__\":{\"format\":\"pt\"},"
        "\"model.language_model.layers.0.mlp.experts.0.gate_proj.weight\":{\"dtype\":\"U8\",\"shape\":[16,8],\"data_offsets\":[%zu,%zu]},"
        "\"model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale\":{\"dtype\":\"F8_E4M3\",\"shape\":[16,1],\"data_offsets\":[%zu,%zu]},"
        "\"model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[%zu,%zu]},"
        "\"model.language_model.layers.0.mlp.experts.0.up_proj.weight\":{\"dtype\":\"U8\",\"shape\":[16,8],\"data_offsets\":[%zu,%zu]},"
        "\"model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale\":{\"dtype\":\"F8_E4M3\",\"shape\":[16,1],\"data_offsets\":[%zu,%zu]},"
        "\"model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale_2\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[%zu,%zu]},"
        "\"model.language_model.layers.0.mlp.experts.0.down_proj.weight\":{\"dtype\":\"U8\",\"shape\":[16,8],\"data_offsets\":[%zu,%zu]},"
        "\"model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale\":{\"dtype\":\"F8_E4M3\",\"shape\":[16,1],\"data_offsets\":[%zu,%zu]},"
        "\"model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_2\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[%zu,%zu]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[%zu,%zu]}"
        "}",
        o_gw.first, o_gw.second, o_gsc.first, o_gsc.second, o_gws2.first, o_gws2.second,
        o_uw.first, o_uw.second, o_usc.first, o_usc.second, o_uws2.first, o_uws2.second,
        o_dw.first, o_dw.second, o_dsc.first, o_dsc.second, o_dws2.first, o_dws2.second,
        o_ple.first, o_ple.second);
    CHECK(hlen_i > 0 && (size_t)hlen_i < sizeof(hdr_buf), "format synthetic ModelOpt safetensors header");

    FILE *sf = fopen(sh_path.c_str(), "wb");
    CHECK(sf != nullptr, "open synthetic ModelOpt safetensors");
    uint64_t hlen_u64 = (uint64_t)hlen_i;
    fwrite(&hlen_u64, 8, 1, sf);
    fwrite(hdr_buf, 1, (size_t)hlen_i, sf);
    fwrite(data.data(), 1, data.size(), sf);
    fclose(sf);

    ModelOptNvfp4Experts mo;
    std::string merr;
    CHECK(mo.load(dir, L, E, D, FF, merr), "ModelOptNvfp4Experts::load failed: %s", merr.c_str());
    CHECK(fabsf(mo.ple_fp8_scale - 0.005126953125f) < 1e-12f, "ModelOpt ple_fp8_scale exact");

    std::vector<uint16_t> d_gu((size_t)(2 * FF * D), 0), d_dn((size_t)(D * FF), 0);
    mo.unpack_expert_pair_bf16(0, 0, d_gu.data(), d_dn.data(), FF, D);
    CHECK(fabsf(q4_bf16_to_f32(d_gu[0]) - 1.5f) < 1e-6f && fabsf(q4_bf16_to_f32(d_gu[1]) + 0.125f) < 1e-6f,
          "gate_proj E2M1xUE4M3xFP32 unpack exact");
    CHECK(fabsf(q4_bf16_to_f32(d_gu[(size_t)(FF * D) + 0]) - 2.0f) < 1e-6f &&
          fabsf(q4_bf16_to_f32(d_gu[(size_t)(FF * D) + 1]) - 1.0f) < 1e-6f,
          "up_proj unpack exact");
    CHECK(fabsf(q4_bf16_to_f32(d_dn[0]) - 0.75f) < 1e-6f && fabsf(q4_bf16_to_f32(d_dn[1]) + 1.5f) < 1e-6f,
          "down_proj unpack exact");

    /* Missing expert must fail closed */
    ModelOptNvfp4Experts mo_bad;
    CHECK(!mo_bad.load(dir, 2, E, D, FF, merr), "incomplete layer count must fail closed");
    mo.close();
    (void)unlink(sh_path.c_str());
    (void)rmdir(dir);
    return 0;
}

static int test_presence_and_frequency_penalty_sampling(void) {
    const int32_t ids[4] = {101, 202, 303, 404};
    const float logits[4] = {10.0f, 9.8f, 5.0f, 1.0f};
    uint64_t rng = 0x123456789ABCDEF0ULL;
    std::unordered_map<int32_t, int32_t> counts;

    /* Zero penalty or empty counts keeps greedy top-1 (101) */
    CHECK(Qwen4TpuEngine::sample_topk_penalized(ids, logits, 4, 0.0, 0.95, 20, 0.0, 0.0, &counts, rng) == 101,
          "empty counts must select top-1");
    counts[101] = 1;
    CHECK(Qwen4TpuEngine::sample_topk_penalized(ids, logits, 4, 0.0, 0.95, 20, 0.0, 0.0, &counts, rng) == 101,
          "zero penalties must select unpenalized top-1");

    /* Presence penalty 0.5 drops 101 from 10.0 -> 9.5 < 9.8, flipping greedy tie-break to 202 */
    CHECK(Qwen4TpuEngine::sample_topk_penalized(ids, logits, 4, 0.0, 0.95, 20, 0.5, 0.0, &counts, rng) == 202,
          "presence_penalty must demote repeated token below close runner-up");

    /* Frequency penalty 0.05 leaves 1-count token at 9.95 > 9.8 (preserves math digit),
       but at 10 repetitions (10.0 - 0.5 = 9.5 < 9.8) breaks runaway ASCII/phrase loop */
    CHECK(Qwen4TpuEngine::sample_topk_penalized(ids, logits, 4, 0.0, 0.95, 20, 0.0, 0.05, &counts, rng) == 101,
          "small frequency_penalty must preserve single-use token");
    counts[101] = 10;
    CHECK(Qwen4TpuEngine::sample_topk_penalized(ids, logits, 4, 0.0, 0.95, 20, 0.0, 0.05, &counts, rng) == 202,
          "frequency_penalty must break 10x repeated loop token");

    /* Sliding 512-token 16-gram + 24-tail-run loop guard:
       1. Preserves 16-digit hex literals (e.g. 0x555555559000, 0x0000000000000000) untouched!
       2. Demotes >= 24x single-token ASCII loops (e.g. " \ \ \ ...") and >= 4th 16-gram repeat! */
    std::vector<int32_t> hex_hist(2, 9);
    for (int i = 0; i < 20; i++) hex_hist.push_back(5); /* 20 consecutive '5' digits < 24 */
    const int32_t c_ids[2] = {5, 6};
    const float c_lgs[2] = {10.0f, 8.5f};
    int32_t o_ids[2] = {0, 0};
    float o_lgs[2] = {0.0f, 0.0f};
    Qwen4TpuEngine::apply_sliding_4gram_loop_guard(hex_hist.data(), (int)hex_hist.size(), 2, c_ids, c_lgs, 2, o_ids, o_lgs);
    CHECK(o_ids[0] == 5, "16..20 consecutive hex digits must NOT be penalized");

    for (int i = 0; i < 4; i++) hex_hist.push_back(5); /* 24 consecutive tokens -> penalized -3.0 */
    Qwen4TpuEngine::apply_sliding_4gram_loop_guard(hex_hist.data(), (int)hex_hist.size(), 2, c_ids, c_lgs, 2, o_ids, o_lgs);
    CHECK(o_ids[0] == 6, "24x single-token ASCII loop must demote loop token below runner-up");
    return 0;
}

int main(void) {
    if (test_fp8_e4m3_table_and_rne() != 0) return 1;
    if (test_nvfp4_qdq_rne_and_blocks() != 0) return 1;
    if (test_ple_fp8_scaled_and_calibrated_nvfp4() != 0) return 1;
    if (test_nvfp4_awq_lite_super_outlier_mse() != 0) return 1;
    if (test_modelopt_nvfp4_safetensors_unpack() != 0) return 1;
    if (test_presence_and_frequency_penalty_sampling() != 0) return 1;
    if (test_cli_weight_quant_and_think_budget() != 0) return 1;
    if (test_early_stop_inside_think_forces_close_once() != 0) return 1;
    if (test_salted_prefix_pool_c16_isolation_and_zdr_zeroing() != 0) return 1;
    if (test_prometheus_metrics_and_supervisor_status() != 0) return 1;
    if (test_oo06_exec_vm_tpu_hook_and_span_digest() != 0) return 1;
    if (test_rc07_token_compacted_moe_and_adversarial_overflow() != 0) return 1;
    if (test_rc08_s4_fp8_quant_and_authority_admit() != 0) return 1;
    if (test_rc08_dflash2_wy_mlir_and_ir7_oaci_commit() != 0) return 1;
    printf("PASS: qwen4_tpu_serve_test (RC-07 Bucketed MoE + RC-08 WY/S4/FP8/DFlash2 + ModelOpt/AWQ NVFP4 + early-EOS think guard + OACI/IR7 + Prefix/ZDR + Metrics + exec-vm green)\n");
    return 0;
}
