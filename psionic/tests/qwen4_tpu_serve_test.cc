/* Firm reason: 5 (C++14 unit test suite for psionic/platform/qwen4-tpu-serve.cc:
   verifies ModelOpt 0.48 NVFP4 E2M1 RNE tie-to-even + FP8 E4M3FN/16 micro-block +
   per-matrix FP32 global scale QDQ, unscaled F8_E4M3 PLE quantization, and
   --weight-quant / --think-budget CLI parsing). */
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

static int test_cli_weight_quant_and_think_budget(void) {
    {
        const char *argv[] = {
            "psionic-qwen4-tpu-serve", "--model-dir", "/mnt/q4/model",
            "--weight-quant", "nvfp4", "--think-budget", "23500",
            "--think-budget-low", "1024", "--think-budget-high", "24000"
        };
        ServeCliConfig cli;
        bool help = false;
        CHECK(parse_serve_cli((int)(sizeof(argv) / sizeof(argv[0])), (char **)argv, cli, help) && !help,
              "parse nvfp4 CLI");
        CHECK(cli.weight_quant == "nvfp4" && !cli.moe_int8, "nvfp4 disables moe_int8");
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
    return 0;
}

int main(void) {
    if (test_fp8_e4m3_table_and_rne() != 0) return 1;
    if (test_nvfp4_qdq_rne_and_blocks() != 0) return 1;
    if (test_cli_weight_quant_and_think_budget() != 0) return 1;
    printf("PASS: qwen4_tpu_serve_test (FP8 E4M3FN + NVFP4 RNE QDQ + --weight-quant/--think-budget CLI green)\n");
    return 0;
}
