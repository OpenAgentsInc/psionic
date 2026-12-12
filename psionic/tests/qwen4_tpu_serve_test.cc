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

int main(void) {
    if (test_fp8_e4m3_table_and_rne() != 0) return 1;
    if (test_nvfp4_qdq_rne_and_blocks() != 0) return 1;
    if (test_cli_weight_quant_and_think_budget() != 0) return 1;
    if (test_salted_prefix_pool_c16_isolation_and_zdr_zeroing() != 0) return 1;
    if (test_prometheus_metrics_and_supervisor_status() != 0) return 1;
    if (test_oo06_exec_vm_tpu_hook_and_span_digest() != 0) return 1;
    printf("PASS: qwen4_tpu_serve_test (FP8/NVFP4 + C=16 Salted Prefix/ZDR + Prometheus /metrics + OO-06 exec-vm green)\n");
    return 0;
}
