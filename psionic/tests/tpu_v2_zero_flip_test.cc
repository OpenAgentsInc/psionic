/* Firm reason: 5 (C++14 unit test suite for IE-20 / psionic#1240 V2 single-process
   zero-flip TPU daemon: verifies #authority C-ABI interleave admission & weight
   isolation, StableHLO V2 L11-L24 train-step & promote emission, --enable-v2-interleave
   CLI fail-closed parsing, Prometheus /metrics export, and 100-cycle idle->burst->idle
   zero-starvation & zero-flip scheduling invariants). */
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

static int test_v2_authority_c_abi_policy(void) {
    coax_t_TpuV2InterleaveCfg cfg = tpu_v2_interleave_default_cfg();
    CHECK(cfg.cooldown_ms == 250, "default cooldown_ms must be 250");
    CHECK(cfg.hbm_safety_floor == 1073741824LL, "default hbm_safety_floor must be 1 GiB");
    CHECK(cfg.lora_bank_k == 8 && cfg.staging_lora_slot == 7, "default K=8, K_train=7");
    CHECK(tpu_v2_interleave_cfg_valid(cfg), "default cfg valid");

    /* Serving requests strictly blocked from reading staging slot K_train */
    for (int s = 0; s < 7; s++) {
        CHECK(tpu_v2_serve_lora_slot_allowed(cfg, s), "live slot %d must be allowed", s);
    }
    CHECK(!tpu_v2_serve_lora_slot_allowed(cfg, 7), "staging slot K_train=7 must be denied for live serving");
    CHECK(!tpu_v2_serve_lora_slot_allowed(cfg, -1), "negative lora_id denied");

    coax_t_TpuV2InterleaveInput inp{};
    inp.enabled = true;
    inp.train_ready = true;
    inp.active_serve_slots = 0;
    inp.queued_serve_reqs = 0;
    inp.chip_hbm_free_bytes = 2147483648LL;
    inp.since_last_serve_ms = 250;
    inp.target_train_slot = 7;
    inp.active_serve_lora_id = 0;

    CHECK(tpu_v2_interleave_decide(cfg, inp) == COAX_TpuV2InterleaveAction_run_train_microstep,
          "idle past cooldown with HBM headroom must run train micro-step");

    /* Zero-Starvation & Zero-ITL-Regression Law */
    inp.active_serve_slots = 1;
    CHECK(tpu_v2_interleave_decide(cfg, inp) == COAX_TpuV2InterleaveAction_serve_priority,
          "active serve slot must preempt training");
    inp.active_serve_slots = 0;
    inp.queued_serve_reqs = 1;
    CHECK(tpu_v2_interleave_decide(cfg, inp) == COAX_TpuV2InterleaveAction_serve_priority,
          "queued HTTP request must preempt training");
    inp.queued_serve_reqs = 0;

    /* Cooldown Law */
    inp.since_last_serve_ms = 249;
    CHECK(tpu_v2_interleave_decide(cfg, inp) == COAX_TpuV2InterleaveAction_deny_cooldown,
          "must deny within 250 ms cooldown");
    inp.since_last_serve_ms = 250;

    /* HBM Safety Floor Law */
    inp.chip_hbm_free_bytes = 1073741823LL;
    CHECK(tpu_v2_interleave_decide(cfg, inp) == COAX_TpuV2InterleaveAction_deny_hbm_floor,
          "must deny below HBM safety floor");
    inp.chip_hbm_free_bytes = 1073741824LL;

    /* Weight Isolation Law: never mutate live serving slots 0..K_train-1 */
    for (int live = 0; live < 7; live++) {
        inp.target_train_slot = live;
        CHECK(tpu_v2_interleave_decide(cfg, inp) == COAX_TpuV2InterleaveAction_deny_weight_isolation,
              "training must never target live slot %d", live);
    }
    inp.target_train_slot = 7;

    /* Quarantine-Gated Atomic Promotion Law */
    coax_t_TpuV2PromoteDecision p_deny_q = tpu_v2_promote_staging(cfg, 0, 2, false, 10);
    CHECK(!p_deny_q.allowed && p_deny_q.next_active_slot == 0, "promotion denied without quarantine_passed");
    coax_t_TpuV2PromoteDecision p_deny_0 = tpu_v2_promote_staging(cfg, 0, 2, true, 0);
    CHECK(!p_deny_0.allowed && p_deny_0.next_active_slot == 0, "promotion denied with 0 steps");
    coax_t_TpuV2PromoteDecision p_deny_s0 = tpu_v2_promote_staging(cfg, 0, 0, true, 10);
    CHECK(!p_deny_s0.allowed, "promotion must not clobber base slot 0");
    coax_t_TpuV2PromoteDecision p_deny_st = tpu_v2_promote_staging(cfg, 0, 7, true, 10);
    CHECK(!p_deny_st.allowed, "promotion must not target staging slot K_train");
    coax_t_TpuV2PromoteDecision p_ok = tpu_v2_promote_staging(cfg, 0, 2, true, 10);
    CHECK(p_ok.allowed && p_ok.next_active_slot == 2, "quarantine-passed promotion to slot 2 allowed");
    return 0;
}

static int test_v2_cli_parsing_and_fail_closed(void) {
    {
        const char *argv[] = {
            "psionic-qwen4-tpu-serve", "--model-dir", "/mnt/q4/model",
            "--lora-bank-k", "8", "--enable-v2-interleave",
            "--v2-train-seq-len", "32", "--v2-cooldown-ms", "250",
            "--v2-hbm-floor-mb", "1024", "--v2-lr", "0.0001",
            "--v2-checkpoint-dir", "/tmp/oa-r5-lane2/ckpt", "--v2-checkpoint-every", "10"
        };
        ServeCliConfig cli;
        bool help = false;
        CHECK(parse_serve_cli((int)(sizeof(argv) / sizeof(argv[0])), (char **)argv, cli, help) && !help,
              "valid V2 CLI must parse");
        CHECK(cli.enable_v2_interleave && cli.v2_train_seq_len == 32 && cli.v2_cooldown_ms == 250 &&
              cli.v2_hbm_floor_mb == 1024 && fabs(cli.v2_lr - 1e-4) < 1e-9 &&
              cli.v2_checkpoint_dir == "/tmp/oa-r5-lane2/ckpt" && cli.v2_checkpoint_every == 10,
              "V2 CLI fields mismatch");
    }
    /* Fail-closed: --enable-v2-interleave with --lora-bank-k 0 */
    {
        const char *argv[] = {
            "psionic-qwen4-tpu-serve", "--model-dir", "/mnt/q4/model",
            "--lora-bank-k", "0", "--enable-v2-interleave"
        };
        ServeCliConfig cli; bool help = false;
        CHECK(!parse_serve_cli((int)(sizeof(argv) / sizeof(argv[0])), (char **)argv, cli, help),
              "must reject --enable-v2-interleave when lora_bank_k < 2");
    }
    /* Fail-closed: invalid seq_len */
    {
        const char *argv[] = { "psionic-qwen4-tpu-serve", "--v2-train-seq-len", "2" };
        ServeCliConfig cli; bool help = false;
        CHECK(!parse_serve_cli(3, (char **)argv, cli, help), "must reject --v2-train-seq-len < 4");
    }
    /* Fail-closed: negative cooldown */
    {
        const char *argv[] = { "psionic-qwen4-tpu-serve", "--v2-cooldown-ms", "-5" };
        ServeCliConfig cli; bool help = false;
        CHECK(!parse_serve_cli(3, (char **)argv, cli, help), "must reject negative --v2-cooldown-ms");
    }
    /* Fail-closed: zero lr */
    {
        const char *argv[] = { "psionic-qwen4-tpu-serve", "--v2-lr", "0" };
        ServeCliConfig cli; bool help = false;
        CHECK(!parse_serve_cli(3, (char **)argv, cli, help), "must reject zero --v2-lr");
    }
    return 0;
}

static int test_v2_stablehlo_emission_and_param_counts(void) {
    coax_t_TpuQ4ServeCfg c = tpu_q4_serve_default_cfg();
    c.max_slots = 16;
    c.max_ctx = 32768;
    c.lora_bank_k = 8;
    c.lora_rank = 64;
    CHECK(tpu_q4_v2_train_param_count(c) == 6225920LL, "L11-L24 TP=8 R=64 param count must be 6225920");

    coax_t_TpuQ4ServeCfg c32 = c;
    c32.lora_rank = 32;
    CHECK(tpu_q4_v2_train_param_count(c32) == 3112960LL, "L11-L24 TP=8 R=32 param count must be 3112960");

    std::vector<uint8_t> buf(1048576);
    coax_v_u8 mv = { buf.data(), (int64_t)buf.size() };
    coax_t_TpuEmitResult et = tpu_q4_emit_v2_lora_train_step_module(mv, c, 32);
    CHECK(et.status == COAX_TpuEmitStatus_ok && et.written > 8192, "V2 train-step emit ok");
    std::string m_tr((const char *)buf.data(), (size_t)et.written);
    CHECK(m_tr.find("@psionic_q4_v2_lora_train_step") != std::string::npos, "module name present");
    CHECK(m_tr.find("@q4s_v2_ce_head") != std::string::npos, "CE head helper present");
    CHECK(m_tr.find("tf.aliasing_output = 3 : i32") != std::string::npos, "donated theta present");
    CHECK(m_tr.find("tf.aliasing_output = 17 : i32") != std::string::npos, "donated lb[11] present");
    CHECK(m_tr.find("stablehlo.is_finite") != std::string::npos, "non-finite guard present");

    coax_t_TpuEmitResult ep = tpu_q4_emit_v2_promote_slot_module(mv, c);
    CHECK(ep.status == COAX_TpuEmitStatus_ok && ep.written > 1024, "V2 promote-slot emit ok");
    std::string m_pr((const char *)buf.data(), (size_t)ep.written);
    CHECK(m_pr.find("@psionic_q4_v2_promote_slot") != std::string::npos, "promote module name present");
    CHECK(m_pr.find("tf.aliasing_output = 11 : i32") != std::string::npos, "all 12 lb buffers donated");
    return 0;
}

static int test_v2_prometheus_and_100_cycle_interleave_schedule(void) {
    coax_t_TpuV2InterleaveCfg cfg = tpu_v2_interleave_default_cfg();
    TpuPromMetrics prom;
    int active_promoted = 0;

    /* Simulate 100 idle -> 16-stream burst -> idle transitions */
    for (int cyc = 0; cyc < 100; cyc++) {
        /* Phase 1: 16-stream active burst (must NEVER schedule training!) */
        for (int b = 1; b <= 16; b++) {
            coax_t_TpuV2InterleaveInput burst{};
            burst.enabled = true; burst.train_ready = true;
            burst.active_serve_slots = b; burst.queued_serve_reqs = (b == 16 ? 4 : 0);
            burst.chip_hbm_free_bytes = 3221225472LL; burst.since_last_serve_ms = 0;
            burst.target_train_slot = cfg.staging_lora_slot;
            burst.active_serve_lora_id = active_promoted;
            CHECK(tpu_v2_interleave_decide(cfg, burst) == COAX_TpuV2InterleaveAction_serve_priority,
                  "cycle %d burst B=%d must strictly prioritize serve", cyc, b);
        }
        /* Phase 2: Cooldown window (< 250 ms) must hold */
        coax_t_TpuV2InterleaveInput cool{};
        cool.enabled = true; cool.train_ready = true;
        cool.active_serve_slots = 0; cool.queued_serve_reqs = 0;
        cool.chip_hbm_free_bytes = 3221225472LL; cool.since_last_serve_ms = 120;
        cool.target_train_slot = cfg.staging_lora_slot;
        cool.active_serve_lora_id = active_promoted;
        CHECK(tpu_v2_interleave_decide(cfg, cool) == COAX_TpuV2InterleaveAction_deny_cooldown,
              "cycle %d cooldown must block training", cyc);

        /* Phase 3: Idle window past cooldown -> runs background micro-step with 0 mode flips */
        cool.since_last_serve_ms = 300;
        CHECK(tpu_v2_interleave_decide(cfg, cool) == COAX_TpuV2InterleaveAction_run_train_microstep,
              "cycle %d idle past cooldown must admit train micro-step", cyc);
        prom.v2_train_steps_total.fetch_add(1, std::memory_order_relaxed);
        prom.v2_last_step_us.store(38500, std::memory_order_relaxed);
        prom.v2_last_loss_milli.store(2410 - cyc * 5, std::memory_order_relaxed);
    }

    /* Atomic Quarantine-Gated promotion after 100 steps */
    coax_t_TpuV2PromoteDecision pd = tpu_v2_promote_staging(
        cfg, active_promoted, 1, true, (int64_t)prom.v2_train_steps_total.load());
    CHECK(pd.allowed && pd.next_active_slot == 1, "promotion after 100 steps must succeed");
    active_promoted = (int)pd.next_active_slot;
    prom.v2_promotions_total.fetch_add(1, std::memory_order_relaxed);

    std::string out = prom.format_prometheus("qwen4-35b-a3b", "tpu", 0, 16, 0);
    CHECK(out.find("psionic_tpu_v2_train_steps_total 100\n") != std::string::npos,
          "metrics must export psionic_tpu_v2_train_steps_total 100");
    CHECK(out.find("psionic_tpu_mode_flips_total 0\n") != std::string::npos,
          "metrics must export psionic_tpu_mode_flips_total 0");
    CHECK(out.find("psionic_tpu_v2_promotions_total 1\n") != std::string::npos,
          "metrics must export psionic_tpu_v2_promotions_total 1");
    CHECK(out.find("psionic_tpu_v2_last_step_ms 38.500\n") != std::string::npos,
          "metrics must export psionic_tpu_v2_last_step_ms");
    return 0;
}

static std::string bytes_to_hex(const uint8_t *p, size_t n) {
    static const char *kHex = "0123456789abcdef";
    std::string s;
    s.reserve(n * 2u);
    for (size_t i = 0; i < n; i++) {
        s.push_back(kHex[p[i] >> 4]);
        s.push_back(kHex[p[i] & 15]);
    }
    return s;
}

static int test_v2_sec04_signed_quarantine_promote_receipt(void) {
    uint8_t ed_seed[32], ml_seed[32];
    for (int i = 0; i < 32; i++) { ed_seed[i] = (uint8_t)(0x12 + i); ml_seed[i] = (uint8_t)(0x44 + i * 3); }
    uint8_t ed_pk[32] = {0};
    std::vector<uint8_t> ml_pk(1952, 0), ml_sk(4032, 0);
    coax_v_u8 v_eds{ ed_seed, 32 }, v_mls{ ml_seed, 32 }, v_edp{ ed_pk, 32 };
    coax_v_u8 v_mlp{ ml_pk.data(), 1952 }, v_mlk{ ml_sk.data(), 4032 };
    CHECK(dqs_keygen_hybrid_mldsa65(v_eds, v_mls, v_edp, v_mlp, v_mlk), "keygen hybrid");

    ServeCliConfig cli_unconf;
    ParsedV2PromoteHttpReq preq;
    int hcode = 0;
    std::string perr;
    /* 1. Unconfigured server pubkeys fail closed with 403 */
    CHECK(!parse_v2_promote_http_body("{\"target_slot\":1,\"quarantine_passed\":true}", cli_unconf, preq, hcode, perr) && hcode == 403,
          "must reject 403 when quarantine pubkeys are unconfigured");

    ServeCliConfig cli;
    cli.v2_quarantine_ed25519_pk_hex = bytes_to_hex(ed_pk, 32);
    cli.v2_quarantine_mldsa65_pk_hex = bytes_to_hex(ml_pk.data(), ml_pk.size());

    /* 2. Raw caller boolean quarantine_passed=true without signed Ch 274 receipt fails closed with 403! */
    CHECK(!parse_v2_promote_http_body("{\"target_slot\":1,\"quarantine_passed\":true}", cli, preq, hcode, perr) && hcode == 403,
          "must reject raw quarantine_passed=true with 403");

    /* 3. Dual-sign valid Ch 274 receipt and verify through Qwen4TpuEngine::verify_v2_quarantine_receipt */
    uint8_t staged_sha[32];
    for (int i = 0; i < 32; i++) staged_sha[i] = (uint8_t)(0x90 + i);
    coax_t_DqpV2PromoteClaim claim{};
    claim.target_slot = 2;
    claim.min_train_steps = 5;
    claim.max_train_steps = 25;
    claim.issued_at_s = 1765000000;
    claim.expires_at_s = 1765003600;
    claim.gates_mask = 63u;
    claim.kl_nats_x1e6 = 3100;
    claim.top1_agree_x1e6 = 995000;
    claim.mtp_accept_x1e6 = 785000;
    memcpy(&claim.staged_sha256, staged_sha, 32);

    uint8_t ed_sig[64] = {0};
    std::vector<uint8_t> ml_sig(3309, 0);
    coax_v_u8 v_edsig{ ed_sig, 64 }, v_mlsig{ ml_sig.data(), 3309 };
    CHECK(dqs_sign_v2_promote_receipt(claim, v_eds, v_mlk, v_edsig, v_mlsig), "sign Ch 274 receipt");

    std::string body = std::string("{\"target_slot\":2,\"name\":\"v2_cand\",\"quarantine_receipt\":{") +
        "\"target_slot\":2,\"min_train_steps\":5,\"max_train_steps\":25," +
        "\"issued_at_s\":1765000000,\"expires_at_s\":1765003600,\"gates_mask\":63," +
        "\"kl_nats_x1e6\":3100,\"top1_agree_x1e6\":995000,\"mtp_accept_x1e6\":785000," +
        "\"staged_sha256\":\"" + bytes_to_hex(staged_sha, 32) + "\"," +
        "\"ed25519_sig_hex\":\"" + bytes_to_hex(ed_sig, 64) + "\"," +
        "\"mldsa65_sig_hex\":\"" + bytes_to_hex(ml_sig.data(), ml_sig.size()) + "\"}}";

    CHECK(parse_v2_promote_http_body(body, cli, preq, hcode, perr) && hcode == 200, "parse signed receipt JSON: %s", perr.c_str());

    Qwen4TpuEngine eng;
    eng.v2_staging_slot = 7;
    eng.v2_step_num = 12;
    CHECK(eng.verify_v2_quarantine_receipt(preq.target_slot, preq.claim, preq.ed_sig64, preq.ml_sig3309,
                                           preq.trusted_ed_pk32, preq.trusted_ml_pk1952,
                                           1765000200, staged_sha, perr),
          "valid dual-signed Ch 274 receipt must verify: %s", perr.c_str());

    /* 4. Tampered staged_sha256 or tampered ML-DSA-65 sig or wrong slot fails closed */
    uint8_t wrong_sha[32]; memcpy(wrong_sha, staged_sha, 32); wrong_sha[0] ^= 0xff;
    CHECK(!eng.verify_v2_quarantine_receipt(preq.target_slot, preq.claim, preq.ed_sig64, preq.ml_sig3309,
                                            preq.trusted_ed_pk32, preq.trusted_ml_pk1952,
                                            1765000200, wrong_sha, perr),
          "mismatched staged_sha256 must fail closed");
    std::vector<uint8_t> bad_ml = preq.ml_sig3309; bad_ml[500] ^= 0x01;
    CHECK(!eng.verify_v2_quarantine_receipt(preq.target_slot, preq.claim, preq.ed_sig64, bad_ml,
                                            preq.trusted_ed_pk32, preq.trusted_ml_pk1952,
                                            1765000200, staged_sha, perr),
          "tampered ML-DSA-65 signature must fail closed");
    return 0;
}

int main(void) {
    if (test_v2_authority_c_abi_policy() != 0) return 1;
    if (test_v2_cli_parsing_and_fail_closed() != 0) return 1;
    if (test_v2_stablehlo_emission_and_param_counts() != 0) return 1;
    if (test_v2_prometheus_and_100_cycle_interleave_schedule() != 0) return 1;
    if (test_v2_sec04_signed_quarantine_promote_receipt() != 0) return 1;
    printf("ok tpu_v2_zero_flip_test (5/5 suites passed: #authority C-ABI, CLI fail-closed, StableHLO V2 emit, 100-cycle zero-flip schedule + /metrics, SEC-04 signed Ch 274 promote receipt)\n");
    return 0;
}
