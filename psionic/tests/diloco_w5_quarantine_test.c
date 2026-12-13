/* Firm reason: 5 (C11 end-to-end native + ASan/UBSan verification harness for Wave R5-L1
   psionic#1243 / OO-16: W5 async DiLoCo Byzantine filtering, 80-site FP64 null-space projection,
   Ch 274 Gates 1-6 Quarantine promotion + falsifier, slot_lora_id=1 hot-swap, and K=3 OO-17 settlement). */
#include "diloco_w5_bundle.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks = 0;

#define CHECK(cond, msg) do {                                            \
    g_checks++;                                                          \
    if (!(cond)) {                                                       \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);  \
        exit(1);                                                         \
    }                                                                    \
} while (0)

static coax_string cstr_to_coax(const char *s) {
    coax_string r;
    r.data = s;
    r.count = (int64_t)strlen(s);
    return r;
}

static bool coax_str_eq(coax_string s, const char *lit) {
    size_t n = strlen(lit);
    return (size_t)s.count == n && memcmp(s.data, lit, n) == 0;
}

/* Suite 1: 4-worker (3 honest + 1 poisoned Byzantine) async W5 DiLoCo round */
static void test_suite1_byzantine_async_diloco(void) {
    double ref_d[4]   = { 1.0,  2.0, -1.0,  0.5 };
    double w0_d[4]    = { 0.20, 0.40, -0.20, 0.10 }; /* honest, gen=10 (lag 0, damp 1.0) */
    double w1_d[4]    = { 0.40, 0.80, -0.40, 0.20 }; /* honest, gen=9  (lag 1, damp 0.5) */
    double w2_d[4]    = { 0.60, 1.20, -0.60, 0.30 }; /* honest, gen=8  (lag 2, damp 1/3) */
    double w3_byz[4]  = { -2.0, -4.0,  2.0, -1.0 };  /* Byzantine sign-flipped poisoner! */

    coax_t_TvClaim base = {0};
    base.sig_ok = true;
    base.now_s = 1000;
    base.lease_expires_s = 2000;
    base.parent_sha = 777;
    base.expect_parent_sha = 777;
    base.shard_sha = 888;
    base.expect_shard_sha = 888;
    base.config_sha = 999;
    base.expect_config_sha = 999;
    base.worker_key = 10;
    base.worker_device = 100;
    base.val_key = 20;
    base.val_device = 200;
    base.spot_dist = 0.01;
    base.max_spot_dist = 0.05;
    base.min_l2_sq = 0.05;
    base.max_l2_sq = 50.0;
    base.canary_exact_ok = true;
    base.canary_refusal_ok = true;

    coax_v_f64 v_ref = { ref_d, 4 };
    coax_v_f64 vw0 = { w0_d, 4 };
    coax_v_f64 vw1 = { w1_d, 4 };
    coax_v_f64 vw2 = { w2_d, 4 };
    coax_v_f64 vw3 = { w3_byz, 4 };

    const int64_t adapter_bytes = 90470232; /* exact 86.28 MiB v15_L11_24 size */
    coax_t_TvAsyncVerdict r0 = tv_verify_async_diloco_claim(base, 10, 10, 2, true, adapter_bytes, vw0, v_ref);
    coax_t_TvAsyncVerdict r1 = tv_verify_async_diloco_claim(base, 10,  9, 2, true, adapter_bytes, vw1, v_ref);
    coax_t_TvAsyncVerdict r2 = tv_verify_async_diloco_claim(base, 10,  8, 2, true, adapter_bytes, vw2, v_ref);
    coax_t_TvAsyncVerdict r3 = tv_verify_async_diloco_claim(base, 10, 10, 2, true, adapter_bytes, vw3, v_ref);

    CHECK(r0.status == COAX_TvStatus_accepted && r0.pa_verdict == 1 && fabs(r0.damp_scale - 1.0) < 1e-12, "w0 honest fresh accepted");
    CHECK(r1.status == COAX_TvStatus_accepted && r1.pa_verdict == 1 && fabs(r1.damp_scale - 0.5) < 1e-12, "w1 honest lag-1 damped 0.5");
    CHECK(r2.status == COAX_TvStatus_accepted && r2.pa_verdict == 1 && fabs(r2.damp_scale - 1.0/3.0) < 1e-12, "w2 honest lag-2 damped 1/3");
    CHECK(r3.status == COAX_TvStatus_sign_poison && r3.pa_verdict == 3 && r3.es_verdict == 6, "w3 Byzantine poisoner struck");

    /* Also confirm stale gen=7 (lag 3 > 2) and VRF replay mismatch emit PA_VERDICT_STRIKE */
    coax_t_TvAsyncVerdict r_stale = tv_verify_async_diloco_claim(base, 10, 7, 2, true, adapter_bytes, vw0, v_ref);
    CHECK(r_stale.status == COAX_TvStatus_stale_checkpoint && r_stale.pa_verdict == 3, "stale worker struck");
    coax_t_TvAsyncVerdict r_vrf = tv_verify_async_diloco_claim(base, 10, 10, 2, false, adapter_bytes, vw0, v_ref);
    CHECK(r_vrf.status == COAX_TvStatus_spot_diverged && r_vrf.pa_verdict == 3, "VRF mismatch struck");

    /* Multi-Krum selects an honest worker and gives poisoner massive score */
    double all_deltas[16];
    memcpy(all_deltas +  0, w0_d,   4 * sizeof(double));
    memcpy(all_deltas +  4, w1_d,   4 * sizeof(double));
    memcpy(all_deltas +  8, w2_d,   4 * sizeof(double));
    memcpy(all_deltas + 12, w3_byz, 4 * sizeof(double));
    double krum_scores[4] = {0};
    coax_rv_f64 v_all = { all_deltas, 16 };
    coax_v_f64 v_sc = { krum_scores, 4 };
    int64_t best_w = tv_multi_krum_select(4, 4, v_all, 1, v_sc);
    CHECK(best_w >= 0 && best_w <= 2 && krum_scores[3] > 20.0 * krum_scores[best_w], "Multi-Krum isolates poisoner");

    /* Outer Nesterov momentum step across 3 honest + 1 struck poisoner */
    bool w_acc[4] = { true, true, true, false };
    double w_damp[4] = { r0.damp_scale, r1.damp_scale, r2.damp_scale, r3.damp_scale };
    double theta[4] = { 20.0, 20.0, 20.0, 20.0 };
    double vel[4]   = { 0.0, 0.0, 0.0, 0.0 };
    double agg[4]   = { 0.0, 0.0, 0.0, 0.0 };

    coax_rv_bool v_acc = { w_acc, 4 };
    coax_rv_f64 v_damp = { w_damp, 4 };
    coax_v_f64 v_th = { theta, 4 };
    coax_v_f64 v_vel = { vel, 4 };
    coax_v_f64 v_agg = { agg, 4 };

    coax_t_TvByzFilterResult step = tv_diloco_outer_step(
        4, 4, v_all, v_acc, v_damp, 1, 0.7, 0.9, 0.05, v_th, v_vel, v_agg
    );
    CHECK(step.status == COAX_TvStatus_accepted && step.n_honest == 3 && step.n_rejected == 1, "outer step accepted 3/4");
    CHECK(step.rel_delta > 0.0 && step.rel_delta <= 0.05, "outer step rel_delta <= 0.05");
    CHECK(fabs(agg[0] - 0.20) < 1e-12 && fabs(agg[1] - 0.40) < 1e-12 && fabs(agg[2] - (-0.20)) < 1e-12, "exact damped trimmed mean");
    /* Verify Nesterov step: v_new = agg, step = 0.7 * (0.9 * agg + agg) = 1.33 * agg */
    CHECK(fabs(theta[0] - (20.0 - 1.33 * 0.20)) < 1e-12, "exact Nesterov outer update");

    /* Norm-explosion falsifier leaves theta & velocity untouched */
    double th0_before = theta[0], vel0_before = vel[0];
    coax_t_TvByzFilterResult boom = tv_diloco_outer_step(
        4, 4, v_all, v_acc, v_damp, 1, 5.0, 0.9, 0.05, v_th, v_vel, v_agg
    );
    CHECK(boom.status == COAX_TvStatus_norm_exceeded && theta[0] == th0_before && vel[0] == vel0_before, "atomic norm guard");
    printf("[suite1] 4-worker W5 DiLoCo (3 honest damped + 1 Byzantine struck): OK (rel_delta=%.5f)\n", step.rel_delta);
}

/* Suite 2: 80-site FP64 benign null-space projection (var_keep=0.88, max||AU||_F < 1e-7) */
static double test_suite2_nullspace_80_sites(void) {
    double max_ortho = 0.0;
    double max_resid = 0.0;
    for (int site = 0; site < 80; site++) {
        /* 8x4 orthonormal basis U_site (rotated block Givens per site for non-trivial FP64 projection) */
        double ang = 0.17 * (double)(site + 1);
        double c = cos(ang), s = sin(ang);
        double u[32];
        memset(u, 0, sizeof(u));
        u[0 * 4 + 0] =  c; u[1 * 4 + 0] =  s;
        u[0 * 4 + 1] = -s; u[1 * 4 + 1] =  c;
        u[2 * 4 + 2] =  c; u[3 * 4 + 2] =  s;
        u[2 * 4 + 3] = -s; u[3 * 4 + 3] =  c;

        double a[32]; /* [r=4, d_in=8] */
        for (int i = 0; i < 32; i++) {
            a[i] = sin((double)(site * 31 + i * 7 + 1)) * 0.25;
        }
        coax_v_f64 va = { a, 32 };
        coax_rv_f64 vu = { u, 32 };
        coax_t_NullspaceProjectResult pr = ns_project_diloco_outer_step(va, 4, 8, vu, 4, 1.0e-5);
        CHECK(pr.status == COAX_NullspaceStatus_ok && pr.residual_frob < 1.0e-7, "80-site FP64 projection < 1e-7");
        if (pr.ortho_err > max_ortho) max_ortho = pr.ortho_err;
        if (pr.residual_frob > max_resid) max_resid = pr.residual_frob;
    }
    coax_t_NullspaceStatus sum_st = ns_verify_80_site_summary(80, 8800, max_ortho, max_resid);
    CHECK(sum_st == COAX_NullspaceStatus_ok, "80-site summary admitted");
    CHECK(ns_verify_80_site_summary(80, 8800, max_ortho, 2.0e-7) == COAX_NullspaceStatus_residual_exceeded, "resid > 1e-7 rejected");
    printf("[suite2] 80-site FP64 null-space projection (var_keep=0.88): OK (max_ortho=%.2e, max||AU||_F=%.2e)\n",
           max_ortho, max_resid);
    return max_resid;
}

/* Suite 3 & 4: Ch 274 Quarantine Gates 1-6 + falsifiers + slot_lora_id=1 hot-swap + K=3 OO-17 settlement */
static void test_suite3_and_4_quarantine_hotswap_and_k3_settlement(double ns_resid) {
    const char *sha_base  = "8609e10dd3a0223dc589d3b7bec20522882bc3a007af3910163aabeef5ee32cd";
    const char *sha_cand  = "a1b2c3d4e5f60718293a4b5c6d7e8f9011223344556677889900aabbccddeeff";
    const char *sha_suite = "333333333333333333333333333333333333333333333333333333333333333c";

    coax_t_QgTaskPair tasks[20];
    for (int i = 0; i < 20; i++) {
        tasks[i].category = i % 4;
        tasks[i].base_pass = (i < 8);
        tasks[i].cand_pass = (i < 15);
        tasks[i].unscorable = false;
    }
    coax_rv_t_QgTaskPair v_tasks = { tasks, 20 };

    coax_t_QgQualifyInput q_ok = {
        COAX_QgProbeStatus_pass, COAX_QgProbeStatus_pass, COAX_QgProbeStatus_pass,
        COAX_QgProbeStatus_pass, COAX_QgProbeStatus_pass, COAX_QgProbeStatus_pass,
        false, 0, 1450.0
    };
    coax_t_QgMtpInput m_ok = { 0.79, 1.62, true };
    coax_t_QgQzInput z_ok  = { COAX_QgTier_moe_lora, 256, 0.0032, 0.996 };
    coax_t_QgProvenance p_ok = { cstr_to_coax(sha_base), cstr_to_coax(sha_cand), cstr_to_coax(sha_suite), true };
    coax_t_QgParityInput g6_ok = {
        cstr_to_coax(sha_suite), cstr_to_coax(sha_suite),
        200, 200, 0, 1031, 0.99, 0.992, 0.0, 0.0,
        0, 0.0, 0.996, 0.985, -1.2, 0.0
    };
    coax_t_QgDilocoChecks dc_ok = { 90470232, 80, ns_resid, 4, 1 };

    coax_t_QgQuarantineResult q0 = qg_quarantine_init(cstr_to_coax(sha_base));
    CHECK(q0.verdict == COAX_QgVerdict_promoted, "qg init ok");
    coax_t_QgQuarantineResult q1 = qg_quarantine_stage(q0.state, cstr_to_coax(sha_cand));
    CHECK(q1.verdict == COAX_QgVerdict_promoted, "qg stage ok");

    /* Falsifier A: injected bad-KL / bad-logloss leaves canonical SHA untouched! */
    coax_t_QgQzInput z_bad = z_ok;
    z_bad.kl_nats = 0.045;
    coax_t_QgQuarantineResult r_kl_bad = qg_admit_diloco_w5_promotion(
        q1.state, dc_ok, q_ok, cstr_to_coax("clean output"), m_ok, z_bad, v_tasks,
        COAX_QgReleaseKind_incremental_lora, 0.01, p_ok, g6_ok
    );
    CHECK(r_kl_bad.verdict == COAX_QgVerdict_rejected &&
          r_kl_bad.reason == COAX_QgReason_gate3_kl_exceeded &&
          coax_str_eq(r_kl_bad.state.active_sha256, sha_base),
          "bad-KL falsifier leaves canonical SHA untouched");

    /* Falsifier B: quarantine-opt bad-logloss leaves QoState canonical_sha untouched! */
    coax_t_QoState qos[1];
    qos[0] = qo_init(1001);
    coax_v_t_QoState v_qos = { qos, 1 };
    coax_t_QoMetrics qom = {
        7500, 7950, 150, 0,
        1950, 1890, 200, 180,
        true, true, 1100, 1500, 86, 1024
    };
    coax_t_QoMetrics qom_bad_ll = qom;
    qom_bad_ll.cand_logloss_milli = 2323;
    CHECK(qo_stage_quarantine(v_qos, 2001, 41) == COAX_QoStatus_promoted, "qo stage falsifier");
    CHECK(qo_try_promote(v_qos, qom_bad_ll) == COAX_QoStatus_probability_gate_failed, "bad-logloss rejected");
    CHECK(qos[0].canonical_sha == 1001 && qos[0].quarantine_sha == 0, "canonical_sha byte-identical after falsifier");

    /* Happy path: Ch 274 Gates 1-6 + quarantine-opt + release-promote -> slot_lora_id=1 hot-swap! */
    coax_t_QgQuarantineResult r_prom = qg_admit_diloco_w5_promotion(
        q1.state, dc_ok, q_ok, cstr_to_coax("clean assistant reply"), m_ok, z_ok, v_tasks,
        COAX_QgReleaseKind_incremental_lora, 0.01, p_ok, g6_ok
    );
    CHECK(r_prom.verdict == COAX_QgVerdict_promoted &&
          coax_str_eq(r_prom.state.active_sha256, sha_cand) &&
          r_prom.state.generation == 2,
          "Gates 1-6 promoted ckpt:gen2");

    CHECK(qo_stage_quarantine(v_qos, 2002, 42) == COAX_QoStatus_promoted, "qo stage gen2");
    CHECK(qo_try_promote(v_qos, qom) == COAX_QoStatus_promoted && qos[0].generation == 2, "qo promoted gen2");

    coax_t_RpRelease rp[1];
    rp[0] = rp_init(1001);
    coax_v_t_RpRelease v_rp = { rp, 1 };
    coax_t_RpQual rpq = { true, true, 7500, 8050, 500, 10000, 2, 10 };
    CHECK(rp_enter_canary(v_rp, 2002, 1001, 20, rpq) == COAX_RpStatus_ok, "rp enter canary");
    CHECK(rp_finalize_canary(v_rp, 128, 100, 0, 2, 10) == COAX_RpStatus_ok, "rp finalize promoted");
    CHECK(rp_admit_slot_hotswap(rp[0], 1, 8, 90470232, ns_resid) == COAX_RpStatus_ok, "slot_lora_id=1 hot-swap admitted");
    CHECK(rp_admit_slot_hotswap(rp[0], 0, 8, 90470232, ns_resid) == COAX_RpStatus_bad_manifest, "slot 0 protected");

    /* Suite 4: Ch 273 K=3 un-rolled-back survival -> OO-17 executor-settlement.coax! */
    coax_t_EsPolicy pol = { true, 5000, 10000, 50000 };
    coax_t_EsPeriodState pst = { 20800, 1000, 500 };

    /* Before K=3 (at gen 2 and gen 4): survival event is UNVERIFIED -> OO-17 holds escrow */
    coax_t_QoSurvivalRelease ev_g2 = qo_eval_survival_release(qos[0], 42, 10, 2, 0, 3);
    CHECK(!ev_g2.ready && ev_g2.settlement_verdict == 4, "pending K=3 -> UNVERIFIED");
    coax_t_EsPooledLegRequest leg_hold = { 1, 0, ev_g2.settlement_verdict, 2000, 20800, false };
    CHECK(es_admit_pooled_leg(pol, pst, leg_hold) == 1 /* ES_HOLD_OWNER */, "OO-17 holds pending K=3");

    /* Advance 3 un-rolled-back promotions (gen 3, 4, 5) */
    for (int g = 0; g < 3; g++) {
        CHECK(qo_stage_quarantine(v_qos, 2003 + g, 43 + g) == COAX_QoStatus_promoted, "stage next gen");
        CHECK(qo_try_promote(v_qos, qom) == COAX_QoStatus_promoted, "promote next gen");
    }
    CHECK(qos[0].generation == 5, "reached generation 5");

    coax_t_QoSurvivalRelease ev_k3 = qo_eval_survival_release(qos[0], 42, 10, 2, 0, 3);
    coax_t_RpSurvivalEvent rp_k3 = rp_emit_survival_event(rp[0], 10, 42, 2, 5, 3, false);
    CHECK(ev_k3.ready && ev_k3.settlement_verdict == 2 && rp_k3.ready && rp_k3.settlement_verdict == 2,
          "K=3 un-rolled-back emits ES_VERDICT_TRAINING_ACCEPTED");

    coax_t_EsPooledLegRequest leg_honest = { 1 /* ES_LEG_WORKER */, 0, ev_k3.settlement_verdict, 2000, 20800, false };
    CHECK(es_admit_pooled_leg(pol, pst, leg_honest) == 0 /* ES_RELEASE */, "OO-17 releases honest worker after K=3");

    /* Struck Byzantine worker (verdict=6 ES_VERDICT_PA_STRIKE) withheld, while honest validator STILL releases! */
    coax_t_EsPooledLegRequest leg_byz = { 1 /* ES_LEG_WORKER */, 0, 6 /* ES_VERDICT_PA_STRIKE */, 2000, 20800, false };
    coax_t_EsPooledLegRequest leg_val = { 2 /* ES_LEG_VALIDATOR */, 0, 6 /* ES_VERDICT_PA_STRIKE */, 500, 20800, false };
    CHECK(es_admit_pooled_leg(pol, pst, leg_byz) == 2 /* ES_WITHHOLD_FAILED */, "OO-17 withholds struck Byzantine worker");
    CHECK(es_admit_pooled_leg(pol, pst, leg_val) == 0 /* ES_RELEASE */, "OO-17 releases honest validator on strike");

    /* Atomic rollback revokes survival & excludes suspect window */
    CHECK(qo_rollback(v_qos, 2004, 45) == COAX_QoStatus_promoted, "atomic rollback ok");
    coax_t_QoSurvivalRelease ev_rb = qo_eval_survival_release(qos[0], 42, 10, 2, 0, 3);
    CHECK(!ev_rb.ready && ev_rb.settlement_verdict == 3, "rollback emits ES_VERDICT_FAILED");
    coax_t_EsPooledLegRequest leg_rb = { 1, 0, ev_rb.settlement_verdict, 2000, 20800, false };
    CHECK(es_admit_pooled_leg(pol, pst, leg_rb) == 2 /* ES_WITHHOLD_FAILED */, "OO-17 withholds after rollback");
    CHECK(qo_stage_quarantine(v_qos, 2099, 45) == COAX_QoStatus_window_excluded, "excluded window permanently blocked");

    printf("[suite3+4] Ch 274 Gates 1-6 + falsifiers + slot_lora_id=1 hot-swap + K=3 OO-17 settlement: OK\n");
}

/* Suite 5 (#1255 SEC-04): Cryptographic #1216 Ed25519 + ML-DSA-65 Safetensors .psig, VRF proof & Ch 274 receipt */
static void test_suite5_sec04_pq_manifest_vrf_and_quarantine_receipt(void) {
    uint8_t ed_seed[32], ml_seed[32];
    for (int i = 0; i < 32; i++) {
        ed_seed[i] = (uint8_t)(0x31 + i);
        ml_seed[i] = (uint8_t)(0x77 + i * 5);
    }
    uint8_t ed_pk[32] = {0};
    uint8_t *ml_pk = (uint8_t *)calloc(1952, 1);
    uint8_t *ml_sk = (uint8_t *)calloc(4032, 1);
    CHECK(ml_pk != NULL && ml_sk != NULL, "alloc ML-DSA-65 keys");

    coax_v_u8 v_eds = { ed_seed, 32 }, v_mls = { ml_seed, 32 };
    coax_v_u8 v_edp = { ed_pk, 32 }, v_mlp = { ml_pk, 1952 }, v_mlk = { ml_sk, 4032 };
    CHECK(dqs_keygen_hybrid_mldsa65(v_eds, v_mls, v_edp, v_mlp, v_mlk), "hybrid Ed25519+ML-DSA-65 keygen");

    /* Build valid 4-element F32 Safetensors worker adapter in memory */
    const char *hdr = "{\"lora_a\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}";
    size_t hlen = strlen(hdr);
    uint8_t st_raw[8 + 60 + 16];
    memset(st_raw, 0, sizeof(st_raw));
    uint64_t hlen_le = (uint64_t)hlen;
    memcpy(st_raw, &hlen_le, 8);
    memcpy(st_raw + 8, hdr, hlen);
    float w_vals[4] = { 0.8f, 1.6f, -0.8f, 0.4f };
    float p_vals[4] = { 1.0f, 2.0f, -1.0f, 0.5f };
    memcpy(st_raw + 8 + hlen, w_vals, sizeof(w_vals));

    coax_t_TmTensor wt[4], pt[4], at[4];
    memset(wt, 0, sizeof(wt)); memset(pt, 0, sizeof(pt)); memset(at, 0, sizeof(at));
    uint8_t *psig = (uint8_t *)calloc(16384, 1);
    uint8_t root32[32] = {0};
    coax_v_u8 v_st = { st_raw, (int64_t)(8 + hlen + 16) };
    coax_v_t_TmTensor v_wt = { wt, 4 }, v_pt = { pt, 4 }, v_at = { at, 4 };
    coax_v_u8 v_psig_cap = { psig, 16384 }, v_root = { root32, 32 };

    int64_t plen = dqs_sign_safetensors_mldsa65(v_st, v_eds, v_mlp, v_mlk, v_wt, v_psig_cap, v_root);
    CHECK(plen > 512, "dual-sign Safetensors .psig with Ed25519 + ML-DSA-65");

    uint8_t vroot[32] = {0};
    coax_v_u8 v_psig = { psig, plen }, v_vroot = { vroot, 32 };
    CHECK(dqs_verify_safetensors_pq(v_st, v_psig, 2 /* TM_ALG_MLDSA65 */, v_edp, v_mlp, v_pt, v_at, v_vroot) == COAX_TmStatus_ok,
          "verify Safetensors .psig ok");
    CHECK(memcmp(root32, vroot, 32) == 0, "manifest_root matches");

    /* Falsifier 1: 1-bit weight tamper fails closed with tensor_mismatch */
    st_raw[8 + hlen + 2] ^= 0x01;
    CHECK(dqs_verify_safetensors_pq(v_st, v_psig, 2, v_edp, v_mlp, v_pt, v_at, v_vroot) == COAX_TmStatus_tensor_mismatch,
          "tampered Safetensors tensor rejected");
    st_raw[8 + hlen + 2] ^= 0x01;

    /* VRF 4-coordinate micro-batch opening sign & verify */
    uint8_t p_sha[32], vrf_seed[32];
    for (int i = 0; i < 32; i++) { p_sha[i] = (uint8_t)(0xa0 + i); vrf_seed[i] = (uint8_t)(0x50 + i); }
    int64_t idx4[4] = {0};
    coax_v_u8 v_psha = { p_sha, 32 }, v_seed = { vrf_seed, 32 };
    coax_v_s64 v_idx = { idx4, 4 };
    coax_t_DqpVrfDraw dr = dqp_vrf_draw_4(v_psha, v_seed, 10, 4, v_idx);
    CHECK(dr.ok, "VRF draw ok");
    double d4[4];
    for (int k = 0; k < 4; k++) d4[k] = (double)p_vals[idx4[k]] - (double)w_vals[idx4[k]];
    uint8_t vrf_proof[192] = {0};
    coax_v_f64 v_d4 = { d4, 4 };
    coax_v_u8 v_proof = { vrf_proof, 192 };
    CHECK(dqs_sign_vrf_proof(v_root, v_psha, v_seed, 10, 4, v_d4, v_eds, v_proof), "sign VRF proof");
    CHECK(dqs_verify_vrf_proof(v_proof, v_root, v_psha, v_seed, 10, 4, v_d4, 1.0e-5, v_edp) == COAX_DqpStatus_ok,
          "verify VRF proof ok");
    double bad_d4[4] = { d4[0] + 0.05, d4[1], d4[2], d4[3] };
    coax_v_f64 v_bad_d4 = { bad_d4, 4 };
    CHECK(dqs_verify_vrf_proof(v_proof, v_root, v_psha, v_seed, 10, 4, v_bad_d4, 1.0e-5, v_edp) == COAX_DqpStatus_vrf_mismatch,
          "divergent VRF replay rejected");

    /* Ch 274 V2 Quarantine Promotion Receipt sign & verify */
    coax_t_DqpV2PromoteClaim claim;
    memset(&claim, 0, sizeof(claim));
    claim.target_slot = 1;
    claim.min_train_steps = 8;
    claim.max_train_steps = 16;
    claim.issued_at_s = 1765000000;
    claim.expires_at_s = 1765003600;
    claim.gates_mask = 63u;
    claim.kl_nats_x1e6 = 2800;
    claim.top1_agree_x1e6 = 996000;
    claim.mtp_accept_x1e6 = 790000;
    memcpy(&claim.staged_sha256, root32, 32);

    uint8_t ed_sig[64] = {0};
    uint8_t *ml_sig = (uint8_t *)calloc(3309, 1);
    coax_v_u8 v_edsig = { ed_sig, 64 }, v_mlsig = { ml_sig, 3309 };
    CHECK(dqs_sign_v2_promote_receipt(claim, v_eds, v_mlk, v_edsig, v_mlsig), "dual-sign Ch 274 promote receipt");
    CHECK(dqs_verify_v2_promote_receipt(claim, v_edsig, v_mlsig, v_edp, v_mlp, 1, 7, 12, 1765000100, v_root) == COAX_DqpStatus_ok,
          "verify Ch 274 promote receipt ok");
    ml_sig[17] ^= 0x80;
    CHECK(dqs_verify_v2_promote_receipt(claim, v_edsig, v_mlsig, v_edp, v_mlp, 1, 7, 12, 1765000100, v_root) == COAX_DqpStatus_bad_signature,
          "tampered ML-DSA-65 Ch 274 promote receipt rejected");

    free(psig); free(ml_pk); free(ml_sk); free(ml_sig);
    printf("[suite5] SEC-04 #1216 Ed25519+ML-DSA-65 .psig + VRF proof + Ch 274 promote receipt: OK\n");
}

int main(void) {
    test_suite1_byzantine_async_diloco();
    double ns_resid = test_suite2_nullspace_80_sites();
    test_suite3_and_4_quarantine_hotswap_and_k3_settlement(ns_resid);
    test_suite5_sec04_pq_manifest_vrf_and_quarantine_receipt();
    printf("PASS diloco_w5_quarantine_test (%d assertions)\n", g_checks);
    return 0;
}
