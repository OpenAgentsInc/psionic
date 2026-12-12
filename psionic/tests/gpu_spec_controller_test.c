/* Firm reason: 5 (C11/Coax ABI verification harness for IE-10 batch-adaptive GPU speculation controller, OO-13 Law 4 IR7 witness count, IE-11 zero-VRAM rolling-hash Prompt+Workspace AST N-gram drafter <20us latency, lossless </exec_call> speculative truncation, and XML/JSON/exec scaffolding skip). */
#define _POSIX_C_SOURCE 200809L

#include "gpu_spec_coax.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__has_feature)
#  if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
#    define GS_TEST_UNDER_SAN 1
#  endif
#endif
#if defined(__SANITIZE_ADDRESS__) && !defined(GS_TEST_UNDER_SAN)
#  define GS_TEST_UNDER_SAN 1
#endif

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int test_gpu_spec_controller_cascade(void) {
    coax_t_ScGpuPolicy pol = sc_gpu_default_policy();
    coax_t_ScGpuQuery q;
    memset(&q, 0, sizeof(q));
    q.concurrency       = 1;
    q.forced_mode       = 0; /* auto */
    q.dflash_loaded     = true;
    q.mtp_loaded        = true;
    q.ema_tau_dflash    = 5.2;
    q.ema_accept_mtp    = 0.78;
    q.temperature       = 0.0;
    q.base_decode_ms    = 11.0;
    q.verify_per_tok_ms = 0.65;
    q.dflash_draft_ms   = 1.20;
    q.mtp_draft_ms      = 0.55;

    /* Tier 1: Deterministic <tool_call>/<exec_call> scaffold always wins at C=1 */
    q.scaffold_k = 5;
    q.ngram_k = 4;
    q.ngram_unique = true;
    coax_t_ScGpuDecision d1 = sc_gpu_select(pol, q);
    CHECK(d1.status == COAX_ScStatus_ok);
    CHECK(d1.drafter == COAX_ScGpuDrafter_tool_scaffold);
    CHECK(d1.k == 5);
    CHECK(d1.expected_speedup > 1.5);

    /* Tier 2: Unique Workspace AST N-gram beats neural drafters with 0 draft FLOPs */
    q.scaffold_k = 0;
    coax_t_ScGpuDecision d2 = sc_gpu_select(pol, q);
    CHECK(d2.status == COAX_ScStatus_ok);
    CHECK(d2.drafter == COAX_ScGpuDrafter_ngram_ast);
    CHECK(d2.k == 4);
    CHECK(d2.expected_speedup > 1.2);

    /* Tier 3: DFlash2 B=8 (K=7) at C=1 when tau >= 3.5 */
    q.ngram_k = 0;
    q.ngram_unique = false;
    coax_t_ScGpuDecision d3 = sc_gpu_select(pol, q);
    CHECK(d3.status == COAX_ScStatus_ok);
    CHECK(d3.drafter == COAX_ScGpuDrafter_dflash2);
    CHECK(d3.k == 7);
    CHECK(d3.expected_speedup > 2.0);

    /* Tier 4: Multi-slot MTP at C=2 and C=4 */
    q.concurrency = 2;
    coax_t_ScGpuDecision d4 = sc_gpu_select(pol, q);
    CHECK(d4.status == COAX_ScStatus_ok);
    CHECK(d4.drafter == COAX_ScGpuDrafter_mtp);
    CHECK(d4.k >= 1 && d4.k <= 3);
    CHECK(d4.expected_speedup >= 1.0);

    q.concurrency = 4;
    coax_t_ScGpuDecision d5 = sc_gpu_select(pol, q);
    CHECK(d5.status == COAX_ScStatus_ok);
    CHECK(d5.drafter == COAX_ScGpuDrafter_mtp);
    CHECK(d5.k >= 1 && d5.k <= 3);
    CHECK(d5.expected_speedup >= 1.0);

    /* Tier 5: Hard cutoff at C > c_cutoff (C=6, 8, 16, 32) -> K=0 dense decode! */
    int high_cs[4] = { 6, 8, 16, 32 };
    for (int i = 0; i < 4; i++) {
        q.concurrency = high_cs[i];
        q.scaffold_k = 6;
        q.ngram_k = 6;
        q.ngram_unique = true;
        coax_t_ScGpuDecision dh = sc_gpu_select(pol, q);
        CHECK(dh.status == COAX_ScStatus_ok);
        CHECK(dh.drafter == COAX_ScGpuDrafter_off);
        CHECK(dh.k == 0);
        CHECK(fabs(dh.expected_speedup - 1.0) < 1e-9);
    }

    /* High temperature (T=1.0) with collapsed acceptance -> K=0 (zero negative speedup) */
    q.concurrency = 1;
    q.scaffold_k = 0;
    q.ngram_k = 0;
    q.dflash_loaded = false;
    q.temperature = 1.0;
    q.ema_accept_mtp = 0.25;
    coax_t_ScGpuDecision dt = sc_gpu_select(pol, q);
    CHECK(dt.status == COAX_ScStatus_ok);
    CHECK(dt.drafter == COAX_ScGpuDrafter_off);
    CHECK(dt.k == 0);
    CHECK(fabs(dt.expected_speedup - 1.0) < 1e-9);

    /* Exhaustive >= 1.00x throughput floor invariant across C=1..32, temps, accept rates */
    double temps[3] = { 0.0, 0.7, 1.0 };
    double accs[4]  = { 0.10, 0.30, 0.55, 0.85 };
    for (int c = 1; c <= 32; c++) {
        for (int ti = 0; ti < 3; ti++) {
            for (int ai = 0; ai < 4; ai++) {
                coax_t_ScGpuQuery qs = q;
                qs.concurrency = c;
                qs.dflash_loaded = (c == 1);
                qs.mtp_loaded = true;
                qs.temperature = temps[ti];
                qs.ema_accept_mtp = accs[ai];
                qs.ema_tau_dflash = 1.0 + 6.0 * accs[ai];
                coax_t_ScGpuDecision ds = sc_gpu_select(pol, qs);
                CHECK(ds.status == COAX_ScStatus_ok);
                CHECK(ds.expected_speedup >= 1.0 - 1e-12);
                if (c > pol.c_cutoff) {
                    CHECK(ds.drafter == COAX_ScGpuDrafter_off && ds.k == 0);
                }
            }
        }
    }

    /* Forced modes */
    q.concurrency = 1;
    q.temperature = 0.0;
    q.ema_accept_mtp = 0.80;
    q.dflash_loaded = true;
    q.forced_mode = 4; /* off */
    CHECK(sc_gpu_select(pol, q).drafter == COAX_ScGpuDrafter_off);
    q.forced_mode = 1; /* mtp */
    CHECK(sc_gpu_select(pol, q).drafter == COAX_ScGpuDrafter_mtp);
    q.forced_mode = 2; /* dflash2 */
    CHECK(sc_gpu_select(pol, q).drafter == COAX_ScGpuDrafter_dflash2);
    q.forced_mode = 3; /* ngram */
    q.ngram_k = 5;
    q.ngram_unique = true;
    CHECK(sc_gpu_select(pol, q).drafter == COAX_ScGpuDrafter_ngram_ast);

    return 0;
}

static int test_roofline_and_ir7_witness(void) {
    /* Exact linear fit: T(K=0) = 10.0 ms, T(K=3) = 12.4 ms -> gamma = 0.8 ms/tok */
    coax_t_ScRooflineFit fit = sc_gpu_calibrate_roofline(10.0, 12.4, 3);
    CHECK(fit.status == COAX_ScStatus_ok);
    CHECK(fabs(fit.base_ms - 10.0) < 1e-6);
    CHECK(fabs(fit.gamma_ms - 0.8) < 1e-6);
    CHECK(fit.breakeven_alpha > 0.0 && fit.breakeven_alpha < 1.0);

    /* Reject invalid non-positive timing */
    coax_t_ScRooflineFit bad = sc_gpu_calibrate_roofline(0.0, 12.4, 3);
    CHECK(bad.status != COAX_ScStatus_ok);

    /* OO-13 Law 4 IR7 witness slice count */
    CHECK(sc_gpu_ir7_witness_count(0, 0, false, 0) == 1);
    for (int k = 1; k <= 7; k++) {
        CHECK(sc_gpu_ir7_witness_count(k, k, false, 0) == k + 1);
    }
    CHECK(sc_gpu_ir7_witness_count(5, 7, true, 3) == 3);
    return 0;
}

static int test_ngram_ast_drafter_and_latency(void) {
    enum { CAP = 16384, WS_LEN = 2048, CTX_LEN = 64 };
    uint64_t *keys = (uint64_t *)calloc((size_t)(3 * CAP), sizeof(uint64_t));
    uint32_t *refs = (uint32_t *)calloc((size_t)(3 * CAP), sizeof(uint32_t));
    int32_t  *ws   = (int32_t *)malloc((size_t)WS_LEN * sizeof(int32_t));
    int32_t   ctx[CTX_LEN];
    CHECK(keys && refs && ws);

    /* Synthetic 200-line code-edit corpus with distinct function blocks & AST tokens */
    for (int i = 0; i < WS_LEN; i++) {
        ws[i] = 1000 + (i * 37 + (i / 16) * 997) % 50000;
    }
    /* Plant a known unique 5-gram + 6-token continuation at offset 777 */
    int32_t pat[11] = { 70001, 70002, 70003, 70004, 70005, 80001, 80002, 80003, 80004, 80005, 80006 };
    for (int i = 0; i < 11; i++) ws[777 + i] = pat[i];

    coax_rv_s32 vws = { ws, WS_LEN };
    coax_rv_s32 vempty = { ctx, 0 };
    coax_v_u64  vk = { keys, 3 * CAP };
    coax_v_u32  vr = { refs, 3 * CAP };

    coax_t_Q4NgramStatus ist = q4_ngram_index_span(vws, vempty, 0, WS_LEN, true, vk, vr, CAP);
    CHECK(ist == COAX_Q4NgramStatus_ok);

    for (int i = 0; i < CTX_LEN - 5; i++) ctx[i] = 500 + i;
    for (int i = 0; i < 5; i++) ctx[CTX_LEN - 5 + i] = pat[i];

    int32_t draft[8] = {0};
    coax_rv_s32 vctx = { ctx, CTX_LEN };
    coax_rv_u64 rvk  = { keys, 3 * CAP };
    coax_rv_u32 rvr  = { refs, 3 * CAP };
    coax_v_s32  vout = { draft, 6 };

    coax_t_Q4NgramProposal prop = q4_ngram_propose(vctx, vws, rvk, rvr, CAP, 6, true, vout);
    CHECK(prop.status == COAX_Q4NgramStatus_ok);
    CHECK(prop.count == 6);
    CHECK(prop.matched_n == 5);
    CHECK(prop.unique == true);
    for (int i = 0; i < 6; i++) {
        CHECK(draft[i] == pat[5 + i]);
    }

    /* Latency gate: mean q4_ngram_propose latency MUST be < 20 us (zero VRAM, host overlap) */
    const int iters = 2000;
    double t0 = now_us();
    volatile int64_t sink = 0;
    for (int it = 0; it < iters; it++) {
        coax_t_Q4NgramProposal p = q4_ngram_propose(vctx, vws, rvk, rvr, CAP, 6, true, vout);
        sink += p.count;
    }
    double avg_us = (now_us() - t0) / (double)iters;
    CHECK(sink == (int64_t)iters * 6);
#ifdef GS_TEST_UNDER_SAN
    const double budget_us = 200.0;
#else
    const double budget_us = 20.0;
#endif
    fprintf(stderr, "[gpu_spec_controller_test] q4_ngram_propose avg=%.3f us (budget < %.1f us)\n",
            avg_us, budget_us);
    CHECK(avg_us < budget_us);

    free(ws);
    free(refs);
    free(keys);
    return 0;
}

static int test_exec_truncation_and_scaffold_skip(void) {
    /* Lossless </exec_call> truncation across every close_idx in 0..a-1 */
    for (int a = 1; a <= 7; a++) {
        for (int ci = 0; ci < a; ci++) {
            coax_t_Q4ExecTruncPlan tp = q4_spec_exec_truncate(128, a, true, ci);
            CHECK(tp.status == COAX_Q4NgramStatus_ok);
            CHECK(tp.closed_exec == true);
            CHECK(tp.emit_count == ci + 1);
            CHECK(tp.next_pos == 128 + ci + 1);
            CHECK(tp.rollback_extra == a - ci);
        }
        coax_t_Q4ExecTruncPlan no_c = q4_spec_exec_truncate(128, a, true, -1);
        CHECK(no_c.status == COAX_Q4NgramStatus_ok);
        CHECK(no_c.closed_exec == false);
        CHECK(no_c.emit_count == a + 1);
        CHECK(no_c.rollback_extra == 0);
    }

    /* Deterministic JSON <tool_call> skip */
    const char *tools = "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}}}]";
    const char *acc_json = "<tool_call>\n{\"name\":\"read_f";
    coax_t_JvNode jnodes[256];
    uint8_t out_buf[256];
    coax_string s_acc   = { acc_json, (int64_t)strlen(acc_json) };
    coax_string s_tools = { tools, (int64_t)strlen(tools) };
    coax_v_t_JvNode vjn = { jnodes, 256 };
    coax_v_u8 vout      = { out_buf, 256 };
    int64_t jn = q4_json_tool_skip_plan(s_acc, s_tools, vjn, vout);
    CHECK(jn == 25);
    CHECK(memcmp(out_buf, "ile\",\"arguments\":{\"path\":", 25) == 0);

    /* Deterministic OO-12 <exec_call> XML skip (open attr + close tag) */
    const char *acc_ex = "Let's verify.\n<exec_call";
    coax_string s_ex = { acc_ex, (int64_t)strlen(acc_ex) };
    int64_t en = q4_exec_xml_skip_plan(s_ex, vout);
    CHECK(en == 7);
    CHECK(memcmp(out_buf, " name=\"", 7) == 0);

    const char *acc_ex_close = "<exec_call name=\"msat-conserve\">1+1</exec_ca";
    coax_string s_exc = { acc_ex_close, (int64_t)strlen(acc_ex_close) };
    int64_t enc = q4_exec_xml_skip_plan(s_exc, vout);
    CHECK(enc == 3);
    CHECK(memcmp(out_buf, "ll>", 3) == 0);

    return 0;
}

int main(void) {
    if (test_gpu_spec_controller_cascade() != 0) return 1;
    if (test_roofline_and_ir7_witness() != 0) return 1;
    if (test_ngram_ast_drafter_and_latency() != 0) return 1;
    if (test_exec_truncation_and_scaffold_skip() != 0) return 1;
    printf("gpu_spec_controller_test: ALL PASSED\n");
    return 0;
}
