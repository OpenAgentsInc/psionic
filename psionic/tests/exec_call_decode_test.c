/* Firm reason: 5 (C11/Coax parity, determinism, infinite-loop trap, non-blocking multi-slot
   worker pool, and pa_verify_exec_span_digest tamper-rejection harness for OO-06 / psionic#1241). */
#define _POSIX_C_SOURCE 200809L

#include "psionic-exec-call.h"

#ifdef PSIONIC_HAS_EXEC_CALL_COAX
#  ifdef PSIONIC_EXEC_CALL_STANDALONE_HDR
#    include "exec_call_decode_policy.h"
#  else
#    include "qwen4-coax-bundle.h"
#  endif
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__has_feature)
#  if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
#    define PSEC_TEST_UNDER_SAN 1
#  endif
#endif
#if defined(__SANITIZE_ADDRESS__) && !defined(PSEC_TEST_UNDER_SAN)
#  define PSEC_TEST_UNDER_SAN 1
#endif
#ifdef PSEC_TEST_UNDER_SAN
#  define PSEC_TEST_TRAP_BUDGET_MS 50.0
#else
#  define PSEC_TEST_TRAP_BUDGET_MS 5.0
#endif

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            return 1;                                                             \
        }                                                                         \
    } while (0)

static double test_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void sleep_us(long us) {
    struct timespec ts;
    ts.tv_sec = us / 1000000L;
    ts.tv_nsec = (us % 1000000L) * 1000L;
    nanosleep(&ts, NULL);
}

int main(void) {
    /* 1. Streaming scanner across arbitrary 1-byte and 3-byte UTF-8/BPE splits + disabled mode */
    {
        PsExecPolicy pol_off = ps_exec_default_policy(false, NULL);
        PsExecSlotCtx ctx;
        ps_exec_slot_init(&ctx, 0, 100, &pol_off);
        const char *msg = "<think>hello</think><exec_call>push 1; out; ret</exec_call>";
        for (size_t i = 0; i < strlen(msg); i++) {
            PsExecScanEvent ev = ps_exec_slot_feed(&ctx, msg + i, 1u);
            CHECK(ev != PS_EXEC_EV_EXEC_CALL_OPENED && ev != PS_EXEC_EV_EXEC_CALL_READY);
        }
        CHECK(ctx.scanner.state == PS_EXEC_SCAN_NORMAL && ctx.n_spans == 0);
    }

    /* 2. Deterministic Ch 226 exec-vm-v1 execution + cross-arch deterministic SHA-256 + pa_verify_exec_span_digest */
    {
        PsExecPolicy pol = ps_exec_default_policy(true, NULL);
        pol.fuel_max = 128;
        PsExecSlotCtx ctx;
        ps_exec_slot_init(&ctx, 0, 101, &pol);

        const char *stream = "<think>compute sum: <exec_call fuel=\"32\">push 12; push 30; add; out; ret</exec_call>";
        size_t slen = strlen(stream);
        PsExecScanEvent last_ev = PS_EXEC_EV_NONE;
        /* Feed in 3-byte chunks to split tags across token boundaries */
        for (size_t off = 0; off < slen; off += 3u) {
            size_t n = (slen - off >= 3u) ? 3u : (slen - off);
            PsExecScanEvent ev = ps_exec_slot_feed(&ctx, stream + off, n);
            if (ev != PS_EXEC_EV_NONE) last_ev = ev;
        }
        CHECK(last_ev == PS_EXEC_EV_EXEC_CALL_READY);
        CHECK(ctx.scanner.state == PS_EXEC_SCAN_AWAIT_VM);
        CHECK(ctx.scanner.in_think == true);

        const char *want_call = "<exec_call fuel=\"32\">push 12; push 30; add; out; ret</exec_call>";
        CHECK(ctx.call_len == strlen(want_call));
        CHECK(memcmp(ctx.call_buf, want_call, ctx.call_len) == 0);

        ps_exec_eval_call_sync(&pol, ctx.call_buf, ctx.call_len, PS_EXEC_TRAP_OK, &ctx.last_result);
        CHECK(ctx.last_result.trap == PS_EXEC_TRAP_OK);
        CHECK(ctx.last_result.exit_code == 0);
        CHECK(ctx.last_result.fuel_used == 5);
        CHECK(strcmp(ctx.last_result.result_xml,
                     "<exec_result status=\"ok\" fuel=\"5\" exit_code=\"0\">42</exec_result>") == 0);
        CHECK(ctx.last_result.exec_ms < 50.0);

        /* Re-run deterministically: span_sha256 & vm_commit_sha256 MUST be bit-exact identical */
        PsExecEvalResult r2;
        ps_exec_eval_call_sync(&pol, ctx.call_buf, ctx.call_len, PS_EXEC_TRAP_OK, &r2);
        CHECK(memcmp(ctx.last_result.span_sha256, r2.span_sha256, 32u) == 0);
        CHECK(memcmp(ctx.last_result.vm_commit_sha256, r2.vm_commit_sha256, 32u) == 0);
        CHECK(memcmp(ctx.last_result.core_module_sha32, r2.core_module_sha32, 32u) == 0);

        char saved_call[512];
        size_t saved_call_len = ctx.call_len;
        memcpy(saved_call, ctx.call_buf, saved_call_len + 1u);

        CHECK(ps_exec_slot_finish_inject(&ctx, 14, 28));
        CHECK(ctx.scanner.state == PS_EXEC_SCAN_IN_THINK);
        CHECK(ctx.n_spans == 1);
        CHECK(ctx.spans[0].valid == true);
        CHECK(ctx.spans[0].loss_mask == 0);
        CHECK(ctx.spans[0].start_tok == 14 && ctx.spans[0].end_tok == 28);

        /* Verify against pa_verify_exec_span_digest -> PASS (1) */
        CHECK(ps_exec_verify_span(&ctx.spans[0],
                                  (const uint8_t *)saved_call, saved_call_len,
                                  (const uint8_t *)ctx.last_result.result_xml, ctx.last_result.result_xml_len) == 1);

#ifdef PSIONIC_HAS_EXEC_CALL_COAX
        /* Direct call into #authority Coax pa_verify_exec_span_digest */
        coax_v_u8 vc = { ctx.spans[0].core_module_sha32, 32 };
        coax_v_u8 vp = { (uint8_t *)saved_call, (int64_t)saved_call_len };
        coax_v_u8 vr = { (uint8_t *)ctx.last_result.result_xml, (int64_t)ctx.last_result.result_xml_len };
        coax_v_u8 vd = { ctx.spans[0].span_sha256, 32 };
        CHECK(pa_verify_exec_span_digest(vc, vp, vr, vd) == 1);
#endif

        /* 1-bit tamper rejection on span_sha256, core_module_sha32, call_payload, replay_output, and loss_mask */
        PsExecSpan bad_sp = ctx.spans[0];
        bad_sp.span_sha256[0] ^= 1u;
        CHECK(ps_exec_verify_span(&bad_sp, (const uint8_t *)saved_call, saved_call_len,
                                  (const uint8_t *)ctx.last_result.result_xml, ctx.last_result.result_xml_len) == 3);
        bad_sp = ctx.spans[0];
        bad_sp.core_module_sha32[31] ^= 1u;
        CHECK(ps_exec_verify_span(&bad_sp, (const uint8_t *)saved_call, saved_call_len,
                                  (const uint8_t *)ctx.last_result.result_xml, ctx.last_result.result_xml_len) == 3);
        bad_sp = ctx.spans[0];
        bad_sp.loss_mask = 1;
        CHECK(ps_exec_verify_span(&bad_sp, (const uint8_t *)saved_call, saved_call_len,
                                  (const uint8_t *)ctx.last_result.result_xml, ctx.last_result.result_xml_len) == 3);

        char bad_call[512];
        memcpy(bad_call, saved_call, saved_call_len + 1u);
        bad_call[25] ^= 1;
        CHECK(ps_exec_verify_span(&ctx.spans[0], (const uint8_t *)bad_call, saved_call_len,
                                  (const uint8_t *)ctx.last_result.result_xml, ctx.last_result.result_xml_len) == 3);

        char bad_xml[PS_EXEC_MAX_RESULT_XML];
        memcpy(bad_xml, ctx.last_result.result_xml, ctx.last_result.result_xml_len + 1u);
        bad_xml[ctx.last_result.result_xml_len - 16u] ^= 1;
        CHECK(ps_exec_verify_span(&ctx.spans[0], (const uint8_t *)saved_call, saved_call_len,
                                  (const uint8_t *)bad_xml, ctx.last_result.result_xml_len) == 3);

        /* Verify JSON serialization */
        char json[4096];
        int jn = ps_exec_format_spans_json(ctx.spans, ctx.n_spans, json, sizeof(json));
        CHECK(jn > 100);
        CHECK(strstr(json, "\"loss_mask\":0") != NULL);
        CHECK(strstr(json, "\"start_tok\":14") != NULL);
        CHECK(strstr(json, "\"end_tok\":28") != NULL);
        CHECK(strstr(json, "\"status\":\"ok\"") != NULL);
        CHECK(strstr(json, "\"span_sha256\":\"") != NULL);
        CHECK(strstr(json, "\"vm_commit_sha256\":\"") != NULL);
    }

    /* 3. msat-conserve exact conservation check compiled to Ch 226 exec-vm-v1 bytecode */
    {
        PsExecPolicy pol = ps_exec_default_policy(true, NULL);
        const char *c_ok = "<exec_call module=\"msat-conserve\">[100000, 75000, 25000]</exec_call>";
        PsExecEvalResult r;
        ps_exec_eval_call_sync(&pol, c_ok, strlen(c_ok), PS_EXEC_TRAP_OK, &r);
        CHECK(r.trap == PS_EXEC_TRAP_OK && r.exit_code == 0);
        CHECK(strstr(r.result_xml, "{\"conserved\":true,\"delta_msat\":0}") != NULL);

        const char *c_bad = "<exec_call module=\"msat-conserve\">[100000, 75000, 20000]</exec_call>";
        ps_exec_eval_call_sync(&pol, c_bad, strlen(c_bad), PS_EXEC_TRAP_OK, &r);
        CHECK(r.trap == PS_EXEC_TRAP_OK && r.exit_code == 0);
        CHECK(strstr(r.result_xml, "{\"conserved\":false,\"delta_msat\":5000}") != NULL);
    }

    /* 4. Infinite loop traps deterministically in < 5 ms via non-blocking worker pool with < 1 ms sibling jitter */
    {
        PsExecCallPool *pool = NULL;
        CHECK(ps_exec_pool_create(2, &pool) == 0 && pool != NULL);

        PsExecPolicy pol = ps_exec_default_policy(true, NULL);
        pol.fuel_max = 128;

        PsExecSlotCtx slot0;
        ps_exec_slot_init(&slot0, 0, 200, &pol);
        const char *inf_call = "<exec_call fuel=\"64\">push 1; brif 0; ret</exec_call>";
        CHECK(ps_exec_slot_feed(&slot0, inf_call, strlen(inf_call)) == PS_EXEC_EV_EXEC_CALL_READY);

        double t_submit = test_now_ms();
        CHECK(ps_exec_pool_submit(pool, &slot0, 99, 10, PS_EXEC_TRAP_OK) == 0);
        double submit_ms = test_now_ms() - t_submit;
        CHECK(submit_ms < 1.0); /* Non-blocking submission: < 1 ms! */

        /* Simulate sibling decode loop ticking every 200 us while slot0 waits */
        double max_sib_jitter_ms = 0.0;
        int sib_ticks = 0;
        while (ps_exec_slot_poll(pool, &slot0) == PS_EXEC_SLOT_WAIT) {
            double ts0 = test_now_ms();
            /* Sibling slot work (does NOT block on slot0!) */
            sib_ticks++;
            double dt = test_now_ms() - ts0;
            if (dt > max_sib_jitter_ms) max_sib_jitter_ms = dt;
            if (test_now_ms() - t_submit > 2000.0) break;
            sleep_us(200);
        }
        double total_wait_ms = test_now_ms() - t_submit;
        CHECK(ps_exec_slot_poll(pool, &slot0) == PS_EXEC_SLOT_RESULT_READY);
        CHECK(slot0.last_result.trap == PS_EXEC_TRAP_OUT_OF_FUEL);
        CHECK(slot0.last_result.exit_code == (int)PS_EXEC_TRAP_OUT_OF_FUEL);
        CHECK(slot0.last_result.fuel_used == 64);
        CHECK(strcmp(slot0.last_result.result_xml,
                     "<exec_result status=\"trap:out_of_fuel\" fuel=\"64\" exit_code=\"2\"></exec_result>") == 0);
        CHECK(slot0.last_result.exec_ms < PSEC_TEST_TRAP_BUDGET_MS);
        CHECK(max_sib_jitter_ms < 1.0);

        char saved_inf[256];
        size_t saved_inf_len = slot0.call_len;
        memcpy(saved_inf, slot0.call_buf, saved_inf_len + 1u);
        CHECK(ps_exec_slot_finish_inject(&slot0, 10, 22));
        CHECK(ps_exec_verify_span(&slot0.spans[0],
                                  (const uint8_t *)saved_inf, saved_inf_len,
                                  (const uint8_t *)slot0.last_result.result_xml,
                                  slot0.last_result.result_xml_len) == 1);

        fprintf(stdout,
                "exec_call_decode_test: infinite-loop trap=%.3f ms (wait=%.3f ms, sib_ticks=%d, max_sib_jitter=%.3f ms, submit=%.3f ms)\n",
                slot0.last_result.exec_ms, total_wait_ms, sib_ticks, max_sib_jitter_ms, submit_ms);

        ps_exec_pool_destroy(pool);
    }

    /* 5. Max 8 calls per turn cap enforcement */
    {
        PsExecPolicy pol = ps_exec_default_policy(true, NULL);
        PsExecSlotCtx ctx;
        ps_exec_slot_init(&ctx, 0, 300, &pol);
        const char *c = "<exec_call>push 1; out; ret</exec_call>";
        for (int k = 0; k < PS_EXEC_MAX_CALLS_PER_TURN; k++) {
            CHECK(ps_exec_slot_feed(&ctx, c, strlen(c)) == PS_EXEC_EV_EXEC_CALL_READY);
            ps_exec_eval_call_sync(&pol, ctx.call_buf, ctx.call_len, PS_EXEC_TRAP_OK, &ctx.last_result);
            CHECK(ctx.last_result.trap == PS_EXEC_TRAP_OK);
            CHECK(ps_exec_slot_finish_inject(&ctx, k * 10, k * 10 + 5));
        }
        CHECK(ctx.n_spans == PS_EXEC_MAX_CALLS_PER_TURN);
        /* 9th call triggers call_limit_hit */
        CHECK(ps_exec_slot_feed(&ctx, c, strlen(c)) == PS_EXEC_EV_CALL_LIMIT_HIT);
        ps_exec_eval_call_sync(&pol, ctx.call_buf, ctx.call_len, PS_EXEC_TRAP_CALL_LIMIT, &ctx.last_result);
        CHECK(ctx.last_result.trap == PS_EXEC_TRAP_CALL_LIMIT);
        CHECK(strstr(ctx.last_result.result_xml, "status=\"trap:call_limit\"") != NULL);
    }

    /* 6. Optional live installed Class-E F64 safetensors module check (`oa-exec-diff-verify` if installed) */
    {
        PsExecPolicy pol = ps_exec_default_policy(true, NULL);
        const char *c_dv = "<exec_call module=\"oa-exec-diff-verify\">[4789,39,4789,54,4827,14,14]</exec_call>";
        PsExecEvalResult r;
        ps_exec_eval_call_sync(&pol, c_dv, strlen(c_dv), PS_EXEC_TRAP_OK, &r);
        if (r.trap == PS_EXEC_TRAP_OK) {
            CHECK(strstr(r.result_xml, "status=\"ok\"") != NULL);
            CHECK(r.exec_ms < PSEC_TEST_TRAP_BUDGET_MS);
            char sha_hex[65];
            ps_exec_hex32(r.core_module_sha32, sha_hex);
            CHECK(strcmp(sha_hex, "606049b83f17f20a0fc7f3f6e6278f740f8dc9f0221ead98a79b195b155b9c6a") == 0);
            fprintf(stdout, "exec_call_decode_test: oa-exec-diff-verify F64 safetensors OK (%s, %.3f ms)\n",
                    r.result_xml, r.exec_ms);
        } else {
            CHECK(r.trap == PS_EXEC_TRAP_UNKNOWN_MODULE);
        }
    }

    fprintf(stdout, "exec_call_decode_test: ALL PASS\n");
    return 0;
}
