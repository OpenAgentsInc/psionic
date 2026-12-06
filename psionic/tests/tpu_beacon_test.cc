/* Firm reason: 5 (strict C++14 -Wall -Wextra -Werror ASan/UBSan unit test verifying
   psionic/platform/tpu-pylon-beacon.h against Coax #authority psionic/lib/tpu/beacon.coax,
   psionic/lib/pylon/beacon.coax, and tpu_sha256_hex). */
#define _POSIX_C_SOURCE 200809L

#include "../platform/tpu-pylon-beacon.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

static const char *kTestProvider = "f9308a019258c31049344f85f89d5229b531c845836f99b08601f113bce036f9";
static const char *kTestDigest   = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

static int test_all_chip_families_and_pb_read(void) {
    struct Case {
        uint8_t chip_tag;
        const char *chip_name;
        int64_t devices;
        int64_t hosts;
        int64_t tp;
        int64_t ep;
        int64_t expect_chips;
        int64_t expect_hbm_gib;
        const char *expect_tier;
        int64_t expect_mem_gb;
    };
    const Case cases[4] = {
        { (uint8_t)COAX_TpuChip_v5e, "v5e",   1,  1,  1,   1,   1,    16, "small",  16 },
        { (uint8_t)COAX_TpuChip_v6e, "v6e",   1,  1,  1,   1,   1,    32, "medium", 32 },
        { (uint8_t)COAX_TpuChip_v5p, "v5p", 128, 32, 16, 128, 128, 12160, "xl",    512 },
        { (uint8_t)COAX_TpuChip_v7x, "v7x",   8,  1,  8,   8,   4,   768, "xl",    512 },
    };

    for (int i = 0; i < 4; i++) {
        const Case &c = cases[i];
        TpuPylonTelemetryCfg cfg;
        cfg.chip_tag = c.chip_tag;
        cfg.devices = c.devices;
        cfg.hosts = c.hosts;
        cfg.tp_ways = c.tp;
        cfg.ep_ways = c.ep;
        cfg.max_seq = 20480;
        cfg.dspark = (i >= 2);
        cfg.provider = kTestProvider;
        cfg.pylon = std::string("ergo-") + c.chip_name;
        cfg.label = std::string("Ergo ") + c.chip_name;
        cfg.model_digest = kTestDigest;
        cfg.generation = i + 1;
        cfg.since_unix = 1791380000;
        cfg.ttl_secs = 300;
        cfg.total_slots = 4;
        cfg.busy_slots = 1;
        cfg.chip_hourly_cents = 600;
        cfg.budget_cents = 1500000;
        cfg.elapsed_offset_secs = 0;

        std::string content, digest, http_json;
        coax_t_TpuBeaconResult res;
        bool ok = tpu_pylon_build_beacon(cfg, 1791383600, content, digest, http_json, res);
        CHECK(ok, "tpu_pylon_build_beacon returned false on valid TPU config");
        CHECK(res.code == COAX_TpuBeaconCode_ok, "expected TpuBeaconCode.ok");
        CHECK(res.chips == c.expect_chips, "chip count mismatch");
        CHECK(res.hbm_gib == c.expect_hbm_gib, "hbm_gib mismatch");
        CHECK(res.free_slots == 3, "free_slots mismatch");
        CHECK(digest.size() == 64, "SHA-256 hex digest must be 64 chars");

        /* Cross-check content digest with a fresh SHA-256 pass */
        uint8_t hex2[64];
        coax_v_u8 dv = { (uint8_t *)content.data(), (int64_t)content.size() };
        coax_v_u8 hv = { hex2, 64 };
        CHECK(tpu_sha256_hex(dv, hv), "tpu_sha256_hex failed");
        CHECK(memcmp(hex2, digest.data(), 64) == 0, "digest mismatch");

        /* Verify exact tier and memory_gb substrings in emitted JCS JSON */
        char cls_sub[128];
        snprintf(cls_sub, sizeof(cls_sub), "\"family\":\"tpu\",\"memory_gb\":%lld,\"tier\":\"%s\"",
                 (long long)c.expect_mem_gb, c.expect_tier);
        CHECK(content.find(cls_sub) != std::string::npos, "missing expected hardware class in beacon");
        CHECK(http_json.find("\"kind\":30200") != std::string::npos, "missing kind:30200 in HTTP wrapper");
        CHECK(http_json.find(digest) != std::string::npos, "missing digest in HTTP wrapper");

        /* Independently re-validate emitted beacon through #authority pb_read with the REAL SHA-256 x digest */
        char tags[512];
        snprintf(tags, sizeof(tags),
                 "[[\"d\",\"%s\"],[\"t\",\"oa:pylon-beacon:v1\"],[\"x\",\"%s\"],[\"expiration\",\"%lld\"]]",
                 cfg.pylon.c_str(), digest.c_str(), (long long)(1791383600 + cfg.ttl_secs));
        coax_string s_prov = { cfg.provider.data(), (int64_t)cfg.provider.size() };
        coax_string s_tags = { tags, (int64_t)strlen(tags) };
        coax_string s_body = { content.data(), (int64_t)content.size() };
        coax_string s_dig  = { digest.data(), (int64_t)digest.size() };
        coax_t_PbRead rd = pb_read(30200, s_prov, s_tags, s_body, s_dig);
        CHECK(rd.code == COAX_PbCode_ok, "pb_read refused emitted TPU beacon");
        CHECK(rd.free == 3 && rd.total == 4, "pb_read slots mismatch");
        CHECK(rd.memory_gb == c.expect_mem_gb, "pb_read memory_gb mismatch");
        CHECK(rd.status == COAX_PbStatus_online, "pb_read status mismatch");
        CHECK(!rd.spend_blocked && !rd.has_decode_tok_per_s, "v1 baseline should omit slope fields");

        /* Also verify IR5 optional JCS slope & queue telemetry round-trip via pb_read */
        TpuPylonTelemetryCfg scfg = cfg;
        scfg.has_slope = true;
        scfg.decode_tok_per_s = 190;
        scfg.marginal_itl_us = 5271;
        scfg.prefill_queue_toks = 1024;
        scfg.prefill_tok_per_s = 64000;
        std::string sc, sd, sh;
        coax_t_TpuBeaconResult sres;
        CHECK(tpu_pylon_build_beacon(scfg, 1791383600, sc, sd, sh, sres), "slope TPU beacon build failed");
        char stags[512];
        snprintf(stags, sizeof(stags),
                 "[[\"d\",\"%s\"],[\"t\",\"oa:pylon-beacon:v1\"],[\"x\",\"%s\"],[\"expiration\",\"%lld\"]]",
                 scfg.pylon.c_str(), sd.c_str(), (long long)(1791383600 + scfg.ttl_secs));
        coax_string ss_tags = { stags, (int64_t)strlen(stags) };
        coax_string ss_body = { sc.data(), (int64_t)sc.size() };
        coax_string ss_dig  = { sd.data(), (int64_t)sd.size() };
        coax_t_PbRead srd = pb_read(30200, s_prov, ss_tags, ss_body, ss_dig);
        CHECK(srd.code == COAX_PbCode_ok && !srd.spend_blocked, "slope pb_read failed");
        CHECK(srd.has_decode_tok_per_s && srd.decode_tok_per_s == 190, "decode_tok_per_s mismatch");
        CHECK(srd.has_marginal_itl_us && srd.marginal_itl_us == 5271, "marginal_itl_us mismatch");
        CHECK(srd.has_prefill_queue_toks && srd.prefill_queue_toks == 1024, "prefill_queue_toks mismatch");
        CHECK(srd.has_prefill_tok_per_s && srd.prefill_tok_per_s == 64000, "prefill_tok_per_s mismatch");
    }
    return 0;
}

static int test_spend_guard_lifecycle_and_refusals(void) {
    TpuPylonTelemetryCfg cfg;
    cfg.chip_tag = (uint8_t)COAX_TpuChip_v7x;
    cfg.devices = 8; /* 4 chips */
    cfg.hosts = 1;
    cfg.tp_ways = 8;
    cfg.ep_ways = 8;
    cfg.max_seq = 20480;
    cfg.dspark = true;
    cfg.provider = kTestProvider;
    cfg.pylon = "ergo-v7x-4";
    cfg.label = "Ironwood v7x-4";
    cfg.model_digest = kTestDigest;
    cfg.generation = 1;
    cfg.since_unix = 1791400000;
    cfg.ttl_secs = 300;
    cfg.total_slots = 4;
    cfg.busy_slots = 0;
    cfg.chip_hourly_cents = 600; /* $24/hr for 4 chips */
    cfg.budget_cents = 10000;    /* $100 cap */

    /* 1. 3 hours = $72 (72%) -> ok, inference allowed, 4 free slots */
    {
        coax_t_TpuSpendEval ev = tpu_pylon_eval_spend(cfg, cfg.since_unix + 3 * 3600);
        CHECK(ev.state == COAX_TpuSpendState_ok && ev.spent_cents == 7200, "expected ok at 72%");
        CHECK(tpu_pylon_allows_inference(ev), "inference should be allowed in ok state");
        std::string content, digest, http_json;
        coax_t_TpuBeaconResult res;
        CHECK(tpu_pylon_build_beacon(cfg, cfg.since_unix + 3 * 3600, content, digest, http_json, res), "build ok");
        CHECK(res.status == COAX_PbStatus_online && res.free_slots == 4, "expected online + 4 free slots");
    }

    /* 2. 3h 40m = $88 (88% >= 85%) -> drain, inference still finishes in-flight, 0 free slots, status=draining */
    {
        int64_t t_drain = cfg.since_unix + 3 * 3600 + 40 * 60;
        coax_t_TpuSpendEval ev = tpu_pylon_eval_spend(cfg, t_drain);
        CHECK(ev.state == COAX_TpuSpendState_drain && ev.spent_cents == 8800, "expected drain at 88%");
        CHECK(tpu_pylon_allows_inference(ev), "drain allows finishing in-flight requests");
        std::string content, digest, http_json;
        coax_t_TpuBeaconResult res;
        CHECK(tpu_pylon_build_beacon(cfg, t_drain, content, digest, http_json, res), "build drain");
        CHECK(res.status == COAX_PbStatus_draining && res.free_slots == 0, "expected draining + 0 free slots");
        CHECK(content.find("\"spend_state\":\"drain\"") != std::string::npos, "missing drain spend_state");
    }

    /* 3. 4h 10m = $100 (100%) -> stop, inference REFUSED (HTTP 503), status=offline, 0 free slots */
    {
        int64_t t_stop = cfg.since_unix + 4 * 3600 + 10 * 60;
        coax_t_TpuSpendEval ev = tpu_pylon_eval_spend(cfg, t_stop);
        CHECK(ev.state == COAX_TpuSpendState_stop && ev.spent_cents == 10000, "expected stop at 100%");
        CHECK(!tpu_pylon_allows_inference(ev), "stop MUST block inference");
        std::string content, digest, http_json;
        coax_t_TpuBeaconResult res;
        CHECK(tpu_pylon_build_beacon(cfg, t_stop, content, digest, http_json, res), "build stop");
        CHECK(res.status == COAX_PbStatus_offline && res.free_slots == 0, "expected offline + 0 free slots");
        CHECK(content.find("\"spend_state\":\"stop\"") != std::string::npos, "missing stop spend_state");
    }

    /* 4. Refusal checks: unconfigured provider, bad digest, negative budget */
    {
        std::string content, digest, http_json;
        coax_t_TpuBeaconResult res;

        TpuPylonTelemetryCfg bad = cfg;
        bad.provider = "";
        CHECK(!tpu_pylon_build_beacon(bad, cfg.since_unix + 60, content, digest, http_json, res), "empty provider refused");
        CHECK(res.code == COAX_TpuBeaconCode_identity, "expected identity error");
        CHECK(http_json.find("\"ok\":false") != std::string::npos, "expected error json");

        bad = cfg;
        bad.model_digest = "not-a-sha256";
        CHECK(!tpu_pylon_build_beacon(bad, cfg.since_unix + 60, content, digest, http_json, res), "bad digest refused");
        CHECK(res.code == COAX_TpuBeaconCode_identity, "expected identity error for digest");

        bad = cfg;
        bad.budget_cents = -1;
        CHECK(!tpu_pylon_build_beacon(bad, cfg.since_unix + 60, content, digest, http_json, res), "negative budget refused");
        CHECK(res.code == COAX_TpuBeaconCode_spend, "expected spend error");
        CHECK(!tpu_pylon_allows_inference(tpu_pylon_eval_spend(bad, cfg.since_unix + 60)), "invalid spend blocks inference");
    }

    return 0;
}

int main(void) {
    if (test_all_chip_families_and_pb_read() != 0) return 1;
    if (test_spend_guard_lifecycle_and_refusals() != 0) return 1;
    fprintf(stderr, "[tpu-beacon-test] ALL TPU PYLON BEACON & SPEND-GUARD TESTS PASSED (ASan/UBSan clean)\n");
    return 0;
}
