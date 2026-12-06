/* Firm reason: 5 (thin C++14 header bridging Coax #authority psionic/lib/tpu/beacon.coax
   and tpu_sha256_hex into psionic/platform/ergo-tpu-serve.cc and tpu_beacon_test.cc;
   holds zero policy logic — all admission, spend-guard math, and NIP-PYLON v1 JCS
   validation execute in Coax). */
#ifndef PSIONIC_TPU_PYLON_BEACON_H
#define PSIONIC_TPU_PYLON_BEACON_H

#include "tpu-coax.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <string>

struct TpuPylonTelemetryCfg {
    uint8_t chip_tag = (uint8_t)COAX_TpuChip_v5e;
    int64_t devices = 1;
    int64_t hosts = 1;
    int64_t tp_ways = 1;
    int64_t ep_ways = 1;
    int64_t max_seq = 20480;
    bool dspark = false;

    std::string provider;
    std::string pylon = "ergo-tpu";
    std::string label = "Psionic Ergo TPU";
    std::string model_digest;
    int64_t generation = 1;
    int64_t since_unix = 0;
    int64_t ttl_secs = 300;
    int64_t total_slots = 1;
    int64_t busy_slots = 0;

    int64_t chip_hourly_cents = 0;
    int64_t budget_cents = 0;
    int64_t elapsed_offset_secs = 0;

    bool has_slope = false;
    int64_t decode_tok_per_s = 0;
    int64_t marginal_itl_us = 0;
    int64_t prefill_queue_toks = 0;
    int64_t prefill_tok_per_s = 0;
};

static inline coax_v_u8 tpu_pylon_u8_view(const std::string &s) {
    coax_v_u8 v;
    v.data = (uint8_t *)(s.empty() ? "" : s.data());
    v.count = (int64_t)s.size();
    return v;
}

static inline const char *tpu_pylon_chip_str(uint8_t chip_tag) {
    switch (chip_tag) {
        case COAX_TpuChip_v5e: return "v5e";
        case COAX_TpuChip_v5p: return "v5p";
        case COAX_TpuChip_v6e: return "v6e";
        case COAX_TpuChip_v7x: return "v7x";
        default: return "unknown";
    }
}

static inline const char *tpu_pylon_spend_state_str(coax_t_TpuSpendState st) {
    switch (st) {
        case COAX_TpuSpendState_ok:      return "ok";
        case COAX_TpuSpendState_drain:   return "drain";
        case COAX_TpuSpendState_stop:    return "stop";
        case COAX_TpuSpendState_invalid: return "invalid";
        default:                         return "invalid";
    }
}

static inline const char *tpu_pylon_beacon_code_str(coax_t_TpuBeaconCode code) {
    switch (code) {
        case COAX_TpuBeaconCode_ok:       return "ok";
        case COAX_TpuBeaconCode_chip:     return "chip";
        case COAX_TpuBeaconCode_topology: return "topology";
        case COAX_TpuBeaconCode_spend:    return "spend";
        case COAX_TpuBeaconCode_identity: return "identity";
        case COAX_TpuBeaconCode_beacon:   return "beacon";
        case COAX_TpuBeaconCode_capacity: return "capacity";
        default:                          return "unknown";
    }
}

static inline int64_t tpu_pylon_chips_for_cfg(const TpuPylonTelemetryCfg &cfg) {
    if (!tpu_chip_known(cfg.chip_tag) || cfg.devices < 1) return 0;
    coax_t_TpuChipSpec spec = tpu_chip_spec((coax_t_TpuChip)cfg.chip_tag);
    if (spec.devices_per_chip < 1 || (cfg.devices % spec.devices_per_chip) != 0) return 0;
    return cfg.devices / spec.devices_per_chip;
}

static inline int64_t tpu_pylon_elapsed_secs(const TpuPylonTelemetryCfg &cfg, int64_t now_unix) {
    int64_t wall = (cfg.since_unix > 0 && now_unix >= cfg.since_unix) ? (now_unix - cfg.since_unix) : 0;
    return wall + cfg.elapsed_offset_secs;
}

static inline coax_t_TpuSpendEval tpu_pylon_eval_spend(const TpuPylonTelemetryCfg &cfg, int64_t now_unix) {
    int64_t chips = tpu_pylon_chips_for_cfg(cfg);
    int64_t elapsed = tpu_pylon_elapsed_secs(cfg, now_unix);
    return tpu_spend_eval_raw(chips, cfg.chip_hourly_cents, elapsed, cfg.budget_cents);
}

static inline bool tpu_pylon_allows_inference(const coax_t_TpuSpendEval &ev) {
    return ev.state == COAX_TpuSpendState_ok || ev.state == COAX_TpuSpendState_drain;
}

static inline bool tpu_pylon_build_beacon(
    const TpuPylonTelemetryCfg &cfg,
    int64_t now_unix,
    std::string &out_content,
    std::string &out_digest_hex,
    std::string &out_http_json,
    coax_t_TpuBeaconResult &out_res
) {
    out_content.clear();
    out_digest_hex.clear();
    out_http_json.clear();
    memset(&out_res, 0, sizeof(out_res));

    uint8_t content_buf[4096];
    coax_v_u8 out_v = { content_buf, (int64_t)sizeof(content_buf) };
    int64_t elapsed = tpu_pylon_elapsed_secs(cfg, now_unix);

    out_res = tpu_beacon_build_slope_raw(
        cfg.chip_tag,
        cfg.devices,
        cfg.hosts,
        cfg.tp_ways,
        cfg.ep_ways,
        cfg.max_seq,
        cfg.dspark,
        tpu_pylon_u8_view(cfg.provider),
        tpu_pylon_u8_view(cfg.pylon),
        tpu_pylon_u8_view(cfg.label),
        tpu_pylon_u8_view(cfg.model_digest),
        cfg.generation,
        cfg.since_unix,
        now_unix,
        cfg.ttl_secs,
        cfg.total_slots,
        cfg.busy_slots,
        cfg.chip_hourly_cents,
        elapsed,
        cfg.budget_cents,
        cfg.has_slope,
        cfg.decode_tok_per_s,
        cfg.marginal_itl_us,
        cfg.prefill_queue_toks,
        cfg.prefill_tok_per_s,
        out_v
    );

    if (out_res.code != COAX_TpuBeaconCode_ok || out_res.written <= 0) {
        char eb[256];
        snprintf(eb, sizeof(eb),
                 "{\"ok\":false,\"error\":{\"code\":\"%s\",\"message\":\"TPU Pylon beacon admission refused\"}}",
                 tpu_pylon_beacon_code_str(out_res.code));
        out_http_json = eb;
        return false;
    }

    uint8_t hex_buf[64];
    coax_v_u8 data_v = { content_buf, out_res.written };
    coax_v_u8 hex_v = { hex_buf, 64 };
    if (!tpu_sha256_hex(data_v, hex_v)) {
        out_http_json = "{\"ok\":false,\"error\":{\"code\":\"digest\",\"message\":\"SHA-256 digest failed\"}}";
        return false;
    }

    out_content.assign((const char *)content_buf, (size_t)out_res.written);
    out_digest_hex.assign((const char *)hex_buf, 64);

    char hdr[512];
    snprintf(hdr, sizeof(hdr),
             "{\"ok\":true,\"kind\":30200,\"digest\":\"%s\",\"chip\":\"%s\",\"chips\":%lld,"
             "\"devices\":%lld,\"hbm_gib\":%lld,\"free_slots\":%lld,\"spend_state\":\"%s\","
             "\"spend_usd_cents\":%lld,\"budget_usd_cents\":%lld,\"beacon\":",
             out_digest_hex.c_str(),
             tpu_pylon_chip_str(cfg.chip_tag),
             (long long)out_res.chips,
             (long long)cfg.devices,
             (long long)out_res.hbm_gib,
             (long long)out_res.free_slots,
             tpu_pylon_spend_state_str(out_res.spend.state),
             (long long)out_res.spend.spent_cents,
             (long long)cfg.budget_cents);
    out_http_json.reserve(strlen(hdr) + out_content.size() + 4);
    out_http_json.append(hdr);
    out_http_json.append(out_content);
    out_http_json.push_back('}');
    return true;
}

#endif /* PSIONIC_TPU_PYLON_BEACON_H */
