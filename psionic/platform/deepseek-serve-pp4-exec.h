/* Firm reason: 5 (modular C++17 Stage 0..3 PP=4 RA-TLS execution, Bearer auth, tenant cache-salt derivation, and ConfigFS-TSM /v1/attestation helpers included by deepseek-serve.cc) */
#ifndef PSIONIC_DEEPSEEK_SERVE_PP4_EXEC_H
#define PSIONIC_DEEPSEEK_SERVE_PP4_EXEC_H

#include "deepseek-pp4-ratls.h"

static inline bool ds_const_time_eq(const std::string &a, const std::string &b) {
    if (a.size() != b.size()) return false;
    uint8_t diff = 0;
    for (size_t i = 0; i < a.size(); i++) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0;
}

static inline bool ds_check_bearer_auth(const std::string &raw_headers, const std::string &expected_token) {
    if (expected_token.empty()) return true;
    char val[512] = {0};
    if (!ds_extract_http_header(raw_headers.c_str(), raw_headers.size(), "Authorization", val, sizeof(val))) {
        return false;
    }
    const char *p = val;
    if (strncasecmp(p, "Bearer ", 7) != 0) return false;
    p += 7;
    while (*p == ' ' || *p == '\t') p++;
    return ds_const_time_eq(std::string(p), expected_token);
}

static inline uint64_t ds_derive_http_tenant_salt(
    const std::string &raw_headers,
    const uint8_t boot_secret[32],
    bool zdr_mode,
    uint64_t fallback_salt
) {
    char salt_hdr[256] = {0};
    if (ds_extract_http_header(raw_headers.c_str(), raw_headers.size(),
                                    "X-Psionic-Cache-Salt", salt_hdr, sizeof(salt_hdr)) &&
        salt_hdr[0] != '\0') {
        DsSha256Ctx ctx;
        uint8_t dig[32];
        static const char dom[] = "oa-ds41-cache-salt-v1|";
        ds_sha256_init(&ctx);
        ds_sha256_update(&ctx, dom, sizeof(dom) - 1u);
        ds_sha256_update(&ctx, boot_secret, 32u);
        ds_sha256_update(&ctx, salt_hdr, strlen(salt_hdr));
        ds_sha256_final(&ctx, dig);
        uint64_t sid = 0;
        memcpy(&sid, dig, sizeof(sid));
        return sid == 0 ? 1ULL : sid;
    }
    /* Under --zdr, requests without X-Psionic-Cache-Salt NEVER read or write prefix snapshots! */
    if (zdr_mode) return 0ULL;
    return (fallback_salt != 0ULL) ? fallback_salt : 1ULL;
}

static inline std::string ds_hex_bytes(const uint8_t *p, size_t n) {
    static const char hx[] = "0123456789abcdef";
    std::string s(n * 2u, '0');
    for (size_t i = 0; i < n; i++) {
        s[i * 2u + 0u] = hx[(p[i] >> 4) & 0xf];
        s[i * 2u + 1u] = hx[p[i] & 0xf];
    }
    return s;
}

static inline std::string ds_base64_bytes(const uint8_t *in, size_t len) {
    static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2u) / 3u) * 4u);
    for (size_t i = 0; i < len; i += 3u) {
        uint32_t v = (uint32_t)in[i] << 16;
        if (i + 1u < len) v |= (uint32_t)in[i + 1u] << 8;
        if (i + 2u < len) v |= (uint32_t)in[i + 2u];
        out.push_back(b64[(v >> 18) & 63u]);
        out.push_back(b64[(v >> 12) & 63u]);
        out.push_back((i + 1u < len) ? b64[(v >> 6) & 63u] : '=');
        out.push_back((i + 2u < len) ? b64[v & 63u] : '=');
    }
    return out;
}

#if defined(__linux__)
static int ds_run_pp4_worker_loop(
    DsEngine *eng,
    DsPpRingNode &ring,
    int max_seq_cfg,
    int max_chunk_cfg,
    int max_slots,
    bool exit_after_ring_test
) {
    const int sidx = ring.stage_idx;
    std::vector<DsSnapshot *> snaps((size_t)max_slots, NULL);
    size_t max_out_wire = ds_engine_pp_max_frame_bytes(eng, max_chunk_cfg);
    if (max_out_wire < 64u) max_out_wire = 64u;

    for (;;) {
        bool ok = ring.connect_and_attest_ring(exit_after_ring_test ? 5000 : 120000);
        if (exit_after_ring_test) {
            ring.close_links();
            return ok ? 0 : 3;
        }
        if (!ok) continue;

        std::vector<uint8_t> pay, rpay;
        pay.reserve(max_out_wire + 256u);
        for (;;) {
            DsPpWireEnvelope env;
            if (!ring.recv_envelope(env, pay)) break;
            int expected_prev = (sidx + 3) % 4;
            if (env.magic != DS_PP_WIRE_MAGIC || env.version != DS_PP_WIRE_VERSION ||
                env.sender_stage != expected_prev) {
                break;
            }

            if (env.opcode == DS_PP_OP_RESET) {
                if (ds_engine_reset(eng) != DS_OK) break;
                if (!ring.send_envelope(DS_PP_OP_RESET, 0, 0, 0, NULL, 0)) break;
            } else if (env.opcode == DS_PP_OP_SAVE_SNAP && pay.size() >= sizeof(int32_t)) {
                int32_t slot = 0;
                memcpy(&slot, pay.data(), sizeof(slot));
                if (slot < 0 || slot >= max_slots) break;
                if (!snaps[(size_t)slot] && ds_snapshot_create(eng, &snaps[(size_t)slot]) != DS_OK) break;
                if (ds_engine_save_snapshot(eng, snaps[(size_t)slot]) != DS_OK) break;
                if (!ring.send_envelope(DS_PP_OP_SAVE_SNAP, 0, slot, 0, &slot, sizeof(slot))) break;
            } else if (env.opcode == DS_PP_OP_RESTORE_SNAP && pay.size() >= sizeof(int32_t)) {
                int32_t slot = 0;
                memcpy(&slot, pay.data(), sizeof(slot));
                if (slot < 0 || slot >= max_slots || !snaps[(size_t)slot]) break;
                if (ds_engine_restore_snapshot(eng, snaps[(size_t)slot]) != DS_OK) break;
                if (!ring.send_envelope(DS_PP_OP_RESTORE_SNAP, 0, slot, 0, &slot, sizeof(slot))) break;
            } else if (env.opcode == DS_PP_OP_COMMIT_SPEC && pay.size() >= 2 * sizeof(int32_t)) {
                int32_t pair[2] = {0, 0};
                memcpy(pair, pay.data(), sizeof(pair));
                if (sidx == 1 || sidx == 2) {
                    if (ds_engine_pp_commit_speculative(eng, NULL, pair[0], pair[1]) != DS_OK) break;
                }
                if (!ring.send_envelope(DS_PP_OP_COMMIT_SPEC, 0, 0, 0, pair, sizeof(pair))) break;
            } else if (env.opcode == DS_PP_OP_ZDR_RELEASE && pay.size() >= 2 * sizeof(int32_t)) {
                int32_t flags[2] = {0, 0}; /* [verify_clean, all_clean_so_far] */
                memcpy(flags, pay.data(), sizeof(flags));
                if (ds_engine_zero_zdr(eng) != DS_OK) flags[1] = 0;
                if (flags[0] != 0 && ds_engine_verify_zdr_clean(eng) != DS_OK) flags[1] = 0;
                if (ds_engine_reset(eng) != DS_OK) flags[1] = 0;
                if (!ring.send_envelope(DS_PP_OP_ZDR_RELEASE, 0, 0, 0, flags, sizeof(flags))) break;
            } else if (env.opcode == DS_PP_OP_FORWARD && pay.size() >= sizeof(DsPpForwardMeta)) {
                DsPpForwardMeta meta;
                memcpy(&meta, pay.data(), sizeof(meta));
                const uint8_t *in_w = pay.data() + sizeof(meta);
                size_t in_w_len = pay.size() - sizeof(meta);

                if (meta.prev_commit_n >= 0 && (sidx == 1 || sidx == 2)) {
                    if (ds_engine_pp_commit_speculative(eng, NULL, meta.prev_commit_n, meta.prev_total_n) != DS_OK) break;
                }

                int exp_words = (int)ds_coax_split_message_words(max_seq_cfg, ring.layer_start);
                size_t exp_bytes = (size_t)meta.n_tokens * (size_t)exp_words * sizeof(uint32_t);
                coax_t_DpStatus wst = dp_wire_check_header(
                    env.magic, env.version, env.sender_stage, sidx - 1,
                    env.cut_layer, ring.layer_start, env.step_pos, max_seq_cfg,
                    meta.n_tokens, max_chunk_cfg, (int64_t)in_w_len, (int64_t)exp_bytes
                );
                if (wst != COAX_DpStatus_ok || env.step_pos != ds_engine_seq_len(eng)) break;

                if (sidx < 3) {
                    size_t out_len = 0;
                    uint8_t *wslot = ring.prepare_forward_wire_slot(max_out_wire);
                    if (ds_engine_pp_forward(eng, ring.model_tag, NULL, meta.n_tokens, meta.is_speculative,
                                             in_w, in_w_len, wslot, max_out_wire, &out_len,
                                             NULL, NULL) != DS_OK) {
                        break;
                    }
                    if (!ring.send_prepared_forward(ring.layer_end, env.step_pos, meta.n_tokens, meta, out_len)) {
                        break;
                    }
                } else {
                    int32_t gids[64] = {0};
                    std::vector<float> llogits(meta.want_logits ? 129280u : 1u, 0.0f);
                    if (ds_engine_pp_forward(eng, ring.model_tag, NULL, meta.n_tokens, meta.is_speculative,
                                             in_w, in_w_len, NULL, 0, NULL, gids,
                                             meta.want_logits ? llogits.data() : NULL) != DS_OK) {
                        break;
                    }
                    DsPpStage3Result res;
                    memset(&res, 0, sizeof(res));
                    if (meta.is_speculative) {
                        int m = 0;
                        while (m < meta.n_tokens - 1 && gids[m] == meta.cur_toks[1 + m]) {
                            res.emitted_ids[m] = gids[m];
                            m++;
                        }
                        res.emitted_ids[m] = gids[m];
                        res.n_emitted = m + 1;
                        res.n_accepted = 1 + m;
                        if (ds_engine_pp_commit_speculative(eng, meta.cur_toks, res.n_accepted, meta.n_tokens) != DS_OK) {
                            break;
                        }
                        if (meta.run_dspark) {
                            int dk = 0;
                            (void)ds_engine_dspark_draft(eng, res.emitted_ids[m], meta.dspark_conf,
                                                         res.next_draft_ids, res.next_draft_conf, &dk);
                            res.next_draft_k = dk;
                        }
                    } else {
                        res.emitted_ids[0] = gids[meta.n_tokens - 1];
                        res.n_emitted = 1;
                        res.n_accepted = meta.n_tokens;
                        if (meta.run_dspark) {
                            int dk = 0;
                            (void)ds_engine_dspark_draft(eng, res.emitted_ids[0], meta.dspark_conf,
                                                         res.next_draft_ids, res.next_draft_conf, &dk);
                            res.next_draft_k = dk;
                        }
                    }
                    res.has_logits = meta.want_logits ? 1u : 0u;
                    size_t lbytes = meta.want_logits ? (129280u * sizeof(float)) : 0u;
                    rpay.resize(sizeof(res) + lbytes);
                    memcpy(rpay.data(), &res, sizeof(res));
                    if (lbytes > 0) memcpy(rpay.data() + sizeof(res), llogits.data(), lbytes);
                    if (!ring.send_envelope(DS_PP_OP_FORWARD, 40, env.step_pos, meta.n_tokens,
                                            rpay.data(), (uint32_t)rpay.size())) {
                        break;
                    }
                }
            } else {
                break;
            }
        }

        /* Fail-closed ZDR sweep on ANY peer disconnect or protocol error! */
        (void)ds_engine_zero_zdr(eng);
        (void)ds_engine_reset(eng);
        for (size_t i = 0; i < snaps.size(); i++) {
            ds_snapshot_free(snaps[i]);
            snaps[i] = NULL;
        }
        ring.close_links();
    }
}

static inline bool ds_pp0_roundtrip_simple(
    DsPpRingNode &ring, uint32_t opcode, const void *in_pay, uint32_t in_len, std::vector<uint8_t> *out_pay
) {
    if (!ring.ring_verified) return false;
    if (!ring.send_envelope(opcode, 0, 0, 0, in_pay, in_len)) {
        ring.close_links();
        return false;
    }
    DsPpWireEnvelope env;
    std::vector<uint8_t> rpay;
    if (!ring.recv_envelope(env, rpay) || env.opcode != opcode || env.sender_stage != 3) {
        ring.close_links();
        return false;
    }
    if (out_pay) *out_pay = std::move(rpay);
    return true;
}

static inline bool ds_pp0_zdr_sweep_all(DsEngine *eng, DsPpRingNode &ring, bool verify_clean, bool *out_all_clean) {
    bool local_ok = (ds_engine_zero_zdr(eng) == DS_OK);
    if (verify_clean && ds_engine_verify_zdr_clean(eng) != DS_OK) local_ok = false;
    if (ds_engine_reset(eng) != DS_OK) local_ok = false;
    ring.pending_remote_spec_n = -1;

    if (!ring.ring_verified) {
        if (out_all_clean) *out_all_clean = false;
        return false;
    }
    int32_t flags[2] = { verify_clean ? 1 : 0, local_ok ? 1 : 0 };
    std::vector<uint8_t> rpay;
    if (!ds_pp0_roundtrip_simple(ring, DS_PP_OP_ZDR_RELEASE, flags, sizeof(flags), &rpay) ||
        rpay.size() < sizeof(flags)) {
        if (out_all_clean) *out_all_clean = false;
        return false;
    }
    memcpy(flags, rpay.data(), sizeof(flags));
    if (out_all_clean) *out_all_clean = (flags[1] != 0);
    return true;
}

static inline bool ds_pp0_flush_pending_spec(DsPpRingNode &ring) {
    if (ring.pending_remote_spec_n < 0) return true;
    int32_t pair[2] = { ring.pending_remote_spec_n, ring.pending_remote_total_n };
    ring.pending_remote_spec_n = -1;
    return ds_pp0_roundtrip_simple(ring, DS_PP_OP_COMMIT_SPEC, pair, sizeof(pair), NULL);
}

static inline bool ds_pp0_forward_chunk(
    DsEngine *eng,
    DsPpRingNode &ring,
    uint64_t req_id,
    const int32_t *toks,
    int n_tok,
    bool is_spec,
    bool want_logits,
    bool run_dspark,
    float dspark_conf,
    std::vector<uint8_t> &wire_buf,
    DsPpStage3Result &out_res,
    float *out_logits_opt
) {
    if (!ring.ring_verified) return false;
    int step_pos = ds_engine_seq_len(eng);
    size_t out_w_len = 0;
    uint8_t *wslot = ring.prepare_forward_wire_slot(wire_buf.size());
    if (ds_engine_pp_forward(eng, ring.model_tag, toks, n_tok, is_spec ? 1 : 0,
                             NULL, 0, wslot, wire_buf.size(), &out_w_len,
                             NULL, NULL) != DS_OK) {
        return false;
    }

    DsPpForwardMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.req_id = req_id;
    meta.n_tokens = n_tok;
    meta.is_speculative = is_spec ? 1 : 0;
    meta.want_logits = want_logits ? 1 : 0;
    meta.run_dspark = run_dspark ? 1 : 0;
    meta.dspark_conf = dspark_conf;
    meta.prev_commit_n = ring.pending_remote_spec_n;
    meta.prev_total_n = ring.pending_remote_total_n;
    if (is_spec) {
        for (int k = 0; k < n_tok && k < DS_MAX_SPEC_TOK; k++) meta.cur_toks[k] = toks[k];
    }
    ring.pending_remote_spec_n = -1;

    static thread_local std::vector<uint8_t> rpay;
    if (!ring.send_prepared_forward(ring.layer_end, step_pos, n_tok, meta, out_w_len)) {
        ring.close_links();
        return false;
    }

    DsPpWireEnvelope renv;
    if (!ring.recv_envelope(renv, rpay) || renv.opcode != DS_PP_OP_FORWARD ||
        renv.sender_stage != 3 || rpay.size() < sizeof(DsPpStage3Result)) {
        ring.close_links();
        return false;
    }
    memcpy(&out_res, rpay.data(), sizeof(out_res));
    if (want_logits && out_logits_opt && out_res.has_logits &&
        rpay.size() >= sizeof(DsPpStage3Result) + 129280u * sizeof(float)) {
        memcpy(out_logits_opt, rpay.data() + sizeof(DsPpStage3Result), 129280u * sizeof(float));
    }

    if (is_spec) {
        if (ds_engine_pp_commit_speculative(eng, toks, out_res.n_accepted, n_tok) != DS_OK) {
            ring.close_links();
            return false;
        }
        ring.pending_remote_spec_n = out_res.n_accepted;
        ring.pending_remote_total_n = n_tok;
    }
    return true;
}

static inline std::string ds_build_attestation_json(
    bool is_pp4,
    bool is_maya,
    bool zdr_mode,
    const std::string &model_id,
    const std::string &merkle_hex,
    const std::string &qzcard_sha_hex,
    DsPpRingNode *ring_opt
) {
    std::string j = "{";
    j += "\"schema\":\"openagents.confidential.attestation.v1\",";
    j += "\"model_id\":\"" + model_id + "\",";
    j += "\"model_family\":\"" + std::string(is_maya ? "deepseek_v41_maya" : "deepseek_v41") + "\",";
    j += "\"quant_profile\":\"" + std::string(is_maya ? "maya_s" : "exact_fp4_fp8") + "\",";
    j += "\"plane\":1,\"at_level\":4,";
    j += "\"zdr\":" + std::string(zdr_mode ? "true" : "false") + ",";
    j += "\"model_merkle_root\":\"" + merkle_hex + "\",";

    if (is_pp4 && ring_opt) {
        j += "\"pp_stages\":4,";
        j += "\"ring_verified\":" + std::string(ring_opt->ring_verified ? "true" : "false") + ",";
        j += "\"cc_mode\":\"" + std::string((ring_opt->ring_verified && ring_opt->stage_records[0].cc_mode_on) ? "on" : "off") + "\",";
        j += "\"cluster_nonce\":\"" + ds_hex_bytes(ring_opt->cluster_nonce, 32u) + "\",";
        j += "\"stages\":[";
        for (int s = 0; s < 4; s++) {
            const DsPpAttestRecord &r = ring_opt->stage_records[s];
            if (s > 0) j += ",";
            char sb[512];
            snprintf(sb, sizeof(sb),
                     "{\"stage_index\":%d,\"layer_start\":%d,\"layer_end\":%d,"
                     "\"cc_mode_on\":%s,\"gpu_cc_ready\":%s,\"zdr\":%s,"
                     "\"attest_kind\":\"%s\",\"quote_bytes\":%u,",
                     (int)r.stage_index, (int)r.layer_start, (int)r.layer_end,
                     r.cc_mode_on ? "true" : "false",
                     r.gpu_cc_ready ? "true" : "false",
                     r.zdr_enabled ? "true" : "false",
                     r.attest_kind == COAX_DpAttestKind_sev_snp ? "sev_snp" : "tdx_dcap_v4",
                     (unsigned)r.quote_len);
            j += sb;
            j += "\"tls_spki_sha256\":\"" + ds_hex_bytes(r.tls_spki_sha256, 32u) + "\",";
            j += "\"quote_sha256\":\"" + ds_hex_bytes(r.quote_sha256, 32u) + "\"";
            size_t qlen_safe = r.quote_len <= sizeof(r.raw_quote) ? (size_t)r.quote_len : 0u;
            if (s == 0 && ring_opt->ring_verified && qlen_safe > 0u) {
                j += ",\"quote_b64\":\"" + ds_base64_bytes(r.raw_quote, qlen_safe) + "\"";
            }
            j += "}";
        }
        j += "]";
    } else {
        bool cc_on = false, rdy = false;
        (void)ds_probe_nvidia_cc_status(false, &cc_on, &rdy);
        uint8_t inb[64] = {0}, qraw[12288] = {0}, qsha[32] = {0}, akind = 0;
        size_t qlen = 0;
        {
            EVP_MD_CTX *mctx = EVP_MD_CTX_new();
            unsigned int olen = 0;
            EVP_DigestInit_ex(mctx, EVP_sha512(), NULL);
            EVP_DigestUpdate(mctx, merkle_hex.data(), merkle_hex.size());
            EVP_DigestUpdate(mctx, qzcard_sha_hex.data(), qzcard_sha_hex.size());
            EVP_DigestFinal_ex(mctx, inb, &olen);
            EVP_MD_CTX_free(mctx);
        }
        bool qok = ds_mint_configfs_tsm_quote(0, inb, &akind, qraw, sizeof(qraw), &qlen);
        if (qok) ds_sha256_evp(qraw, qlen, qsha);
        j += "\"pp_stages\":1,";
        j += "\"cc_mode\":\"" + std::string((cc_on && rdy) ? "on" : "off") + "\",";
        j += "\"gpu_cc_ready\":" + std::string(rdy ? "true" : "false") + ",";
        j += "\"qzcard_sha256\":\"" + qzcard_sha_hex + "\",";
        j += "\"quote_valid\":" + std::string(qok ? "true" : "false") + ",";
        j += "\"quote_bytes\":" + std::to_string((unsigned long long)qlen) + ",";
        j += "\"quote_sha256\":\"" + ds_hex_bytes(qsha, 32u) + "\"";
        if (qok && qlen > 0) {
            j += ",\"quote_b64\":\"" + ds_base64_bytes(qraw, qlen) + "\"";
        }
    }
    j += "}";
    return j;
}
#endif /* __linux__ */

#endif /* PSIONIC_DEEPSEEK_SERVE_PP4_EXEC_H */
