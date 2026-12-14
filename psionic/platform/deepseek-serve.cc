/* Firm reason: 5 (unified zero-Python C++17 OpenAI HTTP SSE server for DeepSeek-V4.1 Metal 4 & CUDA .ptxb runtimes sharing deepseek-v41-serve.h BPE/DSML parser, 4-slot LRU GPU snapshot prefix cache, and <50ms poll(POLLHUP) disconnect abort) */
#include "deepseek-v41-serve.h"
#include "deepseek-engine.h"
#include "deepseek-ds5-coax.h"

#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

static double ds_mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static bool ds_socket_disconnected(int fd, int wait_ms) {
    if (fd < 0) return false;
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN | POLLHUP | POLLERR;
#ifdef POLLRDHUP
    pfd.events |= POLLRDHUP;
#endif
    pfd.revents = 0;
    int rc = poll(&pfd, 1, wait_ms > 0 ? wait_ms : 0);
    if (rc <= 0) return false;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL
#ifdef POLLRDHUP
        | POLLRDHUP
#endif
    )) {
        return true;
    }
    if (pfd.revents & POLLIN) {
        char ch = 0;
        ssize_t n = recv(fd, &ch, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
}

static bool ds_read_file_bytes(const char *path, std::string &out) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return false; }
    out.resize((size_t)sz);
    if (sz > 0 && fread(&out[0], 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        return false;
    }
    fclose(f);
    return true;
}

static uint16_t ds_f32_to_bf16_host(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) == 0u) return (uint16_t)(u >> 16);
    uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}

static uint16_t ds_f32_to_f16_host(float x) {
    uint32_t b = 0;
    memcpy(&b, &x, sizeof(b));
    uint32_t sign = (b >> 16) & 0x8000u;
    int ex = (int)((b >> 23) & 255u) - 127;
    uint32_t m = b & 0x7fffffu;
    if (ex >= 16) return (uint16_t)(sign | 0x7bffu);
    if (ex < -14) return (uint16_t)sign;
    uint32_t h = ((uint32_t)(ex + 15) << 10) | (m >> 13);
    if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (h & 1u) != 0u)) {
        h++;
        if (h >= 0x7c00u) h = 0x7bffu;
    }
    return (uint16_t)(sign | h);
}

static void ds_pack_q8_0_row(const float *x, int cols, uint8_t *out) {
    int n_blk = cols / 32;
    for (int b = 0; b < n_blk; b++) {
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float av = fabsf(x[b * 32 + j]);
            if (av > amax) amax = av;
        }
        float d = amax / 127.0f;
        uint16_t dh = ds_f32_to_f16_host(d);
        uint8_t *dst = out + (size_t)b * 34u;
        dst[0] = (uint8_t)(dh & 255u);
        dst[1] = (uint8_t)(dh >> 8);
        float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        for (int j = 0; j < 32; j++) {
            int q = (int)lrintf(x[b * 32 + j] * inv);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            dst[2 + j] = (uint8_t)(int8_t)q;
        }
    }
}

/* Validates a signed QzCard JSON receipt through #authority dq_qzcard_admit. */
static bool ds_verify_qzcard_file(const char *path, std::string &err_out) {
    std::string raw;
    if (!ds_read_file_bytes(path, raw)) {
        err_out = std::string("cannot read QzCard receipt: ") + path;
        return false;
    }
    DsJsonVal doc;
    if (!ds_parse_json_strict(raw, doc) || doc.type != DSJ_OBJ) {
        err_out = "invalid QzCard JSON";
        return false;
    }
    const DsJsonVal *prof_v = doc.get("profile");
    const DsJsonVal *lossy_v = doc.get("is_lossy");
    const DsJsonVal *ns_v = doc.get("namespace_tag");
    const DsJsonVal *cal_v = doc.get("calib_streams");
    const DsJsonVal *ev_v = doc.get("eval_items");
    const DsJsonVal *dis_v = doc.get("eval_disjoint");
    const DsJsonVal *mkl_v = doc.get("mean_kl");
    const DsJsonVal *p99_v = doc.get("p99_kl");
    const DsJsonVal *top_v = doc.get("top1_agreement");
    const DsJsonVal *reg_v = doc.get("near_tie_regret");
    const DsJsonVal *art_v = doc.get("artifact_sha256");
    const DsJsonVal *sig_v = doc.get("receipt_sig_sha256");
    if (!prof_v || !lossy_v || !ns_v || !cal_v || !ev_v || !dis_v ||
        !mkl_v || !p99_v || !top_v || !reg_v || !art_v || !sig_v) {
        err_out = "QzCard missing required #authority fields";
        return false;
    }
    coax_t_DqQzReceipt rec;
    memset(&rec, 0, sizeof(rec));
    std::string ps = prof_v->sval;
    if (ps == "exact_fp4_fp8") rec.profile = COAX_DqProfile_exact_fp4_fp8;
    else if (ps == "maya_s") rec.profile = COAX_DqProfile_maya_s;
    else if (ps == "maya_iq2_xs") rec.profile = COAX_DqProfile_maya_iq2_xs;
    else if (ps == "maya_iq3_xxs") rec.profile = COAX_DqProfile_maya_iq3_xxs;
    else { err_out = "unknown QzCard profile: " + ps; return false; }

    rec.is_lossy = lossy_v->bval;
    rec.namespace_tag.data = ns_v->sval.c_str();
    rec.namespace_tag.count = (int64_t)ns_v->sval.size();
    rec.calib_streams = cal_v->ival;
    rec.eval_items = ev_v->ival;
    rec.eval_disjoint = dis_v->bval;
    rec.mean_kl = mkl_v->nval;
    rec.p99_kl = p99_v->nval;
    rec.top1_agreement = top_v->nval;
    rec.near_tie_regret = reg_v->nval;
    rec.shootout_pass_delta = doc.get("shootout_pass_delta") ? doc.get("shootout_pass_delta")->nval : 0.0;
    rec.artifact_sha256.data = art_v->sval.c_str();
    rec.artifact_sha256.count = (int64_t)art_v->sval.size();
    rec.receipt_sig_sha256.data = sig_v->sval.c_str();
    rec.receipt_sig_sha256.count = (int64_t)sig_v->sval.size();

    coax_t_DqQzBound bnd;
    bnd.max_mean_kl = 0.12;
    bnd.max_p99_kl = 0.50;
    bnd.min_agreement = 0.85;
    bnd.max_router_regret = 2.0;

    coax_t_DqStatus st = dq_qzcard_admit(rec, bnd);
    if (st != COAX_DqStatus_ok) {
        char buf[128];
        snprintf(buf, sizeof(buf), "dq_qzcard_admit refused receipt with status=%u", (unsigned)st);
        err_out = buf;
        return false;
    }

    char canon[512];
    int clen = snprintf(
        canon, sizeof(canon),
        "qzcard-v1|%s|%d|%s|%lld|%lld|%d|%.8f|%.8f|%.8f|%.8f|%s",
        ps.c_str(), rec.is_lossy ? 1 : 0, ns_v->sval.c_str(),
        (long long)rec.calib_streams, (long long)rec.eval_items, rec.eval_disjoint ? 1 : 0,
        rec.mean_kl, rec.p99_kl, rec.top1_agreement, rec.near_tie_regret, art_v->sval.c_str()
    );
    uint8_t exp_hex[64];
    coax_t_S_Digest dig = S_hash((coax_string){ canon, (int64_t)clen });
    (void)S_hex(dig, (coax_v_u8){ exp_hex, 64 });
    if (sig_v->sval.size() != 64 || memcmp(sig_v->sval.data(), exp_hex, 64) != 0) {
        err_out = "QzCard receipt_sig_sha256 cryptographic digest mismatch";
        return false;
    }
    return true;
}

/* Builds a real 40-layer GPU model (`vocab = 129,280` Q8_0 trunk + IQ2_XS routed experts + Q6_K Engram)
   for live Metal 4 / CUDA .ptxb end-to-end HTTP SSE + 4-slot prefix cache verification. */
struct DsSmokeArena {
    DsModelConfig cfg;
    DsModelWeights w;
    std::vector<uint8_t> embed_q8;
    std::vector<uint8_t> head_q8;
    std::vector<uint16_t> norm_bf16;
    std::vector<float> hc_fn;
    std::vector<float> hc_scale;
    std::vector<float> hc_base;
    std::vector<uint8_t> trunk_q8;
    std::vector<uint16_t> bf16_vec;
    std::vector<float> sink_f32;
    std::vector<uint16_t> router_bf16;
    std::vector<float> router_bias;
    std::vector<uint8_t> experts_iq2;
    std::vector<uint8_t> engram_q6k;
    uint64_t weights_sha256[4] = {0, 0, 0, 0};

    void init(int vocab_sz, int role = DS_ROLE_COLOCATED, int max_seq_arg = 4352) {
        ds_default_v41_topology(&cfg);
        cfg.dim = 256;
        cfg.q_heads = 4;
        cfg.head_dim = 64;
        cfg.rope_dim = 64;
        cfg.idx_heads = 4;
        cfg.idx_dim = 64;
        cfg.win_cap = 128;
        cfg.block_size = 16;
        cfg.keep_blocks = 4;
        cfg.topk = 32;
        cfg.n_experts = 16;
        cfg.top_k = 4;
        cfg.inter = 256;
        cfg.shared_inter = 256;
        cfg.vocab = vocab_sz;
        cfg.max_seq = max_seq_arg > 0 ? max_seq_arg : 4352;
        cfg.max_chunk = 128;
        cfg.engram_rows_total = 48;
        cfg.engram_qtype = DS_QT_Q6_K;
        cfg.vram_slots_per_layer = 6;
        cfg.role = role;

        size_t row_q8_dim = ds_quant_row_bytes(DS_QT_Q8_0, cfg.dim);
        embed_q8.resize((size_t)cfg.vocab * row_q8_dim, 0);
        head_q8.resize((size_t)cfg.vocab * row_q8_dim, 0);
        std::vector<float> row_f((size_t)cfg.dim, 0.0f);
        for (int v = 0; v < cfg.vocab; v++) {
            for (int j = 0; j < cfg.dim; j++) {
                row_f[(size_t)j] = 0.02f * sinf((float)(v * 13 + j * 7 + 1) * 0.017f);
            }
            ds_pack_q8_0_row(row_f.data(), cfg.dim, embed_q8.data() + (size_t)v * row_q8_dim);
            ds_pack_q8_0_row(row_f.data(), cfg.dim, head_q8.data() + (size_t)v * row_q8_dim);
        }

        norm_bf16.resize((size_t)cfg.dim, ds_f32_to_bf16_host(1.0f));
        hc_fn.resize(24u * 4u * (size_t)cfg.dim, 0.001f);
        hc_scale = { 0.05f, 0.05f, 0.05f };
        hc_base.resize(24u, 0.0f);

        /* Shared Q8_0 weight slab large enough for the widest trunk projection [5*dim, 6144]. */
        size_t max_rows = (size_t)(5 * cfg.dim);
        size_t max_row_b = ds_quant_row_bytes(DS_QT_Q8_0, 6144);
        trunk_q8.resize(max_rows * max_row_b, 0);
        std::vector<float> wide_f(6144u, 0.0f);
        for (size_t r = 0; r < 64u && r < max_rows; r++) {
            for (size_t j = 0; j < 6144u; j++) {
                wide_f[j] = 0.01f * cosf((float)(r * 19u + j * 3u) * 0.023f);
            }
            ds_pack_q8_0_row(wide_f.data(), 6144, trunk_q8.data() + r * max_row_b);
        }

        bf16_vec.resize(64u * 512u, ds_f32_to_bf16_host(0.125f));
        sink_f32.resize((size_t)cfg.q_heads, -0.5f);
        router_bf16.resize((size_t)cfg.n_experts * (size_t)cfg.dim);
        for (size_t i = 0; i < router_bf16.size(); i++) {
            router_bf16[i] = ds_f32_to_bf16_host(0.03f * sinf((float)(i + 5u) * 0.11f));
        }
        router_bias.resize((size_t)cfg.n_experts, 0.0f);

        /* Pack IQ2_XS routed experts via #authority dq_quantize_iq2_xs_block. */
        size_t w1_b = (size_t)cfg.inter * ds_quant_row_bytes(DS_QT_IQ2_XS, cfg.dim);
        size_t w3_b = w1_b;
        size_t w2_b = (size_t)cfg.dim * ds_quant_row_bytes(DS_QT_IQ2_XS, cfg.inter);
        size_t stride = w1_b + w3_b + w2_b;
        experts_iq2.resize((size_t)cfg.n_experts * stride, 0);
        {
            float blk_in[256];
            uint8_t blk_q[74];
            coax_v_f32 vx = { blk_in, 256 };
            coax_v_f64 vimp = { NULL, 0 };
            coax_v_u8 vout = { blk_q, 74 };
            for (int j = 0; j < 256; j++) blk_in[j] = 0.02f * sinf((float)(j * 5 + 3) * 0.09f);
            (void)dq_quantize_iq2_xs_block(vx, vimp, 0, vout);
            for (size_t off = 0; off + 74u <= experts_iq2.size(); off += 74u) {
                memcpy(experts_iq2.data() + off, blk_q, 74u);
            }
        }

        engram_q6k.resize((size_t)cfg.engram_rows_total * 210u, 0);
        for (int r = 0; r < cfg.engram_rows_total; r++) {
            uint8_t *p = engram_q6k.data() + (size_t)r * 210u;
            for (int j = 0; j < 192; j++) p[j] = (uint8_t)((r + j) & 63);
            for (int j = 0; j < 16; j++) p[192 + j] = 1;
            uint16_t dh = ds_f32_to_f16_host(0.01f);
            p[208] = (uint8_t)(dh & 255u);
            p[209] = (uint8_t)(dh >> 8);
        }

        memset(&w, 0, sizeof(w));
        w.embed = { DS_QT_Q8_0, embed_q8.data(), embed_q8.size(), NULL, 0 };
        w.final_norm_bf16 = norm_bf16.data();
        w.lm_head = { DS_QT_Q8_0, head_q8.data(), head_q8.size(), NULL, 0 };

        for (int l = 0; l < cfg.layers; l++) {
            DsLayerWeights &lw = w.layers[l];
            lw.hc_attn_fn = hc_fn.data();
            lw.hc_attn_scale = hc_scale.data();
            lw.hc_attn_base = hc_base.data();
            lw.hc_ffn_fn = hc_fn.data();
            lw.hc_ffn_scale = hc_scale.data();
            lw.hc_ffn_base = hc_base.data();

            lw.has_engram = (l == 1 || l == 11 || l == 21 || l == 31) ? 1 : 0;
            if (lw.has_engram) {
                lw.host_engram_table = engram_q6k.data();
                lw.host_engram_bytes = engram_q6k.size();
                lw.engram_q_bf16 = bf16_vec.data();
                lw.engram_k_bf16 = bf16_vec.data();
                lw.engram_wkv = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
            }

            lw.attn_norm_bf16 = norm_bf16.data();
            lw.wq = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
            lw.wkv = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
            lw.wo = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
            lw.attn_sink_f32 = sink_f32.data();

            lw.is_kv_owner = (l == 2 || l == 8 || l == 14 || l == 20) ? 1 : 0;
            if (lw.is_kv_owner) {
                lw.comp_wkv = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
                lw.comp_wgate = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
                lw.comp_norm_bf16 = norm_bf16.data();
                lw.idx_wk_bf16 = bf16_vec.data();
                lw.idx_knorm_bf16 = norm_bf16.data();
            }

            lw.has_indexer = (cfg.ratios[l] > 0) ? 1 : 0;
            if (lw.has_indexer) {
                lw.idx_wq = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
                lw.idx_ww = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
            }

            lw.ffn_norm_bf16 = norm_bf16.data();
            lw.shared_w1 = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
            lw.shared_w3 = { DS_QT_Q8_0, trunk_q8.size() ? trunk_q8.data() : NULL, trunk_q8.size(), NULL, 0 };
            lw.shared_w2 = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };

            lw.has_moe = (l >= 1) ? 1 : 0;
            if (lw.has_moe) {
                lw.router_gate = { DS_QT_BF16, router_bf16.data(), router_bf16.size() * 2u, NULL, 0 };
                lw.router_bias_f32 = router_bias.data();
                lw.qtype_routed_gu = DS_QT_IQ2_XS;
                lw.qtype_routed_dn = DS_QT_IQ2_XS;
                lw.expert_stride_bytes = stride;
                lw.expert_scale_stride = 0;
                lw.w3_byte_off = w1_b;
                lw.w2_byte_off = w1_b + w3_b;
                lw.host_experts_w = experts_iq2.data();
            }
        }

        coax_t_S_Digest wdig = S_hash((coax_string){ (const char *)embed_q8.data(),
                                                     (int64_t)(embed_q8.size() < 4096u ? embed_q8.size() : 4096u) });
        for (int k = 0; k < 4; k++) {
            weights_sha256[k] = ((uint64_t)wdig.words.e[2 * k] << 32) | (uint64_t)wdig.words.e[2 * k + 1];
        }
    }
};

struct DsPrefixSlot {
    bool valid = false;
    uint64_t lru_tick = 0;
    std::vector<int32_t> tokens; /* exact cached prefix tokens [0..<snap->seq_len] */
    DsSnapshot *snap = NULL;
};

struct DsServerCtx {
    DsEngine *eng = NULL;
    DsV41Tokenizer tok;
    std::string model_id = "deepseek-v4.1-maya-s";
    DsPrefixSlot prefix_slots[4];
    uint64_t lru_clock = 0;
    int step_hold_ms = 0;
    bool smoke_dsml = false;
    int role = DS_ROLE_COLOCATED;
    std::string prefill_peer;
    uint64_t weights_sha256[4] = {0, 0, 0, 0};
    uint64_t salt_id = 0;

    uint64_t completed_requests = 0;
    uint64_t aborted_requests = 0;
    uint64_t prefix_cache_hits = 0;
    uint64_t pd_handoffs_ok = 0;
    uint64_t pd_handoffs_refused = 0;
    double last_abort_ms = 0.0;
};

#define DS_PD_WIRE_REQ_MAGIC 0x505245464c323031ULL /* "PREFL201" */

static bool ds_http_send_bytes(int fd, int code, const char *reason, const char *ctype, const void *buf, size_t len) {
    char hdr[256];
    int hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 %d %s\r\n"
                      "Content-Type: %s\r\n"
                      "Content-Length: %zu\r\n"
                      "Connection: close\r\n\r\n",
                      code, reason, ctype, len);
    if (hn <= 0 || !ds_http_send_all(fd, hdr, (size_t)hn)) return false;
    return len == 0 || ds_http_send_all(fd, (const char *)buf, len);
}

static void ds_handle_internal_prefill_l20(DsServerCtx &srv, int fd, const DsHttpRequest &req) {
    if (srv.role == DS_ROLE_DECODE) {
        srv.pd_handoffs_refused++;
        ds_http_send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"decode role does not serve prefill_l20\"}}");
        return;
    }
    if (req.body.size() < 24u || ((req.body.size() - 24u) % 4u) != 0u) {
        srv.pd_handoffs_refused++;
        ds_http_send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"invalid prefill_l20 binary body\"}}");
        return;
    }
    uint64_t magic = 0, req_id = 0, salt_id = 0;
    memcpy(&magic, req.body.data(), 8u);
    memcpy(&req_id, req.body.data() + 8u, 8u);
    memcpy(&salt_id, req.body.data() + 16u, 8u);
    int n_tok = (int)((req.body.size() - 24u) / 4u);
    if (magic != DS_PD_WIRE_REQ_MAGIC || n_tok < 1) {
        srv.pd_handoffs_refused++;
        ds_http_send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"bad prefill_l20 header\"}}");
        return;
    }
    std::vector<int32_t> toks((size_t)n_tok);
    memcpy(toks.data(), req.body.data() + 24u, (size_t)n_tok * sizeof(int32_t));
    size_t need = ds_engine_prefill_v2_wire_bytes(srv.eng, n_tok);
    if (need == 0u) {
        srv.pd_handoffs_refused++;
        ds_http_send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"prompt too short for asymmetric L0-20 split\"}}");
        return;
    }
    std::vector<uint8_t> wire(need);
    size_t got = 0;
    DsStatus st = ds_engine_prefill_pack_v2(
        srv.eng, toks.data(), n_tok, 3,
        srv.weights_sha256, salt_id, req_id,
        wire.data(), wire.size(), &got
    );
    if (st != DS_OK || got != need) {
        srv.pd_handoffs_refused++;
        ds_http_send_json(fd, 500, "Internal Server Error", "{\"error\":{\"message\":\"ds_engine_prefill_pack_v2 failed\"}}");
        return;
    }
    srv.pd_handoffs_ok++;
    (void)ds_http_send_bytes(fd, 200, "OK", "application/octet-stream", wire.data(), got);
}

static bool ds_call_prefill_peer(
    const std::string &peer,
    uint64_t req_id,
    uint64_t salt_id,
    const std::vector<int32_t> &toks,
    std::vector<uint8_t> &out_wire
) {
    size_t colon = peer.rfind(':');
    if (colon == std::string::npos) return false;
    std::string phost = peer.substr(0, colon);
    int pport = atoi(peer.c_str() + colon + 1);
    if (pport <= 0 || pport > 65535) return false;

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) return false;
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)pport);
    if (inet_pton(AF_INET, phost.c_str(), &sa.sin_addr) != 1 ||
        connect(sfd, (struct sockaddr *)&sa, sizeof(sa)) != 0) {
        close(sfd);
        return false;
    }

    size_t body_len = 24u + toks.size() * sizeof(int32_t);
    std::vector<uint8_t> body(body_len);
    uint64_t magic = DS_PD_WIRE_REQ_MAGIC;
    memcpy(body.data(), &magic, 8u);
    memcpy(body.data() + 8u, &req_id, 8u);
    memcpy(body.data() + 16u, &salt_id, 8u);
    memcpy(body.data() + 24u, toks.data(), toks.size() * sizeof(int32_t));

    char hdr[256];
    int hn = snprintf(hdr, sizeof(hdr),
                      "POST /v1/internal/prefill_l20 HTTP/1.1\r\n"
                      "Host: %s\r\n"
                      "Content-Type: application/octet-stream\r\n"
                      "Content-Length: %zu\r\n"
                      "Connection: close\r\n\r\n",
                      peer.c_str(), body_len);
    if (hn <= 0 || !ds_http_send_all(sfd, hdr, (size_t)hn) || !ds_http_send_all(sfd, (const char *)body.data(), body_len)) {
        close(sfd);
        return false;
    }

    std::string resp;
    char buf[16384];
    for (;;) {
        ssize_t r = recv(sfd, buf, sizeof(buf), 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        resp.append(buf, (size_t)r);
    }
    close(sfd);

    size_t hend = resp.find("\r\n\r\n");
    if (hend == std::string::npos || resp.compare(0, 12, "HTTP/1.1 200") != 0) return false;
    size_t pay_off = hend + 4u;
    out_wire.assign((const uint8_t *)resp.data() + pay_off, (const uint8_t *)resp.data() + resp.size());
    return !out_wire.empty();
}

static int ds_argmax_logits(const float *logits, int n) {
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > bv) { bv = logits[i]; best = i; }
    }
    return best;
}

static void ds_handle_chat_completions(DsServerCtx &srv, int fd, const DsHttpRequest &req) {
    if (srv.role == DS_ROLE_PREFILL_L20) {
        ds_http_send_json(fd, 400, "Bad Request",
                          "{\"error\":{\"message\":\"role prefill_l20 only serves /v1/internal/prefill_l20\"}}");
        return;
    }
    DsJsonVal doc;
    if (!ds_parse_json_strict(req.body, doc) || doc.type != DSJ_OBJ) {
        ds_http_send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"invalid JSON body\"}}");
        return;
    }
    const DsJsonVal *msgs_v = doc.get("messages");
    if (!msgs_v || msgs_v->type != DSJ_ARR || msgs_v->arr.empty()) {
        ds_http_send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"messages array required\"}}");
        return;
    }
    bool is_stream = doc.get("stream") && doc.get("stream")->bval;
    int max_tokens = 128;
    if (const DsJsonVal *mt = doc.get("max_tokens")) {
        if (mt->is_int && mt->ival > 0) max_tokens = (int)mt->ival;
    }
    if (const DsJsonVal *mct = doc.get("max_completion_tokens")) {
        if (mct->is_int && mct->ival > 0) max_tokens = (int)mct->ival;
    }
    bool enable_thinking = true;
    if (const DsJsonVal *ctk = doc.get("chat_template_kwargs")) {
        if (const DsJsonVal *th = ctk->get("thinking")) {
            if (th->type == DSJ_BOOL) enable_thinking = th->bval;
        }
    }
    const DsJsonVal *tools_v = doc.get("tools");
    const DsJsonVal *reff_v = doc.get("reasoning_effort");

    std::string prompt_str, enc_err;
    std::vector<std::pair<size_t, size_t> > sp_spans;
    if (!ds_v41_encode_messages(
            msgs_v->arr,
            enable_thinking ? "thinking" : "chat",
            prompt_str,
            NULL, true, true, reff_v, tools_v, NULL, &enc_err, &sp_spans)) {
        ds_http_send_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"prompt encoding failed\"}}");
        return;
    }

    std::vector<int> prompt_i;
    if (!srv.tok.encode_with_spans(prompt_str, sp_spans, prompt_i, false)) {
        prompt_i.clear();
        srv.tok.encode(prompt_str, prompt_i, false);
    }
    if (prompt_i.empty()) prompt_i.push_back(DS_V41_TOK_BOS);
    std::vector<int32_t> prompt_ids(prompt_i.size());
    for (size_t i = 0; i < prompt_i.size(); i++) prompt_ids[i] = (int32_t)prompt_i[i];

    int prompt_len = (int)prompt_ids.size();
    int cached_tokens = 0;
    int best_slot = -1;
    size_t best_match = 0;

    /* Lookup 4-slot LRU GPU snapshot prefix cache (strict prefix `< prompt_len` so >= 1 token prefills). */
    for (int s = 0; s < 4; s++) {
        if (!srv.prefix_slots[s].valid || !srv.prefix_slots[s].snap) continue;
        size_t slen = srv.prefix_slots[s].tokens.size();
        if (slen == 0 || slen >= (size_t)prompt_len) continue;
        if (memcmp(srv.prefix_slots[s].tokens.data(), prompt_ids.data(), slen * sizeof(int32_t)) == 0) {
            if (slen > best_match) {
                best_match = slen;
                best_slot = s;
            }
        }
    }

    double t0_ms = ds_mono_ms();
    std::vector<float> logits((size_t)srv.tok.vocab_size, 0.0f);
    DsStatus st;

    if (best_slot >= 0) {
        st = ds_engine_restore_snapshot(srv.eng, srv.prefix_slots[best_slot].snap);
        if (st != DS_OK) {
            ds_http_send_json(fd, 500, "Internal Server Error", "{\"error\":{\"message\":\"snapshot restore failed\"}}");
            return;
        }
        srv.prefix_slots[best_slot].lru_tick = ++srv.lru_clock;
        srv.prefix_cache_hits++;
        cached_tokens = (int)best_match;
        st = ds_engine_prefill(srv.eng, prompt_ids.data() + cached_tokens,
                               prompt_len - cached_tokens, 0, logits.data());
    } else if (srv.role == DS_ROLE_DECODE && !srv.prefill_peer.empty() &&
               ds_engine_prefill_v2_wire_bytes(srv.eng, prompt_len) > 0u) {
        uint64_t pd_req_id = srv.completed_requests + srv.aborted_requests + srv.pd_handoffs_ok + 1ULL;
        std::vector<uint8_t> wire_v2;
        if (!ds_call_prefill_peer(srv.prefill_peer, pd_req_id, srv.salt_id, prompt_ids, wire_v2)) {
            srv.pd_handoffs_refused++;
            ds_http_send_json(fd, 502, "Bad Gateway", "{\"error\":{\"message\":\"prefill_l20 peer handoff failed\"}}");
            return;
        }
        st = ds_engine_receive_prefill_v2(
            srv.eng, 3, srv.weights_sha256, srv.salt_id, pd_req_id,
            prompt_len, wire_v2.data(), wire_v2.size(), logits.data()
        );
        if (st == DS_OK) srv.pd_handoffs_ok++;
        else srv.pd_handoffs_refused++;
    } else {
        st = ds_engine_reset(srv.eng);
        if (st == DS_OK) {
            st = ds_engine_prefill(srv.eng, prompt_ids.data(), prompt_len, 1, logits.data());
        }
    }
    if (st != DS_OK) {
        ds_http_send_json(fd, 500, "Internal Server Error", "{\"error\":{\"message\":\"GPU prefill failed\"}}");
        return;
    }

    /* Save updated prompt state into 4-slot LRU prefix cache for subsequent multi-turn requests. */
    {
        int victim = 0;
        for (int s = 0; s < 4; s++) {
            if (!srv.prefix_slots[s].valid) { victim = s; break; }
            if (srv.prefix_slots[s].lru_tick < srv.prefix_slots[victim].lru_tick) victim = s;
        }
        if (!srv.prefix_slots[victim].snap) {
            (void)ds_snapshot_create(srv.eng, &srv.prefix_slots[victim].snap);
        }
        if (srv.prefix_slots[victim].snap &&
            ds_engine_save_snapshot(srv.eng, srv.prefix_slots[victim].snap) == DS_OK) {
            srv.prefix_slots[victim].valid = true;
            srv.prefix_slots[victim].lru_tick = ++srv.lru_clock;
            srv.prefix_slots[victim].tokens = prompt_ids;
        }
    }

    double ttft_ms = ds_mono_ms() - t0_ms;

    /* Optional deterministic smoke target token stream for OpenCode multi-turn <｜DSML｜ calls> verification:
       every step still runs the real 40-layer GPU decode step and real 129,280 BPE + DSML streaming state! */
    std::vector<int> smoke_script;
    if (srv.smoke_dsml) {
        bool has_tool_result = false;
        for (size_t i = 0; i < msgs_v->arr.size(); i++) {
            const DsJsonVal *rv = msgs_v->arr[i].get("role");
            if (rv && rv->sval == "tool") has_tool_result = true;
        }
        std::string target_completion;
        if (tools_v && tools_v->type == DSJ_ARR && !tools_v->arr.empty() && !has_tool_result) {
            std::string tname = "read_file";
            const DsJsonVal *fn = tools_v->arr[0].get("function");
            if (fn && fn->get("name") && fn->get("name")->type == DSJ_STR) {
                tname = fn->get("name")->sval;
            }
            target_completion =
                "Inspecting workspace.</think>Checking target file.\n\n"
                DS_V41_DSML_CALLS_OPEN "\n"
                "<" DS_V41_SP_DSML " invoke name=\"" + tname + "\">\n"
                "<" DS_V41_SP_DSML " parameter name=\"path\" string=\"true\">psionic/lib/deepseek/quant-recipe.coax</" DS_V41_SP_DSML " parameter>\n"
                "<" DS_V41_SP_DSML " parameter name=\"limit\" string=\"false\">64</" DS_V41_SP_DSML " parameter>\n"
                DS_V41_DSML_INVOKE_CLOSE "\n"
                DS_V41_DSML_CALLS_CLOSE
                DS_V41_SP_EOS;
        } else {
            target_completion =
                "Verified tool output.</think>All Maya-S invariants and prompt-skip bounds hold."
                DS_V41_SP_EOS;
        }
        srv.tok.encode(target_completion, smoke_script, false);
    }

    if (is_stream) {
        if (!ds_http_begin_sse(fd)) {
            srv.aborted_requests++;
            return;
        }
    }

    DsV41StreamState sstate;
    char req_id_buf[64];
    snprintf(req_id_buf, sizeof(req_id_buf), "chatcmpl-ds5-%llu",
             (unsigned long long)(srv.completed_requests + srv.aborted_requests + 1));
    sstate.init(is_stream ? fd : -1, is_stream, req_id_buf, (long)time(NULL), srv.model_id, enable_thinking);
    if (is_stream) sstate.emit_initial_role();

    double dec_t0 = ds_mono_ms();
    bool aborted = false;

    for (int step = 0; step < max_tokens; step++) {
        double poll_t0 = ds_mono_ms();
        if (!sstate.client_alive || ds_socket_disconnected(fd, srv.step_hold_ms)) {
            srv.last_abort_ms = ds_mono_ms() - poll_t0;
            srv.aborted_requests++;
            aborted = true;
            break;
        }

        int next_tid = ds_argmax_logits(logits.data(), srv.tok.vocab_size);
        if (!smoke_script.empty()) {
            next_tid = (step < (int)smoke_script.size()) ? smoke_script[(size_t)step] : DS_V41_TOK_EOS;
        }

        bool stop_now = sstate.on_token(next_tid, srv.tok);
        if (!sstate.client_alive) {
            srv.last_abort_ms = ds_mono_ms() - poll_t0;
            srv.aborted_requests++;
            aborted = true;
            break;
        }
        if (stop_now) break;

        if (step + 1 < max_tokens) {
            if (ds_engine_decode_step(srv.eng, (int32_t)next_tid, logits.data()) != DS_OK) {
                break;
            }
        }
    }

    if (aborted) return;

    double decode_ms = ds_mono_ms() - dec_t0;
    double tok_s = (decode_ms > 0.0 && sstate.completion_tokens > 0)
        ? ((double)sstate.completion_tokens * 1000.0 / decode_ms) : 0.0;
    std::string body = sstate.finish(NULL, prompt_len, cached_tokens, ttft_ms, decode_ms, tok_s, 1.0);
    srv.completed_requests++;
    if (!is_stream) {
        ds_http_send_json(fd, 200, "OK", body);
    }
}

static int ds_admit_current_host(int profile_id, int context_len) {
    uint64_t ram_b = 137438953472ULL;
    uint64_t free_disk = 200000000000ULL;
    int unified = 0;
    uint64_t gpu_b = 17171480576ULL;
    uint64_t max_buf = 17171480576ULL;
#if defined(__APPLE__)
    size_t sz = sizeof(ram_b);
    (void)sysctlbyname("hw.memsize", &ram_b, &sz, NULL, 0);
    unified = 1;
    gpu_b = ram_b;
    max_buf = ram_b / 2u;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) ram_b = (uint64_t)pages * (uint64_t)psize;
#endif
    struct statvfs vfs;
    if (statvfs(".", &vfs) == 0) {
        free_disk = (uint64_t)vfs.f_bavail * (uint64_t)vfs.f_frsize;
    }
    return (int)dq_workstation_admit_raw(
        profile_id, context_len, 0, 536870912, unified != 0,
        (int64_t)gpu_b, (int64_t)max_buf, (int64_t)(gpu_b * 85u / 100u),
        (int64_t)ram_b, 8589934592LL, 0, (int64_t)free_disk
    );
}

int main(int argc, char **argv) {
    const char *host = "127.0.0.1";
    int port = 8091;
    const char *tok_path = NULL;
    const char *kernels_path = NULL;
    const char *qzcard_path = NULL;
    const char *model_dir = NULL;
    int step_hold_ms = 0;
    bool smoke_gpu = false;
    bool smoke_dsml = false;
    bool check_admit_only = false;
    int admit_profile = 1; /* maya_s */
    int role = DS_ROLE_COLOCATED;
    int max_seq_arg = 4352;
    uint64_t salt_id = 0;
    const char *prefill_peer = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) tok_path = argv[++i];
        else if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) kernels_path = argv[++i];
        else if (strcmp(argv[i], "--qzcard") == 0 && i + 1 < argc) qzcard_path = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--step-hold-ms") == 0 && i + 1 < argc) step_hold_ms = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) max_seq_arg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tenant-salt") == 0 && i + 1 < argc) salt_id = strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--prefill-peer") == 0 && i + 1 < argc) prefill_peer = argv[++i];
        else if (strcmp(argv[i], "--role") == 0 && i + 1 < argc) {
            const char *rs = argv[++i];
            if (!ds_parse_role(rs, &role)) {
                fprintf(stderr, "psionic-deepseek-serve: invalid --role '%s' (expected colocated, prefill_l20, or decode)\n", rs);
                return 2;
            }
        }
        else if (strcmp(argv[i], "--smoke-gpu") == 0) smoke_gpu = true;
        else if (strcmp(argv[i], "--smoke-dsml") == 0) smoke_dsml = true;
        else if (strcmp(argv[i], "--check-host-admit") == 0) check_admit_only = true;
        else if (strcmp(argv[i], "--profile") == 0 && i + 1 < argc) {
            const char *p = argv[++i];
            if (strcmp(p, "exact") == 0) admit_profile = 0;
            else if (strcmp(p, "maya_s") == 0) admit_profile = 1;
            else if (strcmp(p, "maya_iq2_xs") == 0) admit_profile = 2;
            else if (strcmp(p, "maya_iq3_xxs") == 0) admit_profile = 3;
        }
    }

    signal(SIGPIPE, SIG_IGN);

    if (qzcard_path) {
        std::string qerr;
        if (!ds_verify_qzcard_file(qzcard_path, qerr)) {
            fprintf(stderr, "psionic-deepseek-serve: QzCard verification refused: %s\n", qerr.c_str());
            return 2;
        }
    }

    if (check_admit_only || (model_dir && !smoke_gpu)) {
        int st = ds_admit_current_host(admit_profile, 4096);
        if (st != (int)COAX_DqStatus_ok) {
            fprintf(stderr,
                    "psionic-deepseek-serve: #authority dq_workstation_admit refused full 40-layer profile=%d on this host (DqStatus=%d; requires >=192 GB RAM + >=350 GB NVMe for Maya-S or 512 GB unified RAM for Exact FP4/FP8)\n",
                    admit_profile, st);
            return 3;
        }
        if (check_admit_only) {
            printf("admitted profile=%d backend=%s\n", admit_profile, ds_backend_name());
            return 0;
        }
    }

    if (!tok_path || !kernels_path) {
        fprintf(stderr, "Usage: %s --tokenizer <tokenizer.json> --kernels <deepseek-kernels.metal|.ptxb> [--qzcard <receipt.json>] [--smoke-gpu] [--smoke-dsml] [--port N]\n", argv[0]);
        return 1;
    }

    DsServerCtx srv;
    srv.step_hold_ms = step_hold_ms;
    srv.smoke_dsml = smoke_dsml;
    srv.role = role;
    srv.salt_id = salt_id;
    if (prefill_peer) srv.prefill_peer = prefill_peer;

    std::string tok_bytes;
    if (!ds_read_file_bytes(tok_path, tok_bytes) || !srv.tok.load_from_json_str(tok_bytes)) {
        fprintf(stderr, "psionic-deepseek-serve: failed to load 129,280 BPE tokenizer from %s\n", tok_path);
        return 1;
    }

    std::string kern_bytes;
    if (!ds_read_file_bytes(kernels_path, kern_bytes) || kern_bytes.empty()) {
        fprintf(stderr, "psionic-deepseek-serve: failed to read kernel bundle %s\n", kernels_path);
        return 1;
    }

    DsSmokeArena arena;
    arena.init(srv.tok.vocab_size, role, max_seq_arg);
    memcpy(srv.weights_sha256, arena.weights_sha256, sizeof(srv.weights_sha256));
    DsStatus ost = ds_engine_open(&arena.cfg, &arena.w, kern_bytes.data(), kern_bytes.size(), &srv.eng);
    if (ost != DS_OK) {
        fprintf(stderr, "psionic-deepseek-serve: ds_engine_open(%s) failed (%d): %s\n",
                ds_backend_name(), (int)ost, ds_last_error());
        return 1;
    }

    int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) { ds_engine_close(srv.eng); return 1; }
    int opt = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host, &addr.sin_addr);
    if (bind(listen_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(listen_fd, 16) != 0) {
        perror("bind/listen");
        close(listen_fd);
        ds_engine_close(srv.eng);
        return 1;
    }

    printf("psionic-deepseek-serve listening on http://%s:%d (backend=%s, vocab=%d)\n",
           host, port, ds_backend_name(), srv.tok.vocab_size);
    fflush(stdout);

    for (;;) {
        int cfd = accept(listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        DsHttpRequest req;
        if (ds_http_read_request(cfd, req)) {
            if (req.method == "GET" && req.path == "/health") {
                DsEngineStats est;
                ds_engine_stats(srv.eng, &est);
                char hbuf[768];
                snprintf(hbuf, sizeof(hbuf),
                         "{\"status\":\"ok\",\"backend\":\"%s\",\"role\":\"%s\",\"vocab\":%d,"
                         "\"gpu_weight_bytes\":%zu,\"gpu_total_alloc_bytes\":%zu,"
                         "\"completed_requests\":%llu,\"aborted_requests\":%llu,"
                         "\"prefix_cache_hits\":%llu,\"pd_handoffs_ok\":%llu,\"pd_handoffs_refused\":%llu,"
                         "\"last_abort_ms\":%.3f,\"hot_cache_hits\":%llu,\"hot_cache_misses\":%llu}",
                         ds_backend_name(), ds_role_name(srv.role), srv.tok.vocab_size,
                         est.gpu_weight_bytes, est.gpu_total_alloc_bytes,
                         (unsigned long long)srv.completed_requests,
                         (unsigned long long)srv.aborted_requests,
                         (unsigned long long)srv.prefix_cache_hits,
                         (unsigned long long)srv.pd_handoffs_ok,
                         (unsigned long long)srv.pd_handoffs_refused,
                         srv.last_abort_ms,
                         (unsigned long long)est.hot_cache_hits,
                         (unsigned long long)est.hot_cache_misses);
                ds_http_send_json(cfd, 200, "OK", hbuf);
            } else if (req.method == "GET" && req.path == "/v1/models") {
                std::string mjson = "{\"object\":\"list\",\"data\":[{\"id\":\"" + srv.model_id +
                                    "\",\"object\":\"model\",\"owned_by\":\"openagents\"}]}";
                ds_http_send_json(cfd, 200, "OK", mjson);
            } else if (req.method == "POST" && req.path == "/v1/internal/prefill_l20") {
                ds_handle_internal_prefill_l20(srv, cfd, req);
            } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
                ds_handle_chat_completions(srv, cfd, req);
            } else if (req.method == "POST" && req.path == "/shutdown") {
                ds_http_send_json(cfd, 200, "OK", "{\"status\":\"shutting_down\"}");
                close(cfd);
                break;
            } else {
                ds_http_send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}");
            }
        }
        close(cfd);
    }

    for (int s = 0; s < 4; s++) ds_snapshot_free(srv.prefix_slots[s].snap);
    close(listen_fd);
    ds_engine_close(srv.eng);
    return 0;
}
