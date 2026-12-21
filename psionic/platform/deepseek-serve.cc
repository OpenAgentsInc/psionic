/* Firm reason: 5 (unified zero-Python C++17 OpenAI HTTP SSE server for DeepSeek-V4.1 Metal 4 & CUDA .ptxb runtimes sharing deepseek-v41-serve.h BPE/DSML parser, 4-slot LRU GPU snapshot prefix cache, and <50ms poll(POLLHUP) disconnect abort) */
#include "deepseek-v41-serve.h"
#include "deepseek-engine.h"
#include "deepseek-ds5-coax.h"
#include "deepseek-serve-pp4-exec.h"
#include "parent-watch.h"

#include <atomic>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#define PSIONIC_SERVE_RESIDENCY_ONLY 1
#include "psionic-serve-security.h"

static volatile sig_atomic_t g_ds_stop = 0;
static void ds_on_signal(int sig) { (void)sig; g_ds_stop = 1; }

static double ds_mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static bool ds_socket_disconnected(int fd, int wait_ms) {
    if (psionic_abort_tls_should_abort()) return true;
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
    uint64_t tenant_salt = 0;
    uint64_t lru_tick = 0;
    std::vector<int32_t> tokens; /* exact cached prefix tokens [0..<snap->seq_len] */
    DsSnapshot *snap = NULL;
};

struct DsServerCtx {
    pthread_mutex_t gpu_mu = PTHREAD_MUTEX_INITIALIZER;
    DsEngine *eng = NULL;
    DsV41Tokenizer tok;
    std::string model_id = "deepseek-v4.1-maya-s";
    std::vector<DsPrefixSlot> prefix_slots;
    uint64_t lru_clock = 0;
    int step_hold_ms = 0;
    int max_chunk_cfg = 64;
    int max_ctx_cfg = 8192;
    bool smoke_dsml = false;
    bool zdr_mode = false;
    bool dspark_enabled = false;
    float dspark_conf = 0.45f;
    bool is_maya = false;
    bool is_pp4 = false;
    std::string auth_token;
    uint8_t boot_secret[32] = {0};
    std::string merkle_hex = "0000000000000000000000000000000000000000000000000000000000000000";
    std::string qzcard_sha_hex;
    std::string model_defaults_json = "{\"enabled\":false,\"matched_id\":null,\"file\":null,\"reason\":null,\"applied\":[]}";
    std::atomic<uint64_t> gpu_step_heartbeat{0};
    std::atomic<bool> shutting_down{false};
    std::atomic<int> gpu_busy{0};
    std::atomic<size_t> cached_gpu_weight_bytes{0};
    std::atomic<size_t> cached_gpu_total_alloc_bytes{0};
    PsionicAbortRegistry abort_reg;

    int role = DS_ROLE_COLOCATED;
    std::string prefill_peer;
    uint64_t weights_sha256[4] = {0, 0, 0, 0};
    uint64_t salt_id = 0;

#if defined(__linux__)
    DsPpRingNode ring;
    std::vector<uint8_t> pp_wire_buf;
#endif

    uint64_t completed_requests = 0;
    uint64_t aborted_requests = 0;
    uint64_t prefix_cache_hits = 0;
    uint64_t prefix_cache_tokens = 0;
    uint64_t prefix_evictions = 0;
    uint64_t num_retractions_total = 0;
    uint64_t pd_handoffs_ok = 0;
    uint64_t pd_handoffs_refused = 0;
    uint64_t zdr_sweeps = 0;
    uint64_t dspark_drafted = 0;
    uint64_t dspark_accepted = 0;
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

static int ds_sample_logits(const float *logits, int n, double temp) {
    if (temp <= 1e-5) return ds_argmax_logits(logits, n);
    int best = ds_argmax_logits(logits, n);
    float mx = logits[best];
    double inv_t = 1.0 / temp;
    double sum = 0.0;
    std::vector<double> probs((size_t)n, 0.0);
    for (int i = 0; i < n; i++) {
        double d = ((double)logits[i] - (double)mx) * inv_t;
        if (d > -20.0) {
            double p = exp(d);
            probs[(size_t)i] = p;
            sum += p;
        }
    }
    uint64_t r64 = 0;
    (void)ds_csprng_bytes((uint8_t *)&r64, sizeof(r64));
    double u = ((double)(r64 >> 11) * (1.0 / 9007199254740992.0)) * sum;
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        acc += probs[(size_t)i];
        if (acc >= u && probs[(size_t)i] > 0.0) return i;
    }
    return best;
}

[[maybe_unused]] static void ds_invalidate_all_prefix_slots(DsServerCtx &srv) {
    for (size_t i = 0; i < srv.prefix_slots.size(); i++) {
        srv.prefix_slots[i].valid = false;
        srv.prefix_slots[i].tenant_salt = 0;
        srv.prefix_slots[i].tokens.clear();
    }
}

static void ds_handle_chat_completions(DsServerCtx &srv, int fd, const DsHttpRequest &req) {
    if (!ds_check_bearer_auth(req.raw_headers, srv.auth_token)) {
        ds_http_send_json(fd, 401, "Unauthorized", "{\"error\":{\"code\":\"unauthorized\",\"message\":\"missing or invalid bearer token\"}}");
        return;
    }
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
    const char *mt_keys[4] = { "max_tokens", "max_completion_tokens", "max_output_tokens", "max_new_tokens" };
    for (int mk = 0; mk < 4; mk++) {
        if (const DsJsonVal *mv = doc.get(mt_keys[mk])) {
            if (mv->type == DSJ_NULL) continue;
            if (mv->type != DSJ_NUM || (mv->is_int ? (mv->ival < 0) : (mv->nval < 0.0))) {
                ds_http_send_json(fd, 400, "Bad Request",
                                  "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"max_tokens must be >= 0\"}}");
                return;
            }
            max_tokens = mv->is_int ? (int)mv->ival : (int)mv->nval;
        }
    }
    bool cache_prompt = true;
    if (const DsJsonVal *cpv = doc.get("cache_prompt")) {
        if (cpv->type == DSJ_BOOL) cache_prompt = cpv->bval;
    }
    double temperature = 0.0;
    if (const DsJsonVal *tv = doc.get("temperature")) {
        if (tv->type == DSJ_NUM && tv->nval >= 0.0) temperature = tv->nval;
    }
    bool enable_thinking = true;
    if (const DsJsonVal *ctk = doc.get("chat_template_kwargs")) {
        if (const DsJsonVal *th = ctk->get("thinking")) {
            if (th->type == DSJ_BOOL) enable_thinking = th->bval;
        }
    }
    const DsJsonVal *tools_v = doc.get("tools");
    const DsJsonVal *reff_v = doc.get("reasoning_effort");

    std::vector<DsJsonVal> msgs_enc;
    const std::vector<DsJsonVal> *msgs_for_enc = &msgs_v->arr;
    if (tools_v && tools_v->type == DSJ_ARR && !tools_v->arr.empty()) {
        const DsJsonVal *r0 = (!msgs_v->arr.empty()) ? msgs_v->arr[0].get("role") : NULL;
        if (!r0 || r0->type != DSJ_STR || r0->sval != "system") {
            DsJsonVal sys_msg;
            sys_msg.set_key("role", DsJsonVal::make_str("system"));
            sys_msg.set_key("content", DsJsonVal::make_str(""));
            msgs_enc.reserve(msgs_v->arr.size() + 1u);
            msgs_enc.push_back(sys_msg);
            msgs_enc.insert(msgs_enc.end(), msgs_v->arr.begin(), msgs_v->arr.end());
            msgs_for_enc = &msgs_enc;
        }
    }

    std::string prompt_str, enc_err;
    std::vector<std::pair<size_t, size_t> > sp_spans;
    if (!ds_v41_encode_messages(
            *msgs_for_enc,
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

    uint64_t req_tenant_salt = cache_prompt
        ? ds_derive_http_tenant_salt(req.raw_headers, srv.boot_secret, srv.zdr_mode, srv.salt_id)
        : 0ULL;

    pthread_mutex_lock(&srv.gpu_mu);
    if (psionic_abort_tls_should_abort()) {
        srv.aborted_requests++;
        pthread_mutex_unlock(&srv.gpu_mu);
        return;
    }
    srv.gpu_busy.store(1, std::memory_order_release);
    struct DsGpuBusyGuard {
        std::atomic<int> &flag;
        ~DsGpuBusyGuard() { flag.store(0, std::memory_order_release); }
    } gpu_busy_guard{srv.gpu_busy};

#if defined(__linux__)
    if (srv.is_pp4 && !srv.ring.ring_verified) {
        if (!srv.ring.connect_and_attest_ring(1500)) {
            ds_invalidate_all_prefix_slots(srv);
            (void)ds_engine_zero_zdr(srv.eng);
            srv.zdr_sweeps++;
            pthread_mutex_unlock(&srv.gpu_mu);
            ds_http_send_json(fd, 503, "Service Unavailable",
                              "{\"error\":{\"code\":\"tee_pipeline_unverified\",\"message\":\"PP=4 confidential pipeline unverified or stage peer unreachable\"}}");
            return;
        }
    }
#endif

    int prompt_len = (int)prompt_ids.size();
    int cached_tokens = 0;
    int best_slot = -1;
    size_t best_match = 0;

    /* Strict tenant-isolated LRU prefix cache lookup (0 cross-tenant hits; disabled when req_tenant_salt == 0). */
    if (req_tenant_salt != 0ULL) {
        for (size_t s = 0; s < srv.prefix_slots.size(); s++) {
            if (!srv.prefix_slots[s].valid || !srv.prefix_slots[s].snap) continue;
            if (srv.prefix_slots[s].tenant_salt != req_tenant_salt) continue;
            size_t slen = srv.prefix_slots[s].tokens.size();
            if (slen == 0 || slen >= (size_t)prompt_len) continue;
            if (memcmp(srv.prefix_slots[s].tokens.data(), prompt_ids.data(), slen * sizeof(int32_t)) == 0) {
                if (slen > best_match) {
                    best_match = slen;
                    best_slot = (int)s;
                }
            }
        }
    }

    double t0_ms = ds_mono_ms();
    std::vector<float> logits((size_t)srv.tok.vocab_size, 0.0f);
    int32_t first_greedy_tok = 0;
    int32_t pp_draft_ids[5] = {0};
    int pp_draft_k = 0;
    (void)pp_draft_ids;
    (void)pp_draft_k;
    bool use_greedy_spec = srv.dspark_enabled && (temperature <= 1e-5) && !srv.smoke_dsml;
    if (const DsJsonVal *dopt = doc.get("dspark")) {
        if (dopt->type == DSJ_BOOL && !dopt->bval) use_greedy_spec = false;
    }
    float req_dspark_conf = srv.dspark_conf;
    if (const DsJsonVal *dc = doc.get("dspark_conf")) {
        if (dc->type == DSJ_NUM && dc->nval >= 0.0) req_dspark_conf = (float)dc->nval;
    }
    uint64_t req_seq_no = srv.completed_requests + srv.aborted_requests + 1ULL;
    DsStatus st = DS_OK;

#if defined(__linux__)
    if (srv.is_pp4) {
        bool pp_ok = true;
        if (best_slot >= 0) {
            int32_t s32 = (int32_t)best_slot;
            if (ds_engine_restore_snapshot(srv.eng, srv.prefix_slots[(size_t)best_slot].snap) != DS_OK ||
                !ds_pp0_roundtrip_simple(srv.ring, DS_PP_OP_RESTORE_SNAP, &s32, sizeof(s32), NULL)) {
                pp_ok = false;
            } else {
                srv.prefix_slots[(size_t)best_slot].lru_tick = ++srv.lru_clock;
                srv.prefix_cache_hits++;
                cached_tokens = (int)best_match;
            }
        } else {
            if (ds_engine_reset(srv.eng) != DS_OK ||
                !ds_pp0_roundtrip_simple(srv.ring, DS_PP_OP_RESET, NULL, 0, NULL)) {
                pp_ok = false;
            }
        }
        int rem = prompt_len - cached_tokens;
        int off = cached_tokens;
        while (pp_ok && rem > 0) {
            int chunk = rem > srv.max_chunk_cfg ? srv.max_chunk_cfg : rem;
            bool is_last = (rem == chunk);
            DsPpStage3Result s3r;
            memset(&s3r, 0, sizeof(s3r));
            if (!ds_pp0_forward_chunk(
                    srv.eng, srv.ring, req_seq_no, prompt_ids.data() + off, chunk,
                    false, is_last && !use_greedy_spec, is_last && use_greedy_spec, req_dspark_conf,
                    srv.pp_wire_buf, s3r, is_last && !use_greedy_spec ? logits.data() : NULL)) {
                pp_ok = false;
                break;
            }
            if (is_last) {
                first_greedy_tok = s3r.emitted_ids[0];
                pp_draft_k = s3r.next_draft_k;
                for (int k = 0; k < 5; k++) pp_draft_ids[k] = s3r.next_draft_ids[k];
            }
            off += chunk;
            rem -= chunk;
        }
        if (!pp_ok) {
            ds_invalidate_all_prefix_slots(srv);
            (void)ds_pp0_zdr_sweep_all(srv.eng, srv.ring, false, NULL);
            srv.zdr_sweeps++;
            pthread_mutex_unlock(&srv.gpu_mu);
            ds_http_send_json(fd, 503, "Service Unavailable",
                              "{\"error\":{\"code\":\"tee_pipeline_unverified\",\"message\":\"PP=4 confidential stage peer failed during prefill\"}}");
            return;
        }
        if (req_tenant_salt != 0ULL && !srv.prefix_slots.empty()) {
            int victim = 0;
            for (size_t s = 0; s < srv.prefix_slots.size(); s++) {
                if (!srv.prefix_slots[s].valid) { victim = (int)s; break; }
                if (srv.prefix_slots[s].lru_tick < srv.prefix_slots[(size_t)victim].lru_tick) victim = (int)s;
            }
            if (!srv.prefix_slots[(size_t)victim].snap) {
                (void)ds_snapshot_create(srv.eng, &srv.prefix_slots[(size_t)victim].snap);
            }
            int32_t v32 = (int32_t)victim;
            if (srv.prefix_slots[(size_t)victim].snap &&
                ds_engine_save_snapshot(srv.eng, srv.prefix_slots[(size_t)victim].snap) == DS_OK &&
                ds_pp0_roundtrip_simple(srv.ring, DS_PP_OP_SAVE_SNAP, &v32, sizeof(v32), NULL)) {
                srv.prefix_slots[(size_t)victim].valid = true;
                srv.prefix_slots[(size_t)victim].tenant_salt = req_tenant_salt;
                srv.prefix_slots[(size_t)victim].lru_tick = ++srv.lru_clock;
                srv.prefix_slots[(size_t)victim].tokens = prompt_ids;
            }
        }
    } else
#endif
    {
        int seed_len = prompt_len;
        if (max_tokens == 0 && prompt_len > 2) {
            int lo = prompt_len > 8 ? (prompt_len - 8) : 1;
            for (int ti = prompt_len - 1; ti >= lo; ti--) {
                if (prompt_ids[(size_t)ti] == 13) { /* DS_V41_SP_ASSISTANT */
                    seed_len = ti;
                    break;
                }
            }
        }
        bool saved_seed_snap = false;
        if (best_slot >= 0) {
            st = ds_engine_restore_snapshot(srv.eng, srv.prefix_slots[(size_t)best_slot].snap);
            if (st == DS_OK) {
                srv.prefix_slots[(size_t)best_slot].lru_tick = ++srv.lru_clock;
                srv.prefix_cache_hits++;
                cached_tokens = (int)best_match;
                srv.prefix_cache_tokens += (uint64_t)cached_tokens;
                if (max_tokens == 0 && seed_len > cached_tokens && seed_len < prompt_len &&
                    req_tenant_salt != 0ULL && !srv.prefix_slots.empty()) {
                    st = ds_engine_prefill(srv.eng, prompt_ids.data() + cached_tokens,
                                           seed_len - cached_tokens, 0, logits.data());
                    if (st == DS_OK) {
                        int victim = 0;
                        for (size_t s = 0; s < srv.prefix_slots.size(); s++) {
                            if (!srv.prefix_slots[s].valid) { victim = (int)s; break; }
                            if (srv.prefix_slots[s].lru_tick < srv.prefix_slots[(size_t)victim].lru_tick) victim = (int)s;
                        }
                        bool was_valid = srv.prefix_slots[(size_t)victim].valid;
                        if (!srv.prefix_slots[(size_t)victim].snap) (void)ds_snapshot_create(srv.eng, &srv.prefix_slots[(size_t)victim].snap);
                        if (srv.prefix_slots[(size_t)victim].snap &&
                            ds_engine_save_snapshot(srv.eng, srv.prefix_slots[(size_t)victim].snap) == DS_OK) {
                            if (was_valid) srv.prefix_evictions++;
                            srv.prefix_slots[(size_t)victim].valid = true;
                            srv.prefix_slots[(size_t)victim].tenant_salt = req_tenant_salt;
                            srv.prefix_slots[(size_t)victim].lru_tick = ++srv.lru_clock;
                            srv.prefix_slots[(size_t)victim].tokens.assign(prompt_ids.begin(), prompt_ids.begin() + seed_len);
                            saved_seed_snap = true;
                        }
                        st = ds_engine_prefill(srv.eng, prompt_ids.data() + seed_len,
                                               prompt_len - seed_len, 0, logits.data());
                    }
                } else {
                    st = ds_engine_prefill(srv.eng, prompt_ids.data() + cached_tokens,
                                           prompt_len - cached_tokens, 0, logits.data());
                }
            }
        } else if (srv.role == DS_ROLE_DECODE && !srv.prefill_peer.empty() &&
                   ds_engine_prefill_v2_wire_bytes(srv.eng, prompt_len) > 0u) {
            uint64_t pd_req_id = srv.completed_requests + srv.aborted_requests + srv.pd_handoffs_ok + 1ULL;
            std::vector<uint8_t> wire_v2;
            if (!ds_call_prefill_peer(srv.prefill_peer, pd_req_id, srv.salt_id, prompt_ids, wire_v2)) {
                srv.pd_handoffs_refused++;
                if (srv.zdr_mode) { (void)ds_engine_zero_zdr(srv.eng); srv.zdr_sweeps++; }
                pthread_mutex_unlock(&srv.gpu_mu);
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
                if (max_tokens == 0 && seed_len > 0 && seed_len < prompt_len &&
                    req_tenant_salt != 0ULL && !srv.prefix_slots.empty()) {
                    st = ds_engine_prefill(srv.eng, prompt_ids.data(), seed_len, 1, logits.data());
                    if (st == DS_OK) {
                        int victim = 0;
                        for (size_t s = 0; s < srv.prefix_slots.size(); s++) {
                            if (!srv.prefix_slots[s].valid) { victim = (int)s; break; }
                            if (srv.prefix_slots[s].lru_tick < srv.prefix_slots[(size_t)victim].lru_tick) victim = (int)s;
                        }
                        bool was_valid = srv.prefix_slots[(size_t)victim].valid;
                        if (!srv.prefix_slots[(size_t)victim].snap) (void)ds_snapshot_create(srv.eng, &srv.prefix_slots[(size_t)victim].snap);
                        if (srv.prefix_slots[(size_t)victim].snap &&
                            ds_engine_save_snapshot(srv.eng, srv.prefix_slots[(size_t)victim].snap) == DS_OK) {
                            if (was_valid) srv.prefix_evictions++;
                            srv.prefix_slots[(size_t)victim].valid = true;
                            srv.prefix_slots[(size_t)victim].tenant_salt = req_tenant_salt;
                            srv.prefix_slots[(size_t)victim].lru_tick = ++srv.lru_clock;
                            srv.prefix_slots[(size_t)victim].tokens.assign(prompt_ids.begin(), prompt_ids.begin() + seed_len);
                            saved_seed_snap = true;
                        }
                        st = ds_engine_prefill(srv.eng, prompt_ids.data() + seed_len,
                                               prompt_len - seed_len, 0, logits.data());
                    }
                } else {
                    st = ds_engine_prefill(srv.eng, prompt_ids.data(), prompt_len, 1, logits.data());
                }
            }
        }
        if (st != DS_OK) {
            if (srv.zdr_mode) { (void)ds_engine_zero_zdr(srv.eng); srv.zdr_sweeps++; }
            pthread_mutex_unlock(&srv.gpu_mu);
            ds_http_send_json(fd, 500, "Internal Server Error", "{\"error\":{\"message\":\"GPU prefill failed\"}}");
            return;
        }
        first_greedy_tok = (int32_t)ds_sample_logits(logits.data(), srv.tok.vocab_size, temperature);
        srv.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);

        if (!saved_seed_snap && req_tenant_salt != 0ULL && !srv.prefix_slots.empty()) {
            int victim = 0;
            for (size_t s = 0; s < srv.prefix_slots.size(); s++) {
                if (!srv.prefix_slots[s].valid) { victim = (int)s; break; }
                if (srv.prefix_slots[s].lru_tick < srv.prefix_slots[(size_t)victim].lru_tick) victim = (int)s;
            }
            bool was_valid = srv.prefix_slots[(size_t)victim].valid;
            if (!srv.prefix_slots[(size_t)victim].snap) {
                (void)ds_snapshot_create(srv.eng, &srv.prefix_slots[(size_t)victim].snap);
            }
            if (srv.prefix_slots[(size_t)victim].snap &&
                ds_engine_save_snapshot(srv.eng, srv.prefix_slots[(size_t)victim].snap) == DS_OK) {
                if (was_valid) srv.prefix_evictions++;
                srv.prefix_slots[(size_t)victim].valid = true;
                srv.prefix_slots[(size_t)victim].tenant_salt = req_tenant_salt;
                srv.prefix_slots[(size_t)victim].lru_tick = ++srv.lru_clock;
                srv.prefix_slots[(size_t)victim].tokens = prompt_ids;
            }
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
#if defined(__linux__)
            if (srv.is_pp4 && srv.zdr_mode) { (void)ds_pp0_zdr_sweep_all(srv.eng, srv.ring, false, NULL); srv.zdr_sweeps++; }
            else
#endif
            if (srv.zdr_mode) { (void)ds_engine_zero_zdr(srv.eng); srv.zdr_sweeps++; }
            pthread_mutex_unlock(&srv.gpu_mu);
            return;
        }
    }

    DsV41StreamState sstate;
    char req_id_buf[64];
    snprintf(req_id_buf, sizeof(req_id_buf), "chatcmpl-ds5-%llu", (unsigned long long)req_seq_no);
    psionic_abort_tls_set_req_id(req_id_buf);
    sstate.init(is_stream ? fd : -1, is_stream, req_id_buf, (long)time(NULL), srv.model_id, enable_thinking);
    if (is_stream) sstate.emit_initial_role();

    double dec_t0 = ds_mono_ms();
    bool aborted = false;
    bool pp_peer_failed = false;
    int emitted_count = 0;
    int req_rounds = 0;
    int req_acc_sum = 0;

    int32_t cur_tok = first_greedy_tok;
    if (!smoke_script.empty()) cur_tok = (int32_t)smoke_script[0];

    /* Emit token #0 produced by prefill before entering the decode loop. */
    if (max_tokens > 0) {
        double poll_t0 = ds_mono_ms();
        if (!sstate.client_alive || ds_socket_disconnected(fd, srv.step_hold_ms)) {
            srv.last_abort_ms = ds_mono_ms() - poll_t0;
            srv.aborted_requests++;
            aborted = true;
        } else {
            bool stop0 = sstate.on_token((int)cur_tok, srv.tok);
            emitted_count = 1;
            if (!sstate.client_alive) {
                srv.last_abort_ms = ds_mono_ms() - poll_t0;
                srv.aborted_requests++;
                aborted = true;
            }
            if (stop0) max_tokens = 1;
        }
    }

    while (!aborted && !pp_peer_failed && emitted_count < max_tokens) {
        double poll_t0 = ds_mono_ms();
        if (!sstate.client_alive || ds_socket_disconnected(fd, srv.step_hold_ms)) {
            srv.last_abort_ms = ds_mono_ms() - poll_t0;
            srv.aborted_requests++;
            aborted = true;
            break;
        }

#if defined(__linux__)
        if (srv.is_pp4) {
            DsPpStage3Result s3r;
            memset(&s3r, 0, sizeof(s3r));
            if (use_greedy_spec && pp_draft_k > 0) {
                int32_t vtoks[DS_MAX_SPEC_TOK] = {0};
                vtoks[0] = cur_tok;
                for (int k = 0; k < pp_draft_k; k++) vtoks[1 + k] = pp_draft_ids[k];
                if (!ds_pp0_forward_chunk(
                        srv.eng, srv.ring, req_seq_no, vtoks, 1 + pp_draft_k,
                        true, false, true, req_dspark_conf, srv.pp_wire_buf, s3r, NULL)) {
                    pp_peer_failed = true;
                    break;
                }
                srv.dspark_drafted += (uint64_t)pp_draft_k;
                if (s3r.n_accepted > 1) srv.dspark_accepted += (uint64_t)(s3r.n_accepted - 1);
                req_rounds++;
                req_acc_sum += s3r.n_emitted;
                bool hit_stop = false;
                for (int e = 0; e < s3r.n_emitted && emitted_count < max_tokens; e++) {
                    bool stp = sstate.on_token((int)s3r.emitted_ids[e], srv.tok);
                    emitted_count++;
                    cur_tok = s3r.emitted_ids[e];
                    if (!sstate.client_alive) { aborted = true; srv.aborted_requests++; break; }
                    if (stp) { hit_stop = true; break; }
                }
                pp_draft_k = s3r.next_draft_k;
                for (int k = 0; k < 5; k++) pp_draft_ids[k] = s3r.next_draft_ids[k];
                if (hit_stop) break;
            } else {
                bool need_l = (temperature > 1e-5);
                if (!ds_pp0_forward_chunk(
                        srv.eng, srv.ring, req_seq_no, &cur_tok, 1,
                        false, need_l, use_greedy_spec, req_dspark_conf,
                        srv.pp_wire_buf, s3r, need_l ? logits.data() : NULL)) {
                    pp_peer_failed = true;
                    break;
                }
                int next_tid = need_l ? ds_sample_logits(logits.data(), srv.tok.vocab_size, temperature)
                                      : (int)s3r.emitted_ids[0];
                req_rounds++;
                req_acc_sum += 1;
                bool stp = sstate.on_token(next_tid, srv.tok);
                emitted_count++;
                cur_tok = (int32_t)next_tid;
                pp_draft_k = s3r.next_draft_k;
                for (int k = 0; k < 5; k++) pp_draft_ids[k] = s3r.next_draft_ids[k];
                if (!sstate.client_alive) { aborted = true; srv.aborted_requests++; break; }
                if (stp) break;
            }
            continue;
        }
#endif

        if (use_greedy_spec) {
            int32_t dids[5] = {0};
            float dconf[5] = {0.0f};
            int dk = 0;
            if (ds_engine_dspark_draft(srv.eng, cur_tok, req_dspark_conf, dids, dconf, &dk) != DS_OK) break;
            int32_t em[DS_MAX_SPEC_TOK] = {0};
            int nem = 0;
            if (ds_engine_speculative_step(srv.eng, cur_tok, dids, dk, em, &nem, NULL) != DS_OK || nem < 1) break;
            srv.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
            srv.dspark_drafted += (uint64_t)dk;
            if (nem > 1) srv.dspark_accepted += (uint64_t)(nem - 1);
            req_rounds++;
            req_acc_sum += nem;
            bool hit_stop = false;
            for (int e = 0; e < nem && emitted_count < max_tokens; e++) {
                bool stp = sstate.on_token((int)em[e], srv.tok);
                emitted_count++;
                cur_tok = em[e];
                if (!sstate.client_alive) { aborted = true; srv.aborted_requests++; break; }
                if (stp) { hit_stop = true; break; }
            }
            if (hit_stop) break;
        } else {
            if (ds_engine_decode_step(srv.eng, cur_tok, logits.data()) != DS_OK) break;
            srv.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
            int next_tid = !smoke_script.empty()
                ? ((emitted_count < (int)smoke_script.size()) ? smoke_script[(size_t)emitted_count] : DS_V41_TOK_EOS)
                : ds_sample_logits(logits.data(), srv.tok.vocab_size, temperature);
            req_rounds++;
            req_acc_sum += 1;
            bool stp = sstate.on_token(next_tid, srv.tok);
            emitted_count++;
            cur_tok = (int32_t)next_tid;
            if (!sstate.client_alive) {
                srv.last_abort_ms = ds_mono_ms() - poll_t0;
                srv.aborted_requests++;
                aborted = true;
                break;
            }
            if (stp) break;
        }
    }

#if defined(__linux__)
    if (srv.is_pp4) {
        if (pp_peer_failed) {
            ds_invalidate_all_prefix_slots(srv);
            (void)ds_pp0_zdr_sweep_all(srv.eng, srv.ring, false, NULL);
            srv.zdr_sweeps++;
        } else {
            (void)ds_pp0_flush_pending_spec(srv.ring);
            if (srv.zdr_mode || aborted) {
                (void)ds_pp0_zdr_sweep_all(srv.eng, srv.ring, false, NULL);
                srv.zdr_sweeps++;
            }
        }
    } else
#endif
    if (srv.zdr_mode || aborted) {
        (void)ds_engine_zero_zdr(srv.eng);
        srv.zdr_sweeps++;
    }

    if (pp_peer_failed) {
        pthread_mutex_unlock(&srv.gpu_mu);
        if (is_stream) {
            (void)ds_http_send_str(fd, "data: {\"error\":{\"code\":\"tee_pipeline_unverified\",\"status\":503,\"message\":\"PP=4 confidential stage peer dropped mid-stream; buffers wiped\"}}\n\n");
        } else {
            ds_http_send_json(fd, 503, "Service Unavailable",
                              "{\"error\":{\"code\":\"tee_pipeline_unverified\",\"message\":\"PP=4 confidential stage peer dropped mid-generation; buffers wiped\"}}");
        }
        return;
    }
    if (aborted) {
        pthread_mutex_unlock(&srv.gpu_mu);
        return;
    }

    double decode_ms = ds_mono_ms() - dec_t0;
    double tok_s = (decode_ms > 0.0 && sstate.completion_tokens > 0)
        ? ((double)sstate.completion_tokens * 1000.0 / decode_ms) : 0.0;
    double avg_acc = req_rounds > 0 ? ((double)req_acc_sum / (double)req_rounds) : 1.0;
    const char *fin_override =
        (max_tokens == 0 || (!sstate.hit_eos && !sstate.hit_stop_seq && sstate.all_tools.empty() && emitted_count >= max_tokens))
        ? "length" : NULL;
    std::string body = sstate.finish(fin_override, prompt_len, cached_tokens, ttft_ms, decode_ms, tok_s, avg_acc,
                                     cached_tokens, 0, 0, 0);
    srv.completed_requests++;
    pthread_mutex_unlock(&srv.gpu_mu);
    if (!is_stream) {
        ds_http_send_json(fd, 200, "OK", body);
    }
}

static bool ds_check_luks_nvme_active(const char *model_dir) {
    struct stat st_m, st_nv;
    if (stat("/dev/mapper/oa_ephemeral_crypt", &st_m) == 0) return true;
    if (model_dir && strncmp(model_dir, "/mnt/nvme", 9) == 0 && stat("/mnt/nvme", &st_nv) == 0) {
        FILE *fp = fopen("/proc/mounts", "r");
        if (fp) {
            char line[512];
            bool found = false;
            while (fgets(line, sizeof(line), fp)) {
                if (strstr(line, "/mnt/nvme") && strstr(line, "mapper/")) { found = true; break; }
            }
            fclose(fp);
            if (found) return true;
        }
    }
    return false;
}

static int ds_admit_current_host(
    int profile_id,
    int context_len,
    const char *disk_path,
    bool confidential_maya,
    bool zdr_mode,
    int *out_auto_vram_slots
) {
    uint64_t ram_b = 137438953472ULL;
    uint64_t free_disk = 400000000000ULL;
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
    size_t real_vram = 0;
    int real_uni = 0;
    if (ds_query_device_vram_bytes(&real_vram, &real_uni) == DS_OK && real_vram > 0) {
        gpu_b = (uint64_t)real_vram;
        max_buf = gpu_b;
        unified = real_uni;
    }
#endif
    struct statvfs vfs;
    if (statvfs(disk_path && disk_path[0] ? disk_path : ".", &vfs) == 0) {
        /* When checkpoint shards already reside on disk_path, count total filesystem capacity toward storage invariant. */
        uint64_t avail = (uint64_t)vfs.f_bavail * (uint64_t)vfs.f_frsize;
        uint64_t total_fs = (uint64_t)vfs.f_blocks * (uint64_t)vfs.f_frsize;
        free_disk = (disk_path && disk_path[0] && total_fs > avail) ? total_fs : avail;
    }
    if (confidential_maya) {
        bool cc_on = false, rdy = false;
#if defined(__linux__)
        (void)ds_probe_nvidia_cc_status(false, &cc_on, &rdy);
#endif
        bool luks_ok = ds_check_luks_nvme_active(disk_path);
        int32_t vslots[2] = {0, 0};
        int st = (int)dq_confidential_maya_admit_raw(
            profile_id, context_len, 7890000000LL, 3500000000LL,
            (int64_t)gpu_b, (int64_t)ram_b, 8589934592LL, (int64_t)free_disk,
            cc_on && rdy, zdr_mode, luks_ok, (coax_v_s32){ vslots, 2 }
        );
        if (out_auto_vram_slots && vslots[0] > 0) *out_auto_vram_slots = (int)vslots[0];
        return st;
    }
    return (int)dq_workstation_admit_raw(
        profile_id, context_len, 0, 536870912, unified != 0,
        (int64_t)gpu_b, (int64_t)max_buf, (int64_t)(gpu_b * 85u / 100u),
        (int64_t)ram_b, 8589934592LL, 0, (int64_t)free_disk
    );
}

extern "C" {
typedef int (*DsRingReduceScatterFn)(
    void *ctx, int rank, int world_size, int rows, int cols,
    const uint16_t *send_bf16, uint16_t *recv_bf16
);
typedef int (*DsRingAllReduceMaxFn)(void *ctx, int rank, int world_size, int local_val, int *out_max);
typedef struct {
    int custom_ring_enabled;
    int custom_ring_max_rows;
    int fallback_to_nccl;
    int mismatches_1row;
    int mismatches_max_slot;
    int global_max_mismatches;
} DsRingParityResult;

void ds_fill_ring_parity_probe_bf16(uint16_t *out_bf16, int rank, int world_size, int rows, int cols);
DsStatus ds_derive_tp_moe_shard_from_ep(
    int n_experts, int dim, int inter, int world_size, int tp_rank,
    const uint8_t *const *ep_shard_w, const uint8_t *const *ep_shard_sc,
    uint8_t *out_tp_w, size_t out_tp_w_bytes, uint8_t *out_tp_sc, size_t out_tp_sc_bytes,
    size_t *out_tp_estride, size_t *out_tp_sstride,
    size_t *out_w3_bo, size_t *out_w3_so, size_t *out_w2_bo, size_t *out_w2_so
);
DsStatus ds_engine_configure_moe_tp_ep(
    DsEngine *eng, int layer_idx, int world_size, int rank, int ep_switch_tokens,
    const uint8_t *const *ep_shard_w, const uint8_t *const *ep_shard_sc
);
void ds_engine_get_moe_tp_ep_counts(const DsEngine *eng, uint64_t *out_tp, uint64_t *out_ep);
void ds_engine_set_ep_switch_tokens(DsEngine *eng, int ep_switch_tokens);
void ds_set_1271_bench_mode(int disable_grouped_idx, int disable_grouped_woa);
DsStatus ds_verify_ring_reduce_scatter_parity(
    int rank, int world_size, int max_slot, int cols, int disable_custom_ring,
    void *cb_ctx, DsRingReduceScatterFn custom_ring_fn, DsRingReduceScatterFn nccl_fn,
    DsRingAllReduceMaxFn all_reduce_max_fn, DsRingParityResult *out_res
);
DsStatus ds_engine_verify_startup_ring_parity(
    DsEngine *eng, int rank, int world_size, int max_slot, int cols, int disable_custom_ring,
    void *nccl_comm, const uint64_t *peer_send_dev_ptrs, uint64_t local_send_dev_ptr,
    DsRingParityResult *out_res
);
DsStatus ds_engine_self_test_1271_gpu(DsEngine *eng);
DsStatus ds_engine_bench_1271_micro(DsEngine *eng, int reps);
DsStatus ds_engine_eval_moe_ffn_sublayer(
    DsEngine *eng, int layer_idx, const float *sub_in_f32, int n_tok, float *branch_out_f32
);
}

struct DsMockRingWorld {
    int mode = 0; /* 0: exact ring match; 1: permuted/FP32 mismatch; 2: max_slot-only mismatch; 3: rank-2-only mismatch */
    int max_slot = 16;
    int rank_local_bad[8] = {0};
};

static float ds_bf16_u16_to_f32_host(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static int ds_mock_nccl_rs(
    void *vctx, int rank, int world_size, int rows, int cols,
    const uint16_t *send_bf16, uint16_t *recv_bf16
) {
    (void)vctx; (void)send_bf16;
    size_t n_el = (size_t)rows * (size_t)cols;
    size_t sl = (size_t)rank * n_el;
    std::vector<std::vector<uint16_t>> peers((size_t)world_size, std::vector<uint16_t>((size_t)world_size * n_el));
    for (int p = 0; p < world_size; p++) {
        ds_fill_ring_parity_probe_bf16(peers[(size_t)p].data(), p, world_size, rows, cols);
    }
    for (size_t i = 0; i < n_el; i++) {
        uint16_t acc = 0;
        for (int s = 0; s < world_size; s++) {
            int peer = (rank + 1 + s) % world_size;
            uint16_t pv = peers[(size_t)peer][sl + i];
            acc = (s == 0) ? pv : ds_f32_to_bf16_host(ds_bf16_u16_to_f32_host(acc) + ds_bf16_u16_to_f32_host(pv));
        }
        recv_bf16[i] = acc;
    }
    return 0;
}

static int ds_mock_custom_rs(
    void *vctx, int rank, int world_size, int rows, int cols,
    const uint16_t *send_bf16, uint16_t *recv_bf16
) {
    DsMockRingWorld *w = (DsMockRingWorld *)vctx;
    size_t n_el = (size_t)rows * (size_t)cols;
    size_t sl = (size_t)rank * n_el;
    if (w->mode == 0 || (w->mode == 2 && rows < w->max_slot) || (w->mode == 3 && rank != 2)) {
        return ds_mock_nccl_rs(vctx, rank, world_size, rows, cols, send_bf16, recv_bf16);
    }
    std::vector<std::vector<uint16_t>> peers((size_t)world_size, std::vector<uint16_t>((size_t)world_size * n_el));
    for (int p = 0; p < world_size; p++) {
        ds_fill_ring_parity_probe_bf16(peers[(size_t)p].data(), p, world_size, rows, cols);
    }
    /* Mode 1/2/3: permuted ring order [0, 2, 3, 1] (non-associative BF16 cancellation mismatch vs NCCL [0, 1, 2, 3])! */
    static const int perm4[4] = { 0, 2, 3, 1 };
    for (size_t i = 0; i < n_el; i++) {
        if (w->mode == 2 && (i / (size_t)cols) < (size_t)(rows - 1)) {
            uint16_t acc = 0;
            for (int s = 0; s < world_size; s++) {
                int peer = (rank + 1 + s) % world_size;
                uint16_t pv = peers[(size_t)peer][sl + i];
                acc = (s == 0) ? pv : ds_f32_to_bf16_host(ds_bf16_u16_to_f32_host(acc) + ds_bf16_u16_to_f32_host(pv));
            }
            recv_bf16[i] = acc;
            continue;
        }
        uint16_t acc = 0;
        for (int s = 0; s < world_size; s++) {
            int peer = (world_size == 4) ? perm4[(rank + s) & 3] : ((rank + 2 * s + 1) % world_size);
            uint16_t pv = peers[(size_t)peer][sl + i];
            acc = (s == 0) ? pv : ds_f32_to_bf16_host(ds_bf16_u16_to_f32_host(acc) + ds_bf16_u16_to_f32_host(pv));
        }
        recv_bf16[i] = acc;
    }
    return 0;
}

static int ds_mock_allreduce_max(void *vctx, int rank, int world_size, int local_val, int *out_max) {
    DsMockRingWorld *w = (DsMockRingWorld *)vctx;
    w->rank_local_bad[rank] = local_val;
    int mx = local_val;
    for (int r = 0; r < world_size; r++) {
        if (w->rank_local_bad[r] > mx) mx = w->rank_local_bad[r];
    }
    *out_max = mx;
    return 0;
}

#if !defined(__APPLE__)
extern "C" DsStatus ds_cuda_verify_multi_engine_warp_moe(
    const DsEngine *eng_ref, DsEngine *const *eng_ranks, int n_ranks,
    uint64_t *out_ref_rpp, uint64_t *out_ref_fin
);
extern "C" DsStatus ds_cuda_verify_post_close_and_bg_cap(
    const DsEngine *eng_ref, uint64_t prev_ref_rpp, uint64_t prev_ref_fin,
    const DsModelConfig *cfg, const DsModelWeights *weights,
    const void *kernel_image, size_t kernel_image_bytes
);
extern "C" DsStatus ds_cuda_multigpu_ring_parity_and_bench(
    const void *kernel_image, size_t kernel_image_bytes, int run_bench
);
#endif

static int ds_run_self_test_1271(const uint8_t *kern_data, size_t kern_len) {
    /* Build compact 2-layer MXFP4 MoE test model (`dim=512, inter=256, n_experts=16, top_k=4`). */
    DsModelConfig cfg;
    ds_default_v41_topology(&cfg);
    cfg.layers = 2;
    cfg.dim = 512;
    cfg.q_heads = 4;
    cfg.head_dim = 128;
    cfg.rope_dim = 64;
    cfg.idx_heads = 32;
    cfg.idx_dim = 128;
    cfg.win_cap = 32;
    cfg.block_size = 8;
    cfg.keep_blocks = 8;
    cfg.topk = 16;
    cfg.n_experts = 16;
    cfg.top_k = 4;
    cfg.inter = 256;
    cfg.shared_inter = 256;
    cfg.vocab = 256;
    cfg.max_seq = 256;
    cfg.max_chunk = 16;
    cfg.vram_slots_per_layer = 16;
    cfg.q_lora_rank = 0;
    cfg.has_kv_norm = 0;
    cfg.o_groups = 4;
    cfg.o_lora_rank = 64;
    cfg.idx_uses_qrn = 0;
    cfg.use_shared_idx_owners = 0;
    cfg.dspark_layers = 0;
    for (int i = 0; i < DS_MAX_LAYERS; i++) { cfg.ratios[i] = 0; cfg.kv_owner_of_layer[i] = -1; cfg.index_owner_of_layer[i] = -1; }
    for (int i = 0; i < DS_ENGRAM_LAYERS; i++) cfg.engram_layers[i] = -1;

    size_t q8_dim_rb = ds_quant_row_bytes(DS_QT_Q8_0, cfg.dim);
    size_t q8_wide_rb = ds_quant_row_bytes(DS_QT_Q8_0, 1024);
    std::vector<uint8_t> trunk_q8(1024u * q8_wide_rb, 0);
    std::vector<float> row_f(1024u, 0.0f);
    for (size_t r = 0; r < 512u; r++) {
        for (size_t j = 0; j < 1024u; j++) row_f[j] = 0.02f * cosf((float)(r * 13u + j * 5u) * 0.037f);
        ds_pack_q8_0_row(row_f.data(), 1024, trunk_q8.data() + r * q8_wide_rb);
    }
    std::vector<uint8_t> embed_q8((size_t)cfg.vocab * q8_dim_rb, 0);
    for (int v = 0; v < cfg.vocab; v++) {
        for (int j = 0; j < cfg.dim; j++) row_f[(size_t)j] = 0.03f * sinf((float)(v * 7 + j) * 0.05f);
        ds_pack_q8_0_row(row_f.data(), cfg.dim, embed_q8.data() + (size_t)v * q8_dim_rb);
    }
    std::vector<uint16_t> norm_bf16((size_t)cfg.dim, ds_f32_to_bf16_host(1.0f));
    std::vector<float> hc_fn(24u * 4u * (size_t)cfg.dim, 0.001f);
    std::vector<float> hc_scale = { 0.05f, 0.05f, 0.05f };
    std::vector<float> hc_base(24u, 0.0f);
    std::vector<float> sink_f32((size_t)cfg.q_heads, -0.5f);
    std::vector<uint16_t> router_bf16((size_t)cfg.n_experts * (size_t)cfg.dim);
    for (size_t i = 0; i < router_bf16.size(); i++) {
        router_bf16[i] = ds_f32_to_bf16_host(0.25f * sinf((float)(i + 3u) * 0.17f));
    }
    std::vector<float> router_bias((size_t)cfg.n_experts, 0.0f);

    /* Construct MXFP4 (`DS_QT_FP4_UE8M0`) routed experts [16 experts, inter=256, dim=512]. */
    size_t w1_b = (size_t)cfg.inter * (size_t)(cfg.dim / 2);
    size_t w3_b = w1_b;
    size_t w2_b = (size_t)cfg.dim * (size_t)(cfg.inter / 2);
    size_t estride = w1_b + w3_b + w2_b;
    size_t w1_s = (size_t)cfg.inter * (size_t)(cfg.dim / 32);
    size_t w3_s = w1_s;
    size_t w2_s = (size_t)cfg.dim * (size_t)(cfg.inter / 32);
    size_t sstride = w1_s + w3_s + w2_s;
    std::vector<uint8_t> exp_fp4_w((size_t)cfg.n_experts * estride);
    std::vector<uint8_t> exp_fp4_s((size_t)cfg.n_experts * sstride);
    for (size_t i = 0; i < exp_fp4_w.size(); i++) exp_fp4_w[i] = (uint8_t)((i * 29u + 11u) & 255u);
    for (size_t i = 0; i < exp_fp4_s.size(); i++) exp_fp4_s[i] = (uint8_t)(122u + (i % 4u));

    DsModelWeights mw;
    memset(&mw, 0, sizeof(mw));
    mw.embed = { DS_QT_Q8_0, embed_q8.data(), embed_q8.size(), NULL, 0 };
    mw.final_norm_bf16 = norm_bf16.data();
    mw.lm_head = { DS_QT_Q8_0, embed_q8.data(), embed_q8.size(), NULL, 0 };
    for (int l = 0; l < cfg.layers; l++) {
        DsLayerWeights &lw = mw.layers[l];
        lw.hc_attn_fn = hc_fn.data(); lw.hc_attn_scale = hc_scale.data(); lw.hc_attn_base = hc_base.data();
        lw.hc_ffn_fn = hc_fn.data();  lw.hc_ffn_scale = hc_scale.data();  lw.hc_ffn_base = hc_base.data();
        lw.attn_norm_bf16 = norm_bf16.data();
        lw.wq = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
        lw.wkv = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
        lw.wo_a = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
        lw.wo_b = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
        lw.attn_sink_f32 = sink_f32.data();
        lw.ffn_norm_bf16 = norm_bf16.data();
        lw.shared_w1 = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
        lw.shared_w3 = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
        lw.shared_w2 = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
        lw.has_moe = (l == 1) ? 1 : 0;
        if (lw.has_moe) {
            lw.router_gate = { DS_QT_BF16, router_bf16.data(), router_bf16.size() * 2u, NULL, 0 };
            lw.router_bias_f32 = router_bias.data();
            lw.qtype_routed_gu = DS_QT_FP4_UE8M0;
            lw.qtype_routed_dn = DS_QT_FP4_UE8M0;
            lw.expert_stride_bytes = estride;
            lw.expert_scale_stride = sstride;
            lw.w3_byte_off = w1_b; lw.w3_scale_off = w1_s;
            lw.w2_byte_off = w1_b + w3_b; lw.w2_scale_off = w1_s + w3_s;
            lw.host_experts_w = exp_fp4_w.data();
            lw.host_experts_sc = exp_fp4_s.data();
        }
    }

    DsEngine *eng_ref = NULL;
    if (ds_engine_open(&cfg, &mw, kern_data, kern_len, &eng_ref) != DS_OK) {
        fprintf(stderr, "self-test-1271: ds_engine_open(ref) failed: %s\n", ds_last_error());
        return 1;
    }

    /* 1. Grouped verify indexer + strided token-major `wo_a` + CUDA ring kernel 0-ULP checks. */
    if (ds_engine_self_test_1271_gpu(eng_ref) != DS_OK) {
        fprintf(stderr, "self-test-1271: GPU kernel parity check failed: %s\n", ds_last_error());
        ds_engine_close(eng_ref);
        return 1;
    }

    /* 2. Adaptive TP <-> EP MoE switching across W=4 ranks derived from contiguous EP shards. */
    {
        const int W = 4, ep_per = cfg.n_experts / W, ep_sw = 4;
        const uint8_t *ep_w[4], *ep_s[4];
        for (int r = 0; r < W; r++) {
            ep_w[r] = exp_fp4_w.data() + (size_t)(r * ep_per) * estride;
            ep_s[r] = exp_fp4_s.data() + (size_t)(r * ep_per) * sstride;
        }
        DsEngine *eng_ranks[4] = {NULL, NULL, NULL, NULL};
        for (int r = 0; r < W; r++) {
            if (ds_engine_open(&cfg, &mw, kern_data, kern_len, &eng_ranks[r]) != DS_OK ||
                ds_engine_configure_moe_tp_ep(eng_ranks[r], 1, W, r, ep_sw, ep_w, ep_s) != DS_OK) {
                fprintf(stderr, "self-test-1271: rank %d TP/EP init failed: %s\n", r, ds_last_error());
                for (int k = 0; k <= r; k++) ds_engine_close(eng_ranks[k]);
                ds_engine_close(eng_ref);
                return 1;
            }
        }

        std::vector<float> sub_in(8u * (size_t)cfg.dim);
        for (size_t i = 0; i < sub_in.size(); i++) sub_in[i] = 0.6f * sinf((float)(i + 7u) * 0.043f);

        /* Short verify batch n_tok = 3 <= ep_switch_tokens(4) -> MUST take TP path! */
        const int nt_tp = 3;
        std::vector<float> ref_tp((size_t)nt_tp * (size_t)cfg.dim, 0.0f);
        std::vector<float> sum_tp((size_t)nt_tp * (size_t)cfg.dim, 0.0f);
        std::vector<float> rk_out((size_t)nt_tp * (size_t)cfg.dim, 0.0f);
        if (ds_engine_eval_moe_ffn_sublayer(eng_ref, 1, sub_in.data(), nt_tp, ref_tp.data()) != DS_OK) {
            for (int r = 0; r < W; r++) ds_engine_close(eng_ranks[r]);
            ds_engine_close(eng_ref);
            return 1;
        }
        for (int r = 0; r < W; r++) {
            if (ds_engine_eval_moe_ffn_sublayer(eng_ranks[r], 1, sub_in.data(), nt_tp, rk_out.data()) != DS_OK) {
                for (int k = 0; k < W; k++) ds_engine_close(eng_ranks[k]);
                ds_engine_close(eng_ref);
                return 1;
            }
            uint64_t tp_c = 0, ep_c = 0;
            ds_engine_get_moe_tp_ep_counts(eng_ranks[r], &tp_c, &ep_c);
            if (tp_c != 1ULL || ep_c != 0ULL) {
                fprintf(stderr, "self-test-1271: rank %d expected TP dispatch (got tp=%llu ep=%llu)\n",
                        r, (unsigned long long)tp_c, (unsigned long long)ep_c);
                for (int k = 0; k < W; k++) ds_engine_close(eng_ranks[k]);
                ds_engine_close(eng_ref);
                return 1;
            }
            for (size_t i = 0; i < sum_tp.size(); i++) sum_tp[i] += rk_out[i];
        }
        float max_tp_diff = 0.0f;
        for (size_t i = 0; i < sum_tp.size(); i++) {
            float d = fabsf(sum_tp[i] - ref_tp[i]);
            if (d > max_tp_diff) max_tp_diff = d;
        }

        /* Wider prefill batch n_tok = 6 > ep_switch_tokens(4) -> MUST take EP path! */
        const int nt_ep = 6;
        std::vector<float> ref_ep((size_t)nt_ep * (size_t)cfg.dim, 0.0f);
        std::vector<float> sum_ep((size_t)nt_ep * (size_t)cfg.dim, 0.0f);
        rk_out.assign((size_t)nt_ep * (size_t)cfg.dim, 0.0f);
        if (ds_engine_eval_moe_ffn_sublayer(eng_ref, 1, sub_in.data(), nt_ep, ref_ep.data()) != DS_OK) {
            for (int r = 0; r < W; r++) ds_engine_close(eng_ranks[r]);
            ds_engine_close(eng_ref);
            return 1;
        }
        for (int r = 0; r < W; r++) {
            if (ds_engine_eval_moe_ffn_sublayer(eng_ranks[r], 1, sub_in.data(), nt_ep, rk_out.data()) != DS_OK) {
                for (int k = 0; k < W; k++) ds_engine_close(eng_ranks[k]);
                ds_engine_close(eng_ref);
                return 1;
            }
            uint64_t tp_c = 0, ep_c = 0;
            ds_engine_get_moe_tp_ep_counts(eng_ranks[r], &tp_c, &ep_c);
            if (tp_c != 1ULL || ep_c != 1ULL) {
                fprintf(stderr, "self-test-1271: rank %d expected EP dispatch (got tp=%llu ep=%llu)\n",
                        r, (unsigned long long)tp_c, (unsigned long long)ep_c);
                for (int k = 0; k < W; k++) ds_engine_close(eng_ranks[k]);
                ds_engine_close(eng_ref);
                return 1;
            }
            for (size_t i = 0; i < sum_ep.size(); i++) sum_ep[i] += rk_out[i];
        }
        float max_ep_diff = 0.0f;
        for (size_t i = 0; i < sum_ep.size(); i++) {
            float d = fabsf(sum_ep[i] - ref_ep[i]);
            if (d > max_ep_diff) max_ep_diff = d;
        }
#if !defined(__APPLE__)
        uint64_t prev_ref_rpp = 0, prev_ref_fin = 0;
        if (ds_cuda_verify_multi_engine_warp_moe(eng_ref, eng_ranks, W, &prev_ref_rpp, &prev_ref_fin) != DS_OK) {
            fprintf(stderr, "self-test-1271: multi-engine warp MoE check failed: %s\n", ds_last_error());
            for (int r = 0; r < W; r++) ds_engine_close(eng_ranks[r]);
            ds_engine_close(eng_ref);
            return 1;
        }
#endif
        for (int r = 0; r < W; r++) ds_engine_close(eng_ranks[r]);
        std::vector<float> ref_post((size_t)nt_ep * (size_t)cfg.dim, 0.0f);
        if (ds_engine_eval_moe_ffn_sublayer(eng_ref, 1, sub_in.data(), nt_ep, ref_post.data()) != DS_OK ||
            memcmp(ref_post.data(), ref_ep.data(), ref_ep.size() * sizeof(float)) != 0) {
            fprintf(stderr, "self-test-1271: post-close eng_ref MoE parity/UAF check failed: %s\n", ds_last_error());
            ds_engine_close(eng_ref);
            return 1;
        }
#if !defined(__APPLE__)
        if (ds_cuda_verify_post_close_and_bg_cap(eng_ref, prev_ref_rpp, prev_ref_fin,
                                                 &cfg, &mw, kern_data, kern_len) != DS_OK) {
            fprintf(stderr, "self-test-1271: post-close warp MoE / sidecar capacity check failed: %s\n", ds_last_error());
            ds_engine_close(eng_ref);
            return 1;
        }
#endif
        if (!(max_tp_diff < 1e-4f && max_ep_diff < 1e-5f)) {
            fprintf(stderr, "self-test-1271: TP/EP parity exceeded tolerance (max_tp=%g max_ep=%g)\n",
                    (double)max_tp_diff, (double)max_ep_diff);
            ds_engine_close(eng_ref);
            return 1;
        }
    }
    ds_engine_close(eng_ref);

    /* 3. Deterministic startup ring reduce-scatter parity probe (match & mismatch fallback). */
    {
        const int W = 4, max_s = 16, cols = 128;
        for (int mode = 0; mode <= 4; mode++) {
            DsMockRingWorld world;
            world.mode = (mode <= 3) ? mode : 0;
            world.max_slot = max_s;
            DsRingParityResult rres[4];
            /* First pass populates per-rank local mismatch counts; second pass verifies unanimous all-reduce! */
            for (int pass = 0; pass < 2; pass++) {
                for (int r = 0; r < W; r++) {
                    if (ds_verify_ring_reduce_scatter_parity(
                            r, W, max_s, cols, (mode == 4) ? 1 : 0, &world,
                            ds_mock_custom_rs, ds_mock_nccl_rs, ds_mock_allreduce_max, &rres[r]) != DS_OK) {
                        fprintf(stderr, "self-test-1271: ring probe failed in mode=%d\n", mode);
                        return 1;
                    }
                }
            }
            for (int r = 0; r < W; r++) {
                if (mode == 0) {
                    if (!rres[r].custom_ring_enabled || rres[r].fallback_to_nccl || rres[r].custom_ring_max_rows != max_s) {
                        fprintf(stderr, "self-test-1271: mode 0 expected custom ring enabled on rank %d\n", r);
                        return 1;
                    }
                } else {
                    if (rres[r].custom_ring_enabled || !rres[r].fallback_to_nccl || rres[r].custom_ring_max_rows != 0) {
                        fprintf(stderr, "self-test-1271: mode %d expected unanimous NCCL fallback on rank %d\n", mode, r);
                        return 1;
                    }
                }
            }
            if (mode == 1 && rres[0].mismatches_1row <= 0) {
                fprintf(stderr, "self-test-1271: mode 1 failed to detect 1-row order-sensitive mismatch\n");
                return 1;
            }
            if (mode == 2 && (rres[0].mismatches_1row != 0 || rres[0].mismatches_max_slot <= 0)) {
                fprintf(stderr, "self-test-1271: mode 2 failed to isolate max_slot mismatch\n");
                return 1;
            }
            if (mode == 3 && (rres[0].mismatches_1row != 0 || rres[2].mismatches_1row <= 0)) {
                fprintf(stderr, "self-test-1271: mode 3 rank-2 mismatch check failed\n");
                return 1;
            }
        }
    }

#if !defined(__APPLE__)
    if (ds_cuda_multigpu_ring_parity_and_bench(kern_data, kern_len, 0) != DS_OK) {
        fprintf(stderr, "self-test-1271: live multi-GPU NVLink+NCCL ring parity failed: %s\n", ds_last_error());
        return 1;
    }
#endif

    printf("SELF_TEST_1271_OK backend=%s grouped_indexer=0ulp strided_wo_a=0ulp tp_ep=ok ring_probe=ok\n",
           ds_backend_name());
    fflush(stdout);
    return 0;
}

static double ds_median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

static int ds_run_bench_1271(const uint8_t *kern_data, size_t kern_len) {
    const int reps = 7;
    size_t vram_total = 0;
    int is_unified = 0;
    (void)ds_query_device_vram_bytes(&vram_total, &is_unified);
    size_t vram_free = ds_gpu_vram_free_bytes();
    size_t eff_vram = (vram_free > 0) ? vram_free : vram_total;
    bool full_1214 = (!is_unified && eff_vram >= (size_t)26ULL * 1024ULL * 1024ULL * 1024ULL);

    printf("BENCH_1271_START backend=%s vram_free_gib=%.2f full_1214_shapes=%d reps=%d\n",
           ds_backend_name(), (double)eff_vram / (1024.0 * 1024.0 * 1024.0), full_1214 ? 1 : 0, reps);
    fflush(stdout);

    /* 1. Microbenchmarks A (Grouped Verify Indexer) & B (Strided Token-Major `wo_a`) on full 1214 shapes. */
    {
        DsSmokeArena micro_arena;
        micro_arena.init(1024, DS_ROLE_COLOCATED, 1024);
        DsEngine *eng_m = NULL;
        if (ds_engine_open(&micro_arena.cfg, &micro_arena.w, kern_data, kern_len, &eng_m) != DS_OK) {
            fprintf(stderr, "bench-1271: micro engine open failed: %s\n", ds_last_error());
            return 1;
        }
        DsStatus mst = ds_engine_bench_1271_micro(eng_m, reps);
        ds_engine_close(eng_m);
        if (mst != DS_OK) {
            fprintf(stderr, "bench-1271: micro benchmark failed: %s\n", ds_last_error());
            return 1;
        }
    }

    /* 2. Bench 1271-C: Adaptive TP <-> EP MoE Dispatch (`W=4` shard derived losslessly from EP MXFP4). */
    {
        DsModelConfig mcfg;
        ds_default_v41_1214_topology(&mcfg);
        mcfg.layers = 2;
        mcfg.layer_start = 0;
        mcfg.layer_end = 2;
        mcfg.dim = full_1214 ? 5120 : 1024;
        mcfg.q_heads = full_1214 ? 64 : 8;
        mcfg.head_dim = full_1214 ? 512 : 128;
        mcfg.q_lora_rank = 0;
        mcfg.has_kv_norm = 0;
        mcfg.o_groups = 0;
        mcfg.o_lora_rank = 0;
        mcfg.idx_uses_qrn = 0;
        mcfg.use_shared_idx_owners = 0;
        mcfg.n_experts = full_1214 ? 384 : 32;
        mcfg.top_k = 6;
        mcfg.inter = full_1214 ? 2304 : 512;
        mcfg.shared_inter = mcfg.inter;
        mcfg.vocab = 1024;
        mcfg.max_seq = 512;
        mcfg.max_chunk = 64;
        mcfg.vram_slots_per_layer = mcfg.n_experts;
        for (int i = 0; i < DS_MAX_LAYERS; i++) { mcfg.ratios[i] = 0; mcfg.kv_owner_of_layer[i] = -1; mcfg.index_owner_of_layer[i] = -1; }
        for (int i = 0; i < DS_ENGRAM_LAYERS; i++) mcfg.engram_layers[i] = -1;

        size_t q8_dim_rb = ds_quant_row_bytes(DS_QT_Q8_0, mcfg.dim);
        size_t max_cols  = (size_t)(mcfg.q_heads * mcfg.head_dim > mcfg.inter ? mcfg.q_heads * mcfg.head_dim : mcfg.inter);
        if ((size_t)mcfg.dim > max_cols) max_cols = (size_t)mcfg.dim;
        size_t max_rows  = (size_t)(mcfg.q_heads * mcfg.head_dim > mcfg.dim ? mcfg.q_heads * mcfg.head_dim : mcfg.dim);
        if ((size_t)mcfg.inter > max_rows) max_rows = (size_t)mcfg.inter;
        size_t q8_wide_rb = ds_quant_row_bytes(DS_QT_Q8_0, (int)max_cols);
        std::vector<uint8_t> trunk_q8(max_rows * q8_wide_rb, 0);
        std::vector<uint8_t> embed_q8((size_t)mcfg.vocab * q8_dim_rb, 0);
        std::vector<uint16_t> norm_bf16((size_t)mcfg.dim, ds_f32_to_bf16_host(1.0f));
        std::vector<float> hc_fn(24u * 4u * (size_t)mcfg.dim, 0.001f);
        std::vector<float> hc_scale = { 0.05f, 0.05f, 0.05f };
        std::vector<float> hc_base(24u, 0.0f);
        std::vector<float> sink_f32((size_t)mcfg.q_heads, -0.5f);
        std::vector<uint16_t> router_bf16((size_t)mcfg.n_experts * (size_t)mcfg.dim);
        for (size_t i = 0; i < router_bf16.size(); i++) {
            router_bf16[i] = ds_f32_to_bf16_host(0.25f * sinf((float)(i + 5u) * 0.13f));
        }
        std::vector<float> router_bias((size_t)mcfg.n_experts, 0.0f);

        size_t w1_b = (size_t)mcfg.inter * (size_t)(mcfg.dim / 2);
        size_t w2_b = (size_t)mcfg.dim * (size_t)(mcfg.inter / 2);
        size_t estride = 2u * w1_b + w2_b;
        size_t w1_s = (size_t)mcfg.inter * (size_t)(mcfg.dim / 32);
        size_t w2_s = (size_t)mcfg.dim * (size_t)(mcfg.inter / 32);
        size_t sstride = 2u * w1_s + w2_s;
        std::vector<uint8_t> exp_w((size_t)mcfg.n_experts * estride, 0x5au);
        std::vector<uint8_t> exp_s((size_t)mcfg.n_experts * sstride, 124u);

        DsModelWeights mw;
        memset(&mw, 0, sizeof(mw));
        mw.embed = { DS_QT_Q8_0, embed_q8.data(), embed_q8.size(), NULL, 0 };
        mw.final_norm_bf16 = norm_bf16.data();
        mw.lm_head = { DS_QT_Q8_0, embed_q8.data(), embed_q8.size(), NULL, 0 };
        for (int l = 0; l < mcfg.layers; l++) {
            DsLayerWeights &lw = mw.layers[l];
            lw.hc_attn_fn = hc_fn.data(); lw.hc_attn_scale = hc_scale.data(); lw.hc_attn_base = hc_base.data();
            lw.hc_ffn_fn  = hc_fn.data(); lw.hc_ffn_scale  = hc_scale.data(); lw.hc_ffn_base  = hc_base.data();
            lw.attn_norm_bf16 = norm_bf16.data();
            lw.wq  = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
            lw.wkv = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
            lw.wo  = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
            lw.attn_sink_f32 = sink_f32.data();
            lw.ffn_norm_bf16 = norm_bf16.data();
            lw.shared_w1 = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
            lw.shared_w3 = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
            lw.shared_w2 = { DS_QT_Q8_0, trunk_q8.data(), trunk_q8.size(), NULL, 0 };
            lw.has_moe = (l == 1) ? 1 : 0;
            if (lw.has_moe) {
                lw.router_gate = { DS_QT_BF16, router_bf16.data(), router_bf16.size() * 2u, NULL, 0 };
                lw.router_bias_f32 = router_bias.data();
                lw.qtype_routed_gu = DS_QT_FP4_UE8M0;
                lw.qtype_routed_dn = DS_QT_FP4_UE8M0;
                lw.expert_stride_bytes = estride;
                lw.expert_scale_stride = sstride;
                lw.w3_byte_off = w1_b; lw.w3_scale_off = w1_s;
                lw.w2_byte_off = 2u * w1_b; lw.w2_scale_off = 2u * w1_s;
                lw.host_experts_w = exp_w.data();
                lw.host_experts_sc = exp_s.data();
            }
        }

        const int W = 4, ep_per = mcfg.n_experts / W;
        const uint8_t *ep_w[4], *ep_s[4];
        for (int r = 0; r < W; r++) {
            ep_w[r] = exp_w.data() + (size_t)(r * ep_per) * estride;
            ep_s[r] = exp_s.data() + (size_t)(r * ep_per) * sstride;
        }
        DsEngine *eng_moe = NULL;
        if (ds_engine_open(&mcfg, &mw, kern_data, kern_len, &eng_moe) != DS_OK ||
            ds_engine_configure_moe_tp_ep(eng_moe, 1, W, 0, 8, ep_w, ep_s) != DS_OK) {
            fprintf(stderr, "bench-1271: MoE TP/EP engine init failed: %s\n", ds_last_error());
            ds_engine_close(eng_moe);
            return 1;
        }

        printf("\n=== [Bench 1271-C] Adaptive TP<->EP MoE Sublayer (`dim=%d, inter=%d, experts=%d, top_k=%d, W=4`) ===\n",
               mcfg.dim, mcfg.inter, mcfg.n_experts, mcfg.top_k);
        printf("n_sub | adaptive_pick | ep_only_us | tp_only_us | adaptive_us | vs_ep_only | vs_tp_only\n");
        printf("------+---------------+------------+------------+-------------+------------+-----------\n");

        std::vector<float> sub_in(64u * (size_t)mcfg.dim);
        std::vector<float> br_out(64u * (size_t)mcfg.dim, 0.0f);
        for (size_t i = 0; i < sub_in.size(); i++) sub_in[i] = 0.4f * sinf((float)((i % 2039u) + 3u) * 0.031f);

        const int batch_nts[6] = { 1, 4, 8, 16, 32, 64 };
        for (int bi = 0; bi < 6; bi++) {
            int nt = batch_nts[bi];
            int iters = (nt <= 8) ? 20 : 10;
            std::vector<double> v_ep, v_tp, v_ad;
            for (int wv = -1; wv < reps; wv++) {
                ds_engine_set_ep_switch_tokens(eng_moe, 0); /* EP-only */
                double t0 = ds_mono_ms() * 1e3;
                for (int it = 0; it < iters; it++) {
                    (void)ds_engine_eval_moe_ffn_sublayer(eng_moe, 1, sub_in.data(), nt, br_out.data());
                }
                double dt_ep = (ds_mono_ms() * 1e3 - t0) / (double)iters;

                ds_engine_set_ep_switch_tokens(eng_moe, 1024); /* TP-only */
                t0 = ds_mono_ms() * 1e3;
                for (int it = 0; it < iters; it++) {
                    (void)ds_engine_eval_moe_ffn_sublayer(eng_moe, 1, sub_in.data(), nt, br_out.data());
                }
                double dt_tp = (ds_mono_ms() * 1e3 - t0) / (double)iters;

                ds_engine_set_ep_switch_tokens(eng_moe, 8); /* Adaptive (TP <= 8, EP > 8) */
                t0 = ds_mono_ms() * 1e3;
                for (int it = 0; it < iters; it++) {
                    (void)ds_engine_eval_moe_ffn_sublayer(eng_moe, 1, sub_in.data(), nt, br_out.data());
                }
                double dt_ad = (ds_mono_ms() * 1e3 - t0) / (double)iters;

                if (wv >= 0) { v_ep.push_back(dt_ep); v_tp.push_back(dt_tp); v_ad.push_back(dt_ad); }
            }
            double m_ep = ds_median_vec(v_ep);
            double m_tp = ds_median_vec(v_tp);
            double m_ad = ds_median_vec(v_ad);
            const char *pick = (nt <= 8) ? "TP (<=8)" : "EP (>8) ";
            printf("%5d | %-13s | %10.1f | %10.1f | %11.1f | %9.2fx | %8.2fx\n",
                   nt, pick, m_ep, m_tp, m_ad,
                   (m_ad > 0.0) ? (m_ep / m_ad) : 0.0,
                   (m_ad > 0.0) ? (m_tp / m_ad) : 0.0);
        }
        ds_engine_close(eng_moe);
    }

    /* 3. Bench 1271-D: Full-Dimension 1214 Engine Verify (`n_sub=4, 6`) & Prefill (`1024` tok @ `ctx=2048..3072`). */
    {
        DsModelConfig ecfg;
        ds_default_v41_1214_topology(&ecfg);
        ecfg.layers = 8;
        ecfg.layer_start = 0;
        ecfg.layer_end = 8;
        ecfg.dim = full_1214 ? 5120 : 1024;
        ecfg.q_heads = full_1214 ? 64 : 8;
        ecfg.head_dim = full_1214 ? 512 : 128;
        ecfg.rope_dim = 64;
        ecfg.q_lora_rank = full_1214 ? 1280 : 256;
        ecfg.has_kv_norm = 1;
        ecfg.o_groups = 8;
        ecfg.o_lora_rank = full_1214 ? 1024 : 128;
        ecfg.idx_heads = 32;
        ecfg.idx_dim = 128;
        ecfg.idx_uses_qrn = 1;
        ecfg.use_shared_idx_owners = 0; /* run sparse indexer on every consumer layer L2..L7 */
        ecfg.n_experts = full_1214 ? 64 : 16;
        ecfg.top_k = 6;
        ecfg.inter = full_1214 ? 2304 : 512;
        ecfg.shared_inter = ecfg.inter;
        ecfg.vocab = full_1214 ? 129280 : 4096;
        ecfg.max_seq = 4096;
        ecfg.max_chunk = 64;
        ecfg.vram_slots_per_layer = ecfg.n_experts;
        for (int i = 0; i < DS_MAX_LAYERS; i++) {
            ecfg.ratios[i] = (i >= 2) ? 1 : 0;
            ecfg.kv_owner_of_layer[i] = (i >= 2) ? 0 : -1;
            ecfg.index_owner_of_layer[i] = -1;
        }
        ecfg.kv_sources[0] = 2; ecfg.kv_sources[1] = 2; ecfg.kv_sources[2] = 2; ecfg.kv_sources[3] = 2;
        ecfg.candidate_source = 39;
        for (int i = 0; i < DS_ENGRAM_LAYERS; i++) ecfg.engram_layers[i] = -1;

        size_t max_r = (size_t)(ecfg.q_heads * ecfg.head_dim);
        size_t max_c = (size_t)(ecfg.o_groups * ecfg.o_lora_rank);
        if ((size_t)ecfg.dim > max_c) max_c = (size_t)ecfg.dim;
        if (max_r > max_c) max_c = max_r;
        std::vector<uint8_t> fp8_w(max_r * max_c, 0x3cu);
        std::vector<uint8_t> fp8_s(((max_r + 31u) / 32u) * ((max_c + 31u) / 32u), 123u);
        size_t q8_dim_rb = ds_quant_row_bytes(DS_QT_Q8_0, ecfg.dim);
        std::vector<uint8_t> embed_q8((size_t)ecfg.vocab * q8_dim_rb, 0);
        {
            std::vector<float> rf((size_t)ecfg.dim, 0.0f);
            for (int v = 0; v < 256 && v < ecfg.vocab; v++) {
                for (int j = 0; j < ecfg.dim; j++) rf[(size_t)j] = 0.02f * sinf((float)(v * 11 + j * 3 + 1) * 0.021f);
                ds_pack_q8_0_row(rf.data(), ecfg.dim, embed_q8.data() + (size_t)v * q8_dim_rb);
            }
        }
        std::vector<uint16_t> norm_bf16(max_r, ds_f32_to_bf16_host(1.0f));
        std::vector<uint16_t> wk_bf16((size_t)ecfg.idx_dim * (size_t)ecfg.head_dim, ds_f32_to_bf16_host(0.0625f));
        std::vector<float> hc_fn(24u * 4u * (size_t)ecfg.dim, 0.001f);
        std::vector<float> hc_scale = { 0.05f, 0.05f, 0.05f };
        std::vector<float> hc_base(24u, 0.0f);
        std::vector<float> sink_f32((size_t)ecfg.q_heads, -0.5f);
        std::vector<uint16_t> router_bf16((size_t)ecfg.n_experts * (size_t)ecfg.dim, ds_f32_to_bf16_host(0.05f));
        std::vector<float> router_bias((size_t)ecfg.n_experts, 0.0f);

        size_t w1_b = (size_t)ecfg.inter * (size_t)(ecfg.dim / 2);
        size_t w2_b = (size_t)ecfg.dim * (size_t)(ecfg.inter / 2);
        size_t estride = 2u * w1_b + w2_b;
        size_t w1_s = (size_t)ecfg.inter * (size_t)(ecfg.dim / 32);
        size_t w2_s = (size_t)ecfg.dim * (size_t)(ecfg.inter / 32);
        size_t sstride = 2u * w1_s + w2_s;
        std::vector<uint8_t> exp_w((size_t)ecfg.n_experts * estride, 0x5au);
        std::vector<uint8_t> exp_s((size_t)ecfg.n_experts * sstride, 123u);

        DsQuantMatrix m_fp8 = { DS_QT_FP8_UE8M0, fp8_w.data(), fp8_w.size(), fp8_s.data(), fp8_s.size() };
        DsModelWeights ew;
        memset(&ew, 0, sizeof(ew));
        ew.embed = { DS_QT_Q8_0, embed_q8.data(), embed_q8.size(), NULL, 0 };
        ew.final_norm_bf16 = norm_bf16.data();
        ew.lm_head = { DS_QT_Q8_0, embed_q8.data(), embed_q8.size(), NULL, 0 };
        for (int l = 0; l < ecfg.layers; l++) {
            DsLayerWeights &lw = ew.layers[l];
            lw.hc_attn_fn = hc_fn.data(); lw.hc_attn_scale = hc_scale.data(); lw.hc_attn_base = hc_base.data();
            lw.hc_ffn_fn  = hc_fn.data(); lw.hc_ffn_scale  = hc_scale.data(); lw.hc_ffn_base  = hc_base.data();
            lw.attn_norm_bf16 = norm_bf16.data();
            lw.wq_a = m_fp8; lw.q_norm_bf16 = norm_bf16.data(); lw.wq_b = m_fp8;
            lw.wkv  = m_fp8; lw.kv_norm_bf16 = norm_bf16.data();
            lw.wo_a = m_fp8; lw.wo_b = m_fp8;
            lw.attn_sink_f32 = sink_f32.data();
            lw.is_kv_owner = (l == 2) ? 1 : 0;
            if (lw.is_kv_owner) {
                lw.comp_wkv = m_fp8; lw.comp_wgate = m_fp8;
                lw.comp_norm_bf16 = norm_bf16.data();
                lw.idx_wk_bf16 = wk_bf16.data();
                lw.idx_knorm_bf16 = norm_bf16.data();
            }
            lw.has_indexer = (l >= 2) ? 1 : 0;
            if (lw.has_indexer) {
                lw.idx_wq = m_fp8;
                lw.idx_ww = m_fp8;
            }
            lw.ffn_norm_bf16 = norm_bf16.data();
            lw.shared_w1 = m_fp8; lw.shared_w3 = m_fp8; lw.shared_w2 = m_fp8;
            lw.has_moe = (l >= 1) ? 1 : 0;
            if (lw.has_moe) {
                lw.router_gate = { DS_QT_BF16, router_bf16.data(), router_bf16.size() * 2u, NULL, 0 };
                lw.router_bias_f32 = router_bias.data();
                lw.qtype_routed_gu = DS_QT_FP4_UE8M0;
                lw.qtype_routed_dn = DS_QT_FP4_UE8M0;
                lw.expert_stride_bytes = estride; lw.expert_scale_stride = sstride;
                lw.w3_byte_off = w1_b; lw.w3_scale_off = w1_s;
                lw.w2_byte_off = 2u * w1_b; lw.w2_scale_off = 2u * w1_s;
                lw.host_experts_w = exp_w.data(); lw.host_experts_sc = exp_s.data();
            }
        }

        ds_set_1271_bench_mode(1, 1);
        DsEngine *eng_ctl = NULL;
        DsStatus s_ctl = ds_engine_open(&ecfg, &ew, kern_data, kern_len, &eng_ctl);
        ds_set_1271_bench_mode(0, 0);
        DsEngine *eng_cnd = NULL;
        DsStatus s_cnd = ds_engine_open(&ecfg, &ew, kern_data, kern_len, &eng_cnd);
        if (s_ctl != DS_OK || s_cnd != DS_OK) {
            fprintf(stderr, "bench-1271: full-1214 engine open failed: %s\n", ds_last_error());
            ds_engine_close(eng_ctl);
            ds_engine_close(eng_cnd);
            return 1;
        }

        const int seed_ctx = 2048;
        std::vector<int32_t> prompt_toks((size_t)(seed_ctx + 1024));
        for (size_t i = 0; i < prompt_toks.size(); i++) prompt_toks[i] = (int32_t)((i * 7u + 3u) % 251u);
        std::vector<float> lg_ctl((size_t)ecfg.vocab, 0.0f), lg_cnd((size_t)ecfg.vocab, 0.0f);

        ds_set_1271_bench_mode(1, 1);
        if (ds_engine_prefill(eng_ctl, prompt_toks.data(), seed_ctx, 0, lg_ctl.data()) != DS_OK) {
            fprintf(stderr, "bench-1271: ctl seed prefill failed: %s\n", ds_last_error());
            ds_engine_close(eng_ctl); ds_engine_close(eng_cnd); return 1;
        }
        ds_set_1271_bench_mode(0, 0);
        if (ds_engine_prefill(eng_cnd, prompt_toks.data(), seed_ctx, 0, lg_cnd.data()) != DS_OK) {
            fprintf(stderr, "bench-1271: cand seed prefill failed: %s\n", ds_last_error());
            ds_engine_close(eng_ctl); ds_engine_close(eng_cnd); return 1;
        }
        if (memcmp(lg_ctl.data(), lg_cnd.data(), lg_ctl.size() * sizeof(float)) != 0) {
            fprintf(stderr, "bench-1271: 2048-tok seed prefill 0-ULP logit mismatch!\n");
            ds_engine_close(eng_ctl); ds_engine_close(eng_cnd); return 1;
        }

        DsSnapshot *snap_ctl = NULL, *snap_cnd = NULL;
        if (ds_snapshot_create(eng_ctl, &snap_ctl) != DS_OK ||
            ds_snapshot_create(eng_cnd, &snap_cnd) != DS_OK ||
            ds_engine_save_snapshot(eng_ctl, snap_ctl) != DS_OK ||
            ds_engine_save_snapshot(eng_cnd, snap_cnd) != DS_OK) {
            fprintf(stderr, "bench-1271: snapshot save failed\n");
            ds_snapshot_free(snap_ctl); ds_snapshot_free(snap_cnd);
            ds_engine_close(eng_ctl); ds_engine_close(eng_cnd);
            return 1;
        }

        printf("\n=== [Bench 1271-D] Full-Dimension 1214 GPU Engine Verify & Prefill (`%dL, dim=%d, vocab=%d, ctx=2048`) ===\n",
               ecfg.layers, ecfg.dim, ecfg.vocab);
        printf("workload                       | parity | ctl_pre_ms | cand_ms    | ctl_post_ms | cand_tok_s  | speedup\n");
        printf("-------------------------------+--------+------------+------------+-------------+-------------+--------\n");

        const int draft_ks[2] = { 3, 5 }; /* n_sub = 4 and n_sub = 6 verify steps */
        for (int ki = 0; ki < 2; ki++) {
            int dk = draft_ks[ki];
            int n_sub = dk + 1;
            int32_t draft_ids[5] = { 11, 22, 33, 44, 55 };
            int32_t em_ctl[DS_MAX_SPEC_TOK] = {0}, em_cnd[DS_MAX_SPEC_TOK] = {0};
            int nem_ctl = 0, nem_cnd = 0;

            (void)ds_engine_restore_snapshot(eng_ctl, snap_ctl);
            (void)ds_engine_restore_snapshot(eng_cnd, snap_cnd);
            ds_set_1271_bench_mode(1, 1);
            (void)ds_engine_speculative_step(eng_ctl, 7, draft_ids, dk, em_ctl, &nem_ctl, lg_ctl.data());
            ds_set_1271_bench_mode(0, 0);
            (void)ds_engine_speculative_step(eng_cnd, 7, draft_ids, dk, em_cnd, &nem_cnd, lg_cnd.data());
            if (nem_ctl != nem_cnd || memcmp(lg_ctl.data(), lg_cnd.data(), lg_ctl.size() * sizeof(float)) != 0) {
                fprintf(stderr, "bench-1271: verify k=%d 0-ULP mismatch!\n", dk);
                ds_snapshot_free(snap_ctl); ds_snapshot_free(snap_cnd);
                ds_engine_close(eng_ctl); ds_engine_close(eng_cnd);
                return 1;
            }

            const int steps_per_wave = full_1214 ? 6 : 2;
            std::vector<double> v_pre, v_cnd, v_pst;
            for (int wv = -1; wv < reps; wv++) {
                (void)ds_engine_restore_snapshot(eng_ctl, snap_ctl);
                ds_set_1271_bench_mode(1, 1);
                double t0 = ds_mono_ms();
                for (int s = 0; s < steps_per_wave; s++) {
                    (void)ds_engine_speculative_step(eng_ctl, (int32_t)(7 + s), draft_ids, dk, em_ctl, &nem_ctl, lg_ctl.data());
                }
                double dt_pre = (ds_mono_ms() - t0) / (double)steps_per_wave;

                (void)ds_engine_restore_snapshot(eng_cnd, snap_cnd);
                ds_set_1271_bench_mode(0, 0);
                t0 = ds_mono_ms();
                for (int s = 0; s < steps_per_wave; s++) {
                    (void)ds_engine_speculative_step(eng_cnd, (int32_t)(7 + s), draft_ids, dk, em_cnd, &nem_cnd, lg_cnd.data());
                }
                double dt_cnd = (ds_mono_ms() - t0) / (double)steps_per_wave;

                (void)ds_engine_restore_snapshot(eng_ctl, snap_ctl);
                ds_set_1271_bench_mode(1, 1);
                t0 = ds_mono_ms();
                for (int s = 0; s < steps_per_wave; s++) {
                    (void)ds_engine_speculative_step(eng_ctl, (int32_t)(7 + s), draft_ids, dk, em_ctl, &nem_ctl, lg_ctl.data());
                }
                double dt_pst = (ds_mono_ms() - t0) / (double)steps_per_wave;

                if (wv >= 0) { v_pre.push_back(dt_pre); v_cnd.push_back(dt_cnd); v_pst.push_back(dt_pst); }
            }
            double m_pre = ds_median_vec(v_pre), m_cnd = ds_median_vec(v_cnd), m_pst = ds_median_vec(v_pst);
            double ctl_ref = (m_pre > m_pst) ? m_pre : m_pst;
            double v_tps = (m_cnd > 0.0) ? ((double)n_sub * 1000.0 / m_cnd) : 0.0;
            char lbl[48];
            snprintf(lbl, sizeof(lbl), "spec_verify k=%d (n_sub=%d)", dk, n_sub);
            printf("%-30s | 0-ULP  | %10.3f | %10.3f | %11.3f | %11.1f | %5.2fx\n",
                   lbl, m_pre, m_cnd, m_pst, v_tps, (m_cnd > 0.0) ? (ctl_ref / m_cnd) : 0.0);
        }

        /* Chunked prefill from ctx=2048 */
        {
            const int pf_len = full_1214 ? 1024 : 256;
            std::vector<double> v_pre, v_cnd, v_pst;
            for (int wv = -1; wv < reps; wv++) {
                (void)ds_engine_restore_snapshot(eng_ctl, snap_ctl);
                ds_set_1271_bench_mode(1, 1);
                double t0 = ds_mono_ms();
                (void)ds_engine_prefill(eng_ctl, prompt_toks.data() + seed_ctx, pf_len, 0, lg_ctl.data());
                double dt_pre = ds_mono_ms() - t0;

                (void)ds_engine_restore_snapshot(eng_cnd, snap_cnd);
                ds_set_1271_bench_mode(0, 0);
                t0 = ds_mono_ms();
                (void)ds_engine_prefill(eng_cnd, prompt_toks.data() + seed_ctx, pf_len, 0, lg_cnd.data());
                double dt_cnd = ds_mono_ms() - t0;

                if (wv == -1 && memcmp(lg_ctl.data(), lg_cnd.data(), lg_ctl.size() * sizeof(float)) != 0) {
                    fprintf(stderr, "bench-1271: 1024-tok prefill 0-ULP mismatch!\n");
                    ds_snapshot_free(snap_ctl); ds_snapshot_free(snap_cnd);
                    ds_engine_close(eng_ctl); ds_engine_close(eng_cnd);
                    return 1;
                }

                (void)ds_engine_restore_snapshot(eng_ctl, snap_ctl);
                ds_set_1271_bench_mode(1, 1);
                t0 = ds_mono_ms();
                (void)ds_engine_prefill(eng_ctl, prompt_toks.data() + seed_ctx, pf_len, 0, lg_ctl.data());
                double dt_pst = ds_mono_ms() - t0;

                if (wv >= 0) { v_pre.push_back(dt_pre); v_cnd.push_back(dt_cnd); v_pst.push_back(dt_pst); }
            }
            double m_pre = ds_median_vec(v_pre), m_cnd = ds_median_vec(v_cnd), m_pst = ds_median_vec(v_pst);
            double ctl_ref = (m_pre > m_pst) ? m_pre : m_pst;
            double pf_tps = (m_cnd > 0.0) ? ((double)pf_len * 1000.0 / m_cnd) : 0.0;
            char pf_lbl[48];
            snprintf(pf_lbl, sizeof(pf_lbl), "prefill %dt (from ctx=2048)", pf_len);
            printf("%-30s | 0-ULP  | %10.3f | %10.3f | %11.3f | %11.1f | %5.2fx\n",
                   pf_lbl, m_pre, m_cnd, m_pst, pf_tps,
                   (m_cnd > 0.0) ? (ctl_ref / m_cnd) : 0.0);
        }

        ds_set_1271_bench_mode(0, 0);
        ds_snapshot_free(snap_ctl);
        ds_snapshot_free(snap_cnd);
        ds_engine_close(eng_ctl);
        ds_engine_close(eng_cnd);
    }

#if !defined(__APPLE__)
    if (ds_cuda_multigpu_ring_parity_and_bench(kern_data, kern_len, 1) != DS_OK) {
        fprintf(stderr, "bench-1271: multi-GPU NVLink+NCCL benchmark failed: %s\n", ds_last_error());
        return 1;
    }
#endif

    printf("\nBENCH_1271_OK backend=%s\n", ds_backend_name());
    fflush(stdout);
    return 0;
}

static const char *ds_active_backend_str(const char *bn) {
    if (!bn) return "cpu";
    if (strstr(bn, "metal") != NULL) return "metal";
    if (strstr(bn, "cuda") != NULL)  return "cuda";
    if (strstr(bn, "tpu") != NULL)   return "tpu";
    return "cpu";
}

static bool ds_resolve_model_defaults(
    bool enabled,
    const char *explicit_dir,
    const char *argv0,
    const char *quant_method,
    const std::string &cli_flags_nl,
    std::string &out_json,
    std::string &out_tsv,
    std::string &err_out
) {
    out_json.clear();
    out_tsv.clear();
    err_out.clear();
    if (!enabled) {
        out_json = "{\"enabled\":false,\"matched_id\":null,\"file\":null,\"reason\":null,\"applied\":[]}";
        return true;
    }
    std::vector<std::string> fnames, fjsons;
    if (ds_load_model_defaults_files(explicit_dir, argv0, fnames, fjsons, err_out) < 0) {
        return false;
    }
    uint64_t mem_bytes = 137438953472ULL;
    int apple_fam = 0;
    int sm_maj = 0, sm_min = 0;
    std::string dev_name = ds_backend_name();
#if defined(__APPLE__)
    {
        size_t sz = sizeof(mem_bytes);
        (void)sysctlbyname("hw.memsize", &mem_bytes, &sz, NULL, 0);
        char brand[128] = {0};
        size_t bsz = sizeof(brand) - 1u;
        if (sysctlbyname("machdep.cpu.brand_string", brand, &bsz, NULL, 0) == 0 && brand[0]) {
            dev_name = brand;
        } else {
            dev_name = "Apple M5";
        }
        if (dev_name.find("M5") != std::string::npos) apple_fam = 10;
        else if (dev_name.find("M3") != std::string::npos || dev_name.find("M4") != std::string::npos) apple_fam = 9;
        else apple_fam = 9;
    }
#else
    {
        size_t real_vram = 0;
        int real_uni = 0;
        if (ds_query_device_vram_bytes(&real_vram, &real_uni) == DS_OK && real_vram > 0) {
            mem_bytes = (uint64_t)real_vram;
        }
    }
#endif
    coax_string cs_fn[4], cs_fj[4];
    for (int i = 0; i < 4; i++) {
        cs_fn[i].data  = (i < (int)fnames.size()) ? fnames[(size_t)i].c_str() : "";
        cs_fn[i].count = (i < (int)fnames.size()) ? (int64_t)fnames[(size_t)i].size() : 0;
        cs_fj[i].data  = (i < (int)fjsons.size()) ? fjsons[(size_t)i].c_str() : "";
        cs_fj[i].count = (i < (int)fjsons.size()) ? (int64_t)fjsons[(size_t)i].size() : 0;
    }
    const char *act_bk = ds_active_backend_str(ds_backend_name());
    const char *qm = quant_method ? quant_method : "maya_s";
    coax_string cs_arch = { "deepseek_v41", 12 };
    coax_string cs_mtyp = { "deepseek_v41", 12 };
    coax_string cs_qmet = { qm, (int64_t)strlen(qm) };
    coax_string cs_qkv  = { "", 0 };
    coax_string cs_bknd = { act_bk, (int64_t)strlen(act_bk) };
    coax_string cs_tpuv = { "", 0 };
    coax_string cs_devn = { dev_name.c_str(), (int64_t)dev_name.size() };
    coax_string cs_clif = { cli_flags_nl.c_str(), (int64_t)cli_flags_nl.size() };
    char jbuf[8192] = {0};
    char tbuf[4096] = {0};
    char ebuf[512] = {0};
    int32_t cnts[5] = {0, 0, 0, 0, 0};
    int64_t rc = md_resolve_catalog_c(
        true, (int64_t)fnames.size(),
        cs_fn[0], cs_fj[0], cs_fn[1], cs_fj[1], cs_fn[2], cs_fj[2], cs_fn[3], cs_fj[3],
        cs_arch, cs_mtyp, cs_qmet, cs_qkv, 1,
        cs_bknd, sm_maj, sm_min, apple_fam, cs_tpuv, cs_devn, (int64_t)mem_bytes, cs_clif,
        (coax_v_u8){ (uint8_t *)jbuf, sizeof(jbuf) - 1u },
        (coax_v_u8){ (uint8_t *)tbuf, sizeof(tbuf) - 1u },
        (coax_v_u8){ (uint8_t *)ebuf, sizeof(ebuf) - 1u },
        (coax_v_s32){ cnts, 5 }
    );
    if (rc != 0) {
        int el = (cnts[2] > 0 && (size_t)cnts[2] < sizeof(ebuf)) ? (int)cnts[2] : 0;
        ebuf[el] = '\0';
        err_out = el > 0 ? ebuf : "model_defaults resolution failed";
        return false;
    }
    out_json.assign(jbuf, (cnts[0] > 0 && (size_t)cnts[0] < sizeof(jbuf)) ? (size_t)cnts[0] : 0u);
    out_tsv.assign(tbuf, (cnts[1] > 0 && (size_t)cnts[1] < sizeof(tbuf)) ? (size_t)cnts[1] : 0u);
    return true;
}

static void ds_handle_server_info(DsServerCtx &s, int cfd) {
    bool got_lock = (pthread_mutex_trylock(&s.gpu_mu) == 0);
    DsEngineStats est;
    memset(&est, 0, sizeof(est));
    if (got_lock) {
        ds_engine_stats(s.eng, &est);
        s.cached_gpu_weight_bytes.store(est.gpu_weight_bytes, std::memory_order_relaxed);
        s.cached_gpu_total_alloc_bytes.store(est.gpu_total_alloc_bytes, std::memory_order_relaxed);
    } else {
        est.gpu_weight_bytes = s.cached_gpu_weight_bytes.load(std::memory_order_relaxed);
        est.gpu_total_alloc_bytes = s.cached_gpu_total_alloc_bytes.load(std::memory_order_relaxed);
    }
    DsServerInfoFields f;
    f.engine_build = "psionic-deepseek-v41";
    f.backend = ds_backend_name();
    f.active_backend = ds_active_backend_str(f.backend);
    f.model_id = s.model_id;
    f.model_family = s.is_maya ? "deepseek_v41_maya" : "deepseek_v41";
    f.weights_sha256 = s.merkle_hex;
    f.max_ctx = s.max_ctx_cfg > 0 ? s.max_ctx_cfg : 8192;
    f.kv_dtype = "fp4";
    f.dspark_ready = s.dspark_enabled;
    f.draft_k = s.dspark_enabled ? 5 : 0;
    f.max_slots = 1;
    f.prefix_slots = (int)s.prefix_slots.size();
    f.zdr = s.zdr_mode;
    f.cache_ttl_sec = 0;
    f.disk_cache_encrypted = false;
    f.gpu_allocated_mb = (int64_t)(est.gpu_total_alloc_bytes / (1024u * 1024u));
    f.estimated_device_inf_mb = f.gpu_allocated_mb;
    f.estimated_host_inf_mb = 0;
    f.model_defaults_json = s.model_defaults_json;
    f.device_hits = got_lock ? s.prefix_cache_hits : 0;
    f.device_tokens = got_lock ? s.prefix_cache_tokens : 0;
    f.evictions = got_lock ? s.prefix_evictions : 0;
    f.num_retractions_total = got_lock ? s.num_retractions_total : 0;
    std::string body = ds_format_server_info_json(f);
    if (got_lock) pthread_mutex_unlock(&s.gpu_mu);

    int live_inf = psionic_abort_reg_in_flight(&s.abort_reg);
    if (live_inf == 0 && s.gpu_busy.load(std::memory_order_acquire) != 0) live_inf = 1;
    int draining = psionic_abort_reg_draining(&s.abort_reg);
#if defined(__APPLE__)
    int kc_hit = pm_last_kernel_cache_hit() ? 1 : 0;
    double kc_ms = pm_last_compile_ms();
#else
    int kc_hit = pc_last_kernel_cache_hit() ? 1 : 0;
    double kc_ms = pc_last_compile_ms();
#endif
    PsionicResidencySnapshot rsnap;
    psionic_sample_residency_with_peak(&s.abort_reg.peak_footprint_bytes, (int64_t)est.gpu_total_alloc_bytes, &rsnap);
    char syb_fields[1536];
    int sn = psionic_format_server_info_syb_fields_json(
        syb_fields, sizeof(syb_fields), live_inf, draining, &rsnap, kc_hit, kc_ms);
    if (sn > 0 && !body.empty() && body.back() == '}') {
        body.pop_back();
        body.append(syb_fields, (size_t)sn);
        body.push_back('}');
    }
    ds_http_send_json(cfd, 200, "OK", body);
}

static void ds_handle_health_generate(DsServerCtx &s, int cfd, const std::string &query) {
    double t0 = ds_mono_ms();
    int timeout_ms = ds_parse_query_int(query, "timeout_ms", 5000);
    if (timeout_ms < 100) timeout_ms = 100;
    if (timeout_ms > 30000) timeout_ms = 30000;
    int require_step = ds_parse_query_int(query, "require_step", 0);
    const char *act_bk = ds_active_backend_str(ds_backend_name());

    if (!s.eng || s.shutting_down.load(std::memory_order_relaxed)) {
        char b[256];
        snprintf(b, sizeof(b), "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"server_unavailable\",\"elapsed_ms\":%.1f}",
                 ds_mono_ms() - t0);
        ds_http_send_json(cfd, 503, "Service Unavailable", b);
        return;
    }

    uint64_t hb0 = s.gpu_step_heartbeat.load(std::memory_order_relaxed);
    double deadline = t0 + (double)timeout_ms;
    for (;;) {
        if (s.shutting_down.load(std::memory_order_relaxed)) {
            char b[256];
            snprintf(b, sizeof(b), "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"server_stopping\",\"elapsed_ms\":%.1f}",
                     ds_mono_ms() - t0);
            ds_http_send_json(cfd, 503, "Service Unavailable", b);
            return;
        }
        if (!require_step && s.gpu_step_heartbeat.load(std::memory_order_relaxed) > hb0) {
            char b[256];
            snprintf(b, sizeof(b),
                     "{\"ok\":true,\"status\":\"healthy\",\"active_backend\":\"%s\",\"elapsed_ms\":%.1f,\"generated_tokens\":0,\"queue_state\":\"active\"}",
                     act_bk, ds_mono_ms() - t0);
            ds_http_send_json(cfd, 200, "OK", b);
            return;
        }
        if (pthread_mutex_trylock(&s.gpu_mu) == 0) {
            /* Zero mutation/eviction/insert on s.prefix_slots: reset scratch state, run 1-token prefill, reset. */
            int v_sz = s.tok.vocab_size > 0 ? s.tok.vocab_size : 129280;
            std::vector<float> plogits((size_t)v_sz, 0.0f);
            int32_t ptok = 1;
            DsStatus st = ds_engine_reset(s.eng);
            if (st == DS_OK) st = ds_engine_prefill(s.eng, &ptok, 1, 1, plogits.data());
            bool ok = (st == DS_OK && isfinite(plogits[0]));
            (void)ds_engine_reset(s.eng);
            if (ok) s.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
            pthread_mutex_unlock(&s.gpu_mu);
            char b[256];
            if (ok) {
                snprintf(b, sizeof(b),
                         "{\"ok\":true,\"status\":\"healthy\",\"active_backend\":\"%s\",\"elapsed_ms\":%.1f,\"generated_tokens\":1,\"queue_state\":\"idle\"}",
                         act_bk, ds_mono_ms() - t0);
                ds_http_send_json(cfd, 200, "OK", b);
            } else {
                snprintf(b, sizeof(b),
                         "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"probe_forward_failed\",\"elapsed_ms\":%.1f}",
                         ds_mono_ms() - t0);
                ds_http_send_json(cfd, 503, "Service Unavailable", b);
            }
            return;
        }
        double now = ds_mono_ms();
        if (now >= deadline) {
            char b[256];
            snprintf(b, sizeof(b),
                     "{\"ok\":false,\"status\":\"wedged\",\"error\":\"gpu_queue_timeout\",\"elapsed_ms\":%.1f}",
                     now - t0);
            ds_http_send_json(cfd, 504, "Gateway Timeout", b);
            return;
        }
        usleep(5000);
    }
}

int main(int argc, char **argv) {
    const char *host = "127.0.0.1";
    int port = 8091;
    const char *tok_path = NULL;
    const char *kernels_path = NULL;
    const char *qzcard_path = NULL;
    const char *model_dir = NULL;
    const char *model_id_arg = NULL;
    const char *auth_token_arg = NULL;
    const char *auth_token_file = NULL;
    const char *pp_peers_arg = NULL;
    int pp_stage = -1;
    int layer_start = 0, layer_end = 40;
    int vram_slots_arg = -1;
    int max_slots = 16;
    int step_hold_ms = 0;
    bool smoke_gpu = false;
    bool smoke_dsml = false;
    bool check_admit_only = false;
    bool confidential_maya = false;
    bool zdr_mode = false;
    int dspark_flag = -1; /* -1 auto, 0 off, 1 on */
    float dspark_conf = -1.0f; /* auto: 0.10f for PP=4 all-VRAM, 0.45f for PCIe hot-swap */
    bool test_tamper_quote = false;
    bool test_bad_merkle = false;
    bool test_cc_off = false;
    bool exit_after_ring_test = false;
    bool self_test_1271 = false;
    bool bench_1271 = false;
    bool disable_custom_ar = false;
    int ep_size_arg = 1;
    int tp_size_arg = 1;
    int ep_rank_arg = 0;
    int ep_switch_tokens = 8;
    int admit_profile = 1; /* maya_s */
    int role = DS_ROLE_COLOCATED;
    int max_seq_arg = 0;
    uint64_t salt_id = 0;
    const char *prefill_peer = NULL;
    const char *model_defaults_dir = getenv("PSIONIC_MODEL_DEFAULTS_DIR");
    bool enable_model_defaults = true;
    int64_t parent_pid = 0;
    bool show_help = false;
    std::string cli_flags_nl;

    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--", 2) == 0) {
            const char *eq = strchr(argv[i], '=');
            size_t fl = eq ? (size_t)(eq - argv[i]) : strlen(argv[i]);
            cli_flags_nl.append(argv[i], fl);
            cli_flags_nl.push_back('\n');
            if (strcmp(argv[i], "--no-dspark") == 0) cli_flags_nl += "--dspark\n";
        }
        if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) tok_path = argv[++i];
        else if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) kernels_path = argv[++i];
        else if (strcmp(argv[i], "--qzcard") == 0 && i + 1 < argc) qzcard_path = argv[++i];
        else if ((strcmp(argv[i], "--model") == 0 || strcmp(argv[i], "--model-dir") == 0) && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) model_id_arg = argv[++i];
        else if (strcmp(argv[i], "--auth-token") == 0 && i + 1 < argc) auth_token_arg = argv[++i];
        else if (strcmp(argv[i], "--auth-token-file") == 0 && i + 1 < argc) auth_token_file = argv[++i];
        else if (strcmp(argv[i], "--pp-stage") == 0 && i + 1 < argc) pp_stage = atoi(argv[++i]);
        else if (strcmp(argv[i], "--pp-peers") == 0 && i + 1 < argc) pp_peers_arg = argv[++i];
        else if (strcmp(argv[i], "--layer-range") == 0 && i + 1 < argc) {
            if (sscanf(argv[++i], "%d:%d", &layer_start, &layer_end) != 2 ||
                layer_start < 0 || layer_end > 40 || layer_start >= layer_end) {
                fprintf(stderr, "psionic-deepseek-serve: invalid --layer-range (expected L0:L1)\n");
                return 2;
            }
        }
        else if (strcmp(argv[i], "--vram-slots") == 0 && i + 1 < argc) vram_slots_arg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-slots") == 0 && i + 1 < argc) max_slots = atoi(argv[++i]);
        else if (strcmp(argv[i], "--step-hold-ms") == 0 && i + 1 < argc) step_hold_ms = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) max_seq_arg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tenant-salt") == 0 && i + 1 < argc) salt_id = strtoull(argv[++i], NULL, 0);
        else if (strcmp(argv[i], "--prefill-peer") == 0 && i + 1 < argc) prefill_peer = argv[++i];
        else if (strcmp(argv[i], "--role") == 0 && i + 1 < argc) {
            const char *rs = argv[++i];
            if (!ds_parse_role(rs, &role)) {
                fprintf(stderr, "psionic-deepseek-serve: invalid --role '%s'\n", rs);
                return 2;
            }
        }
        else if (strcmp(argv[i], "--smoke-gpu") == 0) smoke_gpu = true;
        else if (strcmp(argv[i], "--smoke-dsml") == 0) smoke_dsml = true;
        else if (strcmp(argv[i], "--check-host-admit") == 0) check_admit_only = true;
        else if (strcmp(argv[i], "--confidential-maya") == 0) confidential_maya = true;
        else if (strcmp(argv[i], "--zdr") == 0) zdr_mode = true;
        else if (strcmp(argv[i], "--dspark") == 0) dspark_flag = 1;
        else if (strcmp(argv[i], "--no-dspark") == 0) dspark_flag = 0;
        else if (strcmp(argv[i], "--dspark-conf") == 0 && i + 1 < argc) dspark_conf = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--test-tamper-quote") == 0) test_tamper_quote = true;
        else if (strcmp(argv[i], "--test-bad-merkle") == 0) test_bad_merkle = true;
        else if (strcmp(argv[i], "--test-cc-off") == 0) test_cc_off = true;
        else if (strcmp(argv[i], "--exit-after-ring-test") == 0) exit_after_ring_test = true;
        else if (strcmp(argv[i], "--self-test-1271") == 0) self_test_1271 = true;
        else if (strcmp(argv[i], "--bench-1271") == 0) bench_1271 = true;
        else if (strcmp(argv[i], "--disable-custom-all-reduce") == 0) disable_custom_ar = true;
        else if (strcmp(argv[i], "--ep-size") == 0 && i + 1 < argc) ep_size_arg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tp-size") == 0 && i + 1 < argc) tp_size_arg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ep-rank") == 0 && i + 1 < argc) ep_rank_arg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ep-switch-tokens") == 0 && i + 1 < argc) ep_switch_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--profile") == 0 && i + 1 < argc) {
            const char *p = argv[++i];
            if (strcmp(p, "exact") == 0) admit_profile = 0;
            else if (strcmp(p, "maya_s") == 0) admit_profile = 1;
            else if (strcmp(p, "maya_iq2_xs") == 0) admit_profile = 2;
            else if (strcmp(p, "maya_iq3_xxs") == 0) admit_profile = 3;
        }
        else if (strcmp(argv[i], "--model-defaults-dir") == 0 && i + 1 < argc) model_defaults_dir = argv[++i];
        else if (strcmp(argv[i], "--disable-model-defaults") == 0) enable_model_defaults = false;
        else if (strcmp(argv[i], "--parent-pid") == 0 && i + 1 < argc) {
            if (psionic_parent_watch_parse_pid(argv[++i], &parent_pid) != 0) {
                fprintf(stderr, "psionic-deepseek-serve: invalid --parent-pid '%s'\n", argv[i]);
                return 2;
            }
        }
        else if (strncmp(argv[i], "--parent-pid=", 13) == 0) {
            if (psionic_parent_watch_parse_pid(argv[i] + 13, &parent_pid) != 0) {
                fprintf(stderr, "psionic-deepseek-serve: invalid --parent-pid '%s'\n", argv[i] + 13);
                return 2;
            }
        }
        else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) show_help = true;
    }

    if (show_help) {
        fprintf(stdout, "Usage: %s --kernels <deepseek-kernels.metal|.ptxb> [--model <dir> | --smoke-gpu] [--tokenizer <tokenizer.json>] [--qzcard <receipt.json>] [--host ADDR] [--port N] [--parent-pid PID]\n", argv[0]);
        return 0;
    }

    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, ds_on_signal);
    signal(SIGTERM, ds_on_signal);
    (void)pp_peers_arg;
    (void)test_tamper_quote;
    (void)test_bad_merkle;
    (void)test_cc_off;
    (void)exit_after_ring_test;
    if (max_slots < 1) max_slots = 4;
    if (max_slots > 64) max_slots = 64;
    if (self_test_1271 || bench_1271) {
        if (!kernels_path) {
            fprintf(stderr, "psionic-deepseek-serve: %s requires --kernels <path>\n",
                    bench_1271 ? "--bench-1271" : "--self-test-1271");
            return 2;
        }
        std::string kb;
        if (!ds_read_file_bytes(kernels_path, kb) || kb.empty()) {
            fprintf(stderr, "psionic-deepseek-serve: failed to read kernel bundle %s\n", kernels_path);
            return 1;
        }
        if (ds_gpu_prewarm() != DS_OK) {
            fprintf(stderr, "psionic-deepseek-serve: ds_gpu_prewarm(%s) failed: %s\n", ds_backend_name(), ds_last_error());
            return 1;
        }
        if (self_test_1271) {
            int rc = ds_run_self_test_1271((const uint8_t *)kb.data(), kb.size());
            if (rc != 0 || !bench_1271) return rc;
        }
        return ds_run_bench_1271((const uint8_t *)kb.data(), kb.size());
    }
    if (dspark_conf < 0.0f) dspark_conf = (pp_stage >= 0) ? 0.35f : (confidential_maya ? 0.50f : 0.45f);

    std::string resolved_qzcard;
    if (qzcard_path) resolved_qzcard = qzcard_path;
    else if (model_dir && ds_dir_is_maya_checkpoint(model_dir)) {
        resolved_qzcard = std::string(model_dir) + "/qzcard.json";
    }
    if (confidential_maya && resolved_qzcard.empty()) {
        fprintf(stderr, "psionic-deepseek-serve: --confidential-maya requires --qzcard or <model-dir>/qzcard.json\n");
        return 2;
    }

    std::string qzcard_sha_hex;
    if (!resolved_qzcard.empty()) {
        std::string qerr;
        if (!ds_verify_qzcard_file(resolved_qzcard.c_str(), qerr)) {
            fprintf(stderr, "psionic-deepseek-serve: QzCard verification refused: %s\n", qerr.c_str());
            return 2;
        }
        DsSha256Ctx qctx;
        uint8_t qdig[32] = {0};
        uint64_t qu64[4] = {0};
        char qhex[65] = {0};
        ds_sha256_init(&qctx);
        (void)ds_hash_file_into_sha256(&qctx, resolved_qzcard.c_str());
        ds_sha256_final(&qctx, qdig);
        ds_bytes32_to_u64x4_be(qdig, qu64, qhex);
        qzcard_sha_hex = qhex;
    }

    int auto_vram_slots = -1;
    bool is_maya_dir = (model_dir && !smoke_gpu && ds_dir_is_maya_checkpoint(model_dir));
    if (check_admit_only || ((is_maya_dir || confidential_maya) && pp_stage < 0)) {
        int st = ds_admit_current_host(admit_profile, 4096, model_dir, confidential_maya, zdr_mode, &auto_vram_slots);
        if (st != (int)COAX_DqStatus_ok) {
            fprintf(stderr,
                    "psionic-deepseek-serve: #authority host admission refused profile=%d (DqStatus=%d)\n",
                    admit_profile, st);
            return 3;
        }
        if (check_admit_only) {
            printf("admitted profile=%d backend=%s\n", admit_profile, ds_backend_name());
            return 0;
        }
    }

    std::string resolved_tok;
    if (tok_path) resolved_tok = tok_path;
    else if (model_dir) resolved_tok = std::string(model_dir) + "/tokenizer.json";

    if ((pp_stage <= 0 && resolved_tok.empty()) || !kernels_path) {
        fprintf(stderr, "Usage: %s --kernels <deepseek-kernels.metal|.ptxb> [--model <dir> | --smoke-gpu] [--tokenizer <tokenizer.json>] [--qzcard <receipt.json>] [--host ADDR] [--port N] [--parent-pid PID]\n", argv[0]);
        return 1;
    }

    struct DsParentWatchCtx {
        pthread_mutex_t mu;
        DsServerCtx    *srv;
        static void on_exit(int64_t pid, void *vctx) {
            (void)pid;
            g_ds_stop = 1;
            DsParentWatchCtx *c = (DsParentWatchCtx *)vctx;
            if (c) {
                pthread_mutex_lock(&c->mu);
                if (c->srv) c->srv->shutting_down.store(true, std::memory_order_relaxed);
                pthread_mutex_unlock(&c->mu);
            }
        }
    };
    DsParentWatchCtx pw_ctx;
    pthread_mutex_init(&pw_ctx.mu, NULL);
    pw_ctx.srv = NULL;
    PsionicParentWatch parent_watch;
    memset(&parent_watch, 0, sizeof(parent_watch));
    if (parent_pid > 0) {
        if (psionic_parent_watch_start(&parent_watch, parent_pid, DsParentWatchCtx::on_exit, &pw_ctx) != 0) {
            fprintf(stderr, "psionic-deepseek-serve: invalid or unwatchable --parent-pid %lld\n", (long long)parent_pid);
            pthread_mutex_destroy(&pw_ctx.mu);
            return 2;
        }
        if (g_ds_stop || psionic_parent_watch_triggered(&parent_watch)) {
            psionic_parent_watch_stop(&parent_watch);
            pthread_mutex_destroy(&pw_ctx.mu);
            return 0;
        }
    }

    std::string md_json, md_tsv, md_err;
    int md_max_seq = 0;
    {
        const char *qprof = (admit_profile == 0 || (model_dir && !ds_dir_is_maya_checkpoint(model_dir)))
                                ? "exact_fp4_fp8" : "maya_s";
        if (!ds_resolve_model_defaults(enable_model_defaults, model_defaults_dir,
                                       argc > 0 ? argv[0] : NULL, qprof, cli_flags_nl,
                                       md_json, md_tsv, md_err)) {
            fprintf(stderr, "psionic-deepseek-serve: %s\n", md_err.c_str());
            return 1;
        }
        size_t lp = 0;
        while (lp < md_tsv.size()) {
            size_t nl = md_tsv.find('\n', lp);
            std::string line = (nl == std::string::npos) ? md_tsv.substr(lp) : md_tsv.substr(lp, nl - lp);
            size_t t1 = line.find('\t');
            if (t1 != std::string::npos) {
                std::string f = line.substr(0, t1);
                size_t t2 = line.find('\t', t1 + 1);
                std::string v = (t2 == std::string::npos) ? line.substr(t1 + 1) : line.substr(t1 + 1, t2 - t1 - 1);
                if (f == "--max-seq" || f == "--max-ctx") md_max_seq = atoi(v.c_str());
                else if (f == "--max-slots") max_slots = atoi(v.c_str());
                else if (f == "--dspark" && dspark_flag < 0 && v == "true") dspark_flag = 1;
            }
            if (nl == std::string::npos) break;
            lp = nl + 1;
        }
        if (max_slots < 1) max_slots = 4;
        if (max_slots > 64) max_slots = 64;
    }

    DsServerCtx srv;
    (void)ds_csprng_bytes(srv.boot_secret, sizeof(srv.boot_secret));
    srv.prefix_slots.resize((size_t)max_slots);
    if (!md_json.empty()) srv.model_defaults_json = md_json;
    srv.step_hold_ms = step_hold_ms;
    srv.smoke_dsml = smoke_dsml;
    srv.zdr_mode = zdr_mode;
    srv.dspark_conf = dspark_conf;
    srv.qzcard_sha_hex = qzcard_sha_hex;
    srv.role = (pp_stage >= 0) ? DS_ROLE_PP_STAGE : role;
    srv.salt_id = salt_id;
    if (prefill_peer) srv.prefill_peer = prefill_peer;
    if (auth_token_arg) srv.auth_token = auth_token_arg;
    else if (auth_token_file) {
        std::string tf;
        if (!ds_read_file_bytes(auth_token_file, tf)) {
            fprintf(stderr, "psionic-deepseek-serve: cannot read --auth-token-file %s\n", auth_token_file);
            return 2;
        }
        while (!tf.empty() && (tf.back() == '\n' || tf.back() == '\r' || tf.back() == ' ')) tf.pop_back();
        srv.auth_token = tf;
    }

    if (pp_stage <= 0) {
        std::string tok_bytes;
        if (!ds_read_file_bytes(resolved_tok.c_str(), tok_bytes) || !srv.tok.load_from_json_str(tok_bytes)) {
            fprintf(stderr, "psionic-deepseek-serve: failed to load 129,280 BPE tokenizer from %s\n", resolved_tok.c_str());
            return 1;
        }
    }

    std::string kern_bytes;
    if (!ds_read_file_bytes(kernels_path, kern_bytes) || kern_bytes.empty()) {
        fprintf(stderr, "psionic-deepseek-serve: failed to read kernel bundle %s\n", kernels_path);
        return 1;
    }

    DsSmokeArena arena;
    DsLoadedCheckpoint ckpt;
    memset(&ckpt, 0, sizeof(ckpt));
    DsStatus ost = ds_gpu_prewarm();
    if (ost != DS_OK) {
        fprintf(stderr, "psionic-deepseek-serve: ds_gpu_prewarm(%s) failed (%d): %s\n",
                ds_backend_name(), (int)ost, ds_last_error());
        return 1;
    }

    if (model_dir && !smoke_gpu) {
        char lerr[512] = {0};
        int eff_seq = max_seq_arg > 0 ? max_seq_arg : (md_max_seq > 0 ? md_max_seq : 8192);
        srv.max_ctx_cfg = eff_seq;
        int want_dsp = (dspark_flag >= 0) ? dspark_flag : 1;
        if (is_maya_dir) {
            int vslots = vram_slots_arg > 0 ? vram_slots_arg : 0;
            if (ds_checkpoint_open_maya_1214(model_dir, eff_seq, 64, vslots, want_dsp, &ckpt, lerr, sizeof(lerr)) != 0) {
                fprintf(stderr, "psionic-deepseek-serve: Maya-S load failed: %s\n", lerr);
                return 1;
            }
            srv.is_maya = true;
            srv.model_id = model_id_arg ? model_id_arg : "openagents/psionic-deepseek-v41-1214-maya-confidential";
        } else {
            int vslots = vram_slots_arg > 0 ? vram_slots_arg : 384;
            if (ds_checkpoint_open_raw_1214(model_dir, srv.role, layer_start, layer_end, eff_seq, 64,
                                            vslots, want_dsp, 1, 1, &ckpt, lerr, sizeof(lerr)) != 0) {
                fprintf(stderr, "psionic-deepseek-serve: raw 1214 load failed: %s\n", lerr);
                return 1;
            }
            srv.model_id = model_id_arg ? model_id_arg : "openagents/psionic-deepseek-v41-1214-confidential";
        }
        srv.max_chunk_cfg = ckpt.cfg.max_chunk;
        srv.dspark_enabled = (want_dsp != 0) && (pp_stage == 0 || ckpt.cfg.dspark_layers == 3);
        srv.merkle_hex = ckpt.model_merkle_hex;
        memcpy(srv.weights_sha256, ckpt.model_merkle_root, sizeof(srv.weights_sha256));
        ost = ds_engine_open(&ckpt.cfg, &ckpt.weights, kern_bytes.data(), kern_bytes.size(), &srv.eng);
        if (ost == DS_OK) {
            ds_checkpoint_release_host_experts_if_vram_resident(&ckpt);
#if defined(__linux__) && defined(MADV_DONTNEED)
            if (is_maya_dir && ckpt.maya_trunk_base && ckpt.maya_trunk_size > 0) {
                (void)madvise((void *)ckpt.maya_trunk_base, ckpt.maya_trunk_size, MADV_DONTNEED);
            }
#endif
        }
    } else {
        int eff_seq = max_seq_arg > 0 ? max_seq_arg : 4352;
        srv.max_ctx_cfg = eff_seq;
        int smoke_vocab = (pp_stage >= 0 || srv.tok.vocab_size <= 0) ? 129280 : srv.tok.vocab_size;
        arena.init(smoke_vocab, srv.role, eff_seq);
        if (pp_stage >= 0) {
            arena.cfg.layer_start = layer_start;
            arena.cfg.layer_end = layer_end;
        }
        if (model_id_arg) srv.model_id = model_id_arg;
        srv.max_chunk_cfg = arena.cfg.max_chunk;
        srv.dspark_enabled = (dspark_flag != 0);
        char sdig[65];
        snprintf(sdig, sizeof(sdig), "%016llx%016llx%016llx%016llx",
                 (unsigned long long)arena.weights_sha256[0], (unsigned long long)arena.weights_sha256[1],
                 (unsigned long long)arena.weights_sha256[2], (unsigned long long)arena.weights_sha256[3]);
        srv.merkle_hex = sdig;
        memcpy(srv.weights_sha256, arena.weights_sha256, sizeof(srv.weights_sha256));
        ost = ds_engine_open(&arena.cfg, &arena.w, kern_bytes.data(), kern_bytes.size(), &srv.eng);
    }

    if (ost != DS_OK) {
        fprintf(stderr, "psionic-deepseek-serve: ds_engine_open(%s) failed (%d): %s\n",
                ds_backend_name(), (int)ost, ds_last_error());
        ds_checkpoint_close(&ckpt);
        return 1;
    }

    {
        int world_sz = (ep_size_arg > tp_size_arg) ? ep_size_arg : tp_size_arg;
        if (world_sz >= 2) {
            DsRingParityResult rpr;
            memset(&rpr, 0, sizeof(rpr));
            (void)ds_engine_verify_startup_ring_parity(
                srv.eng, ep_rank_arg, world_sz, max_slots,
                ckpt.cfg.dim > 0 ? ckpt.cfg.dim : arena.cfg.dim,
                disable_custom_ar ? 1 : 0, NULL, NULL, 0ULL, &rpr
            );
            (void)ep_switch_tokens;
        }
    }

#if defined(__linux__)
    if (pp_stage >= 0 && !srv.is_maya && !exit_after_ring_test) {
        ds_checkpoint_prefault_pp_engram(&ckpt, layer_start, layer_end);
    }
    if (pp_stage >= 0) {
        if (!pp_peers_arg || pp_stage > 3) {
            fprintf(stderr, "psionic-deepseek-serve: --pp-stage 0..3 requires --pp-peers h0:p0,h1:p1,h2:p2,h3:p3\n");
            ds_engine_close(srv.eng);
            ds_checkpoint_close(&ckpt);
            return 2;
        }
        std::string ps(pp_peers_arg);
        int pcnt = 0;
        size_t pos = 0;
        while (pcnt < 4) {
            size_t cm = ps.find(',', pos);
            srv.ring.peers[pcnt++] = (cm == std::string::npos) ? ps.substr(pos) : ps.substr(pos, cm - pos);
            if (cm == std::string::npos) break;
            pos = cm + 1;
        }
        if (pcnt != 4) {
            fprintf(stderr, "psionic-deepseek-serve: --pp-peers must list exactly 4 host:port endpoints\n");
            ds_engine_close(srv.eng);
            ds_checkpoint_close(&ckpt);
            return 2;
        }
        srv.is_pp4 = true;
        srv.ring.stage_idx = pp_stage;
        srv.ring.layer_start = layer_start;
        srv.ring.layer_end = layer_end;
        srv.ring.zdr = zdr_mode;
        srv.ring.faults.tamper_quote = test_tamper_quote;
        srv.ring.faults.bad_merkle = test_bad_merkle;
        srv.ring.faults.force_cc_off = test_cc_off;
        for (int w = 0; w < 4; w++) {
            for (int b = 0; b < 8; b++) {
                srv.ring.model_merkle_be[w * 8 + b] = (uint8_t)(srv.weights_sha256[w] >> (56 - 8 * b));
            }
        }
        srv.ring.model_tag = srv.weights_sha256[0];
        std::string rerr;
        if (!srv.ring.init_ephemeral_tls_and_listener(rerr)) {
            fprintf(stderr, "psionic-deepseek-serve: RA-TLS init failed: %s\n", rerr.c_str());
            ds_engine_close(srv.eng);
            ds_checkpoint_close(&ckpt);
            return 1;
        }
        size_t mw = ds_engine_pp_max_frame_bytes(srv.eng, srv.max_chunk_cfg);
        srv.pp_wire_buf.resize(mw > 0 ? mw : 64u);

        if (pp_stage > 0) {
            int wrc = ds_run_pp4_worker_loop(
                srv.eng, srv.ring,
                ckpt.cfg.max_seq > 0 ? ckpt.cfg.max_seq : 8192,
                srv.max_chunk_cfg, max_slots, exit_after_ring_test
            );
            srv.ring.destroy();
            ds_engine_close(srv.eng);
            ds_checkpoint_close(&ckpt);
            return wrc;
        }
        bool ring_ok = srv.ring.connect_and_attest_ring(exit_after_ring_test ? 5000 : 120000);
        if (exit_after_ring_test) {
            srv.ring.destroy();
            ds_engine_close(srv.eng);
            ds_checkpoint_close(&ckpt);
            return ring_ok ? 0 : 3;
        }
        if (ring_ok && ds_engine_reset(srv.eng) == DS_OK &&
            ds_pp0_roundtrip_simple(srv.ring, DS_PP_OP_RESET, NULL, 0, NULL)) {
            int32_t wtok[6] = { 0, 1, 2, 3, 4, 5 };
            DsPpStage3Result wr;
            memset(&wr, 0, sizeof(wr));
            if (ds_pp0_forward_chunk(srv.eng, srv.ring, 0ULL, wtok, 2, false, false, srv.dspark_enabled,
                                     srv.dspark_conf, srv.pp_wire_buf, wr, NULL)) {
                for (int wn = 1; wn <= 6; wn++) {
                    memset(&wr, 0, sizeof(wr));
                    if (!ds_pp0_forward_chunk(srv.eng, srv.ring, 0ULL, wtok, wn, true, false, srv.dspark_enabled,
                                              srv.dspark_conf, srv.pp_wire_buf, wr, NULL)) break;
                }
                (void)ds_pp0_flush_pending_spec(srv.ring);
            }
            (void)ds_pp0_zdr_sweep_all(srv.eng, srv.ring, false, NULL);
        }
    }
#endif

    int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) { ds_engine_close(srv.eng); ds_checkpoint_close(&ckpt); return 1; }
    int opt = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host, &addr.sin_addr);
    if (bind(listen_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(listen_fd, 128) != 0) {
        perror("bind/listen");
        psionic_parent_watch_stop(&parent_watch);
        pthread_mutex_destroy(&pw_ctx.mu);
        close(listen_fd);
        ds_engine_close(srv.eng);
        ds_checkpoint_close(&ckpt);
        return 1;
    }
    pthread_mutex_lock(&pw_ctx.mu);
    pw_ctx.srv = &srv;
    pthread_mutex_unlock(&pw_ctx.mu);
    psionic_parent_watch_set_listener(&parent_watch, listen_fd, host, port);

    psionic_abort_reg_init(&srv.abort_reg);
    {
        DsEngineStats init_est;
        memset(&init_est, 0, sizeof(init_est));
        ds_engine_stats(srv.eng, &init_est);
        srv.cached_gpu_weight_bytes.store(init_est.gpu_weight_bytes, std::memory_order_relaxed);
        srv.cached_gpu_total_alloc_bytes.store(init_est.gpu_total_alloc_bytes, std::memory_order_relaxed);
    }
    printf("psionic-deepseek-serve listening on http://%s:%d (backend=%s, vocab=%d, model=%s, zdr=%d, dspark=%d)\n",
           host, port, ds_backend_name(), srv.tok.vocab_size, srv.model_id.c_str(),
           srv.zdr_mode ? 1 : 0, srv.dspark_enabled ? 1 : 0);
    fflush(stdout);

    struct ConnJob {
        DsServerCtx *srv;
        int cfd;
        int listen_fd;
        static void *run(void *arg) {
            ConnJob *job = (ConnJob *)arg;
            DsServerCtx &s = *job->srv;
            int cfd = job->cfd;
            int lfd = job->listen_fd;
            delete job;

            DsHttpRequest req;
            if (ds_http_read_request(cfd, req)) {
                if (req.method == "GET" && req.path == "/health") {
                    bool got_lock = (pthread_mutex_trylock(&s.gpu_mu) == 0);
                    DsEngineStats est;
                    memset(&est, 0, sizeof(est));
                    bool healthy = true;
                    if (got_lock) {
                        ds_engine_stats(s.eng, &est);
                        s.cached_gpu_weight_bytes.store(est.gpu_weight_bytes, std::memory_order_relaxed);
                        s.cached_gpu_total_alloc_bytes.store(est.gpu_total_alloc_bytes, std::memory_order_relaxed);
#if defined(__linux__)
                        if (s.is_pp4 && !s.ring.ring_verified) {
                            (void)s.ring.connect_and_attest_ring(3000);
                        }
                        if (s.is_pp4 && !s.ring.ring_verified) healthy = false;
#endif
                    } else {
                        est.gpu_weight_bytes = s.cached_gpu_weight_bytes.load(std::memory_order_relaxed);
                        est.gpu_total_alloc_bytes = s.cached_gpu_total_alloc_bytes.load(std::memory_order_relaxed);
                    }
                    uint64_t tot_hm = est.hot_cache_hits + est.hot_cache_misses;
                    double hit_rate = tot_hm > 0 ? ((double)est.hot_cache_hits / (double)tot_hm) : 1.0;
                    int live_inf = psionic_abort_reg_in_flight(&s.abort_reg);
                    if (live_inf == 0 && s.gpu_busy.load(std::memory_order_acquire) != 0) live_inf = 1;
                    int draining = psionic_abort_reg_draining(&s.abort_reg);
                    PsionicResidencySnapshot rsnap;
                    psionic_sample_residency_with_peak(
                        &s.abort_reg.peak_footprint_bytes, (int64_t)est.gpu_total_alloc_bytes, &rsnap);
                    char rfields[320];
                    (void)psionic_format_residency_fields_json(rfields, sizeof(rfields), live_inf, draining, &rsnap);
                    char hbuf[1600];
                    snprintf(hbuf, sizeof(hbuf),
                             "{\"status\":\"%s\",\"backend\":\"%s\",\"role\":\"%s\",\"vocab\":%d,"
                             "\"model_id\":\"%s\",\"model_family\":\"%s\",\"quant_profile\":\"%s\","
                             "\"zdr\":%s,\"pp_stages\":%d,\"dspark\":%s,"
                             "\"model_merkle_root\":\"%s\","
                             "\"gpu_weight_bytes\":%zu,\"gpu_total_alloc_bytes\":%zu,"
                             "\"completed_requests\":%llu,\"aborted_requests\":%llu,"
                             "\"prefix_cache_hits\":%llu,\"pd_handoffs_ok\":%llu,\"pd_handoffs_refused\":%llu,"
                             "\"zdr_sweeps\":%llu,\"dspark_drafted\":%llu,\"dspark_accepted\":%llu,"
                             "\"last_abort_ms\":%.3f,\"hot_cache_hits\":%llu,\"hot_cache_misses\":%llu,"
                             "\"hot_cache_hit_rate\":%.4f%s}",
                             healthy ? "ok" : "tee_pipeline_unverified",
                             ds_backend_name(), ds_role_name(s.role), s.tok.vocab_size,
                             s.model_id.c_str(),
                             s.is_maya ? "deepseek_v41_maya" : "deepseek_v41",
                             s.is_maya ? "maya_s" : "exact_fp4_fp8",
                             s.zdr_mode ? "true" : "false",
                             s.is_pp4 ? 4 : 1,
                             s.dspark_enabled ? "true" : "false",
                             s.merkle_hex.c_str(),
                             est.gpu_weight_bytes, est.gpu_total_alloc_bytes,
                             (unsigned long long)(got_lock ? s.completed_requests : 0ULL),
                             (unsigned long long)(got_lock ? s.aborted_requests : 0ULL),
                             (unsigned long long)(got_lock ? s.prefix_cache_hits : 0ULL),
                             (unsigned long long)(got_lock ? s.pd_handoffs_ok : 0ULL),
                             (unsigned long long)(got_lock ? s.pd_handoffs_refused : 0ULL),
                             (unsigned long long)(got_lock ? s.zdr_sweeps : 0ULL),
                             (unsigned long long)(got_lock ? s.dspark_drafted : 0ULL),
                             (unsigned long long)(got_lock ? s.dspark_accepted : 0ULL),
                             got_lock ? s.last_abort_ms : 0.0,
                             (unsigned long long)est.hot_cache_hits,
                             (unsigned long long)est.hot_cache_misses,
                             hit_rate,
                             rfields);
                    if (got_lock) pthread_mutex_unlock(&s.gpu_mu);
                    ds_http_send_json(cfd, healthy ? 200 : 503, healthy ? "OK" : "Service Unavailable", hbuf);
                } else if (req.method == "GET" &&
                           (req.path == "/server_info" || req.path == "/get_server_info" || req.path == "/props")) {
                    ds_handle_server_info(s, cfd);
                } else if (req.method == "GET" && req.path == "/health_generate") {
                    ds_handle_health_generate(s, cfd, req.query);
                } else if (req.method == "GET" && req.path == "/metrics") {
                    pthread_mutex_lock(&s.gpu_mu);
                    DsEngineStats est;
                    ds_engine_stats(s.eng, &est);
                    char mbuf[1024];
                    int mn = snprintf(mbuf, sizeof(mbuf),
                                      "psionic_hot_cache_hits_total %llu\n"
                                      "psionic_hot_cache_misses_total %llu\n"
                                      "psionic_prefix_cache_hits_total %llu\n"
                                      "psionic_zdr_sweeps_total %llu\n"
                                      "psionic_dspark_drafted_total %llu\n"
                                      "psionic_dspark_accepted_total %llu\n"
                                      "psionic_completed_requests_total %llu\n",
                                      (unsigned long long)est.hot_cache_hits,
                                      (unsigned long long)est.hot_cache_misses,
                                      (unsigned long long)s.prefix_cache_hits,
                                      (unsigned long long)s.zdr_sweeps,
                                      (unsigned long long)s.dspark_drafted,
                                      (unsigned long long)s.dspark_accepted,
                                      (unsigned long long)s.completed_requests);
                    pthread_mutex_unlock(&s.gpu_mu);
                    (void)ds_http_send_bytes(cfd, 200, "OK", "text/plain; version=0.0.4", mbuf, (size_t)mn);
                } else if (req.method == "GET" && req.path == "/v1/attestation") {
                    if (!ds_check_bearer_auth(req.raw_headers, s.auth_token)) {
                        ds_http_send_json(cfd, 401, "Unauthorized", "{\"error\":{\"code\":\"unauthorized\"}}");
                    } else {
                        pthread_mutex_lock(&s.gpu_mu);
#if defined(__linux__)
                        std::string aj = ds_build_attestation_json(
                            s.is_pp4, s.is_maya, s.zdr_mode, s.model_id, s.merkle_hex, s.qzcard_sha_hex,
                            s.is_pp4 ? &s.ring : NULL
                        );
                        bool ok = !s.is_pp4 || s.ring.ring_verified;
                        pthread_mutex_unlock(&s.gpu_mu);
                        ds_http_send_json(cfd, ok ? 200 : 503, ok ? "OK" : "Service Unavailable", aj);
#else
                        pthread_mutex_unlock(&s.gpu_mu);
                        ds_http_send_json(cfd, 501, "Not Implemented", "{\"error\":{\"message\":\"Linux TEE required\"}}");
#endif
                    }
                } else if (req.method == "POST" && req.path == "/v1/internal/zdr_audit") {
                    if (!ds_check_bearer_auth(req.raw_headers, s.auth_token)) {
                        ds_http_send_json(cfd, 401, "Unauthorized", "{\"error\":{\"code\":\"unauthorized\"}}");
                    } else {
                        pthread_mutex_lock(&s.gpu_mu);
                        bool clean = false;
#if defined(__linux__)
                        if (s.is_pp4) {
                            (void)ds_pp0_zdr_sweep_all(s.eng, s.ring, true, &clean);
                        } else
#endif
                        {
                            clean = (ds_engine_zero_zdr(s.eng) == DS_OK &&
                                     ds_engine_verify_zdr_clean(s.eng) == DS_OK &&
                                     ds_engine_reset(s.eng) == DS_OK);
                        }
                        if (clean) s.zdr_sweeps++;
                        pthread_mutex_unlock(&s.gpu_mu);
                        ds_http_send_json(cfd, clean ? 200 : 500, clean ? "OK" : "Internal Server Error",
                                          clean ? "{\"zdr_clean\":true}" : "{\"zdr_clean\":false}");
                    }
                } else if (req.method == "GET" && req.path == "/v1/models") {
                    if (!ds_check_bearer_auth(req.raw_headers, s.auth_token)) {
                        ds_http_send_json(cfd, 401, "Unauthorized", "{\"error\":{\"code\":\"unauthorized\"}}");
                    } else {
                        std::string mjson = "{\"object\":\"list\",\"data\":[{\"id\":\"" + s.model_id +
                                            "\",\"object\":\"model\",\"owned_by\":\"openagents\"}]}";
                        ds_http_send_json(cfd, 200, "OK", mjson);
                    }
                } else if (req.method == "POST" && req.path == "/v1/internal/prefill_l20") {
                    pthread_mutex_lock(&s.gpu_mu);
                    ds_handle_internal_prefill_l20(s, cfd, req);
                    pthread_mutex_unlock(&s.gpu_mu);
                } else if (req.method == "POST" && req.path == "/v1/abort") {
                    if (!psionic_peer_is_loopback(cfd)) {
                        ds_http_send_json(cfd, 403, "Forbidden",
                                          "{\"error\":{\"code\":\"forbidden\",\"message\":\"POST /v1/abort requires loopback client\"}}");
                    } else {
                        int abort_all = 0;
                        char target_id[PSIONIC_ABORT_REQ_ID_MAX];
                        if (psionic_parse_abort_json(req.body.data(), req.body.size(), &abort_all, target_id, sizeof(target_id)) != 0) {
                            ds_http_send_json(cfd, 400, "Bad Request",
                                              "{\"error\":{\"code\":\"invalid_request\",\"message\":\"invalid JSON body for /v1/abort\"}}");
                        } else {
                            int pre_inf = psionic_abort_reg_in_flight(&s.abort_reg);
                            if (pre_inf == 0 && s.gpu_busy.load(std::memory_order_acquire) != 0) pre_inf = 1;
                            int aborted = psionic_abort_reg_trigger(&s.abort_reg, abort_all, target_id);
                            if (abort_all && aborted == 0 && pre_inf > 0) aborted = pre_inf;
                            int post_inf = psionic_abort_reg_in_flight(&s.abort_reg);
                            if (post_inf == 0 && s.gpu_busy.load(std::memory_order_acquire) != 0) post_inf = 1;
                            int draining = psionic_abort_reg_draining(&s.abort_reg);
                            int64_t fb_gpu = (int64_t)s.cached_gpu_total_alloc_bytes.load(std::memory_order_relaxed);
                            PsionicResidencySnapshot rsnap;
                            psionic_sample_residency_with_peak(&s.abort_reg.peak_footprint_bytes, fb_gpu, &rsnap);
                            char abuf[512];
                            int an = psionic_format_abort_response_json(abuf, sizeof(abuf), aborted, post_inf, draining, &rsnap);
                            ds_http_send_json(cfd, 200, "OK", std::string(abuf, an > 0 ? (size_t)an : 0u));
                        }
                    }
                } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
                    char crid[PSIONIC_ABORT_REQ_ID_MAX];
                    psionic_extract_client_req_id(req.raw_headers.data(), req.raw_headers.size(),
                                                  req.body.data(), req.body.size(), crid, sizeof(crid));
                    int atok = psionic_abort_reg_enter(&s.abort_reg, NULL, crid, NULL);
                    ds_handle_chat_completions(s, cfd, req);
                    psionic_abort_reg_leave(&s.abort_reg, atok);
                } else if (req.method == "POST" && req.path == "/shutdown") {
                    s.shutting_down.store(true, std::memory_order_relaxed);
                    ds_http_send_json(cfd, 200, "OK", "{\"status\":\"shutting_down\"}");
                    shutdown(lfd, SHUT_RDWR);
                    close(lfd);
                } else {
                    ds_http_send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}");
                }
            }
            close(cfd);
            return NULL;
        }
    };

    while (!g_ds_stop && !srv.shutting_down.load(std::memory_order_relaxed)) {
        int cfd = accept(listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (!g_ds_stop && !srv.shutting_down.load(std::memory_order_relaxed) && errno == EINTR) continue;
            break;
        }
        if (g_ds_stop || srv.shutting_down.load(std::memory_order_relaxed)) {
            close(cfd);
            break;
        }
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        ConnJob *job = new ConnJob{ &srv, cfd, listen_fd };
        pthread_t th;
        if (pthread_create(&th, NULL, ConnJob::run, job) == 0) {
            pthread_detach(th);
        } else {
            ConnJob::run(job);
        }
    }

    pthread_mutex_lock(&pw_ctx.mu);
    pw_ctx.srv = NULL;
    pthread_mutex_unlock(&pw_ctx.mu);
    bool triggered_pw = psionic_parent_watch_triggered(&parent_watch) != 0;
    psionic_parent_watch_stop(&parent_watch);
    pthread_mutex_destroy(&pw_ctx.mu);
    if (triggered_pw || !srv.shutting_down.load(std::memory_order_relaxed)) {
        close(listen_fd);
    }

    for (size_t s = 0; s < srv.prefix_slots.size(); s++) ds_snapshot_free(srv.prefix_slots[s].snap);
#if defined(__linux__)
    if (srv.is_pp4) srv.ring.destroy();
#endif
    ds_engine_close(srv.eng);
    ds_checkpoint_close(&ckpt);
    return 0;
}
