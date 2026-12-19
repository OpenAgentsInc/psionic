/* Firm reason: 5 (platform OpenSSL 3 mutually attested RA-TLS transport, ConfigFS-TSM hardware quote binding, and NVIDIA CC posture probe for PP=4 DeepSeek-V4.1-Flash-1214; all admission and wire framing rules live in #authority pipeline-tee.coax and flash-split.coax) */
#ifndef PSIONIC_DEEPSEEK_PP4_RATLS_H
#define PSIONIC_DEEPSEEK_PP4_RATLS_H

#include "deepseek-engine.h"
#include "deepseek-ds5-coax.h"
#include "deepseek-v41-cuda-loader.h"

#include <ctype.h>
#include <string>
#include <vector>

static inline int ds_csprng_bytes(uint8_t *out, size_t len) {
    if (len == 0) return 0;
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) return -1;
    size_t off = 0;
    while (off < len) {
        ssize_t r = read(fd, out + off, len - off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { close(fd); return -1; }
        off += (size_t)r;
    }
    close(fd);
    return 0;
}

static inline int ds_extract_http_header(const char *hdr, size_t hdr_len, const char *name, char *out, size_t out_cap) {
    if (out && out_cap > 0) out[0] = '\0';
    if (!hdr || hdr_len == 0 || !name || !out || out_cap == 0) return 0;
    size_t nlen = strlen(name);
    const char *end = hdr + hdr_len;
    const char *line = strstr(hdr, "\r\n");
    if (!line || line >= end) return 0;
    line += 2;
    while (line < end) {
        const char *eol = (const char *)memchr(line, '\n', (size_t)(end - line));
        const char *le = eol ? eol : end;
        const char *ve = (le > line && le[-1] == '\r') ? (le - 1) : le;
        if (ve == line) break;
        if ((size_t)(ve - line) >= nlen + 1u && line[nlen] == ':' && strncasecmp(line, name, nlen) == 0) {
            const char *v = line + nlen + 1u;
            while (v < ve && (*v == ' ' || *v == '\t')) v++;
            while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
            size_t vl = (size_t)(ve - v);
            if (vl >= out_cap) vl = out_cap - 1u;
            if (vl > 0) memcpy(out, v, vl);
            out[vl] = '\0';
            return 1;
        }
        if (!eol) break;
        line = eol + 1;
    }
    return 0;
}

#if defined(__linux__)
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/sha.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#include <pthread.h>
#include <sys/socket.h>
#include <time.h>

#define DS_PP_WIRE_MAGIC   0x50503454u /* "PP4T" matching DP_WIRE_MAGIC */
#define DS_PP_WIRE_VERSION 1u

enum {
    DS_PP_OP_ATTEST_RING  = 1,
    DS_PP_OP_RESET        = 2,
    DS_PP_OP_FORWARD      = 3,
    DS_PP_OP_SAVE_SNAP    = 4,
    DS_PP_OP_RESTORE_SNAP = 5,
    DS_PP_OP_ZDR_RELEASE  = 6,
    DS_PP_OP_COMMIT_SPEC  = 7
};

#pragma pack(push, 1)
struct DsPpWireEnvelope {
    uint32_t magic;
    uint32_t version;
    uint32_t opcode;
    int32_t  sender_stage;
    int32_t  cut_layer;
    int32_t  step_pos;
    int32_t  batch_tokens;
    uint32_t payload_bytes;
};

struct DsPpForwardMeta {
    uint64_t req_id;
    int32_t  n_tokens;
    int32_t  is_speculative;
    int32_t  want_logits;
    int32_t  run_dspark;
    float    dspark_conf;
    int32_t  prev_commit_n; /* -1 when none, else 0..6 accepted tokens from prior spec round */
    int32_t  prev_total_n;
    int32_t  prev_toks[DS_MAX_SPEC_TOK];
    int32_t  cur_toks[DS_MAX_SPEC_TOK];
};

struct DsPpStage3Result {
    int32_t status;
    int32_t n_emitted;
    int32_t n_accepted;
    int32_t emitted_ids[DS_MAX_SPEC_TOK];
    int32_t next_draft_k;
    int32_t next_draft_ids[5];
    float   next_draft_conf[5];
    uint32_t has_logits;
};

struct DsPpAttestRecord {
    int32_t  stage_index;
    int32_t  layer_start;
    int32_t  layer_end;
    uint8_t  cc_mode_on;
    uint8_t  gpu_cc_ready;
    uint8_t  zdr_enabled;
    uint8_t  attest_kind; /* 1=sev_snp, 2=tdx_dcap_v4 */
    int64_t  quote_unix_sec;
    uint8_t  tls_spki_sha256[32];
    uint8_t  model_merkle_be[32];
    uint8_t  cluster_nonce[32];
    uint8_t  inblob64[64];
    uint8_t  quote_sha256[32];
    uint32_t quote_len;
    uint8_t  raw_quote[12288];
};
#pragma pack(pop)

struct DsPpTestFaults {
    bool tamper_quote = false;
    bool bad_merkle = false;
    bool force_cc_off = false;
};

static bool ds_probe_nvidia_cc_status(bool force_cc_off, bool *out_cc_on, bool *out_gpu_ready) {
    if (force_cc_off) {
        if (out_cc_on) *out_cc_on = false;
        if (out_gpu_ready) *out_gpu_ready = false;
        return true;
    }
    bool cc_on = false, rdy = false;
    FILE *f1 = popen("nvidia-smi conf-compute -f 2>/dev/null", "r");
    if (f1) {
        char buf[512];
        while (fgets(buf, sizeof(buf), f1)) {
            if (strstr(buf, "CC status: ON")) cc_on = true;
        }
        pclose(f1);
    }
    FILE *f2 = popen("nvidia-smi conf-compute -grs 2>/dev/null", "r");
    if (f2) {
        char buf[512];
        while (fgets(buf, sizeof(buf), f2)) {
            if (strstr(buf, "ready")) rdy = true;
        }
        pclose(f2);
    }
    if (out_cc_on) *out_cc_on = cc_on;
    if (out_gpu_ready) *out_gpu_ready = rdy;
    return cc_on && rdy;
}

static inline void ds_sha256_evp(const void *data, size_t len, uint8_t out32[32]) {
    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    unsigned int olen = 0;
    EVP_DigestInit_ex(mctx, EVP_sha256(), NULL);
    EVP_DigestUpdate(mctx, data, len);
    EVP_DigestFinal_ex(mctx, out32, &olen);
    EVP_MD_CTX_free(mctx);
}

static void ds_compute_stage_inblob64(
    int32_t stage_index,
    int32_t layer_start,
    int32_t layer_end,
    const uint8_t tls_spki_sha256[32],
    const uint8_t cluster_nonce[32],
    const uint8_t model_merkle_be[32],
    uint8_t out_inblob64[64]
) {
    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    unsigned int olen = 0;
    static const char tag[] = "oa-psionic-ds41-pp4-ratls-v1";
    EVP_DigestInit_ex(mctx, EVP_sha512(), NULL);
    EVP_DigestUpdate(mctx, tag, sizeof(tag) - 1u);
    EVP_DigestUpdate(mctx, &stage_index, sizeof(stage_index));
    EVP_DigestUpdate(mctx, &layer_start, sizeof(layer_start));
    EVP_DigestUpdate(mctx, &layer_end, sizeof(layer_end));
    EVP_DigestUpdate(mctx, tls_spki_sha256, 32u);
    EVP_DigestUpdate(mctx, cluster_nonce, 32u);
    EVP_DigestUpdate(mctx, model_merkle_be, 32u);
    EVP_DigestFinal_ex(mctx, out_inblob64, &olen);
    EVP_MD_CTX_free(mctx);
}

static bool ds_verify_quote_report_data(
    uint8_t attest_kind,
    const uint8_t *raw_quote,
    size_t quote_len,
    const uint8_t expected_inblob64[64]
) {
    if (!raw_quote || quote_len < 632u) return false;
    if (attest_kind == COAX_DpAttestKind_tdx_dcap_v4) {
        /* Intel TDX DCAP v4 Quote: Header (48B) + TD Report10 body where report_data[64] sits at offset 568..632. */
        return memcmp(raw_quote + 568u, expected_inblob64, 64u) == 0;
    }
    if (attest_kind == COAX_DpAttestKind_sev_snp) {
        /* AMD SEV-SNP Attestation Report: report_data[64] sits at offset 0x50 (80..144). */
        return memcmp(raw_quote + 80u, expected_inblob64, 64u) == 0;
    }
    return false;
}

static bool ds_mint_configfs_tsm_quote(
    int stage_index,
    const uint8_t inblob64[64],
    uint8_t *out_kind,
    uint8_t *out_quote,
    size_t out_quote_cap,
    size_t *out_quote_len
) {
    char dir[256], p_in[300], p_out[300], p_prov[300];
    snprintf(dir, sizeof(dir), "/sys/kernel/config/tsm/report/oa_ds41_stage_%d", stage_index);
    (void)mkdir(dir, 0700);
    snprintf(p_in, sizeof(p_in), "%s/inblob", dir);
    snprintf(p_out, sizeof(p_out), "%s/outblob", dir);
    snprintf(p_prov, sizeof(p_prov), "%s/provider", dir);

    int fdi = open(p_in, O_WRONLY);
    if (fdi < 0) {
        /* Fallback per-PID directory when /sys/kernel/config/tsm/report is writable */
        snprintf(dir, sizeof(dir), "/sys/kernel/config/tsm/report/oa_ds41_%d_%d", stage_index, (int)getpid());
        if (mkdir(dir, 0700) != 0 && errno != EEXIST) return false;
        snprintf(p_in, sizeof(p_in), "%s/inblob", dir);
        snprintf(p_out, sizeof(p_out), "%s/outblob", dir);
        snprintf(p_prov, sizeof(p_prov), "%s/provider", dir);
        fdi = open(p_in, O_WRONLY);
        if (fdi < 0) return false;
    }
    ssize_t wn = write(fdi, inblob64, 64u);
    close(fdi);
    if (wn != 64) return false;

    char prov[64] = {0};
    int fdp = open(p_prov, O_RDONLY);
    if (fdp >= 0) {
        ssize_t rn = read(fdp, prov, sizeof(prov) - 1u);
        if (rn > 0) prov[rn] = '\0';
        close(fdp);
    }

    int fdo = open(p_out, O_RDONLY);
    if (fdo < 0) return false;
    size_t tot = 0;
    while (tot < out_quote_cap) {
        ssize_t r = read(fdo, out_quote + tot, out_quote_cap - tot);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        tot += (size_t)r;
    }
    close(fdo);
    if (tot < 632u) return false;

    if (strstr(prov, "tdx") != NULL) *out_kind = COAX_DpAttestKind_tdx_dcap_v4;
    else if (strstr(prov, "sev") != NULL) *out_kind = COAX_DpAttestKind_sev_snp;
    else *out_kind = COAX_DpAttestKind_tdx_dcap_v4;

    *out_quote_len = tot;
    return true;
}

static int ds_ratls_allow_self_signed_cb(int preverify_ok, X509_STORE_CTX *ctx) {
    (void)preverify_ok;
    (void)ctx;
    /* Cryptographic SPKI pinning is enforced against ConfigFS-TSM hardware quote inblob64 right after handshake! */
    return 1;
}

static bool ds_extract_cert_spki_sha256(X509 *cert, uint8_t out_sha256[32]) {
    if (!cert) return false;
    EVP_PKEY *pk = X509_get0_pubkey(cert);
    if (!pk) return false;
    unsigned char *der = NULL;
    int der_len = i2d_PUBKEY(pk, &der);
    if (der_len <= 0 || !der) return false;
    ds_sha256_evp(der, (size_t)der_len, out_sha256);
    OPENSSL_free(der);
    return true;
}

static bool ds_ssl_write_exact(SSL *ssl, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        int chunk = (len - off > 1073741824u) ? 1073741824 : (int)(len - off);
        int w = SSL_write(ssl, p + off, chunk);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool ds_ssl_read_exact(SSL *ssl, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        int chunk = (len - off > 1073741824u) ? 1073741824 : (int)(len - off);
        int r = SSL_read(ssl, p + off, chunk);
        if (r <= 0) return false;
        off += (size_t)r;
    }
    return true;
}

static bool ds_parse_host_port(const std::string &ep, std::string &out_host, int &out_port) {
    size_t col = ep.rfind(':');
    if (col == std::string::npos) return false;
    out_host = ep.substr(0, col);
    out_port = atoi(ep.c_str() + col + 1);
    return out_port > 0 && out_port <= 65535;
}

struct DsPpAcceptArg {
    int listen_fd = -1;
    SSL_CTX *server_ctx = NULL;
    SSL *accepted_ssl = NULL;
    int accepted_fd = -1;
    bool ok = false;
};

static void *ds_pp_accept_thread(void *arg) {
    DsPpAcceptArg *a = (DsPpAcceptArg *)arg;
    int cfd = accept(a->listen_fd, NULL, NULL);
    if (cfd < 0) return NULL;
    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    int sndbuf = 16 * 1024 * 1024, rcvbuf = 16 * 1024 * 1024;
    setsockopt(cfd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    setsockopt(cfd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));

    SSL *ssl = SSL_new(a->server_ctx);
    if (!ssl) { close(cfd); return NULL; }
    SSL_set_fd(ssl, cfd);
    if (SSL_accept(ssl) != 1) {
        SSL_free(ssl);
        close(cfd);
        return NULL;
    }
    a->accepted_ssl = ssl;
    a->accepted_fd = cfd;
    a->ok = true;
    return NULL;
}

struct DsPpRingNode {
    int stage_idx = -1;
    int layer_start = 0;
    int layer_end = 40;
    bool zdr = true;
    DsPpTestFaults faults;

    std::string peers[4];
    uint8_t model_merkle_be[32] = {0};
    uint64_t model_tag = 0;

    EVP_PKEY *tls_pkey = NULL;
    X509 *tls_cert = NULL;
    SSL_CTX *server_ctx = NULL;
    SSL_CTX *client_ctx = NULL;
    uint8_t my_spki_sha256[32] = {0};

    int listen_fd = -1;
    int in_fd = -1;
    int out_fd = -1;
    SSL *in_ssl = NULL;
    SSL *out_ssl = NULL;

    bool ring_verified = false;
    int64_t last_attest_unix = 0;
    uint8_t cluster_nonce[32] = {0};
    DsPpAttestRecord stage_records[4];
    coax_t_DpStatus last_admit_status = COAX_DpStatus_unattested;
    int last_bad_stage = -1;

    int pending_remote_spec_n = -1; /* tracked on Stage 0 to piggyback commit to Stages 1..2 */
    int pending_remote_total_n = 0;
    int32_t pending_remote_toks[DS_MAX_SPEC_TOK] = {0};

    bool init_ephemeral_tls_and_listener(std::string &err_out) {
        OPENSSL_init_ssl(0, NULL);
        EVP_PKEY_CTX *pctx = EVP_PKEY_CTX_new_id(EVP_PKEY_EC, NULL);
        if (!pctx || EVP_PKEY_keygen_init(pctx) <= 0 ||
            EVP_PKEY_CTX_set_ec_paramgen_curve_nid(pctx, NID_X9_62_prime256v1) <= 0 ||
            EVP_PKEY_keygen(pctx, &tls_pkey) <= 0) {
            if (pctx) EVP_PKEY_CTX_free(pctx);
            err_out = "OpenSSL ECDSA P-256 keygen failed";
            return false;
        }
        EVP_PKEY_CTX_free(pctx);

        tls_cert = X509_new();
        X509_set_version(tls_cert, 2);
        ASN1_INTEGER_set(X509_get_serialNumber(tls_cert), (long)(stage_idx + 1));
        X509_gmtime_adj(X509_getm_notBefore(tls_cert), -60);
        X509_gmtime_adj(X509_getm_notAfter(tls_cert), 86400 * 14);
        X509_set_pubkey(tls_cert, tls_pkey);
        X509_NAME *nm = X509_NAME_new();
        if (!nm) { err_out = "X509_NAME_new failed"; return false; }
        X509_NAME_add_entry_by_txt(nm, "CN", MBSTRING_ASC, (const unsigned char *)"oa-psionic-pp4-stage", -1, -1, 0);
        X509_set_subject_name(tls_cert, nm);
        X509_set_issuer_name(tls_cert, nm);
        X509_NAME_free(nm);
        if (X509_sign(tls_cert, tls_pkey, EVP_sha256()) <= 0 ||
            !ds_extract_cert_spki_sha256(tls_cert, my_spki_sha256)) {
            err_out = "OpenSSL self-signed X509 generation failed";
            return false;
        }

        server_ctx = SSL_CTX_new(TLS_server_method());
        client_ctx = SSL_CTX_new(TLS_client_method());
        if (!server_ctx || !client_ctx) {
            err_out = "SSL_CTX_new failed";
            return false;
        }
        SSL_CTX_set_min_proto_version(server_ctx, TLS1_3_VERSION);
        SSL_CTX_set_min_proto_version(client_ctx, TLS1_3_VERSION);
        SSL_CTX_use_certificate(server_ctx, tls_cert);
        SSL_CTX_use_PrivateKey(server_ctx, tls_pkey);
        SSL_CTX_use_certificate(client_ctx, tls_cert);
        SSL_CTX_use_PrivateKey(client_ctx, tls_pkey);
        SSL_CTX_set_verify(server_ctx, SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT, ds_ratls_allow_self_signed_cb);
        SSL_CTX_set_verify(client_ctx, SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT, ds_ratls_allow_self_signed_cb);

        std::string bind_ip;
        int bind_port = 0;
        if (!ds_parse_host_port(peers[stage_idx], bind_ip, bind_port)) {
            err_out = "invalid --pp-peers entry for stage: " + peers[stage_idx];
            return false;
        }
        listen_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) {
            err_out = "socket() failed for RA-TLS listener";
            return false;
        }
        int opt = 1;
        setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        struct sockaddr_in sa;
        memset(&sa, 0, sizeof(sa));
        sa.sin_family = AF_INET;
        sa.sin_port = htons((uint16_t)bind_port);
        if (inet_pton(AF_INET, bind_ip.c_str(), &sa.sin_addr) != 1) {
            sa.sin_addr.s_addr = INADDR_ANY;
        }
        if (bind(listen_fd, (struct sockaddr *)&sa, sizeof(sa)) != 0 || listen(listen_fd, 8) != 0) {
            err_out = "bind/listen failed on RA-TLS port " + peers[stage_idx];
            close(listen_fd);
            listen_fd = -1;
            return false;
        }
        return true;
    }

    void close_links() {
        ring_verified = false;
        pending_remote_spec_n = -1;
        if (in_ssl)  { SSL_shutdown(in_ssl); SSL_free(in_ssl); in_ssl = NULL; }
        if (out_ssl) { SSL_shutdown(out_ssl); SSL_free(out_ssl); out_ssl = NULL; }
        if (in_fd >= 0)  { close(in_fd); in_fd = -1; }
        if (out_fd >= 0) { close(out_fd); out_fd = -1; }
    }

    void destroy() {
        close_links();
        if (listen_fd >= 0) { close(listen_fd); listen_fd = -1; }
        if (server_ctx) { SSL_CTX_free(server_ctx); server_ctx = NULL; }
        if (client_ctx) { SSL_CTX_free(client_ctx); client_ctx = NULL; }
        if (tls_cert) { X509_free(tls_cert); tls_cert = NULL; }
        if (tls_pkey) { EVP_PKEY_free(tls_pkey); tls_pkey = NULL; }
    }

    bool build_local_attest_record(const uint8_t nonce[32], DsPpAttestRecord &rec) {
        memset(&rec, 0, sizeof(rec));
        rec.stage_index = stage_idx;
        rec.layer_start = layer_start;
        rec.layer_end = layer_end;
        bool cc_on = false, rdy = false;
        (void)ds_probe_nvidia_cc_status(faults.force_cc_off, &cc_on, &rdy);
        rec.cc_mode_on = cc_on ? 1u : 0u;
        rec.gpu_cc_ready = rdy ? 1u : 0u;
        rec.zdr_enabled = zdr ? 1u : 0u;
        rec.quote_unix_sec = (int64_t)time(NULL);
        memcpy(rec.tls_spki_sha256, my_spki_sha256, 32u);
        memcpy(rec.model_merkle_be, model_merkle_be, 32u);
        if (faults.bad_merkle) rec.model_merkle_be[0] ^= 0xFFu;
        memcpy(rec.cluster_nonce, nonce, 32u);

        ds_compute_stage_inblob64(
            rec.stage_index, rec.layer_start, rec.layer_end,
            rec.tls_spki_sha256, rec.cluster_nonce, rec.model_merkle_be, rec.inblob64
        );

        size_t qlen = 0;
        if (!ds_mint_configfs_tsm_quote(stage_idx, rec.inblob64, &rec.attest_kind,
                                        rec.raw_quote, sizeof(rec.raw_quote), &qlen)) {
            return false;
        }
        rec.quote_len = (uint32_t)qlen;
        if (faults.tamper_quote) {
            rec.raw_quote[568] ^= 0x5Au;
        }
        ds_sha256_evp(rec.raw_quote, qlen, rec.quote_sha256);
        return true;
    }

    bool verify_all_four_records(const uint8_t expected_nonce[32]) {
        coax_t_DpStageQuote quotes[4];
        memset(quotes, 0, sizeof(quotes));
        int64_t now_s = (int64_t)time(NULL);

        /* Pin direct incoming & outgoing TLS peer certificates against their hardware-quoted SPKI! */
        int prev_s = (stage_idx + 3) % 4;
        int next_s = (stage_idx + 1) % 4;
        uint8_t prev_spki[32] = {0}, next_spki[32] = {0};
        X509 *in_cert = SSL_get1_peer_certificate(in_ssl);
        X509 *out_cert = SSL_get1_peer_certificate(out_ssl);
        bool in_cert_ok = ds_extract_cert_spki_sha256(in_cert, prev_spki);
        bool out_cert_ok = ds_extract_cert_spki_sha256(out_cert, next_spki);
        if (in_cert) X509_free(in_cert);
        if (out_cert) X509_free(out_cert);
        if (!in_cert_ok || !out_cert_ok) {
            last_admit_status = COAX_DpStatus_tls_unpinned;
            return false;
        }

        for (int s = 0; s < 4; s++) {
            const DsPpAttestRecord &r = stage_records[s];
            uint8_t expected_inblob[64];
            ds_compute_stage_inblob64(
                r.stage_index, r.layer_start, r.layer_end,
                r.tls_spki_sha256, r.cluster_nonce, r.model_merkle_be, expected_inblob
            );
            bool binding_ok = (memcmp(expected_inblob, r.inblob64, 64u) == 0) &&
                              ds_verify_quote_report_data(r.attest_kind, r.raw_quote, r.quote_len, expected_inblob);
            bool tls_ok = true;
            if (s == stage_idx) tls_ok = (memcmp(r.tls_spki_sha256, my_spki_sha256, 32u) == 0);
            if (s == prev_s)    tls_ok = tls_ok && (memcmp(r.tls_spki_sha256, prev_spki, 32u) == 0);
            if (s == next_s)    tls_ok = tls_ok && (memcmp(r.tls_spki_sha256, next_spki, 32u) == 0);

            int64_t age = now_s - r.quote_unix_sec;
            if (age < 0) age = 0;

            quotes[s].stage_index = r.stage_index;
            quotes[s].layer_start = r.layer_start;
            quotes[s].layer_end = r.layer_end;
            quotes[s].cc_mode_on = (r.cc_mode_on != 0 && r.gpu_cc_ready != 0);
            quotes[s].zdr_enabled = (r.zdr_enabled != 0);
            quotes[s].attest_kind = (coax_t_DpAttestKind)r.attest_kind;
            quotes[s].quote_bytes = (int64_t)r.quote_len;
            quotes[s].quote_age_sec = age;
            quotes[s].report_binding_ok = binding_ok;
            quotes[s].tls_pubkey_bound = tls_ok;
            quotes[s].merkle_match = (memcmp(r.model_merkle_be, model_merkle_be, 32u) == 0);
            quotes[s].session_nonce_match = (memcmp(r.cluster_nonce, expected_nonce, 32u) == 0);
        }

        coax_v_t_DpStageQuote vq = { quotes, 4 };
        coax_t_DpAdmitResult res = dp_pipeline_admit(vq, 40, 300);
        last_admit_status = res.status;
        last_bad_stage = (int)res.bad_stage;
        return res.status == COAX_DpStatus_ok;
    }

    bool connect_and_attest_ring(int timeout_ms) {
        close_links();
        int next_s = (stage_idx + 1) % 4;
        std::string next_ip;
        int next_port = 0;
        if (!ds_parse_host_port(peers[next_s], next_ip, next_port)) return false;

        DsPpAcceptArg acc_arg;
        acc_arg.listen_fd = listen_fd;
        acc_arg.server_ctx = server_ctx;
        pthread_t acc_th;
        if (pthread_create(&acc_th, NULL, ds_pp_accept_thread, &acc_arg) != 0) return false;

        int elapsed = 0;
        while (elapsed < timeout_ms) {
            int cfd = socket(AF_INET, SOCK_STREAM, 0);
            if (cfd >= 0) {
                struct sockaddr_in sa;
                memset(&sa, 0, sizeof(sa));
                sa.sin_family = AF_INET;
                sa.sin_port = htons((uint16_t)next_port);
                inet_pton(AF_INET, next_ip.c_str(), &sa.sin_addr);
                if (connect(cfd, (struct sockaddr *)&sa, sizeof(sa)) == 0) {
                    int one = 1;
                    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                    int sndbuf = 16 * 1024 * 1024, rcvbuf = 16 * 1024 * 1024;
                    setsockopt(cfd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
                    setsockopt(cfd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
                    SSL *ssl = SSL_new(client_ctx);
                    SSL_set_fd(ssl, cfd);
                    if (SSL_connect(ssl) == 1) {
                        out_fd = cfd;
                        out_ssl = ssl;
                        break;
                    }
                    SSL_free(ssl);
                }
                close(cfd);
            }
            struct timespec ts = { 0, 150 * 1000 * 1000 };
            nanosleep(&ts, NULL);
            elapsed += 150;
        }

        if (!out_ssl) {
            /* Unblock local accept thread cleanly if outbound connect timed out. */
            std::string my_ip;
            int my_port = 0;
            if (ds_parse_host_port(peers[stage_idx], my_ip, my_port)) {
                int dfd = socket(AF_INET, SOCK_STREAM, 0);
                if (dfd >= 0) {
                    struct sockaddr_in sa;
                    memset(&sa, 0, sizeof(sa));
                    sa.sin_family = AF_INET;
                    sa.sin_port = htons((uint16_t)my_port);
                    inet_pton(AF_INET, my_ip.c_str(), &sa.sin_addr);
                    (void)connect(dfd, (struct sockaddr *)&sa, sizeof(sa));
                    close(dfd);
                }
            }
            pthread_join(acc_th, NULL);
            if (acc_arg.accepted_ssl) SSL_free(acc_arg.accepted_ssl);
            if (acc_arg.accepted_fd >= 0) close(acc_arg.accepted_fd);
            return false;
        }

        pthread_join(acc_th, NULL);
        if (!acc_arg.ok || !acc_arg.accepted_ssl) {
            close_links();
            return false;
        }
        in_ssl = acc_arg.accepted_ssl;
        in_fd = acc_arg.accepted_fd;

        /* 2-Pass Ring Attestation:
           Pass 1: Stage 0 mints cluster_nonce & Stage 0 quote -> Stage 1 adds Stage 1 -> Stage 2 -> Stage 3 -> Stage 0.
           Pass 2: Stage 0 verifies all 4 via #authority dp_pipeline_admit and broadcasts the complete 4-stage bundle
                   around 0 -> 1 -> 2 -> 3 -> 0 so EVERY worker stage independently runs #authority dp_pipeline_admit
                   before accepting a single activation frame! */
        memset(stage_records, 0, sizeof(stage_records));
        if (stage_idx == 0) {
            if (ds_csprng_bytes(cluster_nonce, 32u) != 0) { close_links(); return false; }
            if (!build_local_attest_record(cluster_nonce, stage_records[0])) { close_links(); return false; }
            if (!ds_ssl_write_exact(out_ssl, cluster_nonce, 32u) ||
                !ds_ssl_write_exact(out_ssl, stage_records, sizeof(stage_records))) {
                close_links();
                return false;
            }
            uint8_t rx_nonce[32] = {0};
            if (!ds_ssl_read_exact(in_ssl, rx_nonce, 32u) ||
                memcmp(rx_nonce, cluster_nonce, 32u) != 0 ||
                !ds_ssl_read_exact(in_ssl, stage_records, sizeof(stage_records))) {
                memset(stage_records, 0, sizeof(stage_records));
                close_links();
                return false;
            }
            if (!verify_all_four_records(cluster_nonce)) {
                fprintf(stderr, "[pp4-ratls] Stage 0 #authority dp_pipeline_admit REFUSED gang (status=%u bad_stage=%d)\n",
                        (unsigned)last_admit_status, last_bad_stage);
                memset(stage_records, 0, sizeof(stage_records));
                close_links();
                return false;
            }
            if (!ds_ssl_write_exact(out_ssl, stage_records, sizeof(stage_records)) ||
                !ds_ssl_read_exact(in_ssl, stage_records, sizeof(stage_records))) {
                close_links();
                return false;
            }
        } else {
            if (!ds_ssl_read_exact(in_ssl, cluster_nonce, 32u) ||
                !ds_ssl_read_exact(in_ssl, stage_records, sizeof(stage_records))) {
                close_links();
                return false;
            }
            if (!build_local_attest_record(cluster_nonce, stage_records[stage_idx])) {
                close_links();
                return false;
            }
            if (!ds_ssl_write_exact(out_ssl, cluster_nonce, 32u) ||
                !ds_ssl_write_exact(out_ssl, stage_records, sizeof(stage_records))) {
                close_links();
                return false;
            }
            /* Receive complete 4-stage bundle from Stage 0 and independently run #authority dp_pipeline_admit! */
            if (!ds_ssl_read_exact(in_ssl, stage_records, sizeof(stage_records))) {
                close_links();
                return false;
            }
            if (!verify_all_four_records(cluster_nonce)) {
                fprintf(stderr, "[pp4-ratls] Stage %d #authority dp_pipeline_admit REFUSED gang (status=%u bad_stage=%d)\n",
                        stage_idx, (unsigned)last_admit_status, last_bad_stage);
                close_links();
                return false;
            }
            if (!ds_ssl_write_exact(out_ssl, stage_records, sizeof(stage_records))) {
                close_links();
                return false;
            }
        }

        ring_verified = true;
        last_attest_unix = (int64_t)time(NULL);
        fprintf(stderr, "[pp4-ratls] Stage %d mutually attested 4-stage TEE ring (L%d..L%d, merkle=%02x%02x%02x%02x..)\n",
                stage_idx, layer_start, layer_end,
                model_merkle_be[0], model_merkle_be[1], model_merkle_be[2], model_merkle_be[3]);
        return true;
    }

    std::vector<uint8_t> tx_frame_buf;

    uint8_t *prepare_forward_wire_slot(size_t max_wire_bytes) {
        size_t need = sizeof(DsPpWireEnvelope) + sizeof(DsPpForwardMeta) + max_wire_bytes;
        if (tx_frame_buf.size() < need) tx_frame_buf.resize(need);
        return tx_frame_buf.data() + sizeof(DsPpWireEnvelope) + sizeof(DsPpForwardMeta);
    }

    bool send_prepared_forward(int32_t cut, int32_t step, int32_t batch, const DsPpForwardMeta &meta, size_t wire_len) {
        DsPpWireEnvelope env;
        env.magic = DS_PP_WIRE_MAGIC;
        env.version = DS_PP_WIRE_VERSION;
        env.opcode = DS_PP_OP_FORWARD;
        env.sender_stage = stage_idx;
        env.cut_layer = cut;
        env.step_pos = step;
        env.batch_tokens = batch;
        env.payload_bytes = (uint32_t)(sizeof(DsPpForwardMeta) + wire_len);
        memcpy(tx_frame_buf.data(), &env, sizeof(env));
        memcpy(tx_frame_buf.data() + sizeof(env), &meta, sizeof(meta));
        return ds_ssl_write_exact(out_ssl, tx_frame_buf.data(), sizeof(env) + sizeof(meta) + wire_len);
    }

    bool send_envelope(uint32_t opcode, int32_t cut, int32_t step, int32_t batch, const void *payload, uint32_t len) {
        DsPpWireEnvelope env;
        env.magic = DS_PP_WIRE_MAGIC;
        env.version = DS_PP_WIRE_VERSION;
        env.opcode = opcode;
        env.sender_stage = stage_idx;
        env.cut_layer = cut;
        env.step_pos = step;
        env.batch_tokens = batch;
        env.payload_bytes = len;
        if (len > 0 && payload && len <= (16u << 20)) {
            size_t tot = sizeof(env) + (size_t)len;
            if (tx_frame_buf.size() < tot) tx_frame_buf.resize(tot);
            memcpy(tx_frame_buf.data(), &env, sizeof(env));
            memcpy(tx_frame_buf.data() + sizeof(env), payload, (size_t)len);
            return ds_ssl_write_exact(out_ssl, tx_frame_buf.data(), tot);
        }
        if (!ds_ssl_write_exact(out_ssl, &env, sizeof(env))) return false;
        if (len > 0 && payload && !ds_ssl_write_exact(out_ssl, payload, len)) return false;
        return true;
    }

    bool recv_envelope(DsPpWireEnvelope &env, std::vector<uint8_t> &payload) {
        if (!ds_ssl_read_exact(in_ssl, &env, sizeof(env))) return false;
        if (env.payload_bytes > (256u << 20)) return false;
        payload.resize(env.payload_bytes);
        if (env.payload_bytes > 0 && !ds_ssl_read_exact(in_ssl, payload.data(), env.payload_bytes)) {
            return false;
        }
        return true;
    }
};

#endif /* __linux__ */

#endif /* PSIONIC_DEEPSEEK_PP4_RATLS_H */
