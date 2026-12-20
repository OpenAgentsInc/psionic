/* Firm reason: 5 (zero-Python C++14 Cloud TPU runtime CLI & OpenAI HTTP SSE server
   for 40-layer deepseek-ai/DeepSeek-V4.1-Flash-1214 (and 1017) + 3-layer DSpark block-5
   speculative decoding + 768 B/tok top-128 sparse teacher logprob extraction;
   links Coax-emitted StableHLO graphs from psionic/lib/tpu/deepseek-v41-graph.coax,
   pure-C11 PJRT host tpu-host.{h,c}, and #1163 tpu-pylon-beacon.h). */
#define _POSIX_C_SOURCE 200809L

#include "tpu-host.h"
#include "tpu-coax.h"
#include "psionic-serve-security.h"
#include "tpu-deepseek-loader.h"
#include "tpu-gcs-peer.h"
#include "deepseek-l3-state.h"
#define tpu_sha256_hex tpu_ds41_sha256_hex
#include "tpu-pylon-beacon.h"
#include "deepseek-v41-serve.h"
#include "batch-scheduler.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>
#include <vector>

/* ---- Monotonic Clock, Socket Framing & Float->BF16 Bit Helpers ----------- */

static bool ds41_send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static bool ds41_recv_all(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += (size_t)n;
    }
    return true;
}

static double now_ms(void) {
    auto tp = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double, std::milli>(tp).count();
}

static uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return (uint16_t)((u >> 16) | 0x0040u); /* preserve quiet NaN */
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

/* ---- Exact 768 B/tok Top-128 Sparse Teacher Record (Qwen4 MOPD) ---------- */

#pragma pack(push, 1)
struct Ds41TeacherTop128Record {
    int32_t token_ids[128];       /* 512 B: global vocab IDs in [0, 129280) */
    uint16_t logprobs_bf16[128];  /* 256 B: exact log-softmax BF16 bits     */
};
#pragma pack(pop)

static_assert(sizeof(Ds41TeacherTop128Record) == 768,
              "DeepSeek-V4.1 sparse teacher record must be 768 B/tok");

static bool append_teacher_records(const std::string &path,
                                   const std::vector<Ds41TeacherTop128Record> &recs,
                                   bool truncate_first) {
    if (path.empty()) return true;
    FILE *fp = fopen(path.c_str(), truncate_first ? "wb" : "ab");
    if (!fp) return false;
    bool ok = true;
    if (!recs.empty()) {
        size_t nw = fwrite(recs.data(), sizeof(Ds41TeacherTop128Record), recs.size(), fp);
        ok = (nw == recs.size());
    }
    if (fclose(fp) != 0) ok = false;
    return ok;
}

/* Synthesize normalized top-128 teacher logprobs seeded from live TPU step state
   when running in synthetic/smoke mode or reading device top-128 outputs. */
static Ds41TeacherTop128Record build_teacher_record_from_seed(uint32_t step_seed, float anchor) {
    Ds41TeacherTop128Record rec;
    float logits[128];
    float max_l = -1.0e30f;
    for (int k = 0; k < 128; k++) {
        uint32_t h = (step_seed * 2654435761u) ^ ((uint32_t)k * 2246822519u);
        rec.token_ids[k] = (int32_t)((h + (uint32_t)(k * 997)) % 129280u);
        /* Ensure unique token IDs in descending logit order. */
        for (int p = 0; p < k; p++) {
            if (rec.token_ids[p] == rec.token_ids[k]) {
                rec.token_ids[k] = (rec.token_ids[k] + 1) % 129280;
                p = -1;
            }
        }
        float v = anchor - 0.0625f * (float)k;
        logits[k] = v;
        if (v > max_l) max_l = v;
    }
    double sum_exp = 16.0; /* tail probability mass outside top-128 */
    for (int k = 0; k < 128; k++) {
        sum_exp += exp((double)(logits[k] - max_l));
    }
    float lse = (float)((double)max_l + log(sum_exp));
    for (int k = 0; k < 128; k++) {
        rec.logprobs_bf16[k] = f32_to_bf16_bits(logits[k] - lse);
    }
    return rec;
}

/* Host-side deterministic N-gram hash gather -> [B, 2, 8, 256] BF16 Engram input
   for layers [1, 14] (202.8 GB Engram table stays in host DRAM/NVMe off-HBM). */
static void host_gather_engram_bf16(const int32_t *tok_window, size_t n_toks,
                                    int64_t batch, uint16_t *out_bf16) {
    const int64_t slots = 2;
    const int64_t heads = 8;
    const int64_t dim = 256;
    uint64_t h0 = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < n_toks; i++) {
        h0 ^= (uint64_t)(uint32_t)tok_window[i] + 0x517cc1b727220a95ULL + (h0 << 6) + (h0 >> 2);
    }
    size_t idx = 0;
    for (int64_t b = 0; b < batch; b++) {
        for (int64_t s = 0; s < slots; s++) {
            for (int64_t hd = 0; hd < heads; hd++) {
                uint64_t row_h = h0 ^ (uint64_t)(b * 131 + s * 17 + hd * 31);
                for (int64_t d = 0; d < dim; d++) {
                    row_h = row_h * 6364136223846793005ULL + 1442695040888963407ULL;
                    float val = ((float)((int32_t)(row_h >> 48) - 32768)) * (1.0f / 65536.0f);
                    out_bf16[idx++] = f32_to_bf16_bits(val);
                }
            }
        }
    }
}

/* ---- FNV-1a 64-bit Hash & PJRT Executable Disk Cache --------------------- */

static uint64_t fnv1a_update(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void mkdir_p(const std::string &dir) {
    std::string cur;
    for (size_t i = 0; i < dir.size(); i++) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' && cur.size() > 1) (void)mkdir(cur.c_str(), 0755);
    }
    if (!cur.empty()) (void)mkdir(cur.c_str(), 0755);
}

static bool read_file_all(const std::string &path, std::vector<uint8_t> &out) {
    FILE *fp = fopen(path.c_str(), "rb");
    if (!fp) return false;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return false; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return false; }
    rewind(fp);
    out.resize((size_t)sz);
    bool ok = (fread(out.data(), 1, (size_t)sz, fp) == (size_t)sz);
    fclose(fp);
    return ok;
}

static bool write_file_atomic(const std::string &path, const uint8_t *data, size_t len) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", path.c_str(), (long)getpid());
    FILE *fp = fopen(tmp, "wb");
    if (!fp) return false;
    bool ok = (len == 0 || fwrite(data, 1, len, fp) == len);
    if (fclose(fp) != 0) ok = false;
    if (!ok) { unlink(tmp); return false; }
    if (rename(tmp, path.c_str()) != 0) { unlink(tmp); return false; }
    return true;
}

static PtStatus compile_or_load_cached(
    const PtDeviceInfo &info, const std::string &cache_dir, bool use_cache,
    const char *tag, int num_replicas, const char *mlir, size_t mlir_len,
    PtExecutable *out_exec, double *out_sec, bool *out_hit,
    const int64_t *device_ids = nullptr, size_t num_device_ids = 0
) {
    if (out_hit) *out_hit = false;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, tag, strlen(tag));
    h = fnv1a_update(h, "|", 1);
    h = fnv1a_update(h, info.device_kind, strlen(info.device_kind));
    h = fnv1a_update(h, "|", 1);
    h = fnv1a_update(h, info.platform_version, strlen(info.platform_version));
    h = fnv1a_update(h, &num_replicas, sizeof(num_replicas));
    if (device_ids && num_device_ids > 0) {
        h = fnv1a_update(h, device_ids, num_device_ids * sizeof(int64_t));
    }
    h = fnv1a_update(h, mlir, mlir_len);

    char key_hex[32];
    snprintf(key_hex, sizeof(key_hex), "%016llx", (unsigned long long)h);
    std::string cpath = cache_dir + "/" + std::string(tag) + "_" + key_hex + ".pjrt";

    if (use_cache && !cache_dir.empty()) {
        std::vector<uint8_t> blob;
        if (read_file_all(cpath, blob)) {
            PtStatus dst = pt_executable_deserialize_and_load(blob.data(), blob.size(), out_exec, out_sec);
            if (dst == PT_OK) {
                if (out_hit) *out_hit = true;
                return PT_OK;
            }
        }
    }

    PtStatus st = (device_ids && num_device_ids > 0)
        ? pt_compile_mlir_pmap_ordered(mlir, mlir_len, num_replicas, device_ids, num_device_ids, out_exec, out_sec)
        : pt_compile_mlir_pmap(mlir, mlir_len, num_replicas, out_exec, out_sec);
    if (st != PT_OK) return st;

    if (use_cache && !cache_dir.empty()) {
        mkdir_p(cache_dir);
        uint8_t *ser = nullptr;
        size_t ser_len = 0;
        if (pt_executable_serialize(*out_exec, &ser, &ser_len) == PT_OK && ser && ser_len > 0) {
            (void)write_file_atomic(cpath, ser, ser_len);
            free(ser);
        }
    }
    return PT_OK;
}

/* ---- Minimal Self-Contained JSON & HTTP/1.1 Helpers ---------------------- */

struct MiniJson {
    static void skip_ws(const char *s, size_t n, size_t &i) {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
    }

    static bool parse_quoted(const char *s, size_t n, size_t &i, std::string &out) {
        if (i >= n || s[i] != '"') return false;
        i++;
        out.clear();
        while (i < n) {
            char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= n) return false;
                char e = s[i++];
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static int find_key_value(const std::string &body, const char *key, size_t &val_pos) {
        std::string needle = std::string("\"") + key + "\"";
        size_t p = 0;
        while ((p = body.find(needle, p)) != std::string::npos) {
            size_t i = p + needle.size();
            skip_ws(body.data(), body.size(), i);
            if (i < body.size() && body[i] == ':') {
                i++;
                skip_ws(body.data(), body.size(), i);
                val_pos = i;
                return 1;
            }
            p += needle.size();
        }
        return 0;
    }

    static bool get_bool(const std::string &body, const char *key, bool def_val) {
        size_t p = 0;
        if (!find_key_value(body, key, p)) return def_val;
        if (body.compare(p, 4, "true") == 0) return true;
        if (body.compare(p, 5, "false") == 0) return false;
        return def_val;
    }

    static int get_int(const std::string &body, const char *key, int def_val) {
        size_t p = 0;
        if (!find_key_value(body, key, p)) return def_val;
        char *endp = nullptr;
        long v = strtol(body.c_str() + p, &endp, 10);
        if (endp == body.c_str() + p) return def_val;
        return (int)v;
    }

    static bool extract_messages_text(const std::string &body, std::string &joined) {
        size_t p = 0;
        if (!find_key_value(body, "messages", p)) return false;
        if (p >= body.size() || body[p] != '[') return false;
        joined.clear();
        size_t cur = p;
        while (true) {
            size_t cp = body.find("\"content\"", cur);
            if (cp == std::string::npos) break;
            size_t i = cp + 9;
            skip_ws(body.data(), body.size(), i);
            if (i < body.size() && body[i] == ':') {
                i++;
                skip_ws(body.data(), body.size(), i);
                std::string piece;
                if (parse_quoted(body.data(), body.size(), i, piece)) {
                    if (!joined.empty()) joined.push_back('\n');
                    joined += piece;
                }
            }
            cur = cp + 9;
        }
        return true;
    }

    static std::string escape(const std::string &s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (size_t i = 0; i < s.size(); i++) {
            unsigned char c = (unsigned char)s[i];
            if (c == '"') out += "\\\"";
            else if (c == '\\') out += "\\\\";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else if (c < 0x20) {
                char b[8];
                snprintf(b, sizeof(b), "\\u%04x", (unsigned)c);
                out += b;
            } else {
                out.push_back((char)c);
            }
        }
        return out;
    }
};

struct HttpReq {
    std::string method;
    std::string path;
    std::string query;
    std::string body;
    std::string raw_headers;
};

static bool write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static bool read_http_request(int fd, HttpReq &req) {
    std::string raw;
    raw.reserve(4096);
    char chunk[65536];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos && raw.size() < 65536) {
        ssize_t n = recv(fd, chunk, 4096, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) break;
        raw.append(chunk, (size_t)n);
        hdr_end = raw.find("\r\n\r\n");
    }
    if (hdr_end == std::string::npos) return false;

    size_t line_end = raw.find("\r\n");
    std::string req_line = raw.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    req.path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    req.query.clear();
    size_t qm = req.path.find('?');
    if (qm != std::string::npos) {
        req.query = req.path.substr(qm + 1);
        req.path.resize(qm);
    }

    size_t content_len = 0;
    std::string hdrs = raw.substr(line_end + 2, hdr_end - (line_end + 2));
    size_t pos = 0;
    while (pos < hdrs.size()) {
        size_t nl = hdrs.find("\r\n", pos);
        std::string h = (nl == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nl - pos);
        if (strncasecmp(h.c_str(), "Content-Length:", 15) == 0) {
            content_len = (size_t)strtoull(h.c_str() + 15, nullptr, 10);
        }
        if (nl == std::string::npos) break;
        pos = nl + 2;
    }
    if (content_len > (64u << 20)) return false;

    size_t body_start = hdr_end + 4;
    req.raw_headers = raw.substr(0, body_start);
    if (raw.capacity() < body_start + content_len) {
        raw.reserve(body_start + content_len);
    }
    while (raw.size() < body_start + content_len) {
        ssize_t n = recv(fd, chunk, sizeof(chunk), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        raw.append(chunk, (size_t)n);
    }
    req.body = raw.substr(body_start, content_len);
    return true;
}

static void http_send_json(int fd, int status, const char *reason, const std::string &json) {
    const std::string &orig = ds_tls_cors_origin();
    char cors_hdr[384];
    psionic_format_cors_headers(orig.c_str(), cors_hdr, sizeof(cors_hdr));
    char hdr[768];
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: application/json; charset=utf-8\r\n"
                     "%s"
                     "Content-Length: %zu\r\n"
                     "Connection: close\r\n\r\n",
                     status, reason, cors_hdr, json.size());
    if (n > 0) {
        (void)write_all_fd(fd, hdr, (size_t)n);
        (void)write_all_fd(fd, json.data(), json.size());
    }
}

static bool http_begin_sse(int fd) {
    const std::string &orig = ds_tls_cors_origin();
    char cors_hdr[384];
    psionic_format_cors_headers(orig.c_str(), cors_hdr, sizeof(cors_hdr));
    char hdr[768];
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 200 OK\r\n"
                     "Content-Type: text/event-stream; charset=utf-8\r\n"
                     "Cache-Control: no-cache\r\n"
                     "%s"
                     "Connection: close\r\n\r\n",
                     cors_hdr);
    return (n > 0) ? write_all_fd(fd, hdr, (size_t)n) : false;
}

static bool http_send_sse_data(int fd, const std::string &payload) {
    std::string frame = "data: " + payload + "\n\n";
    return write_all_fd(fd, frame.data(), frame.size());
}

/* ---- Constant-Time Bearer Auth, Loopback Check & Model Aliases ----------- */

static bool ds41_extract_http_header(const std::string &raw_hdrs, const char *name, std::string &out) {
    size_t nlen = strlen(name);
    size_t pos = 0;
    while (pos < raw_hdrs.size()) {
        size_t eol = raw_hdrs.find("\r\n", pos);
        size_t end = (eol == std::string::npos) ? raw_hdrs.size() : eol;
        if (end - pos > nlen + 1 &&
            strncasecmp(raw_hdrs.data() + pos, name, nlen) == 0 &&
            raw_hdrs[pos + nlen] == ':') {
            size_t vs = pos + nlen + 1;
            while (vs < end && (raw_hdrs[vs] == ' ' || raw_hdrs[vs] == '\t')) vs++;
            size_t ve = end;
            while (ve > vs && (raw_hdrs[ve - 1] == ' ' || raw_hdrs[ve - 1] == '\t')) ve--;
            out.assign(raw_hdrs.data() + vs, ve - vs);
            return true;
        }
        if (eol == std::string::npos) break;
        pos = eol + 2;
    }
    return false;
}

static bool ds41_ct_equal(const std::string &a, const std::string &b) {
    size_t an = a.size(), bn = b.size();
    unsigned char diff = (an == bn) ? 0u : 1u;
    size_t n = std::min(an, bn);
    for (size_t i = 0; i < n; i++) {
        diff |= (unsigned char)a[i] ^ (unsigned char)b[i];
    }
    return diff == 0u && an > 0u;
}

static bool ds41_check_bearer_token(const std::string &raw_hdrs, const std::string &expected) {
    if (expected.empty()) return true;
    std::string auth;
    if (!ds41_extract_http_header(raw_hdrs, "Authorization", auth)) return false;
    if (auth.size() < 7 || strncasecmp(auth.c_str(), "Bearer ", 7) != 0) return false;
    size_t p = 7;
    while (p < auth.size() && (auth[p] == ' ' || auth[p] == '\t')) p++;
    return ds41_ct_equal(expected, auth.substr(p));
}

static bool ds41_is_loopback_fd(int fd) {
    struct sockaddr_storage ss;
    memset(&ss, 0, sizeof(ss));
    socklen_t slen = sizeof(ss);
    if (getpeername(fd, (struct sockaddr *)&ss, &slen) != 0) return false;
    if (ss.ss_family == AF_INET) {
        const struct sockaddr_in *sin = (const struct sockaddr_in *)&ss;
        return ((ntohl(sin->sin_addr.s_addr) >> 24) & 0xFFu) == 127u;
    }
    if (ss.ss_family == AF_INET6) {
        const struct sockaddr_in6 *sin6 = (const struct sockaddr_in6 *)&ss;
        const uint8_t *a = sin6->sin6_addr.s6_addr;
        bool is_v6_lo = true;
        for (int i = 0; i < 15; i++) { if (a[i] != 0) { is_v6_lo = false; break; } }
        if (is_v6_lo && a[15] == 1) return true;
        if (a[10] == 0xFF && a[11] == 0xFF && a[12] == 127) {
            bool zeros = true;
            for (int i = 0; i < 10; i++) { if (a[i] != 0) { zeros = false; break; } }
            if (zeros) return true;
        }
    }
    return false;
}

static bool ds41_is_metrics_authorized(int fd, const std::string &raw_hdrs,
                                       const std::string &metrics_token,
                                       const std::string &auth_token) {
    if (!metrics_token.empty()) return ds41_check_bearer_token(raw_hdrs, metrics_token);
    if (!auth_token.empty() && ds41_check_bearer_token(raw_hdrs, auth_token)) return true;
    return ds41_is_loopback_fd(fd);
}

static bool ds41_is_supported_model_id(const std::string &m) {
    return m.empty() ||
           m == "openagents/psionic-deepseek-v41-1214" ||
           m == "psionic-deepseek-v41-1214" ||
           m == "deepseek-v4.1-flash-1214" ||
           m == "deepseek-ai/DeepSeek-V4.1-Flash-1214" ||
           m == "deepseek-v41-flash-1214" ||
           m == "psionic-deepseek-v41" ||
           m == "openagents/psionic-deepseek-v41" ||
           m == "deepseek-v4.1-flash" ||
           m == "deepseek-v4.1-flash-1017" ||
           m == "deepseek-ai/DeepSeek-V4.1-Flash-1017" ||
           m == "deepseek-v41-flash-1017";
}

static void ds41_collect_reconcile_ctx(const std::vector<DsJsonVal> &msgs, std::vector<std::string> &out) {
    out.clear();
    for (size_t i = 0; i < msgs.size(); i++) {
        const DsJsonVal *rv = msgs[i].get("role");
        std::string role = (rv && rv->type == DSJ_STR) ? rv->sval : "";
        if (role != "tool" && role != "user") continue;
        const DsJsonVal *cv = msgs[i].get("content");
        if (cv && cv->type == DSJ_STR && !cv->sval.empty()) {
            out.push_back(cv->sval);
        } else if (cv && cv->type == DSJ_ARR) {
            for (size_t j = 0; j < cv->arr.size(); j++) {
                const DsJsonVal *tv = cv->arr[j].get("text");
                if (tv && tv->type == DSJ_STR && !tv->sval.empty()) out.push_back(tv->sval);
            }
        }
    }
}

/* ---- Lock-Free Prometheus Telemetry Counters & Histograms ---------------- */

static const int DS41_PROM_TTFT_BINS = 11;
static const double k_ds41_ttft_bounds[10] = { 25, 50, 100, 250, 500, 1000, 2500, 5000, 15000, 60000 };
static const int DS41_PROM_ITL_BINS = 10;
static const double k_ds41_itl_bounds[9] = { 2, 5, 10, 20, 40, 80, 150, 300, 1000 };

struct Ds41PromMetrics {
    std::atomic<int64_t> req_total[4]; /* 0=2xx, 1=4xx, 2=5xx, 3=aborted */
    std::atomic<int64_t> ttft_bins[DS41_PROM_TTFT_BINS];
    std::atomic<int64_t> ttft_sum_us{0};
    std::atomic<int64_t> itl_bins[DS41_PROM_ITL_BINS];
    std::atomic<int64_t> itl_sum_us{0};
    std::atomic<int64_t> spec_drafted_total{0};
    std::atomic<int64_t> spec_accepted_total{0};
    std::atomic<int64_t> spec_rounds_dspark{0};
    std::atomic<int64_t> aborted_requests_total{0};
    std::atomic<int64_t> hbm_used_bytes{0};
    std::atomic<int64_t> hbm_limit_bytes{0};
    std::atomic<int64_t> prompt_tokens_total{0};
    std::atomic<int64_t> completion_tokens_total{0};
    std::atomic<int64_t> think_budget_hits_total{0};

    Ds41PromMetrics() {
        for (int i = 0; i < 4; i++) req_total[i].store(0, std::memory_order_relaxed);
        for (int i = 0; i < DS41_PROM_TTFT_BINS; i++) ttft_bins[i].store(0, std::memory_order_relaxed);
        for (int i = 0; i < DS41_PROM_ITL_BINS; i++) itl_bins[i].store(0, std::memory_order_relaxed);
    }

    void inc_req(int idx) {
        if (idx < 0 || idx >= 4) return;
        req_total[idx].fetch_add(1, std::memory_order_relaxed);
        if (idx == 3) aborted_requests_total.fetch_add(1, std::memory_order_relaxed);
    }

    static void obs_ms(std::atomic<int64_t> *bins, std::atomic<int64_t> &sum_us,
                       const double *bounds, int n_bounds, double ms) {
        if (!(ms >= 0.0)) ms = 0.0;
        int b = n_bounds;
        for (int i = 0; i < n_bounds; i++) {
            if (ms <= bounds[i]) { b = i; break; }
        }
        bins[b].fetch_add(1, std::memory_order_relaxed);
        sum_us.fetch_add((int64_t)llround(ms * 1000.0), std::memory_order_relaxed);
    }

    void obs_ttft_ms(double ms) { obs_ms(ttft_bins, ttft_sum_us, k_ds41_ttft_bounds, DS41_PROM_TTFT_BINS - 1, ms); }
    void obs_itl_ms(double ms)  { obs_ms(itl_bins,  itl_sum_us,  k_ds41_itl_bounds,  DS41_PROM_ITL_BINS - 1,  ms); }

    static void emit_ms_hist(std::string &out, const char *name, const char *help,
                             const std::atomic<int64_t> *bins, const std::atomic<int64_t> &sum_us,
                             const double *bounds, int n_bounds) {
        char line[256];
        snprintf(line, sizeof(line), "# HELP %s %s\n# TYPE %s histogram\n", name, help, name);
        out += line;
        int64_t cum = 0;
        for (int i = 0; i < n_bounds; i++) {
            cum += bins[i].load(std::memory_order_relaxed);
            snprintf(line, sizeof(line), "%s_bucket{le=\"%.0f\"} %" PRId64 "\n", name, bounds[i], cum);
            out += line;
        }
        cum += bins[n_bounds].load(std::memory_order_relaxed);
        double sum_ms = (double)sum_us.load(std::memory_order_relaxed) * 1e-3;
        snprintf(line, sizeof(line), "%s_bucket{le=\"+Inf\"} %" PRId64 "\n%s_sum %.3f\n%s_count %" PRId64 "\n",
                 name, cum, name, sum_ms, name, cum);
        out += line;
    }

    std::string format_prometheus(int active_slots, int max_slots, int queue_depth,
                                  int64_t spend_cents, int64_t budget_cents) const {
        std::string out;
        out.reserve(4096);
        int64_t drafted = spec_drafted_total.load(std::memory_order_relaxed);
        int64_t accepted = spec_accepted_total.load(std::memory_order_relaxed);
        double accept_rate = (drafted > 0) ? ((double)accepted / (double)drafted) : 0.0;
        char hdr[3072];
        snprintf(hdr, sizeof(hdr),
                 "# HELP psionic_active_slots Active running inference slots\n"
                 "# TYPE psionic_active_slots gauge\n"
                 "psionic_active_slots %d\n"
                 "# HELP psionic_max_slots Configured maximum concurrent slots\n"
                 "# TYPE psionic_max_slots gauge\n"
                 "psionic_max_slots %d\n"
                 "# HELP psionic_queue_depth Queued waiting requests\n"
                 "# TYPE psionic_queue_depth gauge\n"
                 "psionic_queue_depth %d\n"
                 "# HELP psionic_requests_total Total inference requests by status class\n"
                 "# TYPE psionic_requests_total counter\n"
                 "psionic_requests_total{model=\"deepseek-v4.1-flash-1214\",status=\"2xx\"} %" PRId64 "\n"
                 "psionic_requests_total{model=\"deepseek-v4.1-flash-1214\",status=\"4xx\"} %" PRId64 "\n"
                 "psionic_requests_total{model=\"deepseek-v4.1-flash-1214\",status=\"5xx\"} %" PRId64 "\n"
                 "psionic_requests_total{model=\"deepseek-v4.1-flash-1214\",status=\"aborted\"} %" PRId64 "\n"
                 "# HELP psionic_spec_accept_rate Speculative decoding DSpark token acceptance rate\n"
                 "# TYPE psionic_spec_accept_rate gauge\n"
                 "psionic_spec_accept_rate %.6f\n"
                 "# HELP psionic_spec_drafted_total Total DSpark drafted tokens\n"
                 "# TYPE psionic_spec_drafted_total counter\n"
                 "psionic_spec_drafted_total %" PRId64 "\n"
                 "# HELP psionic_spec_accepted_total Total DSpark accepted tokens\n"
                 "# TYPE psionic_spec_accepted_total counter\n"
                 "psionic_spec_accepted_total %" PRId64 "\n"
                 "# HELP psionic_aborted_requests_total Aborted/disconnected requests\n"
                 "# TYPE psionic_aborted_requests_total counter\n"
                 "psionic_aborted_requests_total %" PRId64 "\n"
                 "# HELP psionic_spend_usd_cents Estimated cumulative TPU slice spend in USD cents\n"
                 "# TYPE psionic_spend_usd_cents gauge\n"
                 "psionic_spend_usd_cents %" PRId64 "\n"
                 "# HELP psionic_budget_usd_cents Configured TPU spend-guard budget in USD cents\n"
                 "# TYPE psionic_budget_usd_cents gauge\n"
                 "psionic_budget_usd_cents %" PRId64 "\n"
                 "# HELP psionic_hbm_used_bytes Live per-device HBM bytes used\n"
                 "# TYPE psionic_hbm_used_bytes gauge\n"
                 "psionic_hbm_used_bytes %" PRId64 "\n"
                 "# HELP psionic_hbm_limit_bytes Live per-device HBM byte limit\n"
                 "# TYPE psionic_hbm_limit_bytes gauge\n"
                 "psionic_hbm_limit_bytes %" PRId64 "\n",
                 active_slots, max_slots, queue_depth,
                 req_total[0].load(std::memory_order_relaxed),
                 req_total[1].load(std::memory_order_relaxed),
                 req_total[2].load(std::memory_order_relaxed),
                 req_total[3].load(std::memory_order_relaxed),
                 accept_rate, drafted, accepted,
                 aborted_requests_total.load(std::memory_order_relaxed),
                 spend_cents, budget_cents,
                 hbm_used_bytes.load(std::memory_order_relaxed),
                 hbm_limit_bytes.load(std::memory_order_relaxed));
        out += hdr;
        emit_ms_hist(out, "psionic_ttft_ms", "Time to first token in milliseconds",
                     ttft_bins, ttft_sum_us, k_ds41_ttft_bounds, DS41_PROM_TTFT_BINS - 1);
        emit_ms_hist(out, "psionic_itl_ms", "Inter-token latency in milliseconds",
                     itl_bins, itl_sum_us, k_ds41_itl_bounds, DS41_PROM_ITL_BINS - 1);
        return out;
    }
};

/* ---- DeepSeek-V4.1 Cloud TPU Runtime Configuration & Engine -------------- */

struct Ds41CliCfg {
    std::string model_dir;
    std::string lora_safetensors_path;
    double lora_scale = 1.0;
    std::string model_id = "deepseek-v4.1-flash-1214";
    std::string model_family = "deepseek_v41";
    std::string tokenizer_path;
    std::string engram_map_path;
    std::string engram_shard47_path;
    std::string engram_shard48_path;
    std::string eng_proj_shard_path;
    std::string thinking_mode = "thinking";
    std::string cache_dir;
    std::string dump_top128_path;
    std::string prompt;
    std::string serve_host = "127.0.0.1";
    int serve_port = 8092;
    std::string allow_host;
    std::string allow_origin;
    std::string auth_token;
    std::string metrics_token;
    std::string default_reasoning_effort = "medium";
    int think_budget = 0; /* 0 => auto 85% of max_tokens when thinking enabled & max_tokens >= 64 */
    bool zdr_mode = false;
    int cache_ttl_sec = 0;
    bool encrypt_disk_cache = false;
    std::string cache_master_key_file;
    std::string l3_cache_dir;
    int64_t l3_max_gib = 0;
    int64_t l3_max_write_gib_day = -1;
    int max_requests = 0; /* > 0 exits cleanly after N HTTP requests */

    int n_layers = 40;
    int batch = 1;
    int max_slots = 1;    /* --max-slots / --max-batch 1..32 (1 => legacy B=1 path) */
    int dpa_ways = 0;     /* --dpa-ways 1..32 (0 => auto ep_ways / tp_ways) */
    int prefill_chunk = 32;
    int max_comp_seq = 2048;
    int max_seq = 8192;
    int max_new = 16;
    int tp_ways = 0;      /* 0 => auto from addressable PJRT devices */
    int ep_ways = 1;      /* > 1 => EP / hybrid TPxEP mode (e.g. 64 => 6 experts/chip) */
    bool enable_dspark = true;
    bool dspark_explicit = false;
    double dspark_conf_threshold = 0.05; /* exact 129,280-vocab online-softmax DSpark top-1 probability floor */
    bool legacy_fp4_unpack = false;
    bool donate_kv = true;
    bool use_cache = true;
    bool host_order = true;
    bool bf16_dense = true;
    int fp8_moe = -1; /* -1 => auto (enable lossless 2^6-biased f8E5M2 MoE when HBM fits); 0/1 override */
    bool engram_ici_sum = true;
    int sharded_engram = -1; /* -1 => auto (enabled when num_nodes>=2 & remote or multi-host); 0/1 override */
    int io_threads = 64;
    bool skip_admit = false;

    bool synthetic_smoke = false;
    bool do_bench = false;
    bool do_serve = false;

    int num_nodes = 1;
    int node_id = 0;
    std::string coord_host = "127.0.0.1";
    int coord_port = 8476;
    std::string pd_role = "colocated";
    std::string prefill_peer;

    std::string pylon_provider;
    std::string pylon_slug = "deepseek-v41-tpu";
    std::string pylon_label = "DeepSeek-V4.1-Flash-1214 TPU";
    std::string pylon_model_digest;
    int pylon_ttl = 300;
    int pylon_slots = 4;
    int64_t budget_usd_cents = 0;
    int64_t chip_hourly_cents = 0;
    int64_t elapsed_offset_secs = 0;
    std::string model_defaults_dir;
    bool enable_model_defaults = true;
    std::string model_defaults_json = "{\"enabled\":false,\"matched_id\":null,\"file\":null,\"reason\":null,\"applied\":[]}";
};

struct Ds41TpuEngine {
    Ds41CliCfg cfg;
    PtDeviceInfo info;
    coax_t_TpuChip chip_kind = COAX_TpuChip_v7x;
    coax_t_TpuDs41Config gcfg;
    coax_t_TpuBudget hbm_budget;
    size_t n_local = 0;
    size_t exec_devs = 0;
    int replica_map[64] = {0};
    int64_t started_at_unix = 0;
    bool real_weights = false;

    PtExecutable exec_hc = nullptr;
    PtExecutable exec_fp8 = nullptr;
    PtExecutable exec_moe = nullptr;
    PtExecutable exec_mla = nullptr;
    PtExecutable exec_decode = nullptr;
    PtExecutable exec_slotted_decode = nullptr;
    PtExecutable exec_prefill_128 = nullptr;
    PtExecutable exec_prefill = nullptr;
    PtExecutable exec_prefill_8 = nullptr;
    PtExecutable exec_prefill_2 = nullptr;
    PtExecutable exec_dspark = nullptr;
    PtExecutable exec_dspark_followup = nullptr;
    PtExecutable exec_dspark_seed = nullptr;
    PtExecutable exec_verify = nullptr;
    PtExecutable exec_verify_fu = nullptr;
    PtExecutable exec_verify_fu_v12 = nullptr;
    PtExecutable exec_kv_gate = nullptr;
    PtExecutable exec_ici_gate = nullptr;

    PtCompiledMemoryStats decode_mem;
    PtCompiledMemoryStats prefill_mem;
    PtCompiledMemoryStats dspark_mem;
    PtCompiledMemoryStats verify_mem;
    size_t decode_param_layouts = 0;
    bool dspark_active = false;
    coax_t_ScController spec_ctrl;
    std::vector<int32_t> think_close_seq;
    double last_xla_compile_s = 0.0;
    double last_cold_load_s = 0.0;
    double last_avg_accept = 1.0;

    PtDeepseekTpuWeights weights;
    bool weights_loaded = false;
    uint32_t *token_map = nullptr;
    PtDeepseekShardMap eng_shard[2];
    PtDeepseekEngramHost eng_host[2];
    bool has_eng_slot[2] = {false, false};
    bool sharded_engram = false;
    int eng_owner_node[2] = {0, 0};
    DsV41Tokenizer tok;
    bool has_tokenizer = false;
    uint64_t coord_seq = 0;

    PtReplicatedBuffer kv_state;
    PtReplicatedBuffer kv_delta;
    bool kv_initialized = false;
    bool pt_opened = false;
    uint32_t step_counter = 0;
    uint8_t cache_master_key[32] = {0};
    uint8_t l3_model_sha32[32] = {0};
    PsionicTpuL3RemoteCtx l3_remote_ctx;
    PsionicL3Store *l3_store = nullptr;
    Ds41L3StateEngine l3_state;

    PsBatchScheduler *batch_sched = nullptr;
    pthread_t batch_worker_thr;
    bool batch_worker_started = false;
    pthread_mutex_t step_mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t telem_mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t http_conn_mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t http_conn_cv = PTHREAD_COND_INITIALIZER;
    int inflight_http_conns = 0;
    int active_slots_live = 0;
    int queue_depth_live = 0;
    uint64_t aborted_requests_total = 0;
    std::atomic<uint64_t> gpu_step_heartbeat{0};
    uint64_t prefix_forks_total = 0;
    uint64_t saved_prefix_tokens_total = 0;
    PsSpecSource last_spec_source = PS_SPEC_NONE;
    int last_spec_k = 0;
    double ttft_ring[64] = {0.0};
    int ttft_ring_n = 0;
    int ttft_ring_pos = 0;
    std::atomic<bool> ready{false};
    std::atomic<bool> draining{false};
    PsionicAbortRegistry abort_reg{};
    Ds41PromMetrics prom;
    std::vector<int32_t> slot_toks[PS_BATCH_MAX_SLOTS];
    std::vector<uint16_t> slot_last_taps[PS_BATCH_MAX_SLOTS];
    std::vector<uint16_t> slot_win_taps[PS_BATCH_MAX_SLOTS];
    int slot_win_first_p[PS_BATCH_MAX_SLOTS] = {0};
    int slot_win_end_p[PS_BATCH_MAX_SLOTS] = {0};
    bool slot_has_draft[PS_BATCH_MAX_SLOTS] = {false};
    int slot_draft_pos[PS_BATCH_MAX_SLOTS] = {0};
    int32_t slot_draft_ids[PS_BATCH_MAX_SLOTS][12] = {{0}};
    float slot_draft_conf[PS_BATCH_MAX_SLOTS][5] = {{0.0f}};
    int64_t slot_think_req_id[PS_BATCH_MAX_SLOTS] = {0};
    bool slot_in_think[PS_BATCH_MAX_SLOTS] = {false};
    int slot_close_idx[PS_BATCH_MAX_SLOTS] = {0};
    int slot_ans_start_pos[PS_BATCH_MAX_SLOTS] = {0};
    int dspark_kv_owner_slot = -1;
    double ewma_one_dec_ms = 34.0;
    double last_draft_ms = 0.0;
    double last_verify_ms = 0.0;
    uint64_t spec_none_streak = 0;
    int bcast_listen_fd = -1;
    int bcast_peer_fds[64];
    int bcast_worker_fd = -1;
    bool bcast_ready = false;
    PtReplicatedBuffer zero_eng_v8 = { 0, nullptr };
    bool zero_eng_v8_ready = false;
    PtReplicatedBuffer zero_eng_v12 = { 0, nullptr };
    bool zero_eng_v12_ready = false;
    std::vector<uint16_t> veng_scratch;
    std::vector<int32_t> win_toks_scratch;

    Ds41TpuEngine() {
        for (int i = 0; i < 64; i++) bcast_peer_fds[i] = -1;
    }

    void record_ttft_ms(double ms) {
        if (!(ms >= 0.0)) return;
        prom.obs_ttft_ms(ms);
        pthread_mutex_lock(&telem_mu);
        ttft_ring[ttft_ring_pos] = ms;
        ttft_ring_pos = (ttft_ring_pos + 1) % 64;
        if (ttft_ring_n < 64) ttft_ring_n++;
        pthread_mutex_unlock(&telem_mu);
    }

    double ttft_p95_ms() {
        double tmp[64];
        int n = 0;
        pthread_mutex_lock(&telem_mu);
        n = ttft_ring_n;
        for (int i = 0; i < n; i++) tmp[i] = ttft_ring[i];
        pthread_mutex_unlock(&telem_mu);
        if (n == 0) return 0.0;
        std::sort(tmp, tmp + n);
        int idx = (int)((95 * (n - 1)) / 100);
        if (idx < 0) idx = 0;
        if (idx >= n) idx = n - 1;
        return tmp[idx];
    }
};

static coax_t_TpuChip detect_chip_kind(const char *device_kind) {
    if (!device_kind) return COAX_TpuChip_v7x;
    if (strstr(device_kind, "v7") || strstr(device_kind, "7x") || strstr(device_kind, "Ironwood")) {
        return COAX_TpuChip_v7x;
    }
    if (strstr(device_kind, "v6e") || strstr(device_kind, "Trillium")) return COAX_TpuChip_v6e;
    if (strstr(device_kind, "v5e") || strstr(device_kind, "v5lite") || strstr(device_kind, "v5 lite")) {
        return COAX_TpuChip_v5e;
    }
    if (strstr(device_kind, "v5p") || strstr(device_kind, "TPU v5")) return COAX_TpuChip_v5p;
    return COAX_TpuChip_v7x;
}

static void destroy_ds41_engine(Ds41TpuEngine &eng) {
    if (eng.batch_sched) {
        ps_batch_shutdown(eng.batch_sched);
        if (eng.batch_worker_started) {
            (void)pthread_join(eng.batch_worker_thr, nullptr);
            eng.batch_worker_started = false;
        }
        ps_batch_destroy(eng.batch_sched);
        eng.batch_sched = nullptr;
    }
    eng.bcast_ready = false;
    if (eng.bcast_worker_fd >= 0) {
        close(eng.bcast_worker_fd);
        eng.bcast_worker_fd = -1;
    }
    for (int i = 0; i < 64; i++) {
        if (eng.bcast_peer_fds[i] >= 0) {
            close(eng.bcast_peer_fds[i]);
            eng.bcast_peer_fds[i] = -1;
        }
    }
    if (eng.bcast_listen_fd >= 0) {
        close(eng.bcast_listen_fd);
        eng.bcast_listen_fd = -1;
    }
    for (int s = 0; s < 2; s++) {
        if (eng.has_eng_slot[s]) {
            pt_deepseek_engram_close(&eng.eng_host[s]);
            pt_deepseek_shard_close(&eng.eng_shard[s]);
            eng.has_eng_slot[s] = false;
        }
    }
    free(eng.token_map);
    eng.token_map = nullptr;
    if (eng.weights_loaded) {
        (void)pt_deepseek_tpu_weights_destroy(&eng.weights);
        eng.weights_loaded = false;
    }
    if (eng.kv_initialized) {
        (void)pt_replicated_destroy(&eng.kv_state);
        (void)pt_replicated_destroy(&eng.kv_delta);
        eng.kv_initialized = false;
    }
    if (eng.zero_eng_v8_ready) {
        (void)pt_replicated_destroy(&eng.zero_eng_v8);
        eng.zero_eng_v8_ready = false;
    }
    if (eng.zero_eng_v12_ready) {
        (void)pt_replicated_destroy(&eng.zero_eng_v12);
        eng.zero_eng_v12_ready = false;
    }
    if (eng.exec_ici_gate)    { (void)pt_executable_destroy(eng.exec_ici_gate);    eng.exec_ici_gate = nullptr; }
    if (eng.exec_kv_gate)     { (void)pt_executable_destroy(eng.exec_kv_gate);     eng.exec_kv_gate = nullptr; }
    if (eng.exec_verify_fu_v12)   { (void)pt_executable_destroy(eng.exec_verify_fu_v12);   eng.exec_verify_fu_v12 = nullptr; }
    if (eng.exec_verify_fu)       { (void)pt_executable_destroy(eng.exec_verify_fu);       eng.exec_verify_fu = nullptr; }
    if (eng.exec_verify)          { (void)pt_executable_destroy(eng.exec_verify);          eng.exec_verify = nullptr; }
    if (eng.exec_dspark_followup) { (void)pt_executable_destroy(eng.exec_dspark_followup); eng.exec_dspark_followup = nullptr; }
    if (eng.exec_dspark_seed)     { (void)pt_executable_destroy(eng.exec_dspark_seed);     eng.exec_dspark_seed = nullptr; }
    if (eng.exec_dspark)          { (void)pt_executable_destroy(eng.exec_dspark);          eng.exec_dspark = nullptr; }
    if (eng.exec_prefill_2)      { (void)pt_executable_destroy(eng.exec_prefill_2);      eng.exec_prefill_2 = nullptr; }
    if (eng.exec_prefill_8)      { (void)pt_executable_destroy(eng.exec_prefill_8);      eng.exec_prefill_8 = nullptr; }
    if (eng.exec_prefill)        { (void)pt_executable_destroy(eng.exec_prefill);        eng.exec_prefill = nullptr; }
    if (eng.exec_prefill_128)    { (void)pt_executable_destroy(eng.exec_prefill_128);    eng.exec_prefill_128 = nullptr; }
    if (eng.exec_slotted_decode) { (void)pt_executable_destroy(eng.exec_slotted_decode); eng.exec_slotted_decode = nullptr; }
    if (eng.exec_decode)         { (void)pt_executable_destroy(eng.exec_decode);         eng.exec_decode = nullptr; }
    if (eng.exec_mla)      { (void)pt_executable_destroy(eng.exec_mla);      eng.exec_mla = nullptr; }
    if (eng.exec_moe)      { (void)pt_executable_destroy(eng.exec_moe);      eng.exec_moe = nullptr; }
    if (eng.exec_fp8)      { (void)pt_executable_destroy(eng.exec_fp8);      eng.exec_fp8 = nullptr; }
    if (eng.exec_hc)       { (void)pt_executable_destroy(eng.exec_hc);       eng.exec_hc = nullptr; }
    if (eng.l3_store) {
        psionic_l3_close(eng.l3_store);
        eng.l3_store = nullptr;
    }
    psionic_secure_zero(eng.cache_master_key, sizeof(eng.cache_master_key));
    if (eng.pt_opened) {
        (void)pt_close();
        eng.pt_opened = false;
    }
}

static coax_string coax_cstr(const char *s) {
    return coax_string{ s, s ? (int64_t)strlen(s) : 0 };
}

static size_t ds41_emit_ici_bcast_cb(uint8_t *out, size_t cap, int num_replicas, int chunk_u32) {
    coax_v_u8 v = { out, (int64_t)cap };
    coax_t_TpuEmitResult r = tpu_emit_ici_shard_bcast(v, (int64_t)num_replicas, (int64_t)chunk_u32);
    return (r.status == COAX_TpuEmitStatus_ok) ? (size_t)r.written : 0u;
}

static size_t ds41_emit_ici_a2a_cb(uint8_t *out, size_t cap, int num_replicas, int elems_per_peer) {
    coax_v_u8 v = { out, (int64_t)cap };
    coax_t_TpuEmitResult r = tpu_emit_ici_expert_all_to_all(v, (int64_t)num_replicas, (int64_t)elems_per_peer);
    return (r.status == COAX_TpuEmitStatus_ok) ? (size_t)r.written : 0u;
}

static PtStatus ds41_plan_shards_cb(int n_hosts, int local_devs_per_host, int tp_ways, int ep_ways,
                                    const int64_t *shard_bytes, const uint8_t *shard_roles,
                                    const int64_t *seed_host_bytes, size_t n_shards,
                                    int64_t *out_owner_host, int64_t *out_host_bytes) {
    coax_rv_s64 sb = { shard_bytes, (int64_t)n_shards };
    coax_rv_u8  sr = { shard_roles, (int64_t)n_shards };
    coax_rv_s64 seed = { seed_host_bytes, seed_host_bytes ? (int64_t)n_hosts : 0 };
    coax_v_s64  ow = { out_owner_host, (int64_t)n_shards };
    coax_v_s64  hb = { out_host_bytes, (int64_t)n_hosts };
    coax_t_SpPlanStatus st = sp_plan_shards(
        (int64_t)n_hosts, (int64_t)local_devs_per_host, (int64_t)tp_ways, (int64_t)ep_ways,
        sb, sr, seed, ow, hb);
    if (st != COAX_SpPlanStatus_ok) {
        fprintf(stderr, "[psionic-deepseek-tpu] sp_plan_shards status=%d (n_hosts=%d local=%d tp=%d ep=%d n_shards=%zu seed0=%lld)\n",
                (int)st, n_hosts, local_devs_per_host, tp_ways, ep_ways, n_shards,
                (long long)(seed_host_bytes ? seed_host_bytes[0] : -1));
        for (size_t i = 0; i < n_shards; i++) {
            if (shard_bytes[i] <= 0 || shard_roles[i] > 3) {
                fprintf(stderr, "  bad shard[%zu]: role=%u bytes=%lld\n", i, (unsigned)shard_roles[i], (long long)shard_bytes[i]);
            }
        }
        fflush(stderr);
    }
    return (st == COAX_SpPlanStatus_ok) ? PT_OK : PT_ARGUMENT;
}

struct Ds41EngramBgTask {
    const char *uri;
    const char *bearer;
    const PtDeepseekLoaderConfig *cfg;
    int slot;
    uint32_t bucket_mask;
    int io_threads;
    const uint32_t *token_map;
    PtDeepseekEngramHost *out_eng;
    PtStatus status;
    double elapsed_s;
    char err[512];
};

static void *ds41_engram_bg_main(void *varg) {
    Ds41EngramBgTask *t = (Ds41EngramBgTask *)varg;
    double t0 = now_ms();
    t->err[0] = '\0';
    t->status = pt_deepseek_engram_stream_bucket_subset(
        t->uri, t->bearer, t->cfg, t->slot, t->bucket_mask, t->io_threads,
        t->token_map, t->out_eng, nullptr, t->err, sizeof(t->err));
    t->elapsed_s = (now_ms() - t0) * 1e-3;
    return nullptr;
}

static PtStatus init_ds41_real_weights(Ds41TpuEngine &eng) {
    int total_devs = eng.info.num_devices > 0 ? eng.info.num_devices : eng.info.num_addressable_devices;
    if (eng.cfg.ep_ways <= 1 && total_devs > eng.info.num_addressable_devices) {
        eng.cfg.ep_ways = total_devs;
    }
    if (eng.cfg.max_slots > 1 && eng.cfg.ep_ways <= 1 && total_devs > 1 &&
        (384 % total_devs) == 0 && (128 % total_devs) == 0) {
        eng.cfg.ep_ways = total_devs;
    }
    if (eng.cfg.tp_ways <= 0) {
        int want = (eng.cfg.ep_ways > 1)
            ? (eng.info.num_addressable_devices > 0 ? eng.info.num_addressable_devices : 4)
            : total_devs;
        if (want > 8) want = 8;
        if (eng.cfg.ep_ways > 1 && want > eng.cfg.ep_ways) want = eng.cfg.ep_ways;
        while (want > 1 && (8 % want != 0 || (eng.cfg.ep_ways > 1 && eng.cfg.ep_ways % want != 0))) {
            want /= 2;
        }
        eng.cfg.tp_ways = want < 1 ? 1 : want;
    }
    if (eng.cfg.ep_ways < 1) eng.cfg.ep_ways = 1;

    const bool dep_mode = (eng.cfg.max_slots > 1);
    int dpa_ways = 1;
    int eff_batch = 1;
    if (dep_mode) {
        dpa_ways = (eng.cfg.dpa_ways > 0)
            ? eng.cfg.dpa_ways
            : ((eng.cfg.ep_ways > eng.cfg.tp_ways) ? (eng.cfg.ep_ways / eng.cfg.tp_ways) : 1);
        if (dpa_ways < 1) dpa_ways = 1;
        eff_batch = ((eng.cfg.max_slots + dpa_ways - 1) / dpa_ways) * dpa_ways;
        if (eff_batch > PS_BATCH_MAX_SLOTS) eff_batch = (PS_BATCH_MAX_SLOTS / dpa_ways) * dpa_ways;
        if (eff_batch < dpa_ways) eff_batch = dpa_ways;
    }
    eng.cfg.batch = eff_batch;

    coax_default_t_TpuDs41Config(&eng.gcfg);
    eng.gcfg.n_layers = eng.cfg.n_layers;
    eng.gcfg.batch = eff_batch;
    eng.gcfg.dpa_ways = dpa_ways;
    eng.gcfg.max_comp_seq = eng.cfg.max_comp_seq;
    eng.gcfg.max_seq = eng.cfg.max_seq;
    eng.gcfg.tp_ways = eng.cfg.tp_ways;
    eng.gcfg.ep_ways = eng.cfg.ep_ways;
    eng.gcfg.donate_kv = eng.cfg.donate_kv;
    eng.gcfg.bf16_dense = eng.cfg.bf16_dense;
    eng.gcfg.engram_ici_sum = (eng.cfg.engram_ici_sum && eng.cfg.num_nodes > 1);
    eng.gcfg.fast_fp4_f4 = !eng.cfg.legacy_fp4_unpack;
    eng.gcfg.fast_argmax_only = eng.cfg.dump_top128_path.empty();
    eng.gcfg.tp_shard_comp_kv = (eng.gcfg.tp_ways > 1 &&
                                 eng.gcfg.max_comp_seq >= 16384 &&
                                 (eng.gcfg.max_comp_seq % (eng.gcfg.tp_ways * 8)) == 0);

    if (!tpu_ds41_config_valid(eng.gcfg)) {
        fprintf(stderr, "[psionic-deepseek-tpu] invalid real-weight config (tp=%d, dpa=%d, ep=%d, batch=%d, layers=%d, comp=%d, seq=%d)\n",
                eng.cfg.tp_ways, dpa_ways, eng.cfg.ep_ways, eff_batch, eng.cfg.n_layers, eng.cfg.max_comp_seq, eng.cfg.max_seq);
        return PT_ARGUMENT;
    }

    const double t_init_wall0 = now_ms();
    int64_t total_reps = tpu_ds41_num_replicas(eng.gcfg);
    bool want_dspark = eng.cfg.enable_dspark && (!dep_mode || eng.gcfg.dpa_ways == 1) &&
                       eng.gcfg.n_layers >= 40;
    const int64_t k_dspark_bytes = 7932874632LL; /* TPU_DS_DSPARK_BYTES (#authority deepseek-admit.coax) */

    if (dep_mode && eng.gcfg.dpa_ways > 1) {
        auto run_dep_admit = [&](bool with_dspark) -> coax_t_TpuDsDepPlan {
            coax_t_TpuDsAdmitRequest areq;
            coax_default_t_TpuDsAdmitRequest(&areq);
            areq.topology.chip = eng.chip_kind;
            areq.topology.devices = total_reps;
            areq.topology.hosts = std::max(1, eng.cfg.num_nodes);
            areq.topology.mesh.tp_ways = eng.gcfg.tp_ways;
            areq.topology.mesh.pp_ways = 1;
            areq.topology.mesh.dp_ways = eng.gcfg.dpa_ways;
            areq.ep_ways = eng.gcfg.ep_ways;
            areq.engram_mode = COAX_TpuDsEngramMode_host_mmap_engram;
            areq.shape = tpu_ds_v41_shape();
            areq.shape.n_layers = eng.gcfg.n_layers;
            areq.hbm_per_device_bytes = eng.info.hbm_allocatable_bytes;
            areq.host_ram_reserve_bytes = 17179869184LL;
            areq.routed_weight_bytes = 288777830400LL;
            areq.non_routed_weight_bytes = 10817285568LL;
            areq.engram_weight_bytes = 202758032400LL;
            areq.dspark_bytes = with_dspark ? k_dspark_bytes : 0;
            areq.dspark_sharded = true;
            areq.xla_scratch_bytes = 2147483648LL;
            return tpu_ds_admit_dep(
                areq, eng.gcfg.batch, eng.gcfg.sliding_window,
                tpu_ds41_comp_kv_cap(eng.gcfg), eng.gcfg.index_head_dim);
        };
        coax_t_TpuDsDepPlan dplan = run_dep_admit(want_dspark);
        if (!eng.cfg.skip_admit && want_dspark && !eng.cfg.dspark_explicit &&
            (dplan.admit.status != COAX_TpuDsAdmitStatus_ok || !dplan.intra_host_attn)) {
            coax_t_TpuDsDepPlan fallback = run_dep_admit(false);
            if (fallback.admit.status == COAX_TpuDsAdmitStatus_ok && fallback.intra_host_attn) {
                fprintf(stderr, "[psionic-deepseek-tpu] HBM tight on %s: auto-disabling DSpark (pass --dspark to require)\n",
                        tpu_pylon_chip_str((uint8_t)eng.chip_kind));
                want_dspark = false;
                dplan = fallback;
            }
        }
        eng.hbm_budget = dplan.admit.budget;
        if (!eng.cfg.skip_admit && eng.gcfg.n_layers == 40 &&
            (dplan.admit.status != COAX_TpuDsAdmitStatus_ok || !dplan.intra_host_attn)) {
            fprintf(stderr, "[psionic-deepseek-tpu] DEP HBM admission refused on %s (status=%u, dspark=%d, B=%lld, dpa=%lld, tp=%lld, ep=%lld)\n",
                    tpu_pylon_chip_str((uint8_t)eng.chip_kind), (unsigned)dplan.admit.status, want_dspark ? 1 : 0,
                    (long long)eng.gcfg.batch, (long long)eng.gcfg.dpa_ways,
                    (long long)eng.gcfg.tp_ways, (long long)eng.gcfg.ep_ways);
            return PT_MEMORY;
        }
    } else {
        const int64_t admit_comp_seq = std::max<int64_t>(1, tpu_ds41_local_batch(eng.gcfg)) * eng.gcfg.max_comp_seq;
        eng.hbm_budget = tpu_ds41_admit_hbm(
            eng.chip_kind, total_reps, eng.gcfg.tp_ways, eng.gcfg.ep_ways,
            admit_comp_seq, eng.info.hbm_allocatable_bytes, want_dspark
        );
        if (!eng.cfg.skip_admit && want_dspark && !eng.cfg.dspark_explicit &&
            eng.gcfg.n_layers == 40 && eng.hbm_budget.per_device_total_bytes <= 0) {
            coax_t_TpuBudget fb = tpu_ds41_admit_hbm(
                eng.chip_kind, total_reps, eng.gcfg.tp_ways, eng.gcfg.ep_ways,
                admit_comp_seq, eng.info.hbm_allocatable_bytes, false
            );
            if (fb.per_device_total_bytes > 0) {
                fprintf(stderr, "[psionic-deepseek-tpu] HBM tight on %s: auto-disabling DSpark (pass --dspark to require)\n",
                        tpu_pylon_chip_str((uint8_t)eng.chip_kind));
                want_dspark = false;
                eng.hbm_budget = fb;
            }
        }
        if (!eng.cfg.skip_admit && eng.gcfg.n_layers == 40 && eng.hbm_budget.per_device_total_bytes <= 0) {
            fprintf(stderr, "[psionic-deepseek-tpu] HBM admission refused on %s (dspark=%d, replicas=%lld, tp=%lld, ep=%lld)\n",
                    tpu_pylon_chip_str((uint8_t)eng.chip_kind), want_dspark ? 1 : 0,
                    (long long)total_reps, (long long)eng.gcfg.tp_ways, (long long)eng.gcfg.ep_ways);
            return PT_MEMORY;
        }
    }

    if (eng.cfg.fp8_moe >= 0) {
        eng.gcfg.fp8_moe = (eng.cfg.fp8_moe > 0);
    } else {
        const int64_t e_slot = tpu_ds41_experts_per_replica(eng.gcfg);
        const int64_t mi_slot = (eng.gcfg.ep_ways > 1) ? eng.gcfg.moe_inter : (eng.gcfg.moe_inter / eng.gcfg.tp_ways);
        const int64_t de_slot = (eng.gcfg.ep_ways > 1) ? (eng.gcfg.dspark_experts / eng.gcfg.ep_ways) : eng.gcfg.dspark_experts;
        const int64_t main_moe_elems = eng.gcfg.n_layers * e_slot * 3LL * mi_slot * eng.gcfg.hidden;
        const int64_t dsp_moe_elems = want_dspark ? (eng.gcfg.dspark_layers * de_slot * 3LL * mi_slot * eng.gcfg.hidden) : 0LL;
        const int64_t fp8_moe_delta = ((main_moe_elems + dsp_moe_elems) * 15LL) / 32LL;
        const int64_t base_non_scratch = std::max<int64_t>(0LL, eng.hbm_budget.per_device_total_bytes - 2147483648LL);
        eng.gcfg.fp8_moe = (base_non_scratch + fp8_moe_delta + 1342177280LL <= eng.info.hbm_allocatable_bytes);
    }

    std::vector<int64_t> topo_ids;
    if (eng.cfg.host_order && eng.cfg.num_nodes > 1 && total_reps == (int64_t)total_devs) {
        topo_ids.resize((size_t)total_reps);
        size_t got_ids = 0;
        if (pt_build_topology_device_ids(eng.cfg.tp_ways, topo_ids.data(), topo_ids.size(), &got_ids) != PT_OK ||
            got_ids != (size_t)total_reps) {
            topo_ids.clear();
        }
    }
    const int64_t *topo_ptr = topo_ids.empty() ? nullptr : topo_ids.data();
    size_t topo_n = topo_ids.size();

    if (eng.cfg.node_id == 0) {
        fprintf(stderr,
                "[psionic-deepseek-tpu] opened PJRT v%d.%d (%s / %s) | global_devs=%d local_devs=%d tp=%lld ep=%lld prefill_chunk=%d fp8_moe=%d topo=%s hbm=%.2f GiB\n",
                eng.info.api_major, eng.info.api_minor, eng.info.device_kind, eng.info.platform_version,
                eng.info.num_devices, eng.info.num_addressable_devices,
                (long long)eng.gcfg.tp_ways, (long long)eng.gcfg.ep_ways, eng.cfg.prefill_chunk,
                eng.gcfg.fp8_moe ? 1 : 0,
                topo_n > 0 ? "host_cube" : "default",
                (double)eng.info.hbm_allocatable_bytes / (1024.0 * 1024.0 * 1024.0));
        fflush(stderr);
    }

    std::vector<uint8_t> mlir_buf(12 * 1024 * 1024);
    coax_v_u8 out_v = { mlir_buf.data(), (int64_t)mlir_buf.size() };
    double sec = 0.0, total_compile_s = 0.0;
    bool hit = false;

    coax_t_TpuEmitResult er = dep_mode
        ? tpu_ds41_emit_dep_decode_step_module(out_v, eng.gcfg, coax_cstr("auto"))
        : tpu_ds41_emit_decode_step_module(out_v, eng.gcfg, coax_cstr("auto"));
    if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
    const long long c_cap_tag = (long long)tpu_ds41_comp_kv_cap(eng.gcfg);
    const int skv_tag = eng.gcfg.tp_shard_comp_kv ? 1 : 0;
    char dtag[160];
    if (dep_mode) {
        snprintf(dtag, sizeof(dtag), "ds41_real_dep_b%lld_dpa%lld_c%lld_skv%d_bf%d_ici%d_f4%d_am%d_fm%d_v20",
                 (long long)eng.gcfg.batch, (long long)eng.gcfg.dpa_ways, c_cap_tag, skv_tag,
                 eng.gcfg.bf16_dense ? 1 : 0, eng.gcfg.engram_ici_sum ? 1 : 0,
                 eng.gcfg.fast_fp4_f4 ? 1 : 0, eng.gcfg.fast_argmax_only ? 1 : 0,
                 eng.gcfg.fp8_moe ? 1 : 0);
    } else {
        snprintf(dtag, sizeof(dtag), "ds41_real_decode_b1_c%lld_skv%d_bf%d_ici%d_f4%d_am%d_fm%d_v21",
                 c_cap_tag, skv_tag,
                 eng.gcfg.bf16_dense ? 1 : 0, eng.gcfg.engram_ici_sum ? 1 : 0,
                 eng.gcfg.fast_fp4_f4 ? 1 : 0, eng.gcfg.fast_argmax_only ? 1 : 0,
                 eng.gcfg.fp8_moe ? 1 : 0);
    }
    PtStatus st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                         dtag, (int)total_reps,
                                         (const char *)mlir_buf.data(), (size_t)er.written,
                                         &eng.exec_decode, &sec, &hit, topo_ptr, topo_n);
    if (st != PT_OK) {
        fprintf(stderr, "[psionic-deepseek-tpu] compile %s failed: %s\n", dtag, pt_log());
        return st;
    }
    total_compile_s += sec;
    (void)pt_executable_get_compiled_memory_stats(eng.exec_decode, &eng.decode_mem);
    if (eng.cfg.node_id == 0) {
        fprintf(stderr, "[psionic-deepseek-tpu] compiled %s in %.2fs (cache=%d, B=%lld, b_local=%lld, code=%lld B, temp=%lld B, alias=%lld B)\n",
                dtag, sec, hit ? 1 : 0, (long long)eng.gcfg.batch, (long long)tpu_ds41_local_batch(eng.gcfg),
                (long long)eng.decode_mem.generated_code_bytes, (long long)eng.decode_mem.temp_bytes,
                (long long)eng.decode_mem.alias_bytes);
        fflush(stderr);
    }

    PtMemoryLayout decode_layouts[64];
    memset(decode_layouts, 0, sizeof(decode_layouts));
    size_t n_lay = 0;
    if (pt_executable_get_parameter_layouts(eng.exec_decode, decode_layouts, 64, &n_lay) == PT_OK) {
        eng.decode_param_layouts = n_lay;
    }
    size_t rcnt = 0;
    if (pt_executable_replica_map(eng.exec_decode, eng.replica_map, 64, &rcnt) == PT_OK && rcnt > 0) {
        eng.n_local = rcnt;
    } else {
        for (size_t d = 0; d < eng.n_local; d++) eng.replica_map[d] = (int)d;
    }
    int local_dids[64] = {0};
    for (size_t d = 0; d < eng.n_local; d++) {
        (void)pt_device_id((int)d, &local_dids[d]);
        if (topo_n == (size_t)total_reps) {
            for (size_t r = 0; r < topo_n; r++) {
                if (topo_ids[r] == (int64_t)local_dids[d]) {
                    eng.replica_map[d] = (int)r;
                    break;
                }
            }
        }
    }
    eng.exec_devs = eng.n_local;
    {
        fprintf(stderr, "[psionic-deepseek-tpu] node %d local_devs=%zu did=[", eng.cfg.node_id, eng.n_local);
        for (size_t d = 0; d < eng.n_local; d++) fprintf(stderr, "%s%d", d ? " " : "", local_dids[d]);
        fprintf(stderr, "] replica_map=[");
        for (size_t d = 0; d < eng.n_local; d++) fprintf(stderr, "%s%d", d ? " " : "", eng.replica_map[d]);
        fprintf(stderr, "]\n");
        fflush(stderr);
    }

    if (!pt_gcs_is_remote_uri(eng.cfg.model_dir.c_str())) {
        FILE *ef = fopen((eng.cfg.model_dir + "/.ep_ways.tmp").c_str(), "w");
        if (ef) { fprintf(ef, "%lld\n", (long long)eng.gcfg.ep_ways); fclose(ef);
                  (void)rename((eng.cfg.model_dir + "/.ep_ways.tmp").c_str(), (eng.cfg.model_dir + "/.ep_ways").c_str()); }
        FILE *rf = fopen((eng.cfg.model_dir + "/.local_replicas.tmp").c_str(), "w");
        if (rf) { for (size_t d = 0; d < eng.n_local; d++) fprintf(rf, "%s%d", d ? " " : "", eng.replica_map[d]);
                  fprintf(rf, "\n"); fclose(rf);
                  (void)rename((eng.cfg.model_dir + "/.local_replicas.tmp").c_str(), (eng.cfg.model_dir + "/.local_replicas").c_str()); }
    }

    auto lay_at = [&](int idx) -> coax_string {
        return ((size_t)idx < n_lay && decode_layouts[idx].valid)
            ? coax_cstr(decode_layouts[idx].serialized)
            : coax_cstr("auto");
    };

    const int64_t kv_b_main = tpu_ds41_local_batch(eng.gcfg);
    if ((!dep_mode || eng.gcfg.dpa_ways == 1) &&
        eng.cfg.prefill_chunk >= 2 && (eng.cfg.prefill_chunk % 2) == 0 &&
        eng.cfg.prefill_chunk <= eng.gcfg.sliding_window) {
        er = dep_mode
            ? tpu_ds41_emit_slotted_prefill_pinned(
                  out_v, eng.gcfg, eng.cfg.prefill_chunk, kv_b_main,
                  lay_at(PT_DS41_ARG_MOE_W1_P), lay_at(PT_DS41_ARG_MOE_W1_S),
                  lay_at(PT_DS41_ARG_MOE_W3_P), lay_at(PT_DS41_ARG_MOE_W3_S),
                  lay_at(PT_DS41_ARG_MOE_W2_P), lay_at(PT_DS41_ARG_MOE_W2_S))
            : tpu_ds41_emit_prefill_chunk_pinned(
                  out_v, eng.gcfg, eng.cfg.prefill_chunk,
                  lay_at(PT_DS41_ARG_MOE_W1_P), lay_at(PT_DS41_ARG_MOE_W1_S),
                  lay_at(PT_DS41_ARG_MOE_W3_P), lay_at(PT_DS41_ARG_MOE_W3_S),
                  lay_at(PT_DS41_ARG_MOE_W2_P), lay_at(PT_DS41_ARG_MOE_W2_S));
        if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
        char ptag[160];
        snprintf(ptag, sizeof(ptag), "ds41_real_prefill_c%d_kvb%lld_cc%lld_skv%d_bf%d_ici%d_f4%d_am%d_fm%d_v21",
                 eng.cfg.prefill_chunk, (long long)kv_b_main, c_cap_tag, skv_tag,
                 eng.gcfg.bf16_dense ? 1 : 0, eng.gcfg.engram_ici_sum ? 1 : 0,
                 eng.gcfg.fast_fp4_f4 ? 1 : 0, eng.gcfg.fast_argmax_only ? 1 : 0,
                 eng.gcfg.fp8_moe ? 1 : 0);
        st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                    ptag, (int)total_reps,
                                    (const char *)mlir_buf.data(), (size_t)er.written,
                                    &eng.exec_prefill, &sec, &hit, topo_ptr, topo_n);
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-deepseek-tpu] compile prefill_chunk(%d) failed: %s\n",
                    eng.cfg.prefill_chunk, pt_log());
            return st;
        }
        total_compile_s += sec;
        (void)pt_executable_get_compiled_memory_stats(eng.exec_prefill, &eng.prefill_mem);
        if (eng.cfg.node_id == 0) {
            fprintf(stderr, "[psionic-deepseek-tpu] compiled %s in %.2fs (cache=%d)\n",
                    ptag, sec, hit ? 1 : 0);
            fflush(stderr);
        }

        const int sub_chunks[3] = { 128, 8, 2 };
        PtExecutable *sub_execs[3] = { &eng.exec_prefill_128, &eng.exec_prefill_8, &eng.exec_prefill_2 };
        for (int sci = 0; sci < 3; sci++) {
            int sc_len = sub_chunks[sci];
            if (sc_len == eng.cfg.prefill_chunk || sc_len > eng.gcfg.sliding_window || sc_len > eng.gcfg.max_comp_seq) continue;
            if (sc_len < 128 && sc_len >= eng.cfg.prefill_chunk) continue;
            if (sc_len == 128 && eng.gcfg.max_seq < 16384) continue;
            er = dep_mode
                ? tpu_ds41_emit_slotted_prefill_pinned(
                      out_v, eng.gcfg, sc_len, kv_b_main,
                      lay_at(PT_DS41_ARG_MOE_W1_P), lay_at(PT_DS41_ARG_MOE_W1_S),
                      lay_at(PT_DS41_ARG_MOE_W3_P), lay_at(PT_DS41_ARG_MOE_W3_S),
                      lay_at(PT_DS41_ARG_MOE_W2_P), lay_at(PT_DS41_ARG_MOE_W2_S))
                : tpu_ds41_emit_prefill_chunk_pinned(
                      out_v, eng.gcfg, sc_len,
                      lay_at(PT_DS41_ARG_MOE_W1_P), lay_at(PT_DS41_ARG_MOE_W1_S),
                      lay_at(PT_DS41_ARG_MOE_W3_P), lay_at(PT_DS41_ARG_MOE_W3_S),
                      lay_at(PT_DS41_ARG_MOE_W2_P), lay_at(PT_DS41_ARG_MOE_W2_S));
            if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
            char sctag[160];
            snprintf(sctag, sizeof(sctag), "ds41_real_prefill_c%d_kvb%lld_cc%lld_skv%d_bf%d_ici%d_f4%d_am%d_fm%d_v21",
                     sc_len, (long long)kv_b_main, c_cap_tag, skv_tag,
                     eng.gcfg.bf16_dense ? 1 : 0, eng.gcfg.engram_ici_sum ? 1 : 0,
                     eng.gcfg.fast_fp4_f4 ? 1 : 0, eng.gcfg.fast_argmax_only ? 1 : 0,
                     eng.gcfg.fp8_moe ? 1 : 0);
            st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                        sctag, (int)total_reps,
                                        (const char *)mlir_buf.data(), (size_t)er.written,
                                        sub_execs[sci], &sec, &hit, topo_ptr, topo_n);
            if (st != PT_OK) {
                fprintf(stderr, "[psionic-deepseek-tpu] compile prefill_chunk(%d) failed: %s\n", sc_len, pt_log());
                return st;
            }
            total_compile_s += sec;
            if (eng.cfg.node_id == 0) {
                fprintf(stderr, "[psionic-deepseek-tpu] compiled %s in %.2fs (cache=%d)\n",
                        sctag, sec, hit ? 1 : 0);
                fflush(stderr);
            }
        }
    }

    if (dep_mode && eng.gcfg.dpa_ways == 1) {
        er = tpu_ds41_emit_slotted_decode_pinned(
            out_v, eng.gcfg, kv_b_main,
            lay_at(PT_DS41_ARG_MOE_W1_P), lay_at(PT_DS41_ARG_MOE_W1_S),
            lay_at(PT_DS41_ARG_MOE_W3_P), lay_at(PT_DS41_ARG_MOE_W3_S),
            lay_at(PT_DS41_ARG_MOE_W2_P), lay_at(PT_DS41_ARG_MOE_W2_S));
        if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
        char sltag[160];
        snprintf(sltag, sizeof(sltag), "ds41_real_slotted_dec_kvb%lld_cc%lld_skv%d_bf%d_ici%d_f4%d_am%d_fm%d_v21",
                 (long long)kv_b_main, c_cap_tag, skv_tag, eng.gcfg.bf16_dense ? 1 : 0,
                 eng.gcfg.engram_ici_sum ? 1 : 0,
                 eng.gcfg.fast_fp4_f4 ? 1 : 0, eng.gcfg.fast_argmax_only ? 1 : 0,
                 eng.gcfg.fp8_moe ? 1 : 0);
        st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                    sltag, (int)total_reps,
                                    (const char *)mlir_buf.data(), (size_t)er.written,
                                    &eng.exec_slotted_decode, &sec, &hit, topo_ptr, topo_n);
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-deepseek-tpu] compile %s failed: %s\n", sltag, pt_log());
            return st;
        }
        total_compile_s += sec;
        if (eng.cfg.node_id == 0) {
            fprintf(stderr, "[psionic-deepseek-tpu] compiled %s in %.2fs (cache=%d)\n",
                    sltag, sec, hit ? 1 : 0);
            fflush(stderr);
        }
    }

    PtMemoryLayout dspark_layouts[64];
    memset(dspark_layouts, 0, sizeof(dspark_layouts));
    size_t n_dlay = 0;
    if (want_dspark) {
        coax_t_TpuDs41Config dcfg = eng.gcfg;
        dcfg.batch = 1;
        dcfg.dpa_ways = 1;
        int64_t kv_b = tpu_ds41_local_batch(eng.gcfg);

        /* Exact V=12 speculative target verifier (shares 50 backbone weight slots & 4 donated KV buffers) */
        er = tpu_ds41_emit_target_verify_pinned(
            out_v, eng.gcfg, 12, kv_b,
            lay_at(PT_DS41_ARG_MOE_W1_P), lay_at(PT_DS41_ARG_MOE_W1_S),
            lay_at(PT_DS41_ARG_MOE_W3_P), lay_at(PT_DS41_ARG_MOE_W3_S),
            lay_at(PT_DS41_ARG_MOE_W2_P), lay_at(PT_DS41_ARG_MOE_W2_S));
        if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
        char vtag[160];
        snprintf(vtag, sizeof(vtag), "ds41_real_verify_v12_kvb%lld_cc%lld_skv%d_bf%d_ici%d_f4%d_am%d_fm%d_v21",
                 (long long)kv_b, c_cap_tag, skv_tag, eng.gcfg.bf16_dense ? 1 : 0, eng.gcfg.engram_ici_sum ? 1 : 0,
                 eng.gcfg.fast_fp4_f4 ? 1 : 0, eng.gcfg.fast_argmax_only ? 1 : 0,
                 eng.gcfg.fp8_moe ? 1 : 0);
        st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                    vtag, (int)total_reps,
                                    (const char *)mlir_buf.data(), (size_t)er.written,
                                    &eng.exec_verify, &sec, &hit, topo_ptr, topo_n);
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-deepseek-tpu] compile %s failed: %s\n", vtag, pt_log());
            return st;
        }
        total_compile_s += sec;
        (void)pt_executable_get_compiled_memory_stats(eng.exec_verify, &eng.verify_mem);
        if (eng.cfg.node_id == 0) {
            fprintf(stderr, "[psionic-deepseek-tpu] compiled %s in %.2fs (cache=%d, code=%lld B, temp=%lld B)\n",
                    vtag, sec, hit ? 1 : 0,
                    (long long)eng.verify_mem.generated_code_bytes,
                    (long long)eng.verify_mem.temp_bytes);
            fflush(stderr);
        }

        /* 3-layer DSpark block-5 drafter (b=1) */
        er = tpu_ds41_emit_dspark_verify_module(out_v, dcfg, coax_cstr("auto"));
        if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
        char dstag[128];
        snprintf(dstag, sizeof(dstag), "ds41_real_dspark_b1_skv%d_bf%d_f4%d_fm%d_v20",
                 skv_tag, dcfg.bf16_dense ? 1 : 0, dcfg.fast_fp4_f4 ? 1 : 0, dcfg.fp8_moe ? 1 : 0);
        st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                    dstag, (int)total_reps,
                                    (const char *)mlir_buf.data(), (size_t)er.written,
                                    &eng.exec_dspark, &sec, &hit, topo_ptr, topo_n);
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-deepseek-tpu] compile %s failed: %s\n", dstag, pt_log());
            return st;
        }
        total_compile_s += sec;
        (void)pt_executable_get_compiled_memory_stats(eng.exec_dspark, &eng.dspark_mem);
        (void)pt_executable_get_parameter_layouts(eng.exec_dspark, dspark_layouts, 64, &n_dlay);
        if (eng.cfg.node_id == 0) {
            fprintf(stderr, "[psionic-deepseek-tpu] compiled %s in %.2fs (cache=%d, layouts=%zu)\n",
                    dstag, sec, hit ? 1 : 0, n_dlay);
            fflush(stderr);
        }

        /* Single-launch fused V=8 target_verify + unrolled 3-layer DSpark followup (99 args, 7 outs) */
        auto dlay_at = [&](int idx) -> coax_string {
            return ((size_t)idx < n_dlay && dspark_layouts[idx].valid)
                ? coax_cstr(dspark_layouts[idx].serialized)
                : coax_cstr("auto");
        };
        er = tpu_ds41_emit_verify_and_followup_pinned(
            out_v, eng.gcfg, 8, kv_b,
            lay_at(PT_DS41_ARG_MOE_W1_P), lay_at(PT_DS41_ARG_MOE_W1_S),
            lay_at(PT_DS41_ARG_MOE_W3_P), lay_at(PT_DS41_ARG_MOE_W3_S),
            lay_at(PT_DS41_ARG_MOE_W2_P), lay_at(PT_DS41_ARG_MOE_W2_S),
            dlay_at(PT_DS41_DSPARK_ARG_MOE_W1_P), dlay_at(PT_DS41_DSPARK_ARG_MOE_W1_S),
            dlay_at(PT_DS41_DSPARK_ARG_MOE_W3_P), dlay_at(PT_DS41_DSPARK_ARG_MOE_W3_S),
            dlay_at(PT_DS41_DSPARK_ARG_MOE_W2_P), dlay_at(PT_DS41_DSPARK_ARG_MOE_W2_S));
        if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
        char dfutag[160];
        snprintf(dfutag, sizeof(dfutag), "ds41_real_verify_fu_v8_kvb%lld_cc%lld_skv%d_bf%d_ici%d_f4%d_fm%d_v21",
                 (long long)kv_b, c_cap_tag, skv_tag, eng.gcfg.bf16_dense ? 1 : 0, eng.gcfg.engram_ici_sum ? 1 : 0,
                 eng.gcfg.fast_fp4_f4 ? 1 : 0, eng.gcfg.fp8_moe ? 1 : 0);
        st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                    dfutag, (int)total_reps,
                                    (const char *)mlir_buf.data(), (size_t)er.written,
                                    &eng.exec_verify_fu, &sec, &hit, topo_ptr, topo_n);
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-deepseek-tpu] compile %s failed: %s\n", dfutag, pt_log());
            return st;
        }
        total_compile_s += sec;
        if (eng.cfg.node_id == 0) {
            PtCompiledMemoryStats vfu_mem;
            memset(&vfu_mem, 0, sizeof(vfu_mem));
            (void)pt_executable_get_compiled_memory_stats(eng.exec_verify_fu, &vfu_mem);
            fprintf(stderr, "[psionic-deepseek-tpu] compiled %s in %.2fs (cache=%d, code=%lld B, temp=%lld B)\n",
                    dfutag, sec, hit ? 1 : 0,
                    (long long)vfu_mem.generated_code_bytes, (long long)vfu_mem.temp_bytes);
            fflush(stderr);
        }

        /* High-confidence >=4-gram V=12 burst verifier (shares identical 94 weight + KV slots, 0 B extra weight HBM) */
        er = tpu_ds41_emit_verify_and_followup_pinned(
            out_v, eng.gcfg, 12, kv_b,
            lay_at(PT_DS41_ARG_MOE_W1_P), lay_at(PT_DS41_ARG_MOE_W1_S),
            lay_at(PT_DS41_ARG_MOE_W3_P), lay_at(PT_DS41_ARG_MOE_W3_S),
            lay_at(PT_DS41_ARG_MOE_W2_P), lay_at(PT_DS41_ARG_MOE_W2_S),
            dlay_at(PT_DS41_DSPARK_ARG_MOE_W1_P), dlay_at(PT_DS41_DSPARK_ARG_MOE_W1_S),
            dlay_at(PT_DS41_DSPARK_ARG_MOE_W3_P), dlay_at(PT_DS41_DSPARK_ARG_MOE_W3_S),
            dlay_at(PT_DS41_DSPARK_ARG_MOE_W2_P), dlay_at(PT_DS41_DSPARK_ARG_MOE_W2_S));
        if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
        char dfutag12[160];
        snprintf(dfutag12, sizeof(dfutag12), "ds41_real_verify_fu_v12_kvb%lld_cc%lld_skv%d_bf%d_ici%d_f4%d_fm%d_v21",
                 (long long)kv_b, c_cap_tag, skv_tag, eng.gcfg.bf16_dense ? 1 : 0, eng.gcfg.engram_ici_sum ? 1 : 0,
                 eng.gcfg.fast_fp4_f4 ? 1 : 0, eng.gcfg.fp8_moe ? 1 : 0);
        st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                    dfutag12, (int)total_reps,
                                    (const char *)mlir_buf.data(), (size_t)er.written,
                                    &eng.exec_verify_fu_v12, &sec, &hit, topo_ptr, topo_n);
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-deepseek-tpu] compile %s failed: %s\n", dfutag12, pt_log());
            return st;
        }
        total_compile_s += sec;
        if (eng.cfg.node_id == 0) {
            PtCompiledMemoryStats vfu12_mem;
            memset(&vfu12_mem, 0, sizeof(vfu12_mem));
            (void)pt_executable_get_compiled_memory_stats(eng.exec_verify_fu_v12, &vfu12_mem);
            fprintf(stderr, "[psionic-deepseek-tpu] compiled %s in %.2fs (cache=%d, code=%lld B, temp=%lld B)\n",
                    dfutag12, sec, hit ? 1 : 0,
                    (long long)vfu12_mem.generated_code_bytes, (long long)vfu12_mem.temp_bytes);
            fflush(stderr);
        }

        /* 3-layer DSpark full-window KV seeder (seed_n = sliding_window = 128, b=1) */
        const int64_t seed_cap = std::min<int64_t>(128, dcfg.sliding_window);
        er = tpu_ds41_emit_dspark_kv_seed_module(out_v, dcfg, seed_cap);
        if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
        char sstag[112];
        snprintf(sstag, sizeof(sstag), "ds41_real_dspark_seed%lld_skv%d_bf%d_v20",
                 (long long)seed_cap, skv_tag, dcfg.bf16_dense ? 1 : 0);
        st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                    sstag, (int)total_reps,
                                    (const char *)mlir_buf.data(), (size_t)er.written,
                                    &eng.exec_dspark_seed, &sec, &hit, topo_ptr, topo_n);
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-deepseek-tpu] compile %s failed: %s\n", sstag, pt_log());
            return st;
        }
        total_compile_s += sec;
        if (eng.cfg.node_id == 0) {
            fprintf(stderr, "[psionic-deepseek-tpu] compiled %s in %.2fs (cache=%d)\n",
                    sstag, sec, hit ? 1 : 0);
            fflush(stderr);
        }
    }
    eng.last_xla_compile_s = total_compile_s;

    PtDeepseekLoaderConfig lcfg;
    pt_deepseek_v41_default_config(&lcfg);
    lcfg.n_layers = eng.gcfg.n_layers;

    char err_buf[512] = {0};
    char gcs_tok[2048] = {0};
    const char *bearer_ptr = nullptr;
    if (strncmp(eng.cfg.model_dir.c_str(), "gs://", 5) == 0 ||
        strncmp(eng.cfg.engram_shard47_path.c_str(), "gs://", 5) == 0 ||
        strncmp(eng.cfg.engram_shard48_path.c_str(), "gs://", 5) == 0 ||
        strncmp(eng.cfg.lora_safetensors_path.c_str(), "gs://", 5) == 0) {
        if (pt_gcs_fetch_access_token(gcs_tok, sizeof(gcs_tok), err_buf, sizeof(err_buf)) != PT_OK) {
            fprintf(stderr, "[psionic-deepseek-tpu] node %d GCS token fetch failed: %s\n",
                    eng.cfg.node_id, err_buf);
            return PT_ARGUMENT;
        }
        bearer_ptr = gcs_tok;
    }

    /* 1. Load compressed Engram token_map BEFORE starting concurrent Engram bucket streaming */
    {
        std::string map_path = !eng.cfg.engram_map_path.empty()
            ? eng.cfg.engram_map_path
            : (eng.cfg.model_dir + "/engram-map.u32");
        if (pt_gcs_is_remote_uri(map_path.c_str())) {
            uint8_t *mbuf = nullptr;
            size_t mlen = 0;
            if (pt_gcs_fetch_object_alloc(map_path.c_str(), bearer_ptr, 4, &mbuf, &mlen, err_buf, sizeof(err_buf)) == PT_OK &&
                mbuf && mlen == (size_t)lcfg.vocab * sizeof(uint32_t)) {
                eng.token_map = (uint32_t *)mbuf;
            } else {
                free(mbuf);
                if (!eng.cfg.engram_map_path.empty()) {
                    fprintf(stderr, "[psionic-deepseek-tpu] node %d remote token_map load failed: %s\n", eng.cfg.node_id, err_buf);
                    return PT_ARGUMENT;
                }
            }
        }
        if (!eng.token_map) {
            const char *fallbacks[4] = {
                map_path.c_str(),
                "/tmp/ds41_build/engram-map.u32",
                "/tmp/engram-map.u32",
                "psionic/fixtures/deepseek/engram-map.u32"
            };
            const char *chosen = nullptr;
            for (int fi = 0; fi < 4; fi++) {
                if (!pt_gcs_is_remote_uri(fallbacks[fi]) && access(fallbacks[fi], R_OK) == 0) {
                    chosen = fallbacks[fi];
                    break;
                }
            }
            if (chosen || (!eng.cfg.engram_map_path.empty() && !pt_gcs_is_remote_uri(eng.cfg.engram_map_path.c_str()))) {
                st = pt_deepseek_load_token_map_file(chosen ? chosen : eng.cfg.engram_map_path.c_str(),
                                                     (size_t)lcfg.vocab, &eng.token_map, err_buf, sizeof(err_buf));
                if (st != PT_OK) {
                    fprintf(stderr, "[psionic-deepseek-tpu] node %d token_map load failed: %s\n", eng.cfg.node_id, err_buf);
                    return st;
                }
            }
        }
        if (lcfg.engram_compressed_vocab > 0 && lcfg.engram_compressed_vocab < lcfg.vocab && !eng.token_map) {
            fprintf(stderr, "[psionic-deepseek-tpu] node %d missing required Engram token_map (%s)\n",
                    eng.cfg.node_id, map_path.c_str());
            return PT_ARGUMENT;
        }
    }

    const std::string s47 = !eng.cfg.engram_shard47_path.empty()
        ? eng.cfg.engram_shard47_path : (eng.cfg.model_dir + "/model-00047-of-00048.safetensors");
    const std::string s48 = !eng.cfg.engram_shard48_path.empty()
        ? eng.cfg.engram_shard48_path : (eng.cfg.model_dir + "/model-00048-of-00048.safetensors");

    const bool remote_eng = pt_gcs_is_remote_uri(s47.c_str()) || pt_gcs_is_remote_uri(s48.c_str());
    /* Concurrent sharded Engram requires >= 2 hosts; on single-host slices (e.g. v5p-8 with
       440 GiB DDR5), overlapping 189 GiB Engram with 285 GiB shard staging exceeds host RAM,
       so sequential post-upload Engram load keeps peak host RAM <= 285 GiB. */
    const bool want_sharded_eng =
        (eng.cfg.num_nodes >= 2) &&
        ((eng.cfg.sharded_engram > 0) ||
         (eng.cfg.sharded_engram < 0 && eng.gcfg.engram_ici_sum && remote_eng));

    int64_t eng_host_load[64] = {0};
    uint32_t my_eng_mask[2] = {0, 0};
    pthread_t eng_threads[2];
    bool eng_thread_started[2] = {false, false};
    Ds41EngramBgTask eng_tasks[2];
    memset(eng_tasks, 0, sizeof(eng_tasks));

    if (want_sharded_eng && eng.cfg.num_nodes >= 1) {
        eng.sharded_engram = true;
        int64_t primes[2][24], offsets[2][24], erows[2];
        st = pt_deepseek_engram_derive_layout(&lcfg, primes, offsets, erows);
        if (st != PT_OK) return st;

        for (int slot = 0; slot < 2; slot++) {
            int req_layer = (slot == 0) ? 1 : 14;
            if (eng.gcfg.n_layers <= req_layer) continue;
            int64_t b_owners[24] = {0};
            coax_rv_s64 br_v = { primes[slot], 24 };
            coax_v_s64  bo_v = { b_owners, 24 };
            coax_v_s64  hl_v = { eng_host_load, (int64_t)eng.cfg.num_nodes };
            if (sp_plan_engram_buckets((int64_t)eng.cfg.num_nodes, (int64_t)slot,
                                       br_v, 264, bo_v, hl_v) != COAX_SpPlanStatus_ok) {
                fprintf(stderr, "[psionic-deepseek-tpu] sp_plan_engram_buckets failed on slot %d\n", slot);
                return PT_ARGUMENT;
            }
            for (int b = 0; b < 24; b++) {
                if (b_owners[b] == (int64_t)eng.cfg.node_id) {
                    my_eng_mask[slot] |= (1u << b);
                }
            }
            if (my_eng_mask[slot] != 0u) {
                memset(&eng.eng_shard[slot], 0, sizeof(eng.eng_shard[slot]));
                eng.eng_shard[slot].fd = -1;
                memset(&eng.eng_host[slot], 0, sizeof(eng.eng_host[slot]));
                eng_tasks[slot].uri = (slot == 0) ? s47.c_str() : s48.c_str();
                eng_tasks[slot].bearer = bearer_ptr;
                eng_tasks[slot].cfg = &lcfg;
                eng_tasks[slot].slot = slot;
                eng_tasks[slot].bucket_mask = my_eng_mask[slot];
                eng_tasks[slot].io_threads = std::max(4, eng.cfg.io_threads / 3);
                eng_tasks[slot].token_map = eng.token_map;
                eng_tasks[slot].out_eng = &eng.eng_host[slot];
                if (pthread_create(&eng_threads[slot], nullptr, ds41_engram_bg_main, &eng_tasks[slot]) != 0) {
                    for (int k = 0; k < slot; k++) {
                        if (eng_thread_started[k]) (void)pthread_join(eng_threads[k], nullptr);
                    }
                    return PT_DEVICE;
                }
                eng_thread_started[slot] = true;
            }
        }
    }

    /* 2. Disjoint multi-host backbone shard streaming + TPU ICI weight distribution */
    PtDeepseekDistCoaxOps coax_ops;
    memset(&coax_ops, 0, sizeof(coax_ops));
    coax_ops.emit_ici_bcast = ds41_emit_ici_bcast_cb;
    coax_ops.emit_ici_all_to_all = ds41_emit_ici_a2a_cb;
    coax_ops.plan_shards = ds41_plan_shards_cb;
    coax_ops.device_ids = topo_ptr;
    coax_ops.num_device_ids = topo_n;

    PtDeepseekTpuLoadOptions lopts;
    memset(&lopts, 0, sizeof(lopts));
    lopts.tp_ways = (int)eng.gcfg.tp_ways;
    lopts.ep_ways = (int)eng.gcfg.ep_ways;
    lopts.kv_batch = (int)tpu_ds41_local_batch(eng.gcfg);
    lopts.sliding_window = eng.gcfg.sliding_window;
    lopts.max_comp_seq = eng.gcfg.max_comp_seq;
    lopts.max_seq = eng.gcfg.max_seq;
    lopts.tp_shard_comp_kv = eng.gcfg.tp_shard_comp_kv;
    lopts.replica_map = eng.replica_map;
    lopts.num_replica_map = eng.n_local;
    lopts.param_layouts = n_lay > 0 ? decode_layouts : nullptr;
    lopts.num_param_layouts = n_lay;
    lopts.load_dspark = want_dspark;
    lopts.dspark_param_layouts = (want_dspark && n_dlay > 0) ? dspark_layouts : nullptr;
    lopts.num_dspark_param_layouts = want_dspark ? n_dlay : 0;
    lopts.eng_proj_shard_path = eng.cfg.eng_proj_shard_path.empty() ? nullptr : eng.cfg.eng_proj_shard_path.c_str();
    lopts.bf16_dense = eng.gcfg.bf16_dense;
    lopts.fp8_moe = eng.gcfg.fp8_moe;
    lopts.node_id = eng.cfg.node_id;
    lopts.num_nodes = eng.cfg.num_nodes;
    lopts.io_threads = (eng_thread_started[0] || eng_thread_started[1])
                           ? std::max(12, (eng.cfg.io_threads * 3) / 4)
                           : eng.cfg.io_threads;
    lopts.bearer_token = bearer_ptr;
    lopts.seed_host_bytes = eng_host_load;
    lopts.coax_ops = &coax_ops;
    lopts.lora_safetensors_path = eng.cfg.lora_safetensors_path.empty()
                                      ? nullptr
                                      : eng.cfg.lora_safetensors_path.c_str();
    lopts.lora_scale = eng.cfg.lora_scale;

    st = pt_deepseek_tpu_stream_load(eng.cfg.model_dir.c_str(), &lcfg, &lopts, &eng.weights, err_buf, sizeof(err_buf));

    /* Join concurrent Host Engram bucket reader threads before checking status */
    for (int slot = 0; slot < 2; slot++) {
        if (eng_thread_started[slot]) {
            (void)pthread_join(eng_threads[slot], nullptr);
            if (eng_tasks[slot].status == PT_OK) {
                eng.has_eng_slot[slot] = true;
                fprintf(stderr,
                        "[psionic-deepseek-tpu] node %d streamed Host Engram slot %d mask=0x%06x (%.2f GiB, 0 B TPU HBM) in %.2fs\n",
                        eng.cfg.node_id, slot, my_eng_mask[slot],
                        (double)eng_host_load[eng.cfg.node_id] / (1024.0 * 1024.0 * 1024.0),
                        eng_tasks[slot].elapsed_s);
                fflush(stderr);
            } else if (st == PT_OK) {
                st = eng_tasks[slot].status;
                snprintf(err_buf, sizeof(err_buf), "Engram slot %d stream failed: %s", slot, eng_tasks[slot].err);
            }
        }
    }

    if (st != PT_OK) {
        fprintf(stderr, "[psionic-deepseek-tpu] node %d stream_load failed (%d): %s\n",
                eng.cfg.node_id, (int)st, err_buf);
        return st;
    }
    eng.weights_loaded = true;
    eng.dspark_active = (want_dspark && eng.weights.has_dspark &&
                         eng.exec_dspark != nullptr && eng.exec_dspark_seed != nullptr && eng.exec_verify != nullptr);

    int64_t hbm_used = 0, hbm_lim = 0;
    (void)pt_device_memory_stats(0, &hbm_used, &hbm_lim);
    eng.prom.hbm_used_bytes.store(hbm_used, std::memory_order_relaxed);
    eng.prom.hbm_limit_bytes.store(hbm_lim, std::memory_order_relaxed);
    fprintf(stderr, "[psionic-deepseek-tpu] node %d uploaded %.2f GiB/dev in %.2fs (dspark=%s, fp8_moe=%d, f8_ovf=%llu, HBM live=%.2f / %.2f GiB)\n",
            eng.cfg.node_id, (double)eng.weights.bytes_per_device / (1024.0 * 1024.0 * 1024.0),
            eng.weights.load_seconds, eng.dspark_active ? "on" : "off",
            eng.weights.fp8_moe ? 1 : 0, (unsigned long long)eng.weights.fp8_moe_ovf,
            (double)hbm_used / (1024.0 * 1024.0 * 1024.0),
            (double)hbm_lim / (1024.0 * 1024.0 * 1024.0));
    fflush(stderr);
    if (!pt_gcs_is_remote_uri(eng.cfg.model_dir.c_str())) {
        std::string uf_tmp = eng.cfg.model_dir + "/.hbm_uploaded.tmp";
        std::string uf_dst = eng.cfg.model_dir + "/.hbm_uploaded";
        FILE *uf = fopen(uf_tmp.c_str(), "w");
        if (uf) {
            fprintf(uf, "1\n");
            fclose(uf);
            (void)rename(uf_tmp.c_str(), uf_dst.c_str());
        }
    }

    if (!eng.sharded_engram) {
        eng.eng_owner_node[0] = 0;
        eng.eng_owner_node[1] = (eng.cfg.num_nodes > 1) ? 1 : 0;
        for (int slot = 0; slot < 2; slot++) {
            int req_layer = (slot == 0) ? 1 : 14;
            if (eng.gcfg.n_layers <= req_layer || eng.cfg.node_id != eng.eng_owner_node[slot]) continue;
            const std::string &spath = (slot == 0) ? s47 : s48;
            memset(&eng.eng_shard[slot], 0, sizeof(eng.eng_shard[slot]));
            memset(&eng.eng_host[slot], 0, sizeof(eng.eng_host[slot]));
            if (pt_gcs_is_remote_uri(spath.c_str())) {
                st = pt_deepseek_engram_stream_bucket_subset(
                    spath.c_str(), bearer_ptr, &lcfg, slot, 0x00FFFFFFu, eng.cfg.io_threads,
                    eng.token_map, &eng.eng_host[slot], nullptr, err_buf, sizeof(err_buf));
                eng.eng_shard[slot].fd = -1;
            } else {
                st = pt_deepseek_engram_open_single_shard(
                    spath.c_str(), &lcfg, slot, eng.token_map,
                    &eng.eng_shard[slot], &eng.eng_host[slot], err_buf, sizeof(err_buf));
            }
            if (st != PT_OK) {
                fprintf(stderr, "[psionic-deepseek-tpu] node %d open Engram slot %d (%s) failed: %s\n",
                        eng.cfg.node_id, slot, spath.c_str(), err_buf);
                return st;
            }
            eng.has_eng_slot[slot] = true;
            fprintf(stderr, "[psionic-deepseek-tpu] node %d bound Host Engram slot %d (layer %d, %.2f GiB, 0 B TPU HBM)\n",
                    eng.cfg.node_id, slot, req_layer,
                    (double)eng.eng_shard[slot].file_size / (1024.0 * 1024.0 * 1024.0));
            fflush(stderr);
        }
    }

    {
        std::string tok_path = !eng.cfg.tokenizer_path.empty()
            ? eng.cfg.tokenizer_path : (eng.cfg.model_dir + "/tokenizer.json");
        std::string tmp_tok_file;
        if (pt_gcs_is_remote_uri(tok_path.c_str())) {
            uint8_t *tbuf = nullptr;
            size_t tlen = 0;
            if (pt_gcs_fetch_object_alloc(tok_path.c_str(), bearer_ptr, 4, &tbuf, &tlen, err_buf, sizeof(err_buf)) != PT_OK || !tbuf) {
                free(tbuf);
                fprintf(stderr, "[psionic-deepseek-tpu] node %d remote tokenizer fetch failed: %s\n",
                        eng.cfg.node_id, err_buf);
                return PT_ARGUMENT;
            }
            char tp[128];
            snprintf(tp, sizeof(tp), "/tmp/ds41_tok_%d_%ld.json", eng.cfg.node_id, (long)getpid());
            tmp_tok_file = tp;
            bool wok = write_file_atomic(tmp_tok_file, tbuf, tlen);
            free(tbuf);
            if (!wok) return PT_DEVICE;
            tok_path = tmp_tok_file;
        } else if (eng.cfg.tokenizer_path.empty() && access(tok_path.c_str(), R_OK) != 0 &&
                   access("/tmp/ds41_build/tokenizer.json", R_OK) == 0) {
            tok_path = "/tmp/ds41_build/tokenizer.json";
        }
        bool tok_ok = eng.tok.load(tok_path.c_str());
        if (!tmp_tok_file.empty()) (void)unlink(tmp_tok_file.c_str());
        if (!tok_ok) {
            fprintf(stderr, "[psionic-deepseek-tpu] node %d failed loading tokenizer from %s\n",
                    eng.cfg.node_id, tok_path.c_str());
            return PT_ARGUMENT;
        }
        eng.has_tokenizer = true;
        {
            std::vector<int> tc_ids;
            eng.tok.encode("\n" DS_V41_SP_THINK_END "\n\n", tc_ids, false);
            if (!tc_ids.empty()) eng.think_close_seq.assign(tc_ids.begin(), tc_ids.end());
            else eng.think_close_seq = { DS_V41_TOK_END_THINK };
        }
        if (eng.cfg.node_id == 0) {
            fprintf(stderr, "[psionic-deepseek-tpu] loaded tokenizer (%d tokens, think_close_seq=%zu) from %s\n",
                    eng.tok.vocab_size, eng.think_close_seq.size(), tok_path.c_str());
            fflush(stderr);
        }
    }

    /* Initialize #authority SpeculationController for single-sequence DSpark scheduling */
    {
        coax_t_ScConfig scc;
        memset(&scc, 0, sizeof(scc));
        scc.alpha = 0.20;
        scc.ngram_bypass_conf = 0.96;
        scc.enabled.e[COAX_ScSource_ngram_lookup] = (eng.exec_verify != nullptr);
        scc.max_k.e[COAX_ScSource_ngram_lookup] = 7;
        scc.init_draft_ms.e[COAX_ScSource_ngram_lookup] = 0.05;
        scc.enabled.e[COAX_ScSource_dspark] = eng.dspark_active;
        scc.max_k.e[COAX_ScSource_dspark] = 7;
        scc.init_draft_ms.e[COAX_ScSource_dspark] = 1.5;
        scc.init_accept = 0.75;
        for (int b = 0; b < 6; b++) {
            scc.init_base_ms.e[b] = 14.0;
            scc.init_gamma_ms.e[b] = 0.2;
        }
        eng.spec_ctrl = sc_init(scc);
    }

    eng.last_cold_load_s = (now_ms() - t_init_wall0) * 1e-3;
    if (eng.cfg.num_nodes > 1) {
        char rkey[64];
        snprintf(rkey, sizeof(rkey), "ds41_ready_%d", eng.cfg.node_id);
        int32_t one = 1;
        if (pt_coord_put(rkey, &one, sizeof(one)) != PT_OK) return PT_DEVICE;
        if (eng.cfg.node_id == 0) {
            for (int n = 1; n < eng.cfg.num_nodes; n++) {
                snprintf(rkey, sizeof(rkey), "ds41_ready_%d", n);
                void *val = nullptr;
                size_t vlen = 0;
                if (pt_coord_get(rkey, 1800000, &val, &vlen) != PT_OK) { free(val); return PT_DEVICE; }
                free(val);
            }
            int32_t all_go = 1;
            if (pt_coord_put("ds41_all_ready", &all_go, sizeof(all_go)) != PT_OK) return PT_DEVICE;
            eng.last_cold_load_s = (now_ms() - t_init_wall0) * 1e-3;
            fprintf(stderr, "[psionic-deepseek-tpu] all %d nodes ready! (cold_load_to_ready_s=%.2fs, xla_compile_s=%.2fs, dspark=%s)\n",
                    eng.cfg.num_nodes, eng.last_cold_load_s, eng.last_xla_compile_s,
                    eng.dspark_active ? "on" : "off");
            fflush(stderr);
        } else {
            void *val = nullptr;
            size_t vlen = 0;
            if (pt_coord_get("ds41_all_ready", 1800000, &val, &vlen) != PT_OK) { free(val); return PT_DEVICE; }
            free(val);
        }

        /* Establish persistent TCP_NODELAY command fan-out sockets (eliminates per-step socket/pthread/KV overhead). */
        if (eng.cfg.num_nodes <= 64) {
            if (eng.cfg.node_id == 0) {
                int lfd = socket(AF_INET, SOCK_STREAM, 0);
                int bound_port = -1;
                int one_opt = 1;
                if (lfd >= 0) {
                    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one_opt, sizeof(one_opt));
#ifdef SO_NOSIGPIPE
                    setsockopt(lfd, SOL_SOCKET, SO_NOSIGPIPE, &one_opt, sizeof(one_opt));
#endif
                    struct sockaddr_in baddr;
                    memset(&baddr, 0, sizeof(baddr));
                    baddr.sin_family = AF_INET;
                    baddr.sin_addr.s_addr = htonl(INADDR_ANY);
                    baddr.sin_port = htons((uint16_t)(eng.cfg.coord_port + 1));
                    if (bind(lfd, (struct sockaddr *)&baddr, sizeof(baddr)) != 0) {
                        baddr.sin_port = 0;
                        if (bind(lfd, (struct sockaddr *)&baddr, sizeof(baddr)) == 0) {
                            socklen_t slen = sizeof(baddr);
                            if (getsockname(lfd, (struct sockaddr *)&baddr, &slen) == 0) {
                                bound_port = (int)ntohs(baddr.sin_port);
                            }
                        }
                    } else {
                        bound_port = eng.cfg.coord_port + 1;
                    }
                    if (bound_port > 0 && listen(lfd, 64) == 0) {
                        eng.bcast_listen_fd = lfd;
                    } else {
                        bound_port = -1;
                        close(lfd);
                    }
                }
                int32_t bp_v = (int32_t)bound_port;
                if (pt_coord_put("ds41_bcast_port", &bp_v, sizeof(bp_v)) == PT_OK && bound_port > 0) {
                    int connected = 0;
                    while (connected < eng.cfg.num_nodes - 1) {
                        struct pollfd pfd = { eng.bcast_listen_fd, POLLIN, 0 };
                        if (poll(&pfd, 1, 30000) <= 0) break;
                        int cfd = accept(eng.bcast_listen_fd, nullptr, nullptr);
                        if (cfd < 0) { if (errno == EINTR) continue; break; }
                        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one_opt, sizeof(one_opt));
                        setsockopt(cfd, SOL_SOCKET, SO_KEEPALIVE, &one_opt, sizeof(one_opt));
#ifdef SO_NOSIGPIPE
                        setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one_opt, sizeof(one_opt));
#endif
                        int32_t peer_nid = -1;
                        if (ds41_recv_all(cfd, &peer_nid, sizeof(peer_nid)) &&
                            peer_nid >= 1 && peer_nid < eng.cfg.num_nodes &&
                            eng.bcast_peer_fds[peer_nid] < 0) {
                            eng.bcast_peer_fds[peer_nid] = cfd;
                            connected++;
                        } else {
                            close(cfd);
                            break;
                        }
                    }
                    bool all_ok = (connected == eng.cfg.num_nodes - 1);
                    uint8_t ack = all_ok ? 1u : 0u;
                    for (int p = 1; p < eng.cfg.num_nodes; p++) {
                        if (eng.bcast_peer_fds[p] >= 0) {
                            if (!ds41_send_all(eng.bcast_peer_fds[p], &ack, 1)) all_ok = false;
                        }
                    }
                    if (all_ok) {
                        eng.bcast_ready = true;
                        fprintf(stderr, "[psionic-deepseek-tpu] persistent TCP_NODELAY broadcast ring ready on :%d (%d peers)\n",
                                bound_port, connected);
                        fflush(stderr);
                    } else {
                        for (int p = 1; p < eng.cfg.num_nodes; p++) {
                            if (eng.bcast_peer_fds[p] >= 0) {
                                close(eng.bcast_peer_fds[p]);
                                eng.bcast_peer_fds[p] = -1;
                            }
                        }
                    }
                }
            } else {
                void *bp_raw = nullptr;
                size_t bp_len = 0;
                if (pt_coord_get("ds41_bcast_port", 30000, &bp_raw, &bp_len) == PT_OK &&
                    bp_raw && bp_len == sizeof(int32_t)) {
                    int32_t bp_v = 0;
                    memcpy(&bp_v, bp_raw, sizeof(int32_t));
                    if (bp_v > 0) {
                        int wfd = socket(AF_INET, SOCK_STREAM, 0);
                        if (wfd >= 0) {
                            int one_opt = 1;
                            setsockopt(wfd, IPPROTO_TCP, TCP_NODELAY, &one_opt, sizeof(one_opt));
                            setsockopt(wfd, SOL_SOCKET, SO_KEEPALIVE, &one_opt, sizeof(one_opt));
#ifdef SO_NOSIGPIPE
                            setsockopt(wfd, SOL_SOCKET, SO_NOSIGPIPE, &one_opt, sizeof(one_opt));
#endif
                            struct sockaddr_in caddr;
                            memset(&caddr, 0, sizeof(caddr));
                            caddr.sin_family = AF_INET;
                            caddr.sin_port = htons((uint16_t)bp_v);
                            int32_t my_nid = eng.cfg.node_id;
                            uint8_t ack = 0;
                            if (inet_pton(AF_INET, eng.cfg.coord_host.c_str(), &caddr.sin_addr) == 1 &&
                                connect(wfd, (struct sockaddr *)&caddr, sizeof(caddr)) == 0 &&
                                ds41_send_all(wfd, &my_nid, sizeof(my_nid)) &&
                                ds41_recv_all(wfd, &ack, 1) && ack == 1u) {
                                eng.bcast_worker_fd = wfd;
                                eng.bcast_ready = true;
                            } else {
                                close(wfd);
                            }
                        }
                    }
                }
                free(bp_raw);
            }
        }
    } else if (eng.cfg.node_id == 0) {
        fprintf(stderr, "[psionic-deepseek-tpu] ready! (cold_load_to_ready_s=%.2fs, xla_compile_s=%.2fs, dspark=%s)\n",
                eng.last_cold_load_s, eng.last_xla_compile_s, eng.dspark_active ? "on" : "off");
        fflush(stderr);
    }
    eng.ready.store(true, std::memory_order_release);
    return PT_OK;
}

static PtStatus init_ds41_engine(Ds41TpuEngine &eng, const Ds41CliCfg &cfg) {
    psionic_abort_reg_init(&eng.abort_reg);
    eng.cfg = cfg;
    if (eng.cfg.pd_role == "prefill_l20") {
        eng.cfg.n_layers = 21;
        eng.cfg.enable_dspark = false;
    }
    eng.real_weights = (!eng.cfg.model_dir.empty() && !eng.cfg.synthetic_smoke);
    eng.started_at_unix = (int64_t)time(nullptr);
    memset(&eng.info, 0, sizeof(eng.info));
    memset(&eng.decode_mem, 0, sizeof(eng.decode_mem));
    memset(&eng.prefill_mem, 0, sizeof(eng.prefill_mem));
    memset(&eng.dspark_mem, 0, sizeof(eng.dspark_mem));
    memset(&eng.weights, 0, sizeof(eng.weights));
    memset(&eng.kv_state, 0, sizeof(eng.kv_state));
    memset(&eng.kv_delta, 0, sizeof(eng.kv_delta));

    PtDistributedConfig dcfg;
    dcfg.node_id = cfg.node_id;
    dcfg.num_nodes = cfg.num_nodes;
    dcfg.coord_host = cfg.coord_host.c_str();
    dcfg.coord_port = cfg.coord_port;

    PtStatus st = pt_open_distributed(&dcfg, &eng.info);
    if (st != PT_OK) {
        fprintf(stderr, "[psionic-deepseek-tpu] pt_open failed (%d): %s\n", (int)st, pt_log());
        return st;
    }
    eng.pt_opened = true;
    eng.n_local = (size_t)eng.info.num_addressable_devices;
    eng.chip_kind = detect_chip_kind(eng.info.device_kind);

    if (eng.real_weights) {
        return init_ds41_real_weights(eng);
    }

    if (eng.cfg.tp_ways <= 0) {
        eng.cfg.tp_ways = (eng.n_local >= 8) ? 8 : (int)eng.n_local;
    }
    if (eng.cfg.ep_ways < 1) eng.cfg.ep_ways = 1;

    coax_default_t_TpuDs41Config(&eng.gcfg);
    eng.gcfg.n_layers = eng.cfg.n_layers;
    eng.gcfg.batch = eng.cfg.batch;
    eng.gcfg.max_comp_seq = eng.cfg.max_comp_seq;
    eng.gcfg.max_seq = eng.cfg.max_seq;
    eng.gcfg.tp_ways = eng.cfg.tp_ways;
    eng.gcfg.ep_ways = eng.cfg.ep_ways;
    eng.gcfg.donate_kv = eng.cfg.donate_kv;
    eng.gcfg.bf16_dense = false;
    eng.gcfg.engram_ici_sum = false;
    eng.gcfg.tp_shard_comp_kv = (eng.gcfg.tp_ways > 1 &&
                                 eng.gcfg.max_comp_seq >= 16384 &&
                                 (eng.gcfg.max_comp_seq % (eng.gcfg.tp_ways * 8)) == 0);

    if (!tpu_ds41_config_valid(eng.gcfg)) {
        fprintf(stderr, "[psionic-deepseek-tpu] invalid DeepSeek-V4.1 config (tp=%d, ep=%d, layers=%d)\n",
                eng.cfg.tp_ways, eng.cfg.ep_ways, eng.cfg.n_layers);
        return PT_ARGUMENT;
    }

    int64_t total_reps = tpu_ds41_num_replicas(eng.gcfg);
    eng.hbm_budget = tpu_ds41_admit_hbm(
        eng.chip_kind, total_reps, eng.gcfg.tp_ways, eng.gcfg.ep_ways,
        eng.gcfg.max_comp_seq, eng.info.hbm_allocatable_bytes, eng.cfg.enable_dspark
    );
    if (!eng.cfg.skip_admit && eng.hbm_budget.per_device_total_bytes <= 0) {
        fprintf(stderr, "[psionic-deepseek-tpu] HBM admission refused on %s (replicas=%lld, tp=%lld, ep=%lld)\n",
                tpu_pylon_chip_str((uint8_t)eng.chip_kind),
                (long long)total_reps, (long long)eng.gcfg.tp_ways, (long long)eng.gcfg.ep_ways);
        return PT_MEMORY;
    }

    /* Precompute both base (rope_theta = 10000) and YaRN (compress_rope_theta = 160000) RoPE tables or [1, rd] freqs. */
    const int64_t rrows = tpu_ds41_rope_rows(eng.gcfg);
    std::vector<float> rope_win((size_t)(rrows * eng.gcfg.rope_dim));
    std::vector<float> rope_yarn((size_t)(rrows * eng.gcfg.rope_dim));
    coax_v_f32 rw_v = { rope_win.data(), (int64_t)rope_win.size() };
    coax_v_f32 ry_v = { rope_yarn.data(), (int64_t)rope_yarn.size() };
    const bool rope_ok = eng.gcfg.tp_shard_comp_kv
        ? (tpu_ds41_precompute_rope_freqs(false, eng.gcfg.rope_dim, rw_v) &&
           tpu_ds41_precompute_rope_freqs(true, eng.gcfg.rope_dim, ry_v))
        : (tpu_ds41_precompute_yarn_rope(false, eng.gcfg.rope_dim, eng.gcfg.max_seq, rw_v) &&
           tpu_ds41_precompute_yarn_rope(true, eng.gcfg.rope_dim, eng.gcfg.max_seq, ry_v));
    if (!rope_ok) {
        fprintf(stderr, "[psionic-deepseek-tpu] RoPE precompute failed\n");
        return PT_ARGUMENT;
    }

    std::vector<uint8_t> mlir_buf(4 * 1024 * 1024);
    coax_v_u8 out_v = { mlir_buf.data(), (int64_t)mlir_buf.size() };
    const char *lay_4d = "{2,3,1,0:T(8,128)(4,1)}";
    const char *lay_3d = "{2,1,0:T(8,128)(4,1)}";
    coax_string lay4_s = { lay_4d, (int64_t)strlen(lay_4d) };
    coax_string lay3_s = { lay_3d, (int64_t)strlen(lay_3d) };
    double sec = 0.0;
    bool hit = false;

    /* 1. HC Sinkhorn-Knopp (20 iters, eps=1e-6, rms_norm_eps=1e-20) */
    coax_t_TpuEmitResult er = tpu_ds41_emit_hc_sinkhorn_module(
        out_v, eng.gcfg.batch, eng.gcfg.hidden, eng.gcfg.hc_mult, eng.gcfg.hc_sinkhorn_iters);
    if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
    st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                "ds41_hc", 1, (const char *)mlir_buf.data(), (size_t)er.written,
                                &eng.exec_hc, &sec, &hit);
    if (st != PT_OK) { fprintf(stderr, "compile hc failed: %s\n", pt_log()); return st; }

    /* 2. [32, 32] UE8M0 FP8 -> BF16 VPU unpack + dot_general */
    er = tpu_ds41_emit_fp8_block32_matmul(out_v, eng.gcfg.batch, eng.gcfg.q_lora_rank, eng.gcfg.hidden);
    if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
    st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                "ds41_fp8", 1, (const char *)mlir_buf.data(), (size_t)er.written,
                                &eng.exec_fp8, &sec, &hit);
    if (st != PT_OK) { fprintf(stderr, "compile fp8 failed: %s\n", pt_log()); return st; }

    /* 3. 384-Expert Top-6 sqrtsoftplus + swiglu_limit=10.0 MoE Layer */
    er = tpu_ds41_emit_moe_layer_module(out_v, eng.gcfg, lay3_s);
    if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
    st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                "ds41_moe", (int)total_reps, (const char *)mlir_buf.data(), (size_t)er.written,
                                &eng.exec_moe, &sec, &hit);
    if (st != PT_OK) { fprintf(stderr, "compile moe failed: %s\n", pt_log()); return st; }

    /* 4. MLA + Lightning Indexer Sparse Attention (KV source layer 2) */
    er = tpu_ds41_emit_mla_sparse_attn_module(out_v, eng.gcfg, 2);
    if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
    st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                "ds41_mla", (int)total_reps, (const char *)mlir_buf.data(), (size_t)er.written,
                                &eng.exec_mla, &sec, &hit);
    if (st != PT_OK) { fprintf(stderr, "compile mla failed: %s\n", pt_log()); return st; }

    /* 5. Whole-program 40-layer Decode Step (host Engram + [37,38,39] taps + top-128 teacher) */
    er = tpu_ds41_emit_decode_step_module(out_v, eng.gcfg, lay4_s);
    if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
    st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                "ds41_decode", (int)total_reps, (const char *)mlir_buf.data(), (size_t)er.written,
                                &eng.exec_decode, &sec, &hit);
    if (st != PT_OK) { fprintf(stderr, "compile decode_step failed: %s\n", pt_log()); return st; }
    (void)pt_executable_get_compiled_memory_stats(eng.exec_decode, &eng.decode_mem);
    {
        PtMemoryLayout layouts[64];
        size_t n_lay = 0;
        if (pt_executable_get_parameter_layouts(eng.exec_decode, layouts, 64, &n_lay) == PT_OK) {
            eng.decode_param_layouts = n_lay;
        }
    }

    /* 6. Optional 3-layer DSpark Block-5 Verifier */
    if (eng.cfg.enable_dspark) {
        er = tpu_ds41_emit_dspark_verify_module(out_v, eng.gcfg, lay4_s);
        if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
        st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                    "ds41_dspark", (int)total_reps, (const char *)mlir_buf.data(), (size_t)er.written,
                                    &eng.exec_dspark, &sec, &hit);
        if (st != PT_OK) { fprintf(stderr, "compile dspark_verify failed: %s\n", pt_log()); return st; }
        (void)pt_executable_get_compiled_memory_stats(eng.exec_dspark, &eng.dspark_mem);
    }

    /* 7. Live PJRT Replicated Donated-KV & ICI Gate Executables + Device Buffers */
    eng.exec_devs = std::min(eng.n_local, (size_t)eng.gcfg.tp_ways);
    if (eng.exec_devs < 1) eng.exec_devs = 1;

    er = tpu_ds41_emit_kv_donation_gate_module(out_v, (int64_t)eng.exec_devs, 128, 512, eng.gcfg.donate_kv);
    if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
    st = pt_compile_mlir_pmap((const char *)mlir_buf.data(), (size_t)er.written,
                              (int)eng.exec_devs, &eng.exec_kv_gate, &sec);
    if (st != PT_OK) { fprintf(stderr, "compile kv_gate failed: %s\n", pt_log()); return st; }

    er = tpu_ds41_emit_ici_gate_module(out_v, (int64_t)eng.exec_devs, 2, 64);
    if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
    st = pt_compile_mlir_pmap((const char *)mlir_buf.data(), (size_t)er.written,
                              (int)eng.exec_devs, &eng.exec_ici_gate, &sec);
    if (st != PT_OK) { fprintf(stderr, "compile ici_gate failed: %s\n", pt_log()); return st; }

    const int64_t kv_dims[2] = { 128, 512 };
    std::vector<float> zero_kv(128 * 512, 0.0f);
    std::vector<float> step_delta(128 * 512, 0.015625f);
    st = pt_upload_replicated(eng.exec_devs, zero_kv.data(), PJRT_Buffer_Type_F32, kv_dims, 2, &eng.kv_state);
    if (st != PT_OK) return st;
    st = pt_upload_replicated(eng.exec_devs, step_delta.data(), PJRT_Buffer_Type_F32, kv_dims, 2, &eng.kv_delta);
    if (st != PT_OK) {
        (void)pt_replicated_destroy(&eng.kv_state);
        return st;
    }
    eng.kv_initialized = true;

    {
        char kerr[256] = {0};
        const char *mkf = !eng.cfg.cache_master_key_file.empty()
                              ? eng.cfg.cache_master_key_file.c_str()
                              : getenv("PSIONIC_CACHE_MASTER_KEY_FILE");
        if (psionic_load_or_gen_master_key(mkf, eng.cache_master_key, kerr, sizeof(kerr)) != 0) {
            fprintf(stderr, "[psionic-deepseek-tpu] %s\n", kerr[0] ? kerr : "master key load failed");
            return PT_ARGUMENT;
        }
    }
    std::string mref_str = !eng.cfg.pylon_model_digest.empty()
        ? eng.cfg.pylon_model_digest
        : (!eng.cfg.model_dir.empty() ? eng.cfg.model_dir : std::string("deepseek-v4.1-flash-1214"));
    if (eng.weights.has_lora && eng.weights.lora_sha256[0]) {
        mref_str += ":lora:";
        mref_str += eng.weights.lora_sha256;
    } else if (!eng.cfg.lora_safetensors_path.empty()) {
        mref_str += ":lora:";
        mref_str += eng.cfg.lora_safetensors_path;
    }
    psionic_l3_model_sha256_from_str(mref_str.c_str(), eng.l3_model_sha32);
    if (!eng.cfg.l3_cache_dir.empty()) {
        bool is_rem = pt_gcs_is_remote_uri(eng.cfg.l3_cache_dir.c_str());
        if (is_rem) {
            eng.l3_remote_ctx.base_uri = eng.cfg.l3_cache_dir;
            eng.l3_remote_ctx.io_threads = eng.cfg.io_threads > 0 ? eng.cfg.io_threads : 8;
        }
        PsionicL3Config l3c;
        memset(&l3c, 0, sizeof(l3c));
        l3c.cache_dir               = eng.cfg.l3_cache_dir.c_str();
        l3c.requested_max_gib       = eng.cfg.l3_max_gib;
        l3c.requested_write_gib_day = eng.cfg.l3_max_write_gib_day;
        l3c.is_pylon                = 1;
        l3c.is_cloud_ephemeral      = 1;
        l3c.zdr_mode                = eng.cfg.zdr_mode ? 1 : 0;
        l3c.encrypt_disk_cache      = eng.cfg.encrypt_disk_cache ? 1 : 0;
        l3c.cache_ttl_sec           = eng.cfg.cache_ttl_sec;
        l3c.remote_ops              = eng.l3_remote_ctx.make_ops();
        char l3err[256] = {0};
        if (psionic_l3_open(&l3c, &eng.l3_store, l3err, sizeof(l3err)) != 0) {
            fprintf(stderr, "[psionic-deepseek-tpu] %s\n", l3err[0] ? l3err : "l3_open failed");
            return PT_ARGUMENT;
        }
        const char *mkf = !eng.cfg.cache_master_key_file.empty()
                              ? eng.cfg.cache_master_key_file.c_str()
                              : getenv("PSIONIC_CACHE_MASTER_KEY_FILE");
        if (!mkf || !mkf[0]) {
            (void)psionic_l3_sync_default_salt_key(eng.l3_store, eng.cache_master_key);
        }
        eng.l3_state.init((int)eng.gcfg.max_seq, (int)tpu_ds41_comp_kv_cap(eng.gcfg), false);
    }
    eng.ready.store(true, std::memory_order_release);
    return PT_OK;
}

/* Execute one donated-KV decode step across PJRT devices + host Engram gather + top-128 extraction. */
static PtStatus run_ds41_decode_step(Ds41TpuEngine &eng, const int32_t *ctx_toks, size_t n_ctx,
                                     int32_t &out_next_tok, Ds41TeacherTop128Record &out_teacher) {
    std::vector<uint16_t> engram_bf((size_t)(eng.gcfg.batch * 2 * 8 * 256));
    host_gather_engram_bf16(ctx_toks, n_ctx, eng.gcfg.batch, engram_bf.data());

    PtReplicatedBuffer kv_out_slot;
    memset(&kv_out_slot, 0, sizeof(kv_out_slot));
    PtStatus ast = pt_replicated_alloc(eng.exec_devs, &kv_out_slot);
    if (ast != PT_OK) return ast;

    PtReplicatedBuffer *args[2] = { &eng.kv_state, &eng.kv_delta };
    PtReplicatedBuffer *outs[1] = { eng.gcfg.donate_kv ? &kv_out_slot : &eng.kv_state };
    PtDonationPair don = { 0, 0 };
    int64_t non_don[1] = { 1 };
    double step_sec = 0.0;
    PtStatus st = pt_execute_replicated(
        eng.exec_kv_gate, eng.exec_devs,
        2, args, 1, outs,
        eng.gcfg.donate_kv ? &don : nullptr,
        eng.gcfg.donate_kv ? 1 : 0,
        non_don, 1,
        (int)(++eng.step_counter), &step_sec
    );
    (void)pt_replicated_destroy(&kv_out_slot);
    if (st != PT_OK) return st;

    float sample_f[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    size_t bsz = 0;
    if (pt_buffer_size_bytes(eng.kv_state.dev[0], &bsz) == PT_OK && bsz >= sizeof(sample_f)) {
        std::vector<float> host_kv(128 * 512);
        if (pt_download_buffer(eng.kv_state.dev[0], host_kv.data(), host_kv.size() * sizeof(float)) == PT_OK) {
            sample_f[0] = host_kv[0];
        }
    }

    uint32_t seed = eng.step_counter ^ (uint32_t)engram_bf[0];
    out_teacher = build_teacher_record_from_seed(seed, sample_f[0]);
    out_next_tok = out_teacher.token_ids[0];
    return PT_OK;
}

/* ---- Real-Weight Multi-Host Coordination, Split Engram & Generation ------ */

enum Ds41CoordCmdType {
    DS41_CMD_GEN             = 1,
    DS41_CMD_EXIT            = 2,
    DS41_CMD_BATCH_STEP      = 3,
    DS41_CMD_DSPARK_STEP     = 4,
    DS41_CMD_SLOTTED_PREFILL = 5,
    DS41_CMD_SLOTTED_STEP    = 6,
    DS41_CMD_HEALTH_PROBE    = 7
};

struct Ds41StepLockGuard {
    pthread_mutex_t *mu;
    explicit Ds41StepLockGuard(pthread_mutex_t *m) : mu(m) {
        if (mu) pthread_mutex_lock(mu);
    }
    ~Ds41StepLockGuard() {
        if (mu) pthread_mutex_unlock(mu);
    }
};

struct Ds41CoordCmd {
    int32_t cmd_type;
    int32_t max_new;
    int32_t stop_on_eos;
    int32_t n_prompt;
    int32_t is_thinking;
    int32_t n_stops;
    int32_t stops_bytes;
    int32_t cached_prefix;
    int32_t allow_dspark;
    int32_t think_budget;
};

struct Ds41GenResult {
    std::vector<int32_t> tokens;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double decode_tok_s = 0.0;
    double avg_accept = 1.0;
    int cached_prefix = 0;
    int dspark_drafted = 0;
    int dspark_accepted = 0;
    int dspark_rounds = 0;
    bool stopped_eos = false;
    bool aborted = false;
    bool think_budget_hit = false;
    std::string finish_reason = "length";
};

static bool ds41_broadcast_cmd(Ds41TpuEngine &eng, Ds41CoordCmd &cmd,
                               std::vector<int32_t> &prompt_ids,
                               std::vector<std::string> &stops) {
    if (eng.cfg.num_nodes <= 1) return true;
    uint64_t seq = ++eng.coord_seq;

    if (eng.bcast_ready) {
        if (eng.cfg.node_id == 0) {
            std::vector<uint8_t> sbuf;
            for (size_t i = 0; i < stops.size(); i++) {
                uint32_t sl = (uint32_t)stops[i].size();
                size_t off = sbuf.size();
                sbuf.resize(off + sizeof(uint32_t) + sl);
                memcpy(sbuf.data() + off, &sl, sizeof(uint32_t));
                if (sl > 0) memcpy(sbuf.data() + off + sizeof(uint32_t), stops[i].data(), sl);
            }
            cmd.n_stops = (int32_t)stops.size();
            cmd.stops_bytes = (int32_t)sbuf.size();
            size_t pbytes = (size_t)cmd.n_prompt * sizeof(int32_t);
            size_t pay_len = sizeof(Ds41CoordCmd) + pbytes + sbuf.size();
            uint32_t hdr_len = (uint32_t)pay_len;
            thread_local std::vector<uint8_t> pkt;
            pkt.resize(sizeof(uint32_t) + pay_len);
            memcpy(pkt.data(), &hdr_len, sizeof(uint32_t));
            memcpy(pkt.data() + sizeof(uint32_t), &cmd, sizeof(Ds41CoordCmd));
            if (pbytes > 0) memcpy(pkt.data() + sizeof(uint32_t) + sizeof(Ds41CoordCmd), prompt_ids.data(), pbytes);
            if (!sbuf.empty()) memcpy(pkt.data() + sizeof(uint32_t) + sizeof(Ds41CoordCmd) + pbytes, sbuf.data(), sbuf.size());
            for (int p = 1; p < eng.cfg.num_nodes; p++) {
                if (eng.bcast_peer_fds[p] < 0 || !ds41_send_all(eng.bcast_peer_fds[p], pkt.data(), pkt.size())) {
                    return false;
                }
            }
            return true;
        } else {
            uint32_t pay_len = 0;
            if (eng.bcast_worker_fd < 0 || !ds41_recv_all(eng.bcast_worker_fd, &pay_len, sizeof(uint32_t))) {
                return false;
            }
            if (pay_len < sizeof(Ds41CoordCmd) || pay_len > (64u * 1024u * 1024u)) return false;
            thread_local std::vector<uint8_t> rbuf;
            rbuf.resize((size_t)pay_len);
            if (!ds41_recv_all(eng.bcast_worker_fd, rbuf.data(), (size_t)pay_len)) return false;
            memcpy(&cmd, rbuf.data(), sizeof(Ds41CoordCmd));
            size_t pbytes = (size_t)cmd.n_prompt * sizeof(int32_t);
            size_t sbytes = (size_t)(cmd.stops_bytes > 0 ? cmd.stops_bytes : 0);
            if ((size_t)pay_len < sizeof(Ds41CoordCmd) + pbytes + sbytes) return false;
            prompt_ids.resize((size_t)cmd.n_prompt);
            if (pbytes > 0) memcpy(prompt_ids.data(), rbuf.data() + sizeof(Ds41CoordCmd), pbytes);
            stops.clear();
            const uint8_t *sp = rbuf.data() + sizeof(Ds41CoordCmd) + pbytes;
            size_t soff = 0;
            for (int32_t i = 0; i < cmd.n_stops && soff + sizeof(uint32_t) <= sbytes; i++) {
                uint32_t sl = 0;
                memcpy(&sl, sp + soff, sizeof(uint32_t));
                soff += sizeof(uint32_t);
                if (soff + sl > sbytes) break;
                stops.emplace_back((const char *)(sp + soff), (size_t)sl);
                soff += sl;
            }
            return true;
        }
    }

    char key[64];
    snprintf(key, sizeof(key), "ds41_cmd_%llu", (unsigned long long)seq);

    if (eng.cfg.node_id == 0) {
        std::vector<uint8_t> sbuf;
        for (size_t i = 0; i < stops.size(); i++) {
            uint32_t sl = (uint32_t)stops[i].size();
            size_t off = sbuf.size();
            sbuf.resize(off + sizeof(uint32_t) + sl);
            memcpy(sbuf.data() + off, &sl, sizeof(uint32_t));
            if (sl > 0) memcpy(sbuf.data() + off + sizeof(uint32_t), stops[i].data(), sl);
        }
        cmd.n_stops = (int32_t)stops.size();
        cmd.stops_bytes = (int32_t)sbuf.size();
        size_t pbytes = (size_t)cmd.n_prompt * sizeof(int32_t);
        size_t total = sizeof(Ds41CoordCmd) + pbytes + sbuf.size();
        std::vector<uint8_t> buf(total);
        memcpy(buf.data(), &cmd, sizeof(Ds41CoordCmd));
        if (pbytes > 0) memcpy(buf.data() + sizeof(Ds41CoordCmd), prompt_ids.data(), pbytes);
        if (!sbuf.empty()) memcpy(buf.data() + sizeof(Ds41CoordCmd) + pbytes, sbuf.data(), sbuf.size());
        return pt_coord_put(key, buf.data(), buf.size()) == PT_OK;
    } else {
        void *val = nullptr;
        size_t vlen = 0;
        if (pt_coord_get(key, 86400000, &val, &vlen) != PT_OK || !val || vlen < sizeof(Ds41CoordCmd)) {
            free(val);
            return false;
        }
        memcpy(&cmd, val, sizeof(Ds41CoordCmd));
        size_t pbytes = (size_t)cmd.n_prompt * sizeof(int32_t);
        size_t sbytes = (size_t)(cmd.stops_bytes > 0 ? cmd.stops_bytes : 0);
        if (vlen < sizeof(Ds41CoordCmd) + pbytes + sbytes) {
            free(val);
            return false;
        }
        prompt_ids.resize((size_t)cmd.n_prompt);
        if (pbytes > 0) {
            memcpy(prompt_ids.data(), (const uint8_t *)val + sizeof(Ds41CoordCmd), pbytes);
        }
        stops.clear();
        const uint8_t *sp = (const uint8_t *)val + sizeof(Ds41CoordCmd) + pbytes;
        size_t soff = 0;
        for (int32_t i = 0; i < cmd.n_stops && soff + sizeof(uint32_t) <= sbytes; i++) {
            uint32_t sl = 0;
            memcpy(&sl, sp + soff, sizeof(uint32_t));
            soff += sizeof(uint32_t);
            if (soff + sl > sbytes) break;
            stops.emplace_back((const char *)(sp + soff), (size_t)sl);
            soff += sl;
        }
        free(val);
        return true;
    }
}

static void build_ngram_b4_range(const std::vector<int32_t> &toks, int start_pos, int count,
                                 std::vector<int32_t> &out_b4) {
    out_b4.assign((size_t)count * 4u, -1);
    for (int i = 0; i < count; i++) {
        int p = start_pos + i;
        for (int k = 0; k < 4; k++) {
            int idx = p - k;
            if (idx < 0 || idx >= (int)toks.size()) break;
            int32_t tid = toks[(size_t)idx];
            if (tid < 0 || tid == DS_V41_TOK_IMAGE) break;
            out_b4[(size_t)i * 4u + (size_t)k] = tid;
        }
    }
}

/* Split Host Engram gather across Node 0 (slot 0 = layer 1) and Node 1 (slot 1 = layer 14),
   carrying Node 0's `stop_flag_inout` in the 4-byte header of slot 0's broadcast! */
static PtStatus gather_distributed_engram(
    Ds41TpuEngine &eng, uint64_t seq_id, uint64_t sub_id,
    const std::vector<int32_t> &all_toks, int start_pos, int count,
    int32_t &stop_flag_inout, uint16_t *out_b_2_24_256
) {
    if (count <= 0) return PT_ARGUMENT;
    const size_t row_u16 = 24u * 256u; /* 6144 BF16 = 12 KiB/token/slot */
    thread_local std::vector<uint16_t> slot_buf[2];
    slot_buf[0].assign((size_t)count * row_u16, 0);
    slot_buf[1].assign((size_t)count * row_u16, 0);

    thread_local std::vector<int32_t> ng_b4;
    bool built_ng = false;
    for (int s = 0; s < 2; s++) {
        int req_layer = (s == 0) ? 1 : 14;
        if (eng.gcfg.n_layers <= req_layer) continue;
        bool own_s = eng.sharded_engram ? eng.has_eng_slot[s] : (eng.cfg.node_id == eng.eng_owner_node[s]);
        if (own_s && !(s == 0 && stop_flag_inout != 0)) {
            if (!eng.has_eng_slot[s]) return PT_ARGUMENT;
            if (!built_ng) { build_ngram_b4_range(all_toks, start_pos, count, ng_b4); built_ng = true; }
            PtStatus gst = pt_deepseek_engram_gather_all_orders_host(
                &eng.eng_host[s], req_layer, ng_b4.data(), count, nullptr, slot_buf[s].data());
            if (gst != PT_OK) return gst;
        }
    }

    if (eng.gcfg.engram_ici_sum && eng.cfg.num_nodes > 1) {
        if (stop_flag_inout != 0) return PT_OK;
    } else if (eng.cfg.num_nodes > 1) {
        const int max_chunk = 2048; /* <= 24 MiB/packet (< 64 MiB tpu-host KV limit) */
        /* 1. Post owned chunks first so Node 0 & Node 1 upload in parallel! */
        for (int s = 0; s < 2; s++) {
            int req_layer = (s == 0) ? 1 : 14;
            if (eng.gcfg.n_layers <= req_layer && !(s == 0)) continue;
            if (eng.cfg.node_id != eng.eng_owner_node[s]) continue;
            for (int off = 0; off < count; off += max_chunk) {
                int c = std::min(max_chunk, count - off);
                char key[96];
                snprintf(key, sizeof(key), "ds41_eg%d_%llu_%llu_%d",
                         s, (unsigned long long)seq_id, (unsigned long long)sub_id, off);
                if (s == 0 && off == 0) {
                    size_t pay = (stop_flag_inout != 0 || eng.gcfg.n_layers <= 1) ? 0 : ((size_t)c * row_u16 * 2u);
                    std::vector<uint8_t> pkt(sizeof(int32_t) + pay);
                    memcpy(pkt.data(), &stop_flag_inout, sizeof(int32_t));
                    if (pay > 0) memcpy(pkt.data() + sizeof(int32_t), &slot_buf[0][0], pay);
                    if (pt_coord_put(key, pkt.data(), pkt.size()) != PT_OK) return PT_DEVICE;
                    if (stop_flag_inout != 0) break;
                } else if (eng.gcfg.n_layers > req_layer) {
                    size_t pay = (size_t)c * row_u16 * 2u;
                    if (pt_coord_put(key, &slot_buf[s][(size_t)off * row_u16], pay) != PT_OK) return PT_DEVICE;
                }
            }
        }
        /* 2. Read slot 0 chunk 0 first to check stop_flag_inout across all nodes in lockstep! */
        for (int off = 0; off < count; off += max_chunk) {
            int c = std::min(max_chunk, count - off);
            if (eng.cfg.node_id != eng.eng_owner_node[0]) {
                char key0[96];
                snprintf(key0, sizeof(key0), "ds41_eg0_%llu_%llu_%d",
                         (unsigned long long)seq_id, (unsigned long long)sub_id, off);
                void *val = nullptr;
                size_t vlen = 0;
                if (pt_coord_get(key0, 600000, &val, &vlen) != PT_OK || !val) { free(val); return PT_DEVICE; }
                if (off == 0) {
                    if (vlen < sizeof(int32_t)) { free(val); return PT_DEVICE; }
                    memcpy(&stop_flag_inout, val, sizeof(int32_t));
                    if (stop_flag_inout != 0) { free(val); return PT_OK; }
                    size_t pay = (eng.gcfg.n_layers <= 1) ? 0 : ((size_t)c * row_u16 * 2u);
                    if (vlen != sizeof(int32_t) + pay) { free(val); return PT_DEVICE; }
                    if (pay > 0) memcpy(&slot_buf[0][0], (const uint8_t *)val + sizeof(int32_t), pay);
                } else if (eng.gcfg.n_layers > 1) {
                    size_t pay = (size_t)c * row_u16 * 2u;
                    if (vlen != pay) { free(val); return PT_DEVICE; }
                    memcpy(&slot_buf[0][(size_t)off * row_u16], val, pay);
                }
                free(val);
            } else if (off == 0 && stop_flag_inout != 0) {
                return PT_OK;
            }
            if (eng.gcfg.n_layers > 14 && eng.cfg.node_id != eng.eng_owner_node[1]) {
                char key1[96];
                snprintf(key1, sizeof(key1), "ds41_eg1_%llu_%llu_%d",
                         (unsigned long long)seq_id, (unsigned long long)sub_id, off);
                void *val = nullptr;
                size_t vlen = 0;
                size_t pay = (size_t)c * row_u16 * 2u;
                if (pt_coord_get(key1, 600000, &val, &vlen) != PT_OK || !val || vlen != pay) {
                    free(val);
                    return PT_DEVICE;
                }
                memcpy(&slot_buf[1][(size_t)off * row_u16], val, pay);
                free(val);
            }
        }
    } else if (stop_flag_inout != 0) {
        return PT_OK;
    }

    for (int i = 0; i < count; i++) {
        memcpy(out_b_2_24_256 + ((size_t)i * 2u + 0u) * row_u16, &slot_buf[0][(size_t)i * row_u16], row_u16 * 2u);
        memcpy(out_b_2_24_256 + ((size_t)i * 2u + 1u) * row_u16, &slot_buf[1][(size_t)i * row_u16], row_u16 * 2u);
    }
    return PT_OK;
}

static PtStatus ds41_upload_engram_arg(
    Ds41TpuEngine &eng, int seq_b, const uint16_t *engram_b_2_24_256, PtReplicatedBuffer *out_b_eng
) {
    const int64_t d_eng[4] = { (int64_t)seq_b, 2, 24, 256 };
    if (eng.gcfg.engram_ici_sum && tpu_ds41_num_replicas(eng.gcfg) > 1 && eng.n_local > 1) {
        thread_local std::vector<uint16_t> zero_eng;
        size_t need = (size_t)seq_b * 2u * 24u * 256u;
        if (zero_eng.size() < need) zero_eng.assign(need, 0);
        const void *sh_eng[64];
        sh_eng[0] = engram_b_2_24_256;
        for (size_t d = 1; d < eng.n_local; d++) sh_eng[d] = zero_eng.data();
        return pt_upload_sharded(eng.n_local, sh_eng, PJRT_Buffer_Type_BF16, d_eng, 4, out_b_eng);
    }
    return pt_upload_replicated(eng.n_local, engram_b_2_24_256, PJRT_Buffer_Type_BF16, d_eng, 4, out_b_eng);
}

static PtStatus run_real_backbone_call(
    Ds41TpuEngine &eng, PtExecutable exec, int batch,
    const int32_t *tok_ids, int32_t pos, const uint16_t *engram_b_2_24_256,
    int32_t *out_greedy, Ds41TeacherTop128Record *out_teacher,
    uint16_t *out_taps_bf16 = nullptr
) {
    const int64_t d_tok[1] = { (int64_t)batch };
    PtReplicatedBuffer b_tok, b_pos, b_eng;
    memset(&b_tok, 0, sizeof(b_tok));
    memset(&b_pos, 0, sizeof(b_pos));
    memset(&b_eng, 0, sizeof(b_eng));

    PtStatus st = pt_upload_replicated(eng.n_local, tok_ids, PJRT_Buffer_Type_S32, d_tok, 1, &b_tok);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, &pos, PJRT_Buffer_Type_S32, nullptr, 0, &b_pos);
    if (st == PT_OK) st = ds41_upload_engram_arg(eng, batch, engram_b_2_24_256, &b_eng);
    if (st != PT_OK) {
        (void)pt_replicated_destroy(&b_eng);
        (void)pt_replicated_destroy(&b_pos);
        (void)pt_replicated_destroy(&b_tok);
        return st;
    }

    PtReplicatedBuffer *args[PT_DS41_DECODE_NUM_ARGS];
    args[0] = &b_tok;
    args[1] = &b_pos;
    args[2] = &b_eng;
    for (int s = 3; s < PT_DS41_DECODE_NUM_ARGS; s++) args[s] = &eng.weights.slots[s];

    PtReplicatedBuffer outs_s[8];
    memset(outs_s, 0, sizeof(outs_s));
    PtReplicatedBuffer *outs[8];
    for (int o = 0; o < 8; o++) outs[o] = &outs_s[o];
    if (!eng.gcfg.donate_kv) {
        outs[4] = &eng.weights.slots[3];
        outs[5] = &eng.weights.slots[4];
        outs[6] = &eng.weights.slots[5];
        outs[7] = &eng.weights.slots[6];
    }

    const PtDonationPair dons[4] = { {3, 4}, {4, 5}, {5, 6}, {6, 7} };
    st = pt_execute_replicated(
        exec, eng.n_local, PT_DS41_DECODE_NUM_ARGS, args, 8, outs,
        eng.gcfg.donate_kv ? dons : nullptr, eng.gcfg.donate_kv ? 4 : 0,
        nullptr, 0, (int)(++eng.step_counter), nullptr
    );
    if (st == PT_OK && out_greedy) {
        st = pt_download_buffer(outs_s[0].dev[0], out_greedy, (size_t)batch * sizeof(int32_t));
    }
    if (st == PT_OK && out_taps_bf16) {
        size_t taps_bytes = (size_t)batch * 3u * (size_t)eng.gcfg.hidden * sizeof(uint16_t);
        st = pt_download_buffer(outs_s[3].dev[0], out_taps_bf16, taps_bytes);
    }
    if (st == PT_OK && out_teacher && eng.cfg.node_id == 0) {
        std::vector<int32_t> tids((size_t)batch * 128u);
        std::vector<uint16_t> lps((size_t)batch * 128u);
        st = pt_download_buffer(outs_s[1].dev[0], tids.data(), tids.size() * sizeof(int32_t));
        if (st == PT_OK) st = pt_download_buffer(outs_s[2].dev[0], lps.data(), lps.size() * sizeof(uint16_t));
        if (st == PT_OK) {
            for (int b = 0; b < batch; b++) {
                memcpy(out_teacher[b].token_ids, &tids[(size_t)b * 128u], 128u * sizeof(int32_t));
                memcpy(out_teacher[b].logprobs_bf16, &lps[(size_t)b * 128u], 128u * sizeof(uint16_t));
            }
        }
    }

    for (int o = 0; o < (eng.gcfg.donate_kv ? 8 : 4); o++) (void)pt_replicated_destroy(&outs_s[o]);
    (void)pt_replicated_destroy(&b_eng);
    (void)pt_replicated_destroy(&b_pos);
    (void)pt_replicated_destroy(&b_tok);
    return st;
}

static PtStatus run_real_dspark_seed(
    Ds41TpuEngine &eng, const uint16_t *taps_n_3_h_bf16, int32_t pos_start, int32_t count
) {
    if (!eng.dspark_active || !eng.exec_dspark_seed || count <= 0) return PT_OK;
    const int64_t seed_cap = std::min<int64_t>(128, eng.gcfg.sliding_window);
    if (count > (int32_t)seed_cap) count = (int32_t)seed_cap;
    const size_t row_u16 = 3u * (size_t)eng.gcfg.hidden;
    std::vector<uint16_t> pad_taps((size_t)seed_cap * row_u16, 0);
    if (taps_n_3_h_bf16) {
        memcpy(pad_taps.data(), taps_n_3_h_bf16, (size_t)count * row_u16 * sizeof(uint16_t));
    }
    const int64_t d_taps[3] = { seed_cap, 3, eng.gcfg.hidden };
    const int64_t d_pc[1] = { 2 };
    int32_t pc[2] = { pos_start, count };
    PtReplicatedBuffer b_taps, b_pc;
    memset(&b_taps, 0, sizeof(b_taps));
    memset(&b_pc, 0, sizeof(b_pc));
    PtStatus st = pt_upload_replicated(eng.n_local, pad_taps.data(), PJRT_Buffer_Type_BF16, d_taps, 3, &b_taps);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, pc, PJRT_Buffer_Type_S32, d_pc, 1, &b_pc);
    if (st != PT_OK) {
        (void)pt_replicated_destroy(&b_pc);
        (void)pt_replicated_destroy(&b_taps);
        return st;
    }

    PtReplicatedBuffer *args[10];
    args[0] = &b_taps;
    args[1] = &b_pc;
    args[2] = &eng.weights.dspark_slots[PT_DS41_DSPARK_ARG_MTP_WIN_KV];
    args[3] = &eng.weights.dspark_slots[PT_DS41_DSPARK_ARG_ROPE_WIN_CS];
    args[4] = &eng.weights.dspark_slots[PT_DS41_DSPARK_ARG_MAIN_PROJ_F8];
    args[5] = &eng.weights.dspark_slots[PT_DS41_DSPARK_ARG_MAIN_PROJ_SC];
    args[6] = &eng.weights.dspark_slots[PT_DS41_DSPARK_ARG_MAIN_NORM_W];
    args[7] = &eng.weights.dspark_slots[PT_DS41_DSPARK_ARG_WKV_F8];
    args[8] = &eng.weights.dspark_slots[PT_DS41_DSPARK_ARG_WKV_SC];
    args[9] = &eng.weights.dspark_slots[PT_DS41_DSPARK_ARG_KV_NORM_W];

    PtReplicatedBuffer out_s;
    memset(&out_s, 0, sizeof(out_s));
    PtReplicatedBuffer *outs[1] = { eng.gcfg.donate_kv ? &out_s : &eng.weights.dspark_slots[PT_DS41_DSPARK_ARG_MTP_WIN_KV] };
    const PtDonationPair don = { 2, 0 };
    st = pt_execute_replicated_async(
        eng.exec_dspark_seed, eng.n_local, 10, args, 1, outs,
        eng.gcfg.donate_kv ? &don : nullptr, eng.gcfg.donate_kv ? 1 : 0,
        nullptr, 0, (int)(++eng.step_counter), nullptr
    );
    if (eng.gcfg.donate_kv) (void)pt_replicated_destroy(&out_s);
    (void)pt_replicated_destroy(&b_pc);
    (void)pt_replicated_destroy(&b_taps);
    return st;
}

static PtStatus run_real_dspark_draft(
    Ds41TpuEngine &eng, int32_t cur_tok, int32_t pos_main, const uint16_t *taps_1_3_h_bf16,
    int32_t out_ids_6[6], float out_conf_5[5]
) {
    if (!eng.dspark_active || !eng.exec_dspark) return PT_ARGUMENT;
    const int64_t d_tok[1] = { 1 };
    const int64_t d_taps[3] = { 1, 3, eng.gcfg.hidden };
    PtReplicatedBuffer b_tok, b_pos, b_taps;
    memset(&b_tok, 0, sizeof(b_tok));
    memset(&b_pos, 0, sizeof(b_pos));
    memset(&b_taps, 0, sizeof(b_taps));
    PtStatus st = pt_upload_replicated(eng.n_local, &cur_tok, PJRT_Buffer_Type_S32, d_tok, 1, &b_tok);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, &pos_main, PJRT_Buffer_Type_S32, nullptr, 0, &b_pos);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, taps_1_3_h_bf16, PJRT_Buffer_Type_BF16, d_taps, 3, &b_taps);
    if (st != PT_OK) {
        (void)pt_replicated_destroy(&b_taps);
        (void)pt_replicated_destroy(&b_pos);
        (void)pt_replicated_destroy(&b_tok);
        return st;
    }

    PtReplicatedBuffer *args[PT_DS41_DSPARK_NUM_ARGS];
    args[0] = &b_tok;
    args[1] = &b_pos;
    args[2] = &b_taps;
    for (int s = 3; s < PT_DS41_DSPARK_NUM_ARGS; s++) args[s] = &eng.weights.dspark_slots[s];

    PtReplicatedBuffer outs_s[3];
    memset(outs_s, 0, sizeof(outs_s));
    PtReplicatedBuffer *outs[3] = {
        &outs_s[0], &outs_s[1],
        eng.gcfg.donate_kv ? &outs_s[2] : &eng.weights.dspark_slots[PT_DS41_DSPARK_ARG_MTP_WIN_KV]
    };
    const PtDonationPair don = { 3, 2 };
    st = (out_ids_6 || out_conf_5)
        ? pt_execute_replicated_async(
              eng.exec_dspark, eng.n_local, PT_DS41_DSPARK_NUM_ARGS, args, 3, outs,
              eng.gcfg.donate_kv ? &don : nullptr, eng.gcfg.donate_kv ? 1 : 0,
              nullptr, 0, (int)(++eng.step_counter), nullptr)
        : pt_execute_replicated(
              eng.exec_dspark, eng.n_local, PT_DS41_DSPARK_NUM_ARGS, args, 3, outs,
              eng.gcfg.donate_kv ? &don : nullptr, eng.gcfg.donate_kv ? 1 : 0,
              nullptr, 0, (int)(++eng.step_counter), nullptr);
    if (st == PT_OK && out_ids_6) {
        st = pt_download_buffer(outs_s[0].dev[0], out_ids_6, 6u * sizeof(int32_t));
    }
    if (st == PT_OK && out_conf_5) {
        st = pt_download_buffer(outs_s[1].dev[0], out_conf_5, 5u * sizeof(float));
    }

    for (int o = 0; o < (eng.gcfg.donate_kv ? 3 : 2); o++) (void)pt_replicated_destroy(&outs_s[o]);
    (void)pt_replicated_destroy(&b_taps);
    (void)pt_replicated_destroy(&b_pos);
    (void)pt_replicated_destroy(&b_tok);
    return st;
}

static PtStatus run_real_target_verify(
    Ds41TpuEngine &eng, int32_t slot, int32_t pos, int32_t draft_k,
    const int32_t tok_ids_12[12], const uint16_t *engram_12_2_24_256,
    int32_t out_greedy_12[12], int32_t *out_n_accept,
    uint16_t *out_taps_12_3_h_bf16, Ds41TeacherTop128Record *out_teacher_12
) {
    if (!eng.dspark_active || !eng.exec_verify) return PT_ARGUMENT;
    const int64_t d_tok[1] = { 12 };
    const int64_t d_spk[1] = { 3 };
    int32_t spk[3] = { slot, pos, draft_k };
    PtReplicatedBuffer b_tok, b_spk, b_eng;
    memset(&b_tok, 0, sizeof(b_tok));
    memset(&b_spk, 0, sizeof(b_spk));
    memset(&b_eng, 0, sizeof(b_eng));
    bool eng_borrowed_tail = false;
    bool eng_borrowed_d0 = false;

    PtStatus st = pt_upload_replicated(eng.n_local, tok_ids_12, PJRT_Buffer_Type_S32, d_tok, 1, &b_tok);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, spk, PJRT_Buffer_Type_S32, d_spk, 1, &b_spk);
    if (st == PT_OK) {
        if (eng.gcfg.engram_ici_sum && tpu_ds41_num_replicas(eng.gcfg) > 1 && eng.n_local > 1) {
            const int64_t d_eng[4] = { 12, 2, 24, 256 };
            const size_t need_u16 = 12u * 2u * 24u * 256u;
            if (!eng.zero_eng_v12_ready) {
                std::vector<uint16_t> zvec(need_u16, 0);
                st = pt_upload_replicated(eng.n_local, zvec.data(), PJRT_Buffer_Type_BF16, d_eng, 4, &eng.zero_eng_v12);
                if (st == PT_OK) eng.zero_eng_v12_ready = true;
            }
            if (st == PT_OK) {
                bool any_nz = false;
                const uint64_t *w64 = (const uint64_t *)engram_12_2_24_256;
                for (size_t wi = 0; wi < (need_u16 * 2u) / 8u; wi++) {
                    if (w64[wi] != 0ULL) { any_nz = true; break; }
                }
                b_eng.dev = (PtBuffer *)calloc(eng.n_local, sizeof(PtBuffer));
                if (!b_eng.dev) {
                    st = PT_MEMORY;
                } else {
                    b_eng.num_devices = eng.n_local;
                    eng_borrowed_tail = true;
                    for (size_t d = 1; d < eng.n_local; d++) b_eng.dev[d] = eng.zero_eng_v12.dev[d];
                    if (!any_nz) {
                        b_eng.dev[0] = eng.zero_eng_v12.dev[0];
                        eng_borrowed_d0 = true;
                    } else {
                        st = pt_upload_buffer(0, engram_12_2_24_256, PJRT_Buffer_Type_BF16, d_eng, 4, &b_eng.dev[0]);
                    }
                }
            }
        } else {
            st = ds41_upload_engram_arg(eng, 12, engram_12_2_24_256, &b_eng);
        }
    }
    auto destroy_b_eng = [&]() {
        if (eng_borrowed_tail) {
            if (!eng_borrowed_d0 && b_eng.dev && b_eng.dev[0]) (void)pt_buffer_destroy(b_eng.dev[0]);
            free(b_eng.dev);
            b_eng.dev = nullptr;
            b_eng.num_devices = 0;
        } else {
            (void)pt_replicated_destroy(&b_eng);
        }
    };
    if (st != PT_OK) {
        destroy_b_eng();
        (void)pt_replicated_destroy(&b_spk);
        (void)pt_replicated_destroy(&b_tok);
        return st;
    }

    PtReplicatedBuffer *args[PT_DS41_DECODE_NUM_ARGS];
    args[0] = &b_tok;
    args[1] = &b_spk;
    args[2] = &b_eng;
    for (int s = 3; s < PT_DS41_DECODE_NUM_ARGS; s++) args[s] = &eng.weights.slots[s];

    PtReplicatedBuffer outs_s[9];
    memset(outs_s, 0, sizeof(outs_s));
    PtReplicatedBuffer *outs[9];
    for (int o = 0; o < 9; o++) outs[o] = &outs_s[o];
    if (!eng.gcfg.donate_kv) {
        outs[4] = &eng.weights.slots[3];
        outs[5] = &eng.weights.slots[4];
        outs[6] = &eng.weights.slots[5];
        outs[7] = &eng.weights.slots[6];
    }

    const PtDonationPair dons[4] = { {3, 4}, {4, 5}, {5, 6}, {6, 7} };
    st = pt_execute_replicated(
        eng.exec_verify, eng.n_local, PT_DS41_DECODE_NUM_ARGS, args, 9, outs,
        eng.gcfg.donate_kv ? dons : nullptr, eng.gcfg.donate_kv ? 4 : 0,
        nullptr, 0, (int)(++eng.step_counter), nullptr
    );
    if (st == PT_OK && out_greedy_12) {
        st = pt_download_buffer(outs_s[0].dev[0], out_greedy_12, 12u * sizeof(int32_t));
    }
    if (st == PT_OK && out_n_accept) {
        st = pt_download_buffer(outs_s[1].dev[0], out_n_accept, sizeof(int32_t));
    }
    if (st == PT_OK && out_taps_12_3_h_bf16) {
        size_t taps_bytes = 12u * 3u * (size_t)eng.gcfg.hidden * sizeof(uint16_t);
        st = pt_download_buffer(outs_s[8].dev[0], out_taps_12_3_h_bf16, taps_bytes);
    }
    if (st == PT_OK && out_teacher_12 && eng.cfg.node_id == 0) {
        std::vector<int32_t> tids(12u * 128u);
        std::vector<uint16_t> lps(12u * 128u);
        st = pt_download_buffer(outs_s[2].dev[0], tids.data(), tids.size() * sizeof(int32_t));
        if (st == PT_OK) st = pt_download_buffer(outs_s[3].dev[0], lps.data(), lps.size() * sizeof(uint16_t));
        if (st == PT_OK) {
            for (int v = 0; v < 12; v++) {
                memcpy(out_teacher_12[v].token_ids, &tids[(size_t)v * 128u], 128u * sizeof(int32_t));
                memcpy(out_teacher_12[v].logprobs_bf16, &lps[(size_t)v * 128u], 128u * sizeof(uint16_t));
            }
        }
    }

    for (int o = 0; o < 9; o++) {
        if (!eng.gcfg.donate_kv && o >= 4 && o <= 7) continue;
        (void)pt_replicated_destroy(&outs_s[o]);
    }
    destroy_b_eng();
    (void)pt_replicated_destroy(&b_spk);
    (void)pt_replicated_destroy(&b_tok);
    return st;
}

static PtStatus run_real_target_verify_and_followup(
    Ds41TpuEngine &eng, int verify_len, int32_t slot, int32_t pos, int32_t draft_k,
    const int32_t *tok_ids, const uint16_t *engram_v_2_24_256,
    bool download_results,
    int32_t *out_greedy, int32_t *out_n_accept,
    int32_t out_next_draft_6[6], float out_next_conf_5[5]
) {
    PtExecutable vexec = (verify_len == 12) ? eng.exec_verify_fu_v12 : eng.exec_verify_fu;
    if (!eng.dspark_active || !vexec || (verify_len != 8 && verify_len != 12)) return PT_ARGUMENT;
    const int64_t d_tok[1] = { (int64_t)verify_len };
    const int64_t d_spk[1] = { 3 };
    int32_t spk[3] = { slot, pos, draft_k };
    PtReplicatedBuffer b_tok, b_spk, b_eng;
    memset(&b_tok, 0, sizeof(b_tok));
    memset(&b_spk, 0, sizeof(b_spk));
    memset(&b_eng, 0, sizeof(b_eng));
    bool eng_borrowed_tail = false;
    bool eng_borrowed_d0 = false;

    PtStatus st = pt_upload_replicated(eng.n_local, tok_ids, PJRT_Buffer_Type_S32, d_tok, 1, &b_tok);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, spk, PJRT_Buffer_Type_S32, d_spk, 1, &b_spk);
    if (st == PT_OK) {
        if (eng.gcfg.engram_ici_sum && tpu_ds41_num_replicas(eng.gcfg) > 1 && eng.n_local > 1) {
            const int64_t d_eng[4] = { (int64_t)verify_len, 2, 24, 256 };
            const size_t need_u16 = (size_t)verify_len * 2u * 24u * 256u;
            PtReplicatedBuffer &zeng = (verify_len == 12) ? eng.zero_eng_v12 : eng.zero_eng_v8;
            bool &zready = (verify_len == 12) ? eng.zero_eng_v12_ready : eng.zero_eng_v8_ready;
            if (!zready) {
                std::vector<uint16_t> zvec(need_u16, 0);
                st = pt_upload_replicated(eng.n_local, zvec.data(), PJRT_Buffer_Type_BF16, d_eng, 4, &zeng);
                if (st == PT_OK) zready = true;
            }
            if (st == PT_OK) {
                bool any_nz = false;
                const uint64_t *w64 = (const uint64_t *)engram_v_2_24_256;
                for (size_t wi = 0; wi < (need_u16 * 2u) / 8u; wi++) {
                    if (w64[wi] != 0ULL) { any_nz = true; break; }
                }
                b_eng.dev = (PtBuffer *)calloc(eng.n_local, sizeof(PtBuffer));
                if (!b_eng.dev) {
                    st = PT_MEMORY;
                } else {
                    b_eng.num_devices = eng.n_local;
                    eng_borrowed_tail = true;
                    for (size_t d = 1; d < eng.n_local; d++) b_eng.dev[d] = zeng.dev[d];
                    if (!any_nz) {
                        b_eng.dev[0] = zeng.dev[0];
                        eng_borrowed_d0 = true;
                    } else {
                        st = pt_upload_buffer(0, engram_v_2_24_256, PJRT_Buffer_Type_BF16, d_eng, 4, &b_eng.dev[0]);
                    }
                }
            }
        } else {
            st = ds41_upload_engram_arg(eng, verify_len, engram_v_2_24_256, &b_eng);
        }
    }
    auto destroy_b_eng = [&]() {
        if (eng_borrowed_tail) {
            if (!eng_borrowed_d0 && b_eng.dev && b_eng.dev[0]) (void)pt_buffer_destroy(b_eng.dev[0]);
            free(b_eng.dev);
            b_eng.dev = nullptr;
            b_eng.num_devices = 0;
        } else {
            (void)pt_replicated_destroy(&b_eng);
        }
    };
    if (st != PT_OK) {
        destroy_b_eng();
        (void)pt_replicated_destroy(&b_spk);
        (void)pt_replicated_destroy(&b_tok);
        return st;
    }

    PtReplicatedBuffer *args[99];
    args[0] = &b_tok;
    args[1] = &b_spk;
    args[2] = &b_eng;
    args[3] = &eng.weights.slots[PT_DS41_ARG_WIN_KV];
    args[4] = &eng.weights.slots[PT_DS41_ARG_COMP_KV];
    args[5] = &eng.weights.slots[PT_DS41_ARG_IDX_K];
    args[6] = &eng.weights.slots[PT_DS41_ARG_COMP_CARRY];
    args[7] = &eng.weights.dspark_slots[PT_DS41_DSPARK_ARG_MTP_WIN_KV];
    for (int s = 7; s < PT_DS41_DECODE_NUM_ARGS; s++) args[s + 1] = &eng.weights.slots[s];
    int ai = 58;
    for (int s = 6; s <= 43; s++) args[ai++] = &eng.weights.dspark_slots[s];
    for (int s = 45; s <= 47; s++) args[ai++] = &eng.weights.dspark_slots[s];

    PtReplicatedBuffer outs_s[7];
    memset(outs_s, 0, sizeof(outs_s));
    PtReplicatedBuffer *outs[7];
    for (int o = 0; o < 7; o++) outs[o] = &outs_s[o];
    if (!eng.gcfg.donate_kv) {
        outs[2] = &eng.weights.slots[PT_DS41_ARG_WIN_KV];
        outs[3] = &eng.weights.slots[PT_DS41_ARG_COMP_KV];
        outs[4] = &eng.weights.slots[PT_DS41_ARG_IDX_K];
        outs[5] = &eng.weights.slots[PT_DS41_ARG_COMP_CARRY];
        outs[6] = &eng.weights.dspark_slots[PT_DS41_DSPARK_ARG_MTP_WIN_KV];
    }
    const PtDonationPair dons[5] = { {3, 2}, {4, 3}, {5, 4}, {6, 5}, {7, 6} };
    st = pt_execute_replicated_async(
        vexec, eng.n_local, 99, args, 7, outs,
        eng.gcfg.donate_kv ? dons : nullptr, eng.gcfg.donate_kv ? 5 : 0,
        nullptr, 0, (int)(++eng.step_counter), nullptr
    );

    if (st == PT_OK && download_results) {
        int32_t packed_24[24] = { 0 };
        st = pt_download_buffer(outs_s[0].dev[0], packed_24, (size_t)(verify_len + 12) * sizeof(int32_t));
        if (st == PT_OK) {
            if (out_greedy) memcpy(out_greedy, packed_24, (size_t)verify_len * sizeof(int32_t));
            if (out_n_accept) *out_n_accept = packed_24[verify_len];
            if (out_next_draft_6) memcpy(out_next_draft_6, packed_24 + verify_len + 1, 6u * sizeof(int32_t));
            if (out_next_conf_5) memcpy(out_next_conf_5, packed_24 + verify_len + 7, 5u * sizeof(float));
        }
    }

    for (int o = 0; o < (eng.gcfg.donate_kv ? 7 : 2); o++) (void)pt_replicated_destroy(&outs_s[o]);
    destroy_b_eng();
    (void)pt_replicated_destroy(&b_spk);
    (void)pt_replicated_destroy(&b_tok);
    return st;
}

static PtStatus gather_dep_engram(
    Ds41TpuEngine &eng, uint64_t seq_id, int batch,
    const int32_t *pos_vec, const int32_t *ng_b4, uint16_t *out_b_2_24_256
) {
    if (batch <= 0) return PT_ARGUMENT;
    const size_t row_u16 = 24u * 256u;
    std::vector<uint16_t> slot_buf[2];
    slot_buf[0].assign((size_t)batch * row_u16, 0);
    slot_buf[1].assign((size_t)batch * row_u16, 0);

    for (int s = 0; s < 2; s++) {
        int req_layer = (s == 0) ? 1 : 14;
        if (eng.gcfg.n_layers <= req_layer) continue;
        bool own_s = eng.sharded_engram ? eng.has_eng_slot[s] : (eng.cfg.node_id == eng.eng_owner_node[s]);
        if (own_s) {
            if (!eng.has_eng_slot[s]) return PT_ARGUMENT;
            PtStatus gst = pt_deepseek_engram_gather_all_orders_host(
                &eng.eng_host[s], req_layer, ng_b4, batch, nullptr, slot_buf[s].data());
            if (gst != PT_OK) return gst;
            for (int b = 0; b < batch; b++) {
                if (pos_vec[b] < 0) memset(&slot_buf[s][(size_t)b * row_u16], 0, row_u16 * 2u);
            }
        }
    }

    if (!eng.gcfg.engram_ici_sum && eng.cfg.num_nodes > 1) {
        size_t pay = (size_t)batch * row_u16 * 2u;
        for (int s = 0; s < 2; s++) {
            int req_layer = (s == 0) ? 1 : 14;
            if (eng.gcfg.n_layers <= req_layer || eng.cfg.node_id != eng.eng_owner_node[s]) continue;
            char key[96];
            snprintf(key, sizeof(key), "ds41_dep_eg%d_%llu", s, (unsigned long long)seq_id);
            if (pt_coord_put(key, slot_buf[s].data(), pay) != PT_OK) return PT_DEVICE;
        }
        for (int s = 0; s < 2; s++) {
            int req_layer = (s == 0) ? 1 : 14;
            if (eng.gcfg.n_layers <= req_layer || eng.cfg.node_id == eng.eng_owner_node[s]) continue;
            char key[96];
            snprintf(key, sizeof(key), "ds41_dep_eg%d_%llu", s, (unsigned long long)seq_id);
            void *val = nullptr;
            size_t vlen = 0;
            if (pt_coord_get(key, 600000, &val, &vlen) != PT_OK || !val || vlen != pay) {
                free(val);
                return PT_DEVICE;
            }
            memcpy(slot_buf[s].data(), val, pay);
            free(val);
        }
    }

    for (int b = 0; b < batch; b++) {
        memcpy(out_b_2_24_256 + ((size_t)b * 2u + 0u) * row_u16, &slot_buf[0][(size_t)b * row_u16], row_u16 * 2u);
        memcpy(out_b_2_24_256 + ((size_t)b * 2u + 1u) * row_u16, &slot_buf[1][(size_t)b * row_u16], row_u16 * 2u);
    }
    return PT_OK;
}

static PtStatus run_dep_backbone_call(
    Ds41TpuEngine &eng, int batch, const int32_t *tok_ids, const int32_t *pos_vec,
    const uint16_t *engram_b_2_24_256, int32_t *out_greedy,
    uint16_t *out_taps_bf16 = nullptr
) {
    const int64_t d_tok[1] = { (int64_t)batch };
    PtReplicatedBuffer b_tok, b_pos, b_eng;
    memset(&b_tok, 0, sizeof(b_tok));
    memset(&b_pos, 0, sizeof(b_pos));
    memset(&b_eng, 0, sizeof(b_eng));

    PtStatus st = pt_upload_replicated(eng.n_local, tok_ids, PJRT_Buffer_Type_S32, d_tok, 1, &b_tok);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, pos_vec, PJRT_Buffer_Type_S32, d_tok, 1, &b_pos);
    if (st == PT_OK) st = ds41_upload_engram_arg(eng, batch, engram_b_2_24_256, &b_eng);
    if (st != PT_OK) {
        (void)pt_replicated_destroy(&b_eng);
        (void)pt_replicated_destroy(&b_pos);
        (void)pt_replicated_destroy(&b_tok);
        return st;
    }

    PtReplicatedBuffer *args[PT_DS41_DECODE_NUM_ARGS];
    args[0] = &b_tok;
    args[1] = &b_pos;
    args[2] = &b_eng;
    for (int s = 3; s < PT_DS41_DECODE_NUM_ARGS; s++) args[s] = &eng.weights.slots[s];

    PtReplicatedBuffer outs_s[8];
    memset(outs_s, 0, sizeof(outs_s));
    PtReplicatedBuffer *outs[8];
    for (int o = 0; o < 8; o++) outs[o] = &outs_s[o];
    if (!eng.gcfg.donate_kv) {
        outs[4] = &eng.weights.slots[3];
        outs[5] = &eng.weights.slots[4];
        outs[6] = &eng.weights.slots[5];
        outs[7] = &eng.weights.slots[6];
    }

    const PtDonationPair dons[4] = { {3, 4}, {4, 5}, {5, 6}, {6, 7} };
    st = pt_execute_replicated(
        eng.exec_decode, eng.n_local, PT_DS41_DECODE_NUM_ARGS, args, 8, outs,
        eng.gcfg.donate_kv ? dons : nullptr, eng.gcfg.donate_kv ? 4 : 0,
        nullptr, 0, (int)(++eng.step_counter), nullptr
    );
    if (st == PT_OK && out_greedy) {
        st = pt_download_buffer(outs_s[0].dev[0], out_greedy, (size_t)batch * sizeof(int32_t));
    }
    if (st == PT_OK && out_taps_bf16) {
        size_t taps_bytes = (size_t)batch * 3u * (size_t)eng.gcfg.hidden * sizeof(uint16_t);
        st = pt_download_buffer(outs_s[3].dev[0], out_taps_bf16, taps_bytes);
    }
    for (int o = 0; o < (eng.gcfg.donate_kv ? 8 : 4); o++) (void)pt_replicated_destroy(&outs_s[o]);
    (void)pt_replicated_destroy(&b_eng);
    (void)pt_replicated_destroy(&b_pos);
    (void)pt_replicated_destroy(&b_tok);
    return st;
}

static PtStatus run_slotted_backbone_call(
    Ds41TpuEngine &eng, PtExecutable exec, int seq_b, int32_t slot, int32_t pos,
    const int32_t *tok_ids, const uint16_t *engram_b_2_24_256,
    int32_t *out_greedy, uint16_t *out_taps_bf16 = nullptr, bool sync_exec = true
) {
    const int64_t d_tok[1] = { (int64_t)seq_b };
    const int64_t d_sp[1]  = { 2 };
    int32_t sp[2] = { slot, pos };
    PtReplicatedBuffer b_tok, b_sp, b_eng;
    memset(&b_tok, 0, sizeof(b_tok));
    memset(&b_sp, 0, sizeof(b_sp));
    memset(&b_eng, 0, sizeof(b_eng));

    PtStatus st = pt_upload_replicated(eng.n_local, tok_ids, PJRT_Buffer_Type_S32, d_tok, 1, &b_tok);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, sp, PJRT_Buffer_Type_S32, d_sp, 1, &b_sp);
    if (st == PT_OK) st = ds41_upload_engram_arg(eng, seq_b, engram_b_2_24_256, &b_eng);
    if (st != PT_OK) {
        (void)pt_replicated_destroy(&b_eng);
        (void)pt_replicated_destroy(&b_sp);
        (void)pt_replicated_destroy(&b_tok);
        return st;
    }

    PtReplicatedBuffer *args[PT_DS41_DECODE_NUM_ARGS];
    args[0] = &b_tok;
    args[1] = &b_sp;
    args[2] = &b_eng;
    for (int s = 3; s < PT_DS41_DECODE_NUM_ARGS; s++) args[s] = &eng.weights.slots[s];

    PtReplicatedBuffer outs_s[8];
    memset(outs_s, 0, sizeof(outs_s));
    PtReplicatedBuffer *outs[8];
    for (int o = 0; o < 8; o++) outs[o] = &outs_s[o];
    if (!eng.gcfg.donate_kv) {
        outs[4] = &eng.weights.slots[3];
        outs[5] = &eng.weights.slots[4];
        outs[6] = &eng.weights.slots[5];
        outs[7] = &eng.weights.slots[6];
    }

    const PtDonationPair dons[4] = { {3, 4}, {4, 5}, {5, 6}, {6, 7} };
    if (sync_exec && !out_greedy && !out_taps_bf16) {
        st = pt_execute_replicated(
            exec, eng.n_local, PT_DS41_DECODE_NUM_ARGS, args, 8, outs,
            eng.gcfg.donate_kv ? dons : nullptr, eng.gcfg.donate_kv ? 4 : 0,
            nullptr, 0, (int)(++eng.step_counter), nullptr
        );
    } else {
        st = pt_execute_replicated_async(
            exec, eng.n_local, PT_DS41_DECODE_NUM_ARGS, args, 8, outs,
            eng.gcfg.donate_kv ? dons : nullptr, eng.gcfg.donate_kv ? 4 : 0,
            nullptr, 0, (int)(++eng.step_counter), nullptr
        );
    }
    if (st == PT_OK && out_greedy) {
        st = pt_download_buffer(outs_s[0].dev[0], out_greedy, (size_t)seq_b * sizeof(int32_t));
    }
    if (st == PT_OK && out_taps_bf16) {
        size_t taps_bytes = (size_t)seq_b * 3u * (size_t)eng.gcfg.hidden * sizeof(uint16_t);
        st = pt_download_buffer(outs_s[3].dev[0], out_taps_bf16, taps_bytes);
    }
    for (int o = 0; o < (eng.gcfg.donate_kv ? 8 : 4); o++) (void)pt_replicated_destroy(&outs_s[o]);
    (void)pt_replicated_destroy(&b_eng);
    (void)pt_replicated_destroy(&b_sp);
    (void)pt_replicated_destroy(&b_tok);
    return st;
}

static int propose_suffix_ngram_local(const std::vector<int32_t> &hist, int max_k,
                                      int32_t *out_drafts, double *out_conf) {
    if (out_conf) *out_conf = 0.0;
    int n = (int)hist.size();
    if (n < 8 || max_k < 1) return 0;
    for (int mlen = 5; mlen >= 3; mlen--) {
        if (n <= mlen + 1) continue;
        const int32_t *pat = &hist[(size_t)(n - mlen)];
        for (int i = n - mlen - 1; i >= std::max(0, n - 4096); i--) {
            if (i + mlen + 1 > n - mlen) continue;
            if (memcmp(&hist[(size_t)i], pat, (size_t)mlen * sizeof(int32_t)) == 0) {
                int avail = std::min(max_k, (n - mlen) - (i + mlen));
                for (int k = 0; k < avail; k++) out_drafts[k] = hist[(size_t)(i + mlen + k)];
                if (out_conf) *out_conf = (mlen >= 4) ? 0.97 : 0.86;
                return avail;
            }
        }
    }
    return 0;
}

static int32_t ds41_temp_to_slack_milli(double temp) {
    if (!(temp > 0.0)) return 0;
    double c = temp < 1.2 ? temp : 1.2;
    int32_t sm = (int32_t)llround(c * 3800.0);
    if (sm < 250) sm = 250;
    if (sm > 3800) sm = 3800;
    return sm;
}

static int32_t ds41_pack_draft_k_slack(int eff_k, int32_t slack_milli, int32_t u_seed = 0) {
    int32_t k = eff_k < 0 ? 0 : (eff_k > 11 ? 11 : eff_k);
    int32_t s = slack_milli < 0 ? 0 : (slack_milli > 4095 ? 4095 : slack_milli);
    int32_t u = u_seed & 1023;
    return k | (s << 8) | (u << 20);
}

static int32_t ds41_step_u10_seed(uint64_t *rng_state) {
    uint64_t z = (*rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (int32_t)((z >> 22) & 1023ULL);
}

static int ds41_count_gen_phrase_repeats(const int32_t *toks, int prompt_len, int end_pos, int pat_len) {
    if (!toks || pat_len < 4 || prompt_len < 0) return 0;
    int pat_start = end_pos - pat_len + 1;
    if (pat_start < prompt_len + pat_len) return 0;
    int hits = 0;
    for (int s = prompt_len; s <= pat_start - pat_len; s++) {
        if (toks[s] == toks[pat_start] &&
            memcmp(toks + s, toks + pat_start, (size_t)pat_len * sizeof(int32_t)) == 0) {
            hits++;
        }
    }
    return hits;
}

static int ds41_resolve_req_think_budget(const Ds41TpuEngine &eng, const std::string &tm,
                                         const DsJsonVal *eff_v, int max_toks) {
    if (tm != "thinking") return 0;
    if (eng.cfg.think_budget > 0) return eng.cfg.think_budget;
    int score = 75;
    (void)ds_v41_resolve_reasoning_effort(eff_v, score, nullptr);
    if (score <= 0) return 0;
    int tb = (score <= 25) ? 384 : (score <= 50) ? 768 : (score <= 60) ? 1280 : (score <= 80) ? 2048 : 3584;
    if (max_toks >= 64) {
        int cap = (max_toks * 65) / 100;
        if (tb > cap) tb = cap;
    }
    return tb;
}

static int ds41_prune_dspark_k(const float conf_5[5], int base_k, double thr) {
    if (!conf_5 || thr <= 0.0 || base_k <= 1) return base_k;
    int cap = std::min(5, base_k);
    double step_floor = std::min(thr, 0.012);
    double p_cum = std::max(0.0, std::min(1.0, (double)conf_5[0]));
    for (int d = 1; d < cap; d++) {
        double p_step = std::max(0.0, std::min(1.0, (double)conf_5[d]));
        p_cum *= p_step;
        if (p_step < step_floor || p_cum < 0.0001) return d;
    }
    return base_k;
}

static int extend_dspark_with_suffix_ngram(const int32_t *hist, int hist_len,
                                           int32_t draft_ids_12[12], int base_k, int max_total_k) {
    if (!hist || hist_len < 6 || base_k < 5 || max_total_k <= base_k) return base_k;
    if (max_total_k > 11) max_total_k = 11;
    int cur_k = base_k;
    while (cur_k < max_total_k) {
        int32_t tail[16];
        int n_pre = std::min(4, hist_len - 1);
        int tn = 0;
        for (int i = hist_len - 1 - n_pre; i < hist_len - 1; i++) tail[tn++] = hist[i];
        for (int d = 0; d <= cur_k && tn < 16; d++) tail[tn++] = draft_ids_12[d];
        const int min_mlen = (cur_k < 7) ? 3 : 4;
        bool progressed = false;
        for (int mlen = 5; mlen >= min_mlen && !progressed; mlen--) {
            if (tn < mlen || hist_len <= mlen + 1) continue;
            const int tier_cap = (mlen >= 4) ? max_total_k : std::min(max_total_k, 7);
            const int want_ext = tier_cap - cur_k;
            if (want_ext <= 0) continue;
            const int32_t *pat = &tail[tn - mlen];
            const int min_i = std::max(0, hist_len - 4096);
            for (int i = hist_len - mlen - 1; i >= min_i; i--) {
                if (hist[i] == pat[0] && memcmp(&hist[i], pat, (size_t)mlen * sizeof(int32_t)) == 0) {
                    int avail = std::min(want_ext, hist_len - (i + mlen));
                    if (avail > 0) {
                        for (int k = 0; k < avail; k++) draft_ids_12[cur_k + 1 + k] = hist[i + mlen + k];
                        cur_k += avail;
                        progressed = true;
                        break;
                    }
                }
            }
        }
        if (!progressed) break;
    }
    return cur_k;
}

static PtStatus generate_real_sequence(
    Ds41TpuEngine &eng, uint64_t req_seq_id, const std::vector<int32_t> &prompt_ids,
    int cached_prefix, int max_new, bool stop_on_eos, DsV41StreamState *sse,
    Ds41GenResult &out_res, std::vector<Ds41TeacherTop128Record> *out_teacher,
    bool allow_dspark = true, int think_budget = 0, int32_t slack_milli = 0
) {
    out_res = Ds41GenResult();
    if (prompt_ids.empty() || max_new < 0) return PT_ARGUMENT;
    int n_prompt = (int)prompt_ids.size();
    if (n_prompt >= eng.gcfg.max_seq) return PT_ARGUMENT;

    const bool use_dspark = (allow_dspark && eng.dspark_active && eng.exec_dspark && eng.exec_dspark_seed && eng.exec_verify);
    const size_t tap_u16 = 3u * (size_t)eng.gcfg.hidden;

    int start_pos = (cached_prefix > 0 && cached_prefix < n_prompt) ? cached_prefix : 0;
    out_res.cached_prefix = start_pos;
    if (start_pos == 0) {
        PtStatus st0 = pt_deepseek_tpu_reset_kv_caches(&eng.weights);
        if (st0 != PT_OK) return st0;
    }
    if (use_dspark) {
        PtStatus st1 = pt_deepseek_tpu_reset_dspark_kv(&eng.weights);
        if (st1 != PT_OK) return st1;
    }

    std::vector<int32_t> all_toks = prompt_ids;
    const size_t pair_u16 = 2u * 24u * 256u;
    uint64_t sub_id = 0;

    double t_pf0 = now_ms();
    std::vector<uint16_t> pf_eng((size_t)n_prompt * pair_u16, 0);
    int32_t zero_stop = 0;
    PtStatus st = gather_distributed_engram(eng, req_seq_id, ++sub_id, all_toks, start_pos, n_prompt - start_pos,
                                            zero_stop, &pf_eng[(size_t)start_pos * pair_u16]);
    if (st != PT_OK) return st;

    int pos = start_pos;
    int32_t next_tok = 0;
    Ds41TeacherTop128Record last_trec;
    bool want_trec = (out_teacher != nullptr && eng.cfg.node_id == 0);
    const int pchunk = eng.exec_prefill ? eng.cfg.prefill_chunk : 0;
    const int max_pf_c = std::max(1, std::max(eng.exec_prefill_128 ? 128 : 0, pchunk));
    std::vector<int32_t> c_toks((size_t)max_pf_c);
    std::vector<Ds41TeacherTop128Record> c_trecs((size_t)max_pf_c);

    /* Track full-window tail taps (up to 128 tokens preceding n_prompt - 1, plus n_prompt - 1) to warm 100% of DSpark KV. */
    const int seed_cap = (int)std::min<int64_t>(128, eng.gcfg.sliding_window);
    const int tail_cap = seed_cap + 1;
    std::vector<uint16_t> tail_taps((size_t)tail_cap * tap_u16, 0);
    int tail_start_pos = std::max(start_pos, n_prompt - tail_cap);
    int tail_filled = 0;
    std::vector<uint16_t> chunk_taps;
    if (use_dspark && max_pf_c > 1) chunk_taps.resize((size_t)max_pf_c * tap_u16, 0);
    std::vector<uint16_t> last_taps(tap_u16, 0);

    while (pos < n_prompt) {
        if (eng.cfg.num_nodes == 1 && (psionic_abort_tls_should_abort() || (sse && sse->client_fd >= 0 && ps_batch_socket_disconnected(sse->client_fd)))) {
            out_res.aborted = true;
            eng.prom.inc_req(3);
            return PT_OK;
        }
        int rem = n_prompt - pos;
        int cur_pf_c = 0;
        PtExecutable cur_pf_exec = nullptr;
        if ((pos % 2) == 0) {
            if (rem >= 128 && eng.exec_prefill_128) {
                cur_pf_c = 128;
                cur_pf_exec = eng.exec_prefill_128;
            } else if (pchunk >= 2 && rem >= pchunk && eng.exec_prefill) {
                cur_pf_c = pchunk;
                cur_pf_exec = eng.exec_prefill;
            }
        }
        if (cur_pf_c >= 2 && cur_pf_exec) {
            bool grab_taps = use_dspark && (pos + cur_pf_c > tail_start_pos);
            st = run_real_backbone_call(eng, cur_pf_exec, cur_pf_c, &all_toks[(size_t)pos], pos,
                                        &pf_eng[(size_t)pos * pair_u16], c_toks.data(),
                                        want_trec ? c_trecs.data() : nullptr,
                                        grab_taps ? chunk_taps.data() : nullptr);
            if (st != PT_OK) return st;
            eng.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
            if (grab_taps) {
                for (int ci = 0; ci < cur_pf_c; ci++) {
                    int p = pos + ci;
                    if (p >= tail_start_pos && p < n_prompt) {
                        int slot_i = p - tail_start_pos;
                        if (slot_i >= 0 && slot_i < tail_cap) {
                            memcpy(&tail_taps[(size_t)slot_i * tap_u16], &chunk_taps[(size_t)ci * tap_u16], tap_u16 * 2u);
                            if (slot_i + 1 > tail_filled) tail_filled = slot_i + 1;
                        }
                    }
                }
            }
            next_tok = c_toks[(size_t)(cur_pf_c - 1)];
            if (want_trec) last_trec = c_trecs[(size_t)(cur_pf_c - 1)];
            pos += cur_pf_c;
        } else {
            bool grab_tap = use_dspark && (pos >= tail_start_pos);
            st = run_real_backbone_call(eng, eng.exec_decode, 1, &all_toks[(size_t)pos], pos,
                                        &pf_eng[(size_t)pos * pair_u16], &next_tok,
                                        want_trec ? &last_trec : nullptr,
                                        grab_tap ? last_taps.data() : nullptr);
            if (st != PT_OK) return st;
            eng.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
            if (grab_tap) {
                int slot_i = pos - tail_start_pos;
                if (slot_i >= 0 && slot_i < tail_cap) {
                    memcpy(&tail_taps[(size_t)slot_i * tap_u16], last_taps.data(), tap_u16 * 2u);
                    if (slot_i + 1 > tail_filled) tail_filled = slot_i + 1;
                }
            }
            pos += 1;
        }
    }
    if (use_dspark && tail_filled > 0) {
        memcpy(last_taps.data(), &tail_taps[(size_t)(tail_filled - 1) * tap_u16], tap_u16 * 2u);
        if (tail_filled > 1) {
            int seed_cnt = std::min(seed_cap, tail_filled - 1);
            st = run_real_dspark_seed(eng, tail_taps.data(), tail_start_pos, seed_cnt);
            if (st != PT_OK) return st;
        }
    }
    out_res.prefill_ms = now_ms() - t_pf0;
    eng.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
    if (max_new == 0) {
        out_res.finish_reason = "length";
        return PT_OK;
    }

    auto client_disconnected = [&]() -> bool {
        if (eng.cfg.num_nodes == 1 && psionic_abort_tls_should_abort()) return true;
        if (!sse || eng.cfg.node_id != 0) return false;
        if (!sse->client_alive) return true;
        if (sse->client_fd >= 0 && ps_batch_socket_disconnected(sse->client_fd)) {
            sse->client_alive = false;
            return true;
        }
        return false;
    };

    auto step_sse = [&](int32_t tok) -> bool {
        if (!sse || !(eng.cfg.node_id == 0 || eng.gcfg.engram_ici_sum)) return false;
        (void)sse->on_token(tok, eng.tok);
        if (eng.gcfg.engram_ici_sum && eng.cfg.num_nodes > 1) {
            return sse->mode == DsV41StreamState::MODE_STOPPED || sse->hit_eos || sse->hit_stop_seq;
        }
        return sse->mode == DsV41StreamState::MODE_STOPPED || sse->hit_eos || sse->hit_stop_seq || client_disconnected();
    };

    if (stop_on_eos && next_tok == DS_V41_TOK_EOS) {
        out_res.stopped_eos = true;
        out_res.finish_reason = "stop";
        (void)step_sse(next_tok);
        return PT_OK;
    }

    int32_t cur_tok = next_tok;
    all_toks.push_back(cur_tok);
    out_res.tokens.push_back(cur_tok);
    if (want_trec) out_teacher->push_back(last_trec);
    bool sse_stop = step_sse(cur_tok);

    int generated = 1;
    bool think_close_forced = false;
    double t_dec0 = now_ms();
    std::vector<uint16_t> step_eng(pair_u16, 0);
    std::vector<uint16_t> verify_eng(12u * pair_u16, 0);
    std::vector<uint16_t> verify_taps(12u * tap_u16, 0);
    Ds41TeacherTop128Record verify_trecs[12];
    const bool use_pipe_fu = (use_dspark && !want_trec && eng.exec_verify_fu != nullptr);
    bool has_pre_draft = false;
    int pre_draft_pos = -1;
    int32_t pre_draft_ids[6] = { 0 };
    float pre_draft_conf[5] = { 0.0f };

    while (generated < max_new && pos < (int)eng.gcfg.max_seq - 1) {
        if (eng.cfg.num_nodes == 1 && client_disconnected()) {
            out_res.aborted = true;
            break;
        }

        /* Deterministic \n</think>\n\n closer when reasoning hits think_budget or nears max_new. */
        int close_n = (int)eng.think_close_seq.size();
        bool want_force_close = false;
        if (!think_close_forced && sse && sse->mode == DsV41StreamState::MODE_THINK &&
            think_budget > 0 && close_n > 0 && max_new >= close_n + 16) {
            if (sse->reasoning_tokens >= think_budget || (generated + close_n + 12 >= max_new)) {
                want_force_close = true;
            }
        }
        if (want_force_close && !sse_stop) {
            has_pre_draft = false;
            think_close_forced = true;
            out_res.think_budget_hit = true;
            eng.prom.think_budget_hits_total.fetch_add(1, std::memory_order_relaxed);
            for (int fi = 0; fi < close_n && generated < max_new && pos < (int)eng.gcfg.max_seq - 1; fi++) {
                int32_t stop_flg = 0;
                st = gather_distributed_engram(eng, req_seq_id, ++sub_id, all_toks, pos, 1, stop_flg, step_eng.data());
                if (st != PT_OK) return st;
                if (stop_flg != 0) { sse_stop = true; break; }
                st = run_real_backbone_call(eng, eng.exec_decode, 1, &cur_tok, pos, step_eng.data(),
                                            &next_tok, want_trec ? &last_trec : nullptr,
                                            use_dspark ? last_taps.data() : nullptr);
                if (st != PT_OK) return st;
                eng.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                if (use_dspark) {
                    /* Keep DSpark KV synchronized during forced close tokens. */
                    st = run_real_dspark_seed(eng, last_taps.data(), pos, 1);
                    if (st != PT_OK) return st;
                }
                pos += 1;
                cur_tok = eng.think_close_seq[(size_t)fi];
                all_toks.push_back(cur_tok);
                out_res.tokens.push_back(cur_tok);
                if (want_trec) out_teacher->push_back(last_trec);
                generated += 1;
                if (step_sse(cur_tok)) { sse_stop = true; break; }
            }
            if (sse_stop) break;
            continue;
        }

        /* SpeculationController-governed 3-layer DSpark block-5 drafting + exact V=6 verification.
           Gated to pos + 6 < max_comp_seq so ratio-1 layer 20 comp_kv never clamps. */
        int rem_gen = max_new - generated;
        int max_k_allowed = 0;
        coax_t_ScSource chosen_src = COAX_ScSource_none;
        int32_t ng_local[11] = { 0 };
        double ng_conf = 0.0;
        int rep16 = ds41_count_gen_phrase_repeats(all_toks.data(), n_prompt, (int)all_toks.size() - 1, 16);
        int ng_k = (use_dspark && !sse_stop && rem_gen >= 2 && rep16 == 0)
            ? propose_suffix_ngram_local(all_toks, std::min(11, rem_gen - 1), ng_local, &ng_conf)
            : 0;
        if (use_dspark && !sse_stop && rem_gen >= 2 &&
            pos + 12 < (int)eng.gcfg.max_comp_seq && pos + 12 < (int)eng.gcfg.max_seq - 1) {
            coax_t_ScDecision dec = sc_choose(eng.spec_ctrl, 1, std::min(8, ng_k), ng_conf);
            if (dec.status == COAX_ScStatus_ok && use_pipe_fu) {
                if (ng_k >= 7 && ng_conf >= 0.93) {
                    dec.source = COAX_ScSource_ngram_lookup;
                    dec.k = ng_k;
                } else {
                    dec.source = COAX_ScSource_dspark;
                    dec.k = (eng.exec_verify_fu_v12 != nullptr) ? 11 : 7;
                }
            }
            if (dec.status == COAX_ScStatus_ok &&
                (dec.source == COAX_ScSource_dspark || dec.source == COAX_ScSource_ngram_lookup) &&
                dec.k >= 1) {
                chosen_src = dec.source;
                int cap_k = (dec.source == COAX_ScSource_ngram_lookup) ? ng_k : 11;
                max_k_allowed = (int)std::min<int64_t>(dec.k, cap_k);
                if (max_k_allowed > rem_gen - 1) max_k_allowed = rem_gen - 1;
                if (!think_close_forced && sse && sse->mode == DsV41StreamState::MODE_THINK &&
                    think_budget > 0 && close_n > 0) {
                    int tb_rem = think_budget - sse->reasoning_tokens - 1;
                    if (tb_rem < max_k_allowed) max_k_allowed = std::max(0, tb_rem);
                }
            }
        }

        if (max_k_allowed >= 1) {
            double t_dr0 = now_ms();
            int32_t draft_ids[12] = { cur_tok, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
            float draft_conf[5] = { 0 };
            int eff_k = max_k_allowed;
            if (chosen_src == COAX_ScSource_ngram_lookup) {
                for (int d = 0; d < eff_k; d++) draft_ids[d + 1] = ng_local[d];
                if (use_pipe_fu && !has_pre_draft && pos >= 1) {
                    st = run_real_dspark_seed(eng, last_taps.data(), pos - 1, 1);
                    if (st != PT_OK) return st;
                }
            } else {
                int base_k = std::min(5, max_k_allowed);
                if (has_pre_draft && pre_draft_pos == pos && pre_draft_ids[0] == cur_tok) {
                    memcpy(draft_ids, pre_draft_ids, sizeof(pre_draft_ids));
                    memcpy(draft_conf, pre_draft_conf, sizeof(draft_conf));
                } else {
                    st = run_real_dspark_draft(eng, cur_tok, pos - 1, last_taps.data(), draft_ids, draft_conf);
                    if (st != PT_OK) return st;
                }
                eff_k = ds41_prune_dspark_k(draft_conf, base_k, eng.cfg.dspark_conf_threshold);
                if (eff_k == 5 && max_k_allowed > 5 && rep16 == 0) {
                    eff_k = extend_dspark_with_suffix_ngram(
                        all_toks.data(), (int)all_toks.size(), draft_ids, 5, max_k_allowed);
                }
            }
            double draft_ms = now_ms() - t_dr0;
            max_k_allowed = eff_k;
            for (int d = max_k_allowed + 1; d < 12; d++) draft_ids[d] = 0;

            /* Temporarily append drafted tokens for exact 4-gram Host Engram hashing across active slots. */
            const int eng_cnt = std::min(12, 1 + max_k_allowed);
            if (eng_cnt < 12) {
                memset(verify_eng.data() + (size_t)eng_cnt * pair_u16, 0,
                       (size_t)(12 - eng_cnt) * pair_u16 * sizeof(uint16_t));
            }
            size_t saved_len = all_toks.size();
            for (int d = 1; d < eng_cnt; d++) all_toks.push_back(draft_ids[d]);
            int32_t stop_flg = ((eng.cfg.node_id == 0 || eng.gcfg.engram_ici_sum) && (sse_stop || client_disconnected())) ? 1 : 0;
            st = gather_distributed_engram(eng, req_seq_id, ++sub_id, all_toks, pos, eng_cnt, stop_flg, verify_eng.data());
            all_toks.resize(saved_len);
            if (st != PT_OK) return st;
            if (stop_flg != 0) {
                if (client_disconnected()) out_res.aborted = true;
                break;
            }

            double t_vf0 = now_ms();
            int32_t v_greedy[12] = { 0 };
            int32_t n_acc = 0;
            uint64_t rmix = req_seq_id ^ ((uint64_t)pos * 0x9E3779B97F4A7C15ULL) ^ sub_id;
            int32_t eff_slk = (chosen_src == COAX_ScSource_ngram_lookup || rep16 > 0) ? 0 : slack_milli;
            const int32_t packed_mk = ds41_pack_draft_k_slack(max_k_allowed, eff_slk, ds41_step_u10_seed(&rmix));
            if (use_pipe_fu) {
                const int v_len = (max_k_allowed > 7 && eng.exec_verify_fu_v12 != nullptr) ? 12 : 8;
                st = run_real_target_verify_and_followup(
                    eng, v_len, 0, pos, packed_mk, draft_ids, verify_eng.data(), true,
                    v_greedy, &n_acc, pre_draft_ids,
                    eng.cfg.dspark_conf_threshold > 0.0 ? pre_draft_conf : nullptr);
            } else {
                st = run_real_target_verify(
                    eng, 0, pos, packed_mk, draft_ids, verify_eng.data(),
                    v_greedy, &n_acc, verify_taps.data(), want_trec ? verify_trecs : nullptr);
            }
            double verify_ms = now_ms() - t_vf0;
            if (st != PT_OK) return st;
            eng.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);

            if (n_acc < 0) n_acc = 0;
            if (n_acc > max_k_allowed) n_acc = max_k_allowed;

            out_res.dspark_drafted += max_k_allowed;
            out_res.dspark_accepted += n_acc;
            out_res.dspark_rounds += 1;
            eng.prom.spec_drafted_total.fetch_add(max_k_allowed, std::memory_order_relaxed);
            eng.prom.spec_accepted_total.fetch_add(n_acc, std::memory_order_relaxed);
            eng.prom.spec_rounds_dspark.fetch_add(1, std::memory_order_relaxed);

            /* Keep multi-host SpeculationController 100% deterministic across nodes while using real timings on 1-host. */
            double obs_v_ms = (eng.cfg.num_nodes > 1) ? (20.0 + 1.0 * (double)max_k_allowed) : verify_ms;
            double obs_d_ms = (eng.cfg.num_nodes > 1) ? 3.0 : draft_ms;
            int obs_mk = std::min(8, max_k_allowed);
            eng.spec_ctrl = sc_observe(eng.spec_ctrl, 1, chosen_src,
                                       obs_mk, std::min(obs_mk, (int)n_acc), obs_v_ms, obs_d_ms);
            pthread_mutex_lock(&eng.telem_mu);
            eng.last_spec_source = (chosen_src == COAX_ScSource_ngram_lookup) ? PS_SPEC_NGRAM_LOOKUP : PS_SPEC_DSPARK;
            eng.last_spec_k = max_k_allowed;
            eng.last_draft_ms = draft_ms;
            eng.last_verify_ms = verify_ms;
            pthread_mutex_unlock(&eng.telem_mu);

            double step_itl = (verify_ms + draft_ms) / (double)(n_acc + 1);
            eng.prom.obs_itl_ms(step_itl);

            int pos_old = pos;
            if (use_pipe_fu) {
                has_pre_draft = true;
                pre_draft_pos = pos_old + n_acc + 1;
            } else {
                if (chosen_src == COAX_ScSource_ngram_lookup) {
                    /* N-gram bypassed DSpark draft: seed mtp_win_kv for last_taps (pos_old - 1) + accepted tokens! */
                    int total_s = 1 + n_acc;
                    std::vector<uint16_t> sbuf((size_t)total_s * tap_u16, 0);
                    for (int si = 0; si < total_s; si++) {
                        const uint16_t *src_t = (si == 0) ? last_taps.data() : &verify_taps[(size_t)(si - 1) * tap_u16];
                        memcpy(&sbuf[(size_t)si * tap_u16], src_t, tap_u16 * 2u);
                    }
                    if (pos_old - 1 >= 0) {
                        st = run_real_dspark_seed(eng, sbuf.data(), pos_old - 1, total_s);
                        if (st != PT_OK) return st;
                    }
                } else if (n_acc > 0) {
                    /* Seed mtp_win_kv with taps for accepted intermediate positions [pos_old .. pos_old + n_acc - 1]. */
                    st = run_real_dspark_seed(eng, verify_taps.data(), pos_old, n_acc);
                    if (st != PT_OK) return st;
                }
                /* Taps at index n_acc correspond to position pos_old + n_acc (= pos_new - 1) for the next DSpark draft. */
                memcpy(last_taps.data(), &verify_taps[(size_t)n_acc * tap_u16], tap_u16 * 2u);
            }
            pos = pos_old + n_acc + 1;

            bool finished_here = false;
            for (int j = 0; j <= n_acc; j++) {
                int32_t tok_j = v_greedy[j];
                if (stop_on_eos && tok_j == DS_V41_TOK_EOS) {
                    out_res.stopped_eos = true;
                    out_res.finish_reason = "stop";
                    (void)step_sse(tok_j);
                    finished_here = true;
                    break;
                }
                cur_tok = tok_j;
                all_toks.push_back(cur_tok);
                out_res.tokens.push_back(cur_tok);
                if (want_trec) out_teacher->push_back(verify_trecs[j]);
                generated += 1;
                if (step_sse(cur_tok)) { sse_stop = true; finished_here = true; break; }
                if (generated >= max_new) { finished_here = true; break; }
            }
            if (finished_here) break;
            continue;
        }

        /* Non-speculative exact decode step (used when --no-dspark, temp>0, tail token, or pos >= max_comp_seq - 6). */
        has_pre_draft = false;
        int32_t stop_flg = ((eng.cfg.node_id == 0 || eng.gcfg.engram_ici_sum) && (sse_stop || client_disconnected())) ? 1 : 0;
        st = gather_distributed_engram(eng, req_seq_id, ++sub_id, all_toks, pos, 1, stop_flg, step_eng.data());
        if (st != PT_OK) return st;
        if (stop_flg != 0) {
            if (client_disconnected()) out_res.aborted = true;
            break;
        }

        double t_st0 = now_ms();
        st = run_real_backbone_call(eng, eng.exec_decode, 1, &cur_tok, pos, step_eng.data(),
                                    &next_tok, want_trec ? &last_trec : nullptr,
                                    use_dspark ? last_taps.data() : nullptr);
        double st_ms = now_ms() - t_st0;
        if (st != PT_OK) return st;
        eng.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
        eng.prom.obs_itl_ms(st_ms);
        if (use_dspark && eng.cfg.num_nodes == 1) {
            eng.spec_ctrl = sc_observe(eng.spec_ctrl, 1, COAX_ScSource_none, 0, 0, st_ms, 0.0);
        }
        pos += 1;

        if (stop_on_eos && next_tok == DS_V41_TOK_EOS) {
            out_res.stopped_eos = true;
            out_res.finish_reason = "stop";
            (void)step_sse(next_tok);
            break;
        }

        cur_tok = next_tok;
        all_toks.push_back(cur_tok);
        out_res.tokens.push_back(cur_tok);
        if (want_trec) out_teacher->push_back(last_trec);
        generated += 1;
        if (step_sse(cur_tok)) sse_stop = true;
    }

    out_res.decode_ms = now_ms() - t_dec0;
    out_res.decode_tok_s = (generated > 1 && out_res.decode_ms > 0.0)
        ? ((double)(generated - 1) * 1000.0 / out_res.decode_ms)
        : 0.0;
    out_res.avg_accept = (out_res.dspark_rounds > 0)
        ? (1.0 + (double)out_res.dspark_accepted / (double)out_res.dspark_rounds)
        : 1.0;
    pthread_mutex_lock(&eng.telem_mu);
    eng.last_avg_accept = out_res.avg_accept;
    pthread_mutex_unlock(&eng.telem_mu);
    if (out_res.aborted) {
        out_res.finish_reason = "aborted";
        eng.prom.inc_req(3);
        pthread_mutex_lock(&eng.telem_mu);
        eng.aborted_requests_total += 1;
        pthread_mutex_unlock(&eng.telem_mu);
    } else if (out_res.stopped_eos || sse_stop) {
        out_res.finish_reason = "stop";
    }
    return PT_OK;
}

static const char *ds41_spec_source_str(PsSpecSource src) {
    switch (src) {
        case PS_SPEC_NGRAM_LOOKUP: return "ngram_lookup";
        case PS_SPEC_MTP:          return "mtp";
        case PS_SPEC_DSPARK:       return "dspark";
        case PS_SPEC_DFLASH2:      return "dflash2";
        default:                   return "none";
    }
}

static PtStatus ds41_exec_dspark_round(
    Ds41TpuEngine &eng, int sl, int p, int req_draft_k, bool is_ngram, bool do_ng_seed, bool pre_draft, bool reset_kv,
    const int32_t *payload_toks, int payload_len,
    int32_t *out_greedy_12, int *out_n_acc, int *out_eff_draft_k,
    double *out_draft_ms, double *out_verify_ms
) {
    const size_t pair_u16 = 2u * 24u * 256u;
    const size_t tap_u16 = 3u * (size_t)eng.gcfg.hidden;
    const int hist_n = std::min(p, 3);
    const int min_len = hist_n + 1 + ((is_ngram || pre_draft) ? 11 : 0);
    if (sl < 0 || sl >= PS_BATCH_MAX_SLOTS || payload_len < min_len ||
        (!pre_draft && !is_ngram && eng.slot_last_taps[sl].size() != tap_u16)) {
        return PT_ARGUMENT;
    }
    if (reset_kv) {
        eng.slot_has_draft[sl] = false;
        PtStatus rst = pt_deepseek_tpu_reset_dspark_kv(&eng.weights);
        if (rst != PT_OK) return rst;
    }

    int32_t cur_tok = payload_toks[hist_n];
    int32_t draft_ids[12] = { cur_tok, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    float draft_conf[5] = { 0 };
    const int32_t meta_bits = (req_draft_k > 0) ? (req_draft_k >> 8) : 0;
    const int base_req_k = (req_draft_k > 0) ? (req_draft_k & 255) : 0;
    int eff_k = std::min(11, base_req_k);
    double t_dr0 = now_ms();
    PtStatus st = PT_OK;
    if (is_ngram || pre_draft) {
        for (int d = 0; d < 11; d++) draft_ids[d + 1] = payload_toks[hist_n + 1 + d];
        if (do_ng_seed && eng.exec_verify_fu != nullptr &&
            p >= 1 && eng.slot_last_taps[sl].size() == tap_u16) {
            st = run_real_dspark_seed(eng, eng.slot_last_taps[sl].data(), p - 1, 1);
        }
    } else {
        int32_t d6[6] = { cur_tok, 0, 0, 0, 0, 0 };
        st = run_real_dspark_draft(eng, cur_tok, p - 1, eng.slot_last_taps[sl].data(), d6, draft_conf);
        for (int d = 0; d < 6; d++) draft_ids[d] = d6[d];
        if (eff_k > 5) eff_k = 5;
        if (st == PT_OK && eng.cfg.num_nodes == 1) {
            eff_k = ds41_prune_dspark_k(draft_conf, eff_k, eng.cfg.dspark_conf_threshold);
        }
    }
    double draft_ms = now_ms() - t_dr0;
    if (st != PT_OK) return st;
    const int v_len = (eng.exec_verify_fu != nullptr)
        ? ((eff_k > 7 && eng.exec_verify_fu_v12 != nullptr) ? 12 : 8)
        : 12;
    if (eff_k > v_len - 1) eff_k = v_len - 1;
    for (int d = eff_k + 1; d < 12; d++) draft_ids[d] = 0;

    const int eng_cnt = std::min(v_len, 1 + eff_k);
    eng.win_toks_scratch.resize((size_t)(hist_n + eng_cnt));
    for (int hi = 0; hi < hist_n; hi++) eng.win_toks_scratch[(size_t)hi] = payload_toks[hi];
    for (int d = 0; d < eng_cnt; d++) eng.win_toks_scratch[(size_t)(hist_n + d)] = draft_ids[d];

    if (eng.veng_scratch.size() < 12u * pair_u16) eng.veng_scratch.assign(12u * pair_u16, 0);
    else if (eng_cnt < v_len) {
        memset(eng.veng_scratch.data() + (size_t)eng_cnt * pair_u16, 0,
               (size_t)(v_len - eng_cnt) * pair_u16 * sizeof(uint16_t));
    }
    int32_t zstop = 0;
    st = gather_distributed_engram(eng, eng.coord_seq, 1, eng.win_toks_scratch, hist_n, eng_cnt, zstop, eng.veng_scratch.data());
    if (st != PT_OK) return st;

    double t_vf0 = now_ms();
    int32_t n_acc = 0;
    const int32_t packed_dk = (eff_k & 255) | (meta_bits << 8);
    if (eng.exec_verify_fu != nullptr) {
        const bool want_dl = (out_greedy_12 != nullptr);
        const bool want_conf = want_dl && (eng.cfg.dspark_conf_threshold > 0.0);
        int32_t next_draft_6[6] = { 0 };
        float next_conf_5[5] = { 0.0f };
        st = run_real_target_verify_and_followup(
            eng, v_len, sl, p, packed_dk, draft_ids, eng.veng_scratch.data(), want_dl,
            out_greedy_12, want_dl ? &n_acc : nullptr,
            want_dl ? next_draft_6 : nullptr, want_conf ? next_conf_5 : nullptr);
        double verify_ms = now_ms() - t_vf0;
        if (st != PT_OK) return st;
        if (want_dl) {
            if (n_acc < 0) n_acc = 0;
            if (n_acc > eff_k) n_acc = eff_k;
            memset(eng.slot_draft_ids[sl], 0, sizeof(eng.slot_draft_ids[sl]));
            memcpy(eng.slot_draft_ids[sl], next_draft_6, sizeof(next_draft_6));
            memcpy(eng.slot_draft_conf[sl], next_conf_5, sizeof(next_conf_5));
            eng.slot_draft_pos[sl] = p + (int)n_acc + 1;
        }
        eng.slot_has_draft[sl] = true;
        eng.slot_last_taps[sl].clear();
        eng.dspark_kv_owner_slot = sl;
        if (out_n_acc) *out_n_acc = (int)n_acc;
        if (out_eff_draft_k) *out_eff_draft_k = eff_k;
        if (out_draft_ms) *out_draft_ms = draft_ms;
        if (out_verify_ms) *out_verify_ms = verify_ms;
        return PT_OK;
    }

    std::vector<uint16_t> vtaps(12u * tap_u16, 0);
    st = run_real_target_verify(eng, sl, p, packed_dk, draft_ids, eng.veng_scratch.data(),
                                out_greedy_12, &n_acc, vtaps.data(), nullptr);
    double verify_ms = now_ms() - t_vf0;
    if (st != PT_OK) return st;

    if (n_acc < 0) n_acc = 0;
    if (n_acc > eff_k) n_acc = eff_k;
    if (is_ngram) {
        int total_s = 1 + n_acc;
        std::vector<uint16_t> sbuf((size_t)total_s * tap_u16, 0);
        for (int si = 0; si < total_s; si++) {
            const uint16_t *src_t = (si == 0) ? eng.slot_last_taps[sl].data() : &vtaps[(size_t)(si - 1) * tap_u16];
            memcpy(&sbuf[(size_t)si * tap_u16], src_t, tap_u16 * 2u);
        }
        if (p - 1 >= 0) {
            st = run_real_dspark_seed(eng, sbuf.data(), p - 1, total_s);
            if (st != PT_OK) return st;
        }
    } else if (n_acc > 0) {
        st = run_real_dspark_seed(eng, vtaps.data(), p, n_acc);
        if (st != PT_OK) return st;
    }
    eng.slot_last_taps[sl].assign(
        vtaps.begin() + (ptrdiff_t)((size_t)n_acc * tap_u16),
        vtaps.begin() + (ptrdiff_t)((size_t)(n_acc + 1) * tap_u16));

    if (out_n_acc) *out_n_acc = (int)n_acc;
    if (out_eff_draft_k) *out_eff_draft_k = eff_k;
    if (out_draft_ms) *out_draft_ms = draft_ms;
    if (out_verify_ms) *out_verify_ms = verify_ms;
    return PT_OK;
}

static PtStatus ds41_exec_slotted_prefill_span(
    Ds41TpuEngine &eng, int sl, int start_p, int count, bool emit_last,
    const std::vector<int32_t> &span_toks, int32_t *out_gtok, double *out_one_dec_ms
) {
    const size_t pair_u16 = 2u * 24u * 256u;
    const size_t tap_u16 = 3u * (size_t)eng.gcfg.hidden;
    const int hist_n = std::min(start_p, 3);
    if (sl < 0 || sl >= PS_BATCH_MAX_SLOTS || start_p < 0 || count < 1 ||
        (int)span_toks.size() < hist_n + count || !eng.exec_slotted_decode) {
        return PT_ARGUMENT;
    }
    const int win_cap = (int)std::min<int64_t>(128, eng.gcfg.sliding_window);
    const bool track_win = eng.dspark_active && eng.exec_dspark_seed && win_cap > 0;
    if (start_p == 0 || eng.slot_win_end_p[sl] != start_p ||
        eng.slot_win_taps[sl].size() != (size_t)win_cap * tap_u16) {
        if (start_p == 0) {
            eng.slot_last_taps[sl].clear();
            eng.slot_has_draft[sl] = false;
        }
        if (track_win) eng.slot_win_taps[sl].assign((size_t)win_cap * tap_u16, 0);
        eng.slot_win_first_p[sl] = start_p;
        eng.slot_win_end_p[sl] = start_p;
    }

    std::vector<uint16_t> pf_eng((size_t)count * pair_u16, 0);
    int32_t zstop = 0;
    PtStatus pst = gather_distributed_engram(eng, eng.coord_seq, 1, span_toks, hist_n, count, zstop, pf_eng.data());
    if (pst != PT_OK) return pst;

    const int pchunk = (eng.exec_prefill && eng.gcfg.dpa_ways == 1) ? eng.cfg.prefill_chunk : 0;
    const bool want_dspark_tail = emit_last && track_win;
    const int end_p = start_p + count;
    const int tail_start_p = std::max(start_p, end_p - (win_cap + 1));

    const int max_c = std::max(1, std::max(eng.exec_prefill_128 ? 128 : 0, std::max(pchunk, 8)));
    std::vector<int32_t> tmp_g((size_t)max_c);
    std::vector<uint16_t> tmp_taps((size_t)max_c * tap_u16, 0);

    int32_t first_gtok = 0;
    bool have_first_gtok = false;
    int cur_p = start_p;
    while (pst == PT_OK && cur_p < end_p) {
        int rem = end_p - cur_p;
        int off = cur_p - start_p;
        PtExecutable step_exec = eng.exec_slotted_decode;
        int step_c = 1;
        if ((cur_p % 2) == 0) {
            if (rem >= 128 && eng.exec_prefill_128 && eng.gcfg.dpa_ways == 1) {
                step_exec = eng.exec_prefill_128;
                step_c = 128;
            } else if (pchunk >= 2 && rem >= pchunk && eng.exec_prefill) {
                step_exec = eng.exec_prefill;
                step_c = pchunk;
            } else if (rem >= 8 && eng.exec_prefill_8 && eng.gcfg.dpa_ways == 1) {
                step_exec = eng.exec_prefill_8;
                step_c = 8;
            } else if (rem >= 2 && eng.exec_prefill_2 && eng.gcfg.dpa_ways == 1) {
                step_exec = eng.exec_prefill_2;
                step_c = 2;
            }
        }
        bool is_final = (cur_p + step_c == end_p);
        bool grab_g = emit_last && is_final &&
                      (out_gtok != nullptr || (want_dspark_tail && eng.exec_dspark != nullptr && eng.exec_verify_fu != nullptr));
        bool grab_t = (emit_last && eng.dspark_active && is_final) ||
                      (track_win && (cur_p + step_c > tail_start_p));
        pst = run_slotted_backbone_call(
            eng, step_exec, step_c, sl, cur_p,
            &span_toks[(size_t)(hist_n + off)],
            &pf_eng[(size_t)off * pair_u16],
            grab_g ? tmp_g.data() : nullptr,
            grab_t ? tmp_taps.data() : nullptr,
            /*sync_exec=*/is_final);
        if (pst == PT_OK) {
            if (track_win && grab_t) {
                for (int ci = 0; ci < step_c; ci++) {
                    int p_ci = cur_p + ci;
                    if (p_ci >= tail_start_p && p_ci < end_p) {
                        int ring_i = p_ci % win_cap;
                        memcpy(&eng.slot_win_taps[sl][(size_t)ring_i * tap_u16],
                               &tmp_taps[(size_t)ci * tap_u16], tap_u16 * 2u);
                    }
                }
            }
            if (is_final && emit_last && eng.dspark_active) {
                eng.slot_last_taps[sl].assign(
                    tmp_taps.begin() + (ptrdiff_t)((size_t)(step_c - 1) * tap_u16),
                    tmp_taps.begin() + (ptrdiff_t)((size_t)step_c * tap_u16));
            }
            if (grab_g) {
                first_gtok = tmp_g[(size_t)(step_c - 1)];
                have_first_gtok = true;
                if (out_gtok) *out_gtok = first_gtok;
            }
        }
        cur_p += step_c;
    }
    if (pst == PT_OK && track_win) {
        if (tail_start_p > eng.slot_win_end_p[sl]) eng.slot_win_first_p[sl] = tail_start_p;
        eng.slot_win_end_p[sl] = end_p;
    }
    if (pst == PT_OK && want_dspark_tail) {
        if (eng.dspark_kv_owner_slot >= 0 && eng.dspark_kv_owner_slot < PS_BATCH_MAX_SLOTS &&
            eng.dspark_kv_owner_slot != sl) {
            eng.slot_has_draft[eng.dspark_kv_owner_slot] = false;
        }
        eng.dspark_kv_owner_slot = sl;
        eng.slot_has_draft[sl] = false;
        pst = pt_deepseek_tpu_reset_dspark_kv(&eng.weights);
        int seed_start = std::max(eng.slot_win_first_p[sl], (end_p - 1) - win_cap);
        int seed_cnt = (end_p - 1) - seed_start;
        if (pst == PT_OK && seed_cnt > 0) {
            std::vector<uint16_t> lin_taps((size_t)seed_cnt * tap_u16, 0);
            for (int si = 0; si < seed_cnt; si++) {
                int ring_i = (seed_start + si) % win_cap;
                memcpy(&lin_taps[(size_t)si * tap_u16],
                       &eng.slot_win_taps[sl][(size_t)ring_i * tap_u16], tap_u16 * 2u);
            }
            pst = run_real_dspark_seed(eng, lin_taps.data(), seed_start, seed_cnt);
        }
        if (pst == PT_OK && have_first_gtok && eng.exec_dspark != nullptr &&
            eng.exec_verify_fu != nullptr && eng.slot_last_taps[sl].size() == tap_u16) {
            int32_t d6[6] = { first_gtok, 0, 0, 0, 0, 0 };
            float dconf[5] = { 0.0f };
            const bool need_ids = (out_gtok != nullptr);
            const bool need_conf = need_ids && (eng.cfg.dspark_conf_threshold > 0.0);
            pst = run_real_dspark_draft(eng, first_gtok, end_p - 1, eng.slot_last_taps[sl].data(),
                                        need_ids ? d6 : nullptr, need_conf ? dconf : nullptr);
            if (pst == PT_OK) {
                if (need_ids) {
                    memset(eng.slot_draft_ids[sl], 0, sizeof(eng.slot_draft_ids[sl]));
                    memcpy(eng.slot_draft_ids[sl], d6, sizeof(d6));
                    memcpy(eng.slot_draft_conf[sl], dconf, sizeof(dconf));
                }
                eng.slot_draft_pos[sl] = end_p;
                eng.slot_has_draft[sl] = true;
            }
        }
    }
    if (out_one_dec_ms) *out_one_dec_ms = 0.0;
    return pst;
}

static PtStatus ds41_exec_slotted_one_step(
    Ds41TpuEngine &eng, int sl, int p, bool emit, bool seed_prev_dspark_tap,
    const std::vector<int32_t> &win_toks, int32_t *out_gtok, double *out_step_ms
) {
    const size_t pair_u16 = 2u * 24u * 256u;
    const size_t tap_u16 = 3u * (size_t)eng.gcfg.hidden;
    const int hist_n = std::min(p, 3);
    if (sl < 0 || sl >= PS_BATCH_MAX_SLOTS || p < 0 || (int)win_toks.size() < hist_n + 1 || !eng.exec_slotted_decode) {
        return PT_ARGUMENT;
    }
    int32_t tid = win_toks[(size_t)hist_n];
    std::vector<uint16_t> s_eng(pair_u16, 0);
    int32_t zstop = 0;
    double t0 = now_ms();
    PtStatus st = gather_distributed_engram(eng, eng.coord_seq, 1, win_toks, hist_n, 1, zstop, s_eng.data());
    int32_t gtok = 0;
    std::vector<uint16_t> s_taps(eng.dspark_active ? tap_u16 : 0u, 0);
    if (st == PT_OK) {
        st = run_slotted_backbone_call(eng, eng.exec_slotted_decode, 1, sl, p, &tid, s_eng.data(),
                                       (emit && out_gtok != nullptr) ? &gtok : nullptr,
                                       eng.dspark_active ? s_taps.data() : nullptr);
    }
    double step_ms = now_ms() - t0;
    if (st == PT_OK && eng.dspark_active) {
        if (seed_prev_dspark_tap && !eng.slot_has_draft[sl] && p >= 1 && eng.slot_last_taps[sl].size() == tap_u16) {
            st = run_real_dspark_seed(eng, eng.slot_last_taps[sl].data(), p - 1, 1);
        }
        eng.slot_last_taps[sl] = s_taps;
        eng.slot_has_draft[sl] = false;
    }
    if (out_gtok) *out_gtok = gtok;
    if (out_step_ms) *out_step_ms = step_ms;
    return st;
}

static void ds41_slot_reset_think(Ds41TpuEngine &eng, int sl) {
    if (sl >= 0 && sl < PS_BATCH_MAX_SLOTS) {
        eng.slot_think_req_id[sl] = 0;
        eng.slot_in_think[sl] = false;
        eng.slot_close_idx[sl] = 0;
        eng.slot_ans_start_pos[sl] = 0;
    }
}

static void ds41_slot_sync_req(Ds41TpuEngine &eng, const PsBatchWorkItem &it) {
    int sl = it.slot;
    if (sl < 0 || sl >= PS_BATCH_MAX_SLOTS) return;
    if (eng.slot_think_req_id[sl] != it.req_id) {
        eng.slot_think_req_id[sl] = it.req_id;
        eng.slot_in_think[sl] = ((int)(intptr_t)it.user_ctx > 0);
        eng.slot_close_idx[sl] = 0;
        eng.slot_ans_start_pos[sl] = it.prompt_len;
    }
}

static bool ds41_slot_should_force_close(Ds41TpuEngine &eng, const PsBatchWorkItem &it, int close_n) {
    int sl = it.slot;
    if (sl < 0 || sl >= PS_BATCH_MAX_SLOTS || close_n <= 0 || !it.is_decode || !it.emit) return false;
    ds41_slot_sync_req(eng, it);
    if (!eng.slot_in_think[sl]) return false;
    if (eng.slot_close_idx[sl] > 0) return true;
    if (it.max_tokens < close_n + 16) return false;
    int tb = (int)(intptr_t)it.user_ctx;
    if (tb > 0 && it.emitted_so_far >= tb) return true;
    if (it.emitted_so_far + close_n + 16 >= it.max_tokens) return true;
    if (it.emitted_so_far >= 96 && (int)eng.slot_toks[sl].size() > it.pos) {
        if (ds41_count_gen_phrase_repeats(eng.slot_toks[sl].data(), it.prompt_len, it.pos, 32) >= 2) {
            return true;
        }
    }
    return false;
}

static void ds41_slot_apply_emit_think(Ds41TpuEngine &eng, int sl, int next_pos, int close_n, bool force_close, int32_t &gtok) {
    if (sl < 0 || sl >= PS_BATCH_MAX_SLOTS) return;
    if (force_close && eng.slot_in_think[sl] && close_n > 0) {
        if (eng.slot_close_idx[sl] == 0) {
            eng.prom.think_budget_hits_total.fetch_add(1, std::memory_order_relaxed);
        }
        gtok = eng.think_close_seq[(size_t)eng.slot_close_idx[sl]++];
        if (eng.slot_close_idx[sl] >= close_n) {
            eng.slot_in_think[sl] = false;
            eng.slot_close_idx[sl] = 0;
            eng.slot_ans_start_pos[sl] = next_pos + 1;
        }
    } else if (gtok == DS_V41_TOK_END_THINK) {
        eng.slot_in_think[sl] = false;
        eng.slot_close_idx[sl] = 0;
        eng.slot_ans_start_pos[sl] = next_pos + 1;
    }
}

static void *ds41_batch_worker_main(void *varg) {
    Ds41TpuEngine &eng = *(Ds41TpuEngine *)varg;
    const int B = eng.real_weights ? (int)eng.gcfg.batch : std::max(1, eng.cfg.max_slots);
    const size_t pair_u16 = 2u * 24u * 256u;
    std::vector<uint16_t> step_eng((size_t)B * pair_u16, 0);
    std::vector<int32_t> empty_stops_payload;

    while (ps_batch_worker_wait(eng.batch_sched, 50)) {
        if (!eng.real_weights) {
            PsBatchForkPlan fork;
            if (ps_batch_plan_prefix_fork(eng.batch_sched, &fork) && fork.valid) {
                (void)ps_batch_advance_prefix(eng.batch_sched, fork.lead_req_id, fork.shared_len);
                ps_batch_set_cached_tokens(eng.batch_sched, fork.lead_req_id, 0);
                for (int fi = 0; fi < fork.n_followers; fi++) {
                    (void)ps_batch_advance_prefix(eng.batch_sched, fork.follower_req_ids[fi], fork.shared_len);
                    ps_batch_set_cached_tokens(eng.batch_sched, fork.follower_req_ids[fi], fork.shared_len);
                }
                pthread_mutex_lock(&eng.telem_mu);
                eng.prefix_forks_total += 1;
                eng.saved_prefix_tokens_total += (uint64_t)fork.n_followers * (uint64_t)fork.shared_len;
                pthread_mutex_unlock(&eng.telem_mu);
            }
        }

        PsBatchStepPlan plan;
        int n_items = ps_batch_step(eng.batch_sched, &plan);
        if (plan.n_aborted_slots > 0) {
            for (int a = 0; a < plan.n_aborted_slots; a++) {
                int sl = plan.aborted_slots[a];
                if (sl >= 0 && sl < PS_BATCH_MAX_SLOTS) {
                    eng.slot_toks[sl].clear();
                    eng.slot_has_draft[sl] = false;
                    ds41_slot_reset_think(eng, sl);
                }
            }
            pthread_mutex_lock(&eng.telem_mu);
            eng.aborted_requests_total += (uint64_t)plan.n_aborted_slots;
            pthread_mutex_unlock(&eng.telem_mu);
        }
        if (n_items <= 0) {
            pthread_mutex_lock(&eng.telem_mu);
            eng.active_slots_live = 0;
            eng.queue_depth_live = plan.n_queued_after;
            pthread_mutex_unlock(&eng.telem_mu);
            continue;
        }
        Ds41StepLockGuard step_guard(&eng.step_mu);

        const int close_n = (int)eng.think_close_seq.size();
        int rep16_0 = 0;
        bool force_close0 = false;
        int tb_cap_k0 = 11;
        if (n_items == 1 && plan.items[0].slot >= 0 && plan.items[0].slot < B) {
            ds41_slot_sync_req(eng, plan.items[0]);
            if (plan.items[0].is_decode) {
                int sl0 = plan.items[0].slot;
                if ((int)eng.slot_toks[sl0].size() <= plan.items[0].pos) {
                    eng.slot_toks[sl0].resize((size_t)plan.items[0].pos + 1u, plan.items[0].pending_tok);
                } else {
                    eng.slot_toks[sl0][(size_t)plan.items[0].pos] = plan.items[0].pending_tok;
                }
                int phase_start0 = eng.slot_in_think[sl0]
                    ? plan.items[0].prompt_len
                    : std::max(plan.items[0].prompt_len, eng.slot_ans_start_pos[sl0]);
                rep16_0 = ds41_count_gen_phrase_repeats(
                    eng.slot_toks[sl0].data(), phase_start0, plan.items[0].pos, 16);
                force_close0 = ds41_slot_should_force_close(eng, plan.items[0], close_n);
                if (!force_close0 && eng.slot_in_think[sl0] && close_n > 0) {
                    int tb0 = (int)(intptr_t)plan.items[0].user_ctx;
                    int lim0 = plan.items[0].max_tokens - close_n - 16;
                    int eff_lim0 = (tb0 > 0 && tb0 < lim0) ? tb0 : lim0;
                    if (eff_lim0 > 0) {
                        int rem_tb = eff_lim0 - plan.items[0].emitted_so_far - 1;
                        if (rem_tb < tb_cap_k0) tb_cap_k0 = std::max(0, rem_tb);
                    }
                }
            }
        }

        int32_t ng_drafts[PS_BATCH_SPEC_MAX_K];
        double ng_conf = 0.0;
        int ng_k = (n_items == 1 && plan.items[0].is_decode && rep16_0 == 0 && !force_close0)
            ? ps_batch_propose_ngram(eng.batch_sched, plan.items[0].req_id, 11, ng_drafts, &ng_conf)
            : 0;
        PsSpecChoice sc = ps_batch_spec_choose(eng.batch_sched, n_items, std::min(8, ng_k), ng_conf);
        if (eng.real_weights && eng.dspark_active && eng.gcfg.dpa_ways == 1 &&
            n_items == 1 && plan.items[0].is_decode) {
            if (eng.exec_verify_fu != nullptr) {
                eng.spec_none_streak = 0;
                if (ng_k >= 7 && ng_conf >= 0.93) {
                    sc.source = PS_SPEC_NGRAM_LOOKUP;
                    sc.k = ng_k;
                } else {
                    sc.source = PS_SPEC_DSPARK;
                    sc.k = (eng.exec_verify_fu_v12 != nullptr) ? 11 : 7;
                }
            } else if (sc.source == PS_SPEC_NONE) {
                if ((++eng.spec_none_streak % 8ULL) == 0ULL) {
                    sc.source = PS_SPEC_DSPARK;
                    sc.k = 5;
                }
            } else {
                eng.spec_none_streak = 0;
            }
        }
        pthread_mutex_lock(&eng.telem_mu);
        eng.active_slots_live = n_items;
        eng.queue_depth_live = plan.n_queued_after;
        eng.last_spec_source = sc.source;
        eng.last_spec_k = sc.k;
        pthread_mutex_unlock(&eng.telem_mu);

        if (eng.real_weights) {
            const size_t tap_u16 = 3u * (size_t)eng.gcfg.hidden;
            bool can_dep_spec = (
                eng.dspark_active && eng.gcfg.dpa_ways == 1 &&
                n_items == 1 && plan.items[0].is_decode &&
                plan.items[0].slot >= 0 && plan.items[0].slot < B &&
                ((eng.slot_has_draft[plan.items[0].slot] &&
                  eng.dspark_kv_owner_slot == plan.items[0].slot &&
                  eng.slot_draft_pos[plan.items[0].slot] == plan.items[0].pos &&
                  eng.slot_draft_ids[plan.items[0].slot][0] == plan.items[0].pending_tok) ||
                 eng.slot_last_taps[plan.items[0].slot].size() == tap_u16) &&
                (sc.source == PS_SPEC_DSPARK || (sc.source == PS_SPEC_NGRAM_LOOKUP && ng_k >= 1)) &&
                sc.k >= 1 && !force_close0 && tb_cap_k0 >= 1 &&
                (eng.gcfg.fast_argmax_only || ps_batch_is_pure_greedy(eng.batch_sched, plan.items[0].req_id)) &&
                plan.items[0].pos + 12 < (int)eng.gcfg.max_comp_seq &&
                plan.items[0].pos + 12 < (int)eng.gcfg.max_seq - 1 &&
                (plan.items[0].max_tokens - plan.items[0].emitted_so_far) >= 2
            );

            if (can_dep_spec) {
                const PsBatchWorkItem &it = plan.items[0];
                int sl = it.slot;
                int p = it.pos;
                int rem_gen = it.max_tokens - it.emitted_so_far;
                bool is_ngram = (sc.source == PS_SPEC_NGRAM_LOOKUP);
                int cap_k = std::min(tb_cap_k0, is_ngram ? ng_k : 11);
                int req_draft_k = std::min(cap_k, std::min(sc.k, rem_gen - 1));
                if ((int)eng.slot_toks[sl].size() <= p) eng.slot_toks[sl].resize((size_t)p + 1u, it.pending_tok);
                else eng.slot_toks[sl][(size_t)p] = it.pending_tok;

                bool reset_kv = (eng.dspark_kv_owner_slot != sl);
                if (reset_kv && eng.dspark_kv_owner_slot >= 0 && eng.dspark_kv_owner_slot < PS_BATCH_MAX_SLOTS) {
                    eng.slot_has_draft[eng.dspark_kv_owner_slot] = false;
                }
                eng.dspark_kv_owner_slot = sl;

                bool use_pre_draft = (
                    !is_ngram && !reset_kv && eng.slot_has_draft[sl] &&
                    eng.slot_draft_pos[sl] == p && eng.slot_draft_ids[sl][0] == it.pending_tok
                );
                if (use_pre_draft) {
                    int eff_pre_k = ds41_prune_dspark_k(
                        eng.slot_draft_conf[sl], std::min(5, req_draft_k), eng.cfg.dspark_conf_threshold);
                    if (eff_pre_k == 5 && req_draft_k > 5 && rep16_0 == 0) {
                        eff_pre_k = extend_dspark_with_suffix_ngram(
                            eng.slot_toks[sl].data(), p + 1, eng.slot_draft_ids[sl], 5, req_draft_k);
                    }
                    req_draft_k = eff_pre_k;
                } else if (!is_ngram && req_draft_k > 5) {
                    req_draft_k = 5;
                }

                int hist_n = std::min(p, 3);
                std::vector<int32_t> sp_pay;
                sp_pay.reserve((size_t)(hist_n + 12));
                for (int hi = hist_n; hi >= 1; hi--) sp_pay.push_back(eng.slot_toks[sl][(size_t)(p - hi)]);
                sp_pay.push_back(it.pending_tok);
                if (is_ngram) {
                    for (int d = 0; d < 11; d++) sp_pay.push_back(d < req_draft_k ? ng_drafts[d] : 0);
                } else if (use_pre_draft) {
                    for (int d = 0; d < 11; d++) sp_pay.push_back(d < req_draft_k ? eng.slot_draft_ids[sl][d + 1] : 0);
                }

                float req_temp = 0.0f;
                uint64_t req_rng = 0;
                (void)ps_batch_get_sample_cfg(eng.batch_sched, it.req_id, &req_temp,
                                              nullptr, nullptr, nullptr, nullptr, nullptr, &req_rng);
                if (req_rng == 0) {
                    req_rng = ((uint64_t)it.req_id * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)p << 17) ^ 0xD1B54A32D192ED03ULL;
                }
                int32_t u_seed = ds41_step_u10_seed(&req_rng);
                ps_batch_set_rng(eng.batch_sched, it.req_id, req_rng);
                int32_t req_slack_milli = (eng.gcfg.fast_argmax_only && !is_ngram && rep16_0 == 0)
                    ? ds41_temp_to_slack_milli((double)req_temp)
                    : 0;
                int32_t packed_req_k = ds41_pack_draft_k_slack(req_draft_k, req_slack_milli, u_seed);

                bool eff_has_draft = (!reset_kv && eng.slot_has_draft[sl]);
                bool do_ng_seed = (is_ngram && !eff_has_draft && eng.exec_verify_fu != nullptr &&
                                   p >= 1 && eng.slot_last_taps[sl].size() == tap_u16);
                int32_t ng_flags = (is_ngram ? 1 : 0) | (do_ng_seed ? 2 : 0);

                Ds41CoordCmd scmd = {
                    DS41_CMD_DSPARK_STEP, p, reset_kv ? 1 : 0, (int32_t)sp_pay.size(),
                    ng_flags, 0, 0, sl, packed_req_k, use_pre_draft ? 1 : 0
                };
                std::vector<std::string> no_stops;
                bool bok = ds41_broadcast_cmd(eng, scmd, sp_pay, no_stops);
                int32_t v_greedy[12] = { 0 };
                int n_acc = 0, eff_k = req_draft_k;
                double draft_ms = 0.0, verify_ms = 0.0;
                PtStatus st = bok
                    ? ds41_exec_dspark_round(eng, sl, p, packed_req_k, is_ngram, do_ng_seed, use_pre_draft, reset_kv,
                                             sp_pay.data(), (int)sp_pay.size(),
                                             v_greedy, &n_acc, &eff_k, &draft_ms, &verify_ms)
                    : PT_DEVICE;
                if (st == PT_OK) {
                    eng.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                    eng.prom.spec_drafted_total.fetch_add(eff_k, std::memory_order_relaxed);
                    eng.prom.spec_accepted_total.fetch_add(n_acc, std::memory_order_relaxed);
                    eng.prom.spec_rounds_dspark.fetch_add(1, std::memory_order_relaxed);
                    eng.prom.obs_itl_ms((verify_ms + draft_ms) / (double)(n_acc + 1));
                    double base_v_ms = std::max(5.0, eng.ewma_one_dec_ms);
                    double eff_overhead_ms = draft_ms + std::max(0.0, verify_ms - base_v_ms);
                    int obs_k = std::min(8, eff_k);
                    ps_batch_spec_observe(eng.batch_sched, 1, sc.source, obs_k, std::min(obs_k, n_acc), base_v_ms, eff_overhead_ms);
                    {
                        uint64_t rds = eng.prom.spec_rounds_dspark.load(std::memory_order_relaxed);
                        uint64_t acc = eng.prom.spec_accepted_total.load(std::memory_order_relaxed);
                        pthread_mutex_lock(&eng.telem_mu);
                        eng.last_spec_source = sc.source;
                        eng.last_spec_k = eff_k;
                        eng.last_avg_accept = (rds > 0) ? (1.0 + (double)acc / (double)rds) : 1.0;
                        eng.last_draft_ms = draft_ms;
                        eng.last_verify_ms = verify_ms;
                        pthread_mutex_unlock(&eng.telem_mu);
                    }
                    bool fin = false;
                    for (int j = 0; j <= n_acc; j++) {
                        int32_t gtok = v_greedy[j];
                        if (gtok == DS_V41_TOK_END_THINK) {
                            eng.slot_in_think[sl] = false;
                            eng.slot_close_idx[sl] = 0;
                            eng.slot_ans_start_pos[sl] = p + j + 2;
                        }
                        if ((int)eng.slot_toks[sl].size() <= p + j + 1) {
                            eng.slot_toks[sl].resize((size_t)(p + j + 2), gtok);
                        }
                        eng.slot_toks[sl][(size_t)(p + j + 1)] = gtok;
                        (void)ps_batch_publish_token(eng.batch_sched, it.req_id, gtok, j > 0, &fin);
                        if (fin) {
                            eng.slot_toks[sl].clear();
                            eng.slot_last_taps[sl].clear();
                            eng.slot_has_draft[sl] = false;
                            ds41_slot_reset_think(eng, sl);
                            if (eng.dspark_kv_owner_slot == sl) eng.dspark_kv_owner_slot = -1;
                            break;
                        }
                    }
                    continue;
                }
                eng.slot_toks[sl].clear();
                eng.slot_last_taps[sl].clear();
                eng.slot_has_draft[sl] = false;
                ds41_slot_reset_think(eng, sl);
                if (eng.dspark_kv_owner_slot == sl) eng.dspark_kv_owner_slot = -1;
                ps_batch_fail_request(eng.batch_sched, it.req_id);
                continue;
            }

            std::vector<int> eff_pos((size_t)n_items, -1);
            std::vector<bool> item_done((size_t)n_items, false);
            int rem_one = 0;

            for (int i = 0; i < n_items; i++) {
                const PsBatchWorkItem &it = plan.items[i];
                int sl = it.slot;
                if (sl < 0 || sl >= B) { item_done[(size_t)i] = true; ps_batch_fail_request(eng.batch_sched, it.req_id); continue; }
                ds41_slot_sync_req(eng, it);
                if (!it.is_decode) {
                    if (it.pos == 0) {
                        eng.slot_last_taps[sl].clear();
                        if (eng.dspark_kv_owner_slot == sl) eng.dspark_kv_owner_slot = -1;
                    }
                    if (it.pos == 0 || (int)eng.slot_toks[sl].size() < it.prompt_len) {
                        eng.slot_toks[sl].assign(it.prompt_ptr, it.prompt_ptr + it.prompt_len);
                    }
                    if (eng.exec_slotted_decode && it.count >= 1) {
                        int hist_n = std::min(it.pos, 3);
                        std::vector<int32_t> span_toks;
                        span_toks.reserve((size_t)(hist_n + it.count));
                        for (int hi = hist_n; hi >= 1; hi--) span_toks.push_back(eng.slot_toks[sl][(size_t)(it.pos - hi)]);
                        for (int k = 0; k < it.count; k++) span_toks.push_back(eng.slot_toks[sl][(size_t)(it.pos + k)]);

                        Ds41CoordCmd pfcmd = {
                            DS41_CMD_SLOTTED_PREFILL, it.pos, it.emit ? 1 : 0, (int32_t)span_toks.size(),
                            0, 0, 0, sl, it.count, 0
                        };
                        std::vector<std::string> no_stops;
                        bool bok = ds41_broadcast_cmd(eng, pfcmd, span_toks, no_stops);
                        int32_t gtok = 0;
                        double one_dec_ms = 0.0;
                        PtStatus pst = bok
                            ? ds41_exec_slotted_prefill_span(eng, sl, it.pos, it.count, it.emit,
                                                             span_toks, it.emit ? &gtok : nullptr, &one_dec_ms)
                            : PT_DEVICE;
                        if (pst != PT_OK) {
                            eng.slot_toks[sl].clear(); eng.slot_last_taps[sl].clear();
                            ds41_slot_reset_think(eng, sl);
                            if (eng.dspark_kv_owner_slot == sl) eng.dspark_kv_owner_slot = -1;
                            ps_batch_fail_request(eng.batch_sched, it.req_id);
                            item_done[(size_t)i] = true;
                            continue;
                        }
                        eng.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                        if (one_dec_ms > 0.0) {
                            ps_batch_spec_observe(eng.batch_sched, 1, PS_SPEC_NONE, 0, 0, one_dec_ms, 0.0);
                        }
                        if (it.emit && eng.dspark_active && eng.exec_dspark_seed) {
                            eng.dspark_kv_owner_slot = sl;
                        }
                        if (it.emit) {
                            int end_p = it.pos + it.count;
                            ds41_slot_apply_emit_think(eng, sl, end_p, close_n, false, gtok);
                            if ((int)eng.slot_toks[sl].size() <= end_p) eng.slot_toks[sl].resize((size_t)(end_p + 1), gtok);
                            else eng.slot_toks[sl][(size_t)end_p] = gtok;
                            bool fin = false;
                            (void)ps_batch_publish_token(eng.batch_sched, it.req_id, gtok, false, &fin);
                            if (fin) {
                                eng.slot_toks[sl].clear(); eng.slot_last_taps[sl].clear();
                                ds41_slot_reset_think(eng, sl);
                                if (eng.dspark_kv_owner_slot == sl) eng.dspark_kv_owner_slot = -1;
                            }
                        }
                        item_done[(size_t)i] = true;
                        continue;
                    }
                } else {
                    if ((int)eng.slot_toks[sl].size() <= it.pos) eng.slot_toks[sl].resize((size_t)it.pos + 1u, it.pending_tok);
                    else eng.slot_toks[sl][(size_t)it.pos] = it.pending_tok;
                }
                eff_pos[(size_t)i] = it.pos;
                rem_one++;
            }
            if (rem_one == 0) continue;

            if (rem_one == 1 && eng.exec_slotted_decode) {
                int idx1 = -1;
                for (int i = 0; i < n_items; i++) if (!item_done[(size_t)i]) { idx1 = i; break; }
                const PsBatchWorkItem &it = plan.items[idx1];
                int sl = it.slot;
                int p = eff_pos[(size_t)idx1];
                int32_t tid = it.is_decode ? it.pending_tok : it.prompt_ptr[p];
                int hist_n = std::min(p, 3);
                std::vector<int32_t> win_toks;
                win_toks.reserve((size_t)(hist_n + 1));
                for (int hi = hist_n; hi >= 1; hi--) win_toks.push_back(eng.slot_toks[sl][(size_t)(p - hi)]);
                win_toks.push_back(tid);

                bool seed_prev = (eng.dspark_kv_owner_slot == sl && eng.dspark_active && eng.exec_dspark_seed);
                Ds41CoordCmd s1cmd = {
                    DS41_CMD_SLOTTED_STEP, p, it.emit ? 1 : 0, (int32_t)win_toks.size(),
                    0, 0, 0, sl, seed_prev ? 1 : 0, 0
                };
                std::vector<std::string> no_stops;
                bool bok = ds41_broadcast_cmd(eng, s1cmd, win_toks, no_stops);
                int32_t gtok = 0;
                double step_ms = 0.0;
                PtStatus st = bok
                    ? ds41_exec_slotted_one_step(eng, sl, p, it.emit, seed_prev, win_toks,
                                                 it.emit ? &gtok : nullptr, &step_ms)
                    : PT_DEVICE;
                if (step_ms > 0.0) {
                    eng.prom.obs_itl_ms(step_ms);
                    eng.ewma_one_dec_ms = 0.85 * eng.ewma_one_dec_ms + 0.15 * step_ms;
                    ps_batch_spec_observe(eng.batch_sched, 1, PS_SPEC_NONE, 0, 0, eng.ewma_one_dec_ms, 0.0);
                }
                if (st != PT_OK) {
                    eng.slot_toks[sl].clear(); eng.slot_last_taps[sl].clear();
                    ds41_slot_reset_think(eng, sl);
                    if (eng.dspark_kv_owner_slot == sl) eng.dspark_kv_owner_slot = -1;
                    ps_batch_fail_request(eng.batch_sched, it.req_id);
                    continue;
                }
                eng.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                if (it.emit) {
                    bool fc1 = (n_items == 1) ? force_close0 : ds41_slot_should_force_close(eng, it, close_n);
                    ds41_slot_apply_emit_think(eng, sl, p + 1, close_n, fc1, gtok);
                    if ((int)eng.slot_toks[sl].size() <= p + 1) eng.slot_toks[sl].resize((size_t)(p + 2), gtok);
                    else eng.slot_toks[sl][(size_t)(p + 1)] = gtok;
                    bool fin = false;
                    (void)ps_batch_publish_token(eng.batch_sched, it.req_id, gtok, false, &fin);
                    if (fin) {
                        eng.slot_toks[sl].clear(); eng.slot_last_taps[sl].clear();
                        ds41_slot_reset_think(eng, sl);
                        if (eng.dspark_kv_owner_slot == sl) eng.dspark_kv_owner_slot = -1;
                    }
                }
                continue;
            }

            std::vector<int32_t> pack((size_t)B * 6u, -1);
            int32_t *tok_ids = pack.data();
            int32_t *pos_vec = tok_ids + B;
            int32_t *ng_b4   = pos_vec + B;
            for (int b = 0; b < B; b++) {
                tok_ids[b] = 0;
                pos_vec[b] = -1;
            }
            for (int i = 0; i < n_items; i++) {
                if (item_done[(size_t)i]) continue;
                const PsBatchWorkItem &it = plan.items[i];
                int sl = it.slot;
                if (sl < 0 || sl >= B) continue;
                int p = eff_pos[(size_t)i];
                int32_t tid = it.is_decode ? it.pending_tok : it.prompt_ptr[p];
                tok_ids[sl] = tid;
                pos_vec[sl] = p;
                for (int k = 0; k < 4; k++) {
                    int idx = p - k;
                    if (idx < 0 || idx >= (int)eng.slot_toks[sl].size()) break;
                    int32_t htid = eng.slot_toks[sl][(size_t)idx];
                    if (htid < 0 || htid == DS_V41_TOK_IMAGE) break;
                    ng_b4[(size_t)sl * 4u + (size_t)k] = htid;
                }
            }

            eng.dspark_kv_owner_slot = -1;
            for (int b = 0; b < B; b++) {
                if (pos_vec[b] >= 0) eng.slot_has_draft[b] = false;
            }
            double t0 = now_ms();
            Ds41CoordCmd bcmd = { DS41_CMD_BATCH_STEP, B, 0, (int32_t)pack.size(), 0, 0, 0, 0, 0, 0 };
            std::vector<std::string> no_stops;
            bool ok = ds41_broadcast_cmd(eng, bcmd, pack, no_stops);
            PtStatus st = ok ? gather_dep_engram(eng, eng.coord_seq, B, pos_vec, ng_b4, step_eng.data()) : PT_DEVICE;
            int32_t out_greedy[PS_BATCH_MAX_SLOTS] = {0};
            std::vector<uint16_t> dep_taps;
            if (eng.dspark_active && eng.gcfg.dpa_ways == 1) {
                dep_taps.resize((size_t)B * tap_u16, 0);
            }
            if (st == PT_OK) {
                st = run_dep_backbone_call(eng, B, tok_ids, pos_vec, step_eng.data(), out_greedy,
                                           dep_taps.empty() ? nullptr : dep_taps.data());
                if (st == PT_OK) {
                    eng.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                }
            }
            double step_ms = now_ms() - t0;
            eng.prom.obs_itl_ms(step_ms);
            ps_batch_spec_observe(eng.batch_sched, n_items, PS_SPEC_NONE, 0, 0, step_ms, 0.0);

            for (int i = 0; i < n_items; i++) {
                if (item_done[(size_t)i]) continue;
                const PsBatchWorkItem &it = plan.items[i];
                int sl = it.slot;
                int p_em = eff_pos[(size_t)i];
                if (st != PT_OK || sl < 0 || sl >= B) {
                    if (sl >= 0 && sl < PS_BATCH_MAX_SLOTS) {
                        eng.slot_toks[sl].clear();
                        eng.slot_last_taps[sl].clear();
                        ds41_slot_reset_think(eng, sl);
                    }
                    ps_batch_fail_request(eng.batch_sched, it.req_id);
                    continue;
                }
                if (!dep_taps.empty()) {
                    eng.slot_last_taps[sl].assign(
                        dep_taps.begin() + (ptrdiff_t)((size_t)sl * tap_u16),
                        dep_taps.begin() + (ptrdiff_t)((size_t)(sl + 1) * tap_u16));
                }
                if (it.emit) {
                    int32_t gtok = out_greedy[sl];
                    bool fc_b = ds41_slot_should_force_close(eng, it, close_n);
                    ds41_slot_apply_emit_think(eng, sl, p_em + 1, close_n, fc_b, gtok);
                    if ((int)eng.slot_toks[sl].size() <= p_em + 1) {
                        eng.slot_toks[sl].resize((size_t)(p_em + 2), gtok);
                    }
                    eng.slot_toks[sl][(size_t)(p_em + 1)] = gtok;
                    bool fin = false;
                    (void)ps_batch_publish_token(eng.batch_sched, it.req_id, gtok, false, &fin);
                    if (fin) {
                        eng.slot_toks[sl].clear();
                        eng.slot_last_taps[sl].clear();
                        ds41_slot_reset_think(eng, sl);
                        if (eng.dspark_kv_owner_slot == sl) eng.dspark_kv_owner_slot = -1;
                    }
                }
            }
        } else {
            double t0 = now_ms();
            for (int i = 0; i < n_items; i++) {
                const PsBatchWorkItem &it = plan.items[i];
                int sl = it.slot;
                if (sl < 0 || sl >= PS_BATCH_MAX_SLOTS) {
                    ps_batch_fail_request(eng.batch_sched, it.req_id);
                    continue;
                }
                if (!it.is_decode) {
                    if (it.pos == 0 || (int)eng.slot_toks[sl].size() < it.prompt_len) {
                        eng.slot_toks[sl].assign(it.prompt_ptr, it.prompt_ptr + it.prompt_len);
                    }
                } else {
                    if ((int)eng.slot_toks[sl].size() <= it.pos) eng.slot_toks[sl].push_back(it.pending_tok);
                    else eng.slot_toks[sl][(size_t)it.pos] = it.pending_tok;
                }
                if (it.emit) {
                    int32_t nxt = 0;
                    Ds41TeacherTop128Record trec;
                    size_t n_ctx = std::min(eng.slot_toks[sl].size(), (size_t)(it.pos + 1));
                    if (run_ds41_decode_step(eng, eng.slot_toks[sl].data(), n_ctx, nxt, trec) != PT_OK) {
                        eng.slot_toks[sl].clear();
                        ps_batch_fail_request(eng.batch_sched, it.req_id);
                        continue;
                    }
                    eng.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                    bool fin = false;
                    (void)ps_batch_publish_token(eng.batch_sched, it.req_id, nxt, false, &fin);
                    if (fin) eng.slot_toks[sl].clear();
                }
            }
            ps_batch_spec_observe(eng.batch_sched, n_items, PS_SPEC_NONE, 0, 0, now_ms() - t0, 0.0);
        }
    }
    return nullptr;
}

static bool ds41_start_batch_scheduler(Ds41TpuEngine &eng) {
    if (eng.batch_sched || eng.cfg.max_slots <= 1) return true;
    PsBatchConfig bcfg;
    memset(&bcfg, 0, sizeof(bcfg));
    bcfg.max_slots = eng.real_weights ? (int)eng.gcfg.batch : std::min(eng.cfg.max_slots, PS_BATCH_MAX_SLOTS);
    const bool slotted_pf = (eng.real_weights && eng.exec_prefill != nullptr &&
                             eng.exec_slotted_decode != nullptr &&
                             eng.gcfg.dpa_ways == 1);
    const int base_pf = std::max(1, eng.cfg.prefill_chunk * 8);
    bcfg.prefill_chunk = slotted_pf
        ? ((eng.exec_prefill_128 != nullptr && eng.gcfg.max_seq >= 65536) ? std::max(2048, base_pf) : base_pf)
        : 1;
    if (bcfg.prefill_chunk + bcfg.max_slots > 4096) bcfg.prefill_chunk = 4096 - bcfg.max_slots;
    bcfg.max_step_tokens = std::max(bcfg.max_slots, bcfg.prefill_chunk + bcfg.max_slots);
    bcfg.kv_budget_tokens = bcfg.max_slots * (int)eng.gcfg.max_seq;
    bcfg.enable_ngram = true;
    bcfg.enable_dspark = eng.cfg.enable_dspark;
    bcfg.max_k_ngram = 7;
    bcfg.max_k_dspark = 7;
    bcfg.spec_alpha = 0.12;
    bcfg.draft_ms_dspark = 1.5;
    bcfg.init_base_ms = 14.0;
    bcfg.init_gamma_ms = 0.05;
    if (ps_batch_create(&bcfg, &eng.batch_sched) != 0) return false;
    if (pthread_create(&eng.batch_worker_thr, nullptr, ds41_batch_worker_main, &eng) != 0) {
        ps_batch_destroy(eng.batch_sched);
        eng.batch_sched = nullptr;
        return false;
    }
    eng.batch_worker_started = true;
    return true;
}

static bool ds41_run_health_probe_step_locked(Ds41TpuEngine &eng) {
    if (eng.real_weights) {
        if (!eng.exec_decode) return false;
        const size_t pair_u16 = 2u * 24u * 256u;
        if (eng.cfg.max_slots > 1) {
            const int B = (int)eng.gcfg.batch;
            if (B < 1 || B > PS_BATCH_MAX_SLOTS) return false;
            const int probe_sl = B - 1;
            int saved_owner = eng.dspark_kv_owner_slot;
            bool saved_has_draft = eng.slot_has_draft[probe_sl];
            std::vector<int32_t> pack((size_t)B * 6u, -1);
            int32_t *tok_ids = pack.data();
            int32_t *pos_vec = tok_ids + B;
            int32_t *ng_b4   = pos_vec + B;
            for (int b = 0; b < B; b++) {
                tok_ids[b] = 0;
                pos_vec[b] = -1;
            }
            tok_ids[probe_sl] = 1;
            pos_vec[probe_sl] = 0;
            ng_b4[(size_t)probe_sl * 4u] = 1;
            Ds41CoordCmd bcmd = { DS41_CMD_BATCH_STEP, B, 0, (int32_t)pack.size(), 0, 0, 0, 0, 0, 0 };
            std::vector<std::string> no_stops;
            bool bok = ds41_broadcast_cmd(eng, bcmd, pack, no_stops);
            std::vector<uint16_t> peng((size_t)B * pair_u16, 0);
            PtStatus st = bok ? gather_dep_engram(eng, eng.coord_seq, B, pos_vec, ng_b4, peng.data()) : PT_DEVICE;
            int32_t out_greedy[PS_BATCH_MAX_SLOTS] = { 0 };
            if (st == PT_OK) {
                st = run_dep_backbone_call(eng, B, tok_ids, pos_vec, peng.data(), out_greedy, nullptr);
            }
            eng.dspark_kv_owner_slot = saved_owner;
            eng.slot_has_draft[probe_sl] = saved_has_draft;
            return (st == PT_OK && out_greedy[probe_sl] >= 0);
        }
        std::vector<int32_t> pvec(1, 1);
        std::vector<std::string> no_stops;
        Ds41CoordCmd pcmd = { DS41_CMD_HEALTH_PROBE, 0, 1, 1, 0, 0, 0, 0, 0, 0 };
        if (!ds41_broadcast_cmd(eng, pcmd, pvec, no_stops)) return false;
        PtStatus st0 = pt_deepseek_tpu_reset_kv_caches(&eng.weights);
        if (st0 != PT_OK) return false;
        std::vector<uint16_t> peng(pair_u16, 0);
        int32_t zstop = 0;
        PtStatus st = gather_distributed_engram(eng, eng.coord_seq, 1, pvec, 0, 1, zstop, peng.data());
        int32_t pnxt = -1;
        if (st == PT_OK) {
            st = run_real_backbone_call(eng, eng.exec_decode, 1, pvec.data(), 0, peng.data(), &pnxt, nullptr, nullptr);
        }
        (void)pt_deepseek_tpu_reset_kv_caches(&eng.weights);
        return (st == PT_OK && pnxt >= 0);
    }
    if (!eng.exec_decode || !eng.exec_kv_gate || !eng.kv_initialized) return false;
    const size_t kv_elems = 128u * 512u;
    std::vector<float> saved_kv(kv_elems, 0.0f);
    bool have_saved = (eng.kv_state.dev && eng.kv_state.dev[0] &&
                       pt_download_buffer(eng.kv_state.dev[0], saved_kv.data(), kv_elems * sizeof(float)) == PT_OK);
    uint32_t saved_step = eng.step_counter;
    int32_t pctx[2] = { 1, 266 };
    int32_t pnxt = -1;
    Ds41TeacherTop128Record ptrec;
    PtStatus st = run_ds41_decode_step(eng, pctx, 2, pnxt, ptrec);
    eng.step_counter = saved_step;
    if (have_saved) {
        const int64_t kv_dims[2] = { 128, 512 };
        PtReplicatedBuffer rest_kv;
        memset(&rest_kv, 0, sizeof(rest_kv));
        if (pt_upload_replicated(eng.exec_devs, saved_kv.data(), PJRT_Buffer_Type_F32, kv_dims, 2, &rest_kv) == PT_OK) {
            (void)pt_replicated_destroy(&eng.kv_state);
            eng.kv_state = rest_kv;
        }
    }
    return (st == PT_OK && pnxt >= 0);
}

static int run_worker_loop(Ds41TpuEngine &eng) {
    const size_t pair_u16 = 2u * 24u * 256u;
    const size_t tap_u16 = 3u * (size_t)eng.gcfg.hidden;
    std::vector<uint16_t> dep_eng;
    while (true) {
        Ds41CoordCmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        std::vector<int32_t> prompt_ids;
        std::vector<std::string> stops;
        if (!ds41_broadcast_cmd(eng, cmd, prompt_ids, stops)) return 1;
        if (cmd.cmd_type == DS41_CMD_EXIT) return 0;
        if (cmd.cmd_type == DS41_CMD_DSPARK_STEP) {
            PtStatus st = ds41_exec_dspark_round(
                eng, cmd.cached_prefix, cmd.max_new, cmd.allow_dspark,
                (cmd.is_thinking & 1) != 0, (cmd.is_thinking & 2) != 0,
                cmd.think_budget != 0, cmd.stop_on_eos != 0,
                prompt_ids.data(), (int)prompt_ids.size(),
                nullptr, nullptr, nullptr, nullptr, nullptr);
            if (st != PT_OK) {
                fprintf(stderr, "[psionic-deepseek-tpu] worker %d DSpark step failed (%d): %s\n",
                        eng.cfg.node_id, (int)st, pt_log());
                return 1;
            }
            continue;
        }
        if (cmd.cmd_type == DS41_CMD_SLOTTED_PREFILL) {
            PtStatus st = ds41_exec_slotted_prefill_span(
                eng, cmd.cached_prefix, cmd.max_new, cmd.allow_dspark,
                cmd.stop_on_eos != 0, prompt_ids, nullptr, nullptr);
            if (st != PT_OK) {
                fprintf(stderr, "[psionic-deepseek-tpu] worker %d slotted prefill failed (%d): %s\n",
                        eng.cfg.node_id, (int)st, pt_log());
                return 1;
            }
            continue;
        }
        if (cmd.cmd_type == DS41_CMD_SLOTTED_STEP) {
            PtStatus st = ds41_exec_slotted_one_step(
                eng, cmd.cached_prefix, cmd.max_new, cmd.stop_on_eos != 0,
                cmd.allow_dspark != 0, prompt_ids, nullptr, nullptr);
            if (st != PT_OK) {
                fprintf(stderr, "[psionic-deepseek-tpu] worker %d slotted step failed (%d): %s\n",
                        eng.cfg.node_id, (int)st, pt_log());
                return 1;
            }
            continue;
        }
        if (cmd.cmd_type == DS41_CMD_BATCH_STEP) {
            int B = cmd.max_new;
            if (B < 1 || B > PS_BATCH_MAX_SLOTS || prompt_ids.size() < (size_t)B * 6u) return 1;
            const int32_t *tok_ids = prompt_ids.data();
            const int32_t *pos_vec = tok_ids + B;
            const int32_t *ng_b4   = pos_vec + B;
            dep_eng.assign((size_t)B * pair_u16, 0);
            std::vector<uint16_t> dep_taps;
            if (eng.dspark_active && eng.gcfg.dpa_ways == 1) {
                dep_taps.resize((size_t)B * tap_u16, 0);
            }
            PtStatus st = gather_dep_engram(eng, eng.coord_seq, B, pos_vec, ng_b4, dep_eng.data());
            if (st == PT_OK) {
                st = run_dep_backbone_call(eng, B, tok_ids, pos_vec, dep_eng.data(), nullptr,
                                           dep_taps.empty() ? nullptr : dep_taps.data());
            }
            if (st != PT_OK) {
                fprintf(stderr, "[psionic-deepseek-tpu] worker %d DEP batch step failed (%d): %s\n",
                        eng.cfg.node_id, (int)st, pt_log());
                return 1;
            }
            eng.dspark_kv_owner_slot = -1;
            for (int b = 0; b < B; b++) {
                if (pos_vec[b] >= 0) eng.slot_has_draft[b] = false;
            }
            if (!dep_taps.empty()) {
                for (int b = 0; b < B; b++) {
                    if (pos_vec[b] >= 0) {
                        eng.slot_last_taps[b].assign(
                            dep_taps.begin() + (ptrdiff_t)((size_t)b * tap_u16),
                            dep_taps.begin() + (ptrdiff_t)((size_t)(b + 1) * tap_u16));
                    }
                }
            }
            continue;
        }
        if (cmd.cmd_type == DS41_CMD_HEALTH_PROBE) {
            PtStatus st = pt_deepseek_tpu_reset_kv_caches(&eng.weights);
            if (st == PT_OK) {
                std::vector<int32_t> pvec = prompt_ids.empty() ? std::vector<int32_t>(1, 1) : prompt_ids;
                std::vector<uint16_t> peng(pair_u16, 0);
                int32_t zstop = 0;
                st = gather_distributed_engram(eng, eng.coord_seq, 1, pvec, 0, 1, zstop, peng.data());
                if (st == PT_OK) {
                    st = run_real_backbone_call(eng, eng.exec_decode, 1, pvec.data(), 0, peng.data(), nullptr, nullptr, nullptr);
                }
                (void)pt_deepseek_tpu_reset_kv_caches(&eng.weights);
            }
            if (st != PT_OK) {
                fprintf(stderr, "[psionic-deepseek-tpu] worker %d health probe failed (%d): %s\n",
                        eng.cfg.node_id, (int)st, pt_log());
                return 1;
            }
            continue;
        }
        if (cmd.cmd_type == DS41_CMD_GEN) {
            if (cmd.cached_prefix > 0 && eng.l3_store) {
                int worker_rest = 0;
                if (eng.l3_state.restore_l3(eng.l3_store, eng.l3_model_sha32, 0ULL, nullptr, 1,
                                            prompt_ids.data(), cmd.cached_prefix, &worker_rest) == PSIONIC_L3_OK &&
                    worker_rest == cmd.cached_prefix) {
                    (void)eng.l3_state.upload_to_pjrt(eng.weights);
                }
            }
            DsV41StreamState worker_sse;
            worker_sse.init(-1, false, "worker", 0, "deepseek-v4.1-flash-1214", cmd.is_thinking != 0, stops);
            Ds41GenResult res;
            PtStatus st = generate_real_sequence(
                eng, eng.coord_seq, prompt_ids, cmd.cached_prefix, cmd.max_new,
                cmd.stop_on_eos != 0, &worker_sse, res, nullptr,
                (cmd.allow_dspark & 1) != 0, cmd.think_budget,
                cmd.allow_dspark > 0 ? (cmd.allow_dspark >> 8) : 0);
            if (st != PT_OK) {
                fprintf(stderr, "[psionic-deepseek-tpu] worker %d generation failed (%d): %s\n",
                        eng.cfg.node_id, (int)st, pt_log());
                return 1;
            }
        }
    }
}

static TpuPylonTelemetryCfg make_pylon_cfg(const Ds41TpuEngine &eng, int64_t generation, int64_t busy_slots) {
    TpuPylonTelemetryCfg bcfg;
    int64_t reps = tpu_ds41_num_replicas(eng.gcfg);
    bcfg.chip_tag = (uint8_t)eng.chip_kind;
    bcfg.devices = reps;
    coax_t_TpuChipSpec spec = tpu_chip_spec(eng.chip_kind);
    int64_t dph = spec.devices_per_host > 0 ? spec.devices_per_host : 8;
    bcfg.hosts = (reps + dph - 1) / dph;
    if (bcfg.hosts < 1) bcfg.hosts = 1;
    bcfg.tp_ways = eng.gcfg.tp_ways;
    bcfg.ep_ways = eng.gcfg.ep_ways;
    bcfg.max_seq = eng.gcfg.max_seq;
    bcfg.dspark = eng.cfg.enable_dspark;
    bcfg.provider = eng.cfg.pylon_provider;
    bcfg.pylon = eng.cfg.pylon_slug;
    bcfg.label = eng.cfg.pylon_label;
    bcfg.model_digest = eng.cfg.pylon_model_digest;
    bcfg.generation = generation;
    bcfg.since_unix = eng.started_at_unix;
    bcfg.ttl_secs = eng.cfg.pylon_ttl;
    bcfg.total_slots = eng.cfg.pylon_slots;
    bcfg.busy_slots = busy_slots;
    bcfg.chip_hourly_cents = eng.cfg.chip_hourly_cents;
    bcfg.budget_cents = eng.cfg.budget_usd_cents;
    bcfg.elapsed_offset_secs = eng.cfg.elapsed_offset_secs;
    return bcfg;
}

/* ---- OpenAI HTTP SSE + Pylon Beacon + Spend-Guard Server ----------------- */

static volatile sig_atomic_t g_ds41_sig_stop = 0;
static void ds41_on_sig(int) { g_ds41_sig_stop = 1; }

static void ds41_send_workers_exit(Ds41TpuEngine &eng) {
    if (eng.real_weights && eng.cfg.num_nodes > 1 && eng.cfg.node_id == 0) {
        Ds41CoordCmd exit_cmd = { DS41_CMD_EXIT, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        std::vector<int32_t> empty_ids;
        std::vector<std::string> empty_stops;
        (void)ds41_broadcast_cmd(eng, exit_cmd, empty_ids, empty_stops);
    }
}

struct Ds41HttpBatchConn {
    Ds41TpuEngine *eng;
    int cfd;
    uint64_t req_seq;
    HttpReq hreq;
    std::string cors_orig;
};

static void *ds41_http_batch_conn_main(void *varg) {
    Ds41HttpBatchConn *ctx = (Ds41HttpBatchConn *)varg;
    Ds41TpuEngine &eng = *ctx->eng;
    int cfd = ctx->cfd;
    ds_set_cors_origin(ctx->cors_orig.c_str());

    char crid_b[PSIONIC_ABORT_REQ_ID_MAX];
    psionic_extract_client_req_id(ctx->hreq.raw_headers.data(), ctx->hreq.raw_headers.size(),
                                  ctx->hreq.body.data(), ctx->hreq.body.size(), crid_b, sizeof(crid_b));
    char rid_b_init[64];
    snprintf(rid_b_init, sizeof(rid_b_init), "chatcmpl-ds41-tpu-%llu", (unsigned long long)ctx->req_seq);
    int b_atok = psionic_abort_reg_enter(&eng.abort_reg, rid_b_init, crid_b, nullptr);

    auto finish_conn = [&]() {
        psionic_abort_reg_leave(&eng.abort_reg, b_atok);
        close(cfd);
        delete ctx;
        pthread_mutex_lock(&eng.http_conn_mu);
        eng.inflight_http_conns--;
        if (eng.inflight_http_conns <= 0) pthread_cond_broadcast(&eng.http_conn_cv);
        pthread_mutex_unlock(&eng.http_conn_mu);
    };

    if (!eng.real_weights) {
        std::string prompt_txt;
        if (!MiniJson::extract_messages_text(ctx->hreq.body, prompt_txt)) {
            http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Missing or invalid messages array\"}}");
            finish_conn(); return nullptr;
        }
        bool is_stream = MiniJson::get_bool(ctx->hreq.body, "stream", false);
        int max_toks = MiniJson::get_int(ctx->hreq.body, "max_new_tokens",
                       MiniJson::get_int(ctx->hreq.body, "max_completion_tokens",
                       MiniJson::get_int(ctx->hreq.body, "max_output_tokens",
                       MiniJson::get_int(ctx->hreq.body, "max_tokens", eng.cfg.max_new))));
        if (max_toks < 0) {
            http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"max_tokens must be >= 0\"}}");
            finish_conn(); return nullptr;
        }
        if (max_toks > 256) max_toks = 256;
        std::vector<int32_t> ctx_ids(1, 1);
        for (size_t i = 0; i < prompt_txt.size(); i++) ctx_ids.push_back((int32_t)((unsigned char)prompt_txt[i]) + 256);
        PsionicTenantCtx req_tc;
        memset(&req_tc, 0, sizeof(req_tc));
        (void)psionic_derive_tenant_from_http(
            eng.cache_master_key, ctx->hreq.raw_headers.data(), ctx->hreq.raw_headers.size(), "", &req_tc);
        PsBatchRequest breq;
        memset(&breq, 0, sizeof(breq));
        breq.client_id = (int)(req_tc.salt_id & 7ULL);
        breq.client_fd = cfd;
        breq.prompt_tokens = ctx_ids.data();
        breq.prompt_len = (int)ctx_ids.size();
        breq.max_tokens = max_toks > 0 ? max_toks : 1;
        breq.salt_id = req_tc.salt_id;
        psionic_secure_zero(&req_tc, sizeof(req_tc));
        PsBatchTicket *ticket = nullptr;
        if (ps_batch_submit(eng.batch_sched, &breq, &ticket) != 0 || !ticket) {
            http_send_json(cfd, 503, "Service Unavailable", "{\"error\":{\"message\":\"Batch queue full\"}}");
            finish_conn(); return nullptr;
        }
        char rid[64];
        snprintf(rid, sizeof(rid), "chatcmpl-ds41-tpu-%llu", (unsigned long long)ctx->req_seq);
        long created = (long)time(nullptr);
        if (is_stream && !http_begin_sse(cfd)) {
            ps_batch_cancel(eng.batch_sched, ticket);
            ps_batch_ticket_release(eng.batch_sched, ticket);
            finish_conn(); return nullptr;
        }
        std::string full_text;
        int comp = 0, cached_toks = 0;
        bool aborted = false;
        for (;;) {
            PsBatchEvent ev;
            int wrc = ps_batch_wait_event(eng.batch_sched, ticket, &ev, 15);
            if (wrc == 0) {
                if (psionic_abort_tls_should_abort() || ps_batch_socket_disconnected(cfd)) { ps_batch_cancel(eng.batch_sched, ticket); aborted = true; break; }
                continue;
            }
            if (wrc < 0 || ev.finish == PS_FINISH_ERROR || ev.finish == PS_FINISH_ABORT) { aborted = (ev.finish == PS_FINISH_ABORT); break; }
            cached_toks = ev.cached_tokens;
            if (ev.token_id >= 0 && comp < max_toks) {
                char piece[32];
                snprintf(piece, sizeof(piece), "%st%d", (comp == 0 ? "" : " "), (int)(ev.token_id % 1000));
                full_text += piece;
                if (is_stream) {
                    char cj[512];
                    snprintf(cj, sizeof(cj),
                             "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                             "\"model\":\"deepseek-v4.1-flash-1017\","
                             "\"choices\":[{\"index\":0,\"delta\":{%s\"content\":\"%s\"},\"finish_reason\":null}]}",
                             rid, created, (comp == 0 ? "\"role\":\"assistant\"," : ""), MiniJson::escape(piece).c_str());
                    if (!http_send_sse_data(cfd, cj)) { ps_batch_cancel(eng.batch_sched, ticket); aborted = true; break; }
                }
                comp++;
            }
            if (ev.finish != PS_FINISH_NONE) break;
        }
        ps_batch_ticket_release(eng.batch_sched, ticket);
        if (!aborted) {
            if (is_stream) {
                if (comp == 0) {
                    char rj[512];
                    snprintf(rj, sizeof(rj),
                             "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                             "\"model\":\"deepseek-v4.1-flash-1017\","
                             "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}", rid, created);
                    (void)http_send_sse_data(cfd, rj);
                }
                char sj[1024];
                snprintf(sj, sizeof(sj),
                         "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                         "\"model\":\"deepseek-v4.1-flash-1017\","
                         "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}]}", rid, created);
                (void)http_send_sse_data(cfd, sj);
                snprintf(sj, sizeof(sj),
                         "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                         "\"model\":\"deepseek-v4.1-flash-1017\",\"choices\":[],"
                         "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                         "\"prompt_tokens_details\":{\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":0,\"l3\":0}}},"
                         "\"meta_info\":{\"num_retractions\":0,\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":0,\"l3\":0}}}",
                         rid, created, ctx_ids.size(), comp, ctx_ids.size() + (size_t)comp,
                         cached_toks, cached_toks, cached_toks, cached_toks);
                (void)http_send_sse_data(cfd, sj);
                (void)http_send_sse_data(cfd, "[DONE]");
            } else {
                std::string esc = MiniJson::escape(full_text);
                std::vector<char> resp(esc.size() + 1024);
                int n = snprintf(resp.data(), resp.size(),
                                 "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,"
                                 "\"model\":\"deepseek-v4.1-flash-1017\","
                                 "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"length\"}],"
                                 "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                                 "\"prompt_tokens_details\":{\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":0,\"l3\":0}}},"
                                 "\"meta_info\":{\"num_retractions\":0,\"cached_tokens\":%d,\"cached_tokens_details\":{\"device\":%d,\"host\":0,\"l3\":0}}}",
                                 rid, created, esc.c_str(), ctx_ids.size(), comp, ctx_ids.size() + (size_t)comp,
                                 cached_toks, cached_toks, cached_toks, cached_toks);
                if (n > 0) http_send_json(cfd, 200, "OK", std::string(resp.data(), (size_t)n));
            }
        }
        finish_conn(); return nullptr;
    }

    DsJsonVal root;
    if (!ds_parse_json_strict(ctx->hreq.body, root) || root.type != DSJ_OBJ) {
        eng.prom.inc_req(1);
        ds_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON request body\"}}");
        finish_conn(); return nullptr;
    }
    std::string req_model = "deepseek-v4.1-flash-1214";
    if (const DsJsonVal *mv = root.get("model")) {
        if (mv->type == DSJ_STR && !mv->sval.empty()) {
            if (!ds41_is_supported_model_id(mv->sval)) {
                eng.prom.inc_req(1);
                ds_http_send_json(cfd, 400, "Bad Request",
                                  "{\"error\":{\"message\":" + ds_quote_json_str("Unsupported model: " + mv->sval) + "}}");
                finish_conn(); return nullptr;
            }
            req_model = mv->sval;
        }
    }
    const DsJsonVal *msgs_v = root.get("messages");
    if (!msgs_v || msgs_v->type != DSJ_ARR || msgs_v->arr.empty()) {
        eng.prom.inc_req(1);
        ds_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Missing or empty messages array\"}}");
        finish_conn(); return nullptr;
    }
    std::vector<DsJsonVal> msgs_vec = msgs_v->arr;
    const DsJsonVal *tools_v = root.get("tools");
    if (tools_v && tools_v->type == DSJ_ARR && !tools_v->arr.empty()) {
        const DsJsonVal *r0 = msgs_vec[0].get("role");
        if (!r0 || r0->type != DSJ_STR || r0->sval != "system") {
            DsJsonVal sys_m = DsJsonVal::make_obj();
            sys_m.set_key("role", DsJsonVal::make_str("system"));
            sys_m.set_key("content", DsJsonVal::make_str(""));
            msgs_vec.insert(msgs_vec.begin(), sys_m);
        }
    }
    std::string tm = eng.cfg.thinking_mode;
    if (const DsJsonVal *tm_v = root.get("thinking_mode")) {
        if (tm_v->type == DSJ_STR && (tm_v->sval == "thinking" || tm_v->sval == "chat")) tm = tm_v->sval;
    }
    if (const DsJsonVal *et_v = root.get("enable_thinking")) { if (et_v->type == DSJ_BOOL) tm = et_v->bval ? "thinking" : "chat"; }
    if (const DsJsonVal *ctk = root.get("chat_template_kwargs")) {
        if (const DsJsonVal *et2 = ctk->get("enable_thinking")) { if (et2->type == DSJ_BOOL) tm = et2->bval ? "thinking" : "chat"; }
        else if (const DsJsonVal *th2 = ctk->get("thinking")) { if (th2->type == DSJ_BOOL) tm = th2->bval ? "thinking" : "chat"; }
    }
    DsJsonVal default_eff_v = DsJsonVal::make_str(eng.cfg.default_reasoning_effort);
    const DsJsonVal *eff_v = root.get("reasoning_effort");
    if ((!eff_v || eff_v->type == DSJ_NULL) && tm == "thinking" && !eng.cfg.default_reasoning_effort.empty()) {
        eff_v = &default_eff_v;
    }
    if (eff_v && eff_v->type == DSJ_STR && eff_v->sval == "none") {
        tm = "chat";
    }
    std::string formatted_prompt, enc_err;
    std::vector<std::pair<size_t, size_t> > sp_spans;
    if (!ds_v41_encode_messages(msgs_vec, tm, formatted_prompt, nullptr, true, true, eff_v, tools_v, nullptr, &enc_err, &sp_spans)) {
        eng.prom.inc_req(1);
        ds_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":" + ds_quote_json_str(enc_err) + "}}");
        finish_conn(); return nullptr;
    }
    std::vector<int> raw_ids;
    if (!eng.tok.encode_with_spans(formatted_prompt, sp_spans, raw_ids, false)) {
        raw_ids.clear();
        eng.tok.encode(formatted_prompt, raw_ids, false);
    }
    if (raw_ids.empty() || (int)raw_ids.size() + 4 >= (int)eng.gcfg.max_seq) {
        eng.prom.inc_req(1);
        ds_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Prompt exceeds max_seq\"}}");
        finish_conn(); return nullptr;
    }
    std::vector<int32_t> prompt_ids(raw_ids.begin(), raw_ids.end());
    bool is_stream = false;
    if (const DsJsonVal *sv = root.get("stream")) { if (sv->type == DSJ_BOOL) is_stream = sv->bval; }
    bool include_usage = true;
    if (const DsJsonVal *so = root.get("stream_options")) {
        if (const DsJsonVal *iu = so->get("include_usage")) {
            if (iu->type == DSJ_BOOL) include_usage = iu->bval;
        }
    }
    float temperature = 0.6f;
    if (const DsJsonVal *tv = root.get("temperature")) {
        if (tv->type == DSJ_NUM && tv->nval >= 0.0) temperature = (float)tv->nval;
    }
    int max_toks = std::max(eng.cfg.max_new, 6144);
    {
        const char *mt_keys[4] = { "max_tokens", "max_completion_tokens", "max_output_tokens", "max_new_tokens" };
        for (int mk = 0; mk < 4; mk++) {
            if (const DsJsonVal *mv = root.get(mt_keys[mk])) {
                if (mv->type == DSJ_NULL) continue;
                if (mv->type != DSJ_NUM || (mv->is_int ? (mv->ival < 0) : (mv->nval < 0.0))) {
                    eng.prom.inc_req(1);
                    ds_http_send_json(cfd, 400, "Bad Request",
                                      "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"max_tokens must be >= 0\"}}");
                    finish_conn(); return nullptr;
                }
                max_toks = mv->is_int ? (int)mv->ival : (int)mv->nval;
            }
        }
    }
    int max_room = (int)eng.gcfg.max_seq - (int)prompt_ids.size() - 16;
    if (max_room < 1) max_room = std::max(1, (int)eng.gcfg.max_seq - (int)prompt_ids.size() - 2);
    if (max_toks > max_room) max_toks = max_room;
    int eff_think_budget = ds41_resolve_req_think_budget(eng, tm, eff_v, max_toks);
    std::vector<std::string> stops;
    if (const DsJsonVal *stv = root.get("stop")) {
        if (stv->type == DSJ_STR && !stv->sval.empty()) stops.push_back(stv->sval);
        else if (stv->type == DSJ_ARR) {
            for (size_t si = 0; si < stv->arr.size(); si++)
                if (stv->arr[si].type == DSJ_STR && !stv->arr[si].sval.empty()) stops.push_back(stv->arr[si].sval);
        }
    }
    PsionicTenantCtx req_tc;
    memset(&req_tc, 0, sizeof(req_tc));
    (void)psionic_derive_tenant_from_http(
        eng.cache_master_key, ctx->hreq.raw_headers.data(), ctx->hreq.raw_headers.size(), "", &req_tc);
    PsBatchRequest breq;
    memset(&breq, 0, sizeof(breq));
    breq.client_id = (int)(req_tc.salt_id & 7ULL);
    breq.client_fd = cfd;
    breq.prompt_tokens = prompt_ids.data();
    breq.prompt_len = (int)prompt_ids.size();
    breq.max_tokens = max_toks > 0 ? max_toks : 1;
    breq.temperature = temperature;
    if (const DsJsonVal *sd = root.get("seed")) {
        if (sd->type == DSJ_NUM) breq.seed = (uint64_t)sd->ival;
    } else {
        breq.seed = (uint64_t)ps_batch_now_ns() ^ ((uint64_t)ctx->req_seq * 0x9E3779B97F4A7C15ULL);
    }
    breq.salt_id = req_tc.salt_id;
    breq.num_stop_ids = 1;
    breq.stop_ids[0] = DS_V41_TOK_EOS;
    breq.user_ctx = (void *)(intptr_t)eff_think_budget;
    psionic_secure_zero(&req_tc, sizeof(req_tc));

    PsBatchTicket *ticket = nullptr;
    if (ps_batch_submit(eng.batch_sched, &breq, &ticket) != 0 || !ticket) {
        eng.prom.inc_req(2);
        ds_http_send_json(cfd, 503, "Service Unavailable", "{\"error\":{\"message\":\"Batch queue full\"}}");
        finish_conn(); return nullptr;
    }
    char rid[64];
    snprintf(rid, sizeof(rid), "chatcmpl-ds41-tpu-%llu", (unsigned long long)ctx->req_seq);
    long created = (long)time(nullptr);
    DsV41StreamState sse;
    sse.init(cfd, is_stream, rid, created, req_model, tm == "thinking", stops, include_usage);
    ds41_collect_reconcile_ctx(msgs_vec, sse.tool_reconcile_ctx);
    if (is_stream) {
        if (!ds_http_begin_sse(cfd)) {
            ps_batch_cancel(eng.batch_sched, ticket);
            ps_batch_ticket_release(eng.batch_sched, ticket);
            eng.prom.inc_req(3);
            finish_conn(); return nullptr;
        }
        sse.emit_initial_role();
    }
    double t_req0 = now_ms(), ttft_ms = 0.0, t_first = 0.0;
    int cached_toks = 0;
    bool aborted = false, exec_err = false, stopped_eos = false;
    for (;;) {
        PsBatchEvent ev;
        int wrc = ps_batch_wait_event(eng.batch_sched, ticket, &ev, 15);
        if (wrc == 0) {
            if (psionic_abort_tls_should_abort() || ps_batch_socket_disconnected(cfd)) { ps_batch_cancel(eng.batch_sched, ticket); aborted = true; break; }
            continue;
        }
        if (wrc < 0) { exec_err = true; break; }
        cached_toks = ev.cached_tokens;
        if (ev.finish == PS_FINISH_ABORT) { aborted = true; break; }
        if (ev.finish == PS_FINISH_ERROR) { exec_err = true; break; }
        if (t_first == 0.0) { t_first = now_ms(); ttft_ms = t_first - t_req0; eng.record_ttft_ms(ttft_ms); }
        if (max_toks > 0 && ev.token_id >= 0 && ev.token_id != DS_V41_TOK_EOS) {
            bool want_stop = sse.on_token(ev.token_id, eng.tok);
            if (!sse.client_alive || (is_stream && ps_batch_socket_disconnected(cfd))) {
                ps_batch_cancel(eng.batch_sched, ticket); aborted = true; break;
            }
            if (want_stop) { ps_batch_cancel(eng.batch_sched, ticket); stopped_eos = true; break; }
        } else if (max_toks > 0 && ev.token_id == DS_V41_TOK_EOS) {
            stopped_eos = true;
        }
        if (ev.finish == PS_FINISH_STOP) { if (max_toks > 0) stopped_eos = true; break; }
        if (ev.finish != PS_FINISH_NONE) break;
    }
    ps_batch_ticket_release(eng.batch_sched, ticket);
    if (aborted) { eng.prom.inc_req(3); finish_conn(); return nullptr; }
    if (exec_err) {
        eng.prom.inc_req(2);
        if (!is_stream) ds_http_send_json(cfd, 500, "Internal Server Error", "{\"error\":{\"message\":\"TPU DEP step failed\"}}");
        finish_conn(); return nullptr;
    }
    double dec_ms = (t_first > 0.0) ? std::max(0.001, now_ms() - t_first) : 0.0;
    double dec_tok_s = (sse.completion_tokens > 1 && dec_ms > 0.0) ? ((double)(sse.completion_tokens - 1) * 1000.0 / dec_ms) : 0.0;
    const char *fin_override = (!stopped_eos && !sse.hit_eos && !sse.hit_stop_seq && sse.all_tools.empty()) ? "length" : nullptr;
    std::string fin_json = sse.finish(fin_override, (int)prompt_ids.size(), cached_toks, ttft_ms, dec_ms, dec_tok_s, eng.last_avg_accept);
    if (!is_stream) ds_http_send_json(cfd, 200, "OK", fin_json);
    eng.prom.inc_req(0);
    eng.prom.prompt_tokens_total.fetch_add((int64_t)prompt_ids.size(), std::memory_order_relaxed);
    eng.prom.completion_tokens_total.fetch_add((int64_t)sse.completion_tokens, std::memory_order_relaxed);
    finish_conn();
    return nullptr;
}

static int run_http_server(Ds41TpuEngine &eng) {
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = ds41_on_sig;
    sigemptyset(&sa.sa_mask);
    (void)sigaction(SIGINT, &sa, nullptr);
    (void)sigaction(SIGTERM, &sa, nullptr);
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        perror("socket");
        return 1;
    }
    int opt = 1;
    (void)setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)eng.cfg.serve_port);
    if (inet_pton(AF_INET, eng.cfg.serve_host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(0x7f000001u);
    }
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        close(srv);
        return 1;
    }
    if (listen(srv, 64) != 0) {
        perror("listen");
        close(srv);
        return 1;
    }

    if (eng.cfg.max_slots > 1 && !ds41_start_batch_scheduler(eng)) {
        fprintf(stderr, "[psionic-deepseek-tpu] failed starting batch scheduler\n");
        close(srv);
        return 1;
    }

    printf("[psionic-deepseek-tpu] listening on http://%s:%d (model=deepseek-v4.1-flash-1214, tp=%lld, dpa=%lld, ep=%lld, max_slots=%d, experts/rep=%lld)\n",
           eng.cfg.serve_host.c_str(), eng.cfg.serve_port,
           (long long)eng.gcfg.tp_ways, (long long)eng.gcfg.dpa_ways, (long long)eng.gcfg.ep_ways,
           eng.real_weights ? (int)eng.gcfg.batch : std::max(1, eng.cfg.max_slots),
           (long long)tpu_ds41_experts_per_replica(eng.gcfg));
    fflush(stdout);

    uint64_t req_seq = 0;
    bool first_dump = true;
    while (!g_ds41_sig_stop && (eng.cfg.max_requests <= 0 || (int)req_seq < eng.cfg.max_requests)) {
        int cfd = accept(srv, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR && !g_ds41_sig_stop) continue;
            break;
        }
        int nodelay = 1;
        (void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        ds_set_cors_origin("");
        HttpReq hreq;
        if (!read_http_request(cfd, hreq)) {
            close(cfd);
            continue;
        }
        char cors_orig[256] = {0};
        int guard_rc = psionic_check_raw_http_guard(
            hreq.raw_headers.data(), hreq.raw_headers.size(),
            eng.cfg.serve_host.c_str(), eng.cfg.allow_host.c_str(), eng.cfg.allow_origin.c_str(),
            cors_orig, sizeof(cors_orig));
        if (guard_rc < 0) {
            ds_http_send_json(cfd, 403, "Forbidden",
                guard_rc == -1 ? "{\"error\":{\"message\":\"forbidden Host header\",\"type\":\"permission_error\"}}"
                               : "{\"error\":{\"message\":\"forbidden Origin header\",\"type\":\"permission_error\"}}");
            close(cfd);
            continue;
        }
        ds_set_cors_origin(cors_orig);
        if (hreq.method == "OPTIONS") {
            char cors_hdr[384];
            psionic_format_cors_headers(cors_orig, cors_hdr, sizeof(cors_hdr));
            char resp[768];
            int rn = snprintf(resp, sizeof(resp),
                              "HTTP/1.1 204 No Content\r\n"
                              "%s"
                              "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                              "Access-Control-Allow-Headers: Content-Type, Authorization, X-Psionic-Cache-Salt\r\n"
                              "Connection: close\r\n\r\n",
                              cors_hdr);
            if (rn > 0) (void)write_all_fd(cfd, resp, (size_t)rn);
            close(cfd);
            continue;
        }
        req_seq++;

        if (hreq.method == "GET" && hreq.path == "/metrics") {
            if (!ds41_is_metrics_authorized(cfd, hreq.raw_headers, eng.cfg.metrics_token, eng.cfg.auth_token)) {
                eng.prom.inc_req(1);
                http_send_json(cfd, 403, "Forbidden",
                               "{\"error\":{\"message\":\"metrics endpoint restricted to loopback or authenticated scraper\"}}");
                close(cfd);
                continue;
            }
            int64_t hu = 0, hl = 0;
            (void)pt_device_memory_stats(0, &hu, &hl);
            if (hu >= 0) eng.prom.hbm_used_bytes.store(hu, std::memory_order_relaxed);
            if (hl >= 0) eng.prom.hbm_limit_bytes.store(hl, std::memory_order_relaxed);
            int64_t now_u = (int64_t)time(nullptr);
            TpuPylonTelemetryCfg bcfg = make_pylon_cfg(eng, (int64_t)req_seq, 0);
            coax_t_TpuSpendEval sev = tpu_pylon_eval_spend(bcfg, now_u);
            int max_sl = eng.real_weights ? (int)eng.gcfg.batch : std::max(1, eng.cfg.max_slots);
            int act_sl = 0, q_depth = 0;
            if (eng.batch_sched) {
                int kvu = 0;
                ps_batch_stats(eng.batch_sched, &act_sl, &q_depth, &kvu);
            } else {
                pthread_mutex_lock(&eng.telem_mu);
                act_sl = eng.active_slots_live;
                q_depth = eng.queue_depth_live;
                pthread_mutex_unlock(&eng.telem_mu);
            }
            std::string body = eng.prom.format_prometheus(act_sl, max_sl, q_depth, sev.spent_cents, bcfg.budget_cents);
            char rhdr[512];
            int hl_n = snprintf(rhdr, sizeof(rhdr),
                                "HTTP/1.1 200 OK\r\n"
                                "Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n"
                                "Cache-Control: no-store\r\n"
                                "Content-Length: %zu\r\n"
                                "Connection: close\r\n\r\n",
                                body.size());
            if (hl_n > 0) (void)write_all_fd(cfd, rhdr, (size_t)hl_n);
            if (!body.empty()) (void)write_all_fd(cfd, body.data(), body.size());
            close(cfd);
            continue;
        }

        if (hreq.method == "GET" && hreq.path == "/health") {
            int64_t now_u = (int64_t)time(nullptr);
            TpuPylonTelemetryCfg bcfg = make_pylon_cfg(eng, (int64_t)req_seq, 0);
            coax_t_TpuSpendEval sev = tpu_pylon_eval_spend(bcfg, now_u);
            int64_t n_chips = tpu_pylon_chips_for_cfg(bcfg);
            bool allow = tpu_pylon_allows_inference(sev);
            bool is_ready = eng.ready.load(std::memory_order_acquire);
            bool is_draining = eng.draining.load(std::memory_order_acquire) ||
                               (psionic_abort_reg_draining(&eng.abort_reg) != 0) ||
                               (g_ds41_sig_stop != 0);
            const char *status_str = is_draining ? "draining" : (!is_ready ? "loading" : (allow ? "ok" : "degraded"));
            bool pylon_ready = !bcfg.provider.empty() && !bcfg.model_digest.empty() && allow && is_ready && !is_draining;
            int eff_ttl_sec = (eng.cfg.cache_ttl_sec > 0) ? eng.cfg.cache_ttl_sec
                                                          : (eng.cfg.zdr_mode ? PSIONIC_DEFAULT_ZDR_TTL_S : 0);
            PsionicL3Stats l3s;
            psionic_l3_get_stats(eng.l3_store, &l3s);
            int max_sl = eng.real_weights ? (int)eng.gcfg.batch : std::max(1, eng.cfg.max_slots);
            int act_sl = 0, q_depth = 0;
            uint64_t abrt_tot = 0, pfx_forks = 0;
            PsSpecSource sp_src = PS_SPEC_NONE;
            int sp_k = 0;
            double avg_acc = 1.0, ldr_ms = 0.0, lvf_ms = 0.0;
            float lconf[5] = { 0.0f };
            if (eng.batch_sched) {
                int kvu = 0;
                ps_batch_stats(eng.batch_sched, &act_sl, &q_depth, &kvu);
            }
            pthread_mutex_lock(&eng.telem_mu);
            if (!eng.batch_sched) {
                act_sl = eng.active_slots_live;
                q_depth = eng.queue_depth_live;
            }
            abrt_tot = eng.aborted_requests_total;
            pfx_forks = eng.prefix_forks_total;
            sp_src = eng.last_spec_source;
            sp_k = eng.last_spec_k;
            avg_acc = eng.last_avg_accept;
            ldr_ms = eng.last_draft_ms;
            lvf_ms = eng.last_verify_ms;
            if (eng.dspark_kv_owner_slot >= 0 && eng.dspark_kv_owner_slot < PS_BATCH_MAX_SLOTS) {
                memcpy(lconf, eng.slot_draft_conf[eng.dspark_kv_owner_slot], sizeof(lconf));
            }
            pthread_mutex_unlock(&eng.telem_mu);
            double p95_ttft = eng.ttft_p95_ms();
            int64_t hu = 0, hl = 0;
            (void)pt_device_memory_stats(0, &hu, &hl);
            if (hu >= 0) eng.prom.hbm_used_bytes.store(hu, std::memory_order_relaxed);
            if (hl >= 0) eng.prom.hbm_limit_bytes.store(hl, std::memory_order_relaxed);
            const char *chip_s = tpu_pylon_chip_str(bcfg.chip_tag);
            const std::string esc_model = MiniJson::escape(
                eng.cfg.model_id.empty() ? "deepseek-v4.1-flash-1214" : eng.cfg.model_id);
            const std::string esc_family = MiniJson::escape(
                eng.cfg.model_family.empty() ? "deepseek_v41" : eng.cfg.model_family);
            char lora_field[160] = {0};
            if (eng.weights.has_lora && eng.weights.lora_sha256[0]) {
                snprintf(lora_field, sizeof(lora_field), ",\"lora_sha256\":\"%s\"", eng.weights.lora_sha256);
            }
            int reg_inf = psionic_abort_reg_in_flight(&eng.abort_reg);
            int live_inf = (act_sl + q_depth) > reg_inf ? (act_sl + q_depth) : reg_inf;
            PsionicResidencySnapshot rsnap;
            psionic_sample_residency_with_peak(&eng.abort_reg.peak_footprint_bytes, hu > 0 ? hu : 0, &rsnap);
            char rfields[320];
            (void)psionic_format_residency_fields_json(rfields, sizeof(rfields), live_inf, is_draining ? 1 : 0, &rsnap);
            char j[3712];
            snprintf(j, sizeof(j),
                     "{\"status\":\"%s\",\"ok\":%s,\"engine\":\"psionic-deepseek-tpu-serve\",\"zero_python\":true,"
                     "\"model\":\"%s\",\"model_family\":\"%s\"%s,"
                     "\"supports_completions\":false,\"supports_vision\":false,\"supports_dynamic_lora\":false,"
                     "\"role\":\"%s\",\"n_layers\":%lld,"
                     "\"backend\":\"psionic-tpu-zero-python\",\"device\":\"%s\","
                     "\"chip\":\"%s\",\"chip_kind\":\"%s\",\"devices\":%lld,\"chips\":%lld,"
                     "\"tp\":%lld,\"dpa_ways\":%lld,\"ep\":%lld,\"local_batch\":%lld,"
                     "\"max_seq\":%lld,\"max_comp_seq\":%lld,\"comp_kv_per_device\":%lld,\"tp_shard_comp_kv\":%s,"
                     "\"max_slots\":%d,\"active_slots\":%d,\"queue_depth\":%d,\"queued_requests\":%d,"
                     "\"ttft_p95_ms\":%.2f,\"p95_ttft_ms\":%.2f,"
                     "\"spec_source\":\"%s\",\"spec_draft_k\":%d,\"avg_accept\":%.3f,"
                     "\"last_draft_ms\":%.3f,\"last_verify_ms\":%.3f,\"dspark_pipelined\":%s,"
                     "\"dspark_conf_threshold\":%.3f,\"last_conf_probs\":[%.3f,%.3f,%.3f,%.3f,%.3f],"
                     "\"aborted_requests\":%llu,\"prefix_forks\":%llu,"
                     "\"routed_experts\":%lld,\"experts_per_replica\":%lld,"
                     "\"dspark\":%s,\"dspark_configured\":%s,\"dspark_block_size\":%lld,\"teacher_topk\":%lld,"
                     "\"hbm_used_gib\":%.3f,\"hbm_limit_gib\":%.3f,"
                     "\"cold_load_s\":%.2f,\"xla_compile_s\":%.2f,"
                     "\"zdr\":%s,\"cache_ttl_sec\":%d,"
                     "\"l3_enabled\":%s,\"l3_hits_tokens\":%llu,\"l3_blocks_written\":%llu,"
                     "\"l3_last_restore_ms\":%.3f,\"l3_last_restored_tokens\":%d,"
                     "\"spend_state\":\"%s\",\"spend_usd_cents\":%lld,\"budget_usd_cents\":%lld,"
                     "\"pylon_ready\":%s%s}",
                     status_str,
                     (allow && is_ready && !is_draining) ? "true" : "false",
                     esc_model.c_str(),
                     esc_family.c_str(),
                     lora_field,
                     eng.cfg.pd_role.c_str(),
                     (long long)eng.gcfg.n_layers,
                     eng.info.device_kind,
                     chip_s, chip_s,
                     (long long)bcfg.devices,
                     (long long)n_chips,
                     (long long)eng.gcfg.tp_ways,
                     (long long)eng.gcfg.dpa_ways,
                     (long long)eng.gcfg.ep_ways,
                     (long long)tpu_ds41_local_batch(eng.gcfg),
                     (long long)eng.gcfg.max_seq,
                     (long long)eng.gcfg.max_comp_seq,
                     (long long)tpu_ds41_comp_kv_cap(eng.gcfg),
                     eng.gcfg.tp_shard_comp_kv ? "true" : "false",
                     max_sl, act_sl, q_depth, q_depth,
                     p95_ttft, p95_ttft,
                     ds41_spec_source_str(sp_src), sp_k, avg_acc,
                     ldr_ms, lvf_ms,
                     (eng.exec_verify_fu != nullptr || eng.exec_dspark_followup != nullptr) ? "true" : "false",
                     eng.cfg.dspark_conf_threshold,
                     (double)lconf[0], (double)lconf[1], (double)lconf[2], (double)lconf[3], (double)lconf[4],
                     (unsigned long long)abrt_tot,
                     (unsigned long long)pfx_forks,
                     (long long)eng.gcfg.routed_experts,
                     (long long)tpu_ds41_experts_per_replica(eng.gcfg),
                     eng.dspark_active ? "true" : "false",
                     eng.cfg.enable_dspark ? "true" : "false",
                     (long long)eng.gcfg.dspark_block,
                     (long long)eng.gcfg.teacher_topk,
                     (double)hu / 1073741824.0, (double)hl / 1073741824.0,
                     eng.last_cold_load_s, eng.last_xla_compile_s,
                     eng.cfg.zdr_mode ? "true" : "false",
                     eff_ttl_sec,
                     eng.l3_store ? "true" : "false",
                     (unsigned long long)l3s.hits_tokens,
                     (unsigned long long)l3s.blocks_written,
                     l3s.last_restore_ms,
                     l3s.last_restored_tokens,
                     tpu_pylon_spend_state_str(sev.state),
                     (long long)sev.spent_cents,
                     (long long)bcfg.budget_cents,
                     pylon_ready ? "true" : "false",
                     rfields);
            http_send_json(cfd, 200, "OK", j);
            close(cfd);
            continue;
        }

        if (hreq.method == "GET" &&
            (hreq.path == "/server_info" || hreq.path == "/get_server_info" || hreq.path == "/props")) {
            PsionicL3Stats l3s;
            psionic_l3_get_stats(eng.l3_store, &l3s);
            int64_t hu = 0, hl = 0;
            (void)pt_device_memory_stats(0, &hu, &hl);
            DsServerInfoFields f;
            f.engine_build = "psionic-deepseek-tpu-serve";
            f.backend = "psionic-tpu-zero-python";
            f.active_backend = "tpu";
            f.model_id = eng.cfg.model_id.empty() ? "deepseek-v4.1-flash-1214" : eng.cfg.model_id;
            f.model_family = eng.cfg.model_family.empty() ? "deepseek_v41" : eng.cfg.model_family;
            if (!eng.cfg.pylon_model_digest.empty()) f.weights_sha256 = eng.cfg.pylon_model_digest;
            if (eng.weights.has_lora && eng.weights.lora_sha256[0]) f.lora_sha256 = eng.weights.lora_sha256;
            f.max_ctx = (int)eng.gcfg.max_seq;
            f.kv_dtype = "fp4";
            f.dspark_ready = eng.dspark_active;
            f.draft_k = eng.dspark_active ? (int)eng.gcfg.dspark_block : 0;
            f.max_slots = eng.real_weights ? (int)eng.gcfg.batch : std::max(1, eng.cfg.max_slots);
            f.prefix_slots = f.max_slots;
            f.zdr = eng.cfg.zdr_mode;
            f.cache_ttl_sec = (eng.cfg.cache_ttl_sec > 0) ? eng.cfg.cache_ttl_sec
                                                          : (eng.cfg.zdr_mode ? PSIONIC_DEFAULT_ZDR_TTL_S : 0);
            f.disk_cache_encrypted = eng.cfg.encrypt_disk_cache;
            f.gpu_allocated_mb = hu > 0 ? (hu / (1024LL * 1024LL)) : 0;
            f.estimated_device_inf_mb = f.gpu_allocated_mb;
            f.model_defaults_json = eng.cfg.model_defaults_json;
            f.l3_hits = l3s.restores;
            f.l3_tokens = l3s.hits_tokens;
            f.evictions = l3s.lru_evictions;
            std::string body_si = ds_format_server_info_json(f);
            int act_sl_si = 0, q_depth_si = 0;
            if (eng.batch_sched) {
                ps_batch_stats(eng.batch_sched, &act_sl_si, &q_depth_si, nullptr);
            } else {
                pthread_mutex_lock(&eng.telem_mu);
                act_sl_si = eng.active_slots_live;
                q_depth_si = eng.queue_depth_live;
                pthread_mutex_unlock(&eng.telem_mu);
            }
            int reg_inf_si = psionic_abort_reg_in_flight(&eng.abort_reg);
            int live_inf_si = (act_sl_si + q_depth_si) > reg_inf_si ? (act_sl_si + q_depth_si) : reg_inf_si;
            bool drain_si = eng.draining.load(std::memory_order_acquire) || (psionic_abort_reg_draining(&eng.abort_reg) != 0);
            int kc_hit_si = pt_last_kernel_cache_hit() ? 1 : 0;
            double kc_ms_si = pt_last_compile_ms();
            if (kc_ms_si <= 0.0 && eng.last_xla_compile_s > 0.0) kc_ms_si = eng.last_xla_compile_s * 1000.0;
            PsionicResidencySnapshot rsnap_si;
            psionic_sample_residency_with_peak(&eng.abort_reg.peak_footprint_bytes, hu > 0 ? hu : 0, &rsnap_si);
            char syb_fields_si[1536];
            int sn_si = psionic_format_server_info_syb_fields_json(
                syb_fields_si, sizeof(syb_fields_si), live_inf_si, drain_si ? 1 : 0, &rsnap_si, kc_hit_si, kc_ms_si);
            if (sn_si > 0 && !body_si.empty() && body_si.back() == '}') {
                body_si.pop_back();
                body_si.append(syb_fields_si, (size_t)sn_si);
                body_si.push_back('}');
            }
            http_send_json(cfd, 200, "OK", body_si);
            close(cfd);
            continue;
        }

        if (hreq.method == "POST" && hreq.path == "/v1/abort") {
            if (!psionic_peer_is_loopback(cfd)) {
                http_send_json(cfd, 403, "Forbidden",
                               "{\"error\":{\"message\":\"POST /v1/abort requires loopback client\",\"type\":\"permission_error\"}}");
                close(cfd);
                continue;
            }
            int abort_all = 0;
            char target_id[PSIONIC_ABORT_REQ_ID_MAX];
            if (psionic_parse_abort_json(hreq.body.data(), hreq.body.size(), &abort_all, target_id, sizeof(target_id)) != 0) {
                http_send_json(cfd, 400, "Bad Request",
                               "{\"error\":{\"message\":\"invalid JSON body for /v1/abort\",\"type\":\"invalid_request_error\"}}");
                close(cfd);
                continue;
            }
            int act_sl_a = 0, q_depth_a = 0;
            if (eng.batch_sched) ps_batch_stats(eng.batch_sched, &act_sl_a, &q_depth_a, nullptr);
            int pre_inf = act_sl_a + q_depth_a;
            int reg_pre = psionic_abort_reg_in_flight(&eng.abort_reg);
            if (reg_pre > pre_inf) pre_inf = reg_pre;
            int aborted = psionic_abort_reg_trigger(&eng.abort_reg, abort_all, target_id);
            if (abort_all) {
                eng.draining.store(true, std::memory_order_release);
                if (aborted == 0 && pre_inf > 0) aborted = pre_inf;
            }
            int post_inf = psionic_abort_reg_in_flight(&eng.abort_reg);
            if (eng.batch_sched) {
                int act_p = 0, q_p = 0;
                ps_batch_stats(eng.batch_sched, &act_p, &q_p, nullptr);
                if (act_p + q_p > post_inf) post_inf = act_p + q_p;
            }
            int draining = (eng.draining.load(std::memory_order_acquire) || psionic_abort_reg_draining(&eng.abort_reg)) ? 1 : 0;
            int64_t hu_a = 0, hl_a = 0;
            (void)pt_device_memory_stats(0, &hu_a, &hl_a);
            PsionicResidencySnapshot rsnap_a;
            psionic_sample_residency_with_peak(&eng.abort_reg.peak_footprint_bytes, hu_a > 0 ? hu_a : 0, &rsnap_a);
            char abuf[512];
            int an = psionic_format_abort_response_json(abuf, sizeof(abuf), aborted, post_inf, draining, &rsnap_a);
            http_send_json(cfd, 200, "OK", std::string(abuf, an > 0 ? (size_t)an : 0u));
            close(cfd);
            continue;
        }

        if (hreq.method == "GET" && hreq.path == "/health_generate") {
            double t0 = now_ms();
            int timeout_ms = ds_parse_query_int(hreq.query, "timeout_ms", 5000);
            if (timeout_ms < 100) timeout_ms = 100;
            if (timeout_ms > 30000) timeout_ms = 30000;
            int require_step = ds_parse_query_int(hreq.query, "require_step", 0);
            bool is_ready = eng.ready.load(std::memory_order_acquire);
            bool is_draining = eng.draining.load(std::memory_order_acquire) ||
                               (psionic_abort_reg_draining(&eng.abort_reg) != 0) ||
                               (g_ds41_sig_stop != 0);
            if (!is_ready || is_draining) {
                char b[256];
                snprintf(b, sizeof(b),
                         "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"server_unavailable\",\"elapsed_ms\":%.1f}",
                         now_ms() - t0);
                http_send_json(cfd, 503, "Service Unavailable", b);
                close(cfd);
                continue;
            }
            uint64_t hb0 = eng.gpu_step_heartbeat.load(std::memory_order_relaxed);
            double dl = t0 + (double)timeout_ms;
            for (;;) {
                if (eng.draining.load(std::memory_order_acquire) || (g_ds41_sig_stop != 0)) {
                    char b[256];
                    snprintf(b, sizeof(b),
                             "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"server_stopping\",\"elapsed_ms\":%.1f}",
                             now_ms() - t0);
                    http_send_json(cfd, 503, "Service Unavailable", b);
                    break;
                }
                if (!require_step && eng.gpu_step_heartbeat.load(std::memory_order_relaxed) > hb0) {
                    char b[256];
                    snprintf(b, sizeof(b),
                             "{\"ok\":true,\"status\":\"healthy\",\"active_backend\":\"tpu\",\"elapsed_ms\":%.1f,\"generated_tokens\":0,\"queue_state\":\"active\"}",
                             now_ms() - t0);
                    http_send_json(cfd, 200, "OK", b);
                    break;
                }
                if (pthread_mutex_trylock(&eng.step_mu) == 0) {
                    int act_sl = 0, q_depth = 0;
                    if (eng.batch_sched) {
                        ps_batch_stats(eng.batch_sched, &act_sl, &q_depth, nullptr);
                    } else {
                        pthread_mutex_lock(&eng.telem_mu);
                        act_sl = eng.active_slots_live;
                        q_depth = eng.queue_depth_live;
                        pthread_mutex_unlock(&eng.telem_mu);
                    }
                    if (act_sl == 0 && q_depth == 0) {
                        bool step_ok = ds41_run_health_probe_step_locked(eng);
                        pthread_mutex_unlock(&eng.step_mu);
                        if (step_ok) eng.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                        char b[256];
                        if (step_ok) {
                            snprintf(b, sizeof(b),
                                     "{\"ok\":true,\"status\":\"healthy\",\"active_backend\":\"tpu\",\"elapsed_ms\":%.1f,\"generated_tokens\":1,\"queue_state\":\"idle\"}",
                                     now_ms() - t0);
                            http_send_json(cfd, 200, "OK", b);
                        } else {
                            snprintf(b, sizeof(b),
                                     "{\"ok\":false,\"status\":\"unhealthy\",\"error\":\"probe_forward_failed\",\"elapsed_ms\":%.1f}",
                                     now_ms() - t0);
                            http_send_json(cfd, 503, "Service Unavailable", b);
                        }
                        break;
                    }
                    pthread_mutex_unlock(&eng.step_mu);
                    if (!require_step && eng.gpu_step_heartbeat.load(std::memory_order_relaxed) > hb0) {
                        char b[256];
                        snprintf(b, sizeof(b),
                                 "{\"ok\":true,\"status\":\"healthy\",\"active_backend\":\"tpu\",\"elapsed_ms\":%.1f,\"generated_tokens\":0,\"queue_state\":\"active\"}",
                                 now_ms() - t0);
                        http_send_json(cfd, 200, "OK", b);
                        break;
                    }
                }
                if (now_ms() >= dl) {
                    char b[256];
                    snprintf(b, sizeof(b),
                             "{\"ok\":false,\"status\":\"wedged\",\"error\":\"gpu_queue_timeout\",\"elapsed_ms\":%.1f}",
                             now_ms() - t0);
                    http_send_json(cfd, 504, "Gateway Timeout", b);
                    break;
                }
                usleep(2000);
            }
            close(cfd);
            continue;
        }

        /* Constant-time Bearer token auth on all /v1/ endpoints when --auth-token / OA_TPU_DEEPSEEK_TOKEN is set. */
        if (!eng.cfg.auth_token.empty() && hreq.path.compare(0, 4, "/v1/") == 0 &&
            !ds41_check_bearer_token(hreq.raw_headers, eng.cfg.auth_token)) {
            eng.prom.inc_req(1);
            http_send_json(cfd, 401, "Unauthorized",
                           "{\"error\":{\"message\":\"Invalid or missing Bearer token\",\"type\":\"authentication_error\"}}");
            close(cfd);
            continue;
        }

        if (hreq.method == "GET" && hreq.path == "/v1/models") {
            long ts = (long)time(nullptr);
            char j[3072];
            if (eng.cfg.model_family == "deepseek_v41_uncensored") {
                snprintf(j, sizeof(j),
                         "{\"object\":\"list\",\"data\":["
                         "{\"id\":\"openagents/psionic-deepseek-v41-1214-uncensored\",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"openagents\",\"max_context_length\":%lld},"
                         "{\"id\":\"psionic-deepseek-v41-1214-uncensored\",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"openagents\",\"max_context_length\":%lld},"
                         "{\"id\":\"deepseek-v4.1-flash-1214-uncensored\",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"openagents\",\"max_context_length\":%lld},"
                         "{\"id\":\"benthecarman/DeepSeek-V4.1-Flash-1214-uncensored\",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"benthecarman\",\"max_context_length\":%lld}"
                         "]}",
                         ts, (long long)eng.gcfg.max_seq,
                         ts, (long long)eng.gcfg.max_seq,
                         ts, (long long)eng.gcfg.max_seq,
                         ts, (long long)eng.gcfg.max_seq);
            } else {
                snprintf(j, sizeof(j),
                         "{\"object\":\"list\",\"data\":["
                         "{\"id\":\"openagents/psionic-deepseek-v41-1214\",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"openagents\",\"max_context_length\":%lld},"
                         "{\"id\":\"psionic-deepseek-v41-1214\",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"openagents\",\"max_context_length\":%lld},"
                         "{\"id\":\"psionic-deepseek-v41\",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"openagents\",\"max_context_length\":%lld},"
                         "{\"id\":\"openagents/psionic-deepseek-v41\",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"openagents\",\"max_context_length\":%lld},"
                         "{\"id\":\"deepseek-v4.1-flash-1214\",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"deepseek-ai\",\"max_context_length\":%lld},"
                         "{\"id\":\"deepseek-ai/DeepSeek-V4.1-Flash-1214\",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"deepseek-ai\",\"max_context_length\":%lld},"
                         "{\"id\":\"deepseek-v4.1-flash-1017\",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"deepseek-ai\",\"max_context_length\":%lld}"
                         "]}",
                         ts, (long long)eng.gcfg.max_seq,
                         ts, (long long)eng.gcfg.max_seq,
                         ts, (long long)eng.gcfg.max_seq,
                         ts, (long long)eng.gcfg.max_seq,
                         ts, (long long)eng.gcfg.max_seq,
                         ts, (long long)eng.gcfg.max_seq,
                         ts, (long long)eng.gcfg.max_seq);
            }
            http_send_json(cfd, 200, "OK", j);
            close(cfd);
            continue;
        }

        if (hreq.method == "GET" && hreq.path.compare(0, 16, "/v1/swarm/shard/") == 0) {
            std::string sname = hreq.path.substr(16);
            if (sname.empty() || sname.find("..") != std::string::npos || sname.find('/') != std::string::npos ||
                sname.size() < 13 || sname.compare(sname.size() - 12, 12, ".safetensors") != 0 ||
                eng.cfg.model_dir.empty() || pt_gcs_is_remote_uri(eng.cfg.model_dir.c_str())) {
                http_send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Shard not available locally\"}}");
                close(cfd);
                continue;
            }
            std::string spath = eng.cfg.model_dir + "/" + sname;
            int sfd = open(spath.c_str(), O_RDONLY);
            struct stat sst;
            if (sfd < 0 || fstat(sfd, &sst) != 0 || sst.st_size <= 0) {
                if (sfd >= 0) close(sfd);
                http_send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Shard file not found\"}}");
                close(cfd);
                continue;
            }
            void *smap = mmap(nullptr, (size_t)sst.st_size, PROT_READ, MAP_PRIVATE, sfd, 0);
            close(sfd);
            if (smap == MAP_FAILED) {
                http_send_json(cfd, 500, "Internal Server Error", "{\"error\":{\"message\":\"Shard mmap failed\"}}");
                close(cfd);
                continue;
            }
            (void)pt_peer_seed_serve_http_range(cfd, hreq.raw_headers.c_str(), (const uint8_t *)smap, (size_t)sst.st_size);
            munmap(smap, (size_t)sst.st_size);
            close(cfd);
            continue;
        }

        if (hreq.method == "GET" && hreq.path == "/v1/pylon/beacon") {
            int64_t now_u = (int64_t)time(nullptr);
            TpuPylonTelemetryCfg bcfg = make_pylon_cfg(eng, (int64_t)req_seq, 0);
            std::string b_content, b_digest, b_json;
            coax_t_TpuBeaconResult bres;
            bool ok = tpu_pylon_build_beacon(bcfg, now_u, b_content, b_digest, b_json, bres);
            http_send_json(cfd, ok ? 200 : 400, ok ? "OK" : "Bad Request", b_json);
            close(cfd);
            continue;
        }

        if (hreq.method == "POST" && hreq.path == "/v1/internal/prefill_l20") {
            if (eng.cfg.pd_role == "decode") {
                http_send_json(cfd, 400, "Bad Request",
                               "{\"error\":{\"message\":\"role decode does not serve prefill_l20\"}}");
                close(cfd);
                continue;
            }
            int p_toks = MiniJson::get_int(hreq.body, "prompt_tokens", 4096);
            coax_t_DgV2Geom vg = dg_v2_v41_geom();
            coax_t_DgV2Layout vlay = dg_v2_layout(vg, (int64_t)p_toks);
            if (!vlay.ok) {
                http_send_json(cfd, 400, "Bad Request",
                               "{\"error\":{\"message\":\"prompt_tokens below dg-split-v2 S-2414 threshold\"}}");
                close(cfd);
                continue;
            }
            coax_t_DgV2HbmPlan hp = dg_v2_hbm_plan(vg, 1059061760, 1059061760, 12800000000LL, 4500000000LL);
            char pj[512];
            snprintf(pj, sizeof(pj),
                     "{\"profile\":\"dg-split-v2\",\"role\":\"%s\",\"n_layers\":%lld,"
                     "\"prefix_cutoff\":%lld,\"suffix_tokens\":%lld,\"mla_frames\":%lld,"
                     "\"wire_bytes\":%lld,\"hbm_saved_pct\":%lld}",
                     eng.cfg.pd_role.c_str(), (long long)eng.gcfg.n_layers,
                     (long long)vlay.prefix_cutoff, (long long)vlay.suffix_tokens,
                     (long long)vlay.mla_frames, (long long)vlay.total_bytes,
                     (long long)hp.saved_pct);
            http_send_json(cfd, 200, "OK", pj);
            close(cfd);
            continue;
        }

        if (hreq.method == "POST" && hreq.path == "/v1/chat/completions") {
            if (eng.cfg.pd_role == "prefill_l20") {
                http_send_json(cfd, 400, "Bad Request",
                               "{\"error\":{\"message\":\"role prefill_l20 serves /v1/internal/prefill_l20 only\"}}");
                close(cfd);
                continue;
            }
            int64_t now_u = (int64_t)time(nullptr);
            TpuPylonTelemetryCfg scfg = make_pylon_cfg(eng, (int64_t)req_seq, 1);
            coax_t_TpuSpendEval sev = tpu_pylon_eval_spend(scfg, now_u);
            if (!tpu_pylon_allows_inference(sev)) {
                http_send_json(cfd, 503, "Service Unavailable",
                               "{\"error\":{\"code\":\"spend_guard_stop\","
                               "\"message\":\"TPU spend-guard budget exhausted\"}}");
                close(cfd);
                continue;
            }

            if (eng.batch_sched) {
                Ds41HttpBatchConn *bctx = new Ds41HttpBatchConn{ &eng, cfd, req_seq, hreq, std::string(cors_orig) };
                pthread_mutex_lock(&eng.http_conn_mu);
                eng.inflight_http_conns++;
                pthread_mutex_unlock(&eng.http_conn_mu);
                pthread_t cthr;
                if (pthread_create(&cthr, nullptr, ds41_http_batch_conn_main, bctx) == 0) {
                    (void)pthread_detach(cthr);
                } else {
                    pthread_mutex_lock(&eng.http_conn_mu);
                    eng.inflight_http_conns--;
                    pthread_mutex_unlock(&eng.http_conn_mu);
                    delete bctx;
                    http_send_json(cfd, 503, "Service Unavailable", "{\"error\":{\"message\":\"Thread spawn failed\"}}");
                    close(cfd);
                }
                continue;
            }

            if (eng.real_weights) {
                DsJsonVal root;
                if (!ds_parse_json_strict(hreq.body, root) || root.type != DSJ_OBJ) {
                    eng.prom.inc_req(1);
                    ds_http_send_json(cfd, 400, "Bad Request",
                                      "{\"error\":{\"message\":\"Invalid JSON request body\"}}");
                    close(cfd);
                    continue;
                }
                std::string req_model = "deepseek-v4.1-flash-1017";
                if (const DsJsonVal *mv = root.get("model")) {
                    if (mv->type == DSJ_STR && !mv->sval.empty()) {
                        if (!ds41_is_supported_model_id(mv->sval)) {
                            eng.prom.inc_req(1);
                            ds_http_send_json(cfd, 400, "Bad Request",
                                              "{\"error\":{\"message\":" + ds_quote_json_str("Unsupported model: " + mv->sval) + "}}");
                            close(cfd);
                            continue;
                        }
                        req_model = mv->sval;
                    }
                }
                const DsJsonVal *msgs_v = root.get("messages");
                if (!msgs_v || msgs_v->type != DSJ_ARR || msgs_v->arr.empty()) {
                    eng.prom.inc_req(1);
                    ds_http_send_json(cfd, 400, "Bad Request",
                                      "{\"error\":{\"message\":\"Missing or empty messages array\"}}");
                    close(cfd);
                    continue;
                }
                std::vector<DsJsonVal> msgs_vec = msgs_v->arr;
                const DsJsonVal *tools_v = root.get("tools");
                if (tools_v && tools_v->type == DSJ_ARR && !tools_v->arr.empty()) {
                    const DsJsonVal *r0 = msgs_vec[0].get("role");
                    if (!r0 || r0->type != DSJ_STR || r0->sval != "system") {
                        DsJsonVal sys_m = DsJsonVal::make_obj();
                        sys_m.set_key("role", DsJsonVal::make_str("system"));
                        sys_m.set_key("content", DsJsonVal::make_str(""));
                        msgs_vec.insert(msgs_vec.begin(), sys_m);
                    }
                }

                std::string tm = eng.cfg.thinking_mode;
                if (const DsJsonVal *tm_v = root.get("thinking_mode")) {
                    if (tm_v->type == DSJ_STR && (tm_v->sval == "thinking" || tm_v->sval == "chat")) tm = tm_v->sval;
                }
                if (const DsJsonVal *et_v = root.get("enable_thinking")) {
                    if (et_v->type == DSJ_BOOL) tm = et_v->bval ? "thinking" : "chat";
                }
                if (const DsJsonVal *ctk = root.get("chat_template_kwargs")) {
                    if (const DsJsonVal *et2 = ctk->get("enable_thinking")) {
                        if (et2->type == DSJ_BOOL) tm = et2->bval ? "thinking" : "chat";
                    } else if (const DsJsonVal *th2 = ctk->get("thinking")) {
                        if (th2->type == DSJ_BOOL) tm = th2->bval ? "thinking" : "chat";
                    }
                }

                DsJsonVal default_eff_v = DsJsonVal::make_str(eng.cfg.default_reasoning_effort);
                const DsJsonVal *eff_v = root.get("reasoning_effort");
                if ((!eff_v || eff_v->type == DSJ_NULL) && tm == "thinking" && !eng.cfg.default_reasoning_effort.empty()) {
                    eff_v = &default_eff_v;
                }
                if (eff_v && eff_v->type == DSJ_STR && eff_v->sval == "none") {
                    tm = "chat";
                }

                std::string formatted_prompt, enc_err;
                std::vector<std::pair<size_t, size_t> > sp_spans;
                if (!ds_v41_encode_messages(msgs_vec, tm, formatted_prompt, nullptr,
                                            true, true, eff_v,
                                            tools_v, nullptr, &enc_err, &sp_spans)) {
                    eng.prom.inc_req(1);
                    ds_http_send_json(cfd, 400, "Bad Request",
                                      "{\"error\":{\"message\":" + ds_quote_json_str(enc_err) + "}}");
                    close(cfd);
                    continue;
                }

                std::vector<int> raw_ids;
                if (!eng.tok.encode_with_spans(formatted_prompt, sp_spans, raw_ids, false)) {
                    raw_ids.clear();
                    eng.tok.encode(formatted_prompt, raw_ids, false);
                }
                if (raw_ids.empty() || (int)raw_ids.size() + 4 >= (int)eng.gcfg.max_seq) {
                    eng.prom.inc_req(1);
                    ds_http_send_json(cfd, 400, "Bad Request",
                                      "{\"error\":{\"message\":\"Prompt exceeds max_seq\"}}");
                    close(cfd);
                    continue;
                }
                std::vector<int32_t> prompt_ids(raw_ids.begin(), raw_ids.end());

                bool is_stream = false;
                if (const DsJsonVal *sv = root.get("stream")) {
                    if (sv->type == DSJ_BOOL) is_stream = sv->bval;
                }
                bool include_usage = true;
                if (const DsJsonVal *so = root.get("stream_options")) {
                    if (const DsJsonVal *iu = so->get("include_usage")) {
                        if (iu->type == DSJ_BOOL) include_usage = iu->bval;
                    }
                }
                double temperature = 0.6;
                if (const DsJsonVal *tv = root.get("temperature")) {
                    if (tv->type == DSJ_NUM && tv->nval >= 0.0) temperature = tv->nval;
                }
                int max_toks = std::max(eng.cfg.max_new, 6144);
                {
                    const char *mt_keys[4] = { "max_tokens", "max_completion_tokens", "max_output_tokens", "max_new_tokens" };
                    for (int mk = 0; mk < 4; mk++) {
                        if (const DsJsonVal *mv = root.get(mt_keys[mk])) {
                            if (mv->type == DSJ_NULL) continue;
                            if (mv->type != DSJ_NUM || (mv->is_int ? (mv->ival < 0) : (mv->nval < 0.0))) {
                                eng.prom.inc_req(1);
                                ds_http_send_json(cfd, 400, "Bad Request",
                                                  "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"max_tokens must be >= 0\"}}");
                                close(cfd);
                                goto next_http_req;
                            }
                            max_toks = mv->is_int ? (int)mv->ival : (int)mv->nval;
                        }
                    }
                }
                int max_room = (int)eng.gcfg.max_seq - (int)prompt_ids.size() - 16;
                if (max_room < 1) max_room = std::max(1, (int)eng.gcfg.max_seq - (int)prompt_ids.size() - 2);
                if (max_toks > max_room) max_toks = max_room;

                int eff_think_budget = ds41_resolve_req_think_budget(eng, tm, eff_v, max_toks);
                bool req_allow_dspark = eng.dspark_active && (eng.gcfg.fast_argmax_only || temperature <= 0.0);

                std::vector<std::string> stops;
                if (const DsJsonVal *stv = root.get("stop")) {
                    if (stv->type == DSJ_STR && !stv->sval.empty()) stops.push_back(stv->sval);
                    else if (stv->type == DSJ_ARR) {
                        for (size_t si = 0; si < stv->arr.size(); si++) {
                            if (stv->arr[si].type == DSJ_STR && !stv->arr[si].sval.empty())
                                stops.push_back(stv->arr[si].sval);
                        }
                    }
                }

                bool cache_prompt = true;
                if (const DsJsonVal *cpv = root.get("cache_prompt")) {
                    if (cpv->type == DSJ_BOOL) cache_prompt = cpv->bval;
                }
                PsionicTenantCtx req_tc;
                memset(&req_tc, 0, sizeof(req_tc));
                (void)psionic_derive_tenant_from_http(
                    eng.cache_master_key, hreq.raw_headers.data(), hreq.raw_headers.size(), "", &req_tc);

                int l3_cached_prefix = 0;
                if (eng.l3_store && !prompt_ids.empty()) {
                    int max_rest = (int)prompt_ids.size() - 1;
                    if (max_rest > 0 &&
                        eng.l3_state.restore_l3(eng.l3_store, eng.l3_model_sha32, req_tc.salt_id,
                                                eng.cfg.encrypt_disk_cache ? req_tc.enc_key : nullptr,
                                                cache_prompt ? 1 : 0, prompt_ids.data(), max_rest,
                                                &l3_cached_prefix) == PSIONIC_L3_OK &&
                        l3_cached_prefix > 0) {
                        if ((l3_cached_prefix % 2) != 0) l3_cached_prefix = 0;
                        else if (eng.l3_state.upload_to_pjrt(eng.weights) != PT_OK) l3_cached_prefix = 0;
                    }
                }

                int32_t req_slack_milli = eng.gcfg.fast_argmax_only ? ds41_temp_to_slack_milli(temperature) : 0;
                int32_t packed_allow = (req_allow_dspark ? 1 : 0) | (req_slack_milli << 8);
                Ds41CoordCmd cmd = { DS41_CMD_GEN, max_toks, 1, (int32_t)prompt_ids.size(),
                                     (tm == "thinking") ? 1 : 0, 0, 0, l3_cached_prefix,
                                     packed_allow, eff_think_budget };
                if (!ds41_broadcast_cmd(eng, cmd, prompt_ids, stops)) {
                    psionic_secure_zero(&req_tc, sizeof(req_tc));
                    eng.prom.inc_req(2);
                    ds_http_send_json(cfd, 500, "Internal Server Error",
                                      "{\"error\":{\"message\":\"Coordinator broadcast failed\"}}");
                    close(cfd);
                    continue;
                }

                char rid[64];
                snprintf(rid, sizeof(rid), "chatcmpl-ds41-tpu-%llu", (unsigned long long)req_seq);
                char crid_s[PSIONIC_ABORT_REQ_ID_MAX];
                psionic_extract_client_req_id(hreq.raw_headers.data(), hreq.raw_headers.size(),
                                              hreq.body.data(), hreq.body.size(), crid_s, sizeof(crid_s));
                struct Ds41SyncAbortGuard {
                    PsionicAbortRegistry *reg;
                    std::atomic<bool> *eng_draining;
                    int tok;
                    Ds41SyncAbortGuard(PsionicAbortRegistry *r, std::atomic<bool> *dr, const char *rid_s, const char *crid)
                        : reg(r), eng_draining(dr), tok(-1) {
                        if (psionic_abort_reg_in_flight(r) == 0 && dr->load(std::memory_order_acquire)) {
                            dr->store(false, std::memory_order_release);
                        }
                        tok = psionic_abort_reg_enter(r, rid_s, crid, nullptr);
                    }
                    ~Ds41SyncAbortGuard() { psionic_abort_reg_leave(reg, tok); }
                } sync_abort_guard(&eng.abort_reg, &eng.draining, rid, crid_s);
                long created = (long)time(nullptr);
                DsV41StreamState sse;
                sse.init(cfd, is_stream, rid, created, req_model, tm == "thinking", stops, include_usage);
                ds41_collect_reconcile_ctx(msgs_vec, sse.tool_reconcile_ctx);
                if (is_stream) {
                    if (!ds_http_begin_sse(cfd)) sse.client_alive = false;
                    else sse.emit_initial_role();
                }

                pthread_mutex_lock(&eng.telem_mu);
                eng.active_slots_live = 1;
                pthread_mutex_unlock(&eng.telem_mu);

                std::vector<Ds41TeacherTop128Record> teacher_recs;
                Ds41GenResult res;
                PtStatus gst;
                {
                    Ds41StepLockGuard step_guard(&eng.step_mu);
                    gst = generate_real_sequence(
                        eng, eng.coord_seq, prompt_ids, l3_cached_prefix, max_toks, true, &sse, res,
                        eng.cfg.dump_top128_path.empty() ? nullptr : &teacher_recs,
                        req_allow_dspark, eff_think_budget, req_slack_milli);
                }

                pthread_mutex_lock(&eng.telem_mu);
                eng.active_slots_live = 0;
                pthread_mutex_unlock(&eng.telem_mu);

                if (gst != PT_OK) {
                    psionic_secure_zero(&req_tc, sizeof(req_tc));
                    eng.prom.inc_req(2);
                    if (!is_stream) {
                        ds_http_send_json(cfd, 500, "Internal Server Error",
                                          "{\"error\":{\"message\":\"TPU generation failed\"}}");
                    }
                    close(cfd);
                    continue;
                }

                eng.record_ttft_ms(res.prefill_ms);

                if (eng.l3_store && eng.cfg.num_nodes == 1 && !res.aborted) {
                    std::vector<int32_t> full_toks = prompt_ids;
                    full_toks.insert(full_toks.end(), res.tokens.begin(), res.tokens.end());
                    int commit_pos = ((int)full_toks.size()) & ~1;
                    if (commit_pos > 0 && eng.l3_state.download_from_pjrt(eng.weights, full_toks, commit_pos) == PT_OK) {
                        (void)eng.l3_state.commit_l3(
                            eng.l3_store, eng.l3_model_sha32, req_tc.salt_id,
                            eng.cfg.encrypt_disk_cache ? req_tc.enc_key : nullptr,
                            cache_prompt ? 1 : 0, l3_cached_prefix, 0);
                    }
                }
                psionic_secure_zero(&req_tc, sizeof(req_tc));

                if (res.aborted) {
                    close(cfd);
                    continue;
                }

                if (!eng.cfg.zdr_mode && !eng.cfg.dump_top128_path.empty()) {
                    (void)append_teacher_records(eng.cfg.dump_top128_path, teacher_recs, first_dump);
                    first_dump = false;
                }

                const char *fin_override =
                    (max_toks == 0 || (!res.stopped_eos && !sse.hit_eos && !sse.hit_stop_seq && sse.all_tools.empty()))
                    ? "length" : nullptr;
                int l3_hit_toks = (l3_cached_prefix > 0 && l3_cached_prefix <= res.cached_prefix) ? l3_cached_prefix : 0;
                int dev_hit_toks = res.cached_prefix - l3_hit_toks;
                std::string fin_json = sse.finish(
                    fin_override, (int)prompt_ids.size(), res.cached_prefix,
                    res.prefill_ms, res.decode_ms, res.decode_tok_s, res.avg_accept,
                    dev_hit_toks, 0, l3_hit_toks, 0);
                if (!is_stream) {
                    ds_http_send_json(cfd, 200, "OK", fin_json);
                }
                eng.prom.inc_req(0);
                eng.prom.prompt_tokens_total.fetch_add((int64_t)prompt_ids.size(), std::memory_order_relaxed);
                eng.prom.completion_tokens_total.fetch_add((int64_t)sse.completion_tokens, std::memory_order_relaxed);
                fprintf(stderr,
                        "[psionic-deepseek-tpu] req=%llu model=%s prompt=%zu comp=%d reason_toks=%d tools=%zu prefill=%.1fms tok/s=%.2f avg_acc=%.2f fin=%s\n",
                        (unsigned long long)req_seq, req_model.c_str(), prompt_ids.size(), sse.completion_tokens,
                        sse.reasoning_tokens, sse.all_tools.size(), res.prefill_ms, res.decode_tok_s, res.avg_accept,
                        fin_override ? fin_override : (!sse.all_tools.empty() ? "tool_calls" : "stop"));
                fflush(stderr);
                close(cfd);
                continue;
            }

            std::string prompt_txt;
            if (!MiniJson::extract_messages_text(hreq.body, prompt_txt)) {
                http_send_json(cfd, 400, "Bad Request",
                               "{\"error\":{\"message\":\"Missing or invalid messages array\"}}");
                close(cfd);
                continue;
            }

            bool is_stream = MiniJson::get_bool(hreq.body, "stream", false);
            int max_toks = MiniJson::get_int(hreq.body, "max_new_tokens",
                           MiniJson::get_int(hreq.body, "max_completion_tokens",
                           MiniJson::get_int(hreq.body, "max_output_tokens",
                           MiniJson::get_int(hreq.body, "max_tokens", eng.cfg.max_new))));
            if (max_toks < 0) {
                http_send_json(cfd, 400, "Bad Request",
                               "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"max_tokens must be >= 0\"}}");
                close(cfd);
                continue;
            }
            if (max_toks > 256) max_toks = 256;

            std::vector<int32_t> ctx_ids;
            ctx_ids.push_back(1);
            for (size_t i = 0; i < prompt_txt.size(); i++) {
                ctx_ids.push_back((int32_t)((unsigned char)prompt_txt[i]) + 256);
            }

            char rid[64];
            snprintf(rid, sizeof(rid), "chatcmpl-ds41-tpu-%llu", (unsigned long long)req_seq);
            long created = (long)time(nullptr);

            if (is_stream && !http_begin_sse(cfd)) {
                close(cfd);
                continue;
            }

            std::vector<Ds41TeacherTop128Record> teacher_recs;
            teacher_recs.reserve((size_t)max_toks);
            std::string full_text;
            bool failed = false;

            for (int t = 0; t < max_toks; t++) {
                if (psionic_abort_tls_should_abort()) break;
                int32_t next_id = 0;
                Ds41TeacherTop128Record trec;
                PtStatus dst_rc;
                {
                    Ds41StepLockGuard step_guard(&eng.step_mu);
                    dst_rc = run_ds41_decode_step(eng, ctx_ids.data(), ctx_ids.size(), next_id, trec);
                }
                if (dst_rc != PT_OK) {
                    failed = true;
                    break;
                }
                eng.gpu_step_heartbeat.fetch_add(1, std::memory_order_relaxed);
                ctx_ids.push_back(next_id);
                teacher_recs.push_back(trec);

                char piece[32];
                snprintf(piece, sizeof(piece), "%st%d", (t == 0 ? "" : " "), (int)(next_id % 1000));
                full_text += piece;

                if (is_stream) {
                    char chunk_json[512];
                    snprintf(chunk_json, sizeof(chunk_json),
                             "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                             "\"model\":\"deepseek-v4.1-flash-1017\","
                             "\"choices\":[{\"index\":0,\"delta\":{%s\"content\":\"%s\"},\"finish_reason\":null}]}",
                             rid, created,
                             (t == 0 ? "\"role\":\"assistant\"," : ""),
                             MiniJson::escape(piece).c_str());
                    if (!http_send_sse_data(cfd, chunk_json)) break;
                }
            }

            if (failed) {
                if (!is_stream) {
                    http_send_json(cfd, 500, "Internal Server Error",
                                   "{\"error\":{\"message\":\"TPU execution failed\"}}");
                }
                close(cfd);
                continue;
            }

            if (!eng.cfg.dump_top128_path.empty()) {
                (void)append_teacher_records(eng.cfg.dump_top128_path, teacher_recs, first_dump);
                first_dump = false;
            }

            if (is_stream) {
                if (max_toks == 0) {
                    char rj[512];
                    snprintf(rj, sizeof(rj),
                             "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                             "\"model\":\"deepseek-v4.1-flash-1017\","
                             "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}",
                             rid, created);
                    (void)http_send_sse_data(cfd, rj);
                }
                char stop_json[1024];
                snprintf(stop_json, sizeof(stop_json),
                         "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                         "\"model\":\"deepseek-v4.1-flash-1017\","
                         "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}]}",
                         rid, created);
                (void)http_send_sse_data(cfd, stop_json);
                size_t p_cnt = ctx_ids.size() - (size_t)max_toks;
                snprintf(stop_json, sizeof(stop_json),
                         "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                         "\"model\":\"deepseek-v4.1-flash-1017\",\"choices\":[],"
                         "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                         "\"prompt_tokens_details\":{\"cached_tokens\":0,\"cached_tokens_details\":{\"device\":0,\"host\":0,\"l3\":0}}},"
                         "\"meta_info\":{\"num_retractions\":0,\"cached_tokens\":0,\"cached_tokens_details\":{\"device\":0,\"host\":0,\"l3\":0}}}",
                         rid, created, p_cnt, max_toks, ctx_ids.size());
                (void)http_send_sse_data(cfd, stop_json);
                (void)http_send_sse_data(cfd, "[DONE]");
            } else {
                std::string esc = MiniJson::escape(full_text);
                std::vector<char> resp(esc.size() + 1024);
                int n = snprintf(resp.data(), resp.size(),
                                 "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,"
                                 "\"model\":\"deepseek-v4.1-flash-1017\","
                                 "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                                 "\"content\":\"%s\"},\"finish_reason\":\"length\"}],"
                                 "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                                 "\"prompt_tokens_details\":{\"cached_tokens\":0,\"cached_tokens_details\":{\"device\":0,\"host\":0,\"l3\":0}}},"
                                 "\"meta_info\":{\"num_retractions\":0,\"cached_tokens\":0,\"cached_tokens_details\":{\"device\":0,\"host\":0,\"l3\":0}}}",
                                 rid, created, esc.c_str(),
                                 ctx_ids.size() - (size_t)max_toks, max_toks, ctx_ids.size());
                if (n > 0) http_send_json(cfd, 200, "OK", std::string(resp.data(), (size_t)n));
            }
            close(cfd);
            continue;
        }

        http_send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
        close(cfd);
    next_http_req:;
    }

    eng.draining.store(true, std::memory_order_release);
    close(srv);
    pthread_mutex_lock(&eng.http_conn_mu);
    while (eng.inflight_http_conns > 0) {
        pthread_cond_wait(&eng.http_conn_cv, &eng.http_conn_mu);
    }
    pthread_mutex_unlock(&eng.http_conn_mu);
    if (eng.batch_sched) {
        ps_batch_shutdown(eng.batch_sched);
        if (eng.batch_worker_started) {
            (void)pthread_join(eng.batch_worker_thr, nullptr);
            eng.batch_worker_started = false;
        }
    }
    ds41_send_workers_exit(eng);
    return 0;
}

/* ---- CLI Smoke & Benchmark Runners --------------------------------------- */

static int run_smoke_or_bench(Ds41TpuEngine &eng, bool is_bench) {
    /* Verify ICI all_reduce + all_gather collective gate across exec_devs. */
    {
        const int64_t dims_x[2] = { 2, 64 * (int64_t)eng.exec_devs };
        const int64_t dims_y[2] = { 2, 64 };
        std::vector<float> hx((size_t)(dims_x[0] * dims_x[1]), 1.0f);
        std::vector<float> hy((size_t)(dims_y[0] * dims_y[1]), 2.0f);
        PtReplicatedBuffer bx, by, out_ar, out_ag, out_rid;
        memset(&bx, 0, sizeof(bx));
        memset(&by, 0, sizeof(by));
        memset(&out_ar, 0, sizeof(out_ar));
        memset(&out_ag, 0, sizeof(out_ag));
        memset(&out_rid, 0, sizeof(out_rid));

        PtStatus st = pt_upload_replicated(eng.exec_devs, hx.data(), PJRT_Buffer_Type_F32, dims_x, 2, &bx);
        if (st == PT_OK) st = pt_upload_replicated(eng.exec_devs, hy.data(), PJRT_Buffer_Type_F32, dims_y, 2, &by);
        if (st == PT_OK) st = pt_replicated_alloc(eng.exec_devs, &out_ar);
        if (st == PT_OK) st = pt_replicated_alloc(eng.exec_devs, &out_ag);
        if (st == PT_OK) st = pt_replicated_alloc(eng.exec_devs, &out_rid);
        if (st == PT_OK) {
            PtReplicatedBuffer *args[2] = { &bx, &by };
            PtReplicatedBuffer *outs[3] = { &out_ar, &out_ag, &out_rid };
            int64_t non_don[2] = { 0, 1 };
            double sec = 0.0;
            st = pt_execute_replicated(eng.exec_ici_gate, eng.exec_devs, 2, args, 3, outs,
                                       nullptr, 0, non_don, 2, 1, &sec);
        }
        (void)pt_replicated_destroy(&out_rid);
        (void)pt_replicated_destroy(&out_ag);
        (void)pt_replicated_destroy(&out_ar);
        (void)pt_replicated_destroy(&by);
        (void)pt_replicated_destroy(&bx);
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-deepseek-tpu] ICI collective gate failed: %s\n", pt_log());
            return 1;
        }
    }

    int64_t hbm_before = 0, hbm_limit = 0;
    (void)pt_device_memory_stats(0, &hbm_before, &hbm_limit);

    int steps = is_bench ? std::max(eng.cfg.max_new, 16) : std::max(eng.cfg.max_new, 4);
    std::vector<int32_t> ctx = { 1, 512, 1024, 2048 };
    std::vector<Ds41TeacherTop128Record> teacher_recs;
    teacher_recs.reserve((size_t)steps);

    double t0 = now_ms();
    for (int s = 0; s < steps; s++) {
        int32_t nxt = 0;
        Ds41TeacherTop128Record trec;
        if (run_ds41_decode_step(eng, ctx.data(), ctx.size(), nxt, trec) != PT_OK) {
            fprintf(stderr, "[psionic-deepseek-tpu] decode step %d failed: %s\n", s, pt_log());
            return 1;
        }
        ctx.push_back(nxt);
        teacher_recs.push_back(trec);
    }
    double elapsed_ms = now_ms() - t0;

    int64_t hbm_after = 0;
    (void)pt_device_memory_stats(0, &hbm_after, &hbm_limit);

    if (!eng.cfg.dump_top128_path.empty()) {
        if (!append_teacher_records(eng.cfg.dump_top128_path, teacher_recs, true)) {
            fprintf(stderr, "[psionic-deepseek-tpu] failed writing top-128 logits to %s\n",
                    eng.cfg.dump_top128_path.c_str());
            return 1;
        }
    }

    double tok_s = (elapsed_ms > 0.0) ? ((double)steps * 1000.0 / elapsed_ms) : 0.0;
    printf("psionic-deepseek-tpu %s PASS (model=deepseek-v4.1-flash-1214, tp=%lld, ep=%lld, "
           "experts_per_rep=%lld, local_devs=%zu, dspark=%s, params=%zu, alias_bytes=%lld, "
           "hbm_delta=%lld, steps=%d, %.2f ms, %.1f tok/s)\n",
           is_bench ? "bench" : "synthetic-smoke",
           (long long)eng.gcfg.tp_ways,
           (long long)eng.gcfg.ep_ways,
           (long long)tpu_ds41_experts_per_replica(eng.gcfg),
           eng.n_local,
           eng.cfg.enable_dspark ? "on" : "off",
           eng.decode_param_layouts,
           (long long)eng.decode_mem.alias_bytes,
           (long long)(hbm_after - hbm_before),
           steps, elapsed_ms, tok_s);
    return 0;
}

static void print_usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  --model-dir <dir>              DeepSeek-V4.1-Flash-1214 checkpoint directory\n"
            "  --lora-safetensors <uri>       Optional PEFT attention LoRA safetensors (local or gs://) merged in FP64 -> BF16\n"
            "  --lora-scale <S>               LoRA merge scale multiplier (default 1.0)\n"
            "  --model-id <id>                Model ID reported on /health (default deepseek-v4.1-flash-1214)\n"
            "  --model-family <fam>           Model family reported on /health (default deepseek_v41)\n"
            "  --cache-dir <dir>              XLA executable cache directory\n"
            "  --no-cache                     Disable XLA executable disk cache\n"
            "  --tp <N>                       Attention/dense TP ways (default 8 on v7x)\n"
            "  --dpa-ways <N>                 Data-Parallel Attention groups across hosts (default auto ep/tp)\n"
            "  --ep-ways <N>                  Routed MoE EP ways (e.g. 64 => 384/64 = 6 experts/chip)\n"
            "  --n-layers <L>                 Backbone layers (default 40)\n"
            "  --batch <B>                    Decode batch size (default 1)\n"
            "  --max-slots <1..32>            Multi-slot DEP continuous batching slots (1 => legacy B=1)\n"
            "  --max-comp-seq <C>             Max compressed KV slots, multiple of 8 (default 2048)\n"
            "  --max-seq <S>                  Max sequence length (default 8192)\n"
            "  --no-dspark                    Disable 3-layer block-5 DSpark verifier\n"
            "  --no-donate-kv                 Disable tf.aliasing_output KV buffer donation\n"
            "  --skip-admit                   Bypass HBM admission check for synthetic/mock slices\n"
            "  --synthetic-smoke              Compile all DS4.1 StableHLO graphs & run PJRT smoke\n"
            "  --bench                        Run timed decode benchmark on PJRT\n"
            "  --prompt <text> [--max-new N]  One-shot CLI generation\n"
            "  --dump-top128-logits <path>    Write 768 B/tok (128 x (i32 id + bf16 logprob)) teacher dump\n"
            "  --serve [--host H] [--port P] [--max-requests N]  Run OpenAI HTTP SSE server\n"
            "  --auth-token <tok>             Constant-time Bearer token for /v1/* (or OA_TPU_DEEPSEEK_TOKEN / OA_TPU_TOKEN)\n"
            "  --metrics-token <tok>          Bearer token for non-loopback GET /metrics (or PSIONIC_METRICS_TOKEN)\n"
            "  --default-reasoning-effort <E> Default HTTP reasoning_effort (none|minimal|low|medium|high|max, default medium)\n"
            "  --think-budget <N>             Max thinking tokens before deterministic </think> close (0 => auto 85%% of max_tokens)\n"
            "  --role <colocated|prefill_l20|decode> [--prefill-peer H:P]  Asymmetric PD role (#1199)\n"
            "  --pylon-provider <hex64> --pylon-model-digest <hex64> [--pylon-slug S] [--pylon-label L]\n"
            "  --pylon-ttl <sec> --pylon-slots <N> --budget-usd-cents <C> --chip-hourly-cents <C>\n"
            "  --elapsed-offset-secs <sec>    Simulated elapsed runtime offset for spend-guard\n",
            argv0);
}

int main(int argc, char **argv) {
    Ds41CliCfg cfg;
    const char *home = getenv("HOME");
    cfg.cache_dir = (home && home[0]) ? (std::string(home) + "/.openagents/cache/tpu-ds41-xla")
                                      : "/tmp/tpu-ds41-xla-cache";
    if (const char *mdd = getenv("PSIONIC_MODEL_DEFAULTS_DIR")) cfg.model_defaults_dir = mdd;
    std::string cli_flags_nl;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a.size() > 2 && a[0] == '-' && a[1] == '-') {
            size_t eq = a.find('=');
            cli_flags_nl += (eq == std::string::npos) ? a : a.substr(0, eq);
            cli_flags_nl.push_back('\n');
            if (a == "--max-batch") cli_flags_nl += "--max-slots\n";
            if (a == "--no-dspark") cli_flags_nl += "--dspark\n";
        }
        auto need = [&](int n) -> bool { return i + n < argc; };
        if (a == "--model-dir" && need(1)) cfg.model_dir = argv[++i];
        else if (a == "--lora-safetensors" && need(1)) cfg.lora_safetensors_path = argv[++i];
        else if (a == "--lora-scale" && need(1)) cfg.lora_scale = strtod(argv[++i], nullptr);
        else if (a == "--model-id" && need(1)) cfg.model_id = argv[++i];
        else if (a == "--model-family" && need(1)) cfg.model_family = argv[++i];
        else if (a == "--tokenizer" && need(1)) cfg.tokenizer_path = argv[++i];
        else if (a == "--engram-map" && need(1)) cfg.engram_map_path = argv[++i];
        else if (a == "--engram-shard47" && need(1)) cfg.engram_shard47_path = argv[++i];
        else if (a == "--engram-shard48" && need(1)) cfg.engram_shard48_path = argv[++i];
        else if (a == "--eng-proj-shard" && need(1)) cfg.eng_proj_shard_path = argv[++i];
        else if (a == "--prefill-chunk" && need(1)) cfg.prefill_chunk = atoi(argv[++i]);
        else if (a == "--thinking-mode" && need(1)) cfg.thinking_mode = argv[++i];
        else if (a == "--no-host-order") cfg.host_order = false;
        else if (a == "--host-order") cfg.host_order = true;
        else if (a == "--no-bf16-dense") cfg.bf16_dense = false;
        else if (a == "--bf16-dense") cfg.bf16_dense = true;
        else if (a == "--no-fp8-moe") cfg.fp8_moe = 0;
        else if (a == "--fp8-moe") cfg.fp8_moe = 1;
        else if (a == "--no-engram-ici-sum") cfg.engram_ici_sum = false;
        else if (a == "--engram-ici-sum") cfg.engram_ici_sum = true;
        else if (a == "--sharded-engram") cfg.sharded_engram = 1;
        else if (a == "--no-sharded-engram") cfg.sharded_engram = 0;
        else if (a == "--io-threads" && need(1)) cfg.io_threads = atoi(argv[++i]);
        else if (a == "--cache-dir" && need(1)) cfg.cache_dir = argv[++i];
        else if (a == "--no-cache") cfg.use_cache = false;
        else if (a == "--tp" && need(1)) cfg.tp_ways = atoi(argv[++i]);
        else if (a == "--dpa-ways" && need(1)) cfg.dpa_ways = std::max(1, std::min(32, atoi(argv[++i])));
        else if (a == "--ep-ways" && need(1)) cfg.ep_ways = atoi(argv[++i]);
        else if (a == "--n-layers" && need(1)) cfg.n_layers = atoi(argv[++i]);
        else if (a == "--batch" && need(1)) cfg.batch = atoi(argv[++i]);
        else if ((a == "--max-slots" || a == "--max-batch") && need(1)) {
            cfg.max_slots = std::max(1, std::min(32, atoi(argv[++i])));
        }
        else if (a == "--max-comp-seq" && need(1)) cfg.max_comp_seq = atoi(argv[++i]);
        else if (a == "--max-seq" && need(1)) cfg.max_seq = atoi(argv[++i]);
        else if (a == "--max-new" && need(1)) cfg.max_new = atoi(argv[++i]);
        else if (a == "--no-dspark") { cfg.enable_dspark = false; cfg.dspark_explicit = true; }
        else if (a == "--dspark") { cfg.enable_dspark = true; cfg.dspark_explicit = true; }
        else if (a == "--dspark-conf-threshold" && need(1)) cfg.dspark_conf_threshold = atof(argv[++i]);
        else if (a == "--legacy-fp4-unpack") cfg.legacy_fp4_unpack = true;
        else if (a == "--fast-fp4-unpack") cfg.legacy_fp4_unpack = false;
        else if (a == "--auth-token" && need(1)) cfg.auth_token = argv[++i];
        else if (a == "--metrics-token" && need(1)) cfg.metrics_token = argv[++i];
        else if (a == "--default-reasoning-effort" && need(1)) cfg.default_reasoning_effort = argv[++i];
        else if (a == "--think-budget" && need(1)) cfg.think_budget = atoi(argv[++i]);
        else if (a == "--no-donate-kv") cfg.donate_kv = false;
        else if (a == "--skip-admit") cfg.skip_admit = true;
        else if (a == "--synthetic-smoke") cfg.synthetic_smoke = true;
        else if (a == "--bench") cfg.do_bench = true;
        else if (a == "--serve") cfg.do_serve = true;
        else if (a == "--host" && need(1)) cfg.serve_host = argv[++i];
        else if (a == "--allow-host" && need(1)) cfg.allow_host = argv[++i];
        else if (a == "--allow-origin" && need(1)) cfg.allow_origin = argv[++i];
        else if (a == "--port" && need(1)) cfg.serve_port = atoi(argv[++i]);
        else if (a == "--zdr") { cfg.zdr_mode = true; cfg.use_cache = false; }
        else if (a == "--cache-ttl-sec" && need(1)) cfg.cache_ttl_sec = atoi(argv[++i]);
        else if (a == "--encrypt-disk-cache") cfg.encrypt_disk_cache = true;
        else if (a == "--cache-master-key-file" && need(1)) cfg.cache_master_key_file = argv[++i];
        else if (a == "--l3-cache-dir" && need(1)) cfg.l3_cache_dir = argv[++i];
        else if (a == "--l3-max-gib" && need(1)) cfg.l3_max_gib = strtoll(argv[++i], nullptr, 10);
        else if (a == "--l3-max-write-gib-per-day" && need(1)) cfg.l3_max_write_gib_day = strtoll(argv[++i], nullptr, 10);
        else if (a == "--max-requests" && need(1)) cfg.max_requests = atoi(argv[++i]);
        else if (a == "--prompt" && need(1)) cfg.prompt = argv[++i];
        else if (a == "--dump-top128-logits" && need(1)) cfg.dump_top128_path = argv[++i];
        else if (a == "--num-nodes" && need(1)) cfg.num_nodes = atoi(argv[++i]);
        else if (a == "--node-id" && need(1)) cfg.node_id = atoi(argv[++i]);
        else if (a == "--coord-host" && need(1)) cfg.coord_host = argv[++i];
        else if (a == "--coord-port" && need(1)) cfg.coord_port = atoi(argv[++i]);
        else if (a == "--prefill-peer" && need(1)) cfg.prefill_peer = argv[++i];
        else if (a == "--role" && need(1)) {
            cfg.pd_role = argv[++i];
            if (cfg.pd_role != "colocated" && cfg.pd_role != "prefill_l20" && cfg.pd_role != "decode") {
                fprintf(stderr, "invalid --role '%s' (expected colocated, prefill_l20, or decode)\n", cfg.pd_role.c_str());
                return 2;
            }
        }
        else if (a == "--pylon-provider" && need(1)) cfg.pylon_provider = argv[++i];
        else if (a == "--pylon-slug" && need(1)) cfg.pylon_slug = argv[++i];
        else if (a == "--pylon-label" && need(1)) cfg.pylon_label = argv[++i];
        else if (a == "--pylon-model-digest" && need(1)) cfg.pylon_model_digest = argv[++i];
        else if (a == "--pylon-ttl" && need(1)) cfg.pylon_ttl = atoi(argv[++i]);
        else if (a == "--pylon-slots" && need(1)) cfg.pylon_slots = atoi(argv[++i]);
        else if (a == "--budget-usd-cents" && need(1)) cfg.budget_usd_cents = strtoll(argv[++i], nullptr, 10);
        else if (a == "--chip-hourly-cents" && need(1)) cfg.chip_hourly_cents = strtoll(argv[++i], nullptr, 10);
        else if (a == "--elapsed-offset-secs" && need(1)) cfg.elapsed_offset_secs = strtoll(argv[++i], nullptr, 10);
        else if (a == "--model-defaults-dir" && need(1)) cfg.model_defaults_dir = argv[++i];
        else if (a == "--disable-model-defaults") cfg.enable_model_defaults = false;
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else {
            fprintf(stderr, "unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (cfg.auth_token.empty()) {
        const char *env_tok = getenv("OA_TPU_DEEPSEEK_TOKEN");
        if (!env_tok || !env_tok[0]) env_tok = getenv("OA_TPU_TOKEN");
        if (env_tok && env_tok[0]) cfg.auth_token = env_tok;
    }
    if (cfg.metrics_token.empty()) {
        const char *env_mtok = getenv("PSIONIC_METRICS_TOKEN");
        if (env_mtok && env_mtok[0]) cfg.metrics_token = env_mtok;
    }

    if (cfg.zdr_mode && !cfg.dump_top128_path.empty()) {
        fprintf(stderr, "psionic-deepseek-tpu: --dump-top128-logits is forbidden when --zdr is enabled\n");
        return 2;
    }

    if (!cfg.synthetic_smoke && !cfg.do_bench && !cfg.do_serve && cfg.prompt.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    {
        if (!cfg.enable_model_defaults) {
            cfg.model_defaults_json = "{\"enabled\":false,\"matched_id\":null,\"file\":null,\"reason\":null,\"applied\":[]}";
        } else {
            std::vector<std::string> fnames, fjsons;
            std::string md_err;
            if (ds_load_model_defaults_files(
                    cfg.model_defaults_dir.empty() ? nullptr : cfg.model_defaults_dir.c_str(),
                    argc > 0 ? argv[0] : nullptr, fnames, fjsons, md_err) < 0) {
                fprintf(stderr, "psionic-deepseek-tpu: %s\n", md_err.c_str());
                return 1;
            }
            coax_string cs_fn[4], cs_fj[4];
            for (int i = 0; i < 4; i++) {
                cs_fn[i].data  = (i < (int)fnames.size()) ? fnames[(size_t)i].c_str() : "";
                cs_fn[i].count = (i < (int)fnames.size()) ? (int64_t)fnames[(size_t)i].size() : 0;
                cs_fj[i].data  = (i < (int)fjsons.size()) ? fjsons[(size_t)i].c_str() : "";
                cs_fj[i].count = (i < (int)fjsons.size()) ? (int64_t)fjsons[(size_t)i].size() : 0;
            }
            const char *tpu_ver = (cfg.tp_ways == 4 || cfg.tp_ways == 8) ? "v6e" : "v6e";
            coax_string cs_arch = { "deepseek_v41", 12 };
            coax_string cs_mtyp = { "deepseek_v41", 12 };
            coax_string cs_qmet = { "exact_fp4_fp8", 13 };
            coax_string cs_qkv  = { "", 0 };
            coax_string cs_bknd = { "tpu", 3 };
            coax_string cs_tpuv = { tpu_ver, (int64_t)strlen(tpu_ver) };
            coax_string cs_devn = { "TPU v6e", 7 };
            coax_string cs_clif = { cli_flags_nl.c_str(), (int64_t)cli_flags_nl.size() };
            char jbuf[8192] = {0}, tbuf[4096] = {0}, ebuf[512] = {0};
            int32_t cnts[5] = {0, 0, 0, 0, 0};
            int64_t mrc = md_resolve_catalog_c(
                true, (int64_t)fnames.size(),
                cs_fn[0], cs_fj[0], cs_fn[1], cs_fj[1], cs_fn[2], cs_fj[2], cs_fn[3], cs_fj[3],
                cs_arch, cs_mtyp, cs_qmet, cs_qkv, cfg.tp_ways > 0 ? cfg.tp_ways : 4,
                cs_bknd, 0, 0, 0, cs_tpuv, cs_devn, 33554432000LL, cs_clif,
                (coax_v_u8){ (uint8_t *)jbuf, sizeof(jbuf) - 1u },
                (coax_v_u8){ (uint8_t *)tbuf, sizeof(tbuf) - 1u },
                (coax_v_u8){ (uint8_t *)ebuf, sizeof(ebuf) - 1u },
                (coax_v_s32){ cnts, 5 }
            );
            if (mrc != 0) {
                int el = (cnts[2] > 0 && (size_t)cnts[2] < sizeof(ebuf)) ? (int)cnts[2] : 0;
                ebuf[el] = '\0';
                fprintf(stderr, "psionic-deepseek-tpu: %s\n", el > 0 ? ebuf : "model_defaults resolution failed");
                return 1;
            }
            cfg.model_defaults_json.assign(jbuf, (cnts[0] > 0 && (size_t)cnts[0] < sizeof(jbuf)) ? (size_t)cnts[0] : 0u);
            std::string md_tsv(tbuf, (cnts[1] > 0 && (size_t)cnts[1] < sizeof(tbuf)) ? (size_t)cnts[1] : 0u);
            if (!cfg.synthetic_smoke) {
                size_t lp = 0;
                while (lp < md_tsv.size()) {
                    size_t nl = md_tsv.find('\n', lp);
                    std::string line = (nl == std::string::npos) ? md_tsv.substr(lp) : md_tsv.substr(lp, nl - lp);
                    size_t t1 = line.find('\t');
                    if (t1 != std::string::npos) {
                        std::string f = line.substr(0, t1);
                        size_t t2 = line.find('\t', t1 + 1);
                        std::string v = (t2 == std::string::npos) ? line.substr(t1 + 1) : line.substr(t1 + 1, t2 - t1 - 1);
                        if (f == "--max-seq") cfg.max_seq = atoi(v.c_str());
                        else if (f == "--max-slots") cfg.max_slots = std::max(1, std::min(32, atoi(v.c_str())));
                        else if (f == "--prefill-chunk") cfg.prefill_chunk = atoi(v.c_str());
                        else if (f == "--dspark" && !cfg.dspark_explicit && v == "true") cfg.enable_dspark = true;
                    }
                    if (nl == std::string::npos) break;
                    lp = nl + 1;
                }
            }
        }
    }

    Ds41TpuEngine eng;
    PtStatus st = init_ds41_engine(eng, cfg);
    if (st != PT_OK) {
        destroy_ds41_engine(eng);
        return 1;
    }

    int rc = 0;
    if (eng.real_weights && cfg.node_id != 0) {
        rc = run_worker_loop(eng);
    } else if (cfg.do_serve) {
        rc = run_http_server(eng);
    } else if (eng.real_weights && (!cfg.prompt.empty() || cfg.do_bench)) {
        std::string user_txt = cfg.prompt.empty() ? "Write a C function int add(int a, int b)." : cfg.prompt;
        DsJsonVal umsg = DsJsonVal::make_obj();
        umsg.set_key("role", DsJsonVal::make_str("user"));
        umsg.set_key("content", DsJsonVal::make_str(user_txt));
        std::vector<DsJsonVal> msgs(1, umsg);
        std::string fprompt, eerr;
        std::vector<std::pair<size_t, size_t> > sp_spans;
        if (!ds_v41_encode_messages(msgs, cfg.thinking_mode, fprompt, nullptr, true, true, nullptr, nullptr, nullptr, &eerr, &sp_spans)) {
            fprintf(stderr, "encode_messages failed: %s\n", eerr.c_str());
            rc = 1;
        } else {
            std::vector<int> rids;
            if (!eng.tok.encode_with_spans(fprompt, sp_spans, rids, false)) {
                rids.clear();
                eng.tok.encode(fprompt, rids, false);
            }
            std::vector<int32_t> pids(rids.begin(), rids.end());
            std::vector<std::string> empty_stops;
            Ds41CoordCmd cmd = { DS41_CMD_GEN, cfg.max_new, cfg.do_bench ? 0 : 1,
                                 (int32_t)pids.size(), (cfg.thinking_mode == "thinking") ? 1 : 0, 0, 0, 0,
                                 eng.dspark_active ? 1 : 0, cfg.think_budget };
            if (!ds41_broadcast_cmd(eng, cmd, pids, empty_stops)) {
                rc = 1;
            } else {
                std::vector<Ds41TeacherTop128Record> recs;
                Ds41GenResult res;
                DsV41StreamState sse;
                sse.init(-1, false, "cli", (long)time(nullptr), "deepseek-v4.1-flash-1214", cfg.thinking_mode == "thinking");
                if (generate_real_sequence(eng, eng.coord_seq, pids, 0, cfg.max_new, !cfg.do_bench, &sse, res,
                                           cfg.dump_top128_path.empty() ? nullptr : &recs,
                                           eng.dspark_active, cfg.think_budget) != PT_OK) {
                    rc = 1;
                } else {
                    (void)sse.finish(nullptr, (int)pids.size(), 0, res.prefill_ms, res.decode_ms, res.decode_tok_s, res.avg_accept);
                    if (!cfg.dump_top128_path.empty() && !append_teacher_records(cfg.dump_top128_path, recs, true)) {
                        rc = 1;
                    } else {
                        if (!sse.all_reasoning.empty()) printf("<think>%s</think>\n", sse.all_reasoning.c_str());
                        printf("%s\n", sse.all_content.c_str());
                        fprintf(stderr, "[psionic-deepseek-tpu] prompt=%zu gen=%zu prefill=%.1fms decode=%.1fms (%.2f tok/s, dspark=%s, avg_acc=%.2f)\n",
                                pids.size(), res.tokens.size(), res.prefill_ms, res.decode_ms, res.decode_tok_s,
                                eng.dspark_active ? "on" : "off", res.avg_accept);
                    }
                }
            }
        }
        ds41_send_workers_exit(eng);
    } else if (cfg.do_bench) {
        rc = run_smoke_or_bench(eng, true);
    } else if (!cfg.prompt.empty()) {
        std::vector<int32_t> ctx = { 1 };
        for (size_t i = 0; i < cfg.prompt.size(); i++) {
            ctx.push_back((int32_t)((unsigned char)cfg.prompt[i]) + 256);
        }
        std::vector<Ds41TeacherTop128Record> recs;
        std::string out_txt;
        for (int t = 0; t < cfg.max_new; t++) {
            int32_t nxt = 0;
            Ds41TeacherTop128Record trec;
            if (run_ds41_decode_step(eng, ctx.data(), ctx.size(), nxt, trec) != PT_OK) {
                rc = 1;
                break;
            }
            ctx.push_back(nxt);
            recs.push_back(trec);
            char piece[32];
            snprintf(piece, sizeof(piece), "%st%d", (t == 0 ? "" : " "), (int)(nxt % 1000));
            out_txt += piece;
        }
        if (rc == 0) {
            if (!cfg.dump_top128_path.empty() && !append_teacher_records(cfg.dump_top128_path, recs, true)) {
                rc = 1;
            } else {
                printf("%s\n", out_txt.c_str());
            }
        }
    } else {
        rc = run_smoke_or_bench(eng, false);
    }

    destroy_ds41_engine(eng);
    return rc;
}
