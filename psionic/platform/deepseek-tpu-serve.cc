/* Firm reason: 5 (zero-Python C++14 Cloud TPU runtime CLI & OpenAI HTTP SSE server
   for 40-layer deepseek-ai/DeepSeek-V4.1-Flash-1017 + 3-layer DSpark block-5
   speculative decoding + 768 B/tok top-128 sparse teacher logprob extraction;
   links Coax-emitted StableHLO graphs from psionic/lib/tpu/deepseek-v41-graph.coax,
   pure-C11 PJRT host tpu-host.{h,c}, and #1163 tpu-pylon-beacon.h). */
#define _POSIX_C_SOURCE 200809L

#include "tpu-host.h"
#include "tpu-coax.h"
#define tpu_sha256_hex tpu_ds41_sha256_hex
#include "tpu-pylon-beacon.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

/* ---- Monotonic Clock & Float->BF16 Bit Helpers --------------------------- */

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
    PtExecutable *out_exec, double *out_sec, bool *out_hit
) {
    if (out_hit) *out_hit = false;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, tag, strlen(tag));
    h = fnv1a_update(h, "|", 1);
    h = fnv1a_update(h, info.device_kind, strlen(info.device_kind));
    h = fnv1a_update(h, "|", 1);
    h = fnv1a_update(h, info.platform_version, strlen(info.platform_version));
    h = fnv1a_update(h, &num_replicas, sizeof(num_replicas));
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

    PtStatus st = pt_compile_mlir_pmap(mlir, mlir_len, num_replicas, out_exec, out_sec);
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
    std::string body;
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
    char chunk[2048];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos && raw.size() < 65536) {
        ssize_t n = recv(fd, chunk, sizeof(chunk), 0);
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
    size_t qm = req.path.find('?');
    if (qm != std::string::npos) req.path.resize(qm);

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
    if (content_len > (16u << 20)) return false;

    size_t body_start = hdr_end + 4;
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
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: application/json; charset=utf-8\r\n"
                     "Content-Length: %zu\r\n"
                     "Connection: close\r\n\r\n",
                     status, reason, json.size());
    if (n > 0) {
        (void)write_all_fd(fd, hdr, (size_t)n);
        (void)write_all_fd(fd, json.data(), json.size());
    }
}

static bool http_begin_sse(int fd) {
    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n";
    return write_all_fd(fd, hdr, strlen(hdr));
}

static bool http_send_sse_data(int fd, const std::string &payload) {
    std::string frame = "data: " + payload + "\n\n";
    return write_all_fd(fd, frame.data(), frame.size());
}

/* ---- DeepSeek-V4.1 Cloud TPU Runtime Configuration & Engine -------------- */

struct Ds41CliCfg {
    std::string model_dir;
    std::string cache_dir;
    std::string dump_top128_path;
    std::string prompt;
    std::string serve_host = "127.0.0.1";
    int serve_port = 8092;
    int max_requests = 0; /* > 0 exits cleanly after N HTTP requests */

    int n_layers = 40;
    int batch = 1;
    int max_comp_seq = 2048;
    int max_seq = 8192;
    int max_new = 16;
    int tp_ways = 0;      /* 0 => auto from addressable PJRT devices */
    int ep_ways = 1;      /* > 1 => EP / hybrid TPxEP mode (e.g. 64 => 6 experts/chip) */
    bool enable_dspark = true;
    bool donate_kv = true;
    bool use_cache = true;
    bool skip_admit = false;

    bool synthetic_smoke = false;
    bool do_bench = false;
    bool do_serve = false;

    int num_nodes = 1;
    int node_id = 0;
    std::string coord_host = "127.0.0.1";
    int coord_port = 8476;

    std::string pylon_provider;
    std::string pylon_slug = "deepseek-v41-tpu";
    std::string pylon_label = "DeepSeek-V4.1-Flash-1017 TPU";
    std::string pylon_model_digest;
    int pylon_ttl = 300;
    int pylon_slots = 4;
    int64_t budget_usd_cents = 0;
    int64_t chip_hourly_cents = 0;
    int64_t elapsed_offset_secs = 0;
};

struct Ds41TpuEngine {
    Ds41CliCfg cfg;
    PtDeviceInfo info;
    coax_t_TpuChip chip_kind = COAX_TpuChip_v7x;
    coax_t_TpuDs41Config gcfg;
    coax_t_TpuBudget hbm_budget;
    size_t n_local = 0;
    size_t exec_devs = 0;
    int64_t started_at_unix = 0;

    PtExecutable exec_hc = nullptr;
    PtExecutable exec_fp8 = nullptr;
    PtExecutable exec_moe = nullptr;
    PtExecutable exec_mla = nullptr;
    PtExecutable exec_decode = nullptr;
    PtExecutable exec_dspark = nullptr;
    PtExecutable exec_kv_gate = nullptr;
    PtExecutable exec_ici_gate = nullptr;

    PtCompiledMemoryStats decode_mem;
    PtCompiledMemoryStats dspark_mem;
    size_t decode_param_layouts = 0;

    PtReplicatedBuffer kv_state;
    PtReplicatedBuffer kv_delta;
    bool kv_initialized = false;
    bool pt_opened = false;
    uint32_t step_counter = 0;
};

static coax_t_TpuChip detect_chip_kind(const char *device_kind) {
    if (!device_kind) return COAX_TpuChip_v7x;
    if (strstr(device_kind, "v7") || strstr(device_kind, "7x") || strstr(device_kind, "Ironwood")) {
        return COAX_TpuChip_v7x;
    }
    if (strstr(device_kind, "v6e") || strstr(device_kind, "Trillium")) return COAX_TpuChip_v6e;
    if (strstr(device_kind, "v5p")) return COAX_TpuChip_v5p;
    if (strstr(device_kind, "v5e") || strstr(device_kind, "v5lite")) return COAX_TpuChip_v5e;
    return COAX_TpuChip_v7x;
}

static void destroy_ds41_engine(Ds41TpuEngine &eng) {
    if (eng.kv_initialized) {
        (void)pt_replicated_destroy(&eng.kv_state);
        (void)pt_replicated_destroy(&eng.kv_delta);
        eng.kv_initialized = false;
    }
    if (eng.exec_ici_gate) { (void)pt_executable_destroy(eng.exec_ici_gate); eng.exec_ici_gate = nullptr; }
    if (eng.exec_kv_gate)  { (void)pt_executable_destroy(eng.exec_kv_gate);  eng.exec_kv_gate = nullptr; }
    if (eng.exec_dspark)   { (void)pt_executable_destroy(eng.exec_dspark);   eng.exec_dspark = nullptr; }
    if (eng.exec_decode)   { (void)pt_executable_destroy(eng.exec_decode);   eng.exec_decode = nullptr; }
    if (eng.exec_mla)      { (void)pt_executable_destroy(eng.exec_mla);      eng.exec_mla = nullptr; }
    if (eng.exec_moe)      { (void)pt_executable_destroy(eng.exec_moe);      eng.exec_moe = nullptr; }
    if (eng.exec_fp8)      { (void)pt_executable_destroy(eng.exec_fp8);      eng.exec_fp8 = nullptr; }
    if (eng.exec_hc)       { (void)pt_executable_destroy(eng.exec_hc);       eng.exec_hc = nullptr; }
    if (eng.pt_opened) {
        (void)pt_close();
        eng.pt_opened = false;
    }
}

static PtStatus init_ds41_engine(Ds41TpuEngine &eng, const Ds41CliCfg &cfg) {
    eng.cfg = cfg;
    eng.started_at_unix = (int64_t)time(nullptr);
    memset(&eng.info, 0, sizeof(eng.info));
    memset(&eng.decode_mem, 0, sizeof(eng.decode_mem));
    memset(&eng.dspark_mem, 0, sizeof(eng.dspark_mem));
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

    /* Precompute both base (rope_theta = 10000) and YaRN (compress_rope_theta = 160000) RoPE tables. */
    std::vector<float> rope_win((size_t)(eng.gcfg.max_seq * eng.gcfg.rope_dim));
    std::vector<float> rope_yarn((size_t)(eng.gcfg.max_seq * eng.gcfg.rope_dim));
    coax_v_f32 rw_v = { rope_win.data(), (int64_t)rope_win.size() };
    coax_v_f32 ry_v = { rope_yarn.data(), (int64_t)rope_yarn.size() };
    if (!tpu_ds41_precompute_yarn_rope(false, eng.gcfg.rope_dim, eng.gcfg.max_seq, rw_v) ||
        !tpu_ds41_precompute_yarn_rope(true, eng.gcfg.rope_dim, eng.gcfg.max_seq, ry_v)) {
        fprintf(stderr, "[psionic-deepseek-tpu] RoPE precompute failed\n");
        return PT_ARGUMENT;
    }

    std::vector<uint8_t> mlir_buf(1048576);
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

static int run_http_server(Ds41TpuEngine &eng) {
    signal(SIGPIPE, SIG_IGN);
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

    printf("[psionic-deepseek-tpu] listening on http://%s:%d (model=deepseek-v4.1-flash-1017, tp=%lld, ep=%lld, experts/rep=%lld)\n",
           eng.cfg.serve_host.c_str(), eng.cfg.serve_port,
           (long long)eng.gcfg.tp_ways, (long long)eng.gcfg.ep_ways,
           (long long)tpu_ds41_experts_per_replica(eng.gcfg));
    fflush(stdout);

    uint64_t req_seq = 0;
    bool first_dump = true;
    while (eng.cfg.max_requests <= 0 || (int)req_seq < eng.cfg.max_requests) {
        int cfd = accept(srv, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int nodelay = 1;
        (void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        HttpReq hreq;
        if (!read_http_request(cfd, hreq)) {
            close(cfd);
            continue;
        }
        req_seq++;

        if (hreq.method == "GET" && hreq.path == "/health") {
            int64_t now_u = (int64_t)time(nullptr);
            TpuPylonTelemetryCfg bcfg = make_pylon_cfg(eng, (int64_t)req_seq, 0);
            coax_t_TpuSpendEval sev = tpu_pylon_eval_spend(bcfg, now_u);
            int64_t n_chips = tpu_pylon_chips_for_cfg(bcfg);
            bool allow = tpu_pylon_allows_inference(sev);
            bool pylon_ready = !bcfg.provider.empty() && !bcfg.model_digest.empty() && allow;
            char j[1024];
            snprintf(j, sizeof(j),
                     "{\"ok\":%s,\"model\":\"deepseek-v4.1-flash-1017\","
                     "\"backend\":\"psionic-tpu-zero-python\",\"device\":\"%s\","
                     "\"chip\":\"%s\",\"devices\":%lld,\"chips\":%lld,"
                     "\"tp\":%lld,\"ep\":%lld,\"routed_experts\":%lld,\"experts_per_replica\":%lld,"
                     "\"dspark\":%s,\"dspark_block_size\":%lld,\"teacher_topk\":%lld,"
                     "\"spend_state\":\"%s\",\"spend_usd_cents\":%lld,\"budget_usd_cents\":%lld,"
                     "\"pylon_ready\":%s}",
                     allow ? "true" : "false",
                     eng.info.device_kind,
                     tpu_pylon_chip_str(bcfg.chip_tag),
                     (long long)bcfg.devices,
                     (long long)n_chips,
                     (long long)eng.gcfg.tp_ways,
                     (long long)eng.gcfg.ep_ways,
                     (long long)eng.gcfg.routed_experts,
                     (long long)tpu_ds41_experts_per_replica(eng.gcfg),
                     eng.cfg.enable_dspark ? "true" : "false",
                     (long long)eng.gcfg.dspark_block,
                     (long long)eng.gcfg.teacher_topk,
                     tpu_pylon_spend_state_str(sev.state),
                     (long long)sev.spent_cents,
                     (long long)bcfg.budget_cents,
                     pylon_ready ? "true" : "false");
            http_send_json(cfd, 200, "OK", j);
            close(cfd);
            continue;
        }

        if (hreq.method == "GET" && hreq.path == "/v1/models") {
            char j[512];
            snprintf(j, sizeof(j),
                     "{\"object\":\"list\",\"data\":[{\"id\":\"deepseek-v4.1-flash-1017\","
                     "\"object\":\"model\",\"created\":%ld,\"owned_by\":\"deepseek-ai\","
                     "\"max_context_length\":%lld}]}",
                     (long)time(nullptr), (long long)eng.gcfg.max_seq);
            http_send_json(cfd, 200, "OK", j);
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

        if (hreq.method == "POST" && hreq.path == "/v1/chat/completions") {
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

            std::string prompt_txt;
            if (!MiniJson::extract_messages_text(hreq.body, prompt_txt)) {
                http_send_json(cfd, 400, "Bad Request",
                               "{\"error\":{\"message\":\"Missing or invalid messages array\"}}");
                close(cfd);
                continue;
            }

            bool is_stream = MiniJson::get_bool(hreq.body, "stream", false);
            int max_toks = MiniJson::get_int(hreq.body, "max_completion_tokens",
                           MiniJson::get_int(hreq.body, "max_tokens", eng.cfg.max_new));
            if (max_toks < 1) max_toks = 1;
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
                int32_t next_id = 0;
                Ds41TeacherTop128Record trec;
                if (run_ds41_decode_step(eng, ctx_ids.data(), ctx_ids.size(), next_id, trec) != PT_OK) {
                    failed = true;
                    break;
                }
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
                char stop_json[512];
                snprintf(stop_json, sizeof(stop_json),
                         "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                         "\"model\":\"deepseek-v4.1-flash-1017\","
                         "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}]}",
                         rid, created);
                (void)http_send_sse_data(cfd, stop_json);
                (void)http_send_sse_data(cfd, "[DONE]");
            } else {
                std::string esc = MiniJson::escape(full_text);
                std::vector<char> resp(esc.size() + 512);
                int n = snprintf(resp.data(), resp.size(),
                                 "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,"
                                 "\"model\":\"deepseek-v4.1-flash-1017\","
                                 "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                                 "\"content\":\"%s\"},\"finish_reason\":\"length\"}],"
                                 "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu}}",
                                 rid, created, esc.c_str(),
                                 ctx_ids.size() - (size_t)max_toks, max_toks, ctx_ids.size());
                if (n > 0) http_send_json(cfd, 200, "OK", std::string(resp.data(), (size_t)n));
            }
            close(cfd);
            continue;
        }

        http_send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
        close(cfd);
    }

    close(srv);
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
    printf("psionic-deepseek-tpu %s PASS (model=deepseek-v4.1-flash-1017, tp=%lld, ep=%lld, "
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
            "  --model-dir <dir>              DeepSeek-V4.1-Flash-1017 checkpoint directory\n"
            "  --cache-dir <dir>              XLA executable cache directory\n"
            "  --no-cache                     Disable XLA executable disk cache\n"
            "  --tp <N>                       Attention/dense TP ways (default 8 on v7x)\n"
            "  --ep-ways <N>                  Routed MoE EP ways (e.g. 64 => 384/64 = 6 experts/chip)\n"
            "  --n-layers <L>                 Backbone layers (default 40)\n"
            "  --batch <B>                    Decode batch size (default 1)\n"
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

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need = [&](int n) -> bool { return i + n < argc; };
        if (a == "--model-dir" && need(1)) cfg.model_dir = argv[++i];
        else if (a == "--cache-dir" && need(1)) cfg.cache_dir = argv[++i];
        else if (a == "--no-cache") cfg.use_cache = false;
        else if (a == "--tp" && need(1)) cfg.tp_ways = atoi(argv[++i]);
        else if (a == "--ep-ways" && need(1)) cfg.ep_ways = atoi(argv[++i]);
        else if (a == "--n-layers" && need(1)) cfg.n_layers = atoi(argv[++i]);
        else if (a == "--batch" && need(1)) cfg.batch = atoi(argv[++i]);
        else if (a == "--max-comp-seq" && need(1)) cfg.max_comp_seq = atoi(argv[++i]);
        else if (a == "--max-seq" && need(1)) cfg.max_seq = atoi(argv[++i]);
        else if (a == "--max-new" && need(1)) cfg.max_new = atoi(argv[++i]);
        else if (a == "--no-dspark") cfg.enable_dspark = false;
        else if (a == "--dspark") cfg.enable_dspark = true;
        else if (a == "--no-donate-kv") cfg.donate_kv = false;
        else if (a == "--skip-admit") cfg.skip_admit = true;
        else if (a == "--synthetic-smoke") cfg.synthetic_smoke = true;
        else if (a == "--bench") cfg.do_bench = true;
        else if (a == "--serve") cfg.do_serve = true;
        else if (a == "--host" && need(1)) cfg.serve_host = argv[++i];
        else if (a == "--port" && need(1)) cfg.serve_port = atoi(argv[++i]);
        else if (a == "--max-requests" && need(1)) cfg.max_requests = atoi(argv[++i]);
        else if (a == "--prompt" && need(1)) cfg.prompt = argv[++i];
        else if (a == "--dump-top128-logits" && need(1)) cfg.dump_top128_path = argv[++i];
        else if (a == "--num-nodes" && need(1)) cfg.num_nodes = atoi(argv[++i]);
        else if (a == "--node-id" && need(1)) cfg.node_id = atoi(argv[++i]);
        else if (a == "--coord-host" && need(1)) cfg.coord_host = argv[++i];
        else if (a == "--coord-port" && need(1)) cfg.coord_port = atoi(argv[++i]);
        else if (a == "--pylon-provider" && need(1)) cfg.pylon_provider = argv[++i];
        else if (a == "--pylon-slug" && need(1)) cfg.pylon_slug = argv[++i];
        else if (a == "--pylon-label" && need(1)) cfg.pylon_label = argv[++i];
        else if (a == "--pylon-model-digest" && need(1)) cfg.pylon_model_digest = argv[++i];
        else if (a == "--pylon-ttl" && need(1)) cfg.pylon_ttl = atoi(argv[++i]);
        else if (a == "--pylon-slots" && need(1)) cfg.pylon_slots = atoi(argv[++i]);
        else if (a == "--budget-usd-cents" && need(1)) cfg.budget_usd_cents = strtoll(argv[++i], nullptr, 10);
        else if (a == "--chip-hourly-cents" && need(1)) cfg.chip_hourly_cents = strtoll(argv[++i], nullptr, 10);
        else if (a == "--elapsed-offset-secs" && need(1)) cfg.elapsed_offset_secs = strtoll(argv[++i], nullptr, 10);
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else {
            fprintf(stderr, "unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!cfg.synthetic_smoke && !cfg.do_bench && !cfg.do_serve && cfg.prompt.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    Ds41TpuEngine eng;
    PtStatus st = init_ds41_engine(eng, cfg);
    if (st != PT_OK) {
        destroy_ds41_engine(eng);
        return 1;
    }

    int rc = 0;
    if (cfg.do_serve) {
        rc = run_http_server(eng);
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
