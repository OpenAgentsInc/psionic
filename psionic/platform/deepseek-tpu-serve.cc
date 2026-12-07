/* Firm reason: 5 (zero-Python C++14 Cloud TPU runtime CLI & OpenAI HTTP SSE server
   for 40-layer deepseek-ai/DeepSeek-V4.1-Flash-1017 + 3-layer DSpark block-5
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
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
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
    req.raw_headers = raw.substr(0, body_start);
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

/* ---- DeepSeek-V4.1 Cloud TPU Runtime Configuration & Engine -------------- */

struct Ds41CliCfg {
    std::string model_dir;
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
    bool donate_kv = true;
    bool use_cache = true;
    bool host_order = true;
    bool bf16_dense = true;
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
    int replica_map[64] = {0};
    int64_t started_at_unix = 0;
    bool real_weights = false;

    PtExecutable exec_hc = nullptr;
    PtExecutable exec_fp8 = nullptr;
    PtExecutable exec_moe = nullptr;
    PtExecutable exec_mla = nullptr;
    PtExecutable exec_decode = nullptr;
    PtExecutable exec_prefill = nullptr;
    PtExecutable exec_dspark = nullptr;
    PtExecutable exec_kv_gate = nullptr;
    PtExecutable exec_ici_gate = nullptr;

    PtCompiledMemoryStats decode_mem;
    PtCompiledMemoryStats prefill_mem;
    PtCompiledMemoryStats dspark_mem;
    size_t decode_param_layouts = 0;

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
    pthread_mutex_t telem_mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t http_conn_mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t http_conn_cv = PTHREAD_COND_INITIALIZER;
    int inflight_http_conns = 0;
    int active_slots_live = 0;
    uint64_t aborted_requests_total = 0;
    uint64_t prefix_forks_total = 0;
    uint64_t saved_prefix_tokens_total = 0;
    PsSpecSource last_spec_source = PS_SPEC_NONE;
    int last_spec_k = 0;
    std::vector<int32_t> slot_toks[PS_BATCH_MAX_SLOTS];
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
    if (eng.exec_ici_gate) { (void)pt_executable_destroy(eng.exec_ici_gate); eng.exec_ici_gate = nullptr; }
    if (eng.exec_kv_gate)  { (void)pt_executable_destroy(eng.exec_kv_gate);  eng.exec_kv_gate = nullptr; }
    if (eng.exec_dspark)   { (void)pt_executable_destroy(eng.exec_dspark);   eng.exec_dspark = nullptr; }
    if (eng.exec_prefill)  { (void)pt_executable_destroy(eng.exec_prefill);  eng.exec_prefill = nullptr; }
    if (eng.exec_decode)   { (void)pt_executable_destroy(eng.exec_decode);   eng.exec_decode = nullptr; }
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

    if (!tpu_ds41_config_valid(eng.gcfg)) {
        fprintf(stderr, "[psionic-deepseek-tpu] invalid real-weight config (tp=%d, dpa=%d, ep=%d, batch=%d, layers=%d, comp=%d, seq=%d)\n",
                eng.cfg.tp_ways, dpa_ways, eng.cfg.ep_ways, eff_batch, eng.cfg.n_layers, eng.cfg.max_comp_seq, eng.cfg.max_seq);
        return PT_ARGUMENT;
    }

    int64_t total_reps = tpu_ds41_num_replicas(eng.gcfg);
    if (dep_mode) {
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
        areq.dspark_bytes = 0;
        areq.dspark_sharded = true;
        areq.xla_scratch_bytes = 2147483648LL;
        coax_t_TpuDsDepPlan dplan = tpu_ds_admit_dep(
            areq, eng.gcfg.batch, eng.gcfg.sliding_window,
            eng.gcfg.max_comp_seq, eng.gcfg.index_head_dim);
        eng.hbm_budget = dplan.admit.budget;
        if (!eng.cfg.skip_admit && eng.gcfg.n_layers == 40 &&
            (dplan.admit.status != COAX_TpuDsAdmitStatus_ok || !dplan.intra_host_attn)) {
            fprintf(stderr, "[psionic-deepseek-tpu] DEP HBM admission refused on %s (status=%u, B=%lld, dpa=%lld, tp=%lld, ep=%lld)\n",
                    tpu_pylon_chip_str((uint8_t)eng.chip_kind), (unsigned)dplan.admit.status,
                    (long long)eng.gcfg.batch, (long long)eng.gcfg.dpa_ways,
                    (long long)eng.gcfg.tp_ways, (long long)eng.gcfg.ep_ways);
            return PT_MEMORY;
        }
    } else {
        eng.hbm_budget = tpu_ds41_admit_hbm(
            eng.chip_kind, total_reps, eng.gcfg.tp_ways, eng.gcfg.ep_ways,
            eng.gcfg.max_comp_seq, eng.info.hbm_allocatable_bytes, false
        );
        if (!eng.cfg.skip_admit && eng.gcfg.n_layers == 40 && eng.hbm_budget.per_device_total_bytes <= 0) {
            fprintf(stderr, "[psionic-deepseek-tpu] HBM admission refused on %s (replicas=%lld, tp=%lld, ep=%lld)\n",
                    tpu_pylon_chip_str((uint8_t)eng.chip_kind),
                    (long long)total_reps, (long long)eng.gcfg.tp_ways, (long long)eng.gcfg.ep_ways);
            return PT_MEMORY;
        }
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
                "[psionic-deepseek-tpu] opened PJRT v%d.%d (%s / %s) | global_devs=%d local_devs=%d tp=%lld ep=%lld prefill_chunk=%d topo=%s hbm=%.2f GiB\n",
                eng.info.api_major, eng.info.api_minor, eng.info.device_kind, eng.info.platform_version,
                eng.info.num_devices, eng.info.num_addressable_devices,
                (long long)eng.gcfg.tp_ways, (long long)eng.gcfg.ep_ways, eng.cfg.prefill_chunk,
                topo_n > 0 ? "host_cube" : "default",
                (double)eng.info.hbm_allocatable_bytes / (1024.0 * 1024.0 * 1024.0));
        fflush(stderr);
    }

    std::vector<uint8_t> mlir_buf(4 * 1024 * 1024);
    coax_v_u8 out_v = { mlir_buf.data(), (int64_t)mlir_buf.size() };
    double sec = 0.0;
    bool hit = false;

    coax_t_TpuEmitResult er = dep_mode
        ? tpu_ds41_emit_dep_decode_step_module(out_v, eng.gcfg, coax_cstr("auto"))
        : tpu_ds41_emit_decode_step_module(out_v, eng.gcfg, coax_cstr("auto"));
    if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
    char dtag[80];
    if (dep_mode) {
        snprintf(dtag, sizeof(dtag), "ds41_real_dep_b%lld_dpa%lld_bf%d_ici%d",
                 (long long)eng.gcfg.batch, (long long)eng.gcfg.dpa_ways,
                 eng.gcfg.bf16_dense ? 1 : 0, eng.gcfg.engram_ici_sum ? 1 : 0);
    } else {
        snprintf(dtag, sizeof(dtag), "ds41_real_decode_b1_bf%d_ici%d",
                 eng.gcfg.bf16_dense ? 1 : 0, eng.gcfg.engram_ici_sum ? 1 : 0);
    }
    PtStatus st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                         dtag, (int)total_reps,
                                         (const char *)mlir_buf.data(), (size_t)er.written,
                                         &eng.exec_decode, &sec, &hit, topo_ptr, topo_n);
    if (st != PT_OK) {
        fprintf(stderr, "[psionic-deepseek-tpu] compile %s failed: %s\n", dtag, pt_log());
        return st;
    }
    (void)pt_executable_get_compiled_memory_stats(eng.exec_decode, &eng.decode_mem);
    if (eng.cfg.node_id == 0) {
        fprintf(stderr, "[psionic-deepseek-tpu] compiled %s in %.2fs (cache=%d, B=%lld, b_local=%lld, code=%lld B, alias=%lld B)\n",
                dtag, sec, hit ? 1 : 0, (long long)eng.gcfg.batch, (long long)tpu_ds41_local_batch(eng.gcfg),
                (long long)eng.decode_mem.generated_code_bytes, (long long)eng.decode_mem.alias_bytes);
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

    if (!dep_mode && eng.cfg.prefill_chunk >= 2 && (eng.cfg.prefill_chunk % 2) == 0 &&
        eng.cfg.prefill_chunk <= eng.gcfg.sliding_window) {
        auto lay_at = [&](int idx) -> coax_string {
            return ((size_t)idx < n_lay && decode_layouts[idx].valid)
                ? coax_cstr(decode_layouts[idx].serialized)
                : coax_cstr("auto");
        };
        er = tpu_ds41_emit_prefill_chunk_pinned(
            out_v, eng.gcfg, eng.cfg.prefill_chunk,
            lay_at(PT_DS41_ARG_MOE_W1_P), lay_at(PT_DS41_ARG_MOE_W1_S),
            lay_at(PT_DS41_ARG_MOE_W3_P), lay_at(PT_DS41_ARG_MOE_W3_S),
            lay_at(PT_DS41_ARG_MOE_W2_P), lay_at(PT_DS41_ARG_MOE_W2_S));
        if (er.status != COAX_TpuEmitStatus_ok) return PT_COMPILE;
        char ptag[64];
        snprintf(ptag, sizeof(ptag), "ds41_real_prefill_c%d_bf%d_ici%d",
                 eng.cfg.prefill_chunk, eng.gcfg.bf16_dense ? 1 : 0, eng.gcfg.engram_ici_sum ? 1 : 0);
        st = compile_or_load_cached(eng.info, eng.cfg.cache_dir, eng.cfg.use_cache,
                                    ptag, (int)total_reps,
                                    (const char *)mlir_buf.data(), (size_t)er.written,
                                    &eng.exec_prefill, &sec, &hit, topo_ptr, topo_n);
        if (st != PT_OK) {
            fprintf(stderr, "[psionic-deepseek-tpu] compile prefill_chunk(%d) failed: %s\n",
                    eng.cfg.prefill_chunk, pt_log());
            return st;
        }
        (void)pt_executable_get_compiled_memory_stats(eng.exec_prefill, &eng.prefill_mem);
        if (eng.cfg.node_id == 0) {
            fprintf(stderr, "[psionic-deepseek-tpu] compiled prefill_c%d in %.2fs (cache=%d)\n",
                    eng.cfg.prefill_chunk, sec, hit ? 1 : 0);
            fflush(stderr);
        }
    }

    PtDeepseekLoaderConfig lcfg;
    pt_deepseek_v41_default_config(&lcfg);
    lcfg.n_layers = eng.gcfg.n_layers;

    const double t_load_wall0 = now_ms();
    char err_buf[512] = {0};
    char gcs_tok[2048] = {0};
    const char *bearer_ptr = nullptr;
    if (strncmp(eng.cfg.model_dir.c_str(), "gs://", 5) == 0 ||
        strncmp(eng.cfg.engram_shard47_path.c_str(), "gs://", 5) == 0 ||
        strncmp(eng.cfg.engram_shard48_path.c_str(), "gs://", 5) == 0) {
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
    const bool want_sharded_eng = (eng.cfg.sharded_engram > 0) ||
        (eng.cfg.sharded_engram < 0 && eng.cfg.num_nodes >= 2 && eng.gcfg.engram_ici_sum && remote_eng);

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
    lopts.replica_map = eng.replica_map;
    lopts.num_replica_map = eng.n_local;
    lopts.param_layouts = n_lay > 0 ? decode_layouts : nullptr;
    lopts.num_param_layouts = n_lay;
    lopts.eng_proj_shard_path = eng.cfg.eng_proj_shard_path.empty() ? nullptr : eng.cfg.eng_proj_shard_path.c_str();
    lopts.bf16_dense = eng.gcfg.bf16_dense;
    lopts.node_id = eng.cfg.node_id;
    lopts.num_nodes = eng.cfg.num_nodes;
    lopts.io_threads = (eng_thread_started[0] || eng_thread_started[1])
                           ? std::max(12, (eng.cfg.io_threads * 3) / 4)
                           : eng.cfg.io_threads;
    lopts.bearer_token = bearer_ptr;
    lopts.seed_host_bytes = eng.sharded_engram ? eng_host_load : nullptr;
    lopts.coax_ops = &coax_ops;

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

    int64_t hbm_used = 0, hbm_lim = 0;
    (void)pt_device_memory_stats(0, &hbm_used, &hbm_lim);
    fprintf(stderr, "[psionic-deepseek-tpu] node %d uploaded %.2f GiB/dev in %.2fs (HBM live=%.2f / %.2f GiB)\n",
            eng.cfg.node_id, (double)eng.weights.bytes_per_device / (1024.0 * 1024.0 * 1024.0),
            eng.weights.load_seconds, (double)hbm_used / (1024.0 * 1024.0 * 1024.0),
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
        if (eng.cfg.node_id == 0) {
            fprintf(stderr, "[psionic-deepseek-tpu] loaded tokenizer (%d tokens) from %s\n",
                    eng.tok.vocab_size, tok_path.c_str());
            fflush(stderr);
        }
    }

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
            fprintf(stderr, "[psionic-deepseek-tpu] all %d nodes ready! (cold_load_to_ready_s=%.2fs)\n",
                    eng.cfg.num_nodes, (now_ms() - t_load_wall0) * 1e-3);
            fflush(stderr);
        } else {
            void *val = nullptr;
            size_t vlen = 0;
            if (pt_coord_get("ds41_all_ready", 1800000, &val, &vlen) != PT_OK) { free(val); return PT_DEVICE; }
            free(val);
        }
    }
    return PT_OK;
}

static PtStatus init_ds41_engine(Ds41TpuEngine &eng, const Ds41CliCfg &cfg) {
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
    const char *mref = !eng.cfg.pylon_model_digest.empty() ? eng.cfg.pylon_model_digest.c_str()
                                                           : (!eng.cfg.model_dir.empty() ? eng.cfg.model_dir.c_str() : "deepseek-v4.1-flash-1017");
    psionic_l3_model_sha256_from_str(mref, eng.l3_model_sha32);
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
        eng.l3_state.init((int)eng.gcfg.max_seq, (int)eng.gcfg.max_comp_seq, false);
    }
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
    DS41_CMD_GEN        = 1,
    DS41_CMD_EXIT       = 2,
    DS41_CMD_BATCH_STEP = 3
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
};

struct Ds41GenResult {
    std::vector<int32_t> tokens;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double decode_tok_s = 0.0;
    int cached_prefix = 0;
    bool stopped_eos = false;
    std::string finish_reason = "length";
};

static bool ds41_broadcast_cmd(Ds41TpuEngine &eng, Ds41CoordCmd &cmd,
                               std::vector<int32_t> &prompt_ids,
                               std::vector<std::string> &stops) {
    if (eng.cfg.num_nodes <= 1) return true;
    uint64_t seq = ++eng.coord_seq;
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
    std::vector<uint16_t> slot_buf[2];
    slot_buf[0].assign((size_t)count * row_u16, 0);
    slot_buf[1].assign((size_t)count * row_u16, 0);

    std::vector<int32_t> ng_b4;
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

static PtStatus run_real_backbone_call(
    Ds41TpuEngine &eng, PtExecutable exec, int batch,
    const int32_t *tok_ids, int32_t pos, const uint16_t *engram_b_2_24_256,
    int32_t *out_greedy, Ds41TeacherTop128Record *out_teacher
) {
    const int64_t d_tok[1] = { (int64_t)batch };
    const int64_t d_eng[4] = { (int64_t)batch, 2, 24, 256 };
    PtReplicatedBuffer b_tok, b_pos, b_eng;
    memset(&b_tok, 0, sizeof(b_tok));
    memset(&b_pos, 0, sizeof(b_pos));
    memset(&b_eng, 0, sizeof(b_eng));

    PtStatus st = pt_upload_replicated(eng.n_local, tok_ids, PJRT_Buffer_Type_S32, d_tok, 1, &b_tok);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, &pos, PJRT_Buffer_Type_S32, nullptr, 0, &b_pos);
    if (st == PT_OK) {
        if (eng.gcfg.engram_ici_sum && tpu_ds41_num_replicas(eng.gcfg) > 1 && eng.n_local > 1) {
            std::vector<uint16_t> zero_eng((size_t)batch * 2u * 24u * 256u, 0);
            const void *sh_eng[64];
            sh_eng[0] = engram_b_2_24_256;
            for (size_t d = 1; d < eng.n_local; d++) sh_eng[d] = zero_eng.data();
            st = pt_upload_sharded(eng.n_local, sh_eng, PJRT_Buffer_Type_BF16, d_eng, 4, &b_eng);
        } else {
            st = pt_upload_replicated(eng.n_local, engram_b_2_24_256, PJRT_Buffer_Type_BF16, d_eng, 4, &b_eng);
        }
    }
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
    const uint16_t *engram_b_2_24_256, int32_t *out_greedy
) {
    const int64_t d_tok[1] = { (int64_t)batch };
    const int64_t d_eng[4] = { (int64_t)batch, 2, 24, 256 };
    PtReplicatedBuffer b_tok, b_pos, b_eng;
    memset(&b_tok, 0, sizeof(b_tok));
    memset(&b_pos, 0, sizeof(b_pos));
    memset(&b_eng, 0, sizeof(b_eng));

    PtStatus st = pt_upload_replicated(eng.n_local, tok_ids, PJRT_Buffer_Type_S32, d_tok, 1, &b_tok);
    if (st == PT_OK) st = pt_upload_replicated(eng.n_local, pos_vec, PJRT_Buffer_Type_S32, d_tok, 1, &b_pos);
    if (st == PT_OK) {
        if (eng.gcfg.engram_ici_sum && tpu_ds41_num_replicas(eng.gcfg) > 1 && eng.n_local > 1) {
            std::vector<uint16_t> zero_eng((size_t)batch * 2u * 24u * 256u, 0);
            const void *sh_eng[64];
            sh_eng[0] = engram_b_2_24_256;
            for (size_t d = 1; d < eng.n_local; d++) sh_eng[d] = zero_eng.data();
            st = pt_upload_sharded(eng.n_local, sh_eng, PJRT_Buffer_Type_BF16, d_eng, 4, &b_eng);
        } else {
            st = pt_upload_replicated(eng.n_local, engram_b_2_24_256, PJRT_Buffer_Type_BF16, d_eng, 4, &b_eng);
        }
    }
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
    for (int o = 0; o < (eng.gcfg.donate_kv ? 8 : 4); o++) (void)pt_replicated_destroy(&outs_s[o]);
    (void)pt_replicated_destroy(&b_eng);
    (void)pt_replicated_destroy(&b_pos);
    (void)pt_replicated_destroy(&b_tok);
    return st;
}

static PtStatus generate_real_sequence(
    Ds41TpuEngine &eng, uint64_t req_seq_id, const std::vector<int32_t> &prompt_ids,
    int cached_prefix, int max_new, bool stop_on_eos, DsV41StreamState *sse,
    Ds41GenResult &out_res, std::vector<Ds41TeacherTop128Record> *out_teacher
) {
    out_res = Ds41GenResult();
    if (prompt_ids.empty() || max_new < 1) return PT_ARGUMENT;
    int n_prompt = (int)prompt_ids.size();
    if (n_prompt >= eng.gcfg.max_seq) return PT_ARGUMENT;

    int start_pos = (cached_prefix > 0 && cached_prefix < n_prompt) ? cached_prefix : 0;
    out_res.cached_prefix = start_pos;
    if (start_pos == 0) {
        PtStatus st0 = pt_deepseek_tpu_reset_kv_caches(&eng.weights);
        if (st0 != PT_OK) return st0;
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
    std::vector<int32_t> c_toks((size_t)(pchunk > 0 ? pchunk : 1));
    std::vector<Ds41TeacherTop128Record> c_trecs((size_t)(pchunk > 0 ? pchunk : 1));

    while (pos < n_prompt) {
        int rem = n_prompt - pos;
        if (pchunk >= 2 && rem >= pchunk && (pos % 2) == 0) {
            st = run_real_backbone_call(eng, eng.exec_prefill, pchunk, &all_toks[(size_t)pos], pos,
                                        &pf_eng[(size_t)pos * pair_u16], c_toks.data(),
                                        want_trec ? c_trecs.data() : nullptr);
            if (st != PT_OK) return st;
            next_tok = c_toks[(size_t)(pchunk - 1)];
            if (want_trec) last_trec = c_trecs[(size_t)(pchunk - 1)];
            pos += pchunk;
        } else {
            st = run_real_backbone_call(eng, eng.exec_decode, 1, &all_toks[(size_t)pos], pos,
                                        &pf_eng[(size_t)pos * pair_u16], &next_tok,
                                        want_trec ? &last_trec : nullptr);
            if (st != PT_OK) return st;
            pos += 1;
        }
    }
    out_res.prefill_ms = now_ms() - t_pf0;

    auto step_sse = [&](int32_t tok) -> bool {
        if (!sse || !(eng.cfg.node_id == 0 || eng.gcfg.engram_ici_sum)) return false;
        (void)sse->on_token(tok, eng.tok);
        if (eng.gcfg.engram_ici_sum && eng.cfg.num_nodes > 1) {
            return sse->mode == DsV41StreamState::MODE_STOPPED || sse->hit_eos || sse->hit_stop_seq;
        }
        return sse->mode == DsV41StreamState::MODE_STOPPED || sse->hit_eos || sse->hit_stop_seq || !sse->client_alive;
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
    double t_dec0 = now_ms();
    std::vector<uint16_t> step_eng(pair_u16, 0);

    while (generated < max_new && pos < (int)eng.gcfg.max_seq - 1) {
        int32_t stop_flg = ((eng.cfg.node_id == 0 || eng.gcfg.engram_ici_sum) && sse_stop) ? 1 : 0;
        st = gather_distributed_engram(eng, req_seq_id, ++sub_id, all_toks, pos, 1, stop_flg, step_eng.data());
        if (st != PT_OK) return st;
        if (stop_flg != 0) break;

        st = run_real_backbone_call(eng, eng.exec_decode, 1, &cur_tok, pos, step_eng.data(),
                                    &next_tok, want_trec ? &last_trec : nullptr);
        if (st != PT_OK) return st;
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
    if (out_res.stopped_eos || sse_stop) out_res.finish_reason = "stop";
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
                if (sl >= 0 && sl < PS_BATCH_MAX_SLOTS) eng.slot_toks[sl].clear();
            }
            pthread_mutex_lock(&eng.telem_mu);
            eng.aborted_requests_total += (uint64_t)plan.n_aborted_slots;
            pthread_mutex_unlock(&eng.telem_mu);
        }
        if (n_items <= 0) {
            pthread_mutex_lock(&eng.telem_mu);
            eng.active_slots_live = 0;
            pthread_mutex_unlock(&eng.telem_mu);
            continue;
        }

        int32_t ng_drafts[PS_BATCH_SPEC_MAX_K];
        double ng_conf = 0.0;
        int ng_k = (n_items == 1 && plan.items[0].is_decode)
            ? ps_batch_propose_ngram(eng.batch_sched, plan.items[0].req_id, 4, ng_drafts, &ng_conf)
            : 0;
        PsSpecChoice sc = ps_batch_spec_choose(eng.batch_sched, n_items, ng_k, ng_conf);
        pthread_mutex_lock(&eng.telem_mu);
        eng.active_slots_live = n_items;
        eng.last_spec_source = sc.source;
        eng.last_spec_k = sc.k;
        pthread_mutex_unlock(&eng.telem_mu);

        if (eng.real_weights) {
            std::vector<int32_t> pack((size_t)B * 6u, -1);
            int32_t *tok_ids = pack.data();
            int32_t *pos_vec = tok_ids + B;
            int32_t *ng_b4   = pos_vec + B;
            for (int b = 0; b < B; b++) {
                tok_ids[b] = 0;
                pos_vec[b] = -1;
            }
            for (int i = 0; i < n_items; i++) {
                const PsBatchWorkItem &it = plan.items[i];
                int sl = it.slot;
                if (sl < 0 || sl >= B) continue;
                int p = it.pos;
                int32_t tid = 0;
                if (!it.is_decode) {
                    if (p == 0 || (int)eng.slot_toks[sl].size() < it.prompt_len) {
                        eng.slot_toks[sl].assign(it.prompt_ptr, it.prompt_ptr + it.prompt_len);
                    }
                    tid = it.prompt_ptr[p];
                } else {
                    tid = it.pending_tok;
                    if ((int)eng.slot_toks[sl].size() <= p) eng.slot_toks[sl].resize((size_t)p + 1u, tid);
                    else eng.slot_toks[sl][(size_t)p] = tid;
                }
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

            double t0 = now_ms();
            Ds41CoordCmd bcmd = { DS41_CMD_BATCH_STEP, B, 0, (int32_t)pack.size(), 0, 0, 0, 0 };
            std::vector<std::string> no_stops;
            bool ok = ds41_broadcast_cmd(eng, bcmd, pack, no_stops);
            PtStatus st = ok ? gather_dep_engram(eng, eng.coord_seq, B, pos_vec, ng_b4, step_eng.data()) : PT_DEVICE;
            int32_t out_greedy[PS_BATCH_MAX_SLOTS] = {0};
            if (st == PT_OK) {
                st = run_dep_backbone_call(eng, B, tok_ids, pos_vec, step_eng.data(), out_greedy);
            }
            double step_ms = now_ms() - t0;
            ps_batch_spec_observe(eng.batch_sched, n_items, PS_SPEC_NONE, 0, 0, step_ms, 0.0);

            for (int i = 0; i < n_items; i++) {
                const PsBatchWorkItem &it = plan.items[i];
                int sl = it.slot;
                if (st != PT_OK || sl < 0 || sl >= B) {
                    if (sl >= 0 && sl < PS_BATCH_MAX_SLOTS) eng.slot_toks[sl].clear();
                    ps_batch_fail_request(eng.batch_sched, it.req_id);
                    continue;
                }
                if (it.emit) {
                    int32_t gtok = out_greedy[sl];
                    if ((int)eng.slot_toks[sl].size() <= it.pos + 1) {
                        eng.slot_toks[sl].resize((size_t)(it.pos + 2), gtok);
                    }
                    eng.slot_toks[sl][(size_t)(it.pos + 1)] = gtok;
                    bool fin = false;
                    (void)ps_batch_publish_token(eng.batch_sched, it.req_id, gtok, false, &fin);
                    if (fin) eng.slot_toks[sl].clear();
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
    bcfg.max_step_tokens = bcfg.max_slots;
    bcfg.prefill_chunk = 1;
    bcfg.kv_budget_tokens = bcfg.max_slots * (int)eng.gcfg.max_seq;
    bcfg.enable_ngram = true;
    bcfg.enable_dspark = eng.cfg.enable_dspark;
    bcfg.max_k_ngram = 4;
    bcfg.max_k_dspark = 5;
    bcfg.draft_ms_dspark = 2.5;
    bcfg.init_base_ms = 24.0;
    bcfg.init_gamma_ms = 0.8;
    if (ps_batch_create(&bcfg, &eng.batch_sched) != 0) return false;
    if (pthread_create(&eng.batch_worker_thr, nullptr, ds41_batch_worker_main, &eng) != 0) {
        ps_batch_destroy(eng.batch_sched);
        eng.batch_sched = nullptr;
        return false;
    }
    eng.batch_worker_started = true;
    return true;
}

static int run_worker_loop(Ds41TpuEngine &eng) {
    const size_t pair_u16 = 2u * 24u * 256u;
    std::vector<uint16_t> dep_eng;
    while (true) {
        Ds41CoordCmd cmd;
        memset(&cmd, 0, sizeof(cmd));
        std::vector<int32_t> prompt_ids;
        std::vector<std::string> stops;
        if (!ds41_broadcast_cmd(eng, cmd, prompt_ids, stops)) return 1;
        if (cmd.cmd_type == DS41_CMD_EXIT) return 0;
        if (cmd.cmd_type == DS41_CMD_BATCH_STEP) {
            int B = cmd.max_new;
            if (B < 1 || B > PS_BATCH_MAX_SLOTS || prompt_ids.size() < (size_t)B * 6u) return 1;
            const int32_t *tok_ids = prompt_ids.data();
            const int32_t *pos_vec = tok_ids + B;
            const int32_t *ng_b4   = pos_vec + B;
            dep_eng.assign((size_t)B * pair_u16, 0);
            PtStatus st = gather_dep_engram(eng, eng.coord_seq, B, pos_vec, ng_b4, dep_eng.data());
            if (st == PT_OK) st = run_dep_backbone_call(eng, B, tok_ids, pos_vec, dep_eng.data(), nullptr);
            if (st != PT_OK) {
                fprintf(stderr, "[psionic-deepseek-tpu] worker %d DEP batch step failed (%d): %s\n",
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
            worker_sse.init(-1, false, "worker", 0, "deepseek-v4.1-flash-1017", cmd.is_thinking != 0, stops);
            Ds41GenResult res;
            PtStatus st = generate_real_sequence(
                eng, eng.coord_seq, prompt_ids, cmd.cached_prefix, cmd.max_new,
                cmd.stop_on_eos != 0, &worker_sse, res, nullptr);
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
        Ds41CoordCmd exit_cmd = { DS41_CMD_EXIT, 0, 0, 0, 0, 0, 0, 0 };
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

    auto finish_conn = [&]() {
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
        int max_toks = MiniJson::get_int(ctx->hreq.body, "max_completion_tokens",
                       MiniJson::get_int(ctx->hreq.body, "max_tokens", eng.cfg.max_new));
        if (max_toks < 1) max_toks = 1;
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
        breq.max_tokens = max_toks;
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
            int wrc = ps_batch_wait_event(eng.batch_sched, ticket, &ev, 100);
            if (wrc == 0) {
                if (ps_batch_socket_disconnected(cfd)) { ps_batch_cancel(eng.batch_sched, ticket); aborted = true; break; }
                continue;
            }
            if (wrc < 0 || ev.finish == PS_FINISH_ERROR || ev.finish == PS_FINISH_ABORT) { aborted = (ev.finish == PS_FINISH_ABORT); break; }
            cached_toks = ev.cached_tokens;
            if (ev.token_id >= 0) {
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
                char sj[512];
                snprintf(sj, sizeof(sj),
                         "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
                         "\"model\":\"deepseek-v4.1-flash-1017\","
                         "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}]}", rid, created);
                (void)http_send_sse_data(cfd, sj);
                (void)http_send_sse_data(cfd, "[DONE]");
            } else {
                std::string esc = MiniJson::escape(full_text);
                std::vector<char> resp(esc.size() + 640);
                int n = snprintf(resp.data(), resp.size(),
                                 "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,"
                                 "\"model\":\"deepseek-v4.1-flash-1017\","
                                 "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},\"finish_reason\":\"length\"}],"
                                 "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                                 "\"prompt_tokens_details\":{\"cached_tokens\":%d}}}",
                                 rid, created, esc.c_str(), ctx_ids.size(), comp, ctx_ids.size() + (size_t)comp, cached_toks);
                if (n > 0) http_send_json(cfd, 200, "OK", std::string(resp.data(), (size_t)n));
            }
        }
        finish_conn(); return nullptr;
    }

    DsJsonVal root;
    if (!ds_parse_json_strict(ctx->hreq.body, root) || root.type != DSJ_OBJ) {
        ds_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON request body\"}}");
        finish_conn(); return nullptr;
    }
    const DsJsonVal *msgs_v = root.get("messages");
    if (!msgs_v || msgs_v->type != DSJ_ARR || msgs_v->arr.empty()) {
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
    std::string formatted_prompt, enc_err;
    if (!ds_v41_encode_messages(msgs_vec, tm, formatted_prompt, nullptr, true, true, root.get("reasoning_effort"), tools_v, nullptr, &enc_err)) {
        ds_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":" + ds_quote_json_str(enc_err) + "}}");
        finish_conn(); return nullptr;
    }
    std::vector<int> raw_ids;
    eng.tok.encode(formatted_prompt, raw_ids, false);
    if (raw_ids.empty() || (int)raw_ids.size() + 4 >= (int)eng.gcfg.max_seq) {
        ds_http_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Prompt exceeds max_seq\"}}");
        finish_conn(); return nullptr;
    }
    std::vector<int32_t> prompt_ids(raw_ids.begin(), raw_ids.end());
    bool is_stream = false;
    if (const DsJsonVal *sv = root.get("stream")) { if (sv->type == DSJ_BOOL) is_stream = sv->bval; }
    int max_toks = std::max(eng.cfg.max_new, 2048);
    if (const DsJsonVal *mt = root.get("max_completion_tokens")) { if (mt->type == DSJ_NUM) max_toks = (int)mt->ival; }
    else if (const DsJsonVal *mt2 = root.get("max_tokens")) { if (mt2->type == DSJ_NUM) max_toks = (int)mt2->ival; }
    int max_room = (int)eng.gcfg.max_seq - (int)prompt_ids.size() - 2;
    if (max_toks < 1) max_toks = 1;
    if (max_toks > max_room) max_toks = max_room;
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
    breq.max_tokens = max_toks;
    breq.salt_id = req_tc.salt_id;
    breq.num_stop_ids = 1;
    breq.stop_ids[0] = DS_V41_TOK_EOS;
    psionic_secure_zero(&req_tc, sizeof(req_tc));

    PsBatchTicket *ticket = nullptr;
    if (ps_batch_submit(eng.batch_sched, &breq, &ticket) != 0 || !ticket) {
        ds_http_send_json(cfd, 503, "Service Unavailable", "{\"error\":{\"message\":\"Batch queue full\"}}");
        finish_conn(); return nullptr;
    }
    char rid[64];
    snprintf(rid, sizeof(rid), "chatcmpl-ds41-tpu-%llu", (unsigned long long)ctx->req_seq);
    long created = (long)time(nullptr);
    DsV41StreamState sse;
    sse.init(cfd, is_stream, rid, created, "deepseek-v4.1-flash-1017", tm == "thinking", stops);
    if (is_stream) {
        if (!ds_http_begin_sse(cfd)) {
            ps_batch_cancel(eng.batch_sched, ticket);
            ps_batch_ticket_release(eng.batch_sched, ticket);
            finish_conn(); return nullptr;
        }
        sse.emit_initial_role();
    }
    double t_req0 = now_ms(), ttft_ms = 0.0, t_first = 0.0;
    int cached_toks = 0;
    bool aborted = false, exec_err = false, stopped_eos = false;
    for (;;) {
        PsBatchEvent ev;
        int wrc = ps_batch_wait_event(eng.batch_sched, ticket, &ev, 100);
        if (wrc == 0) {
            if (ps_batch_socket_disconnected(cfd)) { ps_batch_cancel(eng.batch_sched, ticket); aborted = true; break; }
            continue;
        }
        if (wrc < 0) { exec_err = true; break; }
        cached_toks = ev.cached_tokens;
        if (ev.finish == PS_FINISH_ABORT) { aborted = true; break; }
        if (ev.finish == PS_FINISH_ERROR) { exec_err = true; break; }
        if (t_first == 0.0) { t_first = now_ms(); ttft_ms = t_first - t_req0; }
        if (ev.token_id >= 0 && ev.token_id != DS_V41_TOK_EOS) {
            bool want_stop = sse.on_token(ev.token_id, eng.tok);
            if (!sse.client_alive || (is_stream && ps_batch_socket_disconnected(cfd))) {
                ps_batch_cancel(eng.batch_sched, ticket); aborted = true; break;
            }
            if (want_stop) { ps_batch_cancel(eng.batch_sched, ticket); stopped_eos = true; break; }
        } else if (ev.token_id == DS_V41_TOK_EOS) {
            stopped_eos = true;
        }
        if (ev.finish == PS_FINISH_STOP) { stopped_eos = true; break; }
        if (ev.finish != PS_FINISH_NONE) break;
    }
    ps_batch_ticket_release(eng.batch_sched, ticket);
    if (aborted) { finish_conn(); return nullptr; }
    if (exec_err) {
        if (!is_stream) ds_http_send_json(cfd, 500, "Internal Server Error", "{\"error\":{\"message\":\"TPU DEP step failed\"}}");
        finish_conn(); return nullptr;
    }
    double dec_ms = (t_first > 0.0) ? std::max(0.001, now_ms() - t_first) : 0.0;
    double dec_tok_s = (sse.completion_tokens > 1 && dec_ms > 0.0) ? ((double)(sse.completion_tokens - 1) * 1000.0 / dec_ms) : 0.0;
    const char *fin_override = (!stopped_eos && !sse.hit_eos && !sse.hit_stop_seq && sse.all_tools.empty()) ? "length" : nullptr;
    std::string fin_json = sse.finish(fin_override, (int)prompt_ids.size(), cached_toks, ttft_ms, dec_ms, dec_tok_s, 1.0);
    if (!is_stream) ds_http_send_json(cfd, 200, "OK", fin_json);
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

    printf("[psionic-deepseek-tpu] listening on http://%s:%d (model=deepseek-v4.1-flash-1017, tp=%lld, dpa=%lld, ep=%lld, max_slots=%d, experts/rep=%lld)\n",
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

        if (hreq.method == "GET" && hreq.path == "/health") {
            int64_t now_u = (int64_t)time(nullptr);
            TpuPylonTelemetryCfg bcfg = make_pylon_cfg(eng, (int64_t)req_seq, 0);
            coax_t_TpuSpendEval sev = tpu_pylon_eval_spend(bcfg, now_u);
            int64_t n_chips = tpu_pylon_chips_for_cfg(bcfg);
            bool allow = tpu_pylon_allows_inference(sev);
            bool pylon_ready = !bcfg.provider.empty() && !bcfg.model_digest.empty() && allow;
            int eff_ttl_sec = (eng.cfg.cache_ttl_sec > 0) ? eng.cfg.cache_ttl_sec
                                                          : (eng.cfg.zdr_mode ? PSIONIC_DEFAULT_ZDR_TTL_S : 0);
            PsionicL3Stats l3s;
            psionic_l3_get_stats(eng.l3_store, &l3s);
            int max_sl = eng.real_weights ? (int)eng.gcfg.batch : std::max(1, eng.cfg.max_slots);
            int act_sl = 0;
            uint64_t abrt_tot = 0, pfx_forks = 0;
            PsSpecSource sp_src = PS_SPEC_NONE;
            int sp_k = 0;
            pthread_mutex_lock(&eng.telem_mu);
            act_sl = eng.active_slots_live;
            abrt_tot = eng.aborted_requests_total;
            pfx_forks = eng.prefix_forks_total;
            sp_src = eng.last_spec_source;
            sp_k = eng.last_spec_k;
            pthread_mutex_unlock(&eng.telem_mu);
            char j[2048];
            snprintf(j, sizeof(j),
                     "{\"ok\":%s,\"model\":\"deepseek-v4.1-flash-1017\",\"role\":\"%s\",\"n_layers\":%lld,"
                     "\"backend\":\"psionic-tpu-zero-python\",\"device\":\"%s\","
                     "\"chip\":\"%s\",\"devices\":%lld,\"chips\":%lld,"
                     "\"tp\":%lld,\"dpa_ways\":%lld,\"ep\":%lld,\"local_batch\":%lld,"
                     "\"max_slots\":%d,\"active_slots\":%d,"
                     "\"spec_source\":\"%s\",\"spec_draft_k\":%d,"
                     "\"aborted_requests\":%llu,\"prefix_forks\":%llu,"
                     "\"routed_experts\":%lld,\"experts_per_replica\":%lld,"
                     "\"dspark\":%s,\"dspark_block_size\":%lld,\"teacher_topk\":%lld,"
                     "\"zdr\":%s,\"cache_ttl_sec\":%d,"
                     "\"l3_enabled\":%s,\"l3_hits_tokens\":%llu,\"l3_blocks_written\":%llu,"
                     "\"l3_last_restore_ms\":%.3f,\"l3_last_restored_tokens\":%d,"
                     "\"spend_state\":\"%s\",\"spend_usd_cents\":%lld,\"budget_usd_cents\":%lld,"
                     "\"pylon_ready\":%s}",
                     allow ? "true" : "false",
                     eng.cfg.pd_role.c_str(),
                     (long long)eng.gcfg.n_layers,
                     eng.info.device_kind,
                     tpu_pylon_chip_str(bcfg.chip_tag),
                     (long long)bcfg.devices,
                     (long long)n_chips,
                     (long long)eng.gcfg.tp_ways,
                     (long long)eng.gcfg.dpa_ways,
                     (long long)eng.gcfg.ep_ways,
                     (long long)tpu_ds41_local_batch(eng.gcfg),
                     max_sl,
                     act_sl,
                     ds41_spec_source_str(sp_src),
                     sp_k,
                     (unsigned long long)abrt_tot,
                     (unsigned long long)pfx_forks,
                     (long long)eng.gcfg.routed_experts,
                     (long long)tpu_ds41_experts_per_replica(eng.gcfg),
                     eng.cfg.enable_dspark ? "true" : "false",
                     (long long)eng.gcfg.dspark_block,
                     (long long)eng.gcfg.teacher_topk,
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
                    ds_http_send_json(cfd, 400, "Bad Request",
                                      "{\"error\":{\"message\":\"Invalid JSON request body\"}}");
                    close(cfd);
                    continue;
                }
                const DsJsonVal *msgs_v = root.get("messages");
                if (!msgs_v || msgs_v->type != DSJ_ARR || msgs_v->arr.empty()) {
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

                std::string formatted_prompt, enc_err;
                if (!ds_v41_encode_messages(msgs_vec, tm, formatted_prompt, nullptr,
                                            true, true, root.get("reasoning_effort"),
                                            tools_v, nullptr, &enc_err)) {
                    ds_http_send_json(cfd, 400, "Bad Request",
                                      "{\"error\":{\"message\":" + ds_quote_json_str(enc_err) + "}}");
                    close(cfd);
                    continue;
                }

                std::vector<int> raw_ids;
                eng.tok.encode(formatted_prompt, raw_ids, false);
                if (raw_ids.empty() || (int)raw_ids.size() + 4 >= (int)eng.gcfg.max_seq) {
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
                int max_toks = std::max(eng.cfg.max_new, 2048);
                if (const DsJsonVal *mt = root.get("max_completion_tokens")) {
                    if (mt->type == DSJ_NUM) max_toks = (int)mt->ival;
                } else if (const DsJsonVal *mt2 = root.get("max_tokens")) {
                    if (mt2->type == DSJ_NUM) max_toks = (int)mt2->ival;
                }
                int max_room = (int)eng.gcfg.max_seq - (int)prompt_ids.size() - 2;
                if (max_toks < 1) max_toks = 1;
                if (max_toks > max_room) max_toks = max_room;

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

                Ds41CoordCmd cmd = { DS41_CMD_GEN, max_toks, 1, (int32_t)prompt_ids.size(),
                                     (tm == "thinking") ? 1 : 0, 0, 0, l3_cached_prefix };
                if (!ds41_broadcast_cmd(eng, cmd, prompt_ids, stops)) {
                    psionic_secure_zero(&req_tc, sizeof(req_tc));
                    ds_http_send_json(cfd, 500, "Internal Server Error",
                                      "{\"error\":{\"message\":\"Coordinator broadcast failed\"}}");
                    close(cfd);
                    continue;
                }

                char rid[64];
                snprintf(rid, sizeof(rid), "chatcmpl-ds41-tpu-%llu", (unsigned long long)req_seq);
                long created = (long)time(nullptr);
                DsV41StreamState sse;
                sse.init(cfd, is_stream, rid, created, "deepseek-v4.1-flash-1017", tm == "thinking", stops);
                if (is_stream) {
                    if (!ds_http_begin_sse(cfd)) sse.client_alive = false;
                    else sse.emit_initial_role();
                }

                std::vector<Ds41TeacherTop128Record> teacher_recs;
                Ds41GenResult res;
                PtStatus gst = generate_real_sequence(
                    eng, eng.coord_seq, prompt_ids, l3_cached_prefix, max_toks, true, &sse, res,
                    eng.cfg.dump_top128_path.empty() ? nullptr : &teacher_recs);
                if (gst != PT_OK) {
                    psionic_secure_zero(&req_tc, sizeof(req_tc));
                    if (!is_stream) {
                        ds_http_send_json(cfd, 500, "Internal Server Error",
                                          "{\"error\":{\"message\":\"TPU generation failed\"}}");
                    }
                    close(cfd);
                    continue;
                }

                if (eng.l3_store && eng.cfg.num_nodes == 1) {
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

                if (!eng.cfg.zdr_mode && !eng.cfg.dump_top128_path.empty()) {
                    (void)append_teacher_records(eng.cfg.dump_top128_path, teacher_recs, first_dump);
                    first_dump = false;
                }

                const char *fin_override =
                    (!res.stopped_eos && !sse.hit_eos && !sse.hit_stop_seq && sse.all_tools.empty())
                    ? "length" : nullptr;
                std::string fin_json = sse.finish(
                    fin_override, (int)prompt_ids.size(), res.cached_prefix,
                    res.prefill_ms, res.decode_ms, res.decode_tok_s, 1.0);
                if (!is_stream) {
                    ds_http_send_json(cfd, 200, "OK", fin_json);
                }
                fprintf(stderr,
                        "[psionic-deepseek-tpu] req=%llu prompt=%zu comp=%d reason_chunks=%d tools=%zu prefill=%.1fms tok/s=%.2f fin=%s\n",
                        (unsigned long long)req_seq, prompt_ids.size(), sse.completion_tokens,
                        sse.reasoning_chunks, sse.all_tools.size(), res.prefill_ms, res.decode_tok_s,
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

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need = [&](int n) -> bool { return i + n < argc; };
        if (a == "--model-dir" && need(1)) cfg.model_dir = argv[++i];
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
        else if (a == "--no-dspark") cfg.enable_dspark = false;
        else if (a == "--dspark") cfg.enable_dspark = true;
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
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else {
            fprintf(stderr, "unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (cfg.zdr_mode && !cfg.dump_top128_path.empty()) {
        fprintf(stderr, "psionic-deepseek-tpu: --dump-top128-logits is forbidden when --zdr is enabled\n");
        return 2;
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
        if (!ds_v41_encode_messages(msgs, cfg.thinking_mode, fprompt, nullptr, true, true, nullptr, nullptr, nullptr, &eerr)) {
            fprintf(stderr, "encode_messages failed: %s\n", eerr.c_str());
            rc = 1;
        } else {
            std::vector<int> rids;
            eng.tok.encode(fprompt, rids, false);
            std::vector<int32_t> pids(rids.begin(), rids.end());
            std::vector<std::string> empty_stops;
            Ds41CoordCmd cmd = { DS41_CMD_GEN, cfg.max_new, cfg.do_bench ? 0 : 1,
                                 (int32_t)pids.size(), (cfg.thinking_mode == "thinking") ? 1 : 0, 0, 0, 0 };
            if (!ds41_broadcast_cmd(eng, cmd, pids, empty_stops)) {
                rc = 1;
            } else {
                std::vector<Ds41TeacherTop128Record> recs;
                Ds41GenResult res;
                DsV41StreamState sse;
                sse.init(-1, false, "cli", (long)time(nullptr), "deepseek-v4.1-flash-1017", cfg.thinking_mode == "thinking");
                if (generate_real_sequence(eng, eng.coord_seq, pids, 0, cfg.max_new, !cfg.do_bench, &sse, res,
                                           cfg.dump_top128_path.empty() ? nullptr : &recs) != PT_OK) {
                    rc = 1;
                } else {
                    (void)sse.finish(nullptr, (int)pids.size(), 0, res.prefill_ms, res.decode_ms, res.decode_tok_s, 1.0);
                    if (!cfg.dump_top128_path.empty() && !append_teacher_records(cfg.dump_top128_path, recs, true)) {
                        rc = 1;
                    } else {
                        if (!sse.all_reasoning.empty()) printf("<think>%s</think>\n", sse.all_reasoning.c_str());
                        printf("%s\n", sse.all_content.c_str());
                        fprintf(stderr, "[psionic-deepseek-tpu] prompt=%zu gen=%zu prefill=%.1fms decode=%.1fms (%.2f tok/s)\n",
                                pids.size(), res.tokens.size(), res.prefill_ms, res.decode_ms, res.decode_tok_s);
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
