/* Firm reason: 5 (zero-Python C++14 whole-program 40-layer Qwen4-35B-A3B Cloud TPU
   inference server: links Coax-emitted StableHLO prefill/decode graphs via
   qwen4-serve-tpu-coax.h, pure-C11 PJRT host tpu-host.{h,c}, zero-HBM host-RAM PLE
   loader tpu-qwen4-loader.{h,c}, and exact 248K Qwen4 BPE + #authority chat-encode /
   <think> / <tool_call> stream parser qwen4-tokenizer.{h,c}; supports FP32->BF16
   fused PEFT LoRA + /v1/lora hot-reload, multi-slot B=1/4/8 continuous batching,
   and OpenAI /v1/chat/completions SSE streaming). */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#define _POSIX_C_SOURCE 200809L
#include <strings.h>

#include "tpu-host.h"
#include "tpu-qwen4-loader.h"
#include "qwen4-tokenizer.h"
#include "qwen4-serve-tpu-coax.h"
#ifndef PSIONIC_HAS_OACI_COAX
#define PSIONIC_HAS_OACI_COAX 1
#endif
#include "psionic-serve-security.h"
#include "psionic-exec-call.h"
#ifndef PSIONIC_EXEC_CALL_EMBEDDED
#define PSIONIC_EXEC_CALL_EMBEDDED 1
#include "psionic-exec-call.c"
#endif

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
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
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/socket.h>
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#ifndef MSG_DONTWAIT
#ifdef __APPLE__
#define MSG_DONTWAIT 0x80
#else
#define MSG_DONTWAIT 0
#endif
#endif
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static std::atomic<bool> g_shutdown(false);
#ifndef PSIONIC_QWEN4_TPU_SERVE_NO_MAIN
static void on_signal(int) { g_shutdown.store(true); }
#endif

static double now_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int64_t now_mono_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000L);
}

/* Explicit volatile zeroization barrier (immune to dead-store elimination, --zdr safe). */
static void tpu_secure_bzero(void *ptr, size_t len) {
    if (!ptr || len == 0) return;
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    while (len--) *p++ = 0;
#if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("" : : "r"(ptr) : "memory");
#endif
}

/* FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256 using psionic-exec-call's verified PsecSha256 core. */
static void tpu_sha256_bytes(const void *data, size_t len, uint8_t out32[32]) {
    PsecSha256 st;
    psec_sha_init(&st);
    if (data && len > 0) psec_sha_update(&st, (const uint8_t *)data, len);
    psec_sha_final(&st, out32);
}

static void tpu_hmac_sha256(const uint8_t *key, size_t key_len,
                            const uint8_t *msg, size_t msg_len,
                            uint8_t out32[32]) {
    uint8_t kblock[64];
    memset(kblock, 0, sizeof(kblock));
    if (key && key_len > 64) {
        tpu_sha256_bytes(key, key_len, kblock);
    } else if (key && key_len > 0) {
        memcpy(kblock, key, key_len);
    }
    uint8_t ipad[64], opad[64];
    for (int i = 0; i < 64; i++) {
        ipad[i] = (uint8_t)(kblock[i] ^ 0x36u);
        opad[i] = (uint8_t)(kblock[i] ^ 0x5cu);
    }
    uint8_t inner[32];
    PsecSha256 st;
    psec_sha_init(&st);
    psec_sha_update(&st, ipad, 64);
    if (msg && msg_len > 0) psec_sha_update(&st, msg, msg_len);
    psec_sha_final(&st, inner);

    psec_sha_init(&st);
    psec_sha_update(&st, opad, 64);
    psec_sha_update(&st, inner, 32);
    psec_sha_final(&st, out32);

    tpu_secure_bzero(kblock, sizeof(kblock));
    tpu_secure_bzero(ipad, sizeof(ipad));
    tpu_secure_bzero(opad, sizeof(opad));
    tpu_secure_bzero(inner, sizeof(inner));
}

static void tpu_derive_salt_ids(const std::string &tenant_salt, uint64_t &salt_lo, uint64_t &salt_hi) {
    static const char kPfx[] = "PSIONIC_TPU_SALT_V1:";
    PsecSha256 st;
    psec_sha_init(&st);
    psec_sha_update(&st, (const uint8_t *)kPfx, sizeof(kPfx) - 1);
    if (!tenant_salt.empty()) {
        psec_sha_update(&st, (const uint8_t *)tenant_salt.data(), tenant_salt.size());
    }
    uint8_t dig[32];
    psec_sha_final(&st, dig);
    memcpy(&salt_lo, dig, 8);
    memcpy(&salt_hi, dig + 8, 8);
}

static void tpu_compute_prefix_hmac(const std::string &tenant_salt,
                                    int lora_id, int lora_scale_milli,
                                    const int32_t *tokens, int n_tokens,
                                    uint8_t out32[32]) {
    uint8_t kblock[64];
    memset(kblock, 0, sizeof(kblock));
    if (tenant_salt.size() > 64) {
        tpu_sha256_bytes(tenant_salt.data(), tenant_salt.size(), kblock);
    } else if (!tenant_salt.empty()) {
        memcpy(kblock, tenant_salt.data(), tenant_salt.size());
    }
    uint8_t ipad[64], opad[64];
    for (int i = 0; i < 64; i++) {
        ipad[i] = (uint8_t)(kblock[i] ^ 0x36u);
        opad[i] = (uint8_t)(kblock[i] ^ 0x5cu);
    }
    int32_t meta[3] = { (int32_t)lora_id, (int32_t)lora_scale_milli, (int32_t)n_tokens };
    uint8_t inner[32];
    PsecSha256 st;
    psec_sha_init(&st);
    psec_sha_update(&st, ipad, 64);
    psec_sha_update(&st, (const uint8_t *)meta, sizeof(meta));
    if (tokens && n_tokens > 0) {
        psec_sha_update(&st, (const uint8_t *)tokens, (size_t)n_tokens * sizeof(int32_t));
    }
    psec_sha_final(&st, inner);

    psec_sha_init(&st);
    psec_sha_update(&st, opad, 64);
    psec_sha_update(&st, inner, 32);
    psec_sha_final(&st, out32);

    tpu_secure_bzero(kblock, sizeof(kblock));
    tpu_secure_bzero(ipad, sizeof(ipad));
    tpu_secure_bzero(opad, sizeof(opad));
    tpu_secure_bzero(inner, sizeof(inner));
}

static bool tpu_extract_http_header(const std::string &hdrs, const char *name, std::string &out) {
    out.clear();
    if (!name || !*name) return false;
    size_t nlen = strlen(name);
    size_t pos = 0;
    while (pos < hdrs.size()) {
        size_t eol = hdrs.find("\r\n", pos);
        if (eol == std::string::npos) eol = hdrs.size();
        if (eol > pos + nlen && hdrs[pos + nlen] == ':' &&
            strncasecmp(hdrs.c_str() + pos, name, nlen) == 0) {
            size_t v0 = pos + nlen + 1;
            while (v0 < eol && (hdrs[v0] == ' ' || hdrs[v0] == '\t')) v0++;
            size_t v1 = eol;
            while (v1 > v0 && (hdrs[v1 - 1] == ' ' || hdrs[v1 - 1] == '\t')) v1--;
            out = hdrs.substr(v0, v1 - v0);
            return true;
        }
        if (eol == hdrs.size()) break;
        pos = eol + 2;
    }
    return false;
}

/* ==========================================================================
   Lock-Free Prometheus 0.0.4 Metrics (Matches qwen4-serve.c be1b7d06 100%)
   ========================================================================== */

enum {
    TPU_PROM_ISL_BINS  = 14,
    TPU_PROM_OSL_BINS  = 10,
    TPU_PROM_TTFT_BINS = 14,
    TPU_PROM_ITL_BINS  = 15,
    TPU_PROM_E2E_BINS  = 12
};

static const int64_t k_tpu_isl_bounds[TPU_PROM_ISL_BINS - 1] = {
    64, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 1048576
};
static const int64_t k_tpu_osl_bounds[TPU_PROM_OSL_BINS - 1] = {
    16, 64, 128, 256, 512, 1024, 2048, 4096, 8192
};
static const double k_tpu_ttft_bounds[TPU_PROM_TTFT_BINS - 1] = {
    10.0, 25.0, 50.0, 100.0, 200.0, 350.0, 500.0, 1000.0, 2000.0, 3000.0, 5000.0, 10000.0, 30000.0
};
static const double k_tpu_itl_bounds[TPU_PROM_ITL_BINS - 1] = {
    5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 45.0, 50.0, 75.0, 100.0, 200.0, 500.0, 1000.0
};
static const double k_tpu_e2e_bounds[TPU_PROM_E2E_BINS - 1] = {
    50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 30000.0, 60000.0, 120000.0
};

struct TpuPromMetrics {
    std::atomic<int64_t> req_total[4]; /* 0=2xx, 1=4xx, 2=5xx, 3=aborted */
    std::atomic<int64_t> isl_bins[TPU_PROM_ISL_BINS];
    std::atomic<int64_t> isl_sum{0};
    std::atomic<int64_t> osl_bins[TPU_PROM_OSL_BINS];
    std::atomic<int64_t> osl_sum{0};
    std::atomic<int64_t> ttft_bins[TPU_PROM_TTFT_BINS];
    std::atomic<int64_t> ttft_sum_us{0};
    std::atomic<int64_t> itl_bins[TPU_PROM_ITL_BINS];
    std::atomic<int64_t> itl_sum_us{0};
    std::atomic<int64_t> e2e_bins[TPU_PROM_E2E_BINS];
    std::atomic<int64_t> e2e_sum_us{0};

    std::atomic<int64_t> prefix_toks_g1{0};
    std::atomic<int64_t> prefix_toks_g2{0};
    std::atomic<int64_t> prefix_toks_miss{0};
    std::atomic<int64_t> g1_used_bytes{0};
    std::atomic<int64_t> g2_used_bytes{0};
    std::atomic<int64_t> zdr_zeroings_total{0};
    std::atomic<int64_t> aborted_requests_total{0};
    std::atomic<int64_t> hbm_used_bytes_snap{0};
    std::atomic<int64_t> hbm_limit_bytes_snap{0};
    std::atomic<int64_t> prefill_chunk_tokens{64};
    std::atomic<int64_t> spec_drafted_total{0};
    std::atomic<int64_t> spec_accepted_total{0};
    std::atomic<int64_t> spec_rounds_mtp{0};
    std::atomic<int64_t> spec_rounds_ngram{0};
    std::atomic<int64_t> spec_rounds_tool{0};
    std::atomic<int64_t> supervisor_mode_code{0}; /* 0=SERVE_PRIMARY, 1=SERVE_SPILLOVER, 2=TRAIN_PRIMARY, 3=TRAIN_BACKFILL */
    std::atomic<int64_t> supervisor_flips_total{0};
    std::atomic<int64_t> v2_train_steps_total{0};
    std::atomic<int64_t> v2_train_steps_skipped_nonfinite{0};
    std::atomic<int64_t> v2_promotions_total{0};
    std::atomic<int64_t> v2_last_step_us{0};
    std::atomic<int64_t> v2_last_loss_milli{0};

    TpuPromMetrics() {
        for (int i = 0; i < 4; i++) req_total[i].store(0, std::memory_order_relaxed);
        for (int i = 0; i < TPU_PROM_ISL_BINS; i++) isl_bins[i].store(0, std::memory_order_relaxed);
        for (int i = 0; i < TPU_PROM_OSL_BINS; i++) osl_bins[i].store(0, std::memory_order_relaxed);
        for (int i = 0; i < TPU_PROM_TTFT_BINS; i++) ttft_bins[i].store(0, std::memory_order_relaxed);
        for (int i = 0; i < TPU_PROM_ITL_BINS; i++) itl_bins[i].store(0, std::memory_order_relaxed);
        for (int i = 0; i < TPU_PROM_E2E_BINS; i++) e2e_bins[i].store(0, std::memory_order_relaxed);
    }

    void inc_req(int status_idx) {
        if (status_idx < 0 || status_idx >= 4) return;
        req_total[status_idx].fetch_add(1, std::memory_order_relaxed);
        if (status_idx == 3) aborted_requests_total.fetch_add(1, std::memory_order_relaxed);
    }

    static void obs_int_hist(std::atomic<int64_t> *bins, std::atomic<int64_t> &sum,
                             const int64_t *bounds, int n_bounds, int64_t val) {
        if (val < 0) val = 0;
        int b = n_bounds;
        for (int i = 0; i < n_bounds; i++) {
            if (val <= bounds[i]) { b = i; break; }
        }
        bins[b].fetch_add(1, std::memory_order_relaxed);
        sum.fetch_add(val, std::memory_order_relaxed);
    }

    static void obs_ms_hist(std::atomic<int64_t> *bins, std::atomic<int64_t> &sum_us,
                            const double *bounds, int n_bounds, double ms) {
        if (!(ms >= 0.0)) ms = 0.0;
        int b = n_bounds;
        for (int i = 0; i < n_bounds; i++) {
            if (ms <= bounds[i]) { b = i; break; }
        }
        bins[b].fetch_add(1, std::memory_order_relaxed);
        sum_us.fetch_add((int64_t)llround(ms * 1000.0), std::memory_order_relaxed);
    }

    void obs_isl(int64_t n) { obs_int_hist(isl_bins, isl_sum, k_tpu_isl_bounds, TPU_PROM_ISL_BINS - 1, n); }
    void obs_osl(int64_t n) { obs_int_hist(osl_bins, osl_sum, k_tpu_osl_bounds, TPU_PROM_OSL_BINS - 1, n); }
    void obs_ttft_ms(double ms) { obs_ms_hist(ttft_bins, ttft_sum_us, k_tpu_ttft_bounds, TPU_PROM_TTFT_BINS - 1, ms); }
    void obs_itl_ms(double ms) { obs_ms_hist(itl_bins, itl_sum_us, k_tpu_itl_bounds, TPU_PROM_ITL_BINS - 1, ms); }
    void obs_e2e_ms(double ms) { obs_ms_hist(e2e_bins, e2e_sum_us, k_tpu_e2e_bounds, TPU_PROM_E2E_BINS - 1, ms); }

    static std::string prom_escape(const std::string &s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (unsigned char c : s) {
            if (c == '\\') out += "\\\\";
            else if (c == '"') out += "\\\"";
            else if (c == '\n') out += "\\n";
            else if (c >= 0x20 && c < 0x7f) out.push_back((char)c);
        }
        return out;
    }

    static void emit_int_hist(std::string &out, const char *name, const char *help,
                              const std::atomic<int64_t> *bins, const std::atomic<int64_t> &sum,
                              const int64_t *bounds, int n_bounds) {
        char line[256];
        snprintf(line, sizeof(line), "# HELP %s %s\n# TYPE %s histogram\n", name, help, name);
        out += line;
        int64_t cum = 0;
        for (int i = 0; i < n_bounds; i++) {
            cum += bins[i].load(std::memory_order_relaxed);
            snprintf(line, sizeof(line), "%s_bucket{le=\"%" PRId64 "\"} %" PRId64 "\n", name, bounds[i], cum);
            out += line;
        }
        cum += bins[n_bounds].load(std::memory_order_relaxed);
        snprintf(line, sizeof(line), "%s_bucket{le=\"+Inf\"} %" PRId64 "\n%s_sum %" PRId64 "\n%s_count %" PRId64 "\n",
                 name, cum, name, sum.load(std::memory_order_relaxed), name, cum);
        out += line;
    }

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

    void refresh_supervisor_status(const std::string &status_json_path) {
        if (status_json_path.empty()) return;
        FILE *f = fopen(status_json_path.c_str(), "rb");
        if (!f) return;
        char buf[2048];
        size_t nr = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        buf[nr] = '\0';
        std::string s(buf, nr);
        if (s.find("\"SERVE_SPILLOVER\"") != std::string::npos) supervisor_mode_code.store(1, std::memory_order_relaxed);
        else if (s.find("\"TRAIN_PRIMARY\"") != std::string::npos) supervisor_mode_code.store(2, std::memory_order_relaxed);
        else if (s.find("\"TRAIN_BACKFILL\"") != std::string::npos) supervisor_mode_code.store(3, std::memory_order_relaxed);
        else supervisor_mode_code.store(0, std::memory_order_relaxed);
        size_t tp = s.find("\"transitions\"");
        if (tp != std::string::npos) {
            size_t cl = s.find(':', tp);
            if (cl != std::string::npos) {
                long long tr = strtoll(s.c_str() + cl + 1, nullptr, 10);
                if (tr >= 0) supervisor_flips_total.store((int64_t)tr, std::memory_order_relaxed);
            }
        }
    }

    std::string format_prometheus(const std::string &model_name, const std::string &backend_name,
                                  int active_slots, int max_slots, int queue_depth) const {
        std::string out;
        out.reserve(6144);
        std::string m_esc = prom_escape(model_name.empty() ? "qwen4-tpu" : model_name);
        std::string b_esc = prom_escape(backend_name.empty() ? "tpu" : backend_name);
        char line[384];

        static const char *const k_st[4] = { "2xx", "4xx", "5xx", "aborted" };
        out += "# HELP psionic_requests_total Total inference requests by HTTP/lifecycle status.\n"
               "# TYPE psionic_requests_total counter\n";
        for (int s = 0; s < 4; s++) {
            snprintf(line, sizeof(line),
                     "psionic_requests_total{status=\"%s\",model=\"%s\",backend=\"%s\"} %" PRId64 "\n",
                     k_st[s], m_esc.c_str(), b_esc.c_str(), req_total[s].load(std::memory_order_relaxed));
            out += line;
        }

        emit_int_hist(out, "psionic_isl_tokens", "Input sequence length in tokens.",
                      isl_bins, isl_sum, k_tpu_isl_bounds, TPU_PROM_ISL_BINS - 1);
        emit_int_hist(out, "psionic_osl_tokens", "Output sequence length in tokens.",
                      osl_bins, osl_sum, k_tpu_osl_bounds, TPU_PROM_OSL_BINS - 1);
        emit_ms_hist(out, "psionic_ttft_ms", "Time to first token in milliseconds.",
                     ttft_bins, ttft_sum_us, k_tpu_ttft_bounds, TPU_PROM_TTFT_BINS - 1);
        emit_ms_hist(out, "psionic_itl_ms", "Inter-token latency in milliseconds.",
                     itl_bins, itl_sum_us, k_tpu_itl_bounds, TPU_PROM_ITL_BINS - 1);
        emit_ms_hist(out, "psionic_e2e_ms", "End-to-end request duration in milliseconds.",
                     e2e_bins, e2e_sum_us, k_tpu_e2e_bounds, TPU_PROM_E2E_BINS - 1);

        int64_t drafted = spec_drafted_total.load(std::memory_order_relaxed);
        int64_t accepted = spec_accepted_total.load(std::memory_order_relaxed);
        double spec_rate = (drafted > 0) ? ((double)accepted / (double)drafted) : 0.0;
        int64_t g1_b = g1_used_bytes.load(std::memory_order_relaxed);
        int64_t g2_b = g2_used_bytes.load(std::memory_order_relaxed);
        int64_t smode = supervisor_mode_code.load(std::memory_order_relaxed);

        char tail[4096];
        snprintf(tail, sizeof(tail),
                 "# HELP psionic_prefix_cache_tokens_total Prompt tokens served by prefix cache tier.\n"
                 "# TYPE psionic_prefix_cache_tokens_total counter\n"
                 "psionic_prefix_cache_tokens_total{tier=\"g1\"} %" PRId64 "\n"
                 "psionic_prefix_cache_tokens_total{tier=\"g2\"} %" PRId64 "\n"
                 "psionic_prefix_cache_tokens_total{tier=\"miss\"} %" PRId64 "\n"
                 "# HELP psionic_active_slots Currently active inference batch slots.\n"
                 "# TYPE psionic_active_slots gauge\n"
                 "psionic_active_slots %d\n"
                 "# HELP psionic_max_slots Configured maximum inference batch slots.\n"
                 "# TYPE psionic_max_slots gauge\n"
                 "psionic_max_slots %d\n"
                 "# HELP psionic_queue_depth Requests currently queued waiting for an inference slot.\n"
                 "# TYPE psionic_queue_depth gauge\n"
                 "psionic_queue_depth %d\n"
                 "# HELP psionic_prefill_chunk_tokens Current adaptive prefill chunk token budget.\n"
                 "# TYPE psionic_prefill_chunk_tokens gauge\n"
                 "psionic_prefill_chunk_tokens %" PRId64 "\n"
                 "# HELP psionic_spec_accept_rate Speculative decoding draft token acceptance ratio.\n"
                 "# TYPE psionic_spec_accept_rate gauge\n"
                 "psionic_spec_accept_rate %.6f\n"
                 "# HELP psionic_spec_rounds_total Speculative decoding verification rounds by drafter source.\n"
                 "# TYPE psionic_spec_rounds_total counter\n"
                 "psionic_spec_rounds_total{source=\"mtp\"} %" PRId64 "\n"
                 "psionic_spec_rounds_total{source=\"ngram\"} %" PRId64 "\n"
                 "psionic_spec_rounds_total{source=\"tool\"} %" PRId64 "\n"
                 "# HELP psionic_accelerator_mem_used_bytes Accelerator device memory allocated in bytes.\n"
                 "# TYPE psionic_accelerator_mem_used_bytes gauge\n"
                 "psionic_accelerator_mem_used_bytes %" PRId64 "\n"
                 "# HELP psionic_g1_used_bytes Tier-G1 accelerator prefix cache bytes in use.\n"
                 "# TYPE psionic_g1_used_bytes gauge\n"
                 "psionic_g1_used_bytes %" PRId64 "\n"
                 "# HELP psionic_g2_used_bytes Tier-G2 host RAM prefix cache bytes in use.\n"
                 "# TYPE psionic_g2_used_bytes gauge\n"
                 "psionic_g2_used_bytes %" PRId64 "\n"
                 "# HELP psionic_g2_ram_used_bytes Tier-G2 host RAM prefix cache bytes in use.\n"
                 "# TYPE psionic_g2_ram_used_bytes gauge\n"
                 "psionic_g2_ram_used_bytes %" PRId64 "\n"
                 "# HELP psionic_zdr_zeroings_total Zero-data-retention memory zeroing operations completed.\n"
                 "# TYPE psionic_zdr_zeroings_total counter\n"
                 "psionic_zdr_zeroings_total %" PRId64 "\n"
                 "# HELP psionic_aborted_requests_total Total client-aborted or cancelled inference requests.\n"
                 "# TYPE psionic_aborted_requests_total counter\n"
                 "psionic_aborted_requests_total %" PRId64 "\n"
                 "# HELP psionic_tpu_supervisor_mode Active dual-mode Cloud TPU supervisor state.\n"
                 "# TYPE psionic_tpu_supervisor_mode gauge\n"
                 "psionic_tpu_supervisor_mode{state=\"SERVE_PRIMARY\"} %d\n"
                 "psionic_tpu_supervisor_mode{state=\"SERVE_SPILLOVER\"} %d\n"
                 "psionic_tpu_supervisor_mode{state=\"TRAIN_PRIMARY\"} %d\n"
                 "psionic_tpu_supervisor_mode{state=\"TRAIN_BACKFILL\"} %d\n"
                 "# HELP psionic_tpu_mode_flips_total Total dual-mode Cloud TPU supervisor state transitions.\n"
                 "# TYPE psionic_tpu_mode_flips_total counter\n"
                 "psionic_tpu_mode_flips_total %" PRId64 "\n"
                 "# HELP psionic_tpu_v2_train_steps_total Total V2 zero-flip co-resident background LoRA training micro-steps completed.\n"
                 "# TYPE psionic_tpu_v2_train_steps_total counter\n"
                 "psionic_tpu_v2_train_steps_total %" PRId64 "\n"
                 "# HELP psionic_tpu_v2_promotions_total Total Quarantine-Gated atomic staging-to-live LoRA promotions.\n"
                 "# TYPE psionic_tpu_v2_promotions_total counter\n"
                 "psionic_tpu_v2_promotions_total %" PRId64 "\n"
                 "# HELP psionic_tpu_v2_last_step_ms Duration of the most recent V2 co-resident training micro-step in milliseconds.\n"
                 "# TYPE psionic_tpu_v2_last_step_ms gauge\n"
                 "psionic_tpu_v2_last_step_ms %.3f\n"
                 "# HELP psionic_tpu_v2_last_loss Cross-entropy loss of the most recent V2 co-resident training micro-step.\n"
                 "# TYPE psionic_tpu_v2_last_loss gauge\n"
                 "psionic_tpu_v2_last_loss %.4f\n",
                 prefix_toks_g1.load(std::memory_order_relaxed),
                 prefix_toks_g2.load(std::memory_order_relaxed),
                 prefix_toks_miss.load(std::memory_order_relaxed),
                 active_slots,
                 max_slots > 0 ? max_slots : 1,
                 queue_depth,
                 prefill_chunk_tokens.load(std::memory_order_relaxed),
                 spec_rate,
                 spec_rounds_mtp.load(std::memory_order_relaxed),
                 spec_rounds_ngram.load(std::memory_order_relaxed),
                 spec_rounds_tool.load(std::memory_order_relaxed),
                 hbm_used_bytes_snap.load(std::memory_order_relaxed),
                 g1_b, g2_b, g2_b,
                 zdr_zeroings_total.load(std::memory_order_relaxed),
                 aborted_requests_total.load(std::memory_order_relaxed),
                 smode == 0 ? 1 : 0,
                 smode == 1 ? 1 : 0,
                 smode == 2 ? 1 : 0,
                 smode == 3 ? 1 : 0,
                 supervisor_flips_total.load(std::memory_order_relaxed),
                 v2_train_steps_total.load(std::memory_order_relaxed),
                 v2_promotions_total.load(std::memory_order_relaxed),
                 (double)v2_last_step_us.load(std::memory_order_relaxed) * 1e-3,
                 (double)v2_last_loss_milli.load(std::memory_order_relaxed) * 1e-3);
        out += tail;
        return out;
    }
};

static bool tpu_is_metrics_authorized(int fd, const std::string &hdrs, const std::string &metrics_token) {
    if (!metrics_token.empty()) {
        std::string auth;
        if (tpu_extract_http_header(hdrs, "Authorization", auth)) {
            if (auth.size() >= 7 && strncasecmp(auth.c_str(), "Bearer ", 7) == 0) {
                size_t p = 7;
                while (p < auth.size() && (auth[p] == ' ' || auth[p] == '\t')) p++;
                std::string got = auth.substr(p);
                size_t want_n = metrics_token.size();
                size_t got_n = got.size();
                unsigned char diff = (want_n == got_n) ? 0u : 1u;
                size_t cmp_n = std::min(want_n, got_n);
                for (size_t i = 0; i < cmp_n; i++) {
                    diff |= (unsigned char)metrics_token[i] ^ (unsigned char)got[i];
                }
                if (diff == 0u && want_n > 0u) return true;
            }
        }
        return false;
    }
    struct sockaddr_storage ss{};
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

/* ==========================================================================
   Two-Tier G1 (TPU HBM Ring) + G2 (Host RAM LRU) Salted Prefix Snapshot Pool
   ========================================================================== */

enum TpuPrefixTier {
    TPU_PFX_NONE = 0,
    TPU_PFX_G1   = 1,
    TPU_PFX_G2   = 2
};

struct TpuPrefixG2Blob {
    int kv_bucket = 0;
    size_t total_bytes = 0;
    std::vector<float> ple;                         /* [PH * HD] (replicated -> 1 copy) */
    std::vector<std::vector<float>> gc;             /* [exec_devs][LG * GH * CD_loc] */
    std::vector<std::vector<float>> gs;             /* [exec_devs][LG * HV_loc * GD * GD] */
    std::vector<std::vector<int8_t>> qk_q8;         /* [kv_unique][LQ * HKV_loc * kv_bucket * AD] */
    std::vector<std::vector<float>> qk_sc;          /* [kv_unique][LQ * HKV_loc * kv_bucket] */
    std::vector<std::vector<int8_t>> qv_q8;         /* [kv_unique][LQ * HKV_loc * kv_bucket * AD] */
    std::vector<std::vector<float>> qv_sc;          /* [kv_unique][LQ * HKV_loc * kv_bucket] */
    std::vector<uint8_t> opaque_test_blob;          /* Used in host-only unit tests */

    void zero_and_clear() {
        if (!ple.empty()) tpu_secure_bzero(ple.data(), ple.size() * sizeof(float));
        for (auto &v : gc) if (!v.empty()) tpu_secure_bzero(v.data(), v.size() * sizeof(float));
        for (auto &v : gs) if (!v.empty()) tpu_secure_bzero(v.data(), v.size() * sizeof(float));
        for (auto &v : qk_q8) if (!v.empty()) tpu_secure_bzero(v.data(), v.size() * sizeof(int8_t));
        for (auto &v : qk_sc) if (!v.empty()) tpu_secure_bzero(v.data(), v.size() * sizeof(float));
        for (auto &v : qv_q8) if (!v.empty()) tpu_secure_bzero(v.data(), v.size() * sizeof(int8_t));
        for (auto &v : qv_sc) if (!v.empty()) tpu_secure_bzero(v.data(), v.size() * sizeof(float));
        if (!opaque_test_blob.empty()) tpu_secure_bzero(opaque_test_blob.data(), opaque_test_blob.size());
        ple.clear(); gc.clear(); gs.clear();
        qk_q8.clear(); qk_sc.clear(); qv_q8.clear(); qv_sc.clear();
        opaque_test_blob.clear();
        total_bytes = 0;
    }
};

struct TpuPrefixEntry {
    bool valid = false;
    TpuPrefixTier tier = TPU_PFX_NONE;
    int g1_idx = -1;
    uint64_t salt_lo = 0;
    uint64_t salt_hi = 0;
    uint8_t hmac32[32] = {0};
    int lora_id = 0;
    int lora_scale_milli = 1000;
    int n_tokens = 0;
    std::vector<int32_t> tokens;
    int64_t entry_bytes = 0;
    int64_t created_ms = 0;
    int64_t last_access_ms = 0;
    int64_t expires_ms = 0;
    std::shared_ptr<TpuPrefixG2Blob> g2;

    void zero_and_reset(bool zdr_zero, uint64_t &zdr_count_out) {
        if (g2) {
            if (zdr_zero) {
                g2->zero_and_clear();
                zdr_count_out++;
            }
            g2.reset();
        }
        if (!tokens.empty()) {
            if (zdr_zero) tpu_secure_bzero(tokens.data(), tokens.size() * sizeof(int32_t));
            tokens.clear();
        }
        tpu_secure_bzero(hmac32, sizeof(hmac32));
        valid = false;
        tier = TPU_PFX_NONE;
        g1_idx = -1;
        entry_bytes = 0;
        n_tokens = 0;
    }
};

struct TpuPrefixPool {
    int g1_max_slots = 0;
    int64_t g1_slot_bytes = 0;
    int64_t g1_cap_bytes = 0;
    int64_t g2_cap_bytes = 0;
    bool zdr_mode = false;
    int ttl_sec = 0;

    int64_t g1_used_bytes = 0;
    int64_t g2_used_bytes = 0;
    int g1_active = 0;
    uint64_t g1_hits = 0;
    uint64_t g2_hits = 0;
    uint64_t misses = 0;
    uint64_t g1_demotions = 0;
    uint64_t g2_evictions = 0;
    uint64_t ttl_sweeps = 0;
    uint64_t zdr_zeroings = 0;
    double last_g1_restore_ms = 0.0;
    double last_g2_restore_ms = 0.0;

    std::vector<bool> g1_occupied;
    std::vector<TpuPrefixEntry> entries;

    void configure(int g1_slots, int64_t per_g1_slot_bytes, int64_t g2_mb, bool zdr, int ttl_s) {
        clear();
        g1_max_slots = std::max(0, std::min(64, g1_slots));
        g1_slot_bytes = std::max<int64_t>(0, per_g1_slot_bytes);
        g1_cap_bytes = (int64_t)g1_max_slots * g1_slot_bytes;
        g2_cap_bytes = (g2_mb > 0) ? (g2_mb * 1024LL * 1024LL) : 0;
        zdr_mode = zdr;
        ttl_sec = ttl_s;
        g1_occupied.assign((size_t)g1_max_slots, false);
    }

    int64_t effective_ttl_ms() const {
        return (int64_t)tpu_q4_prefix_zdr_ttl_ms(zdr_mode, ttl_sec);
    }

    int alloc_free_g1_slot() {
        for (int i = 0; i < g1_max_slots; i++) {
            if (!g1_occupied[(size_t)i]) {
                g1_occupied[(size_t)i] = true;
                return i;
            }
        }
        return -1;
    }

    int find_lru_entry(TpuPrefixTier tier) const {
        int best = -1;
        int64_t best_t = INT64_MAX;
        for (size_t i = 0; i < entries.size(); i++) {
            if (!entries[i].valid || entries[i].tier != tier) continue;
            if (entries[i].last_access_ms < best_t) {
                best_t = entries[i].last_access_ms;
                best = (int)i;
            }
        }
        return best;
    }

    int sweep_expired(int64_t now_ms) {
        int swept = 0;
        for (auto &e : entries) {
            if (!e.valid) continue;
            if (e.expires_ms > 0 && now_ms >= e.expires_ms) {
                if (e.tier == TPU_PFX_G1) {
                    if (e.g1_idx >= 0 && e.g1_idx < g1_max_slots) g1_occupied[(size_t)e.g1_idx] = false;
                    g1_used_bytes = std::max<int64_t>(0, g1_used_bytes - e.entry_bytes);
                    g1_active = std::max(0, g1_active - 1);
                } else if (e.tier == TPU_PFX_G2) {
                    g2_used_bytes = std::max<int64_t>(0, g2_used_bytes - e.entry_bytes);
                }
                e.zero_and_reset(true, zdr_zeroings);
                ttl_sweeps++;
                swept++;
            }
        }
        return swept;
    }

    /* Lookup longest 64-token aligned matching prefix strictly under the EXACT same tenant salt & LoRA! */
    int lookup_index(const std::string &tenant_salt, int lora_id, int lora_scale_milli,
                     const int32_t *tokens, int n_tokens, int64_t now_ms, int &out_matched_tokens) {
        out_matched_tokens = 0;
        sweep_expired(now_ms);
        if (!tokens || n_tokens <= 64) { misses++; return -1; }
        uint64_t slo = 0, shi = 0;
        tpu_derive_salt_ids(tenant_salt, slo, shi);

        int best_idx = -1;
        int best_len = 0;
        for (size_t i = 0; i < entries.size(); i++) {
            const TpuPrefixEntry &e = entries[i];
            if (!tpu_q4_prefix_salt_match(slo, shi, e.salt_lo, e.salt_hi, e.valid, now_ms, e.expires_ms)) {
                continue;
            }
            if (e.lora_id != lora_id || e.lora_scale_milli != lora_scale_milli) continue;
            int cand = (int)tpu_q4_prefix_match_len(n_tokens, e.n_tokens, 64);
            if (cand != e.n_tokens || cand <= best_len) continue;
            if ((int)e.tokens.size() != cand) continue;
            uint8_t h[32];
            tpu_compute_prefix_hmac(tenant_salt, lora_id, lora_scale_milli, tokens, cand, h);
            if (memcmp(h, e.hmac32, 32) != 0) continue;
            if (memcmp(e.tokens.data(), tokens, (size_t)cand * sizeof(int32_t)) != 0) continue;
            best_idx = (int)i;
            best_len = cand;
        }
        if (best_idx >= 0) {
            entries[(size_t)best_idx].last_access_ms = now_ms;
            out_matched_tokens = best_len;
            if (entries[(size_t)best_idx].tier == TPU_PFX_G1) g1_hits++;
            else g2_hits++;
            return best_idx;
        }
        misses++;
        return -1;
    }

    bool evict_one_g2() {
        int vi = find_lru_entry(TPU_PFX_G2);
        if (vi < 0) return false;
        TpuPrefixEntry &e = entries[(size_t)vi];
        g2_used_bytes = std::max<int64_t>(0, g2_used_bytes - e.entry_bytes);
        e.zero_and_reset(true, zdr_zeroings);
        g2_evictions++;
        return true;
    }

    int find_exact_entry(uint64_t slo, uint64_t shi, const uint8_t hmac32[32],
                         int lora_id, int lora_scale_milli, int n_aligned) const {
        for (size_t i = 0; i < entries.size(); i++) {
            const TpuPrefixEntry &e = entries[i];
            if (!e.valid) continue;
            if (e.salt_lo == slo && e.salt_hi == shi &&
                e.lora_id == lora_id && e.lora_scale_milli == lora_scale_milli &&
                e.n_tokens == n_aligned && memcmp(e.hmac32, hmac32, 32) == 0) {
                return (int)i;
            }
        }
        return -1;
    }

    int alloc_entry_slot() {
        for (size_t i = 0; i < entries.size(); i++) {
            if (!entries[i].valid) return (int)i;
        }
        entries.emplace_back();
        return (int)entries.size() - 1;
    }

    void clear() {
        for (auto &e : entries) {
            if (e.valid) e.zero_and_reset(true, zdr_zeroings);
        }
        entries.clear();
        g1_occupied.assign((size_t)g1_max_slots, false);
        g1_used_bytes = 0;
        g2_used_bytes = 0;
        g1_active = 0;
    }
};

static inline float q4_bf16_to_f32(uint16_t u) {
    uint32_t w = (uint32_t)u << 16;
    float f = 0.0f;
    memcpy(&f, &w, 4);
    return f;
}

static inline uint16_t q4_f32_to_bf16(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t w = 0;
    if (e == 0) {
        if (m == 0) w = s;
        else {
            e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            w = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        w = s | 0x7F800000u | (m << 13);
    } else {
        w = s | ((e + 112) << 23) | (m << 13);
    }
    float f = 0.0f;
    memcpy(&f, &w, 4);
    return f;
}

static void mkdir_p(const std::string &dir) {
    std::string cur;
    for (size_t i = 0; i < dir.size(); i++) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' && cur.size() > 1) (void)mkdir(cur.c_str(), 0755);
    }
    if (!cur.empty()) (void)mkdir(cur.c_str(), 0755);
}

/* ==========================================================================
   PEFT LoRA Safetensors Reader (Pure C++14, Zero Python)
   ========================================================================== */

struct PeftTensor {
    int dtype = 0; /* 1=BF16, 2=F32, 3=F16 */
    int64_t rows = 0;
    int64_t cols = 0;
    const uint8_t *ptr = nullptr;
};

struct PeftLoraPair {
    PeftTensor A; /* [R, K] */
    PeftTensor B; /* [N, R] */
    bool has_a = false;
    bool has_b = false;
};

struct PeftLoraBundle {
    int fd = -1;
    size_t file_size = 0;
    const uint8_t *mmap_base = nullptr;
    double scale = 1.0;
    int r = 0;
    double alpha = 0.0;
    bool use_rslora = false;
    std::string path;
    std::map<std::string, PeftLoraPair> pairs; /* keyed by normalized "layers.X...." */

    void close() {
        if (mmap_base && mmap_base != MAP_FAILED) {
            munmap((void *)mmap_base, file_size);
        }
        if (fd >= 0) ::close(fd);
        fd = -1; file_size = 0; mmap_base = nullptr;
        pairs.clear(); path.clear();
        scale = 1.0; r = 0; alpha = 0.0; use_rslora = false;
    }

    ~PeftLoraBundle() { close(); }

    static std::string normalize_key(const std::string &raw, bool &is_a, bool &is_b) {
        is_a = false; is_b = false;
        std::string s = raw;
        const char *prefixes[] = {
            "base_model.model.model.language_model.",
            "base_model.model.language_model.",
            "base_model.model.model.",
            "base_model.model.",
            "model.language_model.",
            "model."
        };
        for (const char *p : prefixes) {
            size_t len = strlen(p);
            if (s.compare(0, len, p) == 0) { s = s.substr(len); break; }
        }
        auto ends_with = [&](const char *suf) -> bool {
            size_t sl = strlen(suf);
            return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
        };
        if (ends_with(".lora_A.weight")) { is_a = true; s.resize(s.size() - 14); }
        else if (ends_with(".lora_A.default.weight")) { is_a = true; s.resize(s.size() - 22); }
        else if (ends_with(".lora_B.weight")) { is_b = true; s.resize(s.size() - 14); }
        else if (ends_with(".lora_B.default.weight")) { is_b = true; s.resize(s.size() - 22); }
        return s;
    }

    bool load(const std::string &input_path, double override_scale, std::string &err) {
        close();
        if (input_path.empty()) return true;
        std::string st_path = input_path;
        std::string cfg_path;
        struct stat st{};
        if (stat(input_path.c_str(), &st) != 0) {
            err = "cannot stat LoRA path: " + input_path;
            return false;
        }
        if (S_ISDIR(st.st_mode)) {
            st_path = input_path + "/adapter_model.safetensors";
            cfg_path = input_path + "/adapter_config.json";
        } else {
            size_t sl = input_path.find_last_of('/');
            if (sl != std::string::npos) cfg_path = input_path.substr(0, sl) + "/adapter_config.json";
            else cfg_path = "adapter_config.json";
        }

        /* Optional adapter_config.json parsing for exact r / lora_alpha / use_rslora */
        scale = 1.0;
        FILE *cf = fopen(cfg_path.c_str(), "rb");
        if (cf) {
            std::string cfg_txt;
            char tmp[4096];
            size_t nr = fread(tmp, 1, sizeof(tmp) - 1, cf);
            fclose(cf);
            tmp[nr] = '\0';
            cfg_txt = tmp;
            auto find_num = [&](const char *key, double &out) -> bool {
                std::string pat = std::string("\"") + key + "\"";
                size_t p = cfg_txt.find(pat);
                if (p == std::string::npos) return false;
                p = cfg_txt.find(':', p + pat.size());
                if (p == std::string::npos) return false;
                char *ep = nullptr;
                double v = strtod(cfg_txt.c_str() + p + 1, &ep);
                if (ep == cfg_txt.c_str() + p + 1) return false;
                out = v;
                return true;
            };
            double rv = 0.0, av = 0.0;
            bool has_r = find_num("r", rv);
            bool has_a = find_num("lora_alpha", av);
            size_t up = cfg_txt.find("\"use_rslora\"");
            if (up != std::string::npos) {
                size_t tp = cfg_txt.find("true", up);
                size_t fp = cfg_txt.find("false", up);
                if (tp != std::string::npos && (fp == std::string::npos || tp < fp)) use_rslora = true;
            }
            if (has_r && rv > 0.0) {
                r = (int)llround(rv);
                alpha = has_a ? av : rv;
                scale = use_rslora ? (alpha / sqrt((double)r)) : (alpha / (double)r);
            }
        }
        if (override_scale > 0.0) scale = override_scale;

        fd = ::open(st_path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open safetensors: " + st_path; return false; }
        if (fstat(fd, &st) != 0 || st.st_size < 16) {
            err = "invalid safetensors file: " + st_path;
            close();
            return false;
        }
        file_size = (size_t)st.st_size;
        mmap_base = (const uint8_t *)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mmap_base == MAP_FAILED) {
            mmap_base = nullptr;
            err = "mmap failed on: " + st_path;
            close();
            return false;
        }
        uint64_t hlen = 0;
        memcpy(&hlen, mmap_base, 8);
        if (hlen == 0 || 8u + hlen > file_size) {
            err = "corrupt safetensors header in: " + st_path;
            close();
            return false;
        }
        const uint8_t *data_base = mmap_base + 8u + hlen;
        std::string hdr((const char *)(mmap_base + 8u), (size_t)hlen);

        /* Minimal exact JSON object walker over top-level tensor entries */
        size_t pos = 0;
        auto skip_ws = [&]() { while (pos < hdr.size() && (unsigned char)hdr[pos] <= ' ') pos++; };
        auto parse_str = [&](std::string &out) -> bool {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] != '"') return false;
            pos++;
            out.clear();
            while (pos < hdr.size() && hdr[pos] != '"') {
                if (hdr[pos] == '\\' && pos + 1 < hdr.size()) pos++;
                out.push_back(hdr[pos++]);
            }
            if (pos >= hdr.size()) return false;
            pos++;
            return true;
        };
        auto skip_val = [&]() {
            skip_ws();
            if (pos >= hdr.size()) return;
            if (hdr[pos] == '{' || hdr[pos] == '[') {
                char op = hdr[pos], cl = (op == '{') ? '}' : ']';
                int depth = 1; pos++;
                bool in_s = false;
                while (pos < hdr.size() && depth > 0) {
                    char c = hdr[pos++];
                    if (in_s) { if (c == '\\' && pos < hdr.size()) pos++; else if (c == '"') in_s = false; }
                    else { if (c == '"') in_s = true; else if (c == op) depth++; else if (c == cl) depth--; }
                }
            } else if (hdr[pos] == '"') {
                std::string dummy; parse_str(dummy);
            } else {
                while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']') pos++;
            }
        };

        skip_ws();
        if (pos < hdr.size() && hdr[pos] == '{') pos++;
        while (pos < hdr.size()) {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] == '}') break;
            std::string key;
            if (!parse_str(key)) break;
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == ':') pos++;
            skip_ws();
            if (key == "__metadata__") {
                skip_val();
            } else if (pos < hdr.size() && hdr[pos] == '{') {
                size_t obj_start = pos;
                skip_val();
                std::string obj = hdr.substr(obj_start, pos - obj_start);
                bool is_a = false, is_b = false;
                std::string norm = normalize_key(key, is_a, is_b);
                if (is_a || is_b) {
                    PeftTensor pt{};
                    if (obj.find("\"F32\"") != std::string::npos) pt.dtype = 2;
                    else if (obj.find("\"BF16\"") != std::string::npos) pt.dtype = 1;
                    else if (obj.find("\"F16\"") != std::string::npos) pt.dtype = 3;
                    size_t sp = obj.find("\"shape\"");
                    if (sp != std::string::npos) {
                        size_t lb = obj.find('[', sp);
                        if (lb != std::string::npos) {
                            char *ep = nullptr;
                            pt.rows = strtoll(obj.c_str() + lb + 1, &ep, 10);
                            if (ep && *ep == ',') pt.cols = strtoll(ep + 1, &ep, 10);
                        }
                    }
                    size_t op = obj.find("\"data_offsets\"");
                    uint64_t o0 = 0, o1 = 0;
                    if (op != std::string::npos) {
                        size_t lb = obj.find('[', op);
                        if (lb != std::string::npos) {
                            char *ep = nullptr;
                            o0 = strtoull(obj.c_str() + lb + 1, &ep, 10);
                            if (ep && *ep == ',') o1 = strtoull(ep + 1, &ep, 10);
                        }
                    }
                    if (pt.dtype > 0 && pt.rows > 0 && pt.cols > 0 &&
                        8u + hlen + o1 <= file_size && o1 >= o0) {
                        pt.ptr = data_base + o0;
                        PeftLoraPair &lp = pairs[norm];
                        if (is_a) { lp.A = pt; lp.has_a = true; }
                        else { lp.B = pt; lp.has_b = true; }
                    }
                }
            } else {
                skip_val();
            }
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == ',') pos++;
        }
        path = st_path;
        return true;
    }

    static inline float read_elem(const PeftTensor &t, size_t idx) {
        if (t.dtype == 2) return ((const float *)t.ptr)[idx];
        if (t.dtype == 1) return q4_bf16_to_f32(((const uint16_t *)t.ptr)[idx]);
        if (t.dtype == 3) return f16_to_f32(((const uint16_t *)t.ptr)[idx]);
        return 0.0f;
    }

    /* Fuse W'[n, k] = f32_to_bf16(bf16_to_f32(W[n, k]) + scale * sum_r B[n, r] * A[r, k]) */
    bool fuse_into_bf16(const std::string &norm_name, uint16_t *w_bf16, int64_t N, int64_t K, double *out_rel_delta) const {
        auto it = pairs.find(norm_name);
        if (it == pairs.end() || !it->second.has_a || !it->second.has_b) return false;
        const PeftTensor &A = it->second.A;
        const PeftTensor &B = it->second.B;
        if (A.cols != K || B.rows != N || A.rows != B.cols) {
            fprintf(stderr, "[lora] SHAPE mismatch on %s: base=[%lld,%lld] A=[%lld,%lld] B=[%lld,%lld]\n",
                    norm_name.c_str(), (long long)N, (long long)K,
                    (long long)A.rows, (long long)A.cols, (long long)B.rows, (long long)B.cols);
            return false;
        }
        const int64_t R = A.rows;
        std::vector<float> af((size_t)R * (size_t)K), bf((size_t)N * (size_t)R);
        for (size_t i = 0; i < af.size(); i++) af[i] = read_elem(A, i);
        for (size_t i = 0; i < bf.size(); i++) bf[i] = read_elem(B, i);

        const float sc = (float)scale;
        double d_sq = 0.0, w_sq = 0.0;
        #pragma omp parallel for reduction(+:d_sq,w_sq) schedule(static)
        for (int64_t n = 0; n < N; n++) {
            const float *brow = bf.data() + (size_t)n * (size_t)R;
            uint16_t *wrow = w_bf16 + (size_t)n * (size_t)K;
            for (int64_t k = 0; k < K; k++) {
                float delta = 0.0f;
                for (int64_t r = 0; r < R; r++) delta += brow[r] * af[(size_t)r * (size_t)K + (size_t)k];
                delta *= sc;
                float orig = q4_bf16_to_f32(wrow[k]);
                wrow[k] = q4_f32_to_bf16(orig + delta);
                d_sq += (double)delta * (double)delta;
                w_sq += (double)orig * (double)orig;
            }
        }
        if (out_rel_delta) *out_rel_delta = sqrt(d_sq / (w_sq > 1e-12 ? w_sq : 1.0));
        return true;
    }
};

/* ==========================================================================
   Zero-Model Rolling N-gram & Deterministic XML <tool_call> Drafters (IE-19)
   ========================================================================== */

struct TpuSlotNgramDrafter {
    static constexpr size_t TAB_SIZE = 8192;
    static constexpr size_t TAB_MASK = TAB_SIZE - 1;
    struct Entry {
        uint64_t key = 0;
        int32_t next_pos = -1;
    };
    std::vector<Entry> tab4;
    std::vector<Entry> tab3;
    size_t indexed_len = 0;

    static inline uint64_t mix64(uint64_t x) {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x ? x : 1ULL;
    }

    static inline uint64_t hash3(int32_t a, int32_t b, int32_t c) {
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        h = mix64(h ^ (uint32_t)a);
        h = mix64(h ^ ((uint64_t)(uint32_t)b << 17));
        h = mix64(h ^ ((uint64_t)(uint32_t)c << 33));
        return h;
    }

    static inline uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t h = hash3(a, b, c);
        return mix64(h ^ ((uint64_t)(uint32_t)d << 11));
    }

    void reset() {
        if (!tab4.empty()) {
            for (auto &e : tab4) { e.key = 0; e.next_pos = -1; }
        }
        if (!tab3.empty()) {
            for (auto &e : tab3) { e.key = 0; e.next_pos = -1; }
        }
        indexed_len = 0;
    }

    void ensure_alloc() {
        if (tab4.empty()) tab4.assign(TAB_SIZE, Entry{});
        if (tab3.empty()) tab3.assign(TAB_SIZE, Entry{});
    }

    void ingest(const std::vector<int32_t> &toks) {
        if (toks.size() <= indexed_len || toks.size() < 4) return;
        ensure_alloc();
        size_t start = (indexed_len >= 3) ? indexed_len : 3;
        for (size_t i = start; i + 1 < toks.size(); i++) {
            int32_t np = (int32_t)(i + 1);
            uint64_t k3 = hash3(toks[i - 2], toks[i - 1], toks[i]);
            tab3[k3 & TAB_MASK] = Entry{ k3, np };
            if (i >= 3) {
                uint64_t k4 = hash4(toks[i - 3], toks[i - 2], toks[i - 1], toks[i]);
                tab4[k4 & TAB_MASK] = Entry{ k4, np };
            }
        }
        indexed_len = (toks.size() > 0) ? (toks.size() - 1) : 0;
    }

    int draft(const std::vector<int32_t> &toks, int32_t cur_tok, int k_want, int32_t *out_draft) const {
        if (k_want < 1 || k_want > 3 || !out_draft || tab3.empty()) return 0;
        const size_t n = toks.size();
        if (n < 3) return 0;
        auto try_match = [&](int32_t pos, bool is4) -> int {
            if (pos < (is4 ? 4 : 3) || (size_t)pos >= n) return 0;
            /* Verify exact suffix equality to eliminate any 64-bit hash collision */
            if (toks[(size_t)pos - 1] != cur_tok) return 0;
            if (toks[(size_t)pos - 2] != toks[n - 1]) return 0;
            if (toks[(size_t)pos - 3] != toks[n - 2]) return 0;
            if (is4 && toks[(size_t)pos - 4] != toks[n - 3]) return 0;
            int got = 0;
            for (int s = 0; s < k_want && (size_t)(pos + s) < n; s++) {
                int32_t tk = toks[(size_t)(pos + s)];
                if (tk < 0) break;
                out_draft[got++] = tk;
            }
            return got;
        };
        if (n >= 4 && !tab4.empty()) {
            uint64_t k4 = hash4(toks[n - 3], toks[n - 2], toks[n - 1], cur_tok);
            const Entry &e4 = tab4[k4 & TAB_MASK];
            if (e4.key == k4 && e4.next_pos >= 0) {
                int g4 = try_match(e4.next_pos, true);
                if (g4 >= 2) return g4;
            }
        }
        uint64_t k3 = hash3(toks[n - 2], toks[n - 1], cur_tok);
        const Entry &e3 = tab3[k3 & TAB_MASK];
        if (e3.key == k3 && e3.next_pos >= 0) {
            int g3 = try_match(e3.next_pos, false);
            if (g3 >= 2) return g3;
        }
        return 0;
    }
};

struct TpuToolScaffoldDrafter {
    static bool ends_with(const std::string &s, const char *sfx) {
        size_t sl = strlen(sfx);
        return s.size() >= sl && s.compare(s.size() - sl, sl, sfx) == 0;
    }

    /* Plan deterministic XML <tool_call> suffix bytes using #authority q4_xml_skip_plan
       when tools_json is present, with grammar-exact tag-transition fallback otherwise. */
    static std::string plan_xml_suffix(const std::string &acc_text, const std::string &tools_json) {
        if (acc_text.empty()) return std::string();
        size_t tc_open = acc_text.rfind("<tool_call>");
        if (tc_open == std::string::npos) return std::string();
        size_t tc_close = acc_text.rfind("</tool_call>");
        if (tc_close != std::string::npos && tc_close > tc_open) return std::string();

        if (!tools_json.empty()) {
            coax_t_Q4ParseState st{};
            st.phase = 3; /* Q4P_PHASE_TOOLS */
            st.cursor = (int64_t)tc_open;
            coax_v_t_Q4ParseState sv = { &st, 1 };
            std::vector<coax_t_JvNode> jnodes(1024);
            coax_v_t_JvNode jv = { jnodes.data(), (int64_t)jnodes.size() };
            char out_buf[256];
            coax_v_u8 ov = { (uint8_t *)out_buf, (int64_t)sizeof(out_buf) };
            coax_string acc_s = { acc_text.data(), (int64_t)acc_text.size() };
            coax_string tj_s = { tools_json.data(), (int64_t)tools_json.size() };
            int64_t n = q4_xml_skip_plan(sv, acc_s, tj_s, jv, ov);
            if (n > 0 && n <= (int64_t)sizeof(out_buf)) {
                return std::string(out_buf, (size_t)n);
            }
        }
        /* Grammar-exact Qwen4 XML tag transitions */
        if (ends_with(acc_text, "<tool_call>")) return "\n<function=";
        if (ends_with(acc_text, "<tool_call>\n")) return "<function=";
        if (ends_with(acc_text, "</parameter>\n</")) return "function>\n</tool_call>";
        if (ends_with(acc_text, "</function>")) return "\n</tool_call>";
        if (ends_with(acc_text, "</function>\n")) return "</tool_call>";
        return std::string();
    }

    static int draft_tokens(const Qwen4Tokenizer *tok,
                            const std::string &acc_text,
                            const std::string &tools_json,
                            int32_t last_tok,
                            int k_want,
                            int32_t *out_draft) {
        if (!tok || k_want < 1 || k_want > 3 || !out_draft) return 0;
        std::string sfx = plan_xml_suffix(acc_text, tools_json);
        if (sfx.empty()) return 0;

        int32_t ids[32] = {0};
        size_t n_ids = 0;

        /* Prefer BPE-aligned continuation starting from last_tok so greedy verification matches 100% */
        char last_piece[128] = {0};
        size_t lplen = 0;
        if (last_tok >= 0 &&
            qwen4_tokenizer_decode(tok, &last_tok, 1, 0, last_piece, sizeof(last_piece) - 1, &lplen) == QWEN4_OK &&
            lplen > 0) {
            std::string comb(last_piece, lplen);
            comb += sfx;
            int32_t mids[32] = {0};
            size_t n_mids = 0;
            if (qwen4_tokenize_segment(tok, comb.data(), comb.size(), 1, mids, 32, &n_mids) == QWEN4_OK &&
                n_mids >= 2 && mids[0] == last_tok) {
                int got = std::min(k_want, (int)(n_mids - 1));
                for (int i = 0; i < got; i++) out_draft[i] = mids[i + 1];
                return got;
            }
        }
        if (qwen4_tokenize_segment(tok, sfx.data(), sfx.size(), 1, ids, 32, &n_ids) == QWEN4_OK && n_ids >= 2) {
            int got = std::min(k_want, (int)n_ids);
            for (int i = 0; i < got; i++) out_draft[i] = ids[i];
            return got;
        }
        return 0;
    }
};

/* ==========================================================================
   Core 40-Layer Whole-Program TPU Engine
   ========================================================================== */

struct ServeCliConfig {
    std::string model_dir;
    std::string tokenizer_path;
    std::string lora_path;
    double lora_scale = -1.0; /* <=0 => auto from adapter_config.json */
    std::string cache_dir = "/mnt/q4/pjrt_cache";
    std::string host = "0.0.0.0";
    int port = 8080;
    std::string served_model_name = "qwen4-35b-a3b";
    int max_slots = 32;
    int prefill_chunk = 64;
    int short_prefill_chunk = 32;
    int batched_prefill_max_toks = 48;
    int max_ctx = 4096;
    int long_prefill_chunk = -1; /* -1 => auto via #authority tpu_q4_default_long_prefill_chunk (1024 v5e, 2048 v6e) */
    int think_budget = 0;      /* >0: default per-slot <think> token cap before graceful \n</think>\n\n */
    bool think_budget_wrapup = false; /* Inject Qwen ThinkingBudgetProcessor graceful wrap-up sentence before </think> */
    bool loop_guard = false;          /* --loop-guard: 256-tok sliding-window 4-gram (>=3x) & 8x tail-run anti-loop penalty */
    int think_budget_low = 0;  /* optional effort-specific caps */
    int think_budget_med = 0;
    int think_budget_high = 0;
    int norm_add_one = -1; /* -1=auto, 0=off, 1=on */
    bool moe_int8 = true;
    std::string weight_quant = "moe-int8"; /* "moe-int8"|"int8"|"moe-int4"|"int4"|"fp8"|"moe-fp8"|"bf16"|"nvfp4" */
    std::string nvfp4_scales_path;         /* Optional clean-room STEM activation-calibrated NVFP4 scales (Q4NVFP4S) */
    std::string nvfp4_model_dir;           /* Optional ModelOpt pre-quantized NVFP4 safetensors dir (RadixArk/Qwen4-35B-A3B-NVFP4) */
    float nvfp4_gptq_scale = 1.00f;        /* Proximal/Ledoit-Wolf shrinkage step in [0, 1] for gate_up_proj GPTQ */
    float nvfp4_dn_gptq_scale = 0.00f;     /* Proximal/Ledoit-Wolf shrinkage step in [0, 1] for down_proj GPTQ */
    int moe_dense_min_n = 8;   /* RC-07: token-compacted bucketed MoE active for N >= 8 */
    bool tp_attn = true;
    int kv_tile = 512;
    int prefix_g1_slots = 8;        /* On-device TPU HBM G1 prefix ring (0=off) */
    int64_t prefix_g2_mb = 131072;  /* Host RAM G2 prefix LRU cap in MiB (default 128 GiB; 0=off) */
    int prefix_ttl_sec = 0;         /* Prefix TTL in sec (0 => off, or 900s under --zdr) */
    bool zdr_mode = false;          /* --zdr: strict TTL + explicit_bzero on eviction/shutdown */
    int lora_bank_k = 8;            /* Dynamic per-slot LoRA cartridge bank size K_max (0=off, 2..16) */
    int lora_bank_rank = 0;         /* 0=auto (32 without pre-fused --lora, 64 with pre-fused --lora) */
    std::vector<std::pair<std::string, std::string>> lora_cartridges; /* name -> path */
    std::string metrics_token;      /* Bearer token for non-loopback GET /metrics */
    std::string supervisor_status_json = "/tmp/oa-tpu-supervisor-status.json";
    bool enable_exec_vm = false;    /* OO-06: inline <exec_call> exec-vm-v1 decode loop */
    int exec_vm_fuel_max = PS_EXEC_DEFAULT_FUEL_MAX;
    std::string exec_modules_dir;
    std::string spec_mode = "auto"; /* RC-08 / IE-19: auto | dflash2 | mtp | ngram | off */
    std::string dflash_dir;         /* Optional RadixArk/Qwen4-35B-A3B-Dflash2 dir (auto-discovers <model_dir>/../dflash2) */
    bool no_dflash = false;         /* --no-dflash: disable DFlash2 auto-discovery */
    int spec_max_slots = 4;         /* Max concurrent decode batch B eligible for speculation (0..4) */
    int spec_k = 2;                 /* Default MTP draft horizon K (1..3; DFlash2 uses K=7 at B=1) */
    bool enable_v2_interleave = false; /* IE-20: V2 single-process zero-flip co-resident SERVE+TRAIN */
    int v2_train_seq_len = 32;         /* Micro-step sequence length T (4..128) */
    int64_t v2_cooldown_ms = 250;      /* Idle cooldown after most recent serve turn (ms) */
    int64_t v2_hbm_floor_mb = 1024;    /* Free HBM safety floor per chip (MiB) */
    double v2_lr = 1e-4;               /* Surgical L11-L24 AdamW learning rate */
    std::string v2_train_data;         /* Optional text/JSONL training corpus path */
    std::string v2_checkpoint_dir;     /* Optional async background resume_state.bin dir */
    int v2_checkpoint_every = 25;      /* Async checkpoint flush interval in steps */
    std::string v2_quarantine_ed25519_pk_hex;  /* #1255 (SEC-04): 64-hex Ed25519 Quarantine verifier pubkey */
    std::string v2_quarantine_mldsa65_pk_hex;  /* #1255 (SEC-04): 3904-hex ML-DSA-65 Quarantine verifier pubkey */
    std::string v2_quarantine_mldsa65_pk_file; /* #1255 (SEC-04): Optional path to ML-DSA-65 Quarantine pubkey hex */
    bool verify_parity = false;
    std::string verify_oaci_addr; /* Optional --verify-oaci HOST:PORT live OACI+IR7 verifier */
    bool run_bench = false;
    int bench_decode_steps = 64;
    double tpu_hourly_usd = 11.33;
};

/* Block-16 Actorder Cholesky GPTQ factor builder from clean-room STEM FP64 input Hessian H_in [D * D]:
   1. Orders 16-column NVFP4 hardware micro-blocks descending by block trace sum_{j=0..15} H[16b+j, 16b+j],
      and orders the 16 columns within each micro-block descending by H[c, c] -> perm_out[0..D-1].
      Because perm_out[16*pb .. 16*pb+15] stays strictly inside hardware block b = blk_order[pb],
      every quantized row remains 100% bit-exact hardware NVFP4 (1 UE4M3 scale per 16 contiguous cols).
   2. Computes damped FP64 Cholesky H_perm + damp*I = L L^T, H_perm^-1 = L^-T L^-1 = C_low C_low^T,
      and emits G_perm_out[p * D + k] = -(C_low[k, p] / C_low[p, p]) for k > p (0 for k <= p). */
static inline bool q4_compute_gptq_actorder_prop_f64(
    const double *H_in, int D, double damp_rel, int32_t *perm_out, float *G_perm_out
) {
    if (!H_in || !perm_out || !G_perm_out || D < 16 || (D % 16) != 0) return false;
    const int NB = D / 16;
    std::vector<std::pair<double, int>> blk_scores((size_t)NB);
    double trace_sum = 0.0;
    for (int b = 0; b < NB; b++) {
        double bt = 0.0;
        for (int j = 0; j < 16; j++) {
            int c = 16 * b + j;
            double d = H_in[(size_t)c * (size_t)D + (size_t)c];
            if (!std::isfinite(d) || d < 0.0) return false;
            bt += d;
        }
        blk_scores[(size_t)b] = { -bt, b };
        trace_sum += bt;
    }
    std::sort(blk_scores.begin(), blk_scores.end());
    for (int pb = 0; pb < NB; pb++) {
        int orig_b = blk_scores[(size_t)pb].second;
        std::pair<double, int> cols16[16];
        for (int j = 0; j < 16; j++) {
            int c = 16 * orig_b + j;
            cols16[j] = { -H_in[(size_t)c * (size_t)D + (size_t)c], c };
        }
        std::sort(cols16, cols16 + 16);
        for (int j = 0; j < 16; j++) perm_out[16 * pb + j] = (int32_t)cols16[j].second;
    }

    const double mean_diag = (trace_sum > 1e-18) ? (trace_sum / (double)D) : 1.0;
    const double damp = ((damp_rel > 1e-6) ? damp_rel : 0.01) * mean_diag;
    std::vector<double> Hp((size_t)D * (size_t)D, 0.0);
    for (int p1 = 0; p1 < D; p1++) {
        int c1 = perm_out[p1];
        for (int p2 = 0; p2 < D; p2++) {
            int c2 = perm_out[p2];
            Hp[(size_t)p1 * (size_t)D + (size_t)p2] =
                0.5 * (H_in[(size_t)c1 * (size_t)D + (size_t)c2] + H_in[(size_t)c2 * (size_t)D + (size_t)c1]);
        }
        Hp[(size_t)p1 * (size_t)D + (size_t)p1] += damp;
    }

    /* 1. Lower-triangular Cholesky: Hp = L * L^T */
    std::vector<double> L((size_t)D * (size_t)D, 0.0);
    for (int i = 0; i < D; i++) {
        const double *Li = L.data() + (size_t)i * (size_t)D;
        for (int j = 0; j <= i; j++) {
            const double *Lj = L.data() + (size_t)j * (size_t)D;
            double s = Hp[(size_t)i * (size_t)D + (size_t)j];
            for (int k = 0; k < j; k++) s -= Li[k] * Lj[k];
            if (i == j) {
                if (!(s > 1e-24)) return false;
                L[(size_t)i * (size_t)D + (size_t)i] = sqrt(s);
            } else {
                L[(size_t)i * (size_t)D + (size_t)j] = s / Lj[j];
            }
        }
    }

    /* 2. Invert lower-triangular L -> Linv (lower-triangular) */
    std::vector<double> Linv((size_t)D * (size_t)D, 0.0);
    for (int i = 0; i < D; i++) {
        double inv_ii = 1.0 / L[(size_t)i * (size_t)D + (size_t)i];
        Linv[(size_t)i * (size_t)D + (size_t)i] = inv_ii;
        for (int j = 0; j < i; j++) {
            double s = 0.0;
            for (int k = j; k < i; k++) {
                s += L[(size_t)i * (size_t)D + (size_t)k] * Linv[(size_t)k * (size_t)D + (size_t)j];
            }
            Linv[(size_t)i * (size_t)D + (size_t)j] = -s * inv_ii;
        }
    }
    L.clear(); L.shrink_to_fit();

    /* 3. Form Hinv = Linv^T * Linv */
    std::vector<double> Hinv((size_t)D * (size_t)D, 0.0);
    for (int i = 0; i < D; i++) {
        for (int j = i; j < D; j++) {
            double s = 0.0;
            for (int k = j; k < D; k++) {
                s += Linv[(size_t)k * (size_t)D + (size_t)i] * Linv[(size_t)k * (size_t)D + (size_t)j];
            }
            Hinv[(size_t)i * (size_t)D + (size_t)j] = s;
            Hinv[(size_t)j * (size_t)D + (size_t)i] = s;
        }
    }
    Linv.clear(); Linv.shrink_to_fit();

    /* 4. Lower-triangular Cholesky of Hinv: Hinv = Clow * Clow^T (so U = Clow^T has Hinv = U^T * U) */
    std::vector<double> Clow((size_t)D * (size_t)D, 0.0);
    for (int i = 0; i < D; i++) {
        const double *Ci = Clow.data() + (size_t)i * (size_t)D;
        for (int j = 0; j <= i; j++) {
            const double *Cj = Clow.data() + (size_t)j * (size_t)D;
            double s = Hinv[(size_t)i * (size_t)D + (size_t)j];
            for (int k = 0; k < j; k++) s -= Ci[k] * Cj[k];
            if (i == j) {
                if (!(s > 1e-30)) return false;
                Clow[(size_t)i * (size_t)D + (size_t)i] = sqrt(s);
            } else {
                Clow[(size_t)i * (size_t)D + (size_t)j] = s / Cj[j];
            }
        }
    }

    memset(G_perm_out, 0, (size_t)D * (size_t)D * sizeof(float));
    for (int p = 0; p < D; p++) {
        double diag_p = Clow[(size_t)p * (size_t)D + (size_t)p];
        /* Store exact OBQ Schur-complement inverse-Hessian diagonal 1 / Clow[p,p]^2 on diagonal */
        G_perm_out[(size_t)p * (size_t)D + (size_t)p] = (float)(1.0 / (diag_p * diag_p));
        for (int k = p + 1; k < D; k++) {
            G_perm_out[(size_t)p * (size_t)D + (size_t)k] =
                (float)(-Clow[(size_t)k * (size_t)D + (size_t)p] / diag_p);
        }
    }
    return true;
}

/* Clean-room STEM activation-calibrated NVFP4 per-channel input, SwiGLU intermediate & GPTQ factors */
struct Nvfp4StemScales {
    static constexpr uint64_t MAGIC = 0x51344E5646503453ULL; /* "Q4NVFP4S" */
    uint32_t version = 1;
    int32_t n_layers = 0;
    int32_t n_experts = 0;
    int32_t d_model = 0;
    int32_t d_ff = 0;
    int64_t n_seqs = 0;
    int64_t n_tokens = 0;
    float ple_fp8_scale = 0.0f;
    char corpus_sha256[65] = {0};
    std::vector<float> in_rms;        /* [n_layers * d_model] */
    std::vector<float> mid_rms;       /* [n_layers * n_experts * d_ff] */
    std::vector<int32_t> act_perm;    /* [n_layers * d_model] when version >= 2 */
    std::vector<float> gptq_g;        /* [n_layers * d_model * d_model] when version >= 2 */
    std::vector<int16_t> dn_act_perm; /* [n_layers * n_experts * d_ff] when version >= 3 */
    std::vector<float> dn_schur_wt;   /* [n_layers * n_experts * d_ff] when version >= 3 */
    std::vector<uint16_t> dn_gptq_ut; /* [n_layers * n_experts * (d_ff*(d_ff-1)/2)] BF16 when version >= 3 */

    size_t dn_ut_per_exp() const {
        return (d_ff > 1) ? ((size_t)d_ff * (size_t)(d_ff - 1) / 2u) : 0u;
    }

    bool has_gptq() const {
        return version >= 2 &&
               act_perm.size() == (size_t)n_layers * (size_t)d_model &&
               gptq_g.size() == (size_t)n_layers * (size_t)d_model * (size_t)d_model;
    }

    bool has_dn_gptq() const {
        const size_t ne = (size_t)n_layers * (size_t)n_experts;
        return version >= 3 && has_gptq() &&
               dn_act_perm.size() == ne * (size_t)d_ff &&
               dn_schur_wt.size() == ne * (size_t)d_ff &&
               dn_gptq_ut.size() == ne * dn_ut_per_exp();
    }

    void unpack_dn_gptq(int il, int e, int32_t *perm_out, float *g_out) const {
        const int FF = d_ff;
        const size_t ie = (size_t)il * (size_t)n_experts + (size_t)e;
        const int16_t *sp = dn_act_perm.data() + ie * (size_t)FF;
        const float *sw = dn_schur_wt.data() + ie * (size_t)FF;
        const uint16_t *sut = dn_gptq_ut.data() + ie * dn_ut_per_exp();
        for (int p = 0; p < FF; p++) perm_out[p] = (int32_t)sp[p];
        memset(g_out, 0, (size_t)FF * (size_t)FF * sizeof(float));
        size_t u = 0;
        for (int p = 0; p < FF; p++) {
            g_out[(size_t)p * (size_t)FF + (size_t)p] = sw[p];
            for (int k = p + 1; k < FF; k++) {
                g_out[(size_t)p * (size_t)FF + (size_t)k] = q4_bf16_to_f32(sut[u++]);
            }
        }
    }

    bool valid_for(int L, int E, int D, int FF) const {
        if (!(n_layers == L && n_experts == E && d_model == D && d_ff == FF &&
              in_rms.size() == (size_t)L * (size_t)D &&
              mid_rms.size() == (size_t)L * (size_t)E * (size_t)FF)) {
            return false;
        }
        if (version >= 2 && !has_gptq()) return false;
        if (version >= 3 && !has_dn_gptq()) return false;
        return true;
    }

    bool save(const std::string &path) const {
        if (n_layers <= 0 || n_experts <= 0 || d_model <= 0 || d_ff <= 0) return false;
        if (!valid_for(n_layers, n_experts, d_model, d_ff)) return false;
        std::string tmp = path + ".tmp";
        FILE *f = fopen(tmp.c_str(), "wb");
        if (!f) return false;
        const uint64_t magic = MAGIC;
        bool ok = (fwrite(&magic, 8, 1, f) == 1 &&
                   fwrite(&version, 4, 1, f) == 1 &&
                   fwrite(&n_layers, 4, 1, f) == 1 &&
                   fwrite(&n_experts, 4, 1, f) == 1 &&
                   fwrite(&d_model, 4, 1, f) == 1 &&
                   fwrite(&d_ff, 4, 1, f) == 1 &&
                   fwrite(&n_seqs, 8, 1, f) == 1 &&
                   fwrite(&n_tokens, 8, 1, f) == 1 &&
                   fwrite(&ple_fp8_scale, 4, 1, f) == 1 &&
                   fwrite(corpus_sha256, 1, 64, f) == 64 &&
                   fwrite(in_rms.data(), 4, in_rms.size(), f) == in_rms.size() &&
                   fwrite(mid_rms.data(), 4, mid_rms.size(), f) == mid_rms.size());
        if (ok && version >= 2) {
            ok = (fwrite(act_perm.data(), 4, act_perm.size(), f) == act_perm.size() &&
                  fwrite(gptq_g.data(), 4, gptq_g.size(), f) == gptq_g.size());
        }
        if (ok && version >= 3) {
            ok = (fwrite(dn_act_perm.data(), 2, dn_act_perm.size(), f) == dn_act_perm.size() &&
                  fwrite(dn_schur_wt.data(), 4, dn_schur_wt.size(), f) == dn_schur_wt.size() &&
                  fwrite(dn_gptq_ut.data(), 2, dn_gptq_ut.size(), f) == dn_gptq_ut.size());
        }
        fflush(f);
        fclose(f);
        if (!ok) { (void)unlink(tmp.c_str()); return false; }
        return rename(tmp.c_str(), path.c_str()) == 0;
    }

    bool load(const std::string &path) {
        FILE *f = fopen(path.c_str(), "rb");
        if (!f) return false;
        uint64_t magic = 0;
        uint32_t ver = 0;
        int32_t L = 0, E = 0, D = 0, FF = 0;
        int64_t ns = 0, nt = 0;
        float ps = 0.0f;
        char csha[65] = {0};
        bool ok = (fread(&magic, 8, 1, f) == 1 && magic == MAGIC &&
                   fread(&ver, 4, 1, f) == 1 && (ver >= 1 && ver <= 3) &&
                   fread(&L, 4, 1, f) == 1 && L > 0 && L <= 128 &&
                   fread(&E, 4, 1, f) == 1 && E > 0 && E <= 1024 &&
                   fread(&D, 4, 1, f) == 1 && D > 0 && D <= 16384 &&
                   fread(&FF, 4, 1, f) == 1 && FF > 0 && FF <= 16384 &&
                   fread(&ns, 8, 1, f) == 1 &&
                   fread(&nt, 8, 1, f) == 1 &&
                   fread(&ps, 4, 1, f) == 1 &&
                   fread(csha, 1, 64, f) == 64);
        if (!ok) { fclose(f); return false; }
        std::vector<float> ir((size_t)L * (size_t)D);
        std::vector<float> mr((size_t)L * (size_t)E * (size_t)FF);
        ok = (fread(ir.data(), 4, ir.size(), f) == ir.size() &&
              fread(mr.data(), 4, mr.size(), f) == mr.size());
        std::vector<int32_t> ap;
        std::vector<float> gg;
        if (ok && ver >= 2) {
            ap.resize((size_t)L * (size_t)D);
            gg.resize((size_t)L * (size_t)D * (size_t)D);
            ok = (fread(ap.data(), 4, ap.size(), f) == ap.size() &&
                  fread(gg.data(), 4, gg.size(), f) == gg.size());
        }
        std::vector<int16_t> dap;
        std::vector<float> dsw;
        std::vector<uint16_t> dut;
        if (ok && ver >= 3) {
            const size_t ne = (size_t)L * (size_t)E;
            const size_t ut_len = (FF > 1) ? ((size_t)FF * (size_t)(FF - 1) / 2u) : 0u;
            dap.resize(ne * (size_t)FF);
            dsw.resize(ne * (size_t)FF);
            dut.resize(ne * ut_len);
            ok = (fread(dap.data(), 2, dap.size(), f) == dap.size() &&
                  fread(dsw.data(), 4, dsw.size(), f) == dsw.size() &&
                  fread(dut.data(), 2, dut.size(), f) == dut.size());
        }
        fclose(f);
        if (!ok) return false;
        for (float v : ir) if (!std::isfinite(v) || v < 0.0f) return false;
        for (float v : mr) if (!std::isfinite(v) || v < 0.0f) return false;
        if (ver >= 2) {
            for (int il = 0; il < L; il++) {
                std::vector<uint8_t> seen((size_t)D, 0);
                for (int d = 0; d < D; d++) {
                    int32_t idx_c = ap[(size_t)il * (size_t)D + (size_t)d];
                    if (idx_c < 0 || idx_c >= D || seen[(size_t)idx_c]) return false;
                    seen[(size_t)idx_c] = 1;
                }
            }
            for (float g : gg) if (!std::isfinite(g)) return false;
        }
        if (ver >= 3) {
            const size_t ne = (size_t)L * (size_t)E;
            for (size_t ie = 0; ie < ne; ie++) {
                std::vector<uint8_t> seen((size_t)FF, 0);
                for (int f_i = 0; f_i < FF; f_i++) {
                    int32_t idx_c = (int32_t)dap[ie * (size_t)FF + (size_t)f_i];
                    if (idx_c < 0 || idx_c >= FF || seen[(size_t)idx_c]) return false;
                    seen[(size_t)idx_c] = 1;
                }
            }
            for (float w : dsw) if (!std::isfinite(w) || w < 0.0f) return false;
        }
        version = ver; n_layers = L; n_experts = E; d_model = D; d_ff = FF;
        n_seqs = ns; n_tokens = nt; ple_fp8_scale = (std::isfinite(ps) && ps > 0.0f) ? ps : 0.0f;
        memcpy(corpus_sha256, csha, 64); corpus_sha256[64] = '\0';
        in_rms.swap(ir);
        mid_rms.swap(mr);
        act_perm.swap(ap);
        gptq_g.swap(gg);
        dn_act_perm.swap(dap);
        dn_schur_wt.swap(dsw);
        dn_gptq_ut.swap(dut);
        return true;
    }
};

/* Exact ModelOpt 0.48 NVFP4 Safetensors Expert Loader (RadixArk/Qwen4-35B-A3B-NVFP4):
   Directly mmaps packed E2M1 U8 weights + F8_E4M3FN/16 block scales + F32 weight_scale_2
   (plus layers.1.ple.ple_embedding.ngram_embedding.weight_scale) and unpacks into BF16. */
struct ModelOptNvfp4ProjRef {
    const uint8_t *w_u8 = nullptr;
    const uint8_t *sc_e4m3 = nullptr;
    float ws2 = 0.0f;
    bool has_w = false;
    bool has_sc = false;
    bool has_ws2 = false;
};

struct ModelOptNvfp4Experts {
    struct ShardMmap {
        int fd = -1;
        size_t file_size = 0;
        const uint8_t *base = nullptr;
    };

    int n_layers = 0;
    int n_experts = 0;
    int n_embd = 0;
    int n_ff = 0;
    float ple_fp8_scale = 0.0f;
    float f8_e4m3fn_lut[256];
    std::vector<ShardMmap> shards;
    std::vector<ModelOptNvfp4ProjRef> refs; /* [n_layers * n_experts * 3] (0=gate, 1=up, 2=down) */

    ModelOptNvfp4Experts() {
        for (uint32_t b = 0; b < 256u; b++) {
            uint32_t s = (b >> 7) & 1u;
            uint32_t e = (b >> 3) & 0xFu;
            uint32_t m = b & 0x7u;
            float val = 0.0f;
            if (e == 0u) val = ldexpf((float)m, -9);
            else if (e == 15u && m == 7u) val = 0.0f;
            else val = ldexpf((float)(8u + m), (int)e - 10);
            f8_e4m3fn_lut[b] = s ? -val : val;
        }
    }

    void close() {
        for (ShardMmap &sh : shards) {
            if (sh.base && sh.base != MAP_FAILED) munmap((void *)sh.base, sh.file_size);
            if (sh.fd >= 0) ::close(sh.fd);
        }
        shards.clear();
        refs.clear();
        n_layers = n_experts = n_embd = n_ff = 0;
        ple_fp8_scale = 0.0f;
    }

    ~ModelOptNvfp4Experts() { close(); }

    void unpack_matrix_bf16(const ModelOptNvfp4ProjRef &pr, uint16_t *dst_bf16, int rows, int cols) const {
        static const float e2m1_lut[16] = {
             0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        const int n_blk = cols / 16;
        const int row_bytes = cols / 2;
        const float ws2 = pr.ws2;
        for (int r = 0; r < rows; r++) {
            const uint8_t *wr = pr.w_u8 + (size_t)r * (size_t)row_bytes;
            const uint8_t *sr = pr.sc_e4m3 + (size_t)r * (size_t)n_blk;
            uint16_t *dr = dst_bf16 + (size_t)r * (size_t)cols;
            for (int b = 0; b < n_blk; b++) {
                float eff = f8_e4m3fn_lut[sr[b]] * ws2;
                const uint8_t *wb = wr + b * 8;
                uint16_t *db = dr + b * 16;
                for (int k = 0; k < 8; k++) {
                    uint8_t byte = wb[k];
                    db[2 * k]     = q4_f32_to_bf16(e2m1_lut[byte & 0xFu] * eff);
                    db[2 * k + 1] = q4_f32_to_bf16(e2m1_lut[(byte >> 4) & 0xFu] * eff);
                }
            }
        }
    }

    void unpack_expert_pair_bf16(int il, int e, uint16_t *d_gu, uint16_t *d_dn, int FF, int D) const {
        const size_t base = ((size_t)il * (size_t)n_experts + (size_t)e) * 3u;
        unpack_matrix_bf16(refs[base + 0u], d_gu, FF, D);
        unpack_matrix_bf16(refs[base + 1u], d_gu + (size_t)FF * (size_t)D, FF, D);
        unpack_matrix_bf16(refs[base + 2u], d_dn, D, FF);
    }

    bool parse_shard_file(const std::string &st_path, std::string &err) {
        int fd = ::open(st_path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open ModelOpt safetensors: " + st_path; return false; }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 16) {
            ::close(fd);
            err = "invalid ModelOpt safetensors: " + st_path;
            return false;
        }
        size_t fsz = (size_t)st.st_size;
        const uint8_t *mb = (const uint8_t *)mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mb == MAP_FAILED) {
            ::close(fd);
            err = "mmap failed on: " + st_path;
            return false;
        }
        ShardMmap sm; sm.fd = fd; sm.file_size = fsz; sm.base = mb;
        shards.push_back(sm);

        uint64_t hlen = 0;
        memcpy(&hlen, mb, 8);
        if (hlen == 0 || 8u + hlen > fsz) {
            err = "corrupt safetensors header in: " + st_path;
            return false;
        }
        const uint8_t *data_base = mb + 8u + hlen;
        const char *hdr = (const char *)(mb + 8u);
        const size_t hsz = (size_t)hlen;

        size_t pos = 0;
        auto skip_ws = [&]() { while (pos < hsz && (unsigned char)hdr[pos] <= ' ') pos++; };
        auto parse_str = [&](std::string &out) -> bool {
            skip_ws();
            if (pos >= hsz || hdr[pos] != '"') return false;
            pos++;
            out.clear();
            while (pos < hsz && hdr[pos] != '"') {
                if (hdr[pos] == '\\' && pos + 1 < hsz) pos++;
                out.push_back(hdr[pos++]);
            }
            if (pos >= hsz) return false;
            pos++;
            return true;
        };
        auto skip_obj_and_extract_offsets = [&](uint64_t &off0, uint64_t &off1, bool &got_offs) -> bool {
            got_offs = false;
            skip_ws();
            if (pos >= hsz || hdr[pos] != '{') return false;
            size_t obj_start = pos;
            int depth = 1; pos++;
            bool in_s = false;
            while (pos < hsz && depth > 0) {
                char c = hdr[pos++];
                if (in_s) { if (c == '\\' && pos < hsz) pos++; else if (c == '"') in_s = false; }
                else { if (c == '"') in_s = true; else if (c == '{') depth++; else if (c == '}') depth--; }
            }
            if (depth != 0) return false;
            size_t obj_end = pos;
            const char *needle = "\"data_offsets\"";
            const size_t nlen = strlen(needle);
            const char *found = nullptr;
            if (obj_end - obj_start >= nlen) {
                const char *end_s = hdr + obj_end - nlen;
                for (const char *q = hdr + obj_start; q <= end_s; q++) {
                    if (q[0] == '"' && memcmp(q, needle, nlen) == 0) { found = q; break; }
                }
            }
            if (found) {
                const char *p = found + strlen(needle);
                const char *endp = hdr + obj_end;
                while (p < endp && *p != '[') p++;
                if (p < endp && *p == '[') {
                    p++;
                    char *ep1 = nullptr, *ep2 = nullptr;
                    unsigned long long a = strtoull(p, &ep1, 10);
                    if (ep1 && ep1 > p) {
                        p = ep1;
                        while (p < endp && (*p == ',' || (unsigned char)*p <= ' ')) p++;
                        unsigned long long b = strtoull(p, &ep2, 10);
                        if (ep2 && ep2 > p) { off0 = (uint64_t)a; off1 = (uint64_t)b; got_offs = true; }
                    }
                }
            }
            return true;
        };

        skip_ws();
        if (pos >= hsz || hdr[pos] != '{') { err = "header not JSON object: " + st_path; return false; }
        pos++;
        std::string key;
        while (pos < hsz) {
            skip_ws();
            if (pos < hsz && hdr[pos] == '}') break;
            if (!parse_str(key)) { err = "bad key in: " + st_path; return false; }
            skip_ws();
            if (pos >= hsz || hdr[pos] != ':') { err = "expected ':' in: " + st_path; return false; }
            pos++;
            uint64_t off0 = 0, off1 = 0;
            bool got_offs = false;
            if (!skip_obj_and_extract_offsets(off0, off1, got_offs)) {
                err = "malformed tensor entry in: " + st_path;
                return false;
            }
            skip_ws();
            if (pos < hsz && hdr[pos] == ',') pos++;
            if (!got_offs || off1 < off0 || 8u + hlen + off1 > fsz) continue;

            const char *ks = key.c_str();
            if (strncmp(ks, "model.language_model.", 21) == 0) ks += 21;
            else if (strncmp(ks, "model.", 6) == 0) ks += 6;

            if (strcmp(ks, "layers.1.ple.ple_embedding.ngram_embedding.weight_scale") == 0) {
                if (off1 - off0 == 4u) {
                    float sv = 0.0f;
                    memcpy(&sv, data_base + off0, 4);
                    if (std::isfinite(sv) && sv > 0.0f) ple_fp8_scale = sv;
                }
                continue;
            }
            if (strncmp(ks, "layers.", 7) != 0) continue;
            char *ep = nullptr;
            long il = strtol(ks + 7, &ep, 10);
            if (!ep || il < 0 || il >= n_layers || strncmp(ep, ".mlp.experts.", 13) != 0) continue;
            const char *es = ep + 13;
            long e = strtol(es, &ep, 10);
            if (!ep || e < 0 || e >= n_experts || *ep != '.') continue;
            const char *ps = ep + 1;
            int pidx = -1, exp_r = 0, exp_c = 0;
            if (strncmp(ps, "gate_proj.", 10) == 0) { pidx = 0; ps += 10; exp_r = n_ff; exp_c = n_embd; }
            else if (strncmp(ps, "up_proj.", 8) == 0) { pidx = 1; ps += 8; exp_r = n_ff; exp_c = n_embd; }
            else if (strncmp(ps, "down_proj.", 10) == 0) { pidx = 2; ps += 10; exp_r = n_embd; exp_c = n_ff; }
            else continue;

            ModelOptNvfp4ProjRef &pr = refs[((size_t)il * (size_t)n_experts + (size_t)e) * 3u + (size_t)pidx];
            uint64_t blen = off1 - off0;
            if (strcmp(ps, "weight") == 0) {
                if (blen != (uint64_t)exp_r * (uint64_t)(exp_c / 2)) {
                    err = "unexpected weight byte size for " + key; return false;
                }
                pr.w_u8 = data_base + off0; pr.has_w = true;
            } else if (strcmp(ps, "weight_scale") == 0) {
                if (blen != (uint64_t)exp_r * (uint64_t)(exp_c / 16)) {
                    err = "unexpected weight_scale byte size for " + key; return false;
                }
                pr.sc_e4m3 = data_base + off0; pr.has_sc = true;
            } else if (strcmp(ps, "weight_scale_2") == 0) {
                if (blen != 4u) { err = "unexpected weight_scale_2 size for " + key; return false; }
                float sv = 0.0f;
                memcpy(&sv, data_base + off0, 4);
                if (!std::isfinite(sv) || sv < 0.0f) { err = "invalid weight_scale_2 for " + key; return false; }
                pr.ws2 = sv; pr.has_ws2 = true;
            }
        }
        return true;
    }

    bool load(const std::string &dir_path, int L, int E, int D, int FF, std::string &err) {
        close();
        if (L <= 0 || E <= 0 || D <= 0 || FF <= 0 || (D % 16) != 0 || (FF % 16) != 0) {
            err = "invalid ModelOpt NVFP4 dimensions";
            return false;
        }
        DIR *dp = opendir(dir_path.c_str());
        if (!dp) { err = "cannot open --nvfp4-model-dir: " + dir_path; return false; }
        std::vector<std::string> files;
        struct dirent *de = nullptr;
        while ((de = readdir(dp)) != nullptr) {
            std::string fn = de->d_name;
            if (fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors") {
                files.push_back(dir_path + "/" + fn);
            }
        }
        closedir(dp);
        std::sort(files.begin(), files.end());
        if (files.empty()) { err = "no .safetensors shards found in: " + dir_path; return false; }

        n_layers = L; n_experts = E; n_embd = D; n_ff = FF;
        refs.assign((size_t)L * (size_t)E * 3u, ModelOptNvfp4ProjRef{});
        for (const std::string &fp : files) {
            if (!parse_shard_file(fp, err)) { close(); return false; }
        }
        for (int il = 0; il < L; il++) {
            for (int e = 0; e < E; e++) {
                for (int p = 0; p < 3; p++) {
                    const ModelOptNvfp4ProjRef &pr = refs[((size_t)il * (size_t)E + (size_t)e) * 3u + (size_t)p];
                    if (!pr.has_w || !pr.has_sc || !pr.has_ws2) {
                        char mbuf[256];
                        snprintf(mbuf, sizeof(mbuf), "missing ModelOpt NVFP4 tensor at layer=%d expert=%d proj=%d", il, e, p);
                        err = mbuf;
                        close();
                        return false;
                    }
                }
            }
        }
        return true;
    }
};

struct Qwen4TpuEngine {
    ServeCliConfig cli;
    float e4m3_pos_tab[127];
    float ple_fp8_scale = 1.0f;
    bool nvfp4_calibrated = false;
    bool nvfp4_modelopt_loaded = false;
    Nvfp4StemScales nvfp4_scales;
    ModelOptNvfp4Experts modelopt_nvfp4;

    void init_e4m3_table() {
        for (int c = 0; c < 127; c++) {
            int exp = (c >> 3) & 15;
            int frac = c & 7;
            if (exp == 0) e4m3_pos_tab[c] = (float)frac * ldexpf(1.0f, -9);
            else e4m3_pos_tab[c] = (float)(8 + frac) * ldexpf(1.0f, exp - 10);
        }
    }

    inline float quant_dequant_e4m3_pos(float v) const {
        if (!(v > 0.0f)) return 0.0f;
        if (v >= 448.0f) return 448.0f;
        int lo = 0, hi = 126;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (e4m3_pos_tab[mid] < v) lo = mid + 1;
            else hi = mid;
        }
        if (lo == 0) return e4m3_pos_tab[0];
        float d0 = v - e4m3_pos_tab[lo - 1];
        float d1 = e4m3_pos_tab[lo] - v;
        if (d0 < d1) return e4m3_pos_tab[lo - 1];
        if (d1 < d0) return e4m3_pos_tab[lo];
        return ((lo - 1) & 1) == 0 ? e4m3_pos_tab[lo - 1] : e4m3_pos_tab[lo];
    }

    inline uint8_t encode_e4m3fn_u8(float x) const {
        if (!std::isfinite(x)) return (x < 0.0f) ? 0xFEu : 0x7Eu;
        uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
        float v = fabsf(x);
        if (!(v > 0.0f)) return sign;
        if (v >= 448.0f) return (uint8_t)(sign | 126u);
        int lo = 0, hi = 126;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (e4m3_pos_tab[mid] < v) lo = mid + 1;
            else hi = mid;
        }
        int code = lo;
        if (lo > 0) {
            float d0 = v - e4m3_pos_tab[lo - 1];
            float d1 = e4m3_pos_tab[lo] - v;
            if (d0 < d1 || (d0 == d1 && (((lo - 1) & 1) == 0))) code = lo - 1;
        }
        return (uint8_t)(sign | (uint8_t)code);
    }

    inline float decode_e4m3fn_u8(uint8_t b) const {
        int code = (int)(b & 0x7Fu);
        if (code >= 127) return 0.0f;
        float mag = e4m3_pos_tab[code];
        return (b & 0x80u) ? -mag : mag;
    }

    /* RC-08: Pack BF16 [rows, cols] into PJRT_Buffer_Type_S4 (2 signed 4-bit nibbles/byte in [-7,+7]) + group-128 f32 scales */
    static void pack_moe_s4_row_g128(const uint16_t *src, int cols, uint8_t *dst_packed, float *dst_sc) {
        const int ng = cols / 128;
        for (int g = 0; g < ng; g++) {
            const uint16_t *sg = src + g * 128;
            uint8_t *dg = dst_packed + g * 64;
            float mx = 0.0f;
            for (int j = 0; j < 128; j++) {
                float av = fabsf(q4_bf16_to_f32(sg[j]));
                if (av > mx) mx = av;
            }
            float sc = (mx > 1e-12f) ? (mx / 7.0f) : (1.0f / 7.0f);
            float inv_sc = 1.0f / sc;
            dst_sc[g] = sc;
            for (int j = 0; j < 128; j += 2) {
                int q0 = (int)lrintf(q4_bf16_to_f32(sg[j + 0]) * inv_sc);
                int q1 = (int)lrintf(q4_bf16_to_f32(sg[j + 1]) * inv_sc);
                if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
                if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
                dg[j >> 1] = (uint8_t)(((uint8_t)q0 & 0x0Fu) | (((uint8_t)q1 & 0x0Fu) << 4));
            }
        }
    }

    /* RC-08: Dual-axis AWQ group-128 input salience + per-row f32 scale for native Trillium S4 MXU dot_general.
       Note: PJRT_Client_BufferFromHostBuffer with PJRT_Buffer_Type_S4 (matching ml_dtypes.int4) expects 1 int8_t
       byte per S4 element in [-8, +7] in the temporary host staging buffer and packs 2:1 into E(4) HBM tiles on DMA! */
    static void pack_moe_s4_expert_awq(const uint16_t *src, int rows, int cols, int8_t *dst_s4_host, float *dst_sc) {
        const int ng = cols / 128;
        memset(dst_sc, 0, (size_t)rows * (size_t)ng * sizeof(float));
        float g_sc[32], inv_g[32];
        double g_sum = 0.0;
        for (int g = 0; g < ng; g++) {
            double sq = 0.0;
            float mx = 0.0f;
            for (int r = 0; r < rows; r++) {
                const uint16_t *sg = src + (size_t)r * (size_t)cols + (size_t)g * 128u;
                for (int j = 0; j < 128; j++) {
                    float av = fabsf(q4_bf16_to_f32(sg[j]));
                    sq += (double)av * (double)av;
                    if (av > mx) mx = av;
                }
            }
            float rms = sqrtf((float)(sq / (double)(rows * 128)) + 1e-16f);
            g_sc[g] = sqrtf(fmaxf(rms * mx, 1e-16f));
            g_sum += (double)g_sc[g];
        }
        float g_mean = (g_sum > 1e-12) ? (float)(g_sum / (double)ng) : 1.0f;
        for (int g = 0; g < ng; g++) {
            float gs = g_sc[g] / g_mean;
            if (gs < 0.25f) gs = 0.25f; else if (gs > 4.0f) gs = 4.0f;
            gs = q4_bf16_to_f32(q4_f32_to_bf16(gs));
            if (gs <= 0.0f) gs = 1.0f;
            g_sc[g] = gs;
            inv_g[g] = 1.0f / gs;
        }
        /* 2-iteration ALS group scale refinement accounting for concatenated gate/up row norms */
        float wv[2048], wn[2048];
        for (int als_it = 0; als_it < 2; als_it++) {
            double g_num[32] = {0.0}, g_den[32] = {0.0};
            for (int r = 0; r < rows; r++) {
                const uint16_t *sr = src + (size_t)r * (size_t)cols;
                float pos_mx = 0.0f, neg_mx = 0.0f;
                for (int g = 0; g < ng; g++) {
                    float ig = inv_g[g];
                    const uint16_t *sg = sr + (size_t)g * 128u;
                    for (int j = 0; j < 128; j++) {
                        int c = g * 128 + j;
                        float v = q4_bf16_to_f32(sg[j]);
                        float vn = v * ig;
                        wv[c] = v; wn[c] = vn;
                        if (vn > pos_mx) pos_mx = vn;
                        if (-vn > neg_mx) neg_mx = -vn;
                    }
                }
                float b_mx = fmaxf(pos_mx / 7.0f, neg_mx / 8.0f);
                if (b_mx <= 1e-12f) continue;
                float inv_r0 = 1.0f / (0.91f * b_mx);
                double wx = 0.0, xx = 0.0;
                int8_t qr[2048];
                for (int g = 0; g < ng; g++) {
                    float gs = g_sc[g];
                    for (int j = 0; j < 128; j++) {
                        int c = g * 128 + j;
                        int qv = (int)lrintf(wn[c] * inv_r0);
                        if (qv < -8) qv = -8; else if (qv > 7) qv = 7;
                        qr[c] = (int8_t)qv;
                        double xh = (double)qv * (double)gs;
                        wx += (double)wv[c] * xh;
                        xx += xh * xh;
                    }
                }
                float rsc = (xx > 1e-24 && wx > 0.0) ? (float)(wx / xx) : b_mx;
                for (int g = 0; g < ng; g++) {
                    for (int j = 0; j < 128; j++) {
                        int c = g * 128 + j;
                        double rq = (double)rsc * (double)qr[c];
                        g_num[g] += (double)wv[c] * rq;
                        g_den[g] += rq * rq;
                    }
                }
            }
            double ga_sum = 0.0;
            float g_als[32];
            for (int g = 0; g < ng; g++) {
                float ga = (g_den[g] > 1e-20 && g_num[g] > 0.0) ? (float)(g_num[g] / g_den[g]) : g_sc[g];
                g_als[g] = 0.15f * g_sc[g] + 0.85f * ga;
                ga_sum += (double)g_als[g];
            }
            float ga_mean = (ga_sum > 1e-12) ? (float)(ga_sum / (double)ng) : 1.0f;
            for (int g = 0; g < ng; g++) {
                float gs = g_als[g] / ga_mean;
                if (gs < 0.25f) gs = 0.25f; else if (gs > 4.0f) gs = 4.0f;
                gs = q4_bf16_to_f32(q4_f32_to_bf16(gs));
                if (gs <= 0.0f) gs = 1.0f;
                g_sc[g] = gs;
                inv_g[g] = 1.0f / gs;
                dst_sc[(size_t)g * (size_t)ng + 1u] = gs;
            }
        }
        /* Pass 2: 5-ratio [-8, +7] search (>= 0.84x outlier floor) + exact LS row scale */
        static const float kAlphas[5] = { 0.84f, 0.88f, 0.92f, 0.96f, 1.00f };
        for (int r = 0; r < rows; r++) {
            const uint16_t *sr = src + (size_t)r * (size_t)cols;
            int8_t *dr = dst_s4_host + (size_t)r * (size_t)cols;
            float pos_mx = 0.0f, neg_mx = 0.0f;
            for (int g = 0; g < ng; g++) {
                float ig = inv_g[g];
                for (int j = 0; j < 128; j++) {
                    int c = g * 128 + j;
                    float v = q4_bf16_to_f32(sr[c]);
                    float vn = v * ig;
                    wv[c] = v; wn[c] = vn;
                    if (vn > pos_mx) pos_mx = vn;
                    if (-vn > neg_mx) neg_mx = -vn;
                }
            }
            float b_mx = fmaxf(pos_mx / 7.0f, neg_mx / 8.0f);
            if (b_mx <= 1e-12f) {
                dst_sc[(size_t)r * (size_t)ng + 0u] = 1.0f / 7.0f;
                memset(dr, 0, (size_t)cols);
                continue;
            }
            double best_score = -1.0;
            float best_inv_r0 = 1.0f / b_mx, best_rsc = b_mx;
            for (int ai = 0; ai < 5; ai++) {
                float inv_r0 = 1.0f / (kAlphas[ai] * b_mx);
                double wx = 0.0, xx = 0.0;
                for (int g = 0; g < ng; g++) {
                    float gs = g_sc[g];
                    for (int j = 0; j < 128; j++) {
                        int c = g * 128 + j;
                        int qv = (int)lrintf(wn[c] * inv_r0);
                        if (qv < -8) qv = -8; else if (qv > 7) qv = 7;
                        double xh = (double)qv * (double)gs;
                        wx += (double)wv[c] * xh;
                        xx += xh * xh;
                    }
                }
                if (xx > 1e-24 && wx > 0.0) {
                    double score = (wx * wx) / xx;
                    if (score > best_score) { best_score = score; best_inv_r0 = inv_r0; best_rsc = (float)(wx / xx); }
                }
            }
            dst_sc[(size_t)r * (size_t)ng + 0u] = best_rsc;
            for (int c = 0; c < cols; c++) {
                int qv = (int)lrintf(wn[c] * best_inv_r0);
                if (qv < -8) qv = -8; else if (qv > 7) qv = 7;
                dr[c] = (int8_t)qv;
            }
        }
    }

    void pack_moe_fp8_row(const uint16_t *src, int cols, uint8_t *dst_fp8, float &out_sc) const {
        float mx = 0.0f;
        for (int c = 0; c < cols; c++) {
            float av = fabsf(q4_bf16_to_f32(src[c]));
            if (av > mx) mx = av;
        }
        float sc = (mx > 1e-12f) ? (mx / 448.0f) : (1.0f / 448.0f);
        float inv_sc = 1.0f / sc;
        out_sc = sc;
        for (int c = 0; c < cols; c++) {
            dst_fp8[c] = encode_e4m3fn_u8(q4_bf16_to_f32(src[c]) * inv_sc);
        }
    }

    static coax_t_TpuAccelGen detect_tpu_accel_gen(const char *device_kind) {
        if (!device_kind || !device_kind[0]) return COAX_TpuAccelGen_unknown;
        std::string dk(device_kind);
        for (char &ch : dk) ch = (char)tolower((unsigned char)ch);
        if (dk.find("v6") != std::string::npos || dk.find("trillium") != std::string::npos) return COAX_TpuAccelGen_v6e;
        if (dk.find("7x") != std::string::npos || dk.find("ironwood") != std::string::npos || dk.find("v7") != std::string::npos) return COAX_TpuAccelGen_tpu7x;
        if (dk.find("v5p") != std::string::npos) return COAX_TpuAccelGen_v5p;
        if (dk.find("v5") != std::string::npos) return COAX_TpuAccelGen_v5e;
        return COAX_TpuAccelGen_unknown;
    }

    static coax_t_TpuWeightQuant parse_weight_quant_enum(const std::string &wq) {
        if (wq == "bf16") return COAX_TpuWeightQuant_bf16;
        if (wq == "moe-int8" || wq == "int8") return COAX_TpuWeightQuant_moe_int8;
        if (wq == "moe-int4" || wq == "int4") return COAX_TpuWeightQuant_moe_int4;
        if (wq == "fp8" || wq == "moe-fp8") return COAX_TpuWeightQuant_fp8;
        if (wq == "nvfp4") return COAX_TpuWeightQuant_nvfp4;
        return COAX_TpuWeightQuant_invalid;
    }

    /* Exact IEEE / ModelOpt 0.48 NVFP4 (E2M1 + E4M3FN/16 + per-matrix FP32 global scale) QDQ */
    void nvfp4_qdq_matrix(const uint16_t *src, uint16_t *dst, int rows, int cols) const {
        const size_t n = (size_t)rows * (size_t)cols;
        float amax = 0.0f;
        for (size_t i = 0; i < n; i++) {
            float av = fabsf(q4_bf16_to_f32(src[i]));
            if (av > amax) amax = av;
        }
        if (!(amax > 0.0f)) {
            memset(dst, 0, n * sizeof(uint16_t));
            return;
        }
        const float global_scale = amax / (6.0f * 448.0f);
        const float inv_6g = 1.0f / (6.0f * global_scale);
        for (int r = 0; r < rows; r++) {
            const uint16_t *sr = src + (size_t)r * (size_t)cols;
            uint16_t *dr = dst + (size_t)r * (size_t)cols;
            for (int c = 0; c < cols; c += 16) {
                float bmax = 0.0f;
                float w[16];
                for (int j = 0; j < 16; j++) {
                    w[j] = q4_bf16_to_f32(sr[c + j]);
                    float av = fabsf(w[j]);
                    if (av > bmax) bmax = av;
                }
                float sb = quant_dequant_e4m3_pos(bmax * inv_6g);
                float eff = sb * global_scale;
                if (!(eff > 0.0f)) {
                    for (int j = 0; j < 16; j++) dr[c + j] = 0;
                    continue;
                }
                float inv_eff = 1.0f / eff;
                for (int j = 0; j < 16; j++) {
                    float ax = fabsf(w[j]) * inv_eff;
                    /* Exact RNE tie-to-even E2M1 codes {0:0, 1:0.5, 2:1, 3:1.5, 4:2, 5:3, 6:4, 7:6} */
                    float m = (ax <= 0.25f) ? 0.0f :
                              (ax <  0.75f) ? 0.5f :
                              (ax <= 1.25f) ? 1.0f :
                              (ax <  1.75f) ? 1.5f :
                              (ax <= 2.50f) ? 2.0f :
                              (ax <  3.50f) ? 3.0f :
                              (ax <= 5.00f) ? 4.0f : 6.0f;
                    dr[c + j] = q4_f32_to_bf16(copysignf(m * eff, w[j]));
                }
            }
        }
    }

    inline int upper_bound_e4m3_idx(float v) const {
        if (!(v > 0.0f)) return 0;
        if (v >= 448.0f) return 126;
        int lo = 1, hi = 126;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (e4m3_pos_tab[mid] < v) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    inline float qdq_ple_fp8_val(float v) const {
        const float ps = (ple_fp8_scale > 0.0f) ? ple_fp8_scale : 1.0f;
        const float q = quant_dequant_e4m3_pos(fabsf(v) / ps) * ps;
        return copysignf(q, v);
    }

    /* Activation-weighted ModelOpt 0.48 NVFP4 (E2M1 + optimal MSE UE4M3/16 + FP32 global scale) QDQ,
       with optional ModelOpt AWQ-Lite per-channel pre_quant_scale s[c] in [2^-6, 2^+6] folded via single
       FP32->BF16 rounding: q_bf16[r,c] = bf16(NVFP4_QDQ(w[r,c] * s[c]) / s[c]). */
    double nvfp4_qdq_matrix_calibrated(const float *src, uint16_t *dst, int rows, int cols,
                                       const float *col_rms, const float *pre_scale = nullptr) const {
        const size_t n = (size_t)rows * (size_t)cols;
        float amax = 0.0f;
        for (int r = 0; r < rows; r++) {
            const float *sr = src + (size_t)r * (size_t)cols;
            for (int c = 0; c < cols; c++) {
                float sc = pre_scale ? pre_scale[c] : 1.0f;
                float av = fabsf(sr[c] * sc);
                if (av > amax) amax = av;
            }
        }
        if (!(amax > 0.0f)) {
            if (dst) memset(dst, 0, n * sizeof(uint16_t));
            return 0.0;
        }
        const float global_scale = amax / (6.0f * 448.0f);
        const float inv_6g = 1.0f / (6.0f * global_scale);
        double total_werr = 0.0;
        for (int r = 0; r < rows; r++) {
            const float *sr = src + (size_t)r * (size_t)cols;
            uint16_t *dr = dst ? (dst + (size_t)r * (size_t)cols) : nullptr;
            for (int c = 0; c < cols; c += 16) {
                float bmax = 0.0f;
                float w[16], wt2[16], inv_s[16], orig_wt2[16], orig_w[16];
                for (int j = 0; j < 16; j++) {
                    float sc = pre_scale ? pre_scale[c + j] : 1.0f;
                    orig_w[j] = sr[c + j];
                    w[j] = orig_w[j] * sc;
                    inv_s[j] = 1.0f / sc;
                    float av = fabsf(w[j]);
                    if (av > bmax) bmax = av;
                    float cr = (col_rms && col_rms[c + j] > 1e-6f) ? col_rms[c + j] : 1.0f;
                    orig_wt2[j] = cr * cr;
                    float r_cr = cr * inv_s[j];
                    wt2[j] = r_cr * r_cr;
                }
                if (!(bmax > 0.0f)) {
                    if (dr) for (int j = 0; j < 16; j++) dr[c + j] = 0;
                    continue;
                }
                int c_base = upper_bound_e4m3_idx(bmax * inv_6g);
                int c_lo = std::max(1, c_base - 4);
                int c_hi = std::min(126, c_base + 10);
                int best_ci = c_base;
                double best_err = 1.0e300;
                for (int ci = c_lo; ci <= c_hi; ci++) {
                    float eff = e4m3_pos_tab[ci] * global_scale;
                    if (!(eff > 0.0f)) continue;
                    float inv_eff = 1.0f / eff;
                    double err = 0.0;
                    for (int j = 0; j < 16; j++) {
                        float ax = fabsf(w[j]) * inv_eff;
                        float m = (ax <= 0.25f) ? 0.0f :
                                  (ax <  0.75f) ? 0.5f :
                                  (ax <= 1.25f) ? 1.0f :
                                  (ax <  1.75f) ? 1.5f :
                                  (ax <= 2.50f) ? 2.0f :
                                  (ax <  3.50f) ? 3.0f :
                                  (ax <= 5.00f) ? 4.0f : 6.0f;
                        float qv = copysignf(m * eff, w[j]);
                        double d = (double)qv - (double)w[j];
                        err += (double)wt2[j] * d * d;
                    }
                    if (err < best_err) { best_err = err; best_ci = ci; }
                }
                float eff = e4m3_pos_tab[best_ci] * global_scale;
                float inv_eff = 1.0f / eff;
                for (int j = 0; j < 16; j++) {
                    float ax = fabsf(w[j]) * inv_eff;
                    float m = (ax <= 0.25f) ? 0.0f :
                              (ax <  0.75f) ? 0.5f :
                              (ax <= 1.25f) ? 1.0f :
                              (ax <  1.75f) ? 1.5f :
                              (ax <= 2.50f) ? 2.0f :
                              (ax <  3.50f) ? 3.0f :
                              (ax <= 5.00f) ? 4.0f : 6.0f;
                    uint16_t qb = q4_f32_to_bf16(copysignf(m * eff, w[j]) * inv_s[j]);
                    if (dr) dr[c + j] = qb;
                    double d_out = (double)q4_bf16_to_f32(qb) - (double)orig_w[j];
                    total_werr += (double)orig_wt2[j] * d_out * d_out;
                }
            }
        }
        return total_werr;
    }

    /* ModelOpt NVFP4_AWQ_LITE_CFG per-matrix alpha search over {0.0, 0.25, 0.50, 0.65, 0.80}
       with s[c] = clamp((col_rms[c] / gmean)^alpha, 2^-6, 2^+6) per #authority mxfp4.coax. */
    void nvfp4_qdq_matrix_awq_lite(const float *wf, uint16_t *dst_bf16, int rows, int cols,
                                   const float *col_rms) const {
        if (!col_rms || rows <= 0 || cols <= 0) {
            (void)nvfp4_qdq_matrix_calibrated(wf, dst_bf16, rows, cols, col_rms, nullptr);
            return;
        }
        double log_sum = 0.0;
        int pos_cnt = 0;
        for (int c = 0; c < cols; c++) {
            if (col_rms[c] > 1e-6f) { log_sum += log((double)col_rms[c]); pos_cnt++; }
        }
        if (pos_cnt == 0) {
            (void)nvfp4_qdq_matrix_calibrated(wf, dst_bf16, rows, cols, col_rms, nullptr);
            return;
        }
        const double gmean = exp(log_sum / (double)pos_cnt);
        const int sample_rows = std::min(rows, 64);
        const int stride = std::max(1, rows / sample_rows);
        std::vector<float> sub_w((size_t)sample_rows * (size_t)cols);
        for (int sr = 0; sr < sample_rows; sr++) {
            int r = std::min(rows - 1, sr * stride);
            memcpy(sub_w.data() + (size_t)sr * (size_t)cols,
                   wf + (size_t)r * (size_t)cols, (size_t)cols * sizeof(float));
        }

        const float alphas[5] = { 0.0f, 0.25f, 0.50f, 0.65f, 0.80f };
        float best_alpha = 0.0f;
        double best_err = nvfp4_qdq_matrix_calibrated(sub_w.data(), nullptr, sample_rows, cols, col_rms, nullptr);
        std::vector<float> cand_s((size_t)cols, 1.0f);
        for (int ai = 1; ai < 5; ai++) {
            float a = alphas[ai];
            for (int c = 0; c < cols; c++) {
                double ratio = (col_rms[c] > 1e-6f) ? ((double)col_rms[c] / gmean) : 1.0;
                float sc = (float)pow(ratio, (double)a);
                cand_s[(size_t)c] = std::max(0.015625f, std::min(64.0f, sc));
            }
            double err = nvfp4_qdq_matrix_calibrated(sub_w.data(), nullptr, sample_rows, cols, col_rms, cand_s.data());
            if (err < best_err) { best_err = err; best_alpha = a; }
        }

        if (!(best_alpha > 0.0f)) {
            (void)nvfp4_qdq_matrix_calibrated(wf, dst_bf16, rows, cols, col_rms, nullptr);
            return;
        }
        for (int c = 0; c < cols; c++) {
            double ratio = (col_rms[c] > 1e-6f) ? ((double)col_rms[c] / gmean) : 1.0;
            float sc = (float)pow(ratio, (double)best_alpha);
            cand_s[(size_t)c] = std::max(0.015625f, std::min(64.0f, sc));
        }
        (void)nvfp4_qdq_matrix_calibrated(wf, dst_bf16, rows, cols, col_rms, cand_s.data());
    }

    /* Block-16 Actorder Cholesky GPTQ for hardware NVFP4 (E2M1 + UE4M3/16 + FP32 global_scale):
       Quantizes 16-column hardware micro-blocks in descending block activation energy order,
       chooses optimal UE4M3 scale on the exact post-compensation block weights, propagates
       intra-block rounding error across the 16 columns, and updates remaining blocks via GEMM. */
    void nvfp4_qdq_matrix_gptq_actorder(
        const uint16_t *src_bf16, uint16_t *dst_bf16, int rows, int cols,
        const float *act_rms, const int32_t *perm, const float *G_perm,
        float gptq_step = 1.0f
    ) const {
        if (rows <= 0 || cols <= 0 || (cols % 16) != 0) return;
        const size_t n = (size_t)rows * (size_t)cols;
        if (!perm || !G_perm || !(gptq_step > 0.0f)) {
            std::vector<float> wf(n);
            for (size_t i = 0; i < n; i++) wf[i] = q4_bf16_to_f32(src_bf16[i]);
            (void)nvfp4_qdq_matrix_calibrated(wf.data(), dst_bf16, rows, cols, act_rms, nullptr);
            return;
        }

        float orig_amax = 0.0f;
        std::vector<float> Wp(n);
        for (int r = 0; r < rows; r++) {
            const uint16_t *sr = src_bf16 + (size_t)r * (size_t)cols;
            float *wr = Wp.data() + (size_t)r * (size_t)cols;
            for (int p = 0; p < cols; p++) {
                float v = q4_bf16_to_f32(sr[perm[p]]);
                wr[p] = v;
                float av = fabsf(v);
                if (av > orig_amax) orig_amax = av;
            }
        }
        if (!(orig_amax > 0.0f)) {
            memset(dst_bf16, 0, n * sizeof(uint16_t));
            return;
        }

        const float global_scale = (2.0f * orig_amax) / (6.0f * 448.0f);
        const float inv_6g = 1.0f / (6.0f * global_scale);
        /* Weight UE4M3 block scale search by exact Schur complement diagonal g_diag = ([H_perm^-1]_{p,p})^-1
           across [c_base - 4 .. c_base + 10] when gptq_step >= 0.999, or marginal act_rms^2 across
           [c_base - 3 .. c_base + 4] under Ledoit-Wolf shrunk step. */
        const int c_down = (gptq_step >= 0.999f) ? 4 : 3;
        const int c_up   = (gptq_step >= 0.999f) ? 10 : 4;
        std::vector<float> swt_p((size_t)cols, 1.0f);
        for (int p = 0; p < cols; p++) {
            float wt_marg = 1.0f;
            if (act_rms) {
                float cr = act_rms[perm[p]];
                wt_marg = (cr > 1e-6f) ? (cr * cr) : 1e-12f;
            }
            float g_diag = G_perm[(size_t)p * (size_t)cols + (size_t)p];
            if (g_diag > 0.0f && std::isfinite(g_diag) && gptq_step >= 0.999f) {
                swt_p[(size_t)p] = g_diag;
            } else {
                swt_p[(size_t)p] = wt_marg;
            }
        }

        std::vector<float> Qp(n, 0.0f);
        std::vector<float> Delta_blk((size_t)rows * 16u, 0.0f);

        for (int p0 = 0; p0 < cols; p0 += 16) {
            const float *swt_blk = swt_p.data() + (size_t)p0;
            for (int r = 0; r < rows; r++) {
                float *wb = Wp.data() + (size_t)r * (size_t)cols + (size_t)p0;
                float *qb = Qp.data() + (size_t)r * (size_t)cols + (size_t)p0;
                float *db = Delta_blk.data() + (size_t)r * 16u;

                float bmax = 0.0f;
                for (int j = 0; j < 16; j++) {
                    float av = fabsf(wb[j]);
                    if (av > bmax) bmax = av;
                }
                float eff = 0.0f;
                if (bmax > 0.0f) {
                    int c_base = upper_bound_e4m3_idx(bmax * inv_6g);
                    int c_lo = std::max(1, c_base - c_down);
                    int c_hi = std::min(126, c_base + c_up);
                    int best_ci = c_base;
                    double best_err = 1.0e300;
                    for (int ci = c_lo; ci <= c_hi; ci++) {
                        float cand_eff = e4m3_pos_tab[ci] * global_scale;
                        if (!(cand_eff > 0.0f)) continue;
                        float inv_e = 1.0f / cand_eff;
                        float w_try[16];
                        for (int j = 0; j < 16; j++) w_try[j] = wb[j];
                        double err = 0.0;
                        for (int j = 0; j < 16; j++) {
                            float wv = w_try[j];
                            float ax = fabsf(wv) * inv_e;
                            float m = (ax <= 0.25f) ? 0.0f :
                                      (ax <  0.75f) ? 0.5f :
                                      (ax <= 1.25f) ? 1.0f :
                                      (ax <  1.75f) ? 1.5f :
                                      (ax <= 2.50f) ? 2.0f :
                                      (ax <  3.50f) ? 3.0f :
                                      (ax <= 5.00f) ? 4.0f : 6.0f;
                            float qv = copysignf(m * cand_eff, wv);
                            float delta = wv - qv;
                            err += (double)swt_blk[j] * (double)delta * (double)delta;
                            float sdelta = gptq_step * delta;
                            const float *gp = G_perm + (size_t)(p0 + j) * (size_t)cols + (size_t)p0;
                            for (int j2 = j + 1; j2 < 16; j2++) w_try[j2] += sdelta * gp[j2];
                        }
                        if (err < best_err) { best_err = err; best_ci = ci; }
                    }
                    eff = e4m3_pos_tab[best_ci] * global_scale;
                }

                if (!(eff > 0.0f)) {
                    for (int j = 0; j < 16; j++) {
                        qb[j] = 0.0f;
                        float sdelta = gptq_step * wb[j];
                        db[j] = sdelta;
                        const float *gp = G_perm + (size_t)(p0 + j) * (size_t)cols + (size_t)p0;
                        for (int j2 = j + 1; j2 < 16; j2++) wb[j2] += sdelta * gp[j2];
                    }
                } else {
                    float inv_eff = 1.0f / eff;
                    for (int j = 0; j < 16; j++) {
                        float wv = wb[j];
                        float ax = fabsf(wv) * inv_eff;
                        float m = (ax <= 0.25f) ? 0.0f :
                                  (ax <  0.75f) ? 0.5f :
                                  (ax <= 1.25f) ? 1.0f :
                                  (ax <  1.75f) ? 1.5f :
                                  (ax <= 2.50f) ? 2.0f :
                                  (ax <  3.50f) ? 3.0f :
                                  (ax <= 5.00f) ? 4.0f : 6.0f;
                        float qv = copysignf(m * eff, wv);
                        qb[j] = qv;
                        float sdelta = gptq_step * (wv - qv);
                        db[j] = sdelta;
                        const float *gp = G_perm + (size_t)(p0 + j) * (size_t)cols + (size_t)p0;
                        for (int j2 = j + 1; j2 < 16; j2++) wb[j2] += sdelta * gp[j2];
                    }
                }
            }

            const int rem = cols - (p0 + 16);
            if (rem > 0) {
                for (int r = 0; r < rows; r++) {
                    float *w_rem = Wp.data() + (size_t)r * (size_t)cols + (size_t)(p0 + 16);
                    const float *db = Delta_blk.data() + (size_t)r * 16u;
                    for (int j = 0; j < 16; j++) {
                        float delta = db[j];
                        if (delta == 0.0f) continue;
                        const float *g_rem = G_perm + (size_t)(p0 + j) * (size_t)cols + (size_t)(p0 + 16);
                        for (int k = 0; k < rem; k++) {
                            w_rem[k] += delta * g_rem[k];
                        }
                    }
                }
            }
        }

        for (int r = 0; r < rows; r++) {
            const float *qr = Qp.data() + (size_t)r * (size_t)cols;
            uint16_t *dr = dst_bf16 + (size_t)r * (size_t)cols;
            for (int p = 0; p < cols; p++) {
                dr[perm[p]] = q4_f32_to_bf16(qr[p]);
            }
        }
    }

    void nvfp4_quantize_expert_pair_calibrated(
        const uint16_t *s_gu, uint16_t *d_gu,
        const uint16_t *s_dn, uint16_t *d_dn,
        int FF, int D, const float *in_rms, const float *mid_rms,
        const int32_t *in_perm = nullptr, const float *in_gptq_g = nullptr,
        const int32_t *dn_perm = nullptr, const float *dn_gptq_g = nullptr,
        float gu_step = 1.0f, float dn_step = 1.0f
    ) const {
        nvfp4_qdq_matrix_gptq_actorder(s_gu, d_gu, FF, D, in_rms, in_perm, in_gptq_g, gu_step);
        nvfp4_qdq_matrix_gptq_actorder(s_gu + (size_t)FF * (size_t)D, d_gu + (size_t)FF * (size_t)D, FF, D, in_rms, in_perm, in_gptq_g, gu_step);
        nvfp4_qdq_matrix_gptq_actorder(s_dn, d_dn, D, FF, mid_rms, dn_perm, dn_gptq_g, dn_step);
    }
    PtDeviceInfo dinfo{};
    size_t exec_devs = 1;
    PtQwen4Index idx{};
    PtQwen4PleHost ple_host{};
    Qwen4Tokenizer tok{};
    PeftLoraBundle lora;
    coax_t_TpuQ4ServeCfg cfg{};
    float norm_bias = 0.0f;
    const void *tok_emb_ptr = nullptr;
    PtQwen4StDtype tok_emb_dt = PT_Q4_ST_BF16;
    int fused_lora_count = 0;
    double max_lora_rel_delta = 0.0;
    int num_wt = 42;

    /* Compiled PJRT executables (sharing all static weights & 5 donated state buffers!) */
    struct PrefillBucket {
        int T = 64;
        bool emit_h = false;
        PtExecutable exe_pf = nullptr;
        PtExecutable exe_pf_fast = nullptr;
        PtExecutable exe_pf_fast_nodf = nullptr;
        PtExecutable exe_mtp_kv = nullptr;
        PtExecutable exe_df_kv = nullptr;
    };
    std::vector<PrefillBucket> pf_buckets;
    PtExecutable exe_prefill_short = nullptr;
    PtExecutable exe_prefill = nullptr;
    PtExecutable exe_prefill_long = nullptr;
    std::vector<int32_t> think_close_seq;
    std::vector<int32_t> think_budget_close_seq;
    PtExecutable exe_dec_b1 = nullptr;
    PtExecutable exe_dec_b1_fast = nullptr;
    PtExecutable exe_dec_b4 = nullptr;
    PtExecutable exe_dec_b8 = nullptr;
    PtExecutable exe_dec_b16 = nullptr;
    PtExecutable exe_dec_b32 = nullptr;
    PtExecutable exe_dec_b64 = nullptr;
    PtExecutable exe_dec_b128 = nullptr;
    PtExecutable exe_dec_b128_fast = nullptr;
    PtExecutable exe_dec_b256 = nullptr;
    PtExecutable exe_dec_b256_fast = nullptr;
    coax_t_TpuAccelGen accel_gen = COAX_TpuAccelGen_v5e;
    coax_t_TpuWeightQuant quant_enum = COAX_TpuWeightQuant_moe_int8;

    /* G1/G2 Salted Prefix Snapshot Pool executables & on-device G1 HBM ring */
    TpuPrefixPool prefix_pool;
    int g1_slots = 0;
    PtExecutable exe_pf_save_g1 = nullptr;
    PtExecutable exe_pf_load_g1 = nullptr;
    std::vector<int> pf_kv_buckets;
    std::vector<PtExecutable> exe_pf_extract_g1;
    std::vector<PtExecutable> exe_pf_inject_slot;
    PtReplicatedBuffer g1_ple{};
    PtReplicatedBuffer g1_gc{};
    PtReplicatedBuffer g1_gs{};
    PtReplicatedBuffer g1_qk_q8{};
    PtReplicatedBuffer g1_qk_sc{};
    PtReplicatedBuffer g1_qv_q8{};
    PtReplicatedBuffer g1_qv_sc{};

    /* Dynamic Per-Slot LoRA Cartridge Bank (K_max x R, TP=8 sharded, 0.0 ms skip when id==0) */
    struct LoraBankSlot {
        bool active = false;
        std::string name;
        std::string path;
        double scale = 1.0;
        int pairs = 0;
        int rank = 0;
    };
    std::vector<LoraBankSlot> lora_bank_slots;
    PtReplicatedBuffer lb[12]{};
    /* Host shadow buffers for instant incremental cartridge slot updates (no graph recompile) */
    std::vector<uint16_t> h_lb_gdn_qkv_a;
    std::vector<std::vector<uint16_t>> h_lb_gdn_qkv_b;
    std::vector<std::vector<uint16_t>> h_lb_gdn_out_a;
    std::vector<uint16_t> h_lb_gdn_out_b;
    std::vector<uint16_t> h_lb_qsa_q_a;
    std::vector<std::vector<uint16_t>> h_lb_qsa_q_b;
    std::vector<uint16_t> h_lb_qsa_k_a;
    std::vector<std::vector<uint16_t>> h_lb_qsa_k_b;
    std::vector<uint16_t> h_lb_qsa_v_a;
    std::vector<std::vector<uint16_t>> h_lb_qsa_v_b;
    std::vector<std::vector<uint16_t>> h_lb_qsa_o_a;
    std::vector<uint16_t> h_lb_qsa_o_b;

    /* 5 In-place donated state buffers resident in HBM */
    PtReplicatedBuffer st_ple_hist{};
    PtReplicatedBuffer st_gdn_conv{};
    PtReplicatedBuffer st_gdn_s{};
    PtReplicatedBuffer st_qsa_k{};
    PtReplicatedBuffer st_qsa_v{};

    /* Up to 44 Stacked static weight buffers (42 base + 2 INT8 MoE row-scale tensors!) */
    PtReplicatedBuffer wt[44]{};

    /* IE-19: Cloud TPU Batch-Adaptive blk.40 MTP + N-gram/Tool Speculative Decoding (B <= 4) */
    enum MtpWtIdx {
        MTP_W_ENORM = 0, MTP_W_HNORM = 1, MTP_W_FC_EMB = 2, MTP_W_FC_HID = 3,
        MTP_W_AHC_NORM = 4, MTP_W_AHC_DN = 5, MTP_W_AHC_UP = 6, MTP_W_AHC_INJ = 7,
        MTP_W_MHC_NORM = 8, MTP_W_MHC_DN = 9, MTP_W_MHC_UP = 10, MTP_W_MHC_INJ = 11,
        MTP_W_Q = 12, MTP_W_K = 13, MTP_W_V = 14, MTP_W_O = 15,
        MTP_W_QNORM = 16, MTP_W_KNORM = 17,
        MTP_W_ROUTER = 18, MTP_W_EXP_GU = 19, MTP_W_EXP_DN = 20,
        MTP_W_SH_GATE = 21, MTP_W_SH_G = 22, MTP_W_SH_U = 23, MTP_W_SH_D = 24,
        MTP_W_OHC_NORM = 25, MTP_W_OHC_DN = 26, MTP_W_OHC_UP = 27,
        MTP_W_EXP_GU_SC = 28, MTP_W_EXP_DN_SC = 29,
        MTP_W_COUNT = 30
    };
    int spec_slots = 0;       /* 0..4 (clamped to min(cli.spec_max_slots, cfg.max_slots)) */
    bool has_mtp = false;     /* true when blk.40 mtp.* weights are loaded & compiled */
    std::string mtp_pfx;      /* "" or "model." / "model.language_model." */
    PtExecutable exe_mtp_kv_pf_short = nullptr;
    PtExecutable exe_mtp_kv_pf = nullptr;
    PtExecutable exe_mtp_kv_pf_long = nullptr;
    PtExecutable exe_mtp_draft_b1_k2 = nullptr;
    PtExecutable exe_mtp_draft_b1_k3 = nullptr;
    PtExecutable exe_mtp_draft_b2_k2 = nullptr;
    PtExecutable exe_mtp_draft_b4_k2 = nullptr;
    PtExecutable exe_verify_b1_k2 = nullptr;
    PtExecutable exe_verify_b1_k3 = nullptr;
    PtExecutable exe_verify_b2_k2 = nullptr;
    PtExecutable exe_verify_b4_k2 = nullptr;
    PtExecutable exe_spec_commit_b1 = nullptr;
    PtExecutable exe_spec_commit_b2 = nullptr;
    PtExecutable exe_spec_commit_b4 = nullptr;

    PtReplicatedBuffer b_tok_emb_sh{}; /* [VL, D] bf16 vocab-sharded embed_tokens for on-device MTP */
    PtReplicatedBuffer mtp_wt[MTP_W_COUNT]{};
    PtReplicatedBuffer st_h_nextn{};   /* [BM, H, D] bf16 trunk hidden state for MTP */
    PtReplicatedBuffer mtp_k_cache{};  /* [spec_slots, HKV, CTX, AD] bf16 */
    PtReplicatedBuffer mtp_v_cache{};  /* [spec_slots, HKV, CTX, AD] bf16 */
    PtReplicatedBuffer spec_ple{};     /* [spec_slots*spec_stride, PH, HD] f32 */
    PtReplicatedBuffer spec_gc{};      /* [LG, spec_slots*spec_stride, GH, CD] f32 */
    PtReplicatedBuffer spec_gs{};      /* [LG, spec_slots*spec_stride, HV, GD, GD] f32 */
    PtReplicatedBuffer spec_h{};       /* [spec_slots*spec_stride, H, D] bf16 */

    /* RC-08: Cloud TPU TP=8 DFlash2 (B=8, K=7) Parallel Block Drafter & 2048-Slot SWA KV Ring */
    enum DFlashWtIdx {
        DF_W_FC_LOC = 0, DF_W_HNORM = 1,
        DF_W_IN_NORM = 2, DF_W_POST_NORM = 3, DF_W_QNORM = 4, DF_W_KNORM = 5,
        DF_W_AC_BASE = 6, DF_W_AC_PROJ = 7, DF_W_MC_BASE = 8, DF_W_MC_PROJ = 9,
        DF_W_WQ = 10, DF_W_WK = 11, DF_W_WV = 12, DF_W_WO = 13,
        DF_W_WGU = 14, DF_W_WDN = 15, DF_W_NORM = 16,
        DF_W_INV_HI = 17, DF_W_INV_LO = 18,
        DF_W_SEL_PROJ = 19, DF_W_PRED_CB = 20, DF_W_SUCC_CB = 21,
        DF_W_COUNT = 22
    };
    bool has_dflash = false;
    int spec_stride = 4;               /* 4 for MTP/N-gram K<=3, 8 for DFlash2 K=7 */
    int32_t df_mask_tok = 248077;
    int32_t df_is_causal = 1;
    std::string dflash_resolved_dir;
    PtExecutable exe_verify_b1_k7 = nullptr;
    PtExecutable exe_verify_b1_k7_fast = nullptr;
    PtExecutable exe_dflash_ctx_kv_ver8 = nullptr;
    PtExecutable exe_dflash_ctx_kv_b1 = nullptr;
    PtExecutable exe_dflash_draft_b1 = nullptr;
    PtReplicatedBuffer df_wt[DF_W_COUNT]{};
    PtReplicatedBuffer df_k_ring{};    /* [spec_slots, 5, 2048, HKV_df, 128] bf16 */
    PtReplicatedBuffer df_v_ring{};    /* [spec_slots, 5, 2048, HKV_df, 128] bf16 */
    PtReplicatedBuffer df_ring_pos{};  /* [spec_slots, 2048] i32 */
    PtReplicatedBuffer last_ver_dft{}; /* On-device [8, 10240] bf16 taps from latest K=7 verify */
    bool last_ver_df_kv_committed = false;

    /* IE-20: V2 Single-Process Zero-Flip Co-Resident L11-L24 LoRA Training State */
    bool v2_ready = false;
    int v2_train_seq_len = 32;
    int v2_staging_slot = -1;
    int v2_active_promoted_slot = 0;
    int64_t v2_n_params = 0;
    coax_t_TpuV2InterleaveCfg v2_policy_cfg{};
    PtExecutable exe_v2_train_step = nullptr;
    PtExecutable exe_v2_promote_slot = nullptr;
    PtReplicatedBuffer v2_theta_f32{};
    PtReplicatedBuffer v2_adam_m{};
    PtReplicatedBuffer v2_adam_v{};
    std::vector<std::vector<int32_t>> v2_train_batches;
    uint64_t v2_step_num = 0;
    double v2_last_loss = 0.0;
    double v2_last_grad_norm = 0.0;
    double v2_last_step_ms = 0.0;
    std::thread v2_ckpt_thr;

    /* Pre-allocated host scratch for zero-malloc decode_step_batch() & verify_step_batch() */
    std::vector<uint16_t> dec_x_scratch;
    std::vector<uint16_t> dec_p_scratch;
    std::vector<int32_t> dec_pos_scratch;
    std::vector<int32_t> dec_lid_scratch;
    std::vector<float> dec_lsc_scratch;
    std::vector<uint16_t> ver_x_scratch;
    std::vector<uint16_t> ver_p_scratch;
    std::vector<int32_t> ver_draft_scratch;
    std::vector<uint16_t> pf_x_scratch;
    std::vector<uint16_t> pf_xn_scratch;
    std::vector<uint16_t> pf_ple_scratch;
    std::vector<uint16_t> pf_slice_ple_scratch;
    std::vector<uint16_t> ple_work_tmp;
    std::vector<int32_t> ple_work_rids;

    std::mutex deferred_garbage_mu;
    std::vector<PtReplicatedBuffer> deferred_garbage;
    void defer_replicated_destroy(PtReplicatedBuffer &b) {
        if (!b.dev) { b.num_devices = 0; return; }
        std::lock_guard<std::mutex> lk(deferred_garbage_mu);
        deferred_garbage.push_back(b);
        b.num_devices = 0;
        b.dev = nullptr;
    }
    void flush_deferred_garbage() {
        std::vector<PtReplicatedBuffer> todo;
        {
            std::lock_guard<std::mutex> lk(deferred_garbage_mu);
            if (deferred_garbage.empty()) return;
            todo.swap(deferred_garbage);
        }
        for (auto &b : todo) pt_replicated_destroy(&b);
    }

    std::atomic<uint64_t> launch_seq{1};

    struct UploadJob {
        const void *host_replicated;
        const void *const *host_shards;
        PJRT_Buffer_Type dtype;
        const int64_t *dims;
        size_t nd;
        PtReplicatedBuffer *out;
    };

    struct TpuUploadPool {
        std::mutex call_mu;
        std::mutex mu;
        std::condition_variable cv_go;
        std::condition_variable cv_done;
        std::vector<std::thread> workers;
        const UploadJob *cur_jobs = nullptr;
        int cur_n_jobs = 0;
        uint64_t epoch = 0;
        int pending = 0;
        std::atomic<bool> cur_ok{true};
        bool stop_flag = false;

        void start(int n_devs) {
            stop();
            if (n_devs <= 1) return;
            stop_flag = false;
            epoch = 0;
            pending = 0;
            workers.reserve((size_t)n_devs);
            for (int d = 0; d < n_devs; d++) {
                workers.emplace_back([this, d]() {
                    uint64_t seen = 0;
                    for (;;) {
                        const UploadJob *jobs = nullptr;
                        int nj = 0;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_go.wait(lk, [&]() { return stop_flag || epoch != seen; });
                            if (stop_flag) return;
                            seen = epoch;
                            jobs = cur_jobs;
                            nj = cur_n_jobs;
                        }
                        bool local_ok = true;
                        for (int j = 0; j < nj; j++) {
                            const void *src = jobs[j].host_shards ? jobs[j].host_shards[d] : jobs[j].host_replicated;
                            if (pt_upload_buffer(d, src, jobs[j].dtype, jobs[j].dims, jobs[j].nd, &jobs[j].out->dev[d]) != PT_OK) {
                                local_ok = false;
                                break;
                            }
                        }
                        if (!local_ok) cur_ok.store(false, std::memory_order_relaxed);
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            if (--pending == 0) cv_done.notify_one();
                        }
                    }
                });
            }
        }

        void stop() {
            if (workers.empty()) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop_flag = true;
            }
            cv_go.notify_all();
            for (auto &t : workers) {
                if (t.joinable()) t.join();
            }
            workers.clear();
        }

        bool run_batch(size_t n_devs, const UploadJob *jobs, int n_jobs) {
            if (n_jobs <= 0) return true;
            for (int j = 0; j < n_jobs; j++) {
                if (pt_replicated_alloc(n_devs, jobs[j].out) != PT_OK) {
                    for (int k = 0; k < j; k++) pt_replicated_destroy(jobs[k].out);
                    return false;
                }
            }
            std::lock_guard<std::mutex> clk(call_mu);
            if (n_devs <= 1 || workers.size() != n_devs) {
                bool ok = true;
                for (int j = 0; j < n_jobs && ok; j++) {
                    for (size_t d = 0; d < n_devs; d++) {
                        const void *src = jobs[j].host_shards ? jobs[j].host_shards[d] : jobs[j].host_replicated;
                        if (pt_upload_buffer((int)d, src, jobs[j].dtype, jobs[j].dims, jobs[j].nd, &jobs[j].out->dev[d]) != PT_OK) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (!ok) {
                    for (int j = 0; j < n_jobs; j++) pt_replicated_destroy(jobs[j].out);
                }
                return ok;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                cur_jobs = jobs;
                cur_n_jobs = n_jobs;
                cur_ok.store(true, std::memory_order_relaxed);
                pending = (int)n_devs;
                epoch++;
            }
            cv_go.notify_all();
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait(lk, [&]() { return pending == 0; });
            }
            if (!cur_ok.load(std::memory_order_relaxed)) {
                for (int j = 0; j < n_jobs; j++) pt_replicated_destroy(jobs[j].out);
                return false;
            }
            return true;
        }

        ~TpuUploadPool() { stop(); }
    };
    mutable TpuUploadPool up_pool;

    bool upload_batch(const UploadJob *jobs, int n_jobs) const {
        return up_pool.run_batch(exec_devs, jobs, n_jobs);
    }

    /* Parallel multi-device H2D/D2H helpers (8x PCIe throughput across v5e-8/v6e-8 chips) */
    bool upload_replicated_parallel(const void *host_data, PJRT_Buffer_Type dtype,
                                    const int64_t *dims, size_t nd, PtReplicatedBuffer *out) const {
        UploadJob jb{ host_data, nullptr, dtype, dims, nd, out };
        return upload_batch(&jb, 1);
    }

    bool upload_sharded_parallel(const void *const *host_shards, PJRT_Buffer_Type dtype,
                                 const int64_t *dims, size_t nd, PtReplicatedBuffer *out) const {
        UploadJob jb{ nullptr, host_shards, dtype, dims, nd, out };
        return upload_batch(&jb, 1);
    }

    int resolve_lora_name(const std::string &name) const {
        if (name.empty() || name == "default" || name == "flagship") return 0;
        for (size_t i = 0; i < lora_bank_slots.size(); i++) {
            if (lora_bank_slots[i].active && lora_bank_slots[i].name == name) return (int)i;
        }
        return -1;
    }

    bool upload_lora_bank_buffers() {
        if (cfg.lora_bank_k <= 0) return true;
        const int KB = (int)cfg.lora_bank_k, LRK = (int)cfg.lora_rank;
        const int LG = 30, LQ = 10, D = (int)cfg.n_embd;
        const int GD = (int)cfg.gdn_head_dim, AD = (int)cfg.qsa_head_dim;
        const bool use_tp = cfg.tp_attn && exec_devs > 1;
        const int R_ATTN = use_tp ? (int)exec_devs : 1;
        const int HK_loc = (int)cfg.gdn_k_heads / R_ATTN, HV_loc = (int)cfg.gdn_v_heads / R_ATTN;
        const int VD_loc = HV_loc * GD, CD_loc = 2 * HK_loc * GD + VD_loc;
        const int HQ_loc = (int)cfg.qsa_heads / R_ATTN;
        const int HKV_full = (int)cfg.qsa_kv_heads;
        const int HKV_loc = use_tp ? ((HKV_full >= R_ATTN) ? (HKV_full / R_ATTN) : 1) : HKV_full;
        const int QD_loc = HQ_loc * AD, KVD_loc = HKV_loc * AD;

        auto repl_up = [&](int bi, const std::vector<uint16_t> &v, const int64_t dims[4]) -> bool {
            if (lb[bi].dev) { pt_replicated_destroy(&lb[bi]); lb[bi] = {0, nullptr}; }
            return upload_replicated_parallel(v.data(), PJRT_Buffer_Type_BF16, dims, 4, &lb[bi]);
        };
        auto shard_up = [&](int bi, const std::vector<std::vector<uint16_t>> &sh, const int64_t dims[4]) -> bool {
            if (lb[bi].dev) { pt_replicated_destroy(&lb[bi]); lb[bi] = {0, nullptr}; }
            if (!use_tp) return upload_replicated_parallel(sh[0].data(), PJRT_Buffer_Type_BF16, dims, 4, &lb[bi]);
            std::vector<const void *> ptrs(exec_devs);
            for (size_t r = 0; r < exec_devs; r++) ptrs[r] = sh[r].data();
            return upload_sharded_parallel(ptrs.data(), PJRT_Buffer_Type_BF16, dims, 4, &lb[bi]);
        };

        int64_t d0[4]  = { KB, LG, LRK, D };
        int64_t d1[4]  = { KB, LG, CD_loc, LRK };
        int64_t d2[4]  = { KB, LG, LRK, VD_loc };
        int64_t d3[4]  = { KB, LG, D, LRK };
        int64_t d4[4]  = { KB, LQ, LRK, D };
        int64_t d5[4]  = { KB, LQ, 2 * QD_loc, LRK };
        int64_t d6[4]  = { KB, LQ, LRK, D };
        int64_t d7[4]  = { KB, LQ, KVD_loc, LRK };
        int64_t d8[4]  = { KB, LQ, LRK, D };
        int64_t d9[4]  = { KB, LQ, KVD_loc, LRK };
        int64_t d10[4] = { KB, LQ, LRK, QD_loc };
        int64_t d11[4] = { KB, LQ, D, LRK };

        return repl_up(0, h_lb_gdn_qkv_a, d0) &&
               shard_up(1, h_lb_gdn_qkv_b, d1) &&
               shard_up(2, h_lb_gdn_out_a, d2) &&
               repl_up(3, h_lb_gdn_out_b, d3) &&
               repl_up(4, h_lb_qsa_q_a, d4) &&
               shard_up(5, h_lb_qsa_q_b, d5) &&
               repl_up(6, h_lb_qsa_k_a, d6) &&
               shard_up(7, h_lb_qsa_k_b, d7) &&
               repl_up(8, h_lb_qsa_v_a, d8) &&
               shard_up(9, h_lb_qsa_v_b, d9) &&
               shard_up(10, h_lb_qsa_o_a, d10) &&
               repl_up(11, h_lb_qsa_o_b, d11);
    }

    void init_lora_bank_host_storage() {
        if (cfg.lora_bank_k <= 0) return;
        const int KB = (int)cfg.lora_bank_k, LRK = (int)cfg.lora_rank;
        const int LG = 30, LQ = 10, D = (int)cfg.n_embd;
        const int GD = (int)cfg.gdn_head_dim, AD = (int)cfg.qsa_head_dim;
        const bool use_tp = cfg.tp_attn && exec_devs > 1;
        const int R_ATTN = use_tp ? (int)exec_devs : 1;
        const int HK_loc = (int)cfg.gdn_k_heads / R_ATTN, HV_loc = (int)cfg.gdn_v_heads / R_ATTN;
        const int VD_loc = HV_loc * GD, CD_loc = 2 * HK_loc * GD + VD_loc;
        const int HQ_loc = (int)cfg.qsa_heads / R_ATTN;
        const int HKV_full = (int)cfg.qsa_kv_heads;
        const int HKV_loc = use_tp ? ((HKV_full >= R_ATTN) ? (HKV_full / R_ATTN) : 1) : HKV_full;
        const int QD_loc = HQ_loc * AD, KVD_loc = HKV_loc * AD;

        h_lb_gdn_qkv_a.assign((size_t)KB * LG * LRK * D, 0);
        h_lb_gdn_out_b.assign((size_t)KB * LG * D * LRK, 0);
        h_lb_qsa_q_a.assign((size_t)KB * LQ * LRK * D, 0);
        h_lb_qsa_k_a.assign((size_t)KB * LQ * LRK * D, 0);
        h_lb_qsa_v_a.assign((size_t)KB * LQ * LRK * D, 0);
        h_lb_qsa_o_b.assign((size_t)KB * LQ * D * LRK, 0);

        h_lb_gdn_qkv_b.assign((size_t)R_ATTN, std::vector<uint16_t>((size_t)KB * LG * CD_loc * LRK, 0));
        h_lb_gdn_out_a.assign((size_t)R_ATTN, std::vector<uint16_t>((size_t)KB * LG * LRK * VD_loc, 0));
        h_lb_qsa_q_b.assign((size_t)R_ATTN, std::vector<uint16_t>((size_t)KB * LQ * (2 * QD_loc) * LRK, 0));
        h_lb_qsa_k_b.assign((size_t)R_ATTN, std::vector<uint16_t>((size_t)KB * LQ * KVD_loc * LRK, 0));
        h_lb_qsa_v_b.assign((size_t)R_ATTN, std::vector<uint16_t>((size_t)KB * LQ * KVD_loc * LRK, 0));
        h_lb_qsa_o_a.assign((size_t)R_ATTN, std::vector<uint16_t>((size_t)KB * LQ * LRK * QD_loc, 0));

        lora_bank_slots.assign((size_t)KB, LoraBankSlot{});
        lora_bank_slots[0].active = true;
        lora_bank_slots[0].name = lora.path.empty() ? "base" : "flagship";
        lora_bank_slots[0].path = lora.path;
        lora_bank_slots[0].scale = lora.scale;
        lora_bank_slots[0].pairs = fused_lora_count;
        lora_bank_slots[0].rank = lora.r;
    }

    /* Pack a PEFT cartridge into bank slot_k (1..K_max-1). When a flagship LoRA is pre-fused
       into base HBM weights, automatically packs (-flagship) into upper rank lanes so every
       cartridge (including "base" / empty path) matches standalone fused weights bit-accurately! */
    bool register_lora_cartridge(int slot_k, const std::string &name, const std::string &path,
                                 double override_scale, std::string &err, bool do_upload = true) {
        if (cfg.lora_bank_k <= 0) { err = "dynamic LoRA bank is disabled (--lora-bank-k 0)"; return false; }
        if (slot_k < 1 || slot_k >= (int)cfg.lora_bank_k) {
            err = "slot_k out of range (must be 1..K_max-1)";
            return false;
        }
        const bool is_base_req = path.empty() || path == "base" || path == "none";
        PeftLoraBundle cand;
        if (!is_base_req) {
            if (!cand.load(path, override_scale, err)) return false;
        }
        const int LRK = (int)cfg.lora_rank;
        const int LG = 30, LQ = 10, D = (int)cfg.n_embd;
        const int GD = (int)cfg.gdn_head_dim, AD = (int)cfg.qsa_head_dim;
        const int HK_full = (int)cfg.gdn_k_heads, HV_full = (int)cfg.gdn_v_heads;
        const int KD_full = HK_full * GD, VD_full = HV_full * GD, CD_full = 2 * KD_full + VD_full;
        const int HQ_full = (int)cfg.qsa_heads, HKV_full = (int)cfg.qsa_kv_heads;
        const int QD_full = HQ_full * AD, KVD_full = HKV_full * AD;
        const bool use_tp = cfg.tp_attn && exec_devs > 1;
        const int R_ATTN = use_tp ? (int)exec_devs : 1;
        const int HK_loc = HK_full / R_ATTN, HV_loc = HV_full / R_ATTN;
        const int KD_loc = HK_loc * GD, VD_loc = HV_loc * GD, CD_loc = 2 * KD_loc + VD_loc;
        const int HQ_loc = HQ_full / R_ATTN;
        const int HKV_loc = use_tp ? ((HKV_full >= R_ATTN) ? (HKV_full / R_ATTN) : 1) : HKV_full;
        const int QD_loc = HQ_loc * AD, KVD_loc = HKV_loc * AD;

        const bool subtract_fused = !lora.pairs.empty();
        int cand_r = is_base_req ? 0 : cand.r;
        if (cand_r == 0 && !is_base_req && !cand.pairs.empty()) cand_r = (int)cand.pairs.begin()->second.A.rows;
        int fused_r = subtract_fused ? (lora.r > 0 ? lora.r : (int)lora.pairs.begin()->second.A.rows) : 0;
        if (cand_r + fused_r > LRK) {
            char ebuf[192];
            snprintf(ebuf, sizeof(ebuf), "combined rank %d + %d exceeds lora_bank_rank=%d", cand_r, fused_r, LRK);
            err = ebuf;
            return false;
        }

        /* Zero out slot_k across all 12 host shadow tensors first */
        auto zero_slice_repl = [&](std::vector<uint16_t> &v, size_t per_k) {
            memset(v.data() + (size_t)slot_k * per_k, 0, per_k * sizeof(uint16_t));
        };
        auto zero_slice_sh = [&](std::vector<std::vector<uint16_t>> &sh, size_t per_k) {
            for (int r = 0; r < R_ATTN; r++) memset(sh[r].data() + (size_t)slot_k * per_k, 0, per_k * sizeof(uint16_t));
        };
        zero_slice_repl(h_lb_gdn_qkv_a, (size_t)LG * LRK * D);
        zero_slice_sh(h_lb_gdn_qkv_b, (size_t)LG * CD_loc * LRK);
        zero_slice_sh(h_lb_gdn_out_a, (size_t)LG * LRK * VD_loc);
        zero_slice_repl(h_lb_gdn_out_b, (size_t)LG * D * LRK);
        zero_slice_repl(h_lb_qsa_q_a, (size_t)LQ * LRK * D);
        zero_slice_sh(h_lb_qsa_q_b, (size_t)LQ * (2 * QD_loc) * LRK);
        zero_slice_repl(h_lb_qsa_k_a, (size_t)LQ * LRK * D);
        zero_slice_sh(h_lb_qsa_k_b, (size_t)LQ * KVD_loc * LRK);
        zero_slice_repl(h_lb_qsa_v_a, (size_t)LQ * LRK * D);
        zero_slice_sh(h_lb_qsa_v_b, (size_t)LQ * KVD_loc * LRK);
        zero_slice_sh(h_lb_qsa_o_a, (size_t)LQ * LRK * QD_loc);
        zero_slice_repl(h_lb_qsa_o_b, (size_t)LQ * D * LRK);

        int loaded_pairs = 0;
        auto pack_bundle = [&](const PeftLoraBundle &b, int r_off, double sign_mult, bool count_pairs) {
            if (b.pairs.empty()) return;
            const float sc = (float)(b.scale * sign_mult);
            int gi = 0, qi = 0;
            char lkey[256];
            for (int il = 0; il < 40; il++) {
                bool is_qsa = ((il % 4) == 3);
                if (!is_qsa) {
                    /* GDN in_proj_qkv: A[R, D] repl, B[CD_full, R] -> TP-sharded [CD_loc, LRK] */
                    snprintf(lkey, sizeof(lkey), "layers.%d.linear_attn.in_proj_qkv", il);
                    auto it = b.pairs.find(lkey);
                    if (it != b.pairs.end() && it->second.has_a && it->second.has_b &&
                        it->second.A.cols == D && it->second.B.rows == CD_full && it->second.A.rows == it->second.B.cols) {
                        int R = (int)it->second.A.rows;
                        uint16_t *da = h_lb_gdn_qkv_a.data() + ((size_t)slot_k * LG + (size_t)gi) * LRK * D;
                        for (int rr = 0; rr < R && (r_off + rr) < LRK; rr++) {
                            for (int d = 0; d < D; d++) {
                                da[(size_t)(r_off + rr) * D + d] = q4_f32_to_bf16(PeftLoraBundle::read_elem(it->second.A, (size_t)rr * D + d));
                            }
                        }
                        for (int r = 0; r < R_ATTN; r++) {
                            uint16_t *db = h_lb_gdn_qkv_b[r].data() + ((size_t)slot_k * LG + (size_t)gi) * CD_loc * LRK;
                            auto copy_b_rows = [&](int dst_row0, int src_row0, int nrows) {
                                for (int row = 0; row < nrows; row++) {
                                    for (int rr = 0; rr < R && (r_off + rr) < LRK; rr++) {
                                        float v = PeftLoraBundle::read_elem(it->second.B, (size_t)(src_row0 + row) * R + rr) * sc;
                                        db[(size_t)(dst_row0 + row) * LRK + (r_off + rr)] = q4_f32_to_bf16(v);
                                    }
                                }
                            };
                            copy_b_rows(0, r * KD_loc, KD_loc);
                            copy_b_rows(KD_loc, KD_full + r * KD_loc, KD_loc);
                            copy_b_rows(2 * KD_loc, 2 * KD_full + r * VD_loc, VD_loc);
                        }
                        if (count_pairs) loaded_pairs++;
                    }
                    /* GDN out_proj: A[R, VD_full] -> TP-sharded [LRK, VD_loc], B[D, R] repl */
                    snprintf(lkey, sizeof(lkey), "layers.%d.linear_attn.out_proj", il);
                    it = b.pairs.find(lkey);
                    if (it != b.pairs.end() && it->second.has_a && it->second.has_b &&
                        it->second.A.cols == VD_full && it->second.B.rows == D && it->second.A.rows == it->second.B.cols) {
                        int R = (int)it->second.A.rows;
                        for (int r = 0; r < R_ATTN; r++) {
                            uint16_t *da = h_lb_gdn_out_a[r].data() + ((size_t)slot_k * LG + (size_t)gi) * LRK * VD_loc;
                            for (int rr = 0; rr < R && (r_off + rr) < LRK; rr++) {
                                for (int c = 0; c < VD_loc; c++) {
                                    da[(size_t)(r_off + rr) * VD_loc + c] =
                                        q4_f32_to_bf16(PeftLoraBundle::read_elem(it->second.A, (size_t)rr * VD_full + (r * VD_loc + c)));
                                }
                            }
                        }
                        uint16_t *db = h_lb_gdn_out_b.data() + ((size_t)slot_k * LG + (size_t)gi) * D * LRK;
                        for (int d = 0; d < D; d++) {
                            for (int rr = 0; rr < R && (r_off + rr) < LRK; rr++) {
                                float v = PeftLoraBundle::read_elem(it->second.B, (size_t)d * R + rr) * sc;
                                db[(size_t)d * LRK + (r_off + rr)] = q4_f32_to_bf16(v);
                            }
                        }
                        if (count_pairs) loaded_pairs++;
                    }
                    gi++;
                } else {
                    auto pack_qsa_in = [&](const char *mod, int full_out, int loc_out, bool is_kv,
                                           std::vector<uint16_t> &va, std::vector<std::vector<uint16_t>> &vb) {
                        snprintf(lkey, sizeof(lkey), "layers.%d.self_attn.%s", il, mod);
                        auto it = b.pairs.find(lkey);
                        if (it == b.pairs.end() || !it->second.has_a || !it->second.has_b) return;
                        if (it->second.A.cols != D || it->second.B.rows != full_out || it->second.A.rows != it->second.B.cols) return;
                        int R = (int)it->second.A.rows;
                        uint16_t *da = va.data() + ((size_t)slot_k * LQ + (size_t)qi) * LRK * D;
                        for (int rr = 0; rr < R && (r_off + rr) < LRK; rr++) {
                            for (int d = 0; d < D; d++) {
                                da[(size_t)(r_off + rr) * D + d] = q4_f32_to_bf16(PeftLoraBundle::read_elem(it->second.A, (size_t)rr * D + d));
                            }
                        }
                        for (int r = 0; r < R_ATTN; r++) {
                            int src_row0 = is_kv
                                ? (((HKV_full >= R_ATTN) ? (r * HKV_loc) : (r / (R_ATTN / HKV_full))) * AD)
                                : (r * loc_out);
                            uint16_t *db = vb[r].data() + ((size_t)slot_k * LQ + (size_t)qi) * loc_out * LRK;
                            for (int row = 0; row < loc_out; row++) {
                                for (int rr = 0; rr < R && (r_off + rr) < LRK; rr++) {
                                    float v = PeftLoraBundle::read_elem(it->second.B, (size_t)(src_row0 + row) * R + rr) * sc;
                                    db[(size_t)row * LRK + (r_off + rr)] = q4_f32_to_bf16(v);
                                }
                            }
                        }
                        if (count_pairs) loaded_pairs++;
                    };
                    pack_qsa_in("q_proj", 2 * QD_full, 2 * QD_loc, false, h_lb_qsa_q_a, h_lb_qsa_q_b);
                    pack_qsa_in("k_proj", KVD_full, KVD_loc, true, h_lb_qsa_k_a, h_lb_qsa_k_b);
                    pack_qsa_in("v_proj", KVD_full, KVD_loc, true, h_lb_qsa_v_a, h_lb_qsa_v_b);

                    snprintf(lkey, sizeof(lkey), "layers.%d.self_attn.o_proj", il);
                    auto it = b.pairs.find(lkey);
                    if (it != b.pairs.end() && it->second.has_a && it->second.has_b &&
                        it->second.A.cols == QD_full && it->second.B.rows == D && it->second.A.rows == it->second.B.cols) {
                        int R = (int)it->second.A.rows;
                        for (int r = 0; r < R_ATTN; r++) {
                            uint16_t *da = h_lb_qsa_o_a[r].data() + ((size_t)slot_k * LQ + (size_t)qi) * LRK * QD_loc;
                            for (int rr = 0; rr < R && (r_off + rr) < LRK; rr++) {
                                for (int c = 0; c < QD_loc; c++) {
                                    da[(size_t)(r_off + rr) * QD_loc + c] =
                                        q4_f32_to_bf16(PeftLoraBundle::read_elem(it->second.A, (size_t)rr * QD_full + (r * QD_loc + c)));
                                }
                            }
                        }
                        uint16_t *db = h_lb_qsa_o_b.data() + ((size_t)slot_k * LQ + (size_t)qi) * D * LRK;
                        for (int d = 0; d < D; d++) {
                            for (int rr = 0; rr < R && (r_off + rr) < LRK; rr++) {
                                float v = PeftLoraBundle::read_elem(it->second.B, (size_t)d * R + rr) * sc;
                                db[(size_t)d * LRK + (r_off + rr)] = q4_f32_to_bf16(v);
                            }
                        }
                        if (count_pairs) loaded_pairs++;
                    }
                    qi++;
                }
            }
        };

        if (!is_base_req) pack_bundle(cand, 0, 1.0, true);
        if (subtract_fused) pack_bundle(lora, cand_r, -1.0, is_base_req);

        lora_bank_slots[(size_t)slot_k].active = true;
        lora_bank_slots[(size_t)slot_k].name = name.empty() ? ("lora_" + std::to_string(slot_k)) : name;
        lora_bank_slots[(size_t)slot_k].path = is_base_req ? "base" : cand.path;
        lora_bank_slots[(size_t)slot_k].scale = is_base_req ? 1.0 : cand.scale;
        lora_bank_slots[(size_t)slot_k].pairs = loaded_pairs;
        lora_bank_slots[(size_t)slot_k].rank = cand_r + fused_r;

        if (do_upload) {
            if (!upload_lora_bank_buffers()) {
                err = "failed uploading LoRA bank buffers to TPU HBM";
                return false;
            }
        }
        return true;
    }

    int select_kv_bucket_index(int n_tokens) const {
        for (size_t i = 0; i < pf_kv_buckets.size(); i++) {
            if (pf_kv_buckets[i] >= n_tokens) return (int)i;
        }
        return pf_kv_buckets.empty() ? -1 : (int)pf_kv_buckets.size() - 1;
    }

    bool tpu_g1_save_exec(int slot_id, int g1_idx) {
        if (!exe_pf_save_g1) return false;
        int32_t s_i = slot_id, g_i = g1_idx;
        PtReplicatedBuffer bs{}, bg{};
        if (pt_upload_replicated(exec_devs, &s_i, PJRT_Buffer_Type_S32, nullptr, 0, &bs) != PT_OK ||
            pt_upload_replicated(exec_devs, &g_i, PJRT_Buffer_Type_S32, nullptr, 0, &bg) != PT_OK) {
            pt_replicated_destroy(&bs); pt_replicated_destroy(&bg);
            return false;
        }
        PtReplicatedBuffer *args[14] = {
            &bs, &bg, &st_ple_hist, &st_gdn_conv, &st_gdn_s, &st_qsa_k, &st_qsa_v,
            &g1_ple, &g1_gc, &g1_gs, &g1_qk_q8, &g1_qk_sc, &g1_qv_q8, &g1_qv_sc
        };
        PtReplicatedBuffer d0{}, d1{}, d2{}, d3{}, d4{}, d5{}, d6{};
        PtReplicatedBuffer *outs[7] = { &d0, &d1, &d2, &d3, &d4, &d5, &d6 };
        PtDonationPair dons[7] = { {7, 0}, {8, 1}, {9, 2}, {10, 3}, {11, 4}, {12, 5}, {13, 6} };
        double sec = 0.0;
        PtStatus st = pt_execute_replicated(exe_pf_save_g1, exec_devs, 14, args, 7, outs, dons, 7,
                                            nullptr, 0, (int)launch_seq.fetch_add(1), &sec);
        pt_replicated_destroy(&bs); pt_replicated_destroy(&bg);
        pt_replicated_destroy(&d0); pt_replicated_destroy(&d1); pt_replicated_destroy(&d2);
        pt_replicated_destroy(&d3); pt_replicated_destroy(&d4); pt_replicated_destroy(&d5); pt_replicated_destroy(&d6);
        return st == PT_OK;
    }

    bool tpu_g1_load_exec(int slot_id, int g1_idx, double *out_ms) {
        if (!exe_pf_load_g1) return false;
        double t0 = now_sec();
        int32_t s_i = slot_id, g_i = g1_idx;
        PtReplicatedBuffer bs{}, bg{};
        if (pt_upload_replicated(exec_devs, &s_i, PJRT_Buffer_Type_S32, nullptr, 0, &bs) != PT_OK ||
            pt_upload_replicated(exec_devs, &g_i, PJRT_Buffer_Type_S32, nullptr, 0, &bg) != PT_OK) {
            pt_replicated_destroy(&bs); pt_replicated_destroy(&bg);
            return false;
        }
        PtReplicatedBuffer *args[14] = {
            &bs, &bg, &st_ple_hist, &st_gdn_conv, &st_gdn_s, &st_qsa_k, &st_qsa_v,
            &g1_ple, &g1_gc, &g1_gs, &g1_qk_q8, &g1_qk_sc, &g1_qv_q8, &g1_qv_sc
        };
        PtReplicatedBuffer d0{}, d1{}, d2{}, d3{}, d4{};
        PtReplicatedBuffer *outs[5] = { &d0, &d1, &d2, &d3, &d4 };
        PtDonationPair dons[5] = { {2, 0}, {3, 1}, {4, 2}, {5, 3}, {6, 4} };
        double sec = 0.0;
        PtStatus st = pt_execute_replicated(exe_pf_load_g1, exec_devs, 14, args, 5, outs, dons, 5,
                                            nullptr, 0, (int)launch_seq.fetch_add(1), &sec);
        pt_replicated_destroy(&bs); pt_replicated_destroy(&bg);
        pt_replicated_destroy(&d0); pt_replicated_destroy(&d1); pt_replicated_destroy(&d2);
        pt_replicated_destroy(&d3); pt_replicated_destroy(&d4);
        if (out_ms) *out_ms = (now_sec() - t0) * 1000.0;
        return st == PT_OK;
    }

    std::shared_ptr<TpuPrefixG2Blob> tpu_g1_extract_to_g2(int g1_idx, int n_tokens) {
        int bi = select_kv_bucket_index(n_tokens);
        if (bi < 0 || !exe_pf_extract_g1[(size_t)bi]) return nullptr;
        const int KV = pf_kv_buckets[(size_t)bi];
        const int LG = 30, LQ = 10;
        const int H = (int)cfg.hc_count, D = (int)cfg.n_embd, HD = H * D;
        const int PH = ((int)cfg.ple_conv_k - 1) * (int)cfg.ple_ngram;
        const int GH = (int)cfg.gdn_conv_k - 1, GD = (int)cfg.gdn_head_dim, AD = (int)cfg.qsa_head_dim;
        const bool use_tp = cfg.tp_attn && exec_devs > 1;
        const int R_ATTN = use_tp ? (int)exec_devs : 1;
        const int HK_loc = (int)cfg.gdn_k_heads / R_ATTN, HV_loc = (int)cfg.gdn_v_heads / R_ATTN;
        const int VD_loc = HV_loc * GD, CD_loc = 2 * HK_loc * GD + VD_loc;
        const int HKV_full = (int)cfg.qsa_kv_heads;
        const int HKV_loc = use_tp ? ((HKV_full >= R_ATTN) ? (HKV_full / R_ATTN) : 1) : HKV_full;
        const int kv_unique = (use_tp && HKV_full < R_ATTN) ? HKV_full : (use_tp ? R_ATTN : 1);
        const int kv_rep_stride = (use_tp && HKV_full < R_ATTN) ? (R_ATTN / HKV_full) : 1;

        int32_t g_i = g1_idx;
        PtReplicatedBuffer bg{};
        if (pt_upload_replicated(exec_devs, &g_i, PJRT_Buffer_Type_S32, nullptr, 0, &bg) != PT_OK) return nullptr;
        PtReplicatedBuffer *args[8] = {
            &bg, &g1_ple, &g1_gc, &g1_gs, &g1_qk_q8, &g1_qk_sc, &g1_qv_q8, &g1_qv_sc
        };
        PtReplicatedBuffer o_ple{}, o_gc{}, o_gs{}, o_kq{}, o_ks{}, o_vq{}, o_vs{};
        PtReplicatedBuffer *outs[7] = { &o_ple, &o_gc, &o_gs, &o_kq, &o_ks, &o_vq, &o_vs };
        double sec = 0.0;
        PtStatus st = pt_execute_replicated(exe_pf_extract_g1[(size_t)bi], exec_devs, 8, args, 7, outs, nullptr, 0,
                                            nullptr, 0, (int)launch_seq.fetch_add(1), &sec);
        pt_replicated_destroy(&bg);
        if (st != PT_OK) {
            pt_replicated_destroy(&o_ple); pt_replicated_destroy(&o_gc); pt_replicated_destroy(&o_gs);
            pt_replicated_destroy(&o_kq); pt_replicated_destroy(&o_ks); pt_replicated_destroy(&o_vq); pt_replicated_destroy(&o_vs);
            return nullptr;
        }

        auto blob = std::make_shared<TpuPrefixG2Blob>();
        blob->kv_bucket = KV;
        blob->ple.resize((size_t)PH * HD);
        blob->gc.resize(exec_devs);
        blob->gs.resize(exec_devs);
        for (size_t d = 0; d < exec_devs; d++) {
            blob->gc[d].resize((size_t)LG * GH * CD_loc);
            blob->gs[d].resize((size_t)LG * HV_loc * GD * GD);
        }
        const int kv_rep = (use_tp && R_ATTN > HKV_full && (R_ATTN % HKV_full == 0) && (KV % (R_ATTN / HKV_full) == 0))
            ? (R_ATTN / HKV_full) : 1;
        const int KV_IN = KV / kv_rep;
        std::vector<std::vector<int8_t>> tmp_kq((size_t)kv_unique), tmp_vq((size_t)kv_unique);
        std::vector<std::vector<float>> tmp_ks((size_t)kv_unique), tmp_vs((size_t)kv_unique);
        for (int u = 0; u < kv_unique; u++) {
            tmp_kq[(size_t)u].resize((size_t)LQ * HKV_loc * KV * AD);
            tmp_ks[(size_t)u].resize((size_t)LQ * HKV_loc * KV);
            tmp_vq[(size_t)u].resize((size_t)LQ * HKV_loc * KV * AD);
            tmp_vs[(size_t)u].resize((size_t)LQ * HKV_loc * KV);
        }

        std::atomic<bool> ok{true};
        if (pt_download_buffer(o_ple.dev[0], blob->ple.data(), blob->ple.size() * sizeof(float)) != PT_OK) ok.store(false);
        #pragma omp parallel for num_threads((int)exec_devs) if(exec_devs > 1)
        for (int d = 0; d < (int)exec_devs; d++) {
            if (pt_download_buffer(o_gc.dev[d], blob->gc[(size_t)d].data(), blob->gc[(size_t)d].size() * sizeof(float)) != PT_OK) ok.store(false);
            if (pt_download_buffer(o_gs.dev[d], blob->gs[(size_t)d].data(), blob->gs[(size_t)d].size() * sizeof(float)) != PT_OK) ok.store(false);
        }
        #pragma omp parallel for num_threads(kv_unique) if(kv_unique > 1)
        for (int u = 0; u < kv_unique; u++) {
            int dev = u * kv_rep_stride;
            if (pt_download_buffer(o_kq.dev[dev], tmp_kq[(size_t)u].data(), tmp_kq[(size_t)u].size() * sizeof(int8_t)) != PT_OK) ok.store(false);
            if (pt_download_buffer(o_ks.dev[dev], tmp_ks[(size_t)u].data(), tmp_ks[(size_t)u].size() * sizeof(float)) != PT_OK) ok.store(false);
            if (pt_download_buffer(o_vq.dev[dev], tmp_vq[(size_t)u].data(), tmp_vq[(size_t)u].size() * sizeof(int8_t)) != PT_OK) ok.store(false);
            if (pt_download_buffer(o_vs.dev[dev], tmp_vs[(size_t)u].data(), tmp_vs[(size_t)u].size() * sizeof(float)) != PT_OK) ok.store(false);
        }
        pt_replicated_destroy(&o_ple); pt_replicated_destroy(&o_gc); pt_replicated_destroy(&o_gs);
        pt_replicated_destroy(&o_kq); pt_replicated_destroy(&o_ks); pt_replicated_destroy(&o_vq); pt_replicated_destroy(&o_vs);

        if (!ok.load()) {
            for (auto &v : tmp_kq) if (!v.empty()) tpu_secure_bzero(v.data(), v.size());
            for (auto &v : tmp_vq) if (!v.empty()) tpu_secure_bzero(v.data(), v.size());
            blob->zero_and_clear();
            return nullptr;
        }
        if (kv_rep > 1) {
            /* Pre-shard KV into exec_devs contiguous [LQ, HKV_loc, KV_IN, AD] chunks for zero-copy 4x ICI all_gather restore */
            blob->qk_q8.resize(exec_devs);
            blob->qk_sc.resize(exec_devs);
            blob->qv_q8.resize(exec_devs);
            blob->qv_sc.resize(exec_devs);
            for (size_t d = 0; d < exec_devs; d++) {
                blob->qk_q8[d].resize((size_t)LQ * HKV_loc * KV_IN * AD);
                blob->qk_sc[d].resize((size_t)LQ * HKV_loc * KV_IN);
                blob->qv_q8[d].resize((size_t)LQ * HKV_loc * KV_IN * AD);
                blob->qv_sc[d].resize((size_t)LQ * HKV_loc * KV_IN);
            }
            #pragma omp parallel for num_threads((int)exec_devs) if(exec_devs > 1)
            for (int d = 0; d < (int)exec_devs; d++) {
                int u = d / kv_rep;
                int sub = d % kv_rep;
                for (int q = 0; q < LQ * HKV_loc; q++) {
                    size_t src_off_q = ((size_t)q * KV + (size_t)sub * KV_IN) * AD;
                    size_t dst_off_q = (size_t)q * KV_IN * AD;
                    memcpy(blob->qk_q8[(size_t)d].data() + dst_off_q, tmp_kq[(size_t)u].data() + src_off_q, (size_t)KV_IN * AD);
                    memcpy(blob->qv_q8[(size_t)d].data() + dst_off_q, tmp_vq[(size_t)u].data() + src_off_q, (size_t)KV_IN * AD);
                    size_t src_off_s = (size_t)q * KV + (size_t)sub * KV_IN;
                    size_t dst_off_s = (size_t)q * KV_IN;
                    memcpy(blob->qk_sc[(size_t)d].data() + dst_off_s, tmp_ks[(size_t)u].data() + src_off_s, (size_t)KV_IN * sizeof(float));
                    memcpy(blob->qv_sc[(size_t)d].data() + dst_off_s, tmp_vs[(size_t)u].data() + src_off_s, (size_t)KV_IN * sizeof(float));
                }
            }
            for (auto &v : tmp_kq) if (!v.empty()) tpu_secure_bzero(v.data(), v.size());
            for (auto &v : tmp_vq) if (!v.empty()) tpu_secure_bzero(v.data(), v.size());
            for (auto &v : tmp_ks) if (!v.empty()) tpu_secure_bzero(v.data(), v.size() * sizeof(float));
            for (auto &v : tmp_vs) if (!v.empty()) tpu_secure_bzero(v.data(), v.size() * sizeof(float));
        } else {
            blob->qk_q8 = std::move(tmp_kq);
            blob->qk_sc = std::move(tmp_ks);
            blob->qv_q8 = std::move(tmp_vq);
            blob->qv_sc = std::move(tmp_vs);
        }
        blob->total_bytes = blob->ple.size() * sizeof(float) +
            exec_devs * (blob->gc[0].size() + blob->gs[0].size()) * sizeof(float) +
            blob->qk_q8.size() * (blob->qk_q8[0].size() * 2 + blob->qk_sc[0].size() * 2 * sizeof(float));
        return blob;
    }

    bool tpu_g2_inject_into_slot(int slot_id, const TpuPrefixG2Blob &blob, double *out_ms) {
        int bi = select_kv_bucket_index(blob.kv_bucket);
        if (bi < 0 || !exe_pf_inject_slot[(size_t)bi] || pf_kv_buckets[(size_t)bi] != blob.kv_bucket) return false;
        double t0 = now_sec();
        const int KV = blob.kv_bucket;
        const int LG = 30, LQ = 10;
        const int H = (int)cfg.hc_count, D = (int)cfg.n_embd, HD = H * D;
        const int PH = ((int)cfg.ple_conv_k - 1) * (int)cfg.ple_ngram;
        const int GH = (int)cfg.gdn_conv_k - 1, GD = (int)cfg.gdn_head_dim, AD = (int)cfg.qsa_head_dim;
        const bool use_tp = cfg.tp_attn && exec_devs > 1;
        const int R_ATTN = use_tp ? (int)exec_devs : 1;
        const int HK_loc = (int)cfg.gdn_k_heads / R_ATTN, HV_loc = (int)cfg.gdn_v_heads / R_ATTN;
        const int VD_loc = HV_loc * GD, CD_loc = 2 * HK_loc * GD + VD_loc;
        const int HKV_full = (int)cfg.qsa_kv_heads;
        const int HKV_loc = use_tp ? ((HKV_full >= R_ATTN) ? (HKV_full / R_ATTN) : 1) : HKV_full;
        const int kv_rep = (use_tp && R_ATTN > HKV_full && (R_ATTN % HKV_full == 0) && (KV % (R_ATTN / HKV_full) == 0))
            ? (R_ATTN / HKV_full) : 1;
        const int KV_IN = KV / kv_rep;

        int64_t d_ple[2] = { PH, HD };
        int64_t d_gc[3]  = { LG, GH, CD_loc };
        int64_t d_gs[4]  = { LG, HV_loc, GD, GD };
        int64_t d_kq[4]  = { LQ, HKV_loc, KV_IN, AD };
        int64_t d_ks[3]  = { LQ, HKV_loc, KV_IN };

        int32_t s_i = slot_id;
        PtReplicatedBuffer b_s{}, b_ple{}, b_gc{}, b_gs{}, b_kq{}, b_ks{}, b_vq{}, b_vs{};
        PtReplicatedBuffer *bufs[8] = { &b_s, &b_ple, &b_gc, &b_gs, &b_kq, &b_ks, &b_vq, &b_vs };
        for (int bi_u = 0; bi_u < 8; bi_u++) {
            bufs[bi_u]->num_devices = exec_devs;
            bufs[bi_u]->dev = (PJRT_Buffer **)calloc(exec_devs, sizeof(PJRT_Buffer *));
            if (!bufs[bi_u]->dev) {
                for (int j = 0; j < 8; j++) pt_replicated_destroy(bufs[j]);
                return false;
            }
        }

        /* Overlap ALL 8 tensors across ALL exec_devs in a single parallel OpenMP region! */
        std::atomic<bool> up_ok{true};
        const int n_tasks = 8 * (int)exec_devs;
        #pragma omp parallel for schedule(dynamic, 1) num_threads(n_tasks > 32 ? 32 : n_tasks) if(n_tasks > 1)
        for (int tid = 0; tid < n_tasks; tid++) {
            int t = tid / (int)exec_devs;
            int d = tid % (int)exec_devs;
            size_t kv_idx = (kv_rep > 1) ? (size_t)d : ((use_tp && d < (int)blob.qk_q8.size()) ? (size_t)d : 0u);
            PtStatus ust = PT_OK;
            switch (t) {
                case 0: ust = pt_upload_buffer((size_t)d, &s_i, PJRT_Buffer_Type_S32, nullptr, 0, &b_s.dev[d]); break;
                case 1: ust = pt_upload_buffer((size_t)d, blob.ple.data(), PJRT_Buffer_Type_F32, d_ple, 2, &b_ple.dev[d]); break;
                case 2: ust = pt_upload_buffer((size_t)d, blob.gc[(size_t)d].data(), PJRT_Buffer_Type_F32, d_gc, 3, &b_gc.dev[d]); break;
                case 3: ust = pt_upload_buffer((size_t)d, blob.gs[(size_t)d].data(), PJRT_Buffer_Type_F32, d_gs, 4, &b_gs.dev[d]); break;
                case 4: ust = pt_upload_buffer((size_t)d, blob.qk_q8[kv_idx].data(), PJRT_Buffer_Type_S8, d_kq, 4, &b_kq.dev[d]); break;
                case 5: ust = pt_upload_buffer((size_t)d, blob.qk_sc[kv_idx].data(), PJRT_Buffer_Type_F32, d_ks, 3, &b_ks.dev[d]); break;
                case 6: ust = pt_upload_buffer((size_t)d, blob.qv_q8[kv_idx].data(), PJRT_Buffer_Type_S8, d_kq, 4, &b_vq.dev[d]); break;
                case 7: ust = pt_upload_buffer((size_t)d, blob.qv_sc[kv_idx].data(), PJRT_Buffer_Type_F32, d_ks, 3, &b_vs.dev[d]); break;
            }
            if (ust != PT_OK) up_ok.store(false);
        }

        bool ex_ok = false;
        if (up_ok.load()) {
            PtReplicatedBuffer *args[13] = {
                &b_s, &st_ple_hist, &st_gdn_conv, &st_gdn_s, &st_qsa_k, &st_qsa_v,
                &b_ple, &b_gc, &b_gs, &b_kq, &b_ks, &b_vq, &b_vs
            };
            PtReplicatedBuffer d0{}, d1{}, d2{}, d3{}, d4{};
            PtReplicatedBuffer *outs[5] = { &d0, &d1, &d2, &d3, &d4 };
            PtDonationPair dons[5] = { {1, 0}, {2, 1}, {3, 2}, {4, 3}, {5, 4} };
            double sec = 0.0;
            ex_ok = (pt_execute_replicated(exe_pf_inject_slot[(size_t)bi], exec_devs, 13, args, 5, outs, dons, 5,
                                           nullptr, 0, (int)launch_seq.fetch_add(1), &sec) == PT_OK);
            pt_replicated_destroy(&d0); pt_replicated_destroy(&d1); pt_replicated_destroy(&d2);
            pt_replicated_destroy(&d3); pt_replicated_destroy(&d4);
        }
        pt_replicated_destroy(&b_s); pt_replicated_destroy(&b_ple);
        pt_replicated_destroy(&b_gc); pt_replicated_destroy(&b_gs);
        pt_replicated_destroy(&b_kq); pt_replicated_destroy(&b_ks);
        pt_replicated_destroy(&b_vq); pt_replicated_destroy(&b_vs);
        if (out_ms) *out_ms = (now_sec() - t0) * 1000.0;
        return ex_ok;
    }

    bool prefix_save_from_slot(int slot_id, const std::string &tenant_salt,
                               int lora_id, int lora_scale_milli,
                               const int32_t *tokens, int n_tokens, int64_t now_ms,
                               TpuPromMetrics *prom = nullptr) {
        if (g1_slots <= 0 || !exe_pf_save_g1 || !tokens) return false;
        coax_t_TpuPrefixAlign al = tpu_q4_prefix_align(n_tokens, 64, 64);
        if (!al.admissible || al.aligned_tokens < 64) return false;
        int n_al = (int)al.aligned_tokens;
        prefix_pool.sweep_expired(now_ms);

        uint64_t slo = 0, shi = 0;
        tpu_derive_salt_ids(tenant_salt, slo, shi);
        uint8_t hmac32[32];
        tpu_compute_prefix_hmac(tenant_salt, lora_id, lora_scale_milli, tokens, n_al, hmac32);
        int existing = prefix_pool.find_exact_entry(slo, shi, hmac32, lora_id, lora_scale_milli, n_al);
        if (existing >= 0 && prefix_pool.entries[(size_t)existing].tier == TPU_PFX_G1) {
            prefix_pool.entries[(size_t)existing].last_access_ms = now_ms;
            return true;
        }

        coax_t_TpuPrefixTierAction act = tpu_q4_prefix_placement(
            prefix_pool.g1_slot_bytes, prefix_pool.g1_used_bytes, prefix_pool.g1_cap_bytes,
            prefix_pool.g1_active, prefix_pool.g1_max_slots,
            prefix_pool.g2_used_bytes, prefix_pool.g2_cap_bytes);
        if (act == COAX_TpuPrefixTierAction_reject) return false;

        int dst_g1 = -1;
        if (act == COAX_TpuPrefixTierAction_place_g1) {
            dst_g1 = prefix_pool.alloc_free_g1_slot();
        }
        if (dst_g1 < 0) {
            /* Demote LRU G1 entry to G2 host RAM (or evict if G2 disabled) */
            int vi = prefix_pool.find_lru_entry(TPU_PFX_G1);
            if (vi < 0) return false;
            TpuPrefixEntry &v = prefix_pool.entries[(size_t)vi];
            dst_g1 = v.g1_idx;
            prefix_pool.g1_used_bytes = std::max<int64_t>(0, prefix_pool.g1_used_bytes - v.entry_bytes);
            prefix_pool.g1_active = std::max(0, prefix_pool.g1_active - 1);
            if (prefix_pool.g2_cap_bytes > 0) {
                auto g2blob = tpu_g1_extract_to_g2(dst_g1, v.n_tokens);
                if (g2blob && (int64_t)g2blob->total_bytes <= prefix_pool.g2_cap_bytes) {
                    while (prefix_pool.g2_used_bytes + (int64_t)g2blob->total_bytes > prefix_pool.g2_cap_bytes) {
                        if (!prefix_pool.evict_one_g2()) break;
                    }
                    if (prefix_pool.g2_used_bytes + (int64_t)g2blob->total_bytes <= prefix_pool.g2_cap_bytes) {
                        v.tier = TPU_PFX_G2;
                        v.g1_idx = -1;
                        v.g2 = g2blob;
                        v.entry_bytes = (int64_t)g2blob->total_bytes;
                        prefix_pool.g2_used_bytes += v.entry_bytes;
                        prefix_pool.g1_demotions++;
                    } else {
                        g2blob->zero_and_clear();
                        v.zero_and_reset(true, prefix_pool.zdr_zeroings);
                    }
                } else {
                    if (g2blob) g2blob->zero_and_clear();
                    v.zero_and_reset(true, prefix_pool.zdr_zeroings);
                }
            } else {
                v.zero_and_reset(true, prefix_pool.zdr_zeroings);
            }
        }

        if (!tpu_g1_save_exec(slot_id, dst_g1)) {
            if (dst_g1 >= 0 && dst_g1 < prefix_pool.g1_max_slots) prefix_pool.g1_occupied[(size_t)dst_g1] = false;
            return false;
        }
        int ei = (existing >= 0) ? existing : prefix_pool.alloc_entry_slot();
        TpuPrefixEntry &e = prefix_pool.entries[(size_t)ei];
        if (existing >= 0 && e.tier == TPU_PFX_G2) {
            prefix_pool.g2_used_bytes = std::max<int64_t>(0, prefix_pool.g2_used_bytes - e.entry_bytes);
            e.zero_and_reset(true, prefix_pool.zdr_zeroings);
        }
        e.valid = true;
        e.tier = TPU_PFX_G1;
        e.g1_idx = dst_g1;
        e.salt_lo = slo;
        e.salt_hi = shi;
        memcpy(e.hmac32, hmac32, 32);
        e.lora_id = lora_id;
        e.lora_scale_milli = lora_scale_milli;
        e.n_tokens = n_al;
        e.tokens.assign(tokens, tokens + n_al);
        e.entry_bytes = prefix_pool.g1_slot_bytes;
        e.created_ms = now_ms;
        e.last_access_ms = now_ms;
        int64_t ttl_ms = prefix_pool.effective_ttl_ms();
        e.expires_ms = (ttl_ms > 0) ? (now_ms + ttl_ms) : 0;
        prefix_pool.g1_used_bytes += e.entry_bytes;
        prefix_pool.g1_active++;
        if (prom) {
            prom->g1_used_bytes.store(prefix_pool.g1_used_bytes, std::memory_order_relaxed);
            prom->g2_used_bytes.store(prefix_pool.g2_used_bytes, std::memory_order_relaxed);
            prom->zdr_zeroings_total.store((int64_t)prefix_pool.zdr_zeroings, std::memory_order_relaxed);
        }
        return true;
    }

    int prefix_restore_into_slot(int slot_id, const std::string &tenant_salt,
                                 int lora_id, int lora_scale_milli,
                                 const int32_t *tokens, int n_tokens, int64_t now_ms,
                                 TpuPrefixTier &out_tier, double &out_restore_ms,
                                 TpuPromMetrics *prom = nullptr) {
        out_tier = TPU_PFX_NONE;
        out_restore_ms = 0.0;
        if (g1_slots <= 0 && prefix_pool.g2_cap_bytes <= 0) return 0;
        int matched = 0;
        int idx_e = prefix_pool.lookup_index(tenant_salt, lora_id, lora_scale_milli, tokens, n_tokens, now_ms, matched);
        if (prom) {
            prom->g1_used_bytes.store(prefix_pool.g1_used_bytes, std::memory_order_relaxed);
            prom->g2_used_bytes.store(prefix_pool.g2_used_bytes, std::memory_order_relaxed);
            prom->zdr_zeroings_total.store((int64_t)prefix_pool.zdr_zeroings, std::memory_order_relaxed);
        }
        if (idx_e < 0 || matched <= 0) return 0;
        TpuPrefixEntry &e = prefix_pool.entries[(size_t)idx_e];
        if (e.tier == TPU_PFX_G1 && e.g1_idx >= 0) {
            if (!tpu_g1_load_exec(slot_id, e.g1_idx, &out_restore_ms)) return 0;
            prefix_pool.last_g1_restore_ms = out_restore_ms;
            out_tier = TPU_PFX_G1;
            return matched;
        }
        if (e.tier == TPU_PFX_G2 && e.g2) {
            if (!tpu_g2_inject_into_slot(slot_id, *e.g2, &out_restore_ms)) return 0;
            prefix_pool.last_g2_restore_ms = out_restore_ms;
            out_tier = TPU_PFX_G2;
            return matched;
        }
        return 0;
    }

    static bool load_tensor_f32_into(const PtQwen4Index &idx, const char *name, size_t expected, float *dst, float add_bias) {
        const void *ptr = nullptr;
        const PtQwen4TensorEntry *te = pt_qwen4_index_find(&idx, name, &ptr);
        if (!te || !ptr) { fprintf(stderr, "[q4-serve] MISSING f32 tensor: %s\n", name); return false; }
        size_t n = 1;
        for (int d = 0; d < te->ndims; d++) n *= (size_t)te->shape[d];
        if (n != expected) {
            fprintf(stderr, "[q4-serve] SHAPE mismatch on %s: got %zu expected %zu\n", name, n, expected);
            return false;
        }
        if (te->st_dtype == PT_Q4_ST_F32) {
            const float *s = (const float *)ptr;
            for (size_t i = 0; i < n; i++) dst[i] = s[i] + add_bias;
        } else if (te->st_dtype == PT_Q4_ST_BF16) {
            const uint16_t *s = (const uint16_t *)ptr;
            for (size_t i = 0; i < n; i++) dst[i] = q4_bf16_to_f32(s[i]) + add_bias;
        } else {
            fprintf(stderr, "[q4-serve] Unsupported dtype %d on %s\n", (int)te->st_dtype, name);
            return false;
        }
        return true;
    }

    static bool load_tensor_bf16_into(const PtQwen4Index &idx, const char *name, size_t expected, uint16_t *dst) {
        const void *ptr = nullptr;
        const PtQwen4TensorEntry *te = pt_qwen4_index_find(&idx, name, &ptr);
        if (!te || !ptr) { fprintf(stderr, "[q4-serve] MISSING bf16 tensor: %s\n", name); return false; }
        size_t n = 1;
        for (int d = 0; d < te->ndims; d++) n *= (size_t)te->shape[d];
        if (n != expected) {
            fprintf(stderr, "[q4-serve] SHAPE mismatch on %s: got %zu expected %zu\n", name, n, expected);
            return false;
        }
        if (te->st_dtype == PT_Q4_ST_BF16) {
            memcpy(dst, ptr, n * sizeof(uint16_t));
        } else if (te->st_dtype == PT_Q4_ST_F32) {
            const float *s = (const float *)ptr;
            for (size_t i = 0; i < n; i++) dst[i] = q4_f32_to_bf16(s[i]);
        } else {
            fprintf(stderr, "[q4-serve] Unsupported dtype %d on %s\n", (int)te->st_dtype, name);
            return false;
        }
        return true;
    }

    bool compile_cached(const std::string &tag, const std::string &mlir, PtExecutable *out_exec) {
        std::string cpath;
        if (!cli.cache_dir.empty()) {
            mkdir_p(cli.cache_dir);
            std::string key_in = std::string(dinfo.device_kind) + "|" + dinfo.platform_version + "|" + mlir;
            char hex65[65] = {0};
            coax_v_u8 dv = { (uint8_t *)key_in.data(), (int64_t)key_in.size() };
            coax_v_u8 hv = { (uint8_t *)hex65, 64 };
            if (tpu_sha256_hex(dv, hv)) {
                cpath = cli.cache_dir + "/" + tag + "_" + std::string(hex65, 16) + ".pjrt";
                FILE *cf = fopen(cpath.c_str(), "rb");
                if (cf) {
                    fseek(cf, 0, SEEK_END);
                    long sz = ftell(cf);
                    fseek(cf, 0, SEEK_SET);
                    if (sz > 0) {
                        std::vector<uint8_t> bytes((size_t)sz);
                        if (fread(bytes.data(), 1, (size_t)sz, cf) == (size_t)sz) {
                            fclose(cf);
                            double sec = 0.0;
                            if (pt_executable_deserialize_and_load(bytes.data(), bytes.size(), out_exec, &sec) == PT_OK) {
                                fprintf(stderr, "[q4-serve] Loaded cached %s in %.2fs\n", tag.c_str(), sec);
                                return true;
                            }
                        } else fclose(cf);
                    } else fclose(cf);
                }
            }
        }
        double sec = 0.0;
        PtStatus st = pt_compile_mlir_pmap(mlir.data(), mlir.size(), (int)exec_devs, out_exec, &sec);
        if (st != PT_OK) {
            fprintf(stderr, "[q4-serve] COMPILE FAILED for %s: %s\n", tag.c_str(), pt_log());
            return false;
        }
        PtCompiledMemoryStats ms{};
        if (pt_executable_get_compiled_memory_stats(*out_exec, &ms) == PT_OK) {
            fprintf(stderr, "[q4-serve] Compiled %s in %.2fs | code=%.1f MB temp=%.1f MB peak=%.1f MB\n",
                    tag.c_str(), sec,
                    (double)ms.generated_code_bytes / 1048576.0,
                    (double)ms.temp_bytes / 1048576.0,
                    (double)ms.peak_memory_bytes / 1048576.0);
        } else {
            fprintf(stderr, "[q4-serve] Compiled %s in %.2fs\n", tag.c_str(), sec);
        }
        if (!cpath.empty()) {
            uint8_t *ser = nullptr; size_t slen = 0;
            if (pt_executable_serialize(*out_exec, &ser, &slen) == PT_OK && ser && slen > 0) {
                FILE *cf = fopen(cpath.c_str(), "wb");
                if (cf) { fwrite(ser, 1, slen, cf); fclose(cf); }
                free(ser);
            }
        }
        return true;
    }

    /* Upload (or hot-reload) the 6 LoRA-targeted stacked BF16 dense attention weight buffers */
    bool upload_lora_targeted_weights() {
        const char *pfx = idx.cfg.vlm_hf_prefix ? "model.language_model." : "model.";
        const int LG = 30, LQ = 10;
        const int D = (int)cfg.n_embd;
        const int GD = (int)cfg.gdn_head_dim, AD = (int)cfg.qsa_head_dim;
        const int HK_full = (int)cfg.gdn_k_heads, HV_full = (int)cfg.gdn_v_heads;
        const int KD_full = HK_full * GD, VD_full = HV_full * GD, CD_full = 2 * KD_full + VD_full;
        const int HQ_full = (int)cfg.qsa_heads, HKV_full = (int)cfg.qsa_kv_heads;
        const int QD_full = HQ_full * AD, KVD_full = HKV_full * AD;

        const bool use_tp = cfg.tp_attn && exec_devs > 1;
        const int R_ATTN = use_tp ? (int)exec_devs : 1;
        const int HK_loc = HK_full / R_ATTN, HV_loc = HV_full / R_ATTN;
        const int KD_loc = HK_loc * GD, VD_loc = HV_loc * GD, CD_loc = 2 * KD_loc + VD_loc;
        const int HQ_loc = HQ_full / R_ATTN;
        const int HKV_loc = use_tp ? ((HKV_full >= R_ATTN) ? (HKV_full / R_ATTN) : 1) : HKV_full;
        const int QD_loc = HQ_loc * AD, KVD_loc = HKV_loc * AD;

        fused_lora_count = 0;
        max_lora_rel_delta = 0.0;

        std::vector<std::vector<uint16_t>> sh_qkv(R_ATTN), sh_out(R_ATTN), sh_q(R_ATTN), sh_k(R_ATTN), sh_v(R_ATTN), sh_o(R_ATTN);
        for (int r = 0; r < R_ATTN; r++) {
            sh_qkv[r].resize((size_t)LG * CD_loc * D);
            sh_out[r].resize((size_t)LG * D * VD_loc);
            sh_q[r].resize((size_t)LQ * 2 * QD_loc * D);
            sh_k[r].resize((size_t)LQ * KVD_loc * D);
            sh_v[r].resize((size_t)LQ * KVD_loc * D);
            sh_o[r].resize((size_t)LQ * D * QD_loc);
        }

        std::vector<uint16_t> full_qkv((size_t)CD_full * D), full_out((size_t)D * VD_full);
        std::vector<uint16_t> full_q((size_t)2 * QD_full * D), full_k((size_t)KVD_full * D);
        std::vector<uint16_t> full_v((size_t)KVD_full * D), full_o((size_t)D * QD_full);

        int gi = 0, qi = 0;
        char nm[256], lkey[256];
        for (int il = 0; il < 40; il++) {
            bool is_qsa = ((il % 4) == 3);
            double rd = 0.0;
            if (!is_qsa) {
                snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.in_proj_qkv.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, full_qkv.size(), full_qkv.data())) return false;
                snprintf(lkey, sizeof(lkey), "layers.%d.linear_attn.in_proj_qkv", il);
                if (lora.fuse_into_bf16(lkey, full_qkv.data(), CD_full, D, &rd)) {
                    fused_lora_count++; if (rd > max_lora_rel_delta) max_lora_rel_delta = rd;
                }

                snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.out_proj.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, full_out.size(), full_out.data())) return false;
                snprintf(lkey, sizeof(lkey), "layers.%d.linear_attn.out_proj", il);
                if (lora.fuse_into_bf16(lkey, full_out.data(), D, VD_full, &rd)) {
                    fused_lora_count++; if (rd > max_lora_rel_delta) max_lora_rel_delta = rd;
                }

                for (int r = 0; r < R_ATTN; r++) {
                    uint16_t *dq = sh_qkv[r].data() + (size_t)gi * CD_loc * D;
                    memcpy(dq, full_qkv.data() + (size_t)(r * KD_loc) * D, (size_t)KD_loc * D * sizeof(uint16_t));
                    memcpy(dq + (size_t)KD_loc * D, full_qkv.data() + (size_t)(KD_full + r * KD_loc) * D, (size_t)KD_loc * D * sizeof(uint16_t));
                    memcpy(dq + (size_t)(2 * KD_loc) * D, full_qkv.data() + (size_t)(2 * KD_full + r * VD_loc) * D, (size_t)VD_loc * D * sizeof(uint16_t));

                    uint16_t *do_r = sh_out[r].data() + (size_t)gi * D * VD_loc;
                    for (int d = 0; d < D; d++) {
                        memcpy(do_r + (size_t)d * VD_loc,
                               full_out.data() + (size_t)d * VD_full + (size_t)(r * VD_loc),
                               (size_t)VD_loc * sizeof(uint16_t));
                    }
                }
                gi++;
            } else {
                snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.q_proj.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, full_q.size(), full_q.data())) return false;
                snprintf(lkey, sizeof(lkey), "layers.%d.self_attn.q_proj", il);
                if (lora.fuse_into_bf16(lkey, full_q.data(), 2 * QD_full, D, &rd)) {
                    fused_lora_count++; if (rd > max_lora_rel_delta) max_lora_rel_delta = rd;
                }

                snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.k_proj.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, full_k.size(), full_k.data())) return false;
                snprintf(lkey, sizeof(lkey), "layers.%d.self_attn.k_proj", il);
                if (lora.fuse_into_bf16(lkey, full_k.data(), KVD_full, D, &rd)) {
                    fused_lora_count++; if (rd > max_lora_rel_delta) max_lora_rel_delta = rd;
                }

                snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.v_proj.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, full_v.size(), full_v.data())) return false;
                snprintf(lkey, sizeof(lkey), "layers.%d.self_attn.v_proj", il);
                if (lora.fuse_into_bf16(lkey, full_v.data(), KVD_full, D, &rd)) {
                    fused_lora_count++; if (rd > max_lora_rel_delta) max_lora_rel_delta = rd;
                }

                snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.o_proj.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, full_o.size(), full_o.data())) return false;
                snprintf(lkey, sizeof(lkey), "layers.%d.self_attn.o_proj", il);
                if (lora.fuse_into_bf16(lkey, full_o.data(), D, QD_full, &rd)) {
                    fused_lora_count++; if (rd > max_lora_rel_delta) max_lora_rel_delta = rd;
                }

                for (int r = 0; r < R_ATTN; r++) {
                    memcpy(sh_q[r].data() + (size_t)qi * (2 * QD_loc) * D,
                           full_q.data() + (size_t)r * (2 * QD_loc) * D,
                           (size_t)(2 * QD_loc) * D * sizeof(uint16_t));
                    int kv_start = (HKV_full >= R_ATTN) ? (r * HKV_loc) : (r / (R_ATTN / HKV_full));
                    memcpy(sh_k[r].data() + (size_t)qi * KVD_loc * D,
                           full_k.data() + (size_t)(kv_start * AD) * D,
                           (size_t)KVD_loc * D * sizeof(uint16_t));
                    memcpy(sh_v[r].data() + (size_t)qi * KVD_loc * D,
                           full_v.data() + (size_t)(kv_start * AD) * D,
                           (size_t)KVD_loc * D * sizeof(uint16_t));
                    uint16_t *do_r = sh_o[r].data() + (size_t)qi * D * QD_loc;
                    for (int d = 0; d < D; d++) {
                        memcpy(do_r + (size_t)d * QD_loc,
                               full_o.data() + (size_t)d * QD_full + (size_t)(r * QD_loc),
                               (size_t)QD_loc * sizeof(uint16_t));
                    }
                }
                qi++;
            }
        }

        auto replace_attn_wt = [&](int idx_w, const std::vector<std::vector<uint16_t>> &sh, const int64_t *dims, int nd) -> bool {
            if (wt[idx_w].dev) { pt_replicated_destroy(&wt[idx_w]); wt[idx_w] = {0, nullptr}; }
            if (!use_tp) {
                return pt_upload_replicated(exec_devs, sh[0].data(), PJRT_Buffer_Type_BF16, dims, nd, &wt[idx_w]) == PT_OK;
            }
            std::vector<const void *> ptrs(exec_devs);
            for (size_t r = 0; r < exec_devs; r++) ptrs[r] = sh[r].data();
            return pt_upload_sharded(exec_devs, ptrs.data(), PJRT_Buffer_Type_BF16, dims, nd, &wt[idx_w]) == PT_OK;
        };
        int64_t dqkv[3] = { LG, CD_loc, D }, dout[3] = { LG, D, VD_loc };
        int64_t dq[3] = { LQ, 2 * QD_loc, D }, dkv[3] = { LQ, KVD_loc, D }, do_[3] = { LQ, D, QD_loc };
        if (!replace_attn_wt(16, sh_qkv, dqkv, 3) ||
            !replace_attn_wt(24, sh_out, dout, 3) ||
            !replace_attn_wt(25, sh_q, dq, 3) ||
            !replace_attn_wt(26, sh_k, dkv, 3) ||
            !replace_attn_wt(27, sh_v, dkv, 3) ||
            !replace_attn_wt(28, sh_o, do_, 3)) {
            fprintf(stderr, "[q4-serve] Failed uploading LoRA-fused weights: %s\n", pt_log());
            return false;
        }
        return true;
    }

    struct TpuDFlashLayerPtrs {
        const uint16_t *in_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        const uint16_t *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
        const uint16_t *ac_base = nullptr, *ac_proj = nullptr, *mc_base = nullptr, *mc_proj = nullptr;
        const uint16_t *w_gate = nullptr, *w_up = nullptr, *w_down = nullptr;
    };

    struct TpuDFlashMmap {
        uint8_t *base = nullptr;
        size_t bytes = 0;
        int32_t mask_token_id = 248077;
        int32_t is_causal = 1;
        double rope_theta = 10000000.0;
        const uint16_t *fc_w = nullptr, *hnorm_w = nullptr, *norm_w = nullptr;
        const uint16_t *sel_proj = nullptr, *pred_cb = nullptr, *succ_cb = nullptr;
        TpuDFlashLayerPtrs L[5]{};

        void close_map() {
            if (base && bytes > 0) munmap(base, bytes);
            base = nullptr; bytes = 0;
        }
        ~TpuDFlashMmap() { close_map(); }
    };

    static const char *df_find_json_key(const char *beg, const char *end, const char *key) {
        char pat[128];
        int plen = snprintf(pat, sizeof(pat), "\"%s\"", key);
        if (plen <= 0 || (size_t)plen >= sizeof(pat)) return nullptr;
        const char *p = beg;
        while (p + plen < end) {
            const char *hit = (const char *)memmem(p, (size_t)(end - p), pat, (size_t)plen);
            if (!hit) return nullptr;
            const char *q = hit + plen;
            while (q < end && isspace((unsigned char)*q)) q++;
            if (q < end && *q == ':') {
                q++;
                while (q < end && isspace((unsigned char)*q)) q++;
                return q;
            }
            p = hit + plen;
        }
        return nullptr;
    }

    static int df_json_int(const char *beg, const char *end, const char *key, int def_v) {
        const char *v = df_find_json_key(beg, end, key);
        if (!v) return def_v;
        char *ep = nullptr;
        long r = strtol(v, &ep, 10);
        return (ep && ep > v) ? (int)r : def_v;
    }

    static double df_json_num(const char *beg, const char *end, const char *key, double def_v) {
        const char *v = df_find_json_key(beg, end, key);
        if (!v) return def_v;
        char *ep = nullptr;
        double r = strtod(v, &ep);
        return (ep && ep > v) ? r : def_v;
    }

    static int df_json_bool(const char *beg, const char *end, const char *key, int def_v) {
        const char *v = df_find_json_key(beg, end, key);
        if (!v) return def_v;
        if (end - v >= 4 && memcmp(v, "true", 4) == 0) return 1;
        if (end - v >= 5 && memcmp(v, "false", 5) == 0) return 0;
        return def_v;
    }

    static const uint16_t *df_bind_bf16(const char *hdr, const char *hdr_end, const uint8_t *pay, size_t pay_sz,
                                        const char *name, int nd, const int64_t *dims) {
        const char *obj = df_find_json_key(hdr, hdr_end, name);
        if (!obj || *obj != '{') return nullptr;
        int depth = 0;
        const char *oe = obj;
        while (oe < hdr_end) {
            if (*oe == '{') depth++;
            else if (*oe == '}' && --depth == 0) { oe++; break; }
            oe++;
        }
        const char *dt = df_find_json_key(obj, oe, "dtype");
        if (!dt || oe - dt < 6 || memcmp(dt, "\"BF16\"", 6) != 0) return nullptr;
        const char *sh = df_find_json_key(obj, oe, "shape");
        if (!sh || *sh != '[') return nullptr;
        sh++;
        uint64_t numel = 1;
        for (int i = 0; i < nd; i++) {
            while (sh < oe && (isspace((unsigned char)*sh) || *sh == ',')) sh++;
            char *ep = nullptr;
            long long g = strtoll(sh, &ep, 10);
            if (!ep || ep == sh || g != (long long)dims[i]) return nullptr;
            numel *= (uint64_t)g;
            sh = ep;
        }
        while (sh < oe && isspace((unsigned char)*sh)) sh++;
        if (sh >= oe || *sh != ']') return nullptr;
        const char *doff = df_find_json_key(obj, oe, "data_offsets");
        if (!doff || *doff != '[') return nullptr;
        doff++;
        char *ep0 = nullptr, *ep1 = nullptr;
        unsigned long long o0 = strtoull(doff, &ep0, 10);
        if (!ep0 || ep0 == doff) return nullptr;
        const char *p1 = ep0;
        while (p1 < oe && (isspace((unsigned char)*p1) || *p1 == ',')) p1++;
        unsigned long long o1 = strtoull(p1, &ep1, 10);
        if (!ep1 || ep1 == p1 || o1 < o0) return nullptr;
        if ((uint64_t)(o1 - o0) != numel * 2ULL || o1 > pay_sz || (o0 & 1ULL) != 0ULL) return nullptr;
        return (const uint16_t *)(const void *)(pay + (size_t)o0);
    }

    static bool resolve_dflash_dir(const std::string &model_dir, const std::string &explicit_dir, bool no_df, std::string &out_dir) {
        out_dir.clear();
        if (no_df) return false;
        auto has_files = [](const std::string &d) -> bool {
            struct stat s1{}, s2{};
            return stat((d + "/config.json").c_str(), &s1) == 0 && s1.st_size > 16 &&
                   stat((d + "/model.safetensors").c_str(), &s2) == 0 && s2.st_size > 1024;
        };
        if (!explicit_dir.empty()) {
            std::string d = explicit_dir;
            if (d.size() > 12 && d.substr(d.size() - 12) == ".safetensors") {
                size_t sl = d.find_last_of('/');
                if (sl != std::string::npos) d = d.substr(0, sl);
            }
            while (d.size() > 1 && d.back() == '/') d.pop_back();
            if (has_files(d)) { out_dir = d; return true; }
            return false;
        }
        std::string md = model_dir;
        while (md.size() > 1 && md.back() == '/') md.pop_back();
        if (has_files(md + "/dflash2")) { out_dir = md + "/dflash2"; return true; }
        size_t sl = md.find_last_of('/');
        if (sl != std::string::npos && sl > 0) {
            std::string parent_df = md.substr(0, sl) + "/dflash2";
            if (has_files(parent_df)) { out_dir = parent_df; return true; }
        }
        return false;
    }

    static bool open_dflash_mmap(const std::string &dir, int trunk_layers, int vocab_sz, TpuDFlashMmap &out, std::string &err) {
        std::string cfg_p = dir + "/config.json";
        FILE *fc = fopen(cfg_p.c_str(), "rb");
        if (!fc) { err = "cannot open " + cfg_p; return false; }
        fseek(fc, 0, SEEK_END);
        long clen = ftell(fc);
        rewind(fc);
        if (clen <= 0 || clen > (1 << 20)) { fclose(fc); err = "bad config.json size"; return false; }
        std::string cbuf((size_t)clen, '\0');
        if (fread(&cbuf[0], 1, (size_t)clen, fc) != (size_t)clen) { fclose(fc); err = "read config.json failed"; return false; }
        fclose(fc);
        const char *cb = cbuf.data(), *ce = cb + cbuf.size();

        coax_t_Q4DFlashConfig ccfg = q4_dflash_config_35b_a3b();
        ccfg.hidden_size       = df_json_int(cb, ce, "hidden_size", 2048);
        ccfg.num_layers        = df_json_int(cb, ce, "num_hidden_layers", 5);
        ccfg.intermediate_size = df_json_int(cb, ce, "intermediate_size", 6144);
        ccfg.num_q_heads       = df_json_int(cb, ce, "num_attention_heads", 16);
        ccfg.num_kv_heads      = df_json_int(cb, ce, "num_key_value_heads", 2);
        ccfg.head_dim          = df_json_int(cb, ce, "head_dim", 128);
        ccfg.sliding_window    = df_json_int(cb, ce, "sliding_window", 2048);
        ccfg.ring_capacity     = 2048;
        ccfg.block_size        = df_json_int(cb, ce, "block_size", 8);
        ccfg.mask_token_id     = df_json_int(cb, ce, "mask_token_id", 248077);
        ccfg.conv_kernel_size  = df_json_int(cb, ce, "conv_kernel_size", 2);
        ccfg.conv_group_size   = df_json_int(cb, ce, "conv_group_size", 16);
        ccfg.selector_rank     = df_json_int(cb, ce, "selector_rank", df_json_int(cb, ce, "candidate_selector_rank", 256));
        ccfg.selector_top_k    = df_json_int(cb, ce, "selector_top_k", df_json_int(cb, ce, "candidate_selector_top_k", 16));
        ccfg.rms_norm_eps      = (float)df_json_num(cb, ce, "rms_norm_eps", 1e-6);
        ccfg.rope_theta        = df_json_num(cb, ce, "rope_theta", 10000000.0);
        ccfg.rope_neox_style   = df_json_bool(cb, ce, "rope_is_neox_style", 1) != 0;
        ccfg.is_causal         = df_json_bool(cb, ce, "is_causal", 1) != 0;
        const char *tl = df_find_json_key(cb, ce, "target_layer_ids");
        if (tl && *tl == '[') {
            tl++;
            for (int i = 0; i < 5; i++) {
                while (tl < ce && (isspace((unsigned char)*tl) || *tl == ',')) tl++;
                char *ep = nullptr;
                long v = strtol(tl, &ep, 10);
                if (ep && ep > tl) { ccfg.target_layer_ids.e[i] = (int32_t)v; tl = ep; }
            }
        }
        coax_t_Q4DFlashStatus st = q4_dflash_admit_config(ccfg, trunk_layers, vocab_sz);
        if (st != COAX_Q4DFlashStatus_ok) {
            err = "q4_dflash_admit_config rejected checkpoint (status=" + std::to_string((int)st) + ")";
            return false;
        }
        out.mask_token_id = (int32_t)ccfg.mask_token_id;
        out.is_causal = ccfg.is_causal ? 1 : 0;
        out.rope_theta = ccfg.rope_theta;

        std::string st_p = dir + "/model.safetensors";
        int fd = ::open(st_p.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open " + st_p; return false; }
        struct stat sb{};
        if (fstat(fd, &sb) != 0 || sb.st_size < 16) { ::close(fd); err = "bad safetensors stat"; return false; }
        void *mp = mmap(nullptr, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (mp == MAP_FAILED) { err = "mmap failed on " + st_p; return false; }
        out.base = (uint8_t *)mp;
        out.bytes = (size_t)sb.st_size;

        uint64_t hlen = 0;
        for (int b = 0; b < 8; b++) hlen |= ((uint64_t)out.base[b]) << (b * 8);
        if (hlen == 0 || hlen > (16ULL << 20) || 8ULL + hlen > (uint64_t)out.bytes) {
            out.close_map(); err = "corrupt safetensors header"; return false;
        }
        const char *hdr = (const char *)(out.base + 8), *he = hdr + (size_t)hlen;
        const uint8_t *pay = out.base + 8 + (size_t)hlen;
        size_t psz = out.bytes - 8 - (size_t)hlen;

        const int64_t d_fc[2] = {2048, 10240}, d_h1[1] = {2048}, d_hd[1] = {128};
        const int64_t d_qq[2] = {2048, 2048}, d_kv[2] = {256, 2048}, d_bk[3] = {2, 2, 2048};
        const int64_t d_cp[2] = {512, 2048}, d_gu[2] = {6144, 2048}, d_dn[2] = {2048, 6144};
        const int64_t d_sp[2] = {256, 2048}, d_cb[2] = {(int64_t)vocab_sz, 256};

        out.fc_w     = df_bind_bf16(hdr, he, pay, psz, "fc.weight", 2, d_fc);
        out.hnorm_w  = df_bind_bf16(hdr, he, pay, psz, "hidden_norm.weight", 1, d_h1);
        out.norm_w   = df_bind_bf16(hdr, he, pay, psz, "norm.weight", 1, d_h1);
        out.sel_proj = df_bind_bf16(hdr, he, pay, psz, "candidate_selector.hidden_projection.weight", 2, d_sp);
        out.pred_cb  = df_bind_bf16(hdr, he, pay, psz, "candidate_selector.predecessor_codebook", 2, d_cb);
        out.succ_cb  = df_bind_bf16(hdr, he, pay, psz, "candidate_selector.successor_codebook", 2, d_cb);
        if (!out.fc_w || !out.hnorm_w || !out.norm_w || !out.sel_proj || !out.pred_cb || !out.succ_cb) {
            out.close_map(); err = "missing root/selector BF16 tensor in DFlash2 safetensors"; return false;
        }
        char nm[128];
        for (int l = 0; l < 5; l++) {
            auto &ly = out.L[l];
            snprintf(nm, sizeof(nm), "layers.%d.input_layernorm.weight", l); ly.in_norm = df_bind_bf16(hdr, he, pay, psz, nm, 1, d_h1);
            snprintf(nm, sizeof(nm), "layers.%d.post_attention_layernorm.weight", l); ly.post_norm = df_bind_bf16(hdr, he, pay, psz, nm, 1, d_h1);
            snprintf(nm, sizeof(nm), "layers.%d.self_attn.q_norm.weight", l); ly.q_norm = df_bind_bf16(hdr, he, pay, psz, nm, 1, d_hd);
            snprintf(nm, sizeof(nm), "layers.%d.self_attn.k_norm.weight", l); ly.k_norm = df_bind_bf16(hdr, he, pay, psz, nm, 1, d_hd);
            snprintf(nm, sizeof(nm), "layers.%d.self_attn.q_proj.weight", l); ly.wq = df_bind_bf16(hdr, he, pay, psz, nm, 2, d_qq);
            snprintf(nm, sizeof(nm), "layers.%d.self_attn.k_proj.weight", l); ly.wk = df_bind_bf16(hdr, he, pay, psz, nm, 2, d_kv);
            snprintf(nm, sizeof(nm), "layers.%d.self_attn.v_proj.weight", l); ly.wv = df_bind_bf16(hdr, he, pay, psz, nm, 2, d_kv);
            snprintf(nm, sizeof(nm), "layers.%d.self_attn.o_proj.weight", l); ly.wo = df_bind_bf16(hdr, he, pay, psz, nm, 2, d_qq);
            snprintf(nm, sizeof(nm), "layers.%d.attention_conv.base_kernel", l); ly.ac_base = df_bind_bf16(hdr, he, pay, psz, nm, 3, d_bk);
            snprintf(nm, sizeof(nm), "layers.%d.attention_conv.kernel_projection.weight", l); ly.ac_proj = df_bind_bf16(hdr, he, pay, psz, nm, 2, d_cp);
            snprintf(nm, sizeof(nm), "layers.%d.mlp_conv.base_kernel", l); ly.mc_base = df_bind_bf16(hdr, he, pay, psz, nm, 3, d_bk);
            snprintf(nm, sizeof(nm), "layers.%d.mlp_conv.kernel_projection.weight", l); ly.mc_proj = df_bind_bf16(hdr, he, pay, psz, nm, 2, d_cp);
            snprintf(nm, sizeof(nm), "layers.%d.mlp.gate_proj.weight", l); ly.w_gate = df_bind_bf16(hdr, he, pay, psz, nm, 2, d_gu);
            snprintf(nm, sizeof(nm), "layers.%d.mlp.up_proj.weight", l); ly.w_up = df_bind_bf16(hdr, he, pay, psz, nm, 2, d_gu);
            snprintf(nm, sizeof(nm), "layers.%d.mlp.down_proj.weight", l); ly.w_down = df_bind_bf16(hdr, he, pay, psz, nm, 2, d_dn);
            if (!ly.in_norm || !ly.post_norm || !ly.q_norm || !ly.k_norm || !ly.wq || !ly.wk || !ly.wv || !ly.wo ||
                !ly.ac_base || !ly.ac_proj || !ly.mc_base || !ly.mc_proj || !ly.w_gate || !ly.w_up || !ly.w_down) {
                out.close_map(); err = "missing layer tensor in DFlash2 safetensors"; return false;
            }
        }
        return true;
    }

    bool upload_dflash_weights_and_ring(const TpuDFlashMmap &df) {
        const int R = (int)exec_devs;
        const int V = (int)idx.cfg.n_vocab;
        const int D = 2048, L = 5, RING = 2048, HD = 128;
        const int FC_LOC = 10240 / R;
        const int QD = 2048 / R;
        const int HKV = (R >= 2) ? 1 : 2;
        const int KVD = HKV * HD;
        const int IL = 6144 / R;
        const int RL = 256 / R;

        df_mask_tok = df.mask_token_id;
        df_is_causal = df.is_causal;

        /* 1. Allocated donated 2048-slot SWA KV ring: df_k_ring, df_v_ring, df_ring_pos (-1 init) */
        int64_t d_kr[5] = { spec_slots, L, RING, HKV, HD };
        int64_t d_rp[2] = { spec_slots, RING };
        std::vector<uint16_t> z_kr((size_t)spec_slots * L * RING * HKV * HD, 0);
        std::vector<int32_t> z_rp((size_t)spec_slots * RING, -1);
        if (!upload_replicated_parallel(z_kr.data(), PJRT_Buffer_Type_BF16, d_kr, 5, &df_k_ring) ||
            !upload_replicated_parallel(z_kr.data(), PJRT_Buffer_Type_BF16, d_kr, 5, &df_v_ring) ||
            !upload_replicated_parallel(z_rp.data(), PJRT_Buffer_Type_S32, d_rp, 2, &df_ring_pos)) {
            return false;
        }

        /* 2. Replicated norm & conv weights + Dekker RoPE inv_freq */
        std::vector<float> hnorm(D), norm_f(D), in_n(L * D), post_n(L * D), qn(L * HD), kn(L * HD), inv_hi(64), inv_lo(64);
        for (int d = 0; d < D; d++) {
            hnorm[d] = q4_bf16_to_f32(df.hnorm_w[d]);
            norm_f[d] = q4_bf16_to_f32(df.norm_w[d]);
        }
        for (int p = 0; p < 64; p++) {
            double inv_d = pow(df.rope_theta, -2.0 * (double)p / 128.0);
            float hi = (float)inv_d;
            inv_hi[p] = hi;
            inv_lo[p] = (float)(inv_d - (double)hi);
        }
        std::vector<uint16_t> ac_b((size_t)L * 4 * D), ac_p((size_t)L * 512 * D), mc_b((size_t)L * 4 * D), mc_p((size_t)L * 512 * D);
        for (int l = 0; l < L; l++) {
            for (int d = 0; d < D; d++) {
                in_n[(size_t)l * D + d] = q4_bf16_to_f32(df.L[l].in_norm[d]);
                post_n[(size_t)l * D + d] = q4_bf16_to_f32(df.L[l].post_norm[d]);
            }
            for (int h = 0; h < HD; h++) {
                qn[(size_t)l * HD + h] = q4_bf16_to_f32(df.L[l].q_norm[h]);
                kn[(size_t)l * HD + h] = q4_bf16_to_f32(df.L[l].k_norm[h]);
            }
            memcpy(ac_b.data() + (size_t)l * 4 * D, df.L[l].ac_base, (size_t)4 * D * sizeof(uint16_t));
            memcpy(ac_p.data() + (size_t)l * 512 * D, df.L[l].ac_proj, (size_t)512 * D * sizeof(uint16_t));
            memcpy(mc_b.data() + (size_t)l * 4 * D, df.L[l].mc_base, (size_t)4 * D * sizeof(uint16_t));
            memcpy(mc_p.data() + (size_t)l * 512 * D, df.L[l].mc_proj, (size_t)512 * D * sizeof(uint16_t));
        }
        int64_t d1_d[1] = {D}, d1_64[1] = {64}, d2_ld[2] = {L, D}, d2_lh[2] = {L, HD};
        int64_t d3_cb[3] = {L, 4, D}, d3_cp[3] = {L, 512, D};
        if (!upload_replicated_parallel(hnorm.data(), PJRT_Buffer_Type_F32, d1_d, 1, &df_wt[DF_W_HNORM]) ||
            !upload_replicated_parallel(norm_f.data(), PJRT_Buffer_Type_F32, d1_d, 1, &df_wt[DF_W_NORM]) ||
            !upload_replicated_parallel(in_n.data(), PJRT_Buffer_Type_F32, d2_ld, 2, &df_wt[DF_W_IN_NORM]) ||
            !upload_replicated_parallel(post_n.data(), PJRT_Buffer_Type_F32, d2_ld, 2, &df_wt[DF_W_POST_NORM]) ||
            !upload_replicated_parallel(qn.data(), PJRT_Buffer_Type_F32, d2_lh, 2, &df_wt[DF_W_QNORM]) ||
            !upload_replicated_parallel(kn.data(), PJRT_Buffer_Type_F32, d2_lh, 2, &df_wt[DF_W_KNORM]) ||
            !upload_replicated_parallel(inv_hi.data(), PJRT_Buffer_Type_F32, d1_64, 1, &df_wt[DF_W_INV_HI]) ||
            !upload_replicated_parallel(inv_lo.data(), PJRT_Buffer_Type_F32, d1_64, 1, &df_wt[DF_W_INV_LO]) ||
            !upload_replicated_parallel(ac_b.data(), PJRT_Buffer_Type_BF16, d3_cb, 3, &df_wt[DF_W_AC_BASE]) ||
            !upload_replicated_parallel(ac_p.data(), PJRT_Buffer_Type_BF16, d3_cp, 3, &df_wt[DF_W_AC_PROJ]) ||
            !upload_replicated_parallel(mc_b.data(), PJRT_Buffer_Type_BF16, d3_cb, 3, &df_wt[DF_W_MC_BASE]) ||
            !upload_replicated_parallel(mc_p.data(), PJRT_Buffer_Type_BF16, d3_cp, 3, &df_wt[DF_W_MC_PROJ])) {
            return false;
        }

        /* 3. TP-sharded fc_loc, Q/K/V/O, gate_up/down, and rank-256 selector proj + codebooks */
        std::vector<std::vector<uint16_t>> sh_fc(R), sh_q(R), sh_k(R), sh_v(R), sh_o(R), sh_gu(R), sh_dn(R), sh_sp(R), sh_pr(R), sh_su(R);
        #pragma omp parallel for schedule(static) if(R > 1)
        for (int r = 0; r < R; r++) {
            sh_fc[r].resize((size_t)D * FC_LOC);
            for (int d = 0; d < D; d++) {
                memcpy(sh_fc[r].data() + (size_t)d * FC_LOC, df.fc_w + (size_t)d * 10240 + (size_t)r * FC_LOC, (size_t)FC_LOC * sizeof(uint16_t));
            }
            sh_q[r].resize((size_t)L * QD * D);
            sh_k[r].resize((size_t)L * KVD * D);
            sh_v[r].resize((size_t)L * KVD * D);
            sh_o[r].resize((size_t)L * D * QD);
            sh_gu[r].resize((size_t)L * (2 * IL) * D);
            sh_dn[r].resize((size_t)L * D * IL);
            int kv_h = (R >= 2) ? (r / (R / 2)) : 0;
            for (int l = 0; l < L; l++) {
                memcpy(sh_q[r].data() + (size_t)l * QD * D, df.L[l].wq + (size_t)r * QD * D, (size_t)QD * D * sizeof(uint16_t));
                memcpy(sh_k[r].data() + (size_t)l * KVD * D, df.L[l].wk + (size_t)kv_h * KVD * D, (size_t)KVD * D * sizeof(uint16_t));
                memcpy(sh_v[r].data() + (size_t)l * KVD * D, df.L[l].wv + (size_t)kv_h * KVD * D, (size_t)KVD * D * sizeof(uint16_t));
                for (int d = 0; d < D; d++) {
                    memcpy(sh_o[r].data() + ((size_t)l * D + d) * QD, df.L[l].wo + (size_t)d * 2048 + (size_t)r * QD, (size_t)QD * sizeof(uint16_t));
                    memcpy(sh_dn[r].data() + ((size_t)l * D + d) * IL, df.L[l].w_down + (size_t)d * 6144 + (size_t)r * IL, (size_t)IL * sizeof(uint16_t));
                }
                uint16_t *gu_dst = sh_gu[r].data() + (size_t)l * (2 * IL) * D;
                memcpy(gu_dst, df.L[l].w_gate + (size_t)r * IL * D, (size_t)IL * D * sizeof(uint16_t));
                memcpy(gu_dst + (size_t)IL * D, df.L[l].w_up + (size_t)r * IL * D, (size_t)IL * D * sizeof(uint16_t));
            }
            sh_sp[r].resize((size_t)RL * D);
            memcpy(sh_sp[r].data(), df.sel_proj + (size_t)r * RL * D, (size_t)RL * D * sizeof(uint16_t));
            sh_pr[r].resize((size_t)V * RL);
            sh_su[r].resize((size_t)V * RL);
            for (int v = 0; v < V; v++) {
                memcpy(sh_pr[r].data() + (size_t)v * RL, df.pred_cb + (size_t)v * 256 + (size_t)r * RL, (size_t)RL * sizeof(uint16_t));
                memcpy(sh_su[r].data() + (size_t)v * RL, df.succ_cb + (size_t)v * 256 + (size_t)r * RL, (size_t)RL * sizeof(uint16_t));
            }
        }
        auto up_sh = [&](int wi, const std::vector<std::vector<uint16_t>> &sh, const int64_t *dims, size_t nd) -> bool {
            std::vector<const void *> ptrs(R);
            for (int r = 0; r < R; r++) ptrs[r] = sh[r].data();
            return upload_sharded_parallel(ptrs.data(), PJRT_Buffer_Type_BF16, dims, nd, &df_wt[wi]);
        };
        int64_t d_fc[2] = {D, FC_LOC}, d_q[3] = {L, QD, D}, d_kv[3] = {L, KVD, D}, d_o[3] = {L, D, QD};
        int64_t d_gu[3] = {L, 2 * IL, D}, d_dn[3] = {L, D, IL}, d_sp[2] = {RL, D}, d_cb[2] = {V, RL};
        return up_sh(DF_W_FC_LOC, sh_fc, d_fc, 2) &&
               up_sh(DF_W_WQ, sh_q, d_q, 3) && up_sh(DF_W_WK, sh_k, d_kv, 3) &&
               up_sh(DF_W_WV, sh_v, d_kv, 3) && up_sh(DF_W_WO, sh_o, d_o, 3) &&
               up_sh(DF_W_WGU, sh_gu, d_gu, 3) && up_sh(DF_W_WDN, sh_dn, d_dn, 3) &&
               up_sh(DF_W_SEL_PROJ, sh_sp, d_sp, 2) &&
               up_sh(DF_W_PRED_CB, sh_pr, d_cb, 2) && up_sh(DF_W_SUCC_CB, sh_su, d_cb, 2);
    }

    bool init(const ServeCliConfig &c) {
        cli = c;
        init_e4m3_table();
        if (cli.weight_quant == "nvfp4" || cli.weight_quant == "bf16") cli.moe_int8 = false;
        else if (!cli.moe_int8 && cli.weight_quant == "moe-int8") cli.weight_quant = "bf16";
        double t0 = now_sec();
        char ebuf[512] = {0};

        /* 1. Open safetensors index + zero-HBM Host-RAM 128-shard PLE + Tokenizer */
        PtQwen4Config mcfg{};
        pt_qwen4_35b_a3b_config(&mcfg, false);
        if (pt_qwen4_index_open(cli.model_dir.c_str(), &mcfg, false, &idx, ebuf, sizeof(ebuf)) != PT_OK) {
            fprintf(stderr, "[q4-serve] index_open failed: %s\n", ebuf);
            return false;
        }
        if (pt_qwen4_ple_bind_host(&idx, &ple_host, ebuf, sizeof(ebuf)) != PT_OK) {
            fprintf(stderr, "[q4-serve] ple_bind_host failed: %s\n", ebuf);
            return false;
        }
        if (cli.weight_quant == "nvfp4") {
            nvfp4_calibrated = false;
            nvfp4_modelopt_loaded = false;
            ple_fp8_scale = 0.0f;
            if (!cli.nvfp4_model_dir.empty()) {
                std::string merr;
                double tm0 = now_sec();
                if (!modelopt_nvfp4.load(cli.nvfp4_model_dir, 40, (int)mcfg.n_expert, (int)mcfg.n_embd, (int)mcfg.n_ff_exp, merr)) {
                    fprintf(stderr, "[q4-serve] Failed loading --nvfp4-model-dir (%s): %s\n", cli.nvfp4_model_dir.c_str(), merr.c_str());
                    return false;
                }
                nvfp4_modelopt_loaded = true;
                nvfp4_calibrated = true;
                if (modelopt_nvfp4.ple_fp8_scale > 0.0f) ple_fp8_scale = modelopt_nvfp4.ple_fp8_scale;
                fprintf(stderr, "[q4-serve] Indexed exact ModelOpt NVFP4 shards from %s (%zu shards, ple_fp8_scale=%.10f) in %.2fs\n",
                        cli.nvfp4_model_dir.c_str(), modelopt_nvfp4.shards.size(), (double)ple_fp8_scale, now_sec() - tm0);
            }
            std::string sc_path = nvfp4_modelopt_loaded ? std::string() : cli.nvfp4_scales_path;
            if (!nvfp4_modelopt_loaded && sc_path.empty() && !cli.cache_dir.empty()) {
                std::string cand = cli.cache_dir + "/nvfp4_stem_scales.bin";
                if (access(cand.c_str(), R_OK) == 0) sc_path = cand;
            }
            if (!nvfp4_modelopt_loaded && sc_path.empty() && access("/mnt/q4/data/nvfp4_stem_scales.bin", R_OK) == 0) {
                sc_path = "/mnt/q4/data/nvfp4_stem_scales.bin";
            }
            if (!sc_path.empty()) {
                if (!nvfp4_scales.load(sc_path) ||
                    !nvfp4_scales.valid_for(40, (int)mcfg.n_expert, (int)mcfg.n_embd, (int)mcfg.n_ff_exp)) {
                    if (!cli.nvfp4_scales_path.empty()) {
                        fprintf(stderr, "[q4-serve] Invalid or unreadable --nvfp4-scales file: %s\n", sc_path.c_str());
                        return false;
                    }
                } else {
                    nvfp4_calibrated = true;
                    if (nvfp4_scales.ple_fp8_scale > 0.0f) ple_fp8_scale = nvfp4_scales.ple_fp8_scale;
                    fprintf(stderr, "[q4-serve] Loaded clean-room STEM NVFP4 scales %s (ver=%u, gptq=%s, seqs=%lld, toks=%lld, ple_fp8_scale=%.10f, corpus_sha256=%.16s...)\n",
                            sc_path.c_str(), (unsigned)nvfp4_scales.version, nvfp4_scales.has_gptq() ? "true" : "false",
                            (long long)nvfp4_scales.n_seqs, (long long)nvfp4_scales.n_tokens,
                            (double)ple_fp8_scale, nvfp4_scales.corpus_sha256);
                }
            }
            if (!(ple_fp8_scale > 0.0f)) {
                std::string ps_cache = cli.cache_dir.empty() ? "" : (cli.cache_dir + "/ple_fp8_scale_v1.bin");
                if (!ps_cache.empty()) {
                    FILE *pf = fopen(ps_cache.c_str(), "rb");
                    if (pf) {
                        uint64_t mg = 0; float sv = 0.0f;
                        if (fread(&mg, 8, 1, pf) == 1 && mg == 0x5134504C45465038ULL &&
                            fread(&sv, 4, 1, pf) == 1 && std::isfinite(sv) && sv > 0.0f) {
                            ple_fp8_scale = sv;
                        }
                        fclose(pf);
                    }
                }
                if (!(ple_fp8_scale > 0.0f)) {
                    double ts0 = now_sec();
                    float ple_amax = 0.0f;
                    const int64_t n_sh = ple_host.ple_shards;
                    const size_t elems_per_sh = (size_t)ple_host.rows_per_shard * (size_t)ple_host.head_dim;
                    #pragma omp parallel for reduction(max:ple_amax) schedule(static)
                    for (int64_t s = 0; s < n_sh; s++) {
                        const uint8_t *p = ple_host.shard_ptrs[s];
                        PtQwen4StDtype dt = ple_host.shard_dtypes[s];
                        float loc_max = 0.0f;
                        if (p && dt == PT_Q4_ST_BF16) {
                            const uint16_t *u16 = (const uint16_t *)p;
                            uint16_t max_u = 0;
                            for (size_t i = 0; i < elems_per_sh; i++) {
                                uint16_t mag = (uint16_t)(u16[i] & 0x7FFFu);
                                if (mag < 0x7F80u && mag > max_u) max_u = mag;
                            }
                            loc_max = q4_bf16_to_f32(max_u);
                        }
                        if (loc_max > ple_amax) ple_amax = loc_max;
                    }
                    ple_fp8_scale = (ple_amax > 0.0f) ? (ple_amax / 448.0f) : 1.0f;
                    if (!ps_cache.empty() && ple_amax > 0.0f) {
                        FILE *pf = fopen(ps_cache.c_str(), "wb");
                        if (pf) {
                            uint64_t mg = 0x5134504C45465038ULL;
                            fwrite(&mg, 8, 1, pf);
                            fwrite(&ple_fp8_scale, 4, 1, pf);
                            fclose(pf);
                        }
                    }
                    fprintf(stderr, "[q4-serve] Scanned 128-shard PLE amax=%.6f -> ModelOpt ple_fp8_scale=%.10f in %.2fs\n",
                            ple_amax, ple_fp8_scale, now_sec() - ts0);
                } else {
                    fprintf(stderr, "[q4-serve] Loaded cached ModelOpt ple_fp8_scale=%.10f\n", ple_fp8_scale);
                }
            }
        }
        std::string tpath = cli.tokenizer_path.empty() ? (cli.model_dir + "/tiktoken.model") : cli.tokenizer_path;
        if (qwen4_tokenizer_load_tiktoken(&tok, tpath.c_str(), ebuf, sizeof(ebuf)) != QWEN4_OK) {
            fprintf(stderr, "[q4-serve] tokenizer load failed (%s): %s\n", tpath.c_str(), ebuf);
            return false;
        }
        {
            const char *tclose = "\n</think>\n\n";
            int32_t tc_buf[16] = {0};
            size_t tc_n = 0;
            if (qwen4_tokenize_segment(&tok, tclose, strlen(tclose), 1, tc_buf, 16, &tc_n) == QWEN4_OK && tc_n > 0) {
                think_close_seq.assign(tc_buf, tc_buf + tc_n);
            } else {
                think_close_seq = { 198, QWEN4_TOK_THINK_CLOSE, 198 };
            }
            /* Keep graceful \n</think>\n\n by default, or official Qwen ThinkingBudgetProcessor wrap-up cue when --think-budget-wrapup */
            think_budget_close_seq = think_close_seq;
            if (cli.think_budget_wrapup) {
                const char *twrap = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n";
                int32_t tw_buf[64] = {0};
                size_t tw_n = 0;
                if (qwen4_tokenize_segment(&tok, twrap, strlen(twrap), 1, tw_buf, 60, &tw_n) == QWEN4_OK && tw_n > 0) {
                    think_budget_close_seq.assign(tw_buf, tw_buf + tw_n);
                }
            }
        }
        fprintf(stderr, "[q4-serve] Loaded index (%zu shards, %zu tensors, PLE=%.2f GiB host RAM / 0 B HBM) & 248K tokenizer (think_close_seq=%zu toks) in %.2fs\n",
                idx.num_shards, idx.num_tensors, (double)ple_host.host_mmap_bytes / 1073741824.0, think_close_seq.size(), now_sec() - t0);

        /* 2. Optional PEFT LoRA bundle */
        if (!cli.lora_path.empty()) {
            std::string lerr;
            if (!lora.load(cli.lora_path, cli.lora_scale, lerr)) {
                fprintf(stderr, "[q4-serve] LoRA load failed: %s\n", lerr.c_str());
                return false;
            }
            fprintf(stderr, "[q4-serve] Loaded PEFT LoRA %s (%zu pairs, r=%d, alpha=%.2f, scale=%.6f)\n",
                    lora.path.c_str(), lora.pairs.size(), lora.r, lora.alpha, lora.scale);
        }

        /* 3. Open PJRT libtpu.so & run #authority RC-08 weight-quant + WY prefill admission */
        if (pt_open(&dinfo) != PT_OK) {
            fprintf(stderr, "[q4-serve] pt_open failed: %s\n", pt_log());
            return false;
        }
        exec_devs = (dinfo.num_addressable_devices > 0) ? (size_t)dinfo.num_addressable_devices : 1u;
        up_pool.start((int)exec_devs);
        accel_gen = detect_tpu_accel_gen(dinfo.device_kind);
        quant_enum = parse_weight_quant_enum(cli.weight_quant);
        if (!tpu_q4_weight_quant_admit(quant_enum, accel_gen, (int64_t)exec_devs, 2048, 1024, 128)) {
            fprintf(stderr, "[q4-serve] #authority tpu_q4_weight_quant_admit rejected --weight-quant=%s on %s (%zu devices)\n",
                    cli.weight_quant.c_str(), dinfo.device_kind, exec_devs);
            return false;
        }
        if (cli.long_prefill_chunk < 0) {
            cli.long_prefill_chunk = (int)tpu_q4_default_long_prefill_chunk(accel_gen, cli.max_ctx);
        }
        fprintf(stderr, "[q4-serve] Opened PJRT TPU: %zu devices (%s, accel_gen=%d), HBM limit=%.2f GiB/chip, weight_quant=%s, long_prefill_chunk=%d\n",
                exec_devs, dinfo.device_kind, (int)accel_gen, (double)dinfo.hbm_allocatable_bytes / 1073741824.0,
                cli.weight_quant.c_str(), cli.long_prefill_chunk);

        cfg = tpu_q4_serve_default_cfg();
        cfg.max_slots = cli.max_slots;
        cfg.prefill_chunk = cli.prefill_chunk;
        cfg.max_ctx = cli.max_ctx;
        cfg.num_replicas = (int64_t)exec_devs;
        cfg.batch_size = 1;
        cfg.donate_state = true;
        if (quant_enum == COAX_TpuWeightQuant_moe_int4) {
            cli.moe_int8 = false;
            cfg.moe_int8 = false;
            cfg.moe_quant = 2;
            cfg.moe_group_size = 128;
            cli.weight_quant = "moe-int4";
        } else if (quant_enum == COAX_TpuWeightQuant_fp8) {
            cli.moe_int8 = false;
            cfg.moe_int8 = false;
            cfg.moe_quant = 3;
            cfg.moe_group_size = 128;
            cli.weight_quant = "fp8";
        } else if (quant_enum == COAX_TpuWeightQuant_moe_int8) {
            cli.moe_int8 = true;
            cfg.moe_int8 = true;
            cfg.moe_quant = 1;
            cfg.moe_group_size = 128;
            cli.weight_quant = "moe-int8";
        } else {
            cli.moe_int8 = false;
            cfg.moe_int8 = false;
            cfg.moe_quant = 0;
            cfg.moe_group_size = 128;
        }
        cfg.enable_wy_prefill = true;
        cfg.moe_dense_min_n = cli.moe_dense_min_n;
        cfg.tp_attn = cli.tp_attn && (exec_devs > 1);
        cfg.kv_tile = (cli.kv_tile > 0 && cli.max_ctx > cli.kv_tile && (cli.max_ctx % cli.kv_tile == 0)) ? cli.kv_tile : 0;
        cfg.lora_bank_k = cli.lora_bank_k;
        if (cfg.lora_bank_k > 0) {
            if (cli.lora_bank_rank > 0) cfg.lora_rank = cli.lora_bank_rank;
            else cfg.lora_rank = lora.pairs.empty() ? 32 : 64;
        } else {
            cfg.lora_rank = 32;
        }
        num_wt = (cfg.moe_int8 || cfg.moe_quant > 0) ? 44 : 42;
        if (!tpu_q4_serve_cfg_valid(cfg)) {
            fprintf(stderr, "[q4-serve] Invalid ServeCfg (slots=%d, pf=%d, ctx=%d, devs=%zu, quant=%lld, tp=%d, kvt=%lld, lbk=%lld, lbr=%lld)\n",
                    cli.max_slots, cli.prefill_chunk, cli.max_ctx, exec_devs,
                    (long long)cfg.moe_quant, (int)cfg.tp_attn, (long long)cfg.kv_tile,
                    (long long)cfg.lora_bank_k, (long long)cfg.lora_rank);
            return false;
        }
        fprintf(stderr, "[q4-serve] Graph config: max_slots=%lld prefill=%d/%d/%d(WY=%d) max_ctx=%lld moe_quant=%lld(%s) dense_min_n=%lld tp_attn=%d kv_tile=%lld lora_bank=%lldx%lld\n",
                (long long)cfg.max_slots, cli.short_prefill_chunk, (int)cfg.prefill_chunk, cli.long_prefill_chunk,
                (int)cfg.enable_wy_prefill, (long long)cfg.max_ctx, (long long)cfg.moe_quant, cli.weight_quant.c_str(),
                (long long)cfg.moe_dense_min_n, (int)cfg.tp_attn, (long long)cfg.kv_tile,
                (long long)cfg.lora_bank_k, (long long)cfg.lora_rank);

        /* 4. Auto-detect HF RMSNorm 1+w convention */
        const char *pfx = idx.cfg.vlm_hf_prefix ? "model.language_model." : "model.";
        {
            const int HD = (int)(cfg.hc_count * cfg.n_embd);
            std::vector<float> probe_hc((size_t)HD);
            char nbuf[256];
            snprintf(nbuf, sizeof(nbuf), "%slayers.0.attn_hyper_connection.hc_norm.weight", pfx);
            load_tensor_f32_into(idx, nbuf, (size_t)HD, probe_hc.data(), 0.0f);
            double s = 0.0;
            for (float v : probe_hc) s += v;
            double m = s / (double)probe_hc.size();
            if (cli.norm_add_one == 1) norm_bias = 1.0f;
            else if (cli.norm_add_one == 0) norm_bias = 0.0f;
            else norm_bias = (m < 0.35) ? 1.0f : 0.0f;
            fprintf(stderr, "[q4-serve] HF hc_norm mean=%.4f -> using RMSNorm add_bias=%.1f\n", m, norm_bias);
        }

        /* 4b. Detect RC-08 DFlash2 (B=8, K=7) & IE-19 blk.40 MTP availability */
        spec_slots = 0;
        has_mtp = false;
        has_dflash = false;
        spec_stride = 4;
        mtp_pfx.clear();
        TpuDFlashMmap df_mmap;
        if (cli.spec_mode != "off" && cli.spec_max_slots > 0) {
            spec_slots = std::min(4, std::min(cli.spec_max_slots, (int)cfg.max_slots));
            if ((cli.spec_mode == "auto" || cli.spec_mode == "dflash2") && (exec_devs == 8 || exec_devs == 1)) {
                if (resolve_dflash_dir(cli.model_dir, cli.dflash_dir, cli.no_dflash, dflash_resolved_dir)) {
                    std::string df_err;
                    if (!open_dflash_mmap(dflash_resolved_dir, (int)cfg.n_layer, (int)idx.cfg.n_vocab, df_mmap, df_err)) {
                        fprintf(stderr, "[q4-serve] DFlash2 open failed (%s): %s\n", dflash_resolved_dir.c_str(), df_err.c_str());
                        if (cli.spec_mode == "dflash2") return false;
                    } else {
                        has_dflash = true;
                        spec_stride = 8;
                        cfg.emit_dflash_taps = true;
                    }
                } else if (cli.spec_mode == "dflash2") {
                    fprintf(stderr, "[q4-serve] --spec-mode dflash2 requested, but DFlash2 checkpoint not found (use --dflash-dir)\n");
                    return false;
                }
            }
            if (cli.spec_mode == "auto" || cli.spec_mode == "mtp" || (cli.spec_mode == "dflash2" && cli.verify_parity)) {
                const void *mtp_probe = nullptr;
                if (pt_qwen4_index_find(&idx, "mtp.fc_embedding.weight", &mtp_probe) && mtp_probe) {
                    has_mtp = true;
                    mtp_pfx = "";
                } else {
                    std::string alt = std::string(pfx) + "mtp.fc_embedding.weight";
                    if (pt_qwen4_index_find(&idx, alt.c_str(), &mtp_probe) && mtp_probe) {
                        has_mtp = true;
                        mtp_pfx = pfx;
                    }
                }
            }
            fprintf(stderr, "[q4-serve] Speculation config: mode=%s spec_slots=%d stride=%d spec_k=%d has_dflash=%d('%s') has_mtp=%d(mtp_pfx='%s')\n",
                    cli.spec_mode.c_str(), spec_slots, spec_stride, cli.spec_k,
                    (int)has_dflash, dflash_resolved_dir.c_str(), (int)has_mtp, mtp_pfx.c_str());
        }

        /* 5. Emit & compile whole-program prefill (WY multi-bucket) + decode (B=1..max_slots) executables */
        std::vector<uint8_t> mbuf(8388608);
        coax_v_u8 mv = { mbuf.data(), (int64_t)mbuf.size() };
        auto compile_serve_mod = [&](const char *tag, bool is_pf, int bs, int pf_override, bool allow_df_taps, bool no_lora, PtExecutable *out_ex, bool pf_emit_h = false) -> bool {
            coax_t_TpuQ4ServeCfg mc = cfg;
            mc.batch_size = bs;
            if (!allow_df_taps) mc.emit_dflash_taps = false;
            if (no_lora) mc.lora_bank_k = 0;
            if (is_pf && pf_override > 0) mc.prefill_chunk = pf_override;
            coax_t_TpuEmitResult er = is_pf
                ? (pf_emit_h ? tpu_q4_emit_serve_prefill_h_module(mv, mc) : tpu_q4_emit_serve_prefill_module(mv, mc))
                : tpu_q4_emit_serve_decode_module(mv, mc);
            if (er.status != COAX_TpuEmitStatus_ok || er.written <= 0) {
                fprintf(stderr, "[q4-serve] MLIR emit failed for %s (status=%d)\n", tag, (int)er.status);
                return false;
            }
            std::string mlir((const char *)mbuf.data(), (size_t)er.written);
            return compile_cached(tag, mlir, out_ex);
        };

        /* Build sorted deduplicated prefill bucket ladder: short (32), std (64), mid WY (256, 1024), long WY (1024..2048) */
        std::vector<int> want_pf_t;
        if (cli.short_prefill_chunk >= 4 && cli.short_prefill_chunk < cli.prefill_chunk) want_pf_t.push_back(cli.short_prefill_chunk);
        want_pf_t.push_back(cli.prefill_chunk);
        if (cli.long_prefill_chunk > cli.prefill_chunk && cli.long_prefill_chunk <= cli.max_ctx && (cli.long_prefill_chunk % 32) == 0) {
            if (256 > cli.prefill_chunk && 256 < cli.long_prefill_chunk && 256 <= cli.max_ctx) want_pf_t.push_back(256);
            if (1024 > cli.prefill_chunk && 1024 < cli.long_prefill_chunk && 1024 <= cli.max_ctx) want_pf_t.push_back(1024);
            if (2048 > cli.prefill_chunk && 2048 < cli.long_prefill_chunk && 2048 <= cli.max_ctx) want_pf_t.push_back(2048);
            want_pf_t.push_back(cli.long_prefill_chunk);
        }
        std::sort(want_pf_t.begin(), want_pf_t.end());
        want_pf_t.erase(std::unique(want_pf_t.begin(), want_pf_t.end()), want_pf_t.end());

        pf_buckets.clear();
        for (int pt : want_pf_t) {
            PrefillBucket pb;
            pb.T = pt;
            pb.emit_h = has_mtp && (pt < 1024 || !has_dflash || cli.spec_mode == "mtp");
            char ptag[80];
            snprintf(ptag, sizeof(ptag), "%s_t%d%s",
                     pb.emit_h ? "q4s_prefill_h" : "q4s_prefill", pt, has_dflash ? "_df" : "");
            if (!compile_serve_mod(ptag, true, 1, pt, true, false, &pb.exe_pf, pb.emit_h)) return false;
            if (cfg.lora_bank_k > 0 && pt >= 1024) {
                char ftag[96];
                snprintf(ftag, sizeof(ftag), "%s_nl", ptag);
                if (!compile_serve_mod(ftag, true, 1, pt, true, true, &pb.exe_pf_fast, pb.emit_h)) return false;
                if (has_dflash && pt == cli.long_prefill_chunk && cli.max_ctx > pt + 2048) {
                    char nftag[96];
                    snprintf(nftag, sizeof(nftag), "%s_t%d_nl", pb.emit_h ? "q4s_prefill_h" : "q4s_prefill", pt);
                    if (!compile_serve_mod(nftag, true, 1, pt, false, true, &pb.exe_pf_fast_nodf, pb.emit_h)) return false;
                }
            }
            if (pt == cli.short_prefill_chunk) exe_prefill_short = pb.exe_pf;
            if (pt == cli.prefill_chunk) exe_prefill = pb.exe_pf;
            if (pt == cli.long_prefill_chunk && pt > cli.prefill_chunk) exe_prefill_long = pb.exe_pf;
            pf_buckets.push_back(pb);
        }

        if (!compile_serve_mod(has_dflash ? "q4s_decode_b1_df" : "q4s_decode_b1", false, 1, 0, has_dflash, false, &exe_dec_b1)) return false;
        if (cfg.lora_bank_k > 0 && !compile_serve_mod(has_dflash ? "q4s_decode_b1_df_nl" : "q4s_decode_b1_nl", false, 1, 0, has_dflash, true, &exe_dec_b1_fast)) return false;
        if (cfg.max_slots >= 4 && !compile_serve_mod("q4s_decode_b4", false, 4, 0, false, false, &exe_dec_b4)) return false;
        if (cfg.max_slots >= 8 && !compile_serve_mod("q4s_decode_b8", false, 8, 0, false, false, &exe_dec_b8)) return false;
        if (cfg.max_slots >= 16 && !compile_serve_mod("q4s_decode_b16", false, 16, 0, false, false, &exe_dec_b16)) return false;
        if (cfg.max_slots >= 32 && !compile_serve_mod("q4s_decode_b32", false, 32, 0, false, false, &exe_dec_b32)) return false;
        if (cfg.max_slots >= 64 && !compile_serve_mod("q4s_decode_b64", false, 64, 0, false, false, &exe_dec_b64)) return false;
        if (cfg.max_slots >= 128 && !compile_serve_mod("q4s_decode_b128", false, 128, 0, false, false, &exe_dec_b128)) return false;
        if (cfg.max_slots >= 128 && cfg.lora_bank_k > 0 && !compile_serve_mod("q4s_decode_b128_nl", false, 128, 0, false, true, &exe_dec_b128_fast)) return false;
        if (cfg.max_slots >= 256 && !compile_serve_mod("q4s_decode_b256", false, 256, 0, false, false, &exe_dec_b256)) return false;
        if (cfg.max_slots >= 256 && cfg.lora_bank_k > 0 && !compile_serve_mod("q4s_decode_b256_nl", false, 256, 0, false, true, &exe_dec_b256_fast)) return false;

        /* 5c. Compile RC-08 DFlash2 + IE-19 MTP/N-gram Speculation executables */
        if (spec_slots > 0) {
            auto compile_verify = [&](const char *tag, int bs, int kd, bool allow_df_taps, bool no_lora, PtExecutable *out_ex) -> bool {
                coax_t_TpuQ4ServeCfg mc = cfg;
                mc.batch_size = bs;
                if (!allow_df_taps) mc.emit_dflash_taps = false;
                if (no_lora) mc.lora_bank_k = 0;
                coax_t_TpuEmitResult er = tpu_q4_emit_serve_verify_ex_module(mv, mc, kd, spec_slots, spec_stride);
                if (er.status != COAX_TpuEmitStatus_ok || er.written <= 0) {
                    fprintf(stderr, "[q4-serve] MLIR emit failed for %s (status=%d)\n", tag, (int)er.status);
                    return false;
                }
                std::string mlir((const char *)mbuf.data(), (size_t)er.written);
                return compile_cached(tag, mlir, out_ex);
            };
            auto compile_commit = [&](const char *tag, int bs, PtExecutable *out_ex) -> bool {
                coax_t_TpuQ4ServeCfg mc = cfg;
                mc.batch_size = bs;
                coax_t_TpuEmitResult er = tpu_q4_emit_spec_commit_ex_module(mv, mc, spec_slots, spec_stride);
                if (er.status != COAX_TpuEmitStatus_ok || er.written <= 0) {
                    fprintf(stderr, "[q4-serve] MLIR emit failed for %s (status=%d)\n", tag, (int)er.status);
                    return false;
                }
                std::string mlir((const char *)mbuf.data(), (size_t)er.written);
                return compile_cached(tag, mlir, out_ex);
            };
            if (!compile_verify(spec_stride == 8 ? "q4s_verify_b1_k2_s8" : "q4s_verify_b1_k2", 1, 2, false, false, &exe_verify_b1_k2)) return false;
            if (!compile_verify(spec_stride == 8 ? "q4s_verify_b1_k3_s8" : "q4s_verify_b1_k3", 1, 3, false, false, &exe_verify_b1_k3)) return false;
            if (has_dflash && !compile_verify("q4s_verify_b1_k7_df", 1, 7, true, false, &exe_verify_b1_k7)) return false;
            if (has_dflash && cfg.lora_bank_k > 0 && !compile_verify("q4s_verify_b1_k7_df_nl", 1, 7, true, true, &exe_verify_b1_k7_fast)) return false;
            if (!compile_commit(spec_stride == 8 ? "q4s_spec_commit_b1_s8" : "q4s_spec_commit_b1", 1, &exe_spec_commit_b1)) return false;
            if (spec_slots >= 2) {
                if (!compile_verify(spec_stride == 8 ? "q4s_verify_b2_k2_s8" : "q4s_verify_b2_k2", 2, 2, false, false, &exe_verify_b2_k2)) return false;
                if (!compile_commit(spec_stride == 8 ? "q4s_spec_commit_b2_s8" : "q4s_spec_commit_b2", 2, &exe_spec_commit_b2)) return false;
            }
            if (spec_slots >= 4) {
                if (!compile_verify(spec_stride == 8 ? "q4s_verify_b4_k2_s8" : "q4s_verify_b4_k2", 4, 2, false, false, &exe_verify_b4_k2)) return false;
                if (!compile_commit(spec_stride == 8 ? "q4s_spec_commit_b4_s8" : "q4s_spec_commit_b4", 4, &exe_spec_commit_b4)) return false;
            }
            if (has_dflash) {
                auto compile_df_kv = [&](const char *tag, int max_rows, PtExecutable *out_ex) -> bool {
                    coax_t_TpuEmitResult er = tpu_q4_emit_dflash_ctx_kv_module(mv, (int64_t)exec_devs, spec_slots, max_rows);
                    if (er.status != COAX_TpuEmitStatus_ok || er.written <= 0) {
                        fprintf(stderr, "[q4-serve] MLIR emit failed for %s (status=%d)\n", tag, (int)er.status);
                        return false;
                    }
                    std::string mlir((const char *)mbuf.data(), (size_t)er.written);
                    return compile_cached(tag, mlir, out_ex);
                };
                for (auto &pb : pf_buckets) {
                    char tag[64];
                    snprintf(tag, sizeof(tag), "q4s_df_ctx_kv_t%d", pb.T);
                    if (!compile_df_kv(tag, pb.T, &pb.exe_df_kv)) return false;
                }
                {
                    coax_t_TpuEmitResult er_v8 = tpu_q4_emit_dflash_ctx_kv_ver8_module(mv, (int64_t)exec_devs, spec_slots);
                    if (er_v8.status != COAX_TpuEmitStatus_ok || er_v8.written <= 0) {
                        fprintf(stderr, "[q4-serve] MLIR emit failed for q4s_df_ctx_kv_ver8_ac (status=%d)\n", (int)er_v8.status);
                        return false;
                    }
                    std::string mlir_v8((const char *)mbuf.data(), (size_t)er_v8.written);
                    if (!compile_cached("q4s_df_ctx_kv_ver8_ac", mlir_v8, &exe_dflash_ctx_kv_ver8)) return false;
                }
                if (!compile_df_kv("q4s_df_ctx_kv_b1", 1, &exe_dflash_ctx_kv_b1)) return false;
                {
                    coax_t_TpuEmitResult er = tpu_q4_emit_dflash_draft_module(mv, (int64_t)exec_devs, (int64_t)idx.cfg.n_vocab, spec_slots);
                    if (er.status != COAX_TpuEmitStatus_ok || er.written <= 0) {
                        fprintf(stderr, "[q4-serve] MLIR emit failed for q4s_dflash_draft_b1 (status=%d)\n", (int)er.status);
                        return false;
                    }
                    std::string mlir((const char *)mbuf.data(), (size_t)er.written);
                    if (!compile_cached("q4s_dflash_draft_b1", mlir, &exe_dflash_draft_b1)) return false;
                }
            }
            if (has_mtp) {
                auto compile_mtp_kv = [&](const char *tag, int pf_t, PtExecutable *out_ex) -> bool {
                    coax_t_TpuQ4ServeCfg mc = cfg;
                    mc.prefill_chunk = pf_t;
                    coax_t_TpuEmitResult er = tpu_q4_emit_mtp_kv_prefill_module(mv, mc, spec_slots);
                    if (er.status != COAX_TpuEmitStatus_ok || er.written <= 0) {
                        fprintf(stderr, "[q4-serve] MLIR emit failed for %s (status=%d)\n", tag, (int)er.status);
                        return false;
                    }
                    std::string mlir((const char *)mbuf.data(), (size_t)er.written);
                    return compile_cached(tag, mlir, out_ex);
                };
                auto compile_mtp_draft = [&](const char *tag, int bs, int kd, PtExecutable *out_ex) -> bool {
                    coax_t_TpuQ4ServeCfg mc = cfg;
                    mc.batch_size = bs;
                    coax_t_TpuEmitResult er = tpu_q4_emit_mtp_draft_module(mv, mc, spec_slots, kd);
                    if (er.status != COAX_TpuEmitStatus_ok || er.written <= 0) {
                        fprintf(stderr, "[q4-serve] MLIR emit failed for %s (status=%d)\n", tag, (int)er.status);
                        return false;
                    }
                    std::string mlir((const char *)mbuf.data(), (size_t)er.written);
                    return compile_cached(tag, mlir, out_ex);
                };
                for (auto &pb : pf_buckets) {
                    if (!pb.emit_h) continue;
                    char tag[64];
                    snprintf(tag, sizeof(tag), "q4s_mtp_kv_pf_t%d", pb.T);
                    if (!compile_mtp_kv(tag, pb.T, &pb.exe_mtp_kv)) return false;
                    if (pb.T == cli.short_prefill_chunk) exe_mtp_kv_pf_short = pb.exe_mtp_kv;
                    if (pb.T == cli.prefill_chunk) exe_mtp_kv_pf = pb.exe_mtp_kv;
                    if (pb.T == cli.long_prefill_chunk && pb.T > cli.prefill_chunk) exe_mtp_kv_pf_long = pb.exe_mtp_kv;
                }
                if (!compile_mtp_draft("q4s_mtp_draft_b1_k2", 1, 2, &exe_mtp_draft_b1_k2)) return false;
                if (!compile_mtp_draft("q4s_mtp_draft_b1_k3", 1, 3, &exe_mtp_draft_b1_k3)) return false;
                if (spec_slots >= 2 && !compile_mtp_draft("q4s_mtp_draft_b2_k2", 2, 2, &exe_mtp_draft_b2_k2)) return false;
                if (spec_slots >= 4 && !compile_mtp_draft("q4s_mtp_draft_b4_k2", 4, 2, &exe_mtp_draft_b4_k2)) return false;
            }
        }

        /* 5b. Compile G1/G2 salted prefix snapshot/restore executables (s8 KV) */
        g1_slots = std::max(0, std::min(64, cli.prefix_g1_slots));
        if (g1_slots > 0) {
            int64_t h_ctx = cfg.max_ctx;
            pf_kv_buckets.clear();
            const int cands[5] = { 4096, 16384, 24576, 32768, 65536 };
            for (int ci = 0; ci < 5; ci++) {
                if (cands[ci] < (int)h_ctx) pf_kv_buckets.push_back(cands[ci]);
            }
            pf_kv_buckets.push_back((int)h_ctx);

            coax_t_TpuEmitResult er_sv = tpu_q4_emit_prefix_save_g1_module(mv, cfg, g1_slots);
            coax_t_TpuEmitResult er_ld = tpu_q4_emit_prefix_load_g1_module(mv, cfg, g1_slots);
            if (er_sv.status != COAX_TpuEmitStatus_ok || er_ld.status != COAX_TpuEmitStatus_ok) {
                fprintf(stderr, "[q4-serve] Prefix G1 MLIR emit failed\n"); return false;
            }
            {
                coax_t_TpuEmitResult e1 = tpu_q4_emit_prefix_save_g1_module(mv, cfg, g1_slots);
                std::string m1((const char *)mbuf.data(), (size_t)e1.written);
                if (!compile_cached("q4s_pfx_save_g1", m1, &exe_pf_save_g1)) return false;
            }
            {
                coax_t_TpuEmitResult e2 = tpu_q4_emit_prefix_load_g1_module(mv, cfg, g1_slots);
                std::string m2((const char *)mbuf.data(), (size_t)e2.written);
                if (!compile_cached("q4s_pfx_load_g1", m2, &exe_pf_load_g1)) return false;
            }
            exe_pf_extract_g1.assign(pf_kv_buckets.size(), nullptr);
            exe_pf_inject_slot.assign(pf_kv_buckets.size(), nullptr);
            for (size_t bi = 0; bi < pf_kv_buckets.size(); bi++) {
                int kvb = pf_kv_buckets[bi];
                char t_ex[64], t_in[64];
                snprintf(t_ex, sizeof(t_ex), "q4s_pfx_ext_g1_kv%d", kvb);
                snprintf(t_in, sizeof(t_in), "q4s_pfx_inj_kv%d", kvb);
                coax_t_TpuEmitResult e_ex = tpu_q4_emit_prefix_extract_g1_module(mv, cfg, g1_slots, kvb);
                if (e_ex.status != COAX_TpuEmitStatus_ok) return false;
                std::string m_ex((const char *)mbuf.data(), (size_t)e_ex.written);
                if (!compile_cached(t_ex, m_ex, &exe_pf_extract_g1[bi])) return false;

                coax_t_TpuEmitResult e_in = tpu_q4_emit_prefix_inject_slot_module(mv, cfg, kvb);
                if (e_in.status != COAX_TpuEmitStatus_ok) return false;
                std::string m_in((const char *)mbuf.data(), (size_t)e_in.written);
                if (!compile_cached(t_in, m_in, &exe_pf_inject_slot[bi])) return false;
            }
        }

        /* 5d. IE-20: Compile V2 zero-flip co-resident L11-L24 LoRA train-step & atomic promote executables */
        if (cli.enable_v2_interleave) {
            if (cfg.lora_bank_k < 2) {
                fprintf(stderr, "[q4-serve] --enable-v2-interleave requires --lora-bank-k >= 2\n");
                return false;
            }
            v2_train_seq_len = std::max(4, std::min(128, cli.v2_train_seq_len));
            v2_staging_slot = (int)cfg.lora_bank_k - 1;
            v2_active_promoted_slot = 0;
            v2_policy_cfg = tpu_v2_interleave_default_cfg();
            v2_policy_cfg.cooldown_ms = cli.v2_cooldown_ms;
            v2_policy_cfg.hbm_safety_floor = cli.v2_hbm_floor_mb * 1048576LL;
            v2_policy_cfg.lora_bank_k = cfg.lora_bank_k;
            v2_policy_cfg.staging_lora_slot = v2_staging_slot;
            if (!tpu_v2_interleave_cfg_valid(v2_policy_cfg)) {
                fprintf(stderr, "[q4-serve] Invalid V2 interleave policy config (cooldown=%lld floor_mb=%lld k=%lld staging=%d)\n",
                        (long long)v2_policy_cfg.cooldown_ms, (long long)cli.v2_hbm_floor_mb,
                        (long long)cfg.lora_bank_k, v2_staging_slot);
                return false;
            }
            v2_n_params = tpu_q4_v2_train_param_count(cfg);
            if (v2_n_params <= 0) {
                fprintf(stderr, "[q4-serve] Invalid V2 L11-L24 train param count\n");
                return false;
            }
            char t_tr[64];
            snprintf(t_tr, sizeof(t_tr), "q4s_v2_lora_train_t%d", v2_train_seq_len);
            coax_t_TpuEmitResult e_tr = tpu_q4_emit_v2_lora_train_step_module(mv, cfg, v2_train_seq_len);
            if (e_tr.status != COAX_TpuEmitStatus_ok || e_tr.written <= 0) {
                fprintf(stderr, "[q4-serve] V2 train-step MLIR emit failed (status=%d)\n", (int)e_tr.status);
                return false;
            }
            std::string m_tr((const char *)mbuf.data(), (size_t)e_tr.written);
            if (!compile_cached(t_tr, m_tr, &exe_v2_train_step)) return false;

            coax_t_TpuEmitResult e_pr = tpu_q4_emit_v2_promote_slot_module(mv, cfg);
            if (e_pr.status != COAX_TpuEmitStatus_ok || e_pr.written <= 0) {
                fprintf(stderr, "[q4-serve] V2 promote-slot MLIR emit failed (status=%d)\n", (int)e_pr.status);
                return false;
            }
            std::string m_pr((const char *)mbuf.data(), (size_t)e_pr.written);
            if (!compile_cached("q4s_v2_promote_slot", m_pr, &exe_v2_promote_slot)) return false;
            fprintf(stderr, "[q4-serve] Compiled IE-20 V2 co-resident executables (T=%d, L11-L24 params=%lld/chip, staging_slot=%d, cooldown=%lldms, hbm_floor=%lldMiB)\n",
                    v2_train_seq_len, (long long)v2_n_params, v2_staging_slot,
                    (long long)v2_policy_cfg.cooldown_ms, (long long)cli.v2_hbm_floor_mb);
        }

        /* 6. Upload all stacked weights + fuse PEFT LoRA */
        double tu0 = now_sec();
        const int L = 40, LG = 30, LQ = 10;
        const int H = (int)cfg.hc_count, D = (int)cfg.n_embd, LR = (int)cfg.hc_lowrank, HD = H * D;
        const int PD = (int)cfg.ple_dim, PK = (int)cfg.ple_conv_k;
        const int GD = (int)cfg.gdn_head_dim, GK = (int)cfg.gdn_conv_k;
        const int HK_full = (int)cfg.gdn_k_heads, HV_full = (int)cfg.gdn_v_heads;
        const int KD_full = HK_full * GD, VD_full = HV_full * GD, CD_full = 2 * KD_full + VD_full;
        const bool use_tp = cfg.tp_attn && exec_devs > 1;
        const int R_ATTN = use_tp ? (int)exec_devs : 1;
        const int HK_loc = HK_full / R_ATTN, HV_loc = HV_full / R_ATTN;
        const int KD_loc = HK_loc * GD, VD_loc = HV_loc * GD, CD_loc = 2 * KD_loc + VD_loc;
        const int AD = (int)cfg.qsa_head_dim, RD = (int)cfg.qsa_rotary_dim, HALF = RD / 2;
        const int E = (int)cfg.n_expert, EL = E / (int)exec_devs, FF = (int)cfg.n_ff_exp, SF = (int)cfg.n_ff_shexp;
        const int VL = (int)cfg.n_vocab / (int)exec_devs, CTX = (int)cfg.max_ctx;

        dec_x_scratch.resize((size_t)cfg.max_slots * H * D);
        dec_p_scratch.resize((size_t)cfg.max_slots * PD);
        dec_pos_scratch.resize((size_t)cfg.max_slots);
        dec_lid_scratch.assign((size_t)cfg.max_slots, 0);
        dec_lsc_scratch.assign((size_t)cfg.max_slots, 1.0f);
        {
            const int max_pf_t = std::max((int)cfg.prefill_chunk, std::max(1, cli.long_prefill_chunk));
            pf_x_scratch.assign((size_t)max_pf_t * H * D, 0);
            if (has_mtp) pf_xn_scratch.assign((size_t)max_pf_t * D, 0);
            pf_ple_scratch.assign((size_t)max_pf_t * PD, 0);
            pf_slice_ple_scratch.assign((size_t)std::min<int>((int)cfg.max_ctx, 16384) * PD, 0);
        }

        /* Token embedding host view */
        {
            char nm[256];
            snprintf(nm, sizeof(nm), "%sembed_tokens.weight", pfx);
            const PtQwen4TensorEntry *te = pt_qwen4_index_find(&idx, nm, &tok_emb_ptr);
            if (!te || !tok_emb_ptr) { fprintf(stderr, "[q4-serve] Missing %s\n", nm); return false; }
            tok_emb_dt = te->st_dtype;
        }

        /* wt[0..1]: RoPE tables [CTX, HALF] f32 */
        {
            std::vector<float> h_cos((size_t)CTX * HALF), h_sin((size_t)CTX * HALF);
            for (int t = 0; t < CTX; t++) {
                for (int ic = 0; ic < HALF; ic++) {
                    double inv_freq = exp(-log(10000000.0) * (double)(2 * ic) / (double)RD);
                    double ang = (double)t * inv_freq;
                    h_cos[(size_t)t * HALF + ic] = (float)cos(ang);
                    h_sin[(size_t)t * HALF + ic] = (float)sin(ang);
                }
            }
            int64_t dr[2] = { CTX, HALF };
            if (pt_upload_replicated(exec_devs, h_cos.data(), PJRT_Buffer_Type_F32, dr, 2, &wt[0]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, h_sin.data(), PJRT_Buffer_Type_F32, dr, 2, &wt[1]) != PT_OK) return false;
        }

        /* wt[2..7]: Layer-1 PLE weights */
        {
            char nm[256];
            std::vector<uint16_t> b_pk((size_t)HD * PD), b_pv((size_t)D * PD);
            std::vector<float> f_pc((size_t)HD * PK), f_nk((size_t)H * D), f_nq((size_t)H * D), f_nc((size_t)H * D);
            snprintf(nm, sizeof(nm), "%slayers.1.ple.key_proj.weight", pfx);
            if (!load_tensor_bf16_into(idx, nm, b_pk.size(), b_pk.data())) return false;
            snprintf(nm, sizeof(nm), "%slayers.1.ple.value_proj.weight", pfx);
            if (!load_tensor_bf16_into(idx, nm, b_pv.size(), b_pv.data())) return false;
            snprintf(nm, sizeof(nm), "%slayers.1.ple.conv1d.weight", pfx);
            if (!load_tensor_f32_into(idx, nm, f_pc.size(), f_pc.data(), 0.0f)) return false;
            snprintf(nm, sizeof(nm), "%slayers.1.ple.norm_key.weight", pfx);
            if (!load_tensor_f32_into(idx, nm, f_nk.size(), f_nk.data(), norm_bias)) return false;
            snprintf(nm, sizeof(nm), "%slayers.1.ple.norm_query.weight", pfx);
            if (!load_tensor_f32_into(idx, nm, f_nq.size(), f_nq.data(), norm_bias)) return false;
            snprintf(nm, sizeof(nm), "%slayers.1.ple.norm_conv.weight", pfx);
            if (!load_tensor_f32_into(idx, nm, f_nc.size(), f_nc.data(), norm_bias)) return false;
            int64_t dk[2] = { HD, PD }, dv[2] = { D, PD }, dc[2] = { HD, PK }, dn[2] = { H, D };
            if (pt_upload_replicated(exec_devs, b_pk.data(), PJRT_Buffer_Type_BF16, dk, 2, &wt[2]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, b_pv.data(), PJRT_Buffer_Type_BF16, dv, 2, &wt[3]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, f_pc.data(), PJRT_Buffer_Type_F32, dc, 2, &wt[4]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, f_nk.data(), PJRT_Buffer_Type_F32, dn, 2, &wt[5]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, f_nq.data(), PJRT_Buffer_Type_F32, dn, 2, &wt[6]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, f_nc.data(), PJRT_Buffer_Type_F32, dn, 2, &wt[7]) != PT_OK) return false;
        }

        /* wt[8..15]: 40-layer HC weights */
        {
            std::vector<float> ahn((size_t)L * H * D), mhn((size_t)L * H * D);
            std::vector<uint16_t> ahd((size_t)L * LR * HD), ahu((size_t)L * HD * LR), ahi((size_t)L * H * HD);
            std::vector<uint16_t> mhd((size_t)L * LR * HD), mhu((size_t)L * HD * LR), mhi((size_t)L * H * HD);
            char nm[256];
            for (int il = 0; il < L; il++) {
                snprintf(nm, sizeof(nm), "%slayers.%d.attn_hyper_connection.hc_norm.weight", pfx, il);
                if (!load_tensor_f32_into(idx, nm, (size_t)H * D, ahn.data() + (size_t)il * H * D, norm_bias)) return false;
                snprintf(nm, sizeof(nm), "%slayers.%d.attn_hyper_connection.input_mix_weight_down.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, (size_t)LR * HD, ahd.data() + (size_t)il * LR * HD)) return false;
                snprintf(nm, sizeof(nm), "%slayers.%d.attn_hyper_connection.input_mix_weight_up.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, (size_t)HD * LR, ahu.data() + (size_t)il * HD * LR)) return false;
                snprintf(nm, sizeof(nm), "%slayers.%d.attn_hyper_connection.block_inject_weight.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, (size_t)H * HD, ahi.data() + (size_t)il * H * HD)) return false;

                snprintf(nm, sizeof(nm), "%slayers.%d.mlp_hyper_connection.hc_norm.weight", pfx, il);
                if (!load_tensor_f32_into(idx, nm, (size_t)H * D, mhn.data() + (size_t)il * H * D, norm_bias)) return false;
                snprintf(nm, sizeof(nm), "%slayers.%d.mlp_hyper_connection.input_mix_weight_down.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, (size_t)LR * HD, mhd.data() + (size_t)il * LR * HD)) return false;
                snprintf(nm, sizeof(nm), "%slayers.%d.mlp_hyper_connection.input_mix_weight_up.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, (size_t)HD * LR, mhu.data() + (size_t)il * HD * LR)) return false;
                snprintf(nm, sizeof(nm), "%slayers.%d.mlp_hyper_connection.block_inject_weight.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, (size_t)H * HD, mhi.data() + (size_t)il * H * HD)) return false;
            }
            int64_t dn[3] = { L, H, D }, ddn[3] = { L, LR, HD }, dup[3] = { L, HD, LR }, dinj[3] = { L, H, HD };
            if (pt_upload_replicated(exec_devs, ahn.data(), PJRT_Buffer_Type_F32, dn, 3, &wt[8]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, ahd.data(), PJRT_Buffer_Type_BF16, ddn, 3, &wt[9]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, ahu.data(), PJRT_Buffer_Type_BF16, dup, 3, &wt[10]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, ahi.data(), PJRT_Buffer_Type_BF16, dinj, 3, &wt[11]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, mhn.data(), PJRT_Buffer_Type_F32, dn, 3, &wt[12]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, mhd.data(), PJRT_Buffer_Type_BF16, ddn, 3, &wt[13]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, mhu.data(), PJRT_Buffer_Type_BF16, dup, 3, &wt[14]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, mhi.data(), PJRT_Buffer_Type_BF16, dinj, 3, &wt[15]) != PT_OK) return false;
        }

        /* wt[16, 24, 25..28]: 6 LoRA-fused attention weights */
        if (!upload_lora_targeted_weights()) return false;

        /* wt[17..23, 29..30]: non-LoRA GDN & QSA weights (TP-sharded when tp_attn=true) */
        {
            std::vector<std::vector<uint16_t>> sh_wz(R_ATTN), sh_wa(R_ATTN), sh_wb(R_ATTN);
            std::vector<std::vector<float>> sh_wcv(R_ATTN), sh_sa(R_ATTN), sh_dtb(R_ATTN);
            for (int r = 0; r < R_ATTN; r++) {
                sh_wz[r].resize((size_t)LG * VD_loc * D);
                sh_wa[r].resize((size_t)LG * HV_loc * D);
                sh_wb[r].resize((size_t)LG * HV_loc * D);
                sh_wcv[r].resize((size_t)LG * CD_loc * GK);
                sh_sa[r].resize((size_t)LG * HV_loc);
                sh_dtb[r].resize((size_t)LG * HV_loc);
            }
            std::vector<uint16_t> full_wz((size_t)VD_full * D), full_wa((size_t)HV_full * D), full_wb((size_t)HV_full * D);
            std::vector<float> full_wcv((size_t)CD_full * GK);
            std::vector<float> sn((size_t)LG * GD), qn((size_t)LQ * AD), kn((size_t)LQ * AD);
            char nm[256];
            int gi = 0, qi = 0;
            for (int il = 0; il < L; il++) {
                if ((il % 4) != 3) {
                    snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.in_proj_z.weight", pfx, il);
                    if (!load_tensor_bf16_into(idx, nm, full_wz.size(), full_wz.data())) return false;
                    snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.in_proj_a.weight", pfx, il);
                    if (!load_tensor_bf16_into(idx, nm, full_wa.size(), full_wa.data())) return false;
                    snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.in_proj_b.weight", pfx, il);
                    if (!load_tensor_bf16_into(idx, nm, full_wb.size(), full_wb.data())) return false;
                    snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.conv1d.weight", pfx, il);
                    if (!load_tensor_f32_into(idx, nm, full_wcv.size(), full_wcv.data(), 0.0f)) return false;
                    if (!idx.has_gdn_ssm_a[il] || !idx.gdn_ssm_a_f32[il] || !idx.gdn_dt_bias_f32[il]) {
                        fprintf(stderr, "[q4-serve] Missing gdn_ssm_a/dt_bias on layer %d\n", il); return false;
                    }
                    snprintf(nm, sizeof(nm), "%slayers.%d.linear_attn.norm.weight", pfx, il);
                    if (!load_tensor_f32_into(idx, nm, (size_t)GD, sn.data() + (size_t)gi * GD, 0.0f)) return false;

                    for (int r = 0; r < R_ATTN; r++) {
                        memcpy(sh_wz[r].data() + (size_t)gi * VD_loc * D,
                               full_wz.data() + (size_t)(r * VD_loc) * D, (size_t)VD_loc * D * sizeof(uint16_t));
                        memcpy(sh_wa[r].data() + (size_t)gi * HV_loc * D,
                               full_wa.data() + (size_t)(r * HV_loc) * D, (size_t)HV_loc * D * sizeof(uint16_t));
                        memcpy(sh_wb[r].data() + (size_t)gi * HV_loc * D,
                               full_wb.data() + (size_t)(r * HV_loc) * D, (size_t)HV_loc * D * sizeof(uint16_t));
                        float *dcv = sh_wcv[r].data() + (size_t)gi * CD_loc * GK;
                        memcpy(dcv, full_wcv.data() + (size_t)(r * KD_loc) * GK, (size_t)KD_loc * GK * sizeof(float));
                        memcpy(dcv + (size_t)KD_loc * GK, full_wcv.data() + (size_t)(KD_full + r * KD_loc) * GK, (size_t)KD_loc * GK * sizeof(float));
                        memcpy(dcv + (size_t)(2 * KD_loc) * GK, full_wcv.data() + (size_t)(2 * KD_full + r * VD_loc) * GK, (size_t)VD_loc * GK * sizeof(float));
                        memcpy(sh_sa[r].data() + (size_t)gi * HV_loc, idx.gdn_ssm_a_f32[il] + r * HV_loc, (size_t)HV_loc * sizeof(float));
                        memcpy(sh_dtb[r].data() + (size_t)gi * HV_loc, idx.gdn_dt_bias_f32[il] + r * HV_loc, (size_t)HV_loc * sizeof(float));
                    }
                    gi++;
                } else {
                    snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.q_norm.weight", pfx, il);
                    if (!load_tensor_f32_into(idx, nm, (size_t)AD, qn.data() + (size_t)qi * AD, norm_bias)) return false;
                    snprintf(nm, sizeof(nm), "%slayers.%d.self_attn.k_norm.weight", pfx, il);
                    if (!load_tensor_f32_into(idx, nm, (size_t)AD, kn.data() + (size_t)qi * AD, norm_bias)) return false;
                    qi++;
                }
            }
            auto upload_bf16_tp = [&](int idx_w, const std::vector<std::vector<uint16_t>> &sh, const int64_t *dims, int nd) -> bool {
                if (!use_tp) return pt_upload_replicated(exec_devs, sh[0].data(), PJRT_Buffer_Type_BF16, dims, nd, &wt[idx_w]) == PT_OK;
                std::vector<const void *> ptrs(exec_devs);
                for (size_t r = 0; r < exec_devs; r++) ptrs[r] = sh[r].data();
                return pt_upload_sharded(exec_devs, ptrs.data(), PJRT_Buffer_Type_BF16, dims, nd, &wt[idx_w]) == PT_OK;
            };
            auto upload_f32_tp = [&](int idx_w, const std::vector<std::vector<float>> &sh, const int64_t *dims, int nd) -> bool {
                if (!use_tp) return pt_upload_replicated(exec_devs, sh[0].data(), PJRT_Buffer_Type_F32, dims, nd, &wt[idx_w]) == PT_OK;
                std::vector<const void *> ptrs(exec_devs);
                for (size_t r = 0; r < exec_devs; r++) ptrs[r] = sh[r].data();
                return pt_upload_sharded(exec_devs, ptrs.data(), PJRT_Buffer_Type_F32, dims, nd, &wt[idx_w]) == PT_OK;
            };
            int64_t dz[3] = { LG, VD_loc, D }, dab[3] = { LG, HV_loc, D }, dcv[3] = { LG, CD_loc, GK };
            int64_t dhv[2] = { LG, HV_loc }, dgd[2] = { LG, GD }, dqn[2] = { LQ, AD };
            if (!upload_bf16_tp(17, sh_wz, dz, 3)) return false;
            if (!upload_bf16_tp(18, sh_wa, dab, 3)) return false;
            if (!upload_bf16_tp(19, sh_wb, dab, 3)) return false;
            if (!upload_f32_tp(20, sh_wcv, dcv, 3)) return false;
            if (!upload_f32_tp(21, sh_sa, dhv, 2)) return false;
            if (!upload_f32_tp(22, sh_dtb, dhv, 2)) return false;
            if (pt_upload_replicated(exec_devs, sn.data(), PJRT_Buffer_Type_F32, dgd, 2, &wt[23]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, qn.data(), PJRT_Buffer_Type_F32, dqn, 2, &wt[29]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, kn.data(), PJRT_Buffer_Type_F32, dqn, 2, &wt[30]) != PT_OK) return false;
        }

        /* wt[31..37] (+ wt[42..43] when moe_quant > 0): 40-layer MoE router + EP-sharded experts + shared expert */
        {
            std::vector<float> rw((size_t)L * E * D);
            std::vector<uint16_t> shgt((size_t)L * 1 * D), shg((size_t)L * SF * D), shu((size_t)L * SF * D), shd((size_t)L * D * SF);
            const size_t gu_layer_shard = (size_t)EL * (size_t)(2 * FF) * (size_t)D;
            const size_t dn_layer_shard = (size_t)EL * (size_t)D * (size_t)FF;
            const int mq = (cfg.moe_quant > 0) ? (int)cfg.moe_quant : (cfg.moe_int8 ? 1 : 0);
            /* PJRT_Buffer_Type_S4 expects 1 byte/elem in host staging buffer and packs 2:1 into E(4) HBM on DMA */
            const size_t gu_q_layer_bytes = gu_layer_shard;
            const size_t dn_q_layer_bytes = dn_layer_shard;
            const size_t gu_sc_layer_shard = (size_t)EL * (size_t)(2 * FF) * (size_t)((mq == 2) ? (D / 128) : 1);
            const size_t dn_sc_layer_shard = (size_t)EL * (size_t)D * (size_t)((mq == 2) ? (FF / 128) : 1);

            std::vector<std::vector<uint16_t>> gu_sh_bf16, dn_sh_bf16;
            std::vector<std::vector<uint8_t>> gu_sh_q, dn_sh_q;
            std::vector<std::vector<float>> gu_sc_sh, dn_sc_sh;
            if (mq > 0) {
                gu_sh_q.resize(exec_devs); dn_sh_q.resize(exec_devs);
                gu_sc_sh.resize(exec_devs); dn_sc_sh.resize(exec_devs);
                for (size_t r = 0; r < exec_devs; r++) {
                    gu_sh_q[r].resize((size_t)L * gu_q_layer_bytes);
                    dn_sh_q[r].resize((size_t)L * dn_q_layer_bytes);
                    gu_sc_sh[r].resize((size_t)L * gu_sc_layer_shard);
                    dn_sc_sh[r].resize((size_t)L * dn_sc_layer_shard);
                }
            } else {
                gu_sh_bf16.resize(exec_devs); dn_sh_bf16.resize(exec_devs);
                for (size_t r = 0; r < exec_devs; r++) {
                    gu_sh_bf16[r].resize((size_t)L * gu_layer_shard);
                    dn_sh_bf16[r].resize((size_t)L * dn_layer_shard);
                }
            }
            char nm[256];
            for (int il = 0; il < L; il++) {
                snprintf(nm, sizeof(nm), "%slayers.%d.mlp.gate.weight", pfx, il);
                if (!load_tensor_f32_into(idx, nm, (size_t)E * D, rw.data() + (size_t)il * E * D, 0.0f)) return false;
                snprintf(nm, sizeof(nm), "%slayers.%d.mlp.shared_expert_gate.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, (size_t)D, shgt.data() + (size_t)il * D)) return false;
                snprintf(nm, sizeof(nm), "%slayers.%d.mlp.shared_expert.gate_proj.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, (size_t)SF * D, shg.data() + (size_t)il * SF * D)) return false;
                snprintf(nm, sizeof(nm), "%slayers.%d.mlp.shared_expert.up_proj.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, (size_t)SF * D, shu.data() + (size_t)il * SF * D)) return false;
                snprintf(nm, sizeof(nm), "%slayers.%d.mlp.shared_expert.down_proj.weight", pfx, il);
                if (!load_tensor_bf16_into(idx, nm, (size_t)D * SF, shd.data() + (size_t)il * D * SF)) return false;

                if (cli.weight_quant == "nvfp4" && nvfp4_modelopt_loaded) {
                    #pragma omp parallel for schedule(static)
                    for (int e = 0; e < E; e++) {
                        size_t r = (size_t)(e / EL);
                        size_t le = (size_t)(e % EL);
                        uint16_t *d_gu = gu_sh_bf16[r].data() + (size_t)il * gu_layer_shard + le * (size_t)(2 * FF) * (size_t)D;
                        uint16_t *d_dn = dn_sh_bf16[r].data() + (size_t)il * dn_layer_shard + le * (size_t)D * (size_t)FF;
                        modelopt_nvfp4.unpack_expert_pair_bf16(il, e, d_gu, d_dn, FF, D);
                    }
                    continue;
                }

                const void *gu_ptr = nullptr, *dn_ptr = nullptr;
                snprintf(nm, sizeof(nm), "%slayers.%d.mlp.experts.gate_up_proj", pfx, il);
                const PtQwen4TensorEntry *te_gu = pt_qwen4_index_find(&idx, nm, &gu_ptr);
                snprintf(nm, sizeof(nm), "%slayers.%d.mlp.experts.down_proj", pfx, il);
                const PtQwen4TensorEntry *te_dn = pt_qwen4_index_find(&idx, nm, &dn_ptr);
                if (!te_gu || !gu_ptr || !te_dn || !dn_ptr ||
                    te_gu->st_dtype != PT_Q4_ST_BF16 || te_dn->st_dtype != PT_Q4_ST_BF16) {
                    fprintf(stderr, "[q4-serve] Missing BF16 MoE experts on layer %d\n", il); return false;
                }
                const uint16_t *gu_u16 = (const uint16_t *)gu_ptr;
                const uint16_t *dn_u16 = (const uint16_t *)dn_ptr;
                if (mq == 1) {
                    const int gu_rows_per_dev = EL * (2 * FF);
                    const int dn_rows_per_dev = EL * D;
                    #pragma omp parallel for schedule(static)
                    for (int rr = 0; rr < (int)exec_devs * gu_rows_per_dev; rr++) {
                        int r = rr / gu_rows_per_dev, row = rr % gu_rows_per_dev;
                        const uint16_t *src = gu_u16 + ((size_t)r * gu_rows_per_dev + (size_t)row) * (size_t)D;
                        int8_t *dst_q = (int8_t *)(gu_sh_q[r].data() + (size_t)il * gu_q_layer_bytes + (size_t)row * (size_t)D);
                        float mx = 0.0f;
                        for (int c = 0; c < D; c++) { float av = fabsf(q4_bf16_to_f32(src[c])); if (av > mx) mx = av; }
                        float sc = (mx > 1e-12f) ? (mx / 127.0f) : (1.0f / 127.0f), inv_sc = 1.0f / sc;
                        gu_sc_sh[r][(size_t)il * gu_sc_layer_shard + (size_t)row] = sc;
                        for (int c = 0; c < D; c++) {
                            int qv = (int)lrintf(q4_bf16_to_f32(src[c]) * inv_sc);
                            dst_q[c] = (int8_t)(qv < -127 ? -127 : (qv > 127 ? 127 : qv));
                        }
                    }
                    #pragma omp parallel for schedule(static)
                    for (int rr = 0; rr < (int)exec_devs * dn_rows_per_dev; rr++) {
                        int r = rr / dn_rows_per_dev, row = rr % dn_rows_per_dev;
                        const uint16_t *src = dn_u16 + ((size_t)r * dn_rows_per_dev + (size_t)row) * (size_t)FF;
                        int8_t *dst_q = (int8_t *)(dn_sh_q[r].data() + (size_t)il * dn_q_layer_bytes + (size_t)row * (size_t)FF);
                        float mx = 0.0f;
                        for (int c = 0; c < FF; c++) { float av = fabsf(q4_bf16_to_f32(src[c])); if (av > mx) mx = av; }
                        float sc = (mx > 1e-12f) ? (mx / 127.0f) : (1.0f / 127.0f), inv_sc = 1.0f / sc;
                        dn_sc_sh[r][(size_t)il * dn_sc_layer_shard + (size_t)row] = sc;
                        for (int c = 0; c < FF; c++) {
                            int qv = (int)lrintf(q4_bf16_to_f32(src[c]) * inv_sc);
                            dst_q[c] = (int8_t)(qv < -127 ? -127 : (qv > 127 ? 127 : qv));
                        }
                    }
                } else if (mq == 2) {
                    /* RC-08: Trillium v6e native S4 + dual-axis AWQ group-128/row f32 scales */
                    const int gu_rows_e = 2 * FF, gu_ng = D / 128;
                    const int dn_rows_e = D, dn_ng = FF / 128;
                    #pragma omp parallel for schedule(static)
                    for (int ge = 0; ge < (int)exec_devs * EL; ge++) {
                        int r = ge / EL, le = ge % EL;
                        const uint16_t *s_gu = gu_u16 + (size_t)ge * (size_t)gu_rows_e * (size_t)D;
                        int8_t *d_gu = (int8_t *)(gu_sh_q[r].data() + (size_t)il * gu_q_layer_bytes + (size_t)le * (size_t)gu_rows_e * (size_t)D);
                        float *sc_gu = gu_sc_sh[r].data() + (size_t)il * gu_sc_layer_shard + (size_t)le * (size_t)gu_rows_e * (size_t)gu_ng;
                        pack_moe_s4_expert_awq(s_gu, gu_rows_e, D, d_gu, sc_gu);

                        const uint16_t *s_dn = dn_u16 + (size_t)ge * (size_t)dn_rows_e * (size_t)FF;
                        int8_t *d_dn = (int8_t *)(dn_sh_q[r].data() + (size_t)il * dn_q_layer_bytes + (size_t)le * (size_t)dn_rows_e * (size_t)FF);
                        float *sc_dn = dn_sc_sh[r].data() + (size_t)il * dn_sc_layer_shard + (size_t)le * (size_t)dn_rows_e * (size_t)dn_ng;
                        pack_moe_s4_expert_awq(s_dn, dn_rows_e, FF, d_dn, sc_dn);
                    }
                } else if (mq == 3) {
                    /* RC-08: Native F8E4M3FN MoE weights + per-row f32 scales */
                    const int gu_rows_per_dev = EL * (2 * FF);
                    const int dn_rows_per_dev = EL * D;
                    #pragma omp parallel for schedule(static)
                    for (int rr = 0; rr < (int)exec_devs * gu_rows_per_dev; rr++) {
                        int r = rr / gu_rows_per_dev, row = rr % gu_rows_per_dev;
                        const uint16_t *src = gu_u16 + ((size_t)r * gu_rows_per_dev + (size_t)row) * (size_t)D;
                        uint8_t *dst_q = gu_sh_q[r].data() + (size_t)il * gu_q_layer_bytes + (size_t)row * (size_t)D;
                        pack_moe_fp8_row(src, D, dst_q, gu_sc_sh[r][(size_t)il * gu_sc_layer_shard + (size_t)row]);
                    }
                    #pragma omp parallel for schedule(static)
                    for (int rr = 0; rr < (int)exec_devs * dn_rows_per_dev; rr++) {
                        int r = rr / dn_rows_per_dev, row = rr % dn_rows_per_dev;
                        const uint16_t *src = dn_u16 + ((size_t)r * dn_rows_per_dev + (size_t)row) * (size_t)FF;
                        uint8_t *dst_q = dn_sh_q[r].data() + (size_t)il * dn_q_layer_bytes + (size_t)row * (size_t)FF;
                        pack_moe_fp8_row(src, FF, dst_q, dn_sc_sh[r][(size_t)il * dn_sc_layer_shard + (size_t)row]);
                    }
                } else if (cli.weight_quant == "nvfp4") {
                    /* Clean-room STEM Block-16 Actorder Cholesky GPTQ + MSE UE4M3/16 NVFP4 QDQ */
                    const float *lay_in_rms = nvfp4_calibrated ? (nvfp4_scales.in_rms.data() + (size_t)il * (size_t)D) : nullptr;
                    const float *lay_mid_base = nvfp4_calibrated ? (nvfp4_scales.mid_rms.data() + (size_t)il * (size_t)E * (size_t)FF) : nullptr;
                    const bool use_gptq = nvfp4_calibrated && nvfp4_scales.has_gptq();
                    const bool use_dn_gptq = nvfp4_calibrated && nvfp4_scales.has_dn_gptq();
                    const int32_t *lay_perm = use_gptq ? (nvfp4_scales.act_perm.data() + (size_t)il * (size_t)D) : nullptr;
                    const float *lay_gptq_g = use_gptq ? (nvfp4_scales.gptq_g.data() + (size_t)il * (size_t)D * (size_t)D) : nullptr;
                    #pragma omp parallel for schedule(static)
                    for (int e = 0; e < E; e++) {
                        size_t r = (size_t)(e / EL);
                        size_t le = (size_t)(e % EL);
                        const uint16_t *s_gu = gu_u16 + (size_t)e * (size_t)(2 * FF) * (size_t)D;
                        uint16_t *d_gu = gu_sh_bf16[r].data() + (size_t)il * gu_layer_shard + le * (size_t)(2 * FF) * (size_t)D;
                        const uint16_t *s_dn = dn_u16 + (size_t)e * (size_t)D * (size_t)FF;
                        uint16_t *d_dn = dn_sh_bf16[r].data() + (size_t)il * dn_layer_shard + le * (size_t)D * (size_t)FF;
                        const float *exp_mid_rms = lay_mid_base ? (lay_mid_base + (size_t)e * (size_t)FF) : nullptr;
                        std::vector<int32_t> exp_dn_perm;
                        std::vector<float> exp_dn_g;
                        if (use_dn_gptq) {
                            exp_dn_perm.resize((size_t)FF);
                            exp_dn_g.resize((size_t)FF * (size_t)FF);
                            nvfp4_scales.unpack_dn_gptq(il, e, exp_dn_perm.data(), exp_dn_g.data());
                        }
                        nvfp4_quantize_expert_pair_calibrated(
                            s_gu, d_gu, s_dn, d_dn, FF, D, lay_in_rms, exp_mid_rms,
                            lay_perm, lay_gptq_g,
                            use_dn_gptq ? exp_dn_perm.data() : nullptr,
                            use_dn_gptq ? exp_dn_g.data() : nullptr,
                            cli.nvfp4_gptq_scale, cli.nvfp4_dn_gptq_scale);
                    }
                } else {
                    #pragma omp parallel for schedule(static)
                    for (size_t r = 0; r < exec_devs; r++) {
                        memcpy(gu_sh_bf16[r].data() + (size_t)il * gu_layer_shard,
                               gu_u16 + r * gu_layer_shard, gu_layer_shard * sizeof(uint16_t));
                        memcpy(dn_sh_bf16[r].data() + (size_t)il * dn_layer_shard,
                               dn_u16 + r * dn_layer_shard, dn_layer_shard * sizeof(uint16_t));
                    }
                }
                /* Pre-transpose each expert [Out, In] -> [In, Out] on host so TPU MXU dot_general &
                   chlo.ragged_dot contract directly in HBM with 0.00 MB runtime transpose temp! */
                #pragma omp parallel
                {
                    if (mq > 0) {
                        std::vector<uint8_t> t_gu((size_t)(2 * FF) * (size_t)D);
                        std::vector<uint8_t> t_dn((size_t)D * (size_t)FF);
                        #pragma omp for schedule(static)
                        for (int ge = 0; ge < (int)exec_devs * EL; ge++) {
                            int r = ge / EL, le = ge % EL;
                            uint8_t *p_gu = gu_sh_q[r].data() + (size_t)il * gu_q_layer_bytes + (size_t)le * (size_t)(2 * FF) * (size_t)D;
                            for (int ro = 0; ro < 2 * FF; ro++)
                                for (int co = 0; co < D; co++)
                                    t_gu[(size_t)co * (size_t)(2 * FF) + (size_t)ro] = p_gu[(size_t)ro * (size_t)D + (size_t)co];
                            memcpy(p_gu, t_gu.data(), t_gu.size());

                            uint8_t *p_dn = dn_sh_q[r].data() + (size_t)il * dn_q_layer_bytes + (size_t)le * (size_t)D * (size_t)FF;
                            for (int ro = 0; ro < D; ro++)
                                for (int co = 0; co < FF; co++)
                                    t_dn[(size_t)co * (size_t)D + (size_t)ro] = p_dn[(size_t)ro * (size_t)FF + (size_t)co];
                            memcpy(p_dn, t_dn.data(), t_dn.size());
                        }
                    } else {
                        std::vector<uint16_t> t_gu((size_t)(2 * FF) * (size_t)D);
                        std::vector<uint16_t> t_dn((size_t)D * (size_t)FF);
                        #pragma omp for schedule(static)
                        for (int ge = 0; ge < (int)exec_devs * EL; ge++) {
                            int r = ge / EL, le = ge % EL;
                            uint16_t *p_gu = gu_sh_bf16[r].data() + (size_t)il * gu_layer_shard + (size_t)le * (size_t)(2 * FF) * (size_t)D;
                            for (int ro = 0; ro < 2 * FF; ro++)
                                for (int co = 0; co < D; co++)
                                    t_gu[(size_t)co * (size_t)(2 * FF) + (size_t)ro] = p_gu[(size_t)ro * (size_t)D + (size_t)co];
                            memcpy(p_gu, t_gu.data(), t_gu.size() * sizeof(uint16_t));

                            uint16_t *p_dn = dn_sh_bf16[r].data() + (size_t)il * dn_layer_shard + (size_t)le * (size_t)D * (size_t)FF;
                            for (int ro = 0; ro < D; ro++)
                                for (int co = 0; co < FF; co++)
                                    t_dn[(size_t)co * (size_t)D + (size_t)ro] = p_dn[(size_t)ro * (size_t)FF + (size_t)co];
                            memcpy(p_dn, t_dn.data(), t_dn.size() * sizeof(uint16_t));
                        }
                    }
                }
            }
            int64_t drw[3] = { L, E, D }, dgu[4] = { L, EL, D, 2 * FF }, ddn[4] = { L, EL, FF, D };
            int64_t dshgt[3] = { L, 1, D }, dshf[3] = { L, SF, D }, dshd[3] = { L, D, SF };
            if (pt_upload_replicated(exec_devs, rw.data(), PJRT_Buffer_Type_F32, drw, 3, &wt[31]) != PT_OK) return false;
            if (mq > 0) {
                std::vector<const void *> gu_ptrs(exec_devs), dn_ptrs(exec_devs), gsc_ptrs(exec_devs), dsc_ptrs(exec_devs);
                for (size_t r = 0; r < exec_devs; r++) {
                    gu_ptrs[r] = gu_sh_q[r].data(); dn_ptrs[r] = dn_sh_q[r].data();
                    gsc_ptrs[r] = gu_sc_sh[r].data(); dsc_ptrs[r] = dn_sc_sh[r].data();
                }
                PJRT_Buffer_Type qdt = (mq == 2) ? PJRT_Buffer_Type_S4 : ((mq == 3) ? PJRT_Buffer_Type_F8E4M3FN : PJRT_Buffer_Type_S8);
                if (!upload_sharded_parallel(gu_ptrs.data(), qdt, dgu, 4, &wt[32])) return false;
                if (!upload_sharded_parallel(dn_ptrs.data(), qdt, ddn, 4, &wt[33])) return false;
                if (mq == 2) {
                    int64_t dgsc4[4] = { L, EL, 2 * FF, D / 128 }, ddsc4[4] = { L, EL, D, FF / 128 };
                    if (!upload_sharded_parallel(gsc_ptrs.data(), PJRT_Buffer_Type_F32, dgsc4, 4, &wt[42])) return false;
                    if (!upload_sharded_parallel(dsc_ptrs.data(), PJRT_Buffer_Type_F32, ddsc4, 4, &wt[43])) return false;
                } else {
                    int64_t dgsc3[3] = { L, EL, 2 * FF }, ddsc3[3] = { L, EL, D };
                    if (!upload_sharded_parallel(gsc_ptrs.data(), PJRT_Buffer_Type_F32, dgsc3, 3, &wt[42])) return false;
                    if (!upload_sharded_parallel(dsc_ptrs.data(), PJRT_Buffer_Type_F32, ddsc3, 3, &wt[43])) return false;
                }
            } else {
                std::vector<const void *> gu_ptrs(exec_devs), dn_ptrs(exec_devs);
                for (size_t r = 0; r < exec_devs; r++) { gu_ptrs[r] = gu_sh_bf16[r].data(); dn_ptrs[r] = dn_sh_bf16[r].data(); }
                if (!upload_sharded_parallel(gu_ptrs.data(), PJRT_Buffer_Type_BF16, dgu, 4, &wt[32])) return false;
                if (!upload_sharded_parallel(dn_ptrs.data(), PJRT_Buffer_Type_BF16, ddn, 4, &wt[33])) return false;
                if (nvfp4_modelopt_loaded) modelopt_nvfp4.close();
            }
            if (pt_upload_replicated(exec_devs, shgt.data(), PJRT_Buffer_Type_BF16, dshgt, 3, &wt[34]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, shg.data(), PJRT_Buffer_Type_BF16, dshf, 3, &wt[35]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, shu.data(), PJRT_Buffer_Type_BF16, dshf, 3, &wt[36]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, shd.data(), PJRT_Buffer_Type_BF16, dshd, 3, &wt[37]) != PT_OK) return false;
        }

        /* wt[38..41]: Final HC collapse + TP-sharded LM head */
        {
            char nm[256];
            std::vector<float> ohn((size_t)H * D);
            std::vector<uint16_t> ohd((size_t)LR * HD), ohu((size_t)HD * LR);
            snprintf(nm, sizeof(nm), "%shyper_connection_mixer.hc_norm.weight", pfx);
            if (!load_tensor_f32_into(idx, nm, ohn.size(), ohn.data(), norm_bias)) return false;
            snprintf(nm, sizeof(nm), "%shyper_connection_mixer.input_mix_weight_down.weight", pfx);
            if (!load_tensor_bf16_into(idx, nm, ohd.size(), ohd.data())) return false;
            snprintf(nm, sizeof(nm), "%shyper_connection_mixer.input_mix_weight_up.weight", pfx);
            if (!load_tensor_bf16_into(idx, nm, ohu.size(), ohu.data())) return false;
            int64_t dn[2] = { H, D }, ddn[2] = { LR, HD }, dup[2] = { HD, LR };
            if (pt_upload_replicated(exec_devs, ohn.data(), PJRT_Buffer_Type_F32, dn, 2, &wt[38]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, ohd.data(), PJRT_Buffer_Type_BF16, ddn, 2, &wt[39]) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, ohu.data(), PJRT_Buffer_Type_BF16, dup, 2, &wt[40]) != PT_OK) return false;

            const void *lm_ptr = nullptr;
            const PtQwen4TensorEntry *te_lm = pt_qwen4_index_find(&idx, "lm_head.weight", &lm_ptr);
            if (!te_lm || !lm_ptr || te_lm->st_dtype != PT_Q4_ST_BF16) {
                fprintf(stderr, "[q4-serve] Missing BF16 lm_head.weight\n"); return false;
            }
            std::vector<const void *> lm_ptrs(exec_devs);
            const uint16_t *lm_u16 = (const uint16_t *)lm_ptr;
            for (size_t r = 0; r < exec_devs; r++) lm_ptrs[r] = lm_u16 + r * (size_t)VL * (size_t)D;
            int64_t dlm[2] = { VL, D };
            if (pt_upload_sharded(exec_devs, lm_ptrs.data(), PJRT_Buffer_Type_BF16, dlm, 2, &wt[41]) != PT_OK) return false;
        }

        /* 7. Allocate & zero-init the 5 donated HBM state buffers ONCE! */
        {
            const int BM = (int)cfg.max_slots;
            const int PH = (PK - 1) * (int)cfg.ple_ngram;
            const int GH = GK - 1;
            const int HKV_full = (int)cfg.qsa_kv_heads;
            const int HKV_loc = use_tp ? ((HKV_full >= R_ATTN) ? (HKV_full / R_ATTN) : 1) : HKV_full;
            int64_t d_ple[3] = { BM, PH, HD };
            int64_t d_gc[4]  = { LG, BM, GH, CD_loc };
            int64_t d_gs[5]  = { LG, BM, HV_loc, GD, GD };
            int64_t d_kv[5]  = { LQ, BM, HKV_loc, CTX, AD };
            std::vector<float> z_ple((size_t)BM * PH * HD, 0.0f);
            std::vector<float> z_gc((size_t)LG * BM * GH * CD_loc, 0.0f);
            std::vector<float> z_gs((size_t)LG * BM * HV_loc * GD * GD, 0.0f);
            std::vector<uint16_t> z_kv((size_t)LQ * BM * HKV_loc * CTX * AD, 0);
            if (!upload_replicated_parallel(z_ple.data(), PJRT_Buffer_Type_F32, d_ple, 3, &st_ple_hist)) return false;
            if (!upload_replicated_parallel(z_gc.data(), PJRT_Buffer_Type_F32, d_gc, 4, &st_gdn_conv)) return false;
            if (!upload_replicated_parallel(z_gs.data(), PJRT_Buffer_Type_F32, d_gs, 5, &st_gdn_s)) return false;
            if (!upload_replicated_parallel(z_kv.data(), PJRT_Buffer_Type_BF16, d_kv, 5, &st_qsa_k)) return false;
            if (!upload_replicated_parallel(z_kv.data(), PJRT_Buffer_Type_BF16, d_kv, 5, &st_qsa_v)) return false;

            /* 7b. Allocate G1 on-device s8 prefix ring buffers in spare HBM */
            if (g1_slots > 0) {
                int64_t dg_ple[3] = { g1_slots, PH, HD };
                int64_t dg_gc[4]  = { g1_slots, LG, GH, CD_loc };
                int64_t dg_gs[5]  = { g1_slots, LG, HV_loc, GD, GD };
                int64_t dg_kq[5]  = { g1_slots, LQ, HKV_loc, CTX, AD };
                int64_t dg_ks[4]  = { g1_slots, LQ, HKV_loc, CTX };
                std::vector<float> gp((size_t)g1_slots * PH * HD, 0.0f);
                std::vector<float> ggc((size_t)g1_slots * LG * GH * CD_loc, 0.0f);
                std::vector<float> ggs((size_t)g1_slots * LG * HV_loc * GD * GD, 0.0f);
                std::vector<int8_t> gkq((size_t)g1_slots * LQ * HKV_loc * CTX * AD, 0);
                std::vector<float> gks((size_t)g1_slots * LQ * HKV_loc * CTX, 1e-8f);
                if (!upload_replicated_parallel(gp.data(), PJRT_Buffer_Type_F32, dg_ple, 3, &g1_ple) ||
                    !upload_replicated_parallel(ggc.data(), PJRT_Buffer_Type_F32, dg_gc, 4, &g1_gc) ||
                    !upload_replicated_parallel(ggs.data(), PJRT_Buffer_Type_F32, dg_gs, 5, &g1_gs) ||
                    !upload_replicated_parallel(gkq.data(), PJRT_Buffer_Type_S8, dg_kq, 5, &g1_qk_q8) ||
                    !upload_replicated_parallel(gks.data(), PJRT_Buffer_Type_F32, dg_ks, 4, &g1_qk_sc) ||
                    !upload_replicated_parallel(gkq.data(), PJRT_Buffer_Type_S8, dg_kq, 5, &g1_qv_q8) ||
                    !upload_replicated_parallel(gks.data(), PJRT_Buffer_Type_F32, dg_ks, 4, &g1_qv_sc)) {
                    fprintf(stderr, "[q4-serve] Failed allocating G1 prefix ring (%d slots): %s\n", g1_slots, pt_log());
                    return false;
                }
                int64_t per_g1_bytes = (int64_t)PH * HD * 4LL +
                    (int64_t)LG * GH * CD_loc * 4LL +
                    (int64_t)LG * HV_loc * GD * GD * 4LL +
                    2LL * ((int64_t)LQ * HKV_loc * CTX * AD * 1LL + (int64_t)LQ * HKV_loc * CTX * 4LL);
                prefix_pool.configure(g1_slots, per_g1_bytes, cli.prefix_g2_mb, cli.zdr_mode, cli.prefix_ttl_sec);
                fprintf(stderr, "[q4-serve] Initialized G1/G2 salted prefix pool: G1=%d slots (%.1f MiB/slot/chip), G2=%lld MiB RAM, zdr=%d, ttl=%ds\n",
                        g1_slots, (double)per_g1_bytes / 1048576.0, (long long)cli.prefix_g2_mb,
                        (int)cli.zdr_mode, (int)(prefix_pool.effective_ttl_ms() / 1000LL));
            }
        }

        /* 7c. Initialize Dynamic Per-Slot LoRA Cartridge Bank in HBM */
        if (cfg.lora_bank_k > 0) {
            init_lora_bank_host_storage();
            int max_live_slot = (cli.enable_v2_interleave && v2_staging_slot > 0) ? v2_staging_slot : (int)cfg.lora_bank_k;
            int next_slot = 1;
            for (const auto &kv : cli.lora_cartridges) {
                if (next_slot >= max_live_slot) break;
                std::string cerr;
                if (!register_lora_cartridge(next_slot, kv.first, kv.second, -1.0, cerr, false)) {
                    fprintf(stderr, "[q4-serve] Failed preloading --lora-cartridge %s=%s: %s\n",
                            kv.first.c_str(), kv.second.c_str(), cerr.c_str());
                    return false;
                }
                fprintf(stderr, "[q4-serve] Preloaded LoRA cartridge slot %d: name=%s path=%s pairs=%d rank=%d\n",
                        next_slot, lora_bank_slots[(size_t)next_slot].name.c_str(),
                        lora_bank_slots[(size_t)next_slot].path.c_str(),
                        lora_bank_slots[(size_t)next_slot].pairs, lora_bank_slots[(size_t)next_slot].rank);
                next_slot++;
            }
            if (cli.enable_v2_interleave && v2_staging_slot > 0) {
                if (!init_v2_interleave_buffers_and_data()) {
                    fprintf(stderr, "[q4-serve] Failed initializing IE-20 V2 co-resident LoRA AdamW buffers: %s\n", pt_log());
                    return false;
                }
            }
            if (!upload_lora_bank_buffers()) {
                fprintf(stderr, "[q4-serve] Failed uploading LoRA cartridge bank to TPU HBM: %s\n", pt_log());
                return false;
            }
        }

        /* 7d. RC-08 + IE-19: Allocate speculative snapshot ring (stride 4 or 8) + upload DFlash2 & blk.40 MTP */
        if (spec_slots > 0) {
            const int BM = (int)cfg.max_slots;
            const int S4 = spec_slots * spec_stride;
            const int PH = (PK - 1) * (int)cfg.ple_ngram;
            const int GH = GK - 1;
            const int HQ_full = (int)cfg.qsa_heads, HKV_full = (int)cfg.qsa_kv_heads;
            const int QD_full = HQ_full * AD, KVD_full = HKV_full * AD;
            const int HQ_loc = HQ_full / R_ATTN;
            const int HKV_loc = use_tp ? ((HKV_full >= R_ATTN) ? (HKV_full / R_ATTN) : 1) : HKV_full;
            const int QD_loc = HQ_loc * AD, KVD_loc = HKV_loc * AD;

            int64_t d_hn[3] = { BM, H, D };
            int64_t d_sple[3] = { S4, PH, HD };
            int64_t d_sgc[4]  = { LG, S4, GH, CD_loc };
            int64_t d_sgs[5]  = { LG, S4, HV_loc, GD, GD };
            int64_t d_sh[3]   = { S4, H, D };
            std::vector<uint16_t> z_hn((size_t)BM * H * D, 0);
            std::vector<float> z_sple((size_t)S4 * PH * HD, 0.0f);
            std::vector<float> z_sgc((size_t)LG * S4 * GH * CD_loc, 0.0f);
            std::vector<float> z_sgs((size_t)LG * S4 * HV_loc * GD * GD, 0.0f);
            std::vector<uint16_t> z_sh((size_t)S4 * H * D, 0);
            if (!upload_replicated_parallel(z_hn.data(), PJRT_Buffer_Type_BF16, d_hn, 3, &st_h_nextn) ||
                !upload_replicated_parallel(z_sple.data(), PJRT_Buffer_Type_F32, d_sple, 3, &spec_ple) ||
                !upload_replicated_parallel(z_sgc.data(), PJRT_Buffer_Type_F32, d_sgc, 4, &spec_gc) ||
                !upload_replicated_parallel(z_sgs.data(), PJRT_Buffer_Type_F32, d_sgs, 5, &spec_gs) ||
                !upload_replicated_parallel(z_sh.data(), PJRT_Buffer_Type_BF16, d_sh, 3, &spec_h)) {
                fprintf(stderr, "[q4-serve] Failed allocating IE-19 speculative state ring: %s\n", pt_log());
                return false;
            }

            if (has_mtp) {
                /* Vocab-sharded embed_tokens [VL, D] bf16 */
                std::vector<std::vector<uint16_t>> emb_sh(exec_devs);
                std::vector<const void *> emb_ptrs(exec_devs);
                if (tok_emb_dt == PT_Q4_ST_BF16) {
                    const uint16_t *e_u16 = (const uint16_t *)tok_emb_ptr;
                    for (size_t r = 0; r < exec_devs; r++) emb_ptrs[r] = e_u16 + r * (size_t)VL * (size_t)D;
                } else {
                    const float *e_f32 = (const float *)tok_emb_ptr;
                    for (size_t r = 0; r < exec_devs; r++) {
                        emb_sh[r].resize((size_t)VL * D);
                        for (size_t i = 0; i < (size_t)VL * D; i++) {
                            emb_sh[r][i] = q4_f32_to_bf16(e_f32[r * (size_t)VL * D + i]);
                        }
                        emb_ptrs[r] = emb_sh[r].data();
                    }
                }
                int64_t demb[2] = { VL, D };
                if (pt_upload_sharded(exec_devs, emb_ptrs.data(), PJRT_Buffer_Type_BF16, demb, 2, &b_tok_emb_sh) != PT_OK) {
                    fprintf(stderr, "[q4-serve] Failed uploading sharded tok_emb_sh for MTP: %s\n", pt_log());
                    return false;
                }

                /* MTP KV caches [spec_slots, HKV_loc, CTX, AD] bf16 */
                int64_t d_mkv[4] = { spec_slots, HKV_loc, CTX, AD };
                std::vector<uint16_t> z_mkv((size_t)spec_slots * HKV_loc * CTX * AD, 0);
                if (!upload_replicated_parallel(z_mkv.data(), PJRT_Buffer_Type_BF16, d_mkv, 4, &mtp_k_cache) ||
                    !upload_replicated_parallel(z_mkv.data(), PJRT_Buffer_Type_BF16, d_mkv, 4, &mtp_v_cache)) {
                    fprintf(stderr, "[q4-serve] Failed allocating MTP KV cache: %s\n", pt_log());
                    return false;
                }

                /* Load blk.40 mtp.* weights */
                const char *mp = mtp_pfx.c_str();
                char nm[256];
                auto up_f32 = [&](int wi, const char *suf, const int64_t *dims, int nd, size_t n, float bias) -> bool {
                    std::vector<float> buf(n);
                    snprintf(nm, sizeof(nm), "%s%s", mp, suf);
                    if (!load_tensor_f32_into(idx, nm, n, buf.data(), bias)) return false;
                    return pt_upload_replicated(exec_devs, buf.data(), PJRT_Buffer_Type_F32, dims, nd, &mtp_wt[wi]) == PT_OK;
                };
                auto up_bf16 = [&](int wi, const char *suf, const int64_t *dims, int nd, size_t n) -> bool {
                    std::vector<uint16_t> buf(n);
                    snprintf(nm, sizeof(nm), "%s%s", mp, suf);
                    if (!load_tensor_bf16_into(idx, nm, n, buf.data())) return false;
                    return pt_upload_replicated(exec_devs, buf.data(), PJRT_Buffer_Type_BF16, dims, nd, &mtp_wt[wi]) == PT_OK;
                };
                int64_t d_d1[1] = { D }, d_hd2[2] = { H, D }, d_dd[2] = { D, D };
                int64_t d_dn[2] = { LR, HD }, d_up[2] = { HD, LR }, d_inj[2] = { H, HD }, d_ad[1] = { AD };
                if (!up_f32(MTP_W_ENORM, "mtp.pre_fc_norm_embedding.weight", d_d1, 1, (size_t)D, norm_bias) ||
                    !up_f32(MTP_W_HNORM, "mtp.pre_fc_norm_hidden.weight", d_hd2, 2, (size_t)HD, norm_bias) ||
                    !up_bf16(MTP_W_FC_EMB, "mtp.fc_embedding.weight", d_dd, 2, (size_t)D * D) ||
                    !up_bf16(MTP_W_FC_HID, "mtp.fc_hidden.weight", d_dd, 2, (size_t)D * D) ||
                    !up_f32(MTP_W_AHC_NORM, "mtp.layers.0.attn_hyper_connection.hc_norm.weight", d_hd2, 2, (size_t)HD, norm_bias) ||
                    !up_bf16(MTP_W_AHC_DN, "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", d_dn, 2, (size_t)LR * HD) ||
                    !up_bf16(MTP_W_AHC_UP, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", d_up, 2, (size_t)HD * LR) ||
                    !up_bf16(MTP_W_AHC_INJ, "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", d_inj, 2, (size_t)H * HD) ||
                    !up_f32(MTP_W_MHC_NORM, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", d_hd2, 2, (size_t)HD, norm_bias) ||
                    !up_bf16(MTP_W_MHC_DN, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", d_dn, 2, (size_t)LR * HD) ||
                    !up_bf16(MTP_W_MHC_UP, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", d_up, 2, (size_t)HD * LR) ||
                    !up_bf16(MTP_W_MHC_INJ, "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", d_inj, 2, (size_t)H * HD) ||
                    !up_f32(MTP_W_QNORM, "mtp.layers.0.self_attn.q_norm.weight", d_ad, 1, (size_t)AD, norm_bias) ||
                    !up_f32(MTP_W_KNORM, "mtp.layers.0.self_attn.k_norm.weight", d_ad, 1, (size_t)AD, norm_bias) ||
                    !up_f32(MTP_W_OHC_NORM, "mtp.hyper_connection_mixer.hc_norm.weight", d_hd2, 2, (size_t)HD, norm_bias) ||
                    !up_bf16(MTP_W_OHC_DN, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", d_dn, 2, (size_t)LR * HD) ||
                    !up_bf16(MTP_W_OHC_UP, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", d_up, 2, (size_t)HD * LR)) {
                    fprintf(stderr, "[q4-serve] Failed loading MTP dense/HC weights\n");
                    return false;
                }

                /* TP=8 sharded MTP QSA weights */
                std::vector<uint16_t> fq((size_t)2 * QD_full * D), fk((size_t)KVD_full * D), fv((size_t)KVD_full * D), fo((size_t)D * QD_full);
                snprintf(nm, sizeof(nm), "%smtp.layers.0.self_attn.q_proj.weight", mp);
                if (!load_tensor_bf16_into(idx, nm, fq.size(), fq.data())) return false;
                snprintf(nm, sizeof(nm), "%smtp.layers.0.self_attn.k_proj.weight", mp);
                if (!load_tensor_bf16_into(idx, nm, fk.size(), fk.data())) return false;
                snprintf(nm, sizeof(nm), "%smtp.layers.0.self_attn.v_proj.weight", mp);
                if (!load_tensor_bf16_into(idx, nm, fv.size(), fv.data())) return false;
                snprintf(nm, sizeof(nm), "%smtp.layers.0.self_attn.o_proj.weight", mp);
                if (!load_tensor_bf16_into(idx, nm, fo.size(), fo.data())) return false;

                std::vector<std::vector<uint16_t>> sq(R_ATTN), sk(R_ATTN), sv(R_ATTN), so(R_ATTN);
                for (int r = 0; r < R_ATTN; r++) {
                    sq[r].resize((size_t)2 * QD_loc * D);
                    sk[r].resize((size_t)KVD_loc * D);
                    sv[r].resize((size_t)KVD_loc * D);
                    so[r].resize((size_t)D * QD_loc);
                    memcpy(sq[r].data(), fq.data() + (size_t)r * (2 * QD_loc) * D, (size_t)(2 * QD_loc) * D * sizeof(uint16_t));
                    int kv_start = (HKV_full >= R_ATTN) ? (r * HKV_loc) : (r / (R_ATTN / HKV_full));
                    memcpy(sk[r].data(), fk.data() + (size_t)(kv_start * AD) * D, (size_t)KVD_loc * D * sizeof(uint16_t));
                    memcpy(sv[r].data(), fv.data() + (size_t)(kv_start * AD) * D, (size_t)KVD_loc * D * sizeof(uint16_t));
                    for (int d = 0; d < D; d++) {
                        memcpy(so[r].data() + (size_t)d * QD_loc, fo.data() + (size_t)d * QD_full + (size_t)(r * QD_loc), (size_t)QD_loc * sizeof(uint16_t));
                    }
                }
                auto up_tp_bf16 = [&](int wi, const std::vector<std::vector<uint16_t>> &sh, const int64_t *dims) -> bool {
                    if (!use_tp) return pt_upload_replicated(exec_devs, sh[0].data(), PJRT_Buffer_Type_BF16, dims, 2, &mtp_wt[wi]) == PT_OK;
                    std::vector<const void *> ptrs(exec_devs);
                    for (size_t r = 0; r < exec_devs; r++) ptrs[r] = sh[r].data();
                    return pt_upload_sharded(exec_devs, ptrs.data(), PJRT_Buffer_Type_BF16, dims, 2, &mtp_wt[wi]) == PT_OK;
                };
                int64_t dmq[2] = { 2 * QD_loc, D }, dmkv[2] = { KVD_loc, D }, dmo[2] = { D, QD_loc };
                if (!up_tp_bf16(MTP_W_Q, sq, dmq) || !up_tp_bf16(MTP_W_K, sk, dmkv) ||
                    !up_tp_bf16(MTP_W_V, sv, dmkv) || !up_tp_bf16(MTP_W_O, so, dmo)) {
                    fprintf(stderr, "[q4-serve] Failed uploading MTP TP QSA weights\n");
                    return false;
                }

                /* EP=8 sharded MTP MoE weights (matching trunk moe_int8 / nvfp4 / bf16!) */
                int64_t dmr[3] = { 1, E, D }, dmshgt[3] = { 1, 1, D }, dmshf[3] = { 1, SF, D }, dmshd[3] = { 1, D, SF };
                if (!up_f32(MTP_W_ROUTER, "mtp.layers.0.mlp.gate.weight", dmr, 3, (size_t)E * D, 0.0f) ||
                    !up_bf16(MTP_W_SH_GATE, "mtp.layers.0.mlp.shared_expert_gate.weight", dmshgt, 3, (size_t)D) ||
                    !up_bf16(MTP_W_SH_G, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", dmshf, 3, (size_t)SF * D) ||
                    !up_bf16(MTP_W_SH_U, "mtp.layers.0.mlp.shared_expert.up_proj.weight", dmshf, 3, (size_t)SF * D) ||
                    !up_bf16(MTP_W_SH_D, "mtp.layers.0.mlp.shared_expert.down_proj.weight", dmshd, 3, (size_t)D * SF)) {
                    fprintf(stderr, "[q4-serve] Failed uploading MTP router/shared expert weights\n");
                    return false;
                }
                const void *mgu_ptr = nullptr, *mdn_ptr = nullptr;
                snprintf(nm, sizeof(nm), "%smtp.layers.0.mlp.experts.gate_up_proj", mp);
                const PtQwen4TensorEntry *te_mgu = pt_qwen4_index_find(&idx, nm, &mgu_ptr);
                snprintf(nm, sizeof(nm), "%smtp.layers.0.mlp.experts.down_proj", mp);
                const PtQwen4TensorEntry *te_mdn = pt_qwen4_index_find(&idx, nm, &mdn_ptr);
                if (!te_mgu || !mgu_ptr || !te_mdn || !mdn_ptr ||
                    te_mgu->st_dtype != PT_Q4_ST_BF16 || te_mdn->st_dtype != PT_Q4_ST_BF16) {
                    fprintf(stderr, "[q4-serve] Missing BF16 MTP MoE experts\n");
                    return false;
                }
                const uint16_t *mgu_u16 = (const uint16_t *)mgu_ptr;
                const uint16_t *mdn_u16 = (const uint16_t *)mdn_ptr;
                int64_t dmgu[4] = { 1, EL, D, 2 * FF }, dmdn[4] = { 1, EL, FF, D };
                const int mmq = (cfg.moe_quant > 0) ? (int)cfg.moe_quant : (cfg.moe_int8 ? 1 : 0);
                if (mmq > 0) {
                    const int gu_rpd = EL * (2 * FF), dn_rpd = EL * D;
                    const size_t gu_qb = (size_t)gu_rpd * (size_t)D;
                    const size_t dn_qb = (size_t)dn_rpd * (size_t)FF;
                    const size_t gu_scn = (size_t)gu_rpd * (size_t)((mmq == 2) ? (D / 128) : 1);
                    const size_t dn_scn = (size_t)dn_rpd * (size_t)((mmq == 2) ? (FF / 128) : 1);
                    std::vector<std::vector<uint8_t>> mgu_q(exec_devs), mdn_q(exec_devs);
                    std::vector<std::vector<float>> mgu_sc(exec_devs), mdn_sc(exec_devs);
                    for (size_t r = 0; r < exec_devs; r++) {
                        mgu_q[r].resize(gu_qb);
                        mdn_q[r].resize(dn_qb);
                        mgu_sc[r].resize(gu_scn);
                        mdn_sc[r].resize(dn_scn);
                    }
                    if (mmq == 2) {
                        const int gu_re = 2 * FF, dn_re = D;
                        #pragma omp parallel for schedule(static)
                        for (int ge = 0; ge < (int)exec_devs * EL; ge++) {
                            int r = ge / EL, le = ge % EL;
                            pack_moe_s4_expert_awq(
                                mgu_u16 + (size_t)ge * (size_t)gu_re * (size_t)D, gu_re, D,
                                (int8_t *)(mgu_q[r].data() + (size_t)le * (size_t)gu_re * (size_t)D),
                                mgu_sc[r].data() + (size_t)le * (size_t)gu_re * (size_t)(D / 128));
                            pack_moe_s4_expert_awq(
                                mdn_u16 + (size_t)ge * (size_t)dn_re * (size_t)FF, dn_re, FF,
                                (int8_t *)(mdn_q[r].data() + (size_t)le * (size_t)dn_re * (size_t)FF),
                                mdn_sc[r].data() + (size_t)le * (size_t)dn_re * (size_t)(FF / 128));
                        }
                    } else {
                        #pragma omp parallel for schedule(static)
                        for (int rr = 0; rr < (int)exec_devs * gu_rpd; rr++) {
                            int r = rr / gu_rpd, row = rr % gu_rpd;
                            const uint16_t *src = mgu_u16 + ((size_t)r * gu_rpd + (size_t)row) * (size_t)D;
                            if (mmq == 3) {
                                pack_moe_fp8_row(src, D, mgu_q[r].data() + (size_t)row * D, mgu_sc[r][(size_t)row]);
                            } else {
                                int8_t *dq = (int8_t *)(mgu_q[r].data() + (size_t)row * (size_t)D);
                                float mx = 0.0f;
                                for (int c = 0; c < D; c++) { float av = fabsf(q4_bf16_to_f32(src[c])); if (av > mx) mx = av; }
                                float sc = (mx > 1e-12f) ? (mx / 127.0f) : (1.0f / 127.0f), inv_sc = 1.0f / sc;
                                mgu_sc[r][(size_t)row] = sc;
                                for (int c = 0; c < D; c++) {
                                    int qv = (int)lrintf(q4_bf16_to_f32(src[c]) * inv_sc);
                                    dq[c] = (int8_t)(qv < -127 ? -127 : (qv > 127 ? 127 : qv));
                                }
                            }
                        }
                        #pragma omp parallel for schedule(static)
                        for (int rr = 0; rr < (int)exec_devs * dn_rpd; rr++) {
                            int r = rr / dn_rpd, row = rr % dn_rpd;
                            const uint16_t *src = mdn_u16 + ((size_t)r * dn_rpd + (size_t)row) * (size_t)FF;
                            if (mmq == 3) {
                                pack_moe_fp8_row(src, FF, mdn_q[r].data() + (size_t)row * FF, mdn_sc[r][(size_t)row]);
                            } else {
                                int8_t *dq = (int8_t *)(mdn_q[r].data() + (size_t)row * (size_t)FF);
                                float mx = 0.0f;
                                for (int c = 0; c < FF; c++) { float av = fabsf(q4_bf16_to_f32(src[c])); if (av > mx) mx = av; }
                                float sc = (mx > 1e-12f) ? (mx / 127.0f) : (1.0f / 127.0f), inv_sc = 1.0f / sc;
                                mdn_sc[r][(size_t)row] = sc;
                                for (int c = 0; c < FF; c++) {
                                    int qv = (int)lrintf(q4_bf16_to_f32(src[c]) * inv_sc);
                                    dq[c] = (int8_t)(qv < -127 ? -127 : (qv > 127 ? 127 : qv));
                                }
                            }
                        }
                    }
                    #pragma omp parallel
                    {
                        std::vector<uint8_t> t_gu((size_t)(2 * FF) * (size_t)D);
                        std::vector<uint8_t> t_dn((size_t)D * (size_t)FF);
                        #pragma omp for schedule(static)
                        for (int ge = 0; ge < (int)exec_devs * EL; ge++) {
                            int r = ge / EL, le = ge % EL;
                            uint8_t *p_gu = mgu_q[r].data() + (size_t)le * (size_t)(2 * FF) * (size_t)D;
                            for (int ro = 0; ro < 2 * FF; ro++)
                                for (int co = 0; co < D; co++)
                                    t_gu[(size_t)co * (size_t)(2 * FF) + (size_t)ro] = p_gu[(size_t)ro * (size_t)D + (size_t)co];
                            memcpy(p_gu, t_gu.data(), t_gu.size());

                            uint8_t *p_dn = mdn_q[r].data() + (size_t)le * (size_t)D * (size_t)FF;
                            for (int ro = 0; ro < D; ro++)
                                for (int co = 0; co < FF; co++)
                                    t_dn[(size_t)co * (size_t)D + (size_t)ro] = p_dn[(size_t)ro * (size_t)FF + (size_t)co];
                            memcpy(p_dn, t_dn.data(), t_dn.size());
                        }
                    }
                    std::vector<const void *> pgu(exec_devs), pdn(exec_devs), pgsc(exec_devs), pdsc(exec_devs);
                    for (size_t r = 0; r < exec_devs; r++) {
                        pgu[r] = mgu_q[r].data(); pdn[r] = mdn_q[r].data();
                        pgsc[r] = mgu_sc[r].data(); pdsc[r] = mdn_sc[r].data();
                    }
                    PJRT_Buffer_Type qdt = (mmq == 2) ? PJRT_Buffer_Type_S4 : ((mmq == 3) ? PJRT_Buffer_Type_F8E4M3FN : PJRT_Buffer_Type_S8);
                    bool mok = upload_sharded_parallel(pgu.data(), qdt, dmgu, 4, &mtp_wt[MTP_W_EXP_GU]) &&
                               upload_sharded_parallel(pdn.data(), qdt, dmdn, 4, &mtp_wt[MTP_W_EXP_DN]);
                    if (mok) {
                        if (mmq == 2) {
                            int64_t dmgsc4[4] = { 1, EL, 2 * FF, D / 128 }, dmdsc4[4] = { 1, EL, D, FF / 128 };
                            mok = upload_sharded_parallel(pgsc.data(), PJRT_Buffer_Type_F32, dmgsc4, 4, &mtp_wt[MTP_W_EXP_GU_SC]) &&
                                  upload_sharded_parallel(pdsc.data(), PJRT_Buffer_Type_F32, dmdsc4, 4, &mtp_wt[MTP_W_EXP_DN_SC]);
                        } else {
                            int64_t dmgsc3[3] = { 1, EL, 2 * FF }, dmdsc3[3] = { 1, EL, D };
                            mok = upload_sharded_parallel(pgsc.data(), PJRT_Buffer_Type_F32, dmgsc3, 3, &mtp_wt[MTP_W_EXP_GU_SC]) &&
                                  upload_sharded_parallel(pdsc.data(), PJRT_Buffer_Type_F32, dmdsc3, 3, &mtp_wt[MTP_W_EXP_DN_SC]);
                        }
                    }
                    if (!mok) {
                        fprintf(stderr, "[q4-serve] Failed uploading quantized MTP MoE weights\n");
                        return false;
                    }
                } else {
                    const size_t gu_sh_sz = (size_t)EL * (2 * FF) * D;
                    const size_t dn_sh_sz = (size_t)EL * D * FF;
                    std::vector<std::vector<uint16_t>> mgu_bf(exec_devs), mdn_bf(exec_devs);
                    for (size_t r = 0; r < exec_devs; r++) {
                        mgu_bf[r].resize(gu_sh_sz);
                        mdn_bf[r].resize(dn_sh_sz);
                    }
                    #pragma omp parallel for schedule(static)
                    for (int ge = 0; ge < (int)exec_devs * EL; ge++) {
                        int r = ge / EL, le = ge % EL;
                        const uint16_t *s_gu = mgu_u16 + (size_t)ge * (size_t)(2 * FF) * (size_t)D;
                        uint16_t *d_gu = mgu_bf[r].data() + (size_t)le * (size_t)(2 * FF) * (size_t)D;
                        for (int ro = 0; ro < 2 * FF; ro++)
                            for (int co = 0; co < D; co++)
                                d_gu[(size_t)co * (size_t)(2 * FF) + (size_t)ro] = s_gu[(size_t)ro * (size_t)D + (size_t)co];

                        const uint16_t *s_dn = mdn_u16 + (size_t)ge * (size_t)D * (size_t)FF;
                        uint16_t *d_dn = mdn_bf[r].data() + (size_t)le * (size_t)D * (size_t)FF;
                        for (int ro = 0; ro < D; ro++)
                            for (int co = 0; co < FF; co++)
                                d_dn[(size_t)co * (size_t)D + (size_t)ro] = s_dn[(size_t)ro * (size_t)FF + (size_t)co];
                    }
                    std::vector<const void *> pgu(exec_devs), pdn(exec_devs);
                    for (size_t r = 0; r < exec_devs; r++) {
                        pgu[r] = mgu_bf[r].data();
                        pdn[r] = mdn_bf[r].data();
                    }
                    if (!upload_sharded_parallel(pgu.data(), PJRT_Buffer_Type_BF16, dmgu, 4, &mtp_wt[MTP_W_EXP_GU]) ||
                        !upload_sharded_parallel(pdn.data(), PJRT_Buffer_Type_BF16, dmdn, 4, &mtp_wt[MTP_W_EXP_DN])) {
                        fprintf(stderr, "[q4-serve] Failed uploading BF16 MTP MoE weights\n");
                        return false;
                    }
                }
                fprintf(stderr, "[q4-serve] Loaded blk.40 MTP drafter weights + %d-slot MTP KV + %d-slot spec ring (stride=%d)\n",
                        spec_slots, spec_slots, spec_stride);
            } else {
                fprintf(stderr, "[q4-serve] Initialized %d-slot speculative verify ring (stride=%d, 0 MTP HBM)\n", spec_slots, spec_stride);
            }
            if (has_dflash) {
                if (!upload_dflash_weights_and_ring(df_mmap)) {
                    fprintf(stderr, "[q4-serve] Failed uploading DFlash2 TP=%zu weights & 2048-slot SWA ring: %s\n", exec_devs, pt_log());
                    return false;
                }
                df_mmap.close_map();
                fprintf(stderr, "[q4-serve] Loaded TP=%zu DFlash2 B=8 (K=7) block drafter + %d-slot 2048-tok SWA KV ring\n",
                        exec_devs, spec_slots);
            }
        }

        /* Warm compiled long-prefill PJRT instruction caches, BFC temp slabs & host PLE mmap pages once before serving */
        {
            const size_t max_pf_toks = (size_t)std::min<int>((int)cfg.max_ctx, 16384);
            const size_t chunk_cap = (max_pf_toks + 15u) / 16u + 16u;
            pf_slice_ple_scratch.assign(max_pf_toks * (size_t)cfg.ple_dim, 0);
            ple_work_tmp.assign(16u * chunk_cap * (size_t)cfg.ple_dim, 0);
            ple_work_rids.assign(16u * chunk_cap * (size_t)std::max<int64_t>(1, ple_host.n_heads), 0);
        }
        if (!cli.verify_parity || cli.run_bench) {
            std::vector<int32_t> w_toks(4096);
            for (int i = 0; i < 4096; i++) w_toks[(size_t)i] = 700 + ((i * 7919) % 30000);
            (void)prepare_prompt_ple(w_toks, 4096, pf_slice_ple_scratch);
            for (const auto &pb : pf_buckets) {
                if (pb.T > 4096) continue;
                int w_vl = 0;
                if (pb.exe_pf_fast_nodf != nullptr) {
                    (void)execute_prefill_chunk(0, w_toks.data(), pf_slice_ple_scratch.data(), 0, pb.T + 4096, pb.T, w_vl, nullptr, nullptr, 0, 1.0f, 0, 0, true);
                }
                if (cfg.lora_bank_k > 0 && pb.exe_pf_fast != nullptr) {
                    (void)execute_prefill_chunk(0, w_toks.data(), pf_slice_ple_scratch.data(), 0, pb.T, pb.T, w_vl, nullptr, nullptr, 1, 0.0f, 0, 0, true);
                }
                (void)execute_prefill_chunk(0, w_toks.data(), pf_slice_ple_scratch.data(), 0, pb.T, pb.T, w_vl, nullptr, nullptr, 0, 1.0f, 0, 0, false);
            }
            flush_deferred_garbage();
        }

        int64_t hbm_u = 0, hbm_l = 0;
        (void)pt_device_memory_stats(0, &hbm_u, &hbm_l);
        fprintf(stderr, "[q4-serve] Ready in %.1fs (upload=%.1fs) | LoRA fused=%d pairs (max_rel_delta=%.5f) | chip-0 HBM=%.2f / %.2f GiB\n",
                now_sec() - t0, now_sec() - tu0, fused_lora_count, max_lora_rel_delta,
                (double)hbm_u / 1073741824.0, (double)hbm_l / 1073741824.0);
        return true;
    }

    void embed_token_single(int32_t tk, uint16_t *dst_d) const {
        const int D = (int)cfg.n_embd;
        if (tk < 0 || tk >= (int32_t)idx.cfg.n_vocab) tk = 0;
        if (tok_emb_dt == PT_Q4_ST_BF16) {
            memcpy(dst_d, (const uint16_t *)tok_emb_ptr + (size_t)tk * D, (size_t)D * sizeof(uint16_t));
        } else {
            const float *row = (const float *)tok_emb_ptr + (size_t)tk * D;
            for (int d = 0; d < D; d++) dst_d[d] = q4_f32_to_bf16(row[d]);
        }
    }

    void embed_token_hc(int32_t tk, uint16_t *dst_hd) const {
        const int H = (int)cfg.hc_count, D = (int)cfg.n_embd;
        if (tk < 0 || tk >= (int32_t)idx.cfg.n_vocab) tk = 0;
        if (tok_emb_dt == PT_Q4_ST_BF16) {
            const uint16_t *row = (const uint16_t *)tok_emb_ptr + (size_t)tk * D;
            for (int s = 0; s < H; s++) memcpy(dst_hd + (size_t)s * D, row, (size_t)D * sizeof(uint16_t));
        } else {
            const float *row = (const float *)tok_emb_ptr + (size_t)tk * D;
            for (int d = 0; d < D; d++) {
                uint16_t v = q4_f32_to_bf16(row[d]);
                for (int s = 0; s < H; s++) dst_hd[(size_t)s * D + d] = v;
            }
        }
    }

    /* Gather single-token PLE using exact 3-gram context (prev2, prev1, cur) — zero heap allocs! */
    bool gather_ple_single(int32_t prev2, int32_t prev1, int32_t cur, int pos, uint16_t *dst_pd) const {
        int32_t wtok[3]; int64_t wseg[3] = {1, 1, 1}; bool wrst[3] = {true, false, false}; uint8_t wise[3] = {0, 0, 0};
        int n = 1;
        if (pos == 0) { wtok[0] = cur; n = 1; }
        else if (pos == 1) { wtok[0] = prev1; wtok[1] = cur; n = 2; }
        else { wtok[0] = prev2; wtok[1] = prev1; wtok[2] = cur; n = 3; }
        uint16_t tmp_stack[3 * 2048];
        int32_t rids_stack[3 * 32];
        const size_t pd = (size_t)cfg.ple_dim;
        const size_t nh = (size_t)ple_host.n_heads;
        std::vector<uint16_t> tmp_vec;
        std::vector<int32_t> rids_vec;
        uint16_t *tmp = tmp_stack;
        int32_t *rids = rids_stack;
        if (pd > 2048 || nh > 32) {
            tmp_vec.resize((size_t)n * pd); tmp = tmp_vec.data();
            rids_vec.resize((size_t)n * nh); rids = rids_vec.data();
        }
        char perr[256] = {0};
        if (pt_qwen4_ple_gather_host(&ple_host, wtok, wseg, wrst, wise, n, rids, tmp, nullptr, perr, sizeof(perr)) != PT_OK) {
            fprintf(stderr, "[q4-serve] PLE single gather failed: %s\n", perr);
            return false;
        }
        memcpy(dst_pd, tmp + (size_t)(n - 1) * pd, pd * sizeof(uint16_t));
        /* Per #authority safetensors-bridge.coax Sensitivity Ladder, BF16 ple.* stays bit-exact BF16;
           only apply scaled FP8 QDQ when source PLE shards on disk are F8_E4M3. */
        if (cli.weight_quant == "nvfp4" && ple_host.ple_shards > 0 &&
            ple_host.shard_dtypes[0] != PT_Q4_ST_BF16 &&
            ple_host.shard_dtypes[0] != PT_Q4_ST_F16 &&
            ple_host.shard_dtypes[0] != PT_Q4_ST_F32) {
            for (size_t i = 0; i < pd; i++) {
                float v = q4_bf16_to_f32(dst_pd[i]);
                dst_pd[i] = q4_f32_to_bf16(qdq_ple_fp8_val(v));
            }
        }
        return true;
    }

    /* Gather PLE ONLY for suffix [pos_start .. n_tot) using exact 3-gram context from [max(0, pos_start-2) .. n_tot).
       Output all_ple has length (n_tot - pos_start) * PD (so index 0 corresponds to token pos_start). */
    bool prepare_prompt_ple_slice(const int32_t *prompt_ids, int pos_start, int n_tot,
                                  int32_t ctx_prev2, int32_t ctx_prev1, bool has_explicit_ctx,
                                  std::vector<uint16_t> &out_ple) {
        const int PD = (int)cfg.ple_dim;
        int count = n_tot - pos_start;
        if (count <= 0) { out_ple.clear(); return true; }
        int lead = 0;
        std::vector<int32_t> wtok;
        if (has_explicit_ctx) {
            if (pos_start >= 2) { wtok.push_back(ctx_prev2); wtok.push_back(ctx_prev1); lead = 2; }
            else if (pos_start == 1) { wtok.push_back(ctx_prev1); lead = 1; }
            wtok.insert(wtok.end(), prompt_ids, prompt_ids + count);
        } else {
            lead = std::min(pos_start, 2);
            wtok.assign(prompt_ids + (pos_start - lead), prompt_ids + n_tot);
        }
        out_ple.resize((size_t)count * PD);
        if (count >= 128) {
            const int ng_ov = (int)std::max<int64_t>(2, ple_host.ngram_size);
            const int n_chunks = 16;
            const size_t nh = (size_t)std::max<int64_t>(1, ple_host.n_heads);
            const size_t chunk_cap = ((size_t)count + 15u) / 16u + (size_t)ng_ov + 4u;
            if (ple_work_tmp.size() < 16u * chunk_cap * (size_t)PD) ple_work_tmp.resize(16u * chunk_cap * (size_t)PD);
            if (ple_work_rids.size() < 16u * chunk_cap * nh) ple_work_rids.resize(16u * chunk_cap * nh);
            std::atomic<bool> all_ok{true};
            #pragma omp parallel for schedule(static) num_threads(n_chunks)
            for (int ci = 0; ci < n_chunks; ci++) {
                int c0 = (int)(((int64_t)count * ci) / n_chunks);
                int c1 = (int)(((int64_t)count * (ci + 1)) / n_chunks);
                if (c0 >= c1) continue;
                int sub_st = (lead + c0 > ng_ov) ? (lead + c0 - ng_ov) : 0;
                int sub_ld = (lead + c0) - sub_st;
                int sub_wn = sub_ld + (c1 - c0);
                int64_t s_seg_stk[1100]; uint8_t s_ise_stk[1100] = {0}; bool s_rst_stk[1100] = {false};
                std::vector<int64_t> s_seg_v; std::vector<uint8_t> s_ise_v;
                int64_t *s_seg = (sub_wn <= 1100) ? s_seg_stk : (s_seg_v.assign((size_t)sub_wn, 1), s_seg_v.data());
                if (sub_wn <= 1100) { for (int i = 0; i < sub_wn; i++) s_seg_stk[i] = 1; }
                uint8_t *s_ise = (sub_wn <= 1100) ? s_ise_stk : (s_ise_v.assign((size_t)sub_wn, 0), s_ise_v.data());
                bool *s_rst = (sub_wn <= 1100) ? s_rst_stk : (bool *)calloc((size_t)sub_wn, sizeof(bool));
                if (!s_rst) { all_ok.store(false); continue; }
                s_rst[0] = (sub_st == 0) ? (pos_start - lead == 0) : false;
                uint16_t *t_ptr = ple_work_tmp.data() + (size_t)ci * chunk_cap * (size_t)PD;
                int32_t *r_ptr = ple_work_rids.data() + (size_t)ci * chunk_cap * nh;
                char perr[256] = {0};
                PtStatus pst = pt_qwen4_ple_gather_host(&ple_host, wtok.data() + sub_st, s_seg, s_rst, s_ise,
                                                        sub_wn, r_ptr, t_ptr, nullptr, perr, sizeof(perr));
                if (sub_wn > 1100) free(s_rst);
                if (pst != PT_OK) { all_ok.store(false); continue; }
                memcpy(out_ple.data() + (size_t)c0 * PD, t_ptr + (size_t)sub_ld * PD, (size_t)(c1 - c0) * PD * sizeof(uint16_t));
            }
            if (!all_ok.load()) { fprintf(stderr, "[q4-serve] parallel PLE slice gather failed\n"); return false; }
        } else {
            int wn = (int)wtok.size();
            std::vector<int64_t> seg((size_t)wn, 1);
            std::vector<uint8_t> ise((size_t)wn, 0);
            bool *rst = (bool *)calloc((size_t)wn, sizeof(bool));
            if (!rst) return false;
            rst[0] = (pos_start - lead == 0);
            std::vector<uint16_t> tmp((size_t)wn * PD);
            std::vector<int32_t> rids((size_t)wn * (size_t)ple_host.n_heads);
            char perr[256] = {0};
            PtStatus pst = pt_qwen4_ple_gather_host(&ple_host, wtok.data(), seg.data(), rst, ise.data(),
                                                    wn, rids.data(), tmp.data(), nullptr, perr, sizeof(perr));
            free(rst);
            if (pst != PT_OK) { fprintf(stderr, "[q4-serve] PLE slice gather failed: %s\n", perr); return false; }
            memcpy(out_ple.data(), tmp.data() + (size_t)lead * PD, (size_t)count * PD * sizeof(uint16_t));
        }
        if (cli.weight_quant == "nvfp4" && ple_host.ple_shards > 0 &&
            ple_host.shard_dtypes[0] != PT_Q4_ST_BF16 &&
            ple_host.shard_dtypes[0] != PT_Q4_ST_F16 &&
            ple_host.shard_dtypes[0] != PT_Q4_ST_F32) {
            const size_t tot = out_ple.size();
            for (size_t i = 0; i < tot; i++) {
                float v = q4_bf16_to_f32(out_ple[i]);
                out_ple[i] = q4_f32_to_bf16(qdq_ple_fp8_val(v));
            }
        }
        return true;
    }

    bool prepare_prompt_ple(const std::vector<int32_t> &prompt_ids, int n_tot, std::vector<uint16_t> &all_ple) {
        return prepare_prompt_ple_slice(prompt_ids.data(), 0, n_tot, QWEN4_TOK_ENDOFTEXT, QWEN4_TOK_ENDOFTEXT, false, all_ple);
    }

    bool dflash_update_ctx_kv_with_bufs(PtExecutable exe_kv, PtReplicatedBuffer &b_tap_feat,
                                        PtReplicatedBuffer &b_sl, PtReplicatedBuffer &b_p0, PtReplicatedBuffer &b_vn,
                                        int slot_id, int32_t valid_n) {
        if (!has_dflash || !exe_kv || !b_tap_feat.dev || slot_id < 0 || slot_id >= spec_slots || valid_n <= 0) return true;
        PtReplicatedBuffer *args[14] = {
            &b_tap_feat, &b_sl, &b_p0, &b_vn,
            &df_k_ring, &df_v_ring, &df_ring_pos,
            &df_wt[DF_W_FC_LOC], &df_wt[DF_W_HNORM],
            &df_wt[DF_W_WK], &df_wt[DF_W_WV], &df_wt[DF_W_KNORM],
            &df_wt[DF_W_INV_HI], &df_wt[DF_W_INV_LO]
        };
        PtReplicatedBuffer o0{}, o1{}, o2{};
        PtReplicatedBuffer *outs[3] = { &o0, &o1, &o2 };
        PtDonationPair dons[3] = { {4, 0}, {5, 1}, {6, 2} };
        bool ok = true;
        if (pt_execute_replicated_async(exe_kv, exec_devs, 14, args, 3, outs, dons, 3,
                                        nullptr, 0, (int)launch_seq.fetch_add(1), nullptr) != PT_OK) {
            fprintf(stderr, "[q4-serve] dflash_ctx_kv execute failed: %s\n", pt_log());
            ok = false;
        }
        defer_replicated_destroy(o0);
        defer_replicated_destroy(o1);
        defer_replicated_destroy(o2);
        return ok;
    }

    bool dflash_update_ctx_kv_from_buf(PtExecutable exe_kv, PtReplicatedBuffer &b_tap_feat,
                                       int slot_id, int32_t pos0, int32_t valid_n) {
        if (!has_dflash || !exe_kv || !b_tap_feat.dev || slot_id < 0 || slot_id >= spec_slots || valid_n <= 0) return true;
        int32_t sl_i = slot_id;
        PtReplicatedBuffer b_sl{}, b_p0{}, b_vn{};
        UploadJob ujobs[3] = {
            { &sl_i,    nullptr, PJRT_Buffer_Type_S32, nullptr, 0, &b_sl },
            { &pos0,    nullptr, PJRT_Buffer_Type_S32, nullptr, 0, &b_p0 },
            { &valid_n, nullptr, PJRT_Buffer_Type_S32, nullptr, 0, &b_vn }
        };
        bool ok = upload_batch(ujobs, 3);
        if (ok) {
            PtReplicatedBuffer *args[14] = {
                &b_tap_feat, &b_sl, &b_p0, &b_vn,
                &df_k_ring, &df_v_ring, &df_ring_pos,
                &df_wt[DF_W_FC_LOC], &df_wt[DF_W_HNORM],
                &df_wt[DF_W_WK], &df_wt[DF_W_WV], &df_wt[DF_W_KNORM],
                &df_wt[DF_W_INV_HI], &df_wt[DF_W_INV_LO]
            };
            PtReplicatedBuffer o0{}, o1{}, o2{};
            PtReplicatedBuffer *outs[3] = { &o0, &o1, &o2 };
            PtDonationPair dons[3] = { {4, 0}, {5, 1}, {6, 2} };
            if (pt_execute_replicated_async(exe_kv, exec_devs, 14, args, 3, outs, dons, 3,
                                            nullptr, 0, (int)launch_seq.fetch_add(1), nullptr) != PT_OK) {
                fprintf(stderr, "[q4-serve] dflash_ctx_kv execute failed: %s\n", pt_log());
                ok = false;
            }
            pt_replicated_destroy(&o0);
            pt_replicated_destroy(&o1);
            pt_replicated_destroy(&o2);
        }
        pt_replicated_destroy(&b_sl);
        pt_replicated_destroy(&b_p0);
        pt_replicated_destroy(&b_vn);
        return ok;
    }

    bool commit_last_ver_dflash_kv(int slot_id, int32_t pos0, int32_t valid_n) {
        if (last_ver_df_kv_committed) {
            last_ver_df_kv_committed = false;
            return true;
        }
        if (!has_dflash || !exe_dflash_ctx_kv_ver8 || !last_ver_dft.dev) return true;
        pt_replicated_destroy(&last_ver_dft);
        last_ver_dft = {0, nullptr};
        (void)slot_id; (void)pos0; (void)valid_n;
        return true;
    }

    /* Execute a single prefill chunk [pos .. pos + vlen) into `slot_id`, up to `max_T_allowed`.
       `ple_base_pos` is the token offset corresponding to `all_ple[0]` (0 for full PLE, or `pos_start` for suffix PLE). */
    bool execute_prefill_chunk(
        int slot_id, const int32_t *prompt_ids, const uint16_t *all_ple,
        int pos, int n_tot, int max_T_allowed, int &out_vlen,
        std::vector<int32_t> *out_top_ids, std::vector<float> *out_top_logits,
        int lora_id = 0, float lora_scale = 1.0f, int ple_base_pos = 0, int ids_base_pos = 0,
        bool warmup_only = false
    ) {
        const int H = (int)cfg.hc_count, D = (int)cfg.n_embd, PD = (int)cfg.ple_dim, K = (int)cfg.out_topk;
        int rem = n_tot - pos;
        const PrefillBucket *chosen = nullptr;
        /* 1) Prefer tightest single-launch bucket b.T >= rem when padding overhead <= 2x */
        for (const auto &pb : pf_buckets) {
            if (pb.T <= max_T_allowed && (pos + pb.T <= (int)cfg.max_ctx) && pb.T >= rem && pb.T <= 2 * rem) {
                chosen = &pb;
                break;
            }
        }
        /* 2) Otherwise choose largest admissible bucket b.T <= rem (e.g. T=1024/2048 WY chunk) */
        if (!chosen) {
            for (int i = (int)pf_buckets.size() - 1; i >= 0; i--) {
                const auto &pb = pf_buckets[(size_t)i];
                if (pb.T <= max_T_allowed && (pos + pb.T <= (int)cfg.max_ctx) && pb.T <= rem) {
                    chosen = &pb;
                    break;
                }
            }
        }
        /* 3) Tail fallback: smallest bucket that fits in max_ctx */
        if (!chosen) {
            for (const auto &pb : pf_buckets) {
                if (pos + pb.T <= (int)cfg.max_ctx || &pb == &pf_buckets.front()) {
                    chosen = &pb;
                    if (pos + pb.T <= (int)cfg.max_ctx) break;
                }
            }
        }
        if (warmup_only) {
            chosen = nullptr;
            for (const auto &pb : pf_buckets) { if (pb.T == max_T_allowed) { chosen = &pb; break; } }
        }
        int T = chosen ? chosen->T : (int)cfg.prefill_chunk;
        int vlen = std::min(T, rem);
        out_vlen = vlen;
        const bool pf_use_fast = (chosen && chosen->exe_pf_fast != nullptr && lora_id <= 0);
        const bool pf_skip_df = (pf_use_fast && has_dflash && chosen->exe_pf_fast_nodf != nullptr && pos + vlen <= n_tot - 2048);
        PtExecutable exe_pf = pf_skip_df ? chosen->exe_pf_fast_nodf : (pf_use_fast ? chosen->exe_pf_fast : (chosen ? chosen->exe_pf : exe_prefill));
        const bool pf_has_lora = (cfg.lora_bank_k > 0) && !pf_use_fast;
        const bool pf_emit_h = chosen ? chosen->emit_h : has_mtp;
        const bool pf_emit_df = has_dflash && !pf_skip_df;
        PtExecutable exe_mkvp = chosen ? chosen->exe_mtp_kv : exe_mtp_kv_pf;
        PtExecutable exe_dfkv = chosen ? chosen->exe_df_kv : nullptr;

        coax_t_TpuQ4ServeCfg mc_t = cfg;
        mc_t.prefill_chunk = T;
        const int sp_ways = (int)tpu_q4_serve_prefill_sp_ways(mc_t);
        const int NS = T / sp_ways;

        const size_t x_row = (sp_ways > 1) ? (size_t)D : (size_t)(H * D);
        const size_t x_cap = (size_t)std::max(T, cli.long_prefill_chunk) * x_row;
        if (pf_x_scratch.size() < x_cap) pf_x_scratch.resize(x_cap, 0);
        uint16_t *xp = pf_x_scratch.data();
        if (vlen < T) {
            memset(xp + (size_t)vlen * x_row, 0, (size_t)(T - vlen) * x_row * sizeof(uint16_t));
        }
        const uint16_t *ple_src = all_ple + (size_t)(pos - ple_base_pos) * PD;
        const uint16_t *ple_up = ple_src;
        if (vlen < T) {
            const size_t p_need = (size_t)T * PD;
            if (pf_ple_scratch.size() < p_need) pf_ple_scratch.resize(p_need, 0);
            memcpy(pf_ple_scratch.data(), ple_src, (size_t)vlen * PD * sizeof(uint16_t));
            memset(pf_ple_scratch.data() + (size_t)vlen * PD, 0, (size_t)(T - vlen) * PD * sizeof(uint16_t));
            ple_up = pf_ple_scratch.data();
        }
        if (sp_ways > 1) {
            #pragma omp parallel for schedule(static) if(vlen >= 64)
            for (int t = 0; t < vlen; t++) {
                embed_token_single(prompt_ids[(pos - ids_base_pos) + t], xp + (size_t)t * D);
            }
        } else {
            #pragma omp parallel for schedule(static) if(vlen >= 64)
            for (int t = 0; t < vlen; t++) {
                embed_token_hc(prompt_ids[(pos - ids_base_pos) + t], xp + (size_t)t * H * D);
            }
        }
        int32_t pos0_i = pos;
        if (pos0_i + T > (int)cfg.max_ctx) pos0_i = (int)cfg.max_ctx - T;
        int32_t slot_i = slot_id;
        int32_t vlen_i = vlen;
        int32_t lid_i = (cfg.lora_bank_k > 0 && lora_id >= 0 && lora_id < (int)cfg.lora_bank_k) ? lora_id : 0;
        float lsc_f = (lid_i > 0) ? lora_scale : 0.0f;

        PtReplicatedBuffer b_x{}, b_p{}, b_slot{}, b_pos0{}, b_vlen{}, b_lid{}, b_lsc{};
        int64_t dx3[3] = { T, H, D }, dx2[2] = { NS, D }, dp[2] = { (sp_ways > 1) ? NS : T, PD };
        const void *x_sh[8] = {nullptr}, *p_sh[8] = {nullptr};
        if (sp_ways > 1) {
            for (int r = 0; r < sp_ways; r++) {
                x_sh[r] = xp + (size_t)(r * NS) * D;
                p_sh[r] = ple_up + (size_t)(r * NS) * PD;
            }
        }
        UploadJob ujobs[7];
        int nj = 0;
        if (sp_ways > 1) {
            ujobs[nj++] = { nullptr, x_sh, PJRT_Buffer_Type_BF16, dx2, 2, &b_x };
            ujobs[nj++] = { nullptr, p_sh, PJRT_Buffer_Type_BF16, dp,  2, &b_p };
        } else {
            ujobs[nj++] = { xp,     nullptr, PJRT_Buffer_Type_BF16, dx3, 3, &b_x };
            ujobs[nj++] = { ple_up, nullptr, PJRT_Buffer_Type_BF16, dp,  2, &b_p };
        }
        ujobs[nj++] = { &slot_i, nullptr, PJRT_Buffer_Type_S32, nullptr, 0, &b_slot };
        ujobs[nj++] = { &pos0_i, nullptr, PJRT_Buffer_Type_S32, nullptr, 0, &b_pos0 };
        ujobs[nj++] = { &vlen_i, nullptr, PJRT_Buffer_Type_S32, nullptr, 0, &b_vlen };
        if (pf_has_lora) {
            ujobs[nj++] = { &lid_i, nullptr, PJRT_Buffer_Type_S32, nullptr, 0, &b_lid };
            ujobs[nj++] = { &lsc_f, nullptr, PJRT_Buffer_Type_F32, nullptr, 0, &b_lsc };
        }
        if (!upload_batch(ujobs, nj)) return false;

        PtReplicatedBuffer *args[74];
        int ai = 0;
        args[ai++] = &b_x; args[ai++] = &b_p; args[ai++] = &b_slot; args[ai++] = &b_pos0; args[ai++] = &b_vlen;
        if (pf_has_lora) { args[ai++] = &b_lid; args[ai++] = &b_lsc; }
        int st0 = ai;
        args[ai++] = &st_ple_hist; args[ai++] = &st_gdn_conv; args[ai++] = &st_gdn_s; args[ai++] = &st_qsa_k; args[ai++] = &st_qsa_v;
        if (pf_emit_h) args[ai++] = &st_h_nextn;
        for (int w = 0; w < num_wt; w++) args[ai++] = &wt[w];
        if (pf_has_lora) {
            for (int bi = 0; bi < 12; bi++) args[ai++] = &lb[bi];
        }

        PtReplicatedBuffer b_tids{}, b_tlog{}, d2{}, d3{}, d4{}, d5{}, d6{}, d7{}, b_hall{}, b_dft{};
        PtReplicatedBuffer *outs[10];
        size_t n_outs = 0;
        outs[n_outs++] = &b_tids; outs[n_outs++] = &b_tlog;
        outs[n_outs++] = &d2; outs[n_outs++] = &d3; outs[n_outs++] = &d4; outs[n_outs++] = &d5; outs[n_outs++] = &d6;
        if (pf_emit_h) { outs[n_outs++] = &d7; outs[n_outs++] = &b_hall; }
        if (pf_emit_df) { outs[n_outs++] = &b_dft; }
        PtDonationPair dons[6] = { {st0, 2}, {st0 + 1, 3}, {st0 + 2, 4}, {st0 + 3, 5}, {st0 + 4, 6}, {st0 + 5, 7} };
        size_t n_dons = pf_emit_h ? 6u : 5u;

        PtStatus st = pt_execute_replicated_async(exe_pf, exec_devs, (size_t)ai, args, n_outs, outs, dons, n_dons,
                                                  nullptr, 0, (int)launch_seq.fetch_add(1), nullptr);
        flush_deferred_garbage();
        bool ok = (st == PT_OK);
        /* Zero-host-copy DFlash2 2048-slot SWA KV ring prefill (< 0.25 ms; skip chunks fully overwritten by tail 2048) */
        if (ok && !warmup_only && pf_emit_df && exe_dfkv != nullptr && slot_id >= 0 && slot_id < spec_slots &&
            pos + vlen > n_tot - 2048) {
            if (!dflash_update_ctx_kv_with_bufs(exe_dfkv, b_dft, b_slot, b_pos0, b_vlen, slot_id, vlen_i)) ok = false;
        }
        /* Zero-host-copy blk.40 MTP KV prefill for prompt positions [pos .. pos+vlen-1] (< 0.35 ms) */
        if (ok && !warmup_only && pf_emit_h && exe_mkvp != nullptr && slot_id >= 0 && slot_id < spec_slots && pos < n_tot - 1) {
            const size_t xn_need = (size_t)T * D;
            if (pf_xn_scratch.size() < xn_need) pf_xn_scratch.resize(xn_need, 0);
            uint16_t *xnp = pf_xn_scratch.data();
            const int v_valid = std::min(vlen, std::max(0, n_tot - 1 - pos));
            #pragma omp parallel for schedule(static) if(v_valid >= 64)
            for (int t = 0; t < v_valid; t++) {
                embed_token_single(prompt_ids[(pos + t + 1) - ids_base_pos], xnp + (size_t)t * D);
            }
            if (v_valid < T) memset(xnp + (size_t)v_valid * D, 0, (size_t)(T - v_valid) * D * sizeof(uint16_t));
            PtReplicatedBuffer b_xn{};
            const bool mtp_sh = cfg.tp_attn && exec_devs > 1 && T >= (int)exec_devs && (T % (int)exec_devs) == 0;
            const int TS = mtp_sh ? (T / (int)exec_devs) : T;
            int64_t dxn[2] = { TS, D };
            const void *xn_sh[8] = {nullptr};
            if (mtp_sh) {
                for (size_t r = 0; r < exec_devs; r++) xn_sh[r] = xnp + (size_t)(r * (size_t)TS) * D;
            }
            bool up_ok = mtp_sh ? upload_sharded_parallel(xn_sh, PJRT_Buffer_Type_BF16, dxn, 2, &b_xn)
                                : upload_replicated_parallel(xnp, PJRT_Buffer_Type_BF16, dxn, 2, &b_xn);
            if (up_ok) {
                PtReplicatedBuffer *margs[19] = {
                    &b_xn, &b_hall, &b_slot, &b_pos0,
                    &mtp_k_cache, &mtp_v_cache,
                    &wt[0], &wt[1],
                    &mtp_wt[MTP_W_ENORM], &mtp_wt[MTP_W_HNORM], &mtp_wt[MTP_W_FC_EMB], &mtp_wt[MTP_W_FC_HID],
                    &mtp_wt[MTP_W_AHC_NORM], &mtp_wt[MTP_W_AHC_DN], &mtp_wt[MTP_W_AHC_UP], &mtp_wt[MTP_W_AHC_INJ],
                    &mtp_wt[MTP_W_K], &mtp_wt[MTP_W_V], &mtp_wt[MTP_W_KNORM]
                };
                PtReplicatedBuffer md0{}, md1{};
                PtReplicatedBuffer *mouts[2] = { &md0, &md1 };
                PtDonationPair mdons[2] = { {4, 0}, {5, 1} };
                if (pt_execute_replicated_async(exe_mkvp, exec_devs, 19, margs, 2, mouts, mdons, 2,
                                                nullptr, 0, (int)launch_seq.fetch_add(1), nullptr) != PT_OK) {
                    fprintf(stderr, "[q4-serve] mtp_kv_prefill execute failed: %s\n", pt_log());
                    ok = false;
                }
                defer_replicated_destroy(md0);
                defer_replicated_destroy(md1);
            } else {
                ok = false;
            }
            defer_replicated_destroy(b_xn);
        }
        if (ok && pos + vlen >= n_tot) {
            if (out_top_ids && out_top_logits) {
                out_top_ids->resize(K);
                out_top_logits->resize(K);
                ok = (pt_download_buffer(b_tids.dev[0], out_top_ids->data(), (size_t)K * sizeof(int32_t)) == PT_OK &&
                      pt_download_buffer(b_tlog.dev[0], out_top_logits->data(), (size_t)K * sizeof(float)) == PT_OK);
            } else {
                std::vector<int32_t> sync_ids((size_t)K);
                ok = (pt_download_buffer(b_tids.dev[0], sync_ids.data(), (size_t)K * sizeof(int32_t)) == PT_OK);
            }
        }
        defer_replicated_destroy(b_x); defer_replicated_destroy(b_p);
        defer_replicated_destroy(b_slot); defer_replicated_destroy(b_pos0); defer_replicated_destroy(b_vlen);
        defer_replicated_destroy(b_lid); defer_replicated_destroy(b_lsc);
        defer_replicated_destroy(b_tids); defer_replicated_destroy(b_tlog);
        defer_replicated_destroy(d2); defer_replicated_destroy(d3); defer_replicated_destroy(d4);
        defer_replicated_destroy(d5); defer_replicated_destroy(d6);
        defer_replicated_destroy(d7); defer_replicated_destroy(b_hall);
        defer_replicated_destroy(b_dft);
        if (!ok) { fprintf(stderr, "[q4-serve] prefill execute failed: %s\n", pt_log()); return false; }
        return true;
    }

    /* Run prompt prefill from `pos_start` to `n_tot` into `slot_id` using T=32/64/128 buckets, returning top-K! */
    bool prefill_prompt(
        int slot_id, const std::vector<int32_t> &prompt_ids,
        std::vector<int32_t> &out_top_ids, std::vector<float> &out_top_logits,
        double *out_sec = nullptr, int pos_start = 0, int lora_id = 0, float lora_scale = 1.0f
    ) {
        if (prompt_ids.empty()) return false;
        double t0 = now_sec();
        int n_tot = std::min<int>((int)prompt_ids.size(), (int)cfg.max_ctx - 1);
        if (pos_start < 0 || pos_start >= n_tot) pos_start = 0;
        const size_t warm_ple = (size_t)std::min<int>((int)cfg.max_ctx, 16384) * (size_t)cfg.ple_dim;
        if (pf_slice_ple_scratch.capacity() < warm_ple) pf_slice_ple_scratch.resize(warm_ple, 0);
        if (!prepare_prompt_ple_slice(prompt_ids.data(), pos_start, n_tot,
                                      QWEN4_TOK_ENDOFTEXT, QWEN4_TOK_ENDOFTEXT, false, pf_slice_ple_scratch)) return false;

        int max_T = (exe_prefill_long != nullptr) ? cli.long_prefill_chunk : (int)cfg.prefill_chunk;
        int pos = pos_start;
        while (pos < n_tot) {
            int vlen = 0;
            if (!execute_prefill_chunk(slot_id, prompt_ids.data(), pf_slice_ple_scratch.data(), pos, n_tot, max_T, vlen,
                                       &out_top_ids, &out_top_logits, lora_id, lora_scale, pos_start, 0)) {
                return false;
            }
            pos += vlen;
        }
        if (out_sec) *out_sec = now_sec() - t0;
        return true;
    }

    PtExecutable executable_for_batch(int B) const {
        switch (B) {
            case 1: return exe_dec_b1;
            case 4: return exe_dec_b4;
            case 8: return exe_dec_b8;
            case 16: return exe_dec_b16;
            case 32: return exe_dec_b32;
            case 64: return exe_dec_b64;
            case 128: return exe_dec_b128;
            case 256: return exe_dec_b256;
            default: return nullptr;
        }
    }

    PtExecutable executable_for_batch_fast(int B) const {
        switch (B) {
            case 1: return exe_dec_b1_fast;
            case 128: return exe_dec_b128_fast;
            case 256: return exe_dec_b256_fast;
            default: return nullptr;
        }
    }

    /* Run ONE batched decode/step-prefill over B slots starting at `slot_base` */
    bool decode_step_batch(
        int B, int slot_base,
        const int32_t *cur_toks, const int32_t *prev1_toks, const int32_t *prev2_toks,
        const int32_t *pos_vec,
        std::vector<int32_t> &out_top_ids, std::vector<float> &out_top_logits,
        double *out_sec = nullptr,
        const int32_t *slot_lora_ids = nullptr, const float *slot_lora_scales = nullptr,
        bool need_logits = true
    ) {
        PtExecutable exe_base = executable_for_batch(B);
        if (!exe_base) return false;
        const int D = (int)cfg.n_embd, PD = (int)cfg.ple_dim, K = (int)cfg.out_topk;
        const int max_c = (int)cfg.max_ctx;

        if (dec_x_scratch.size() < (size_t)B * D) dec_x_scratch.resize((size_t)B * D);
        if (dec_p_scratch.size() < (size_t)B * PD) dec_p_scratch.resize((size_t)B * PD);
        if (dec_pos_scratch.size() < (size_t)B) dec_pos_scratch.resize((size_t)B);
        if (dec_lid_scratch.size() < (size_t)B) dec_lid_scratch.resize((size_t)B);
        if (dec_lsc_scratch.size() < (size_t)B) dec_lsc_scratch.resize((size_t)B);

        std::atomic<bool> ple_ok{true};
        #pragma omp parallel for schedule(static) if(B >= 4)
        for (int b = 0; b < B; b++) {
            embed_token_single(cur_toks[b], dec_x_scratch.data() + (size_t)b * D);
            int p = pos_vec[b];
            if (p < 0) p = 0;
            if (p >= max_c) p = max_c - 1;
            dec_pos_scratch[b] = p;
            int lid = (slot_lora_ids && cfg.lora_bank_k > 0) ? slot_lora_ids[b] : 0;
            if (lid < 0 || lid >= (int)cfg.lora_bank_k) lid = 0;
            dec_lid_scratch[b] = lid;
            dec_lsc_scratch[b] = (lid > 0) ? (slot_lora_scales ? slot_lora_scales[b] : 1.0f) : 0.0f;
            if (!gather_ple_single(prev2_toks[b], prev1_toks[b], cur_toks[b], p, dec_p_scratch.data() + (size_t)b * PD)) {
                ple_ok.store(false);
            }
        }
        if (!ple_ok.load()) return false;

        bool any_lora = false;
        if (cfg.lora_bank_k > 0 && slot_lora_ids != nullptr) {
            for (int b = 0; b < B; b++) { if (dec_lid_scratch[b] > 0) { any_lora = true; break; } }
        }
        PtExecutable exe_fast = (!any_lora) ? executable_for_batch_fast(B) : nullptr;
        PtExecutable exe = exe_fast ? exe_fast : exe_base;
        const bool dec_has_lora = (cfg.lora_bank_k > 0) && (exe_fast == nullptr);

        int32_t sbase_i = slot_base;
        PtReplicatedBuffer b_x{}, b_p{}, b_sb{}, b_pos{}, b_lid{}, b_lsc{};
        const bool dec_sh = cfg.tp_attn && exec_devs > 1 && B >= (int)exec_devs && (B % (int)exec_devs) == 0;
        const int ND = dec_sh ? (B / (int)exec_devs) : B;
        int64_t dx[2] = { ND, D }, dp[2] = { ND, PD }, dpos[1] = { B };
        const void *x_sh[8] = {nullptr}, *p_sh[8] = {nullptr};
        if (dec_sh) {
            for (size_t r = 0; r < exec_devs; r++) {
                x_sh[r] = dec_x_scratch.data() + (size_t)(r * (size_t)ND) * D;
                p_sh[r] = dec_p_scratch.data() + (size_t)(r * (size_t)ND) * PD;
            }
        }
        UploadJob ujobs[6] = {
            { dec_sh ? nullptr : dec_x_scratch.data(), dec_sh ? x_sh : nullptr, PJRT_Buffer_Type_BF16, dx,      2, &b_x },
            { dec_sh ? nullptr : dec_p_scratch.data(), dec_sh ? p_sh : nullptr, PJRT_Buffer_Type_BF16, dp,      2, &b_p },
            { &sbase_i,                                nullptr,                 PJRT_Buffer_Type_S32,  nullptr, 0, &b_sb },
            { dec_pos_scratch.data(),                  nullptr,                 PJRT_Buffer_Type_S32,  dpos,    1, &b_pos },
            { dec_lid_scratch.data(),                  nullptr,                 PJRT_Buffer_Type_S32,  dpos,    1, &b_lid },
            { dec_lsc_scratch.data(),                  nullptr,                 PJRT_Buffer_Type_F32,  dpos,    1, &b_lsc }
        };
        if (!upload_batch(ujobs, dec_has_lora ? 6 : 4)) return false;

        PtReplicatedBuffer *args[71];
        int ai = 0;
        args[ai++] = &b_x; args[ai++] = &b_p; args[ai++] = &b_sb; args[ai++] = &b_pos;
        if (dec_has_lora) { args[ai++] = &b_lid; args[ai++] = &b_lsc; }
        int st0 = ai;
        args[ai++] = &st_ple_hist; args[ai++] = &st_gdn_conv; args[ai++] = &st_gdn_s; args[ai++] = &st_qsa_k; args[ai++] = &st_qsa_v;
        for (int w = 0; w < num_wt; w++) args[ai++] = &wt[w];
        if (dec_has_lora) {
            for (int bi = 0; bi < 12; bi++) args[ai++] = &lb[bi];
        }

        const bool dec_has_dft = has_dflash && (B == 1);
        PtReplicatedBuffer b_tids{}, b_tlog{}, d2{}, d3{}, d4{}, d5{}, d6{}, b_dft{};
        PtReplicatedBuffer *outs[8] = { &b_tids, &b_tlog, &d2, &d3, &d4, &d5, &d6, &b_dft };
        PtDonationPair dons[5] = { {st0, 2}, {st0 + 1, 3}, {st0 + 2, 4}, {st0 + 3, 5}, {st0 + 4, 6} };

        double t_exec0 = now_sec();
        PtStatus st = pt_execute_replicated_async(exe, exec_devs, (size_t)ai, args, dec_has_dft ? 8u : 7u, outs, dons, 5,
                                                  nullptr, 0, (int)launch_seq.fetch_add(1), nullptr);
        flush_deferred_garbage();
        bool ok = (st == PT_OK);
        if (ok && dec_has_dft && exe_dflash_ctx_kv_b1 && slot_base >= 0 && slot_base < spec_slots) {
            if (!dflash_update_ctx_kv_from_buf(exe_dflash_ctx_kv_b1, b_dft, slot_base, dec_pos_scratch[0], 1)) ok = false;
        }
        out_top_ids.resize((size_t)B * K);
        if (need_logits) out_top_logits.resize((size_t)B * K);
        ok = ok && pt_download_buffer(b_tids.dev[0], out_top_ids.data(), (size_t)B * K * sizeof(int32_t)) == PT_OK &&
             (!need_logits || pt_download_buffer(b_tlog.dev[0], out_top_logits.data(), (size_t)B * K * sizeof(float)) == PT_OK);
        double sec = now_sec() - t_exec0;
        defer_replicated_destroy(b_x); defer_replicated_destroy(b_p);
        defer_replicated_destroy(b_sb); defer_replicated_destroy(b_pos);
        defer_replicated_destroy(b_lid); defer_replicated_destroy(b_lsc);
        defer_replicated_destroy(b_tids); defer_replicated_destroy(b_tlog);
        defer_replicated_destroy(d2); defer_replicated_destroy(d3); defer_replicated_destroy(d4);
        defer_replicated_destroy(d5); defer_replicated_destroy(d6);
        defer_replicated_destroy(b_dft);
        if (out_sec) *out_sec = sec;
        if (!ok) fprintf(stderr, "[q4-serve] decode_b%d execute failed: %s\n", B, pt_log());
        return ok;
    }

    PtExecutable executable_for_mtp_draft(int B, int K_draft) const {
        if (B == 1 && K_draft == 2) return exe_mtp_draft_b1_k2;
        if (B == 1 && K_draft == 3) return exe_mtp_draft_b1_k3;
        if (B == 2 && K_draft == 2) return exe_mtp_draft_b2_k2;
        if (B == 4 && K_draft == 2) return exe_mtp_draft_b4_k2;
        return nullptr;
    }

    PtExecutable executable_for_verify(int B, int K_draft) const {
        if (B == 1 && K_draft == 2) return exe_verify_b1_k2;
        if (B == 1 && K_draft == 3) return exe_verify_b1_k3;
        if (B == 1 && K_draft == 7) return exe_verify_b1_k7;
        if (B == 2 && K_draft == 2) return exe_verify_b2_k2;
        if (B == 4 && K_draft == 2) return exe_verify_b4_k2;
        return nullptr;
    }

    PtExecutable executable_for_spec_commit(int B) const {
        if (B == 1) return exe_spec_commit_b1;
        if (B == 2) return exe_spec_commit_b2;
        if (B == 4) return exe_spec_commit_b4;
        return nullptr;
    }

    /* Chained K-step blk.40 MTP draft in ONE PJRT launch (~1.5 ms for K=2)! */
    bool mtp_draft_batch(
        int B, int slot_base, int k_draft,
        const int32_t *cur_toks, const int32_t *mtp_pos, const int32_t *kv_start,
        int32_t *out_draft_toks, double *out_sec = nullptr
    ) {
        PtExecutable exe = executable_for_mtp_draft(B, k_draft);
        if (!exe || !has_mtp || slot_base < 0 || slot_base + B > spec_slots) return false;
        const int max_c = (int)cfg.max_ctx;
        int32_t mp_c[4] = {0}, ks_c[4] = {0}, ct_c[4] = {0};
        for (int b = 0; b < B; b++) {
            ct_c[b] = cur_toks[b];
            int p = mtp_pos[b];
            if (p < 0) p = 0;
            if (p + k_draft >= max_c) p = std::max(0, max_c - k_draft - 1);
            mp_c[b] = p;
            int ks = kv_start[b];
            if (ks < 0) ks = 0;
            if (ks > p) ks = p;
            ks_c[b] = ks;
        }
        int32_t sb_i = slot_base;
        int64_t db[1] = { B };
        PtReplicatedBuffer b_ct{}, b_sb{}, b_msb{}, b_mp{}, b_ks{};
        UploadJob ujobs[5] = {
            { ct_c,  nullptr, PJRT_Buffer_Type_S32, db,      1, &b_ct },
            { &sb_i, nullptr, PJRT_Buffer_Type_S32, nullptr, 0, &b_sb },
            { &sb_i, nullptr, PJRT_Buffer_Type_S32, nullptr, 0, &b_msb },
            { mp_c,  nullptr, PJRT_Buffer_Type_S32, db,      1, &b_mp },
            { ks_c,  nullptr, PJRT_Buffer_Type_S32, db,      1, &b_ks }
        };
        if (!upload_batch(ujobs, 5)) return false;
        PtReplicatedBuffer *args[44];
        int ai = 0;
        args[ai++] = &b_ct; args[ai++] = &b_sb; args[ai++] = &b_msb; args[ai++] = &b_mp; args[ai++] = &b_ks;
        args[ai++] = &st_h_nextn;
        args[ai++] = &mtp_k_cache; /* donated 1 */
        args[ai++] = &mtp_v_cache; /* donated 2 */
        args[ai++] = &wt[0]; args[ai++] = &wt[1];
        args[ai++] = &b_tok_emb_sh; args[ai++] = &wt[41];
        for (int w = MTP_W_ENORM; w <= MTP_W_EXP_DN; w++) args[ai++] = &mtp_wt[w];
        if (cfg.moe_int8 || cfg.moe_quant > 0) {
            args[ai++] = &mtp_wt[MTP_W_EXP_GU_SC];
            args[ai++] = &mtp_wt[MTP_W_EXP_DN_SC];
        }
        for (int w = MTP_W_SH_GATE; w <= MTP_W_OHC_UP; w++) args[ai++] = &mtp_wt[w];

        PtReplicatedBuffer b_dt{}, md1{}, md2{};
        PtReplicatedBuffer *outs[3] = { &b_dt, &md1, &md2 };
        PtDonationPair dons[2] = { {6, 1}, {7, 2} };
        double sec = 0.0;
        PtStatus st = pt_execute_replicated(exe, exec_devs, (size_t)ai, args, 3, outs, dons, 2,
                                            nullptr, 0, (int)launch_seq.fetch_add(1), &sec);
        bool ok = (st == PT_OK &&
                   pt_download_buffer(b_dt.dev[0], out_draft_toks, (size_t)B * (size_t)k_draft * sizeof(int32_t)) == PT_OK);
        pt_replicated_destroy(&b_ct); pt_replicated_destroy(&b_sb);
        pt_replicated_destroy(&b_msb); pt_replicated_destroy(&b_mp); pt_replicated_destroy(&b_ks);
        pt_replicated_destroy(&b_dt); pt_replicated_destroy(&md1); pt_replicated_destroy(&md2);
        if (out_sec) *out_sec = sec;
        if (!ok) fprintf(stderr, "[q4-serve] mtp_draft_b%d_k%d execute failed: %s\n", B, k_draft, pt_log());
        return ok;
    }

    /* RC-08: 5-Layer TP=8 DFlash2 (B=8, K=7) parallel block drafter in ONE PJRT launch (~1.1 ms)! */
    bool dflash_draft_b1(
        int slot_id, int32_t anchor_tok, int32_t frontier, int32_t min_valid_pos,
        const int32_t *seed_toks, int seed_count,
        int32_t out_draft7[7], double *out_sec = nullptr
    ) {
        if (!has_dflash || !exe_dflash_draft_b1 || slot_id < 0 || slot_id >= spec_slots) return false;
        const int D = 2048;
        int s_cnt = std::max(0, std::min(7, seed_count));
        uint16_t block_emb[8 * 2048];
        embed_token_single(anchor_tok, block_emb);
        int32_t seeds7[7] = {0};
        for (int s = 0; s < 7; s++) {
            int32_t st_tok = (seed_toks && s < s_cnt) ? seed_toks[s] : df_mask_tok;
            seeds7[s] = st_tok;
            embed_token_single(st_tok, block_emb + (size_t)(s + 1) * D);
        }
        int32_t ctrl[6] = {
            anchor_tok,
            std::max(0, frontier),
            std::max(0, min_valid_pos),
            (int32_t)slot_id,
            df_is_causal,
            (int32_t)s_cnt
        };
        int64_t d_be[2] = { 8, D }, d_ct[1] = { 6 }, d_sd[1] = { 7 };
        PtReplicatedBuffer b_be{}, b_ct{}, b_sd{};
        UploadJob ujobs[3] = {
            { block_emb, nullptr, PJRT_Buffer_Type_BF16, d_be, 2, &b_be },
            { ctrl,      nullptr, PJRT_Buffer_Type_S32,  d_ct, 1, &b_ct },
            { seeds7,    nullptr, PJRT_Buffer_Type_S32,  d_sd, 1, &b_sd }
        };
        if (!upload_batch(ujobs, 3)) return false;
        PtReplicatedBuffer *args[27] = {
            &b_be, &b_ct, &b_sd,
            &df_k_ring, &df_v_ring, &df_ring_pos,
            &df_wt[DF_W_IN_NORM], &df_wt[DF_W_POST_NORM],
            &df_wt[DF_W_QNORM], &df_wt[DF_W_KNORM],
            &df_wt[DF_W_AC_BASE], &df_wt[DF_W_AC_PROJ],
            &df_wt[DF_W_MC_BASE], &df_wt[DF_W_MC_PROJ],
            &df_wt[DF_W_WQ], &df_wt[DF_W_WK], &df_wt[DF_W_WV], &df_wt[DF_W_WO],
            &df_wt[DF_W_WGU], &df_wt[DF_W_WDN],
            &df_wt[DF_W_NORM], &df_wt[DF_W_INV_HI], &df_wt[DF_W_INV_LO],
            &wt[41], &df_wt[DF_W_SEL_PROJ], &df_wt[DF_W_PRED_CB], &df_wt[DF_W_SUCC_CB]
        };
        PtReplicatedBuffer o_dr{}, o_ti{}, o_tv{}, o_gf{};
        PtReplicatedBuffer *outs[4] = { &o_dr, &o_ti, &o_tv, &o_gf };
        double t_exec0 = now_sec();
        PtStatus st = pt_execute_replicated_async(exe_dflash_draft_b1, exec_devs, 27, args, 4, outs, nullptr, 0,
                                                  nullptr, 0, (int)launch_seq.fetch_add(1), nullptr);
        flush_deferred_garbage();
        bool ok = (st == PT_OK && pt_download_buffer(o_dr.dev[0], out_draft7, 7 * sizeof(int32_t)) == PT_OK);
        double sec = now_sec() - t_exec0;
        defer_replicated_destroy(b_be); defer_replicated_destroy(b_ct); defer_replicated_destroy(b_sd);
        defer_replicated_destroy(o_dr); defer_replicated_destroy(o_ti); defer_replicated_destroy(o_tv); defer_replicated_destroy(o_gf);
        if (out_sec) *out_sec = sec;
        if (!ok) fprintf(stderr, "[q4-serve] dflash_draft_b1 execute failed: %s\n", pt_log());
        return ok;
    }

    /* Multi-token B x (k_draft+1) target verification in ONE PJRT launch with on-device greedy auto-commit! */
    bool verify_step_batch(
        int B, int slot_base, int k_draft,
        const int32_t *cur_toks, const int32_t *prev1_toks, const int32_t *prev2_toks,
        const int32_t *pos_vec, const int32_t *draft_toks,
        std::vector<int32_t> &out_top_ids, std::vector<float> &out_top_logits,
        int32_t *out_auto_commit_idx, double *out_sec = nullptr,
        const int32_t *slot_lora_ids = nullptr, const float *slot_lora_scales = nullptr,
        bool need_logits = true
    ) {
        PtExecutable exe_base = executable_for_verify(B, k_draft);
        if (!exe_base || B > spec_slots || k_draft < 1 || k_draft > 7) return false;
        const int T = k_draft + 1;
        const int N = B * T;
        const int H = (int)cfg.hc_count, D = (int)cfg.n_embd, PD = (int)cfg.ple_dim, K = (int)cfg.out_topk;
        const int max_c = (int)cfg.max_ctx;

        if (ver_x_scratch.size() < (size_t)N * H * D) ver_x_scratch.resize((size_t)N * H * D);
        if (ver_p_scratch.size() < (size_t)N * PD) ver_p_scratch.resize((size_t)N * PD);
        if (ver_draft_scratch.size() < (size_t)B * k_draft) ver_draft_scratch.resize((size_t)B * k_draft);
        if (dec_pos_scratch.size() < (size_t)B) dec_pos_scratch.resize((size_t)B);
        if (dec_lid_scratch.size() < (size_t)B) dec_lid_scratch.resize((size_t)B);
        if (dec_lsc_scratch.size() < (size_t)B) dec_lsc_scratch.resize((size_t)B);

        int32_t seq_all[32] = {0}, gp1_all[32] = {0}, gp2_all[32] = {0}, pos_all[32] = {0};
        bool any_lora = false;
        for (int b = 0; b < B; b++) {
            int p0 = pos_vec[b];
            if (p0 < 0) p0 = 0;
            if (p0 + T > max_c) p0 = std::max(0, max_c - T);
            dec_pos_scratch[b] = p0;
            int lid = (slot_lora_ids && cfg.lora_bank_k > 0) ? slot_lora_ids[b] : 0;
            if (lid < 0 || lid >= (int)cfg.lora_bank_k) lid = 0;
            if (lid > 0) any_lora = true;
            dec_lid_scratch[b] = lid;
            dec_lsc_scratch[b] = (lid > 0) ? (slot_lora_scales ? slot_lora_scales[b] : 1.0f) : 0.0f;

            int32_t seq_t[8] = {0};
            seq_t[0] = cur_toks[b];
            for (int s = 0; s < k_draft; s++) {
                int32_t dt = draft_toks[b * k_draft + s];
                ver_draft_scratch[(size_t)b * k_draft + s] = dt;
                seq_t[s + 1] = dt;
            }
            int32_t gp2 = prev2_toks[b], gp1 = prev1_toks[b];
            for (int t = 0; t < T; t++) {
                int idx_n = b * T + t;
                seq_all[idx_n] = seq_t[t];
                gp1_all[idx_n] = gp1;
                gp2_all[idx_n] = gp2;
                pos_all[idx_n] = p0 + t;
                gp2 = gp1;
                gp1 = seq_t[t];
            }
        }
        std::atomic<bool> ple_ok{true};
        #pragma omp parallel for schedule(static) if(N >= 4)
        for (int idx_n = 0; idx_n < N; idx_n++) {
            embed_token_hc(seq_all[idx_n], ver_x_scratch.data() + (size_t)idx_n * H * D);
            if (!gather_ple_single(gp2_all[idx_n], gp1_all[idx_n], seq_all[idx_n], pos_all[idx_n], ver_p_scratch.data() + (size_t)idx_n * PD)) {
                ple_ok.store(false);
            }
        }
        if (!ple_ok.load()) return false;

        PtExecutable exe_fast = (!any_lora && B == 1 && k_draft == 7) ? exe_verify_b1_k7_fast : nullptr;
        PtExecutable exe = exe_fast ? exe_fast : exe_base;
        const bool ver_has_lora = (cfg.lora_bank_k > 0) && (exe_fast == nullptr);

        int32_t sbase_i = slot_base;
        PtReplicatedBuffer b_x{}, b_p{}, b_dt{}, b_sb{}, b_pos{}, b_lid{}, b_lsc{};
        int64_t dx[3] = { N, H, D }, dp[2] = { N, PD }, ddt[2] = { B, k_draft }, dpos[1] = { B };
        UploadJob ujobs[7] = {
            { ver_x_scratch.data(),     nullptr, PJRT_Buffer_Type_BF16, dx,      3, &b_x },
            { ver_p_scratch.data(),     nullptr, PJRT_Buffer_Type_BF16, dp,      2, &b_p },
            { ver_draft_scratch.data(), nullptr, PJRT_Buffer_Type_S32,  ddt,     2, &b_dt },
            { &sbase_i,                 nullptr, PJRT_Buffer_Type_S32,  nullptr, 0, &b_sb },
            { dec_pos_scratch.data(),   nullptr, PJRT_Buffer_Type_S32,  dpos,    1, &b_pos },
            { dec_lid_scratch.data(),   nullptr, PJRT_Buffer_Type_S32,  dpos,    1, &b_lid },
            { dec_lsc_scratch.data(),   nullptr, PJRT_Buffer_Type_F32,  dpos,    1, &b_lsc }
        };
        if (!upload_batch(ujobs, ver_has_lora ? 7 : 5)) return false;

        PtReplicatedBuffer *args[78];
        int ai = 0;
        args[ai++] = &b_x; args[ai++] = &b_p; args[ai++] = &b_dt; args[ai++] = &b_sb; args[ai++] = &b_pos;
        if (ver_has_lora) { args[ai++] = &b_lid; args[ai++] = &b_lsc; }
        int st0 = ai;
        args[ai++] = &st_ple_hist; args[ai++] = &st_gdn_conv; args[ai++] = &st_gdn_s;
        args[ai++] = &st_qsa_k; args[ai++] = &st_qsa_v; args[ai++] = &st_h_nextn;
        args[ai++] = &spec_ple; args[ai++] = &spec_gc; args[ai++] = &spec_gs; args[ai++] = &spec_h;
        for (int w = 0; w < num_wt; w++) args[ai++] = &wt[w];
        if (ver_has_lora) {
            for (int bi = 0; bi < 12; bi++) args[ai++] = &lb[bi];
        }

        const bool ver_has_dft = has_dflash && (B == 1) && (k_draft == 7);
        last_ver_df_kv_committed = false;
        PtReplicatedBuffer b_tids{}, b_tlog{}, b_ac{}, b_dft{};
        PtReplicatedBuffer d[10]{};
        PtReplicatedBuffer *outs[14] = {
            &b_tids, &b_tlog, &b_ac,
            &d[0], &d[1], &d[2], &d[3], &d[4], &d[5], &d[6], &d[7], &d[8], &d[9],
            &b_dft
        };
        PtDonationPair dons[10];
        for (int i = 0; i < 10; i++) dons[i] = { st0 + i, 3 + i };

        double t_exec0 = now_sec();
        PtStatus st = pt_execute_replicated_async(exe, exec_devs, (size_t)ai, args, ver_has_dft ? 14u : 13u, outs, dons, 10,
                                                  nullptr, 0, (int)launch_seq.fetch_add(1), nullptr);
        flush_deferred_garbage();
        bool ok = (st == PT_OK);
        if (ok && ver_has_dft && exe_dflash_ctx_kv_ver8 && slot_base >= 0 && slot_base < spec_slots) {
            PtReplicatedBuffer *kv_args[14] = {
                &b_dft, &b_sb, &b_pos, &b_ac,
                &df_k_ring, &df_v_ring, &df_ring_pos,
                &df_wt[DF_W_FC_LOC], &df_wt[DF_W_HNORM],
                &df_wt[DF_W_WK], &df_wt[DF_W_WV], &df_wt[DF_W_KNORM],
                &df_wt[DF_W_INV_HI], &df_wt[DF_W_INV_LO]
            };
            PtReplicatedBuffer ko0{}, ko1{}, ko2{};
            PtReplicatedBuffer *kv_outs[3] = { &ko0, &ko1, &ko2 };
            PtDonationPair kv_dons[3] = { {4, 0}, {5, 1}, {6, 2} };
            if (pt_execute_replicated_async(exe_dflash_ctx_kv_ver8, exec_devs, 14, kv_args, 3, kv_outs, kv_dons, 3,
                                            nullptr, 0, (int)launch_seq.fetch_add(1), nullptr) == PT_OK) {
                last_ver_df_kv_committed = true;
            } else {
                ok = false;
            }
            defer_replicated_destroy(ko0); defer_replicated_destroy(ko1); defer_replicated_destroy(ko2);
        }
        out_top_ids.resize((size_t)N * K);
        if (need_logits) out_top_logits.resize((size_t)N * K);
        ok = ok &&
             pt_download_buffer(b_tids.dev[0], out_top_ids.data(), (size_t)N * K * sizeof(int32_t)) == PT_OK &&
             (!need_logits || pt_download_buffer(b_tlog.dev[0], out_top_logits.data(), (size_t)N * K * sizeof(float)) == PT_OK) &&
             pt_download_buffer(b_ac.dev[0], out_auto_commit_idx, (size_t)B * sizeof(int32_t)) == PT_OK;
        double sec = now_sec() - t_exec0;
        defer_replicated_destroy(last_ver_dft);
        defer_replicated_destroy(b_dft);
        defer_replicated_destroy(b_x); defer_replicated_destroy(b_p); defer_replicated_destroy(b_dt);
        defer_replicated_destroy(b_sb); defer_replicated_destroy(b_pos);
        defer_replicated_destroy(b_lid); defer_replicated_destroy(b_lsc);
        defer_replicated_destroy(b_tids); defer_replicated_destroy(b_tlog); defer_replicated_destroy(b_ac);
        for (int i = 0; i < 10; i++) defer_replicated_destroy(d[i]);
        if (out_sec) *out_sec = sec;
        if (!ok) fprintf(stderr, "[q4-serve] verify_b%d_k%d execute failed: %s\n", B, k_draft, pt_log());
        return ok;
    }

    /* Fast (< 0.15 ms) on-device state rollback/commit from spec_* ring into st_* */
    bool spec_commit_batch(int B, int slot_base, const int32_t *commit_idx) {
        PtExecutable exe = executable_for_spec_commit(B);
        if (!exe || B > spec_slots) return false;
        int32_t sb_i = slot_base;
        int64_t db[1] = { B };
        PtReplicatedBuffer b_sb{}, b_ci{};
        UploadJob ujobs[2] = {
            { &sb_i,      nullptr, PJRT_Buffer_Type_S32, nullptr, 0, &b_sb },
            { commit_idx, nullptr, PJRT_Buffer_Type_S32, db,      1, &b_ci }
        };
        if (!upload_batch(ujobs, 2)) return false;
        PtReplicatedBuffer *args[10] = {
            &b_sb, &b_ci,
            &st_ple_hist, &st_gdn_conv, &st_gdn_s, &st_h_nextn,
            &spec_ple, &spec_gc, &spec_gs, &spec_h
        };
        PtReplicatedBuffer d0{}, d1{}, d2{}, d3{};
        PtReplicatedBuffer *outs[4] = { &d0, &d1, &d2, &d3 };
        PtDonationPair dons[4] = { {2, 0}, {3, 1}, {4, 2}, {5, 3} };
        PtStatus st = pt_execute_replicated_async(exe, exec_devs, 10, args, 4, outs, dons, 4,
                                                  nullptr, 0, (int)launch_seq.fetch_add(1), nullptr);
        pt_replicated_destroy(&b_sb); pt_replicated_destroy(&b_ci);
        pt_replicated_destroy(&d0); pt_replicated_destroy(&d1);
        pt_replicated_destroy(&d2); pt_replicated_destroy(&d3);
        if (st != PT_OK) { fprintf(stderr, "[q4-serve] spec_commit_b%d failed: %s\n", B, pt_log()); return false; }
        return true;
    }

    static int32_t sample_topk(const int32_t *ids, const float *logits, int K,
                               double temperature, double top_p, int top_k, uint64_t &rng) {
        if (temperature <= 1e-5 || top_k == 1) return ids[0];
        int use_k = (top_k > 0 && top_k < K) ? top_k : K;
        float mx = logits[0];
        std::vector<double> probs(use_k);
        double sum = 0.0;
        for (int i = 0; i < use_k; i++) {
            double v = exp(((double)logits[i] - (double)mx) / temperature);
            probs[i] = v;
            sum += v;
        }
        if (sum <= 0.0) return ids[0];
        for (int i = 0; i < use_k; i++) probs[i] /= sum;
        int cut = use_k;
        if (top_p > 0.0 && top_p < 1.0) {
            double cum = 0.0;
            for (int i = 0; i < use_k; i++) {
                cum += probs[i];
                if (cum >= top_p) { cut = i + 1; break; }
            }
        }
        double rsum = 0.0;
        for (int i = 0; i < cut; i++) rsum += probs[i];
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double u = ((double)(rng >> 11) * (1.0 / 9007199254740992.0)) * rsum;
        double acc = 0.0;
        for (int i = 0; i < cut; i++) {
            acc += probs[i];
            if (u <= acc) return ids[i];
        }
        return ids[cut - 1];
    }

    static int32_t sample_topk_penalized(
        const int32_t *ids, const float *logits, int K,
        double temperature, double top_p, int top_k,
        double presence_penalty, double frequency_penalty,
        const std::unordered_map<int32_t, int32_t> *gen_counts,
        uint64_t &rng
    ) {
        if ((presence_penalty == 0.0 && frequency_penalty == 0.0) ||
            gen_counts == nullptr || gen_counts->empty()) {
            return sample_topk(ids, logits, K, temperature, top_p, top_k, rng);
        }
        int cap = (K > 256) ? 256 : K;
        if (cap <= 0) return 0;
        struct Cand { float lg; int32_t id; int rank; };
        Cand cands[256];
        for (int i = 0; i < cap; i++) {
            float lg = logits[i];
            auto it = gen_counts->find(ids[i]);
            if (it != gen_counts->end() && it->second > 0) {
                lg -= (float)presence_penalty + (float)it->second * (float)frequency_penalty;
            }
            cands[i] = {lg, ids[i], i};
        }
        std::sort(cands, cands + cap, [](const Cand &a, const Cand &b) {
            if (a.lg != b.lg) return a.lg > b.lg;
            return a.rank < b.rank;
        });
        int32_t s_ids[256];
        float s_lg[256];
        for (int i = 0; i < cap; i++) {
            s_ids[i] = cands[i].id;
            s_lg[i] = cands[i].lg;
        }
        return sample_topk(s_ids, s_lg, cap, temperature, top_p, top_k, rng);
    }

    static void apply_sliding_4gram_loop_guard(
        const int32_t *full_tokens, int full_len, int prompt_limit,
        const int32_t *in_ids, const float *in_logits, int K,
        int32_t *out_ids, float *out_logits
    ) {
        int cap = (K > 256) ? 256 : K;
        for (int i = 0; i < cap; i++) {
            out_ids[i] = in_ids[i];
            out_logits[i] = in_logits[i];
        }
        int gen_n = full_len - prompt_limit;
        if (gen_n < 20 || cap <= 0) return;

        const int w0 = std::max(prompt_limit, full_len - 512);
        const int32_t p1 = full_tokens[full_len - 1];

        /* 1. Single-token tail run >= 24 (never fires on 64-bit hex/binary literals <= 16 digits,
              immediately breaks runaway " \ \ \ ..." ASCII padding loops) */
        int tail_run = 1;
        for (int j = full_len - 2; j >= w0 && full_tokens[j] == p1; j--) tail_run++;

        /* 2. Exact 16-token prefix match (15-tok context + next_tok = 16-gram) >= 3 prior occurrences
              in the last 512 generated tokens */
        std::unordered_map<int32_t, int> ng16_hits;
        if (full_len - w0 >= 16) {
            const int32_t *ctx15 = full_tokens + (full_len - 15);
            for (int j = w0; j <= full_len - 16; j++) {
                bool eq = true;
                for (int m = 0; m < 15; m++) {
                    if (full_tokens[j + m] != ctx15[m]) { eq = false; break; }
                }
                if (eq) {
                    ng16_hits[full_tokens[j + 15]] += 1;
                    j += 15; /* non-overlapping 16-gram occurrences */
                }
            }
        }
        if (ng16_hits.empty() && tail_run < 24) return;

        struct Cand { float lg; int32_t id; int rank; };
        Cand cands[256];
        bool changed = false;
        for (int i = 0; i < cap; i++) {
            float lg = in_logits[i];
            int32_t cid = in_ids[i];
            auto it = ng16_hits.find(cid);
            if (it != ng16_hits.end() && it->second >= 3) {
                lg -= 3.0f * (float)(it->second - 2);
                changed = true;
            }
            if (cid == p1 && tail_run >= 24) {
                lg -= 3.0f * (float)(tail_run - 23);
                changed = true;
            }
            cands[i] = {lg, cid, i};
        }
        if (!changed) return;
        std::sort(cands, cands + cap, [](const Cand &a, const Cand &b) {
            if (a.lg != b.lg) return a.lg > b.lg;
            return a.rank < b.rank;
        });
        for (int i = 0; i < cap; i++) {
            out_ids[i] = cands[i].id;
            out_logits[i] = cands[i].lg;
        }
    }

    /* Exact speculative rejection sampling against top-K target logits for greedy draft tokens.
       For greedy (temperature <= 1e-5 || top_k == 1): bit-exact greedy comparison.
       For stochastic sampling: accepts draft d with prob min(1, p_target(d)) and samples from
       residual (p_target - 1_d)_+ on first rejection, preserving exact target distribution! */
    static void accept_spec_tokens(
        const int32_t *draft_toks, int k_draft,
        const int32_t *top_ids_bt, const float *top_logits_bt, int K,
        double temperature, double top_p, int top_k, uint64_t &rng,
        int &out_raw_accept, int32_t &out_bonus_tok
    ) {
        if (temperature <= 1e-5 || top_k == 1) {
            int acc = 0;
            while (acc < k_draft && draft_toks[acc] == top_ids_bt[(size_t)acc * K]) acc++;
            out_raw_accept = acc;
            out_bonus_tok = top_ids_bt[(size_t)acc * K];
            return;
        }
        int use_k = (top_k > 0 && top_k < K) ? top_k : K;
        std::vector<double> probs((size_t)use_k);
        for (int t = 0; t < k_draft; t++) {
            const int32_t *ids = top_ids_bt + (size_t)t * K;
            const float *lg = top_logits_bt + (size_t)t * K;
            float mx = lg[0];
            double sum = 0.0;
            for (int i = 0; i < use_k; i++) {
                double v = exp(((double)lg[i] - (double)mx) / temperature);
                probs[(size_t)i] = v;
                sum += v;
            }
            if (sum <= 0.0) { out_raw_accept = t; out_bonus_tok = ids[0]; return; }
            for (int i = 0; i < use_k; i++) probs[(size_t)i] /= sum;
            int cut = use_k;
            if (top_p > 0.0 && top_p < 1.0) {
                double cum = 0.0;
                for (int i = 0; i < use_k; i++) {
                    cum += probs[(size_t)i];
                    if (cum >= top_p) { cut = i + 1; break; }
                }
            }
            double rsum = 0.0;
            for (int i = 0; i < cut; i++) rsum += probs[(size_t)i];
            int match_i = -1;
            for (int i = 0; i < cut; i++) {
                if (ids[i] == draft_toks[t]) { match_i = i; break; }
            }
            double p_d = (match_i >= 0 && rsum > 0.0) ? (probs[(size_t)match_i] / rsum) : 0.0;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u = (double)(rng >> 11) * (1.0 / 9007199254740992.0);
            if (u < p_d) continue; /* accepted! */
            /* Rejected at t: sample from residual p_target excluding draft_toks[t] */
            double rem_sum = 0.0;
            for (int i = 0; i < cut; i++) {
                if (i == match_i) probs[(size_t)i] = 0.0;
                rem_sum += probs[(size_t)i];
            }
            out_raw_accept = t;
            if (rem_sum <= 1e-12) { out_bonus_tok = ids[0]; return; }
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u2 = ((double)(rng >> 11) * (1.0 / 9007199254740992.0)) * rem_sum;
            double acc_p = 0.0;
            out_bonus_tok = ids[0];
            for (int i = 0; i < cut; i++) {
                acc_p += probs[(size_t)i];
                if (u2 <= acc_p && probs[(size_t)i] > 0.0) { out_bonus_tok = ids[i]; break; }
            }
            return;
        }
        /* All k_draft accepted! Sample bonus token at position k_draft */
        out_raw_accept = k_draft;
        out_bonus_tok = sample_topk(top_ids_bt + (size_t)k_draft * K, top_logits_bt + (size_t)k_draft * K,
                                    K, temperature, top_p, top_k, rng);
    }

    /* IE-20: Initialize co-resident L11-L24 surgical LoRA FP32 master + AdamW state & training micro-batches */
    bool init_v2_interleave_buffers_and_data() {
        if (!cli.enable_v2_interleave || v2_n_params <= 0 || v2_staging_slot <= 0) return true;
        const int LG = 30, LQ = 10, D = (int)cfg.n_embd, LRK = (int)cfg.lora_rank;
        const int NG = 10, G_ST = 9, NQ = 4, Q_ST = 2;
        const bool use_tp = cfg.tp_attn && exec_devs > 1;
        const int R_ATTN = use_tp ? (int)exec_devs : 1;
        const int HK_loc = (int)cfg.gdn_k_heads / R_ATTN, HV_loc = (int)cfg.gdn_v_heads / R_ATTN;
        const int GD = (int)cfg.gdn_head_dim, AD = (int)cfg.qsa_head_dim;
        const int VD_loc = HV_loc * GD, CD_loc = 2 * HK_loc * GD + VD_loc;
        const int HQ_loc = (int)cfg.qsa_heads / R_ATTN;
        const int HKV_full = (int)cfg.qsa_kv_heads;
        const int HKV_loc = use_tp ? ((HKV_full >= R_ATTN) ? (HKV_full / R_ATTN) : 1) : HKV_full;
        const int QD_loc = HQ_loc * AD, KVD_loc = HKV_loc * AD;

        /* Standard LoRA init: small deterministic Kaiming A, exact 0.0f B -> exact 0.0 delta at step 0! */
        std::vector<float> h_theta((size_t)v2_n_params, 0.0f);
        std::vector<float> h_zeros((size_t)v2_n_params, 0.0f);
        uint64_t rng = 0x51a0c0de1240ULL;
        auto next_small = [&](float scale) -> float {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float u = (float)((rng >> 40) & 0xFFFFFFu) / 16777216.0f;
            return (u * 2.0f - 1.0f) * scale;
        };
        auto fill_a = [&](size_t off, size_t cnt, float scale) {
            for (size_t i = 0; i < cnt; i++) h_theta[off + i] = next_small(scale);
        };
        size_t off = 0;
        const float sc_d = 1.0f / sqrtf((float)D);
        const float sc_vd = 1.0f / sqrtf((float)VD_loc);
        const float sc_qd = 1.0f / sqrtf((float)QD_loc);
        size_t c0 = (size_t)NG * LRK * D;         fill_a(off, c0, sc_d);  off += c0;
        size_t c1 = (size_t)NG * CD_loc * LRK;                            off += c1; /* B = 0 */
        size_t c2 = (size_t)NG * LRK * VD_loc;    fill_a(off, c2, sc_vd); off += c2;
        size_t c3 = (size_t)NG * D * LRK;                                 off += c3; /* B = 0 */
        size_t c4 = (size_t)NQ * LRK * D;         fill_a(off, c4, sc_d);  off += c4;
        size_t c5 = (size_t)NQ * (2 * QD_loc) * LRK;                      off += c5; /* B = 0 */
        size_t c6 = (size_t)NQ * LRK * D;         fill_a(off, c6, sc_d);  off += c6;
        size_t c7 = (size_t)NQ * KVD_loc * LRK;                           off += c7; /* B = 0 */
        size_t c8 = (size_t)NQ * LRK * D;         fill_a(off, c8, sc_d);  off += c8;
        size_t c9 = (size_t)NQ * KVD_loc * LRK;                           off += c9; /* B = 0 */
        size_t c10 = (size_t)NQ * LRK * QD_loc;   fill_a(off, c10, sc_qd);off += c10;
        size_t c11 = (size_t)NQ * D * LRK;                                off += c11; /* B = 0 */

        /* Mirror initial staging A into host lb[staging_slot] before upload (B=0 => zero delta at step 0) */
        const size_t ks = (size_t)v2_staging_slot;
        size_t roff = 0;
        auto write_repl_slot = [&](std::vector<uint16_t> &dst, int NL, int st, int M, int d1, int d2) {
            for (int m = 0; m < M; m++) {
                size_t base = ((ks * (size_t)NL + (size_t)(st + m)) * (size_t)d1) * (size_t)d2;
                size_t n = (size_t)d1 * (size_t)d2;
                for (size_t i = 0; i < n; i++) dst[base + i] = q4_f32_to_bf16(h_theta[roff + (size_t)m * n + i]);
            }
            roff += (size_t)M * (size_t)d1 * (size_t)d2;
        };
        auto write_shard_slot = [&](std::vector<std::vector<uint16_t>> &dst, int NL, int st, int M, int d1, int d2) {
            for (int r = 0; r < R_ATTN; r++) {
                for (int m = 0; m < M; m++) {
                    size_t base = ((ks * (size_t)NL + (size_t)(st + m)) * (size_t)d1) * (size_t)d2;
                    size_t n = (size_t)d1 * (size_t)d2;
                    for (size_t i = 0; i < n; i++) dst[(size_t)r][base + i] = q4_f32_to_bf16(h_theta[roff + (size_t)m * n + i]);
                }
            }
            roff += (size_t)M * (size_t)d1 * (size_t)d2;
        };
        write_repl_slot(h_lb_gdn_qkv_a, LG, G_ST, NG, LRK, D);
        write_shard_slot(h_lb_gdn_qkv_b, LG, G_ST, NG, CD_loc, LRK);
        write_shard_slot(h_lb_gdn_out_a, LG, G_ST, NG, LRK, VD_loc);
        write_repl_slot(h_lb_gdn_out_b, LG, G_ST, NG, D, LRK);
        write_repl_slot(h_lb_qsa_q_a,   LQ, Q_ST, NQ, LRK, D);
        write_shard_slot(h_lb_qsa_q_b,   LQ, Q_ST, NQ, 2 * QD_loc, LRK);
        write_repl_slot(h_lb_qsa_k_a,   LQ, Q_ST, NQ, LRK, D);
        write_shard_slot(h_lb_qsa_k_b,   LQ, Q_ST, NQ, KVD_loc, LRK);
        write_repl_slot(h_lb_qsa_v_a,   LQ, Q_ST, NQ, LRK, D);
        write_shard_slot(h_lb_qsa_v_b,   LQ, Q_ST, NQ, KVD_loc, LRK);
        write_shard_slot(h_lb_qsa_o_a,   LQ, Q_ST, NQ, LRK, QD_loc);
        write_repl_slot(h_lb_qsa_o_b,   LQ, Q_ST, NQ, D, LRK);

        int64_t dp[1] = { v2_n_params };
        if (!upload_replicated_parallel(h_theta.data(), PJRT_Buffer_Type_F32, dp, 1, &v2_theta_f32) ||
            !upload_replicated_parallel(h_zeros.data(), PJRT_Buffer_Type_F32, dp, 1, &v2_adam_m) ||
            !upload_replicated_parallel(h_zeros.data(), PJRT_Buffer_Type_F32, dp, 1, &v2_adam_v)) {
            return false;
        }

        lora_bank_slots[ks].active = true;
        lora_bank_slots[ks].name = "lora_staging";
        lora_bank_slots[ks].path = "v2_interleave_staging";
        lora_bank_slots[ks].scale = 1.0;
        lora_bank_slots[ks].pairs = 10 * 2 + 4 * 4;
        lora_bank_slots[ks].rank = LRK;

        /* Build tokenized T+1 training micro-batches (from --v2-train-data or built-in deterministic corpus) */
        v2_train_batches.clear();
        auto add_text_batch = [&](const std::string &txt) {
            std::vector<int32_t> ids(4096);
            size_t n_tok = 0;
            if (qwen4_tokenize_segment(&tok, txt.data(), txt.size(), 0, ids.data(), ids.size(), &n_tok) != 0 || n_tok < 4u) return;
            ids.resize(n_tok);
            std::vector<int32_t> seq((size_t)(v2_train_seq_len + 1));
            for (int i = 0; i <= v2_train_seq_len; i++) seq[(size_t)i] = ids[(size_t)i % n_tok];
            v2_train_batches.push_back(std::move(seq));
        };
        if (!cli.v2_train_data.empty()) {
            FILE *f = fopen(cli.v2_train_data.c_str(), "rb");
            if (f) {
                char lbuf[4096];
                while (fgets(lbuf, sizeof(lbuf), f) && v2_train_batches.size() < 256) {
                    std::string line(lbuf);
                    if (line.size() >= 16) add_text_batch(line);
                }
                fclose(f);
            }
        }
        if (v2_train_batches.empty()) {
            static const char *const k_default_samples[4] = {
                "The capital of France is Paris. Paris sits along the Seine river and is known for deterministic reasoning and precision engineering.",
                "In Cloud TPU tensor parallelism, sharing immutable trunk weights across serving and background surgical LoRA steps eliminates mode-switch reload latency.",
                "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n",
                "Zero-flip interleaving isolates training updates strictly to staging slot K_train so live serving slots experience zero logit drift prior to quarantine promotion."
            };
            for (int si = 0; si < 4; si++) add_text_batch(k_default_samples[si]);
        }
        v2_ready = (exe_v2_train_step != nullptr && exe_v2_promote_slot != nullptr && !v2_train_batches.empty());
        fprintf(stderr, "[q4-serve] Initialized IE-20 V2 co-resident staging slot %d: %.1f MiB/chip FP32 AdamW, %zu micro-batches (T=%d), ready=%d\n",
                v2_staging_slot, (double)(v2_n_params * 12LL) / 1048576.0, v2_train_batches.size(), v2_train_seq_len, (int)v2_ready);
        return v2_ready;
    }

    void maybe_flush_v2_checkpoint_async() {
        if (cli.v2_checkpoint_dir.empty() || cli.v2_checkpoint_every <= 0) return;
        if (v2_step_num == 0 || (v2_step_num % (uint64_t)cli.v2_checkpoint_every) != 0) return;
        if (v2_ckpt_thr.joinable()) v2_ckpt_thr.join();
        std::shared_ptr<std::vector<float>> snap = std::make_shared<std::vector<float>>((size_t)v2_n_params);
        if (pt_download_buffer(v2_theta_f32.dev[0], snap->data(), (size_t)v2_n_params * sizeof(float)) != PT_OK) return;
        std::string dir = cli.v2_checkpoint_dir;
        uint64_t step_s = v2_step_num;
        double loss_s = v2_last_loss;
        v2_ckpt_thr = std::thread([dir, snap, step_s, loss_s]() {
            (void)mkdir(dir.c_str(), 0755);
            std::string tmp = dir + "/resume_state.bin.tmp";
            std::string dst = dir + "/resume_state.bin";
            FILE *f = fopen(tmp.c_str(), "wb");
            if (!f) return;
            uint64_t hdr[4] = { 0x5632545055434b50ULL, step_s, (uint64_t)snap->size(), 0 };
            (void)fwrite(hdr, sizeof(uint64_t), 4, f);
            (void)fwrite(&loss_s, sizeof(double), 1, f);
            (void)fwrite(snap->data(), sizeof(float), snap->size(), f);
            fclose(f);
            (void)rename(tmp.c_str(), dst.c_str());
        });
    }

    bool run_v2_train_microstep(double &loss_out, double &gnorm_out, int &finite_out, double &step_ms_out) {
        loss_out = 0.0; gnorm_out = 0.0; finite_out = 0; step_ms_out = 0.0;
        if (!v2_ready || !exe_v2_train_step || v2_train_batches.empty()) return false;
        double t0 = now_sec();
        const int T = v2_train_seq_len;
        const int H = (int)cfg.hc_count, D = (int)cfg.n_embd, PD = (int)cfg.ple_dim;
        const auto &seq = v2_train_batches[(size_t)(v2_step_num % v2_train_batches.size())];

        std::vector<uint16_t> x_chunk((size_t)T * H * D, 0);
        for (int t = 0; t < T; t++) embed_token_hc(seq[(size_t)t], x_chunk.data() + (size_t)t * H * D);
        std::vector<uint16_t> ple_chunk;
        if (!prepare_prompt_ple_slice(seq.data(), 0, T, QWEN4_TOK_ENDOFTEXT, QWEN4_TOK_ENDOFTEXT, false, ple_chunk)) {
            return false;
        }
        std::vector<int32_t> tgt((size_t)T);
        std::vector<float> msk((size_t)T, 1.0f);
        for (int t = 0; t < T; t++) tgt[(size_t)t] = seq[(size_t)(t + 1)];

        int32_t lid_i = v2_staging_slot;
        float lsc_f = 1.0f;
        float hp[6] = { (float)cli.v2_lr, 0.9f, 0.999f, 1e-8f, 0.01f, 1.0f };
        double step_d = (double)(v2_step_num + 1ULL);
        float bc[2] = {
            (float)(1.0 / (1.0 - pow(0.9, step_d))),
            (float)(1.0 / (1.0 - pow(0.999, step_d)))
        };

        PtReplicatedBuffer b_x{}, b_p{}, b_tgt{}, b_msk{}, b_lid{}, b_lsc{}, b_hp{}, b_bc{};
        int64_t dx[3] = { T, H, D }, dp[2] = { T, PD }, dt[1] = { T }, d6[1] = { 6 }, d2[1] = { 2 };
        bool up_ok =
            pt_upload_replicated(exec_devs, x_chunk.data(), PJRT_Buffer_Type_BF16, dx, 3, &b_x) == PT_OK &&
            pt_upload_replicated(exec_devs, ple_chunk.data(), PJRT_Buffer_Type_BF16, dp, 2, &b_p) == PT_OK &&
            pt_upload_replicated(exec_devs, tgt.data(), PJRT_Buffer_Type_S32, dt, 1, &b_tgt) == PT_OK &&
            pt_upload_replicated(exec_devs, msk.data(), PJRT_Buffer_Type_F32, dt, 1, &b_msk) == PT_OK &&
            pt_upload_replicated(exec_devs, &lid_i, PJRT_Buffer_Type_S32, nullptr, 0, &b_lid) == PT_OK &&
            pt_upload_replicated(exec_devs, &lsc_f, PJRT_Buffer_Type_F32, nullptr, 0, &b_lsc) == PT_OK &&
            pt_upload_replicated(exec_devs, hp, PJRT_Buffer_Type_F32, d6, 1, &b_hp) == PT_OK &&
            pt_upload_replicated(exec_devs, bc, PJRT_Buffer_Type_F32, d2, 1, &b_bc) == PT_OK;
        if (!up_ok) {
            pt_replicated_destroy(&b_x); pt_replicated_destroy(&b_p); pt_replicated_destroy(&b_tgt);
            pt_replicated_destroy(&b_msk); pt_replicated_destroy(&b_lid); pt_replicated_destroy(&b_lsc);
            pt_replicated_destroy(&b_hp); pt_replicated_destroy(&b_bc);
            return false;
        }

        PtReplicatedBuffer *args[72];
        int ai = 0;
        args[ai++] = &b_x; args[ai++] = &b_p; args[ai++] = &b_tgt; args[ai++] = &b_msk;
        args[ai++] = &b_lid; args[ai++] = &b_lsc; args[ai++] = &b_hp; args[ai++] = &b_bc;
        int ad0 = ai;
        args[ai++] = &v2_theta_f32; args[ai++] = &v2_adam_m; args[ai++] = &v2_adam_v;
        for (int w = 0; w < num_wt; w++) args[ai++] = &wt[w];
        int lb0 = ai;
        for (int bi = 0; bi < 12; bi++) args[ai++] = &lb[bi];

        PtReplicatedBuffer b_loss{}, b_gn{}, b_fin{}, d_ad[3]{}, d_lb[12]{};
        PtReplicatedBuffer *outs[18] = {
            &b_loss, &b_gn, &b_fin,
            &d_ad[0], &d_ad[1], &d_ad[2],
            &d_lb[0], &d_lb[1], &d_lb[2], &d_lb[3], &d_lb[4], &d_lb[5],
            &d_lb[6], &d_lb[7], &d_lb[8], &d_lb[9], &d_lb[10], &d_lb[11]
        };
        PtDonationPair dons[15] = {
            {ad0 + 0, 3}, {ad0 + 1, 4}, {ad0 + 2, 5},
            {lb0 + 0, 6}, {lb0 + 1, 7}, {lb0 + 2, 8}, {lb0 + 3, 9},
            {lb0 + 4, 10}, {lb0 + 5, 11}, {lb0 + 6, 12}, {lb0 + 7, 13},
            {lb0 + 8, 14}, {lb0 + 9, 15}, {lb0 + 10, 16}, {lb0 + 11, 17}
        };

        double sec = 0.0;
        PtStatus st = pt_execute_replicated(exe_v2_train_step, exec_devs, (size_t)ai, args, 18, outs, dons, 15,
                                            nullptr, 0, (int)launch_seq.fetch_add(1), &sec);
        bool ok = (st == PT_OK);
        float lf = 0.0f, gnf = 0.0f;
        int32_t fin_i = 0;
        if (ok) {
            ok = (pt_download_buffer(b_loss.dev[0], &lf, sizeof(float)) == PT_OK &&
                  pt_download_buffer(b_gn.dev[0], &gnf, sizeof(float)) == PT_OK &&
                  pt_download_buffer(b_fin.dev[0], &fin_i, sizeof(int32_t)) == PT_OK);
        }
        pt_replicated_destroy(&b_x); pt_replicated_destroy(&b_p); pt_replicated_destroy(&b_tgt);
        pt_replicated_destroy(&b_msk); pt_replicated_destroy(&b_lid); pt_replicated_destroy(&b_lsc);
        pt_replicated_destroy(&b_hp); pt_replicated_destroy(&b_bc);
        pt_replicated_destroy(&b_loss); pt_replicated_destroy(&b_gn); pt_replicated_destroy(&b_fin);
        for (int i = 0; i < 3; i++) pt_replicated_destroy(&d_ad[i]);
        for (int i = 0; i < 12; i++) pt_replicated_destroy(&d_lb[i]);
        if (!ok) {
            fprintf(stderr, "[q4-serve] V2 train micro-step execute failed: %s\n", pt_log());
            return false;
        }
        double elapsed_ms = (now_sec() - t0) * 1000.0;
        loss_out = (double)lf;
        gnorm_out = (double)gnf;
        finite_out = (int)fin_i;
        step_ms_out = elapsed_ms;
        v2_last_loss = loss_out;
        v2_last_grad_norm = gnorm_out;
        v2_last_step_ms = elapsed_ms;
        if (fin_i != 0) {
            v2_step_num++;
            maybe_flush_v2_checkpoint_async();
        }
        return true;
    }

    bool verify_v2_quarantine_receipt(int target_slot, const coax_t_DqpV2PromoteClaim &claim,
                                      const std::vector<uint8_t> &ed_sig64,
                                      const std::vector<uint8_t> &ml_sig3309,
                                      const std::vector<uint8_t> &trusted_ed_pk32,
                                      const std::vector<uint8_t> &trusted_ml_pk1952,
                                      int64_t now_s,
                                      const uint8_t *actual_staged_sha32,
                                      std::string &err) const {
        if (ed_sig64.size() != 64u || ml_sig3309.size() != 3309u ||
            trusted_ed_pk32.size() != 32u || trusted_ml_pk1952.size() != 1952u || !actual_staged_sha32) {
            err = "unverified_ch274_quarantine_receipt: missing or malformed hybrid Ed25519+ML-DSA-65 signature/pubkey";
            return false;
        }
        coax_v_u8 ed_sv{ const_cast<uint8_t *>(ed_sig64.data()), 64 };
        coax_v_u8 ml_sv{ const_cast<uint8_t *>(ml_sig3309.data()), 3309 };
        coax_v_u8 ed_pv{ const_cast<uint8_t *>(trusted_ed_pk32.data()), 32 };
        coax_v_u8 ml_pv{ const_cast<uint8_t *>(trusted_ml_pk1952.data()), 1952 };
        coax_v_u8 sh_v{ const_cast<uint8_t *>(actual_staged_sha32), 32 };
        uint8_t st = dqs_verify_v2_promote_receipt(
            claim, ed_sv, ml_sv, ed_pv, ml_pv,
            (int64_t)target_slot, (int64_t)v2_staging_slot,
            (int64_t)v2_step_num, now_s, sh_v);
        if (st != (uint8_t)COAX_DqpStatus_ok) {
            err = "unverified_ch274_quarantine_receipt: rejected by #authority dqs_verify_v2_promote_receipt (code=" +
                  std::to_string((int)st) + ")";
            return false;
        }
        return true;
    }

    bool promote_v2_staging_to_slot(int target_slot,
                                    const coax_t_DqpV2PromoteClaim &claim,
                                    const std::vector<uint8_t> &ed_sig64,
                                    const std::vector<uint8_t> &ml_sig3309,
                                    const std::vector<uint8_t> &trusted_ed_pk32,
                                    const std::vector<uint8_t> &trusted_ml_pk1952,
                                    int64_t now_s,
                                    const std::string &name,
                                    double &promote_ms_out,
                                    int &http_status_out,
                                    std::string &err) {
        promote_ms_out = 0.0;
        http_status_out = 400;
        if (!v2_ready || !exe_v2_promote_slot) { err = "V2 interleave is not enabled"; return false; }

        /* #1255 (SEC-04): Hash live v2_theta_f32 staging weights and cryptographically verify signed Ch 274 receipt */
        std::vector<float> staged_host((size_t)v2_n_params);
        if (pt_download_buffer(v2_theta_f32.dev[0], staged_host.data(),
                               (size_t)v2_n_params * sizeof(float)) != PT_OK) {
            http_status_out = 500;
            err = "failed reading staged V2 theta buffer for Ch 274 digest check";
            return false;
        }
        uint8_t actual_sha32[32] = {0};
        {
            coax_v_u8 sv{ reinterpret_cast<uint8_t *>(staged_host.data()),
                          (int64_t)(staged_host.size() * sizeof(float)) };
            coax_v_u8 outv{ actual_sha32, 32 };
            if (!tm_sha256_bytes(sv, outv)) {
                http_status_out = 500;
                err = "failed computing SHA-256 of staged V2 theta";
                return false;
            }
        }
        if (!verify_v2_quarantine_receipt(target_slot, claim, ed_sig64, ml_sig3309,
                                          trusted_ed_pk32, trusted_ml_pk1952, now_s, actual_sha32, err)) {
            http_status_out = 403;
            return false;
        }

        coax_t_TpuV2PromoteDecision dec = tpu_v2_promote_staging(
            v2_policy_cfg, (int64_t)v2_active_promoted_slot, (int64_t)target_slot,
            /*quarantine_passed=*/true, (int64_t)v2_step_num);
        if (!dec.allowed) {
            err = "promotion denied by #authority tpu_v2_promote_staging (requires quarantine_passed=true, train_steps>=1, target_slot in 1..K_train-1)";
            return false;
        }
        double t0 = now_sec();
        int32_t src_i = v2_staging_slot;
        int32_t dst_i = (int32_t)dec.next_active_slot;
        PtReplicatedBuffer b_src{}, b_dst{};
        if (pt_upload_replicated(exec_devs, &src_i, PJRT_Buffer_Type_S32, nullptr, 0, &b_src) != PT_OK ||
            pt_upload_replicated(exec_devs, &dst_i, PJRT_Buffer_Type_S32, nullptr, 0, &b_dst) != PT_OK) {
            pt_replicated_destroy(&b_src); pt_replicated_destroy(&b_dst);
            err = "failed uploading promotion slot indices";
            return false;
        }
        PtReplicatedBuffer *args[14];
        args[0] = &b_src; args[1] = &b_dst;
        for (int i = 0; i < 12; i++) args[2 + i] = &lb[i];
        PtReplicatedBuffer d_lb[12]{};
        PtReplicatedBuffer *outs[12];
        PtDonationPair dons[12];
        for (int i = 0; i < 12; i++) { outs[i] = &d_lb[i]; dons[i] = { 2 + i, i }; }
        double sec = 0.0;
        PtStatus st = pt_execute_replicated(exe_v2_promote_slot, exec_devs, 14, args, 12, outs, dons, 12,
                                            nullptr, 0, (int)launch_seq.fetch_add(1), &sec);
        pt_replicated_destroy(&b_src); pt_replicated_destroy(&b_dst);
        for (int i = 0; i < 12; i++) pt_replicated_destroy(&d_lb[i]);
        if (st != PT_OK) { err = pt_log(); return false; }

        promote_ms_out = (now_sec() - t0) * 1000.0;
        v2_active_promoted_slot = (int)dec.next_active_slot;
        auto &sl = lora_bank_slots[(size_t)v2_active_promoted_slot];
        sl.active = true;
        sl.name = name.empty() ? ("v2_promoted_s" + std::to_string(v2_step_num)) : name;
        sl.path = "v2_promoted_step_" + std::to_string(v2_step_num);
        sl.scale = 1.0;
        sl.pairs = 10 * 2 + 4 * 4;
        sl.rank = (int)cfg.lora_rank;
        return true;
    }

    void shutdown() {
        up_pool.stop();
        if (v2_ckpt_thr.joinable()) v2_ckpt_thr.join();
        flush_deferred_garbage();
        if (exe_v2_train_step) { pt_executable_destroy(exe_v2_train_step); exe_v2_train_step = nullptr; }
        if (exe_v2_promote_slot) { pt_executable_destroy(exe_v2_promote_slot); exe_v2_promote_slot = nullptr; }
        pt_replicated_destroy(&v2_theta_f32);
        pt_replicated_destroy(&v2_adam_m);
        pt_replicated_destroy(&v2_adam_v);
        auto kill_exe = [](PtExecutable &ex) { if (ex) { pt_executable_destroy(ex); ex = nullptr; } };
        for (auto &pb : pf_buckets) {
            kill_exe(pb.exe_pf);
            kill_exe(pb.exe_pf_fast);
            kill_exe(pb.exe_mtp_kv);
            kill_exe(pb.exe_df_kv);
        }
        pf_buckets.clear();
        exe_prefill_short = nullptr; exe_prefill = nullptr; exe_prefill_long = nullptr;
        exe_mtp_kv_pf_short = nullptr; exe_mtp_kv_pf = nullptr; exe_mtp_kv_pf_long = nullptr;
        kill_exe(exe_dec_b1); kill_exe(exe_dec_b1_fast);
        kill_exe(exe_dec_b4); kill_exe(exe_dec_b8); kill_exe(exe_dec_b16);
        kill_exe(exe_dec_b32); kill_exe(exe_dec_b64);
        kill_exe(exe_dec_b128); kill_exe(exe_dec_b128_fast);
        kill_exe(exe_dec_b256); kill_exe(exe_dec_b256_fast);
        kill_exe(exe_pf_save_g1);
        kill_exe(exe_pf_load_g1);
        for (auto &ex : exe_pf_extract_g1) { if (ex) pt_executable_destroy(ex); }
        exe_pf_extract_g1.clear();
        for (auto &ex : exe_pf_inject_slot) { if (ex) pt_executable_destroy(ex); }
        exe_pf_inject_slot.clear();
        prefix_pool.clear();
        pt_replicated_destroy(&g1_ple); pt_replicated_destroy(&g1_gc); pt_replicated_destroy(&g1_gs);
        pt_replicated_destroy(&g1_qk_q8); pt_replicated_destroy(&g1_qk_sc);
        pt_replicated_destroy(&g1_qv_q8); pt_replicated_destroy(&g1_qv_sc);
        for (int i = 0; i < 12; i++) pt_replicated_destroy(&lb[i]);
        pt_replicated_destroy(&st_ple_hist);
        pt_replicated_destroy(&st_gdn_conv);
        pt_replicated_destroy(&st_gdn_s);
        pt_replicated_destroy(&st_qsa_k);
        pt_replicated_destroy(&st_qsa_v);
        for (int i = 0; i < 44; i++) pt_replicated_destroy(&wt[i]);
        kill_exe(exe_mtp_draft_b1_k2); kill_exe(exe_mtp_draft_b1_k3);
        kill_exe(exe_mtp_draft_b2_k2); kill_exe(exe_mtp_draft_b4_k2);
        kill_exe(exe_verify_b1_k2); kill_exe(exe_verify_b1_k3);
        kill_exe(exe_verify_b1_k7); kill_exe(exe_verify_b1_k7_fast);
        kill_exe(exe_verify_b2_k2); kill_exe(exe_verify_b4_k2);
        kill_exe(exe_spec_commit_b1); kill_exe(exe_spec_commit_b2); kill_exe(exe_spec_commit_b4);
        kill_exe(exe_dflash_ctx_kv_ver8); kill_exe(exe_dflash_ctx_kv_b1); kill_exe(exe_dflash_draft_b1);
        pt_replicated_destroy(&b_tok_emb_sh);
        for (int i = 0; i < MTP_W_COUNT; i++) pt_replicated_destroy(&mtp_wt[i]);
        for (int i = 0; i < DF_W_COUNT; i++) pt_replicated_destroy(&df_wt[i]);
        pt_replicated_destroy(&df_k_ring); pt_replicated_destroy(&df_v_ring); pt_replicated_destroy(&df_ring_pos);
        pt_replicated_destroy(&last_ver_dft);
        pt_replicated_destroy(&st_h_nextn);
        pt_replicated_destroy(&mtp_k_cache); pt_replicated_destroy(&mtp_v_cache);
        pt_replicated_destroy(&spec_ple); pt_replicated_destroy(&spec_gc);
        pt_replicated_destroy(&spec_gs); pt_replicated_destroy(&spec_h);
        qwen4_tokenizer_free(&tok);
        pt_qwen4_index_close(&idx);
        pt_close();
    }
};

/* ==========================================================================
   Continuous Batching TPU Worker + OpenAI HTTP/SSE Server
   ========================================================================== */

static uint16_t tpu_f32_to_bf16_rne_exact(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) == 0u) return 0u;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static double tpu_bf16_to_f64_exact(uint16_t bits) {
    uint32_t u = (uint32_t)bits << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return (double)f;
}

/* Pack 768-byte IR7 top-128 logit commitment record directly from TPU-sorted top-128 (ids, logits) */
static bool tpu_pack_ir7_top128_from_sorted(const int32_t *top_ids, const float *top_logits, int K, uint8_t out_rec768[768]) {
    if (!top_ids || !top_logits || K < 128 || !out_rec768) return false;
    double max_l = -1e30;
    for (int k = 0; k < 128; k++) {
        double lv = std::isfinite((double)top_logits[k]) ? (double)top_logits[k] : -1e30;
        if (lv > max_l) max_l = lv;
    }
    double sum_exp = 0.0;
    for (int k = 0; k < 128; k++) {
        double lv = std::isfinite((double)top_logits[k]) ? (double)top_logits[k] : -1e30;
        sum_exp += exp(lv - max_l);
    }
    double lse = max_l + log(sum_exp > 0.0 ? sum_exp : 1.0);

    uint16_t bf[128];
    double sum_p = 0.0;
    for (int k = 0; k < 128; k++) {
        uint32_t id_u = (uint32_t)top_ids[k];
        out_rec768[4 * k + 0] = (uint8_t)(id_u & 0xFFu);
        out_rec768[4 * k + 1] = (uint8_t)((id_u >> 8) & 0xFFu);
        out_rec768[4 * k + 2] = (uint8_t)((id_u >> 16) & 0xFFu);
        out_rec768[4 * k + 3] = (uint8_t)((id_u >> 24) & 0xFFu);

        double lv = std::isfinite((double)top_logits[k]) ? (double)top_logits[k] : -1e30;
        double lp_d = lv - lse;
        float lp_f = (lp_d >= 0.0) ? 0.0f : ((lp_d < -86.5) ? -86.5f : (float)lp_d);
        bf[k] = tpu_f32_to_bf16_rne_exact(lp_f);
        sum_p += exp(tpu_bf16_to_f64_exact(bf[k]));
    }
    for (int guard = 0; guard < 16 && sum_p > 1.0; guard++) {
        for (int k = 0; k < 128 && sum_p > 1.0; k++) {
            double old_p = exp(tpu_bf16_to_f64_exact(bf[k]));
            uint16_t nb = bf[k];
            if (nb == 0x0000u || nb == 0x8000u) {
                double lv = std::isfinite((double)top_logits[k]) ? (double)top_logits[k] : -1e30;
                double lp_d = lv - lse;
                if (lp_d < 0.0) {
                    float lf = (lp_d < -86.5) ? -86.5f : (float)lp_d;
                    uint32_t u = 0;
                    memcpy(&u, &lf, sizeof(u));
                    nb = (uint16_t)((u + 0xFFFFu) >> 16);
                    if (nb == 0x8000u || nb == 0x0000u) nb = 0x8080u;
                }
            } else if (nb > 0x8000u && nb < 0xC2AEu) {
                nb = (uint16_t)(nb + 1u);
            }
            if (nb != bf[k]) {
                bf[k] = nb;
                sum_p = sum_p - old_p + exp(tpu_bf16_to_f64_exact(nb));
            }
        }
    }
    for (int k = 0; k < 128; k++) {
        out_rec768[512 + 2 * k + 0] = (uint8_t)(bf[k] & 0xFFu);
        out_rec768[512 + 2 * k + 1] = (uint8_t)((bf[k] >> 8) & 0xFFu);
    }
    return true;
}

struct InferRequest {
    std::string req_id;
    std::vector<int32_t> prompt_ids;
    std::string cache_salt;
    int lora_id = 0;
    float lora_scale = 1.0f;
    int lora_scale_milli = 1000;
    int max_tokens = 256;
    int think_budget = 0; /* >0: per-slot <think> token cap before forced \n</think>\n\n */
    double temperature = 0.0;
    double top_p = 0.95;
    int top_k = 64;
    double presence_penalty = 0.0;
    double frequency_penalty = 0.0;
    int parse_mode = QWEN4_PARSE_ADAPTIVE;
    std::string tools_json;
    bool stream = false;
    bool collect_ir7 = false;
    bool exec_vm = false;
    int exec_vm_fuel_max = PS_EXEC_DEFAULT_FUEL_MAX;
    int exec_vm_max_calls = PS_EXEC_MAX_CALLS_PER_TURN;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;

    double submit_sec = 0.0;
    double first_tok_sec = 0.0;
    double last_tok_sec = 0.0;
    double finish_sec = 0.0;
    double prefill_sec = 0.0;
    double prefix_restore_ms = 0.0;
    int cached_tokens = 0;
    TpuPrefixTier prefix_tier = TPU_PFX_NONE;
    int peak_batch = 1;
    int think_tokens = 0;
    bool think_budget_triggered = false;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<int32_t> out_tokens;
    std::vector<PsExecSpan> exec_spans;
    std::vector<uint8_t> ir7_recs;
    int ir7_count = 0;
    bool ir7_ok = true;
    bool finished = false;
    bool failed = false;
    bool cancelled = false;
    std::string finish_reason = "stop";
    std::string error_msg;

    void append_ir7_step(const int32_t *tids, const float *tlogs, int K) {
        if (!collect_ir7 || !ir7_ok || ir7_count >= 256) return;
        size_t off = (size_t)ir7_count * 768u;
        if (ir7_recs.size() < off + 768u) ir7_recs.resize(off + 768u);
        if (tpu_pack_ir7_top128_from_sorted(tids, tlogs, K, ir7_recs.data() + off)) {
            ir7_count++;
        } else {
            ir7_ok = false;
        }
    }
};

static inline bool tpu_q4_should_force_close_think_on_early_stop(
    bool in_think,
    bool think_close_forced,
    bool is_stop_tok,
    int gen_count,
    int max_tokens,
    int pos,
    int max_ctx,
    int close_seq_len) {
    if (!in_think || think_close_forced || !is_stop_tok || close_seq_len <= 0) return false;
    if (gen_count + close_seq_len >= max_tokens) return false;
    if (pos + close_seq_len >= max_ctx - 1) return false;
    return true;
}

struct ActiveSlot {
    bool busy = false;
    bool in_chunk_prefill = false;
    std::shared_ptr<InferRequest> req;
    std::vector<uint16_t> all_ple;
    int ple_base_pos = 0;
    int prefix_save_target = 0;
    bool prefix_saved = false;
    std::vector<int32_t> full_tokens;
    std::unordered_map<int32_t, int32_t> gen_tok_counts;
    int32_t cur_tok = 0;
    int32_t prev1 = QWEN4_TOK_ENDOFTEXT;
    int32_t prev2 = QWEN4_TOK_ENDOFTEXT;
    int32_t pos = 0;
    int gen_count = 0;
    int prompt_cursor = 0;
    int prompt_limit = 0;
    double step_pf_start = 0.0;
    double step_pf_accum_sec = 0.0;

    bool in_think = false;
    int think_tokens = 0;
    bool think_close_forced = false;
    int32_t forced_q[64] = {0};
    int forced_head = 0;
    int forced_len = 0;

    /* OO-06: Per-slot inline <exec_call> exec-vm-v1 state */
    bool exec_enabled = false;
    int exec_emitted = 0;
    PsExecSlotCtx exec_ctx{};

    /* RC-08 + IE-19: Per-slot DFlash2 + MTP + zero-model N-gram + XML <tool_call> speculation state */
    bool mtp_ready = false;
    bool df_ready = false;
    int32_t df_min_valid_pos = 0;
    int32_t mtp_pos = 0;
    int32_t mtp_kv_start = 0;
    TpuSlotNgramDrafter ngram;
    std::string xml_tail;
};

static void tpu_append_xml_tail(const Qwen4Tokenizer *tok, std::string &tail, int32_t tok_id) {
    if (!tok || tok_id < 0) return;
    char buf[128] = {0};
    size_t len = 0;
    if (qwen4_tokenizer_decode(tok, &tok_id, 1, 0, buf, sizeof(buf) - 1, &len) == QWEN4_OK && len > 0) {
        tail.append(buf, len);
        if (tail.size() > 1024) tail.erase(0, tail.size() - 512);
    }
}

struct LoraReloadJob {
    bool is_bank_slot = false;
    int bank_slot_id = 0;
    std::string name;
    std::string path;
    double scale = -1.0;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool ok = false;
    int fused = 0;
    int rank = 0;
    double max_rel_delta = 0.0;
    std::string err;
};

struct V2PromoteJob {
    int target_slot = 1;
    coax_t_DqpV2PromoteClaim claim{};
    std::vector<uint8_t> ed_sig64;
    std::vector<uint8_t> ml_sig3309;
    std::vector<uint8_t> trusted_ed_pk32;
    std::vector<uint8_t> trusted_ml_pk1952;
    int64_t now_s = 0;
    std::string name;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool ok = false;
    int http_status = 400;
    double promote_ms = 0.0;
    uint64_t train_steps = 0;
    double last_loss = 0.0;
    std::string err;
};

/* Helpers mirroring qwen4-serve.c OO-06 <exec_call> BPE-merged injection & trap mapping */
static bool tpu_exec_event_triggers_vm(PsExecScanEvent ev) {
    return ev == PS_EXEC_EV_EXEC_CALL_READY ||
           ev == PS_EXEC_EV_CALL_OVERFLOW ||
           ev == PS_EXEC_EV_CALL_LIMIT_HIT;
}

static PsExecTrapKind tpu_exec_forced_trap(PsExecScanEvent ev) {
    if (ev == PS_EXEC_EV_CALL_OVERFLOW) return PS_EXEC_TRAP_PAYLOAD_LIMIT;
    if (ev == PS_EXEC_EV_CALL_LIMIT_HIT) return PS_EXEC_TRAP_CALL_LIMIT;
    return PS_EXEC_TRAP_OK;
}

static PsExecScanEvent tpu_exec_feed_token(const Qwen4Tokenizer *tok, PsExecSlotCtx *ec, int32_t tok_id) {
    if (!tok || !ec || !ec->policy.enable_exec_vm) return PS_EXEC_EV_NONE;
    char bytes[256];
    size_t len = 0;
    if (qwen4_tokenizer_decode(tok, &tok_id, 1, 0, bytes, sizeof(bytes) - 1, &len) != QWEN4_OK || len == 0) {
        return PS_EXEC_EV_NONE;
    }
    return ps_exec_slot_feed(ec, bytes, len);
}

static size_t tpu_exec_tokenize_merged_inject(const Qwen4Tokenizer *tok,
                                              int32_t last_tok,
                                              const char *result_xml,
                                              size_t result_xml_len,
                                              int32_t *out_sse_ids,
                                              size_t out_sse_cap,
                                              size_t *out_n_sse,
                                              int32_t *out_ebatch,
                                              size_t out_cap) {
    *out_n_sse = 0;
    if (!tok || !result_xml || result_xml_len == 0 || out_sse_cap == 0 || out_cap == 0) return 0;
    size_t n_sse = 0;
    if (qwen4_tokenize_segment(tok, result_xml, result_xml_len, 0,
                               out_sse_ids, out_sse_cap, &n_sse) != QWEN4_OK || n_sse == 0) {
        return 0;
    }
    *out_n_sse = n_sse;
    char piece[256];
    size_t plen = 0;
    if (qwen4_tokenizer_decode(tok, &last_tok, 1, 0, piece, sizeof(piece) - 1, &plen) == QWEN4_OK &&
        plen > 0 && plen + result_xml_len < PS_EXEC_MAX_RESULT_XML + 256) {
        size_t xml_off = (piece[plen - 1] == '\n' && result_xml[0] == '\n') ? 1u : 0u;
        std::string comb;
        comb.reserve(plen + (result_xml_len - xml_off));
        comb.append(piece, plen);
        comb.append(result_xml + xml_off, result_xml_len - xml_off);
        size_t n_merged = 0;
        if (qwen4_tokenize_segment(tok, comb.data(), comb.size(), 0,
                                   out_ebatch, out_cap, &n_merged) == QWEN4_OK && n_merged > 0) {
            return n_merged;
        }
    }
    if (out_cap < 1u + n_sse) return 0;
    out_ebatch[0] = last_tok;
    for (size_t rk = 0; rk < n_sse; rk++) out_ebatch[1u + rk] = out_sse_ids[rk];
    return 1u + n_sse;
}

struct ServeRuntime {
    Qwen4TpuEngine *eng = nullptr;
    TpuPromMetrics prom;
    PsExecCallPool *exec_pool = nullptr;
    PsionicOaciCtx oaci{};
    std::mutex oaci_mu;
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<std::shared_ptr<InferRequest>> pending;
    std::shared_ptr<LoraReloadJob> pending_lora;
    std::shared_ptr<V2PromoteJob> pending_v2_promote;
    std::atomic<bool> sweep_requested{false};
    std::atomic<int64_t> last_serve_mono_ms{0};

    std::atomic<uint64_t> total_requests{0};
    std::atomic<uint64_t> total_prompt_tokens{0};
    std::atomic<uint64_t> total_output_tokens{0};
    std::atomic<uint64_t> total_think_budget_hits{0};
    std::atomic<int> active_slot_count{0};
    std::atomic<int> queued_req_count{0};
    std::atomic<bool> stop_worker{false};
    std::thread worker_thr;

    std::mutex ttft_mu;
    double ttft_ring[64] = {0};
    size_t ttft_head = 0;
    size_t ttft_cnt = 0;

    void record_ttft(double ms) {
        prom.obs_ttft_ms(ms);
        std::lock_guard<std::mutex> lk(ttft_mu);
        ttft_ring[ttft_head] = ms;
        ttft_head = (ttft_head + 1) & 63u;
        if (ttft_cnt < 64u) ttft_cnt++;
    }

    double ttft_p95_ms() {
        std::lock_guard<std::mutex> lk(ttft_mu);
        if (ttft_cnt == 0) return 0.0;
        std::vector<double> v(ttft_ring, ttft_ring + ttft_cnt);
        std::sort(v.begin(), v.end());
        size_t idx = (size_t)floor(0.95 * (double)(v.size() - 1));
        return v[idx];
    }

    PsionicAbortRegistry abort_reg{};

    void refresh_hbm_and_supervisor() {
        int64_t hu = 0, hl = 0;
        if (pt_device_memory_stats(0, &hu, &hl) == PT_OK && hu >= 0) {
            prom.hbm_used_bytes_snap.store(hu, std::memory_order_relaxed);
            if (hl > 0) prom.hbm_limit_bytes_snap.store(hl, std::memory_order_relaxed);
        }
        if (eng) prom.refresh_supervisor_status(eng->cli.supervisor_status_json);
    }

    static void sha256_file_or_str(const std::string &file_path, const std::string &fallback_str, uint8_t out32[32]) {
        std::string buf;
        if (!file_path.empty()) {
            FILE *fp = fopen(file_path.c_str(), "rb");
            if (fp) {
                if (fseek(fp, 0, SEEK_END) == 0) {
                    long sz = ftell(fp);
                    if (sz > 0 && sz <= 16 * 1024 * 1024 && fseek(fp, 0, SEEK_SET) == 0) {
                        buf.resize((size_t)sz);
                        if (fread(&buf[0], 1, (size_t)sz, fp) != (size_t)sz) buf.clear();
                    }
                }
                fclose(fp);
            }
        }
        const std::string &src = buf.empty() ? fallback_str : buf;
        coax_string cs = { src.data(), (int64_t)src.size() };
        coax_t_S_Digest dg = S_hash(cs);
        for (size_t i = 0; i < 8u; i++) {
            uint32_t w = dg.words.e[i];
            out32[i * 4u + 0u] = (uint8_t)(w >> 24);
            out32[i * 4u + 1u] = (uint8_t)(w >> 16);
            out32[i * 4u + 2u] = (uint8_t)(w >> 8);
            out32[i * 4u + 3u] = (uint8_t)w;
        }
    }

    void init_oaci() {
        if (!eng) return;
        uint8_t mmr[32] = {0};
        std::string idx_p = eng->cli.model_dir + "/model.safetensors.index.json";
        struct stat st{};
        if (stat(idx_p.c_str(), &st) != 0) idx_p = eng->cli.model_dir + "/config.json";
        sha256_file_or_str(idx_p, eng->cli.served_model_name, mmr);

        uint8_t lora_h[32] = {0};
        const uint8_t *lora_opt = nullptr;
        if (!eng->lora.path.empty()) {
            std::string lp = eng->lora.path + "/adapter_config.json";
            if (stat(lp.c_str(), &st) != 0) lp = eng->lora.path;
            sha256_file_or_str(lp, eng->lora.path, lora_h);
            lora_opt = lora_h;
        }
        std::lock_guard<std::mutex> lk(oaci_mu);
        if (psionic_oaci_init_ex(&oaci, 1, 0x0201u, mmr, lora_opt, nullptr, nullptr,
                                 4096, (int)eng->cfg.max_ctx > 0 ? (int)eng->cfg.max_ctx : 32768) == 0) {
            char mmr_hex[65];
            psionic_hex_encode_bytes(mmr, 32u, mmr_hex);
            fprintf(stderr, "[q4-oaci] Initialized OACI v1 confidential endpoint (suites=0x0201/0x0202/0x0301, SHRINCS+IR7 enabled, model_merkle_root=%.16s...)\n",
                    mmr_hex);
        }
    }

    void start(Qwen4TpuEngine *e) {
        eng = e;
        psionic_abort_reg_init(&abort_reg);
        if (!exec_pool) (void)ps_exec_pool_create(2, &exec_pool);
        init_oaci();
        refresh_hbm_and_supervisor();
        if (eng) prom.prefill_chunk_tokens.store(eng->cfg.prefill_chunk, std::memory_order_relaxed);
        last_serve_mono_ms.store(now_mono_ms(), std::memory_order_relaxed);
        stop_worker.store(false);
        worker_thr = std::thread([this]() { this->worker_loop(); });
    }

    void stop() {
        stop_worker.store(true);
        q_cv.notify_all();
        if (worker_thr.joinable()) worker_thr.join();
        if (exec_pool) { ps_exec_pool_destroy(exec_pool); exec_pool = nullptr; }
        {
            std::lock_guard<std::mutex> lk(oaci_mu);
            psionic_oaci_destroy(&oaci);
        }
    }

    void enqueue(const std::shared_ptr<InferRequest> &r) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            pending.push_back(r);
            queued_req_count.store((int)pending.size());
        }
        q_cv.notify_one();
    }

    bool reload_lora_sync(const std::string &path, double scale, int &fused_out, double &delta_out, std::string &err_out) {
        auto job = std::make_shared<LoraReloadJob>();
        job->is_bank_slot = false;
        job->path = path;
        job->scale = scale;
        {
            std::lock_guard<std::mutex> lk(q_mu);
            pending_lora = job;
        }
        q_cv.notify_one();
        std::unique_lock<std::mutex> lk(job->mu);
        job->cv.wait(lk, [&]() { return job->done; });
        fused_out = job->fused;
        delta_out = job->max_rel_delta;
        err_out = job->err;
        return job->ok;
    }

    bool register_lora_bank_sync(int slot_id, const std::string &name, const std::string &path, double scale,
                                 int &pairs_out, int &rank_out, std::string &err_out) {
        auto job = std::make_shared<LoraReloadJob>();
        job->is_bank_slot = true;
        job->bank_slot_id = slot_id;
        job->name = name;
        job->path = path;
        job->scale = scale;
        {
            std::lock_guard<std::mutex> lk(q_mu);
            pending_lora = job;
        }
        q_cv.notify_one();
        std::unique_lock<std::mutex> lk(job->mu);
        job->cv.wait(lk, [&]() { return job->done; });
        pairs_out = job->fused;
        rank_out = job->rank;
        err_out = job->err;
        return job->ok;
    }

    bool promote_v2_staging_sync(int target_slot,
                                 const coax_t_DqpV2PromoteClaim &claim,
                                 const std::vector<uint8_t> &ed_sig64,
                                 const std::vector<uint8_t> &ml_sig3309,
                                 const std::vector<uint8_t> &trusted_ed_pk32,
                                 const std::vector<uint8_t> &trusted_ml_pk1952,
                                 int64_t now_s,
                                 const std::string &name,
                                 double &promote_ms_out, uint64_t &steps_out, double &loss_out,
                                 int &http_status_out, std::string &err_out) {
        auto job = std::make_shared<V2PromoteJob>();
        job->target_slot = target_slot;
        job->claim = claim;
        job->ed_sig64 = ed_sig64;
        job->ml_sig3309 = ml_sig3309;
        job->trusted_ed_pk32 = trusted_ed_pk32;
        job->trusted_ml_pk1952 = trusted_ml_pk1952;
        job->now_s = now_s;
        job->name = name;
        {
            std::lock_guard<std::mutex> lk(q_mu);
            pending_v2_promote = job;
        }
        q_cv.notify_one();
        std::unique_lock<std::mutex> lk(job->mu);
        job->cv.wait(lk, [&]() { return job->done; });
        promote_ms_out = job->promote_ms;
        steps_out = job->train_steps;
        loss_out = job->last_loss;
        http_status_out = job->http_status;
        err_out = job->err;
        return job->ok;
    }

    void finish_slot(ActiveSlot &s, const char *reason, bool failed = false, const char *err = "") {
        if (!s.busy || !s.req) return;
        if (s.exec_enabled && exec_pool) {
            ps_exec_pool_drain_slot(exec_pool, &s.exec_ctx);
        }
        double fin_t = now_sec();
        {
            std::lock_guard<std::mutex> lk(s.req->mu);
            s.req->finish_sec = fin_t;
            s.req->finish_reason = reason;
            s.req->think_tokens = s.think_tokens;
            s.req->failed = failed;
            if (err && *err) s.req->error_msg = err;
            if (s.exec_enabled && s.exec_ctx.n_spans > 0) {
                s.req->exec_spans.assign(s.exec_ctx.spans, s.exec_ctx.spans + s.exec_ctx.n_spans);
            }
            s.req->finished = true;
        }
        s.req->cv.notify_all();
        total_requests.fetch_add(1);
        total_output_tokens.fetch_add((uint64_t)s.gen_count);
        prom.obs_osl((int64_t)s.gen_count);
        if (s.req->submit_sec > 0.0) prom.obs_e2e_ms((fin_t - s.req->submit_sec) * 1000.0);
        if (s.exec_enabled) ps_exec_slot_reset(&s.exec_ctx);
        s.exec_enabled = false;
        s.exec_emitted = 0;
        s.busy = false;
        s.in_chunk_prefill = false;
        s.all_ple.clear();
        s.all_ple.shrink_to_fit();
        s.full_tokens.clear();
        s.full_tokens.shrink_to_fit();
        s.gen_tok_counts.clear();
        s.mtp_ready = false;
        s.df_ready = false;
        s.df_min_valid_pos = 0;
        s.mtp_pos = 0;
        s.mtp_kv_start = 0;
        s.ngram.reset();
        s.xml_tail.clear();
        s.req.reset();
    }

    void init_slot_exec_vm(ActiveSlot &sl, int slot_idx, const std::shared_ptr<InferRequest> &req) {
        sl.exec_enabled = req->exec_vm;
        sl.exec_emitted = 0;
        if (sl.exec_enabled) {
            const char *mdir = eng->cli.exec_modules_dir.empty() ? nullptr : eng->cli.exec_modules_dir.c_str();
            PsExecPolicy epol = ps_exec_default_policy(true, mdir);
            if (req->exec_vm_fuel_max > 0) epol.fuel_max = req->exec_vm_fuel_max;
            if (req->exec_vm_max_calls > 0) epol.max_calls_per_turn = req->exec_vm_max_calls;
            ps_exec_slot_init(&sl.exec_ctx, slot_idx, (int64_t)total_requests.load() + 1, &epol);
        } else {
            ps_exec_slot_reset(&sl.exec_ctx);
        }
    }

    void activate_decoded_first_token(ActiveSlot &sl, int slot_idx, const std::shared_ptr<InferRequest> &req,
                                      int plen, int32_t tok1, double pf_sec, int &n_active_inout, bool already_counted,
                                      const int32_t *tids_0 = nullptr, const float *tlogs_0 = nullptr, int K_out = 128) {
        total_prompt_tokens.fetch_add((uint64_t)plen);
        prom.obs_isl((int64_t)plen);
        sl.busy = true;
        sl.in_chunk_prefill = false;
        sl.all_ple.clear();
        sl.all_ple.shrink_to_fit();
        sl.req = req;
        sl.full_tokens.assign(req->prompt_ids.begin(), req->prompt_ids.begin() + plen);
        sl.gen_tok_counts.clear();
        sl.ngram.reset();
        sl.ngram.ingest(sl.full_tokens);
        sl.xml_tail.clear();
        sl.mtp_ready = (eng->has_mtp && slot_idx >= 0 && slot_idx < eng->spec_slots && req->cached_tokens < plen - 1);
        sl.df_ready = (eng->has_dflash && slot_idx >= 0 && slot_idx < eng->spec_slots && req->cached_tokens < plen);
        sl.df_min_valid_pos = req->cached_tokens;
        sl.mtp_pos = (plen > 0) ? (plen - 1) : 0;
        sl.mtp_kv_start = req->cached_tokens;
        sl.pos = plen;
        sl.prev1 = req->prompt_ids[plen - 1];
        sl.prev2 = (plen >= 2) ? req->prompt_ids[plen - 2] : QWEN4_TOK_ENDOFTEXT;
        sl.gen_count = 1;
        sl.prompt_cursor = plen;
        sl.prompt_limit = plen;
        sl.in_think = ((req->parse_mode & 3) == QWEN4_PARSE_ADAPTIVE);
        sl.think_tokens = 0;
        sl.think_close_forced = false;
        sl.forced_head = 0;
        sl.forced_len = 0;
        if (tok1 == QWEN4_TOK_THINK_CLOSE) {
            sl.in_think = false;
        } else if (tok1 == QWEN4_TOK_THINK_OPEN) {
            sl.in_think = true;
        } else if (sl.in_think) {
            int close_n = (int)eng->think_close_seq.size();
            if (tpu_q4_should_force_close_think_on_early_stop(
                    sl.in_think, sl.think_close_forced, qwen4_tokenizer_is_stop(&eng->tok, tok1) != 0,
                    0, req->max_tokens, plen, (int)eng->cfg.max_ctx, close_n)) {
                sl.think_close_forced = true;
                for (int32_t ft : eng->think_close_seq) {
                    if (sl.forced_len < 16) sl.forced_q[sl.forced_len++] = ft;
                }
                if (sl.forced_len >= 2 && sl.prev1 == sl.forced_q[0] && sl.forced_q[1] == QWEN4_TOK_THINK_CLOSE) {
                    sl.forced_head = 1;
                }
                tok1 = sl.forced_q[sl.forced_head++];
                if (tok1 == QWEN4_TOK_THINK_CLOSE) sl.in_think = false;
            } else {
                sl.think_tokens = 1;
            }
        }
        sl.cur_tok = tok1;
        sl.gen_tok_counts[tok1] += 1;
        tpu_append_xml_tail(&eng->tok, sl.xml_tail, tok1);

        init_slot_exec_vm(sl, slot_idx, req);

        req->prefill_sec = pf_sec;
        double tnow = now_sec();
        req->first_tok_sec = tnow;
        req->last_tok_sec = tnow;
        record_ttft((tnow - req->submit_sec) * 1000.0);
        if (!already_counted) n_active_inout++;

        bool is_stop = (qwen4_tokenizer_is_stop(&eng->tok, tok1) != 0);
        PsExecScanEvent ev1 = PS_EXEC_EV_NONE;
        if (sl.exec_enabled && !is_stop) {
            sl.exec_emitted = 1;
            ev1 = tpu_exec_feed_token(&eng->tok, &sl.exec_ctx, tok1);
        }
        {
            std::lock_guard<std::mutex> lk(req->mu);
            if (!is_stop && tids_0 && tlogs_0) req->append_ir7_step(tids_0, tlogs_0, K_out);
            req->out_tokens.push_back(tok1);
        }
        req->cv.notify_one();

        if (!is_stop && sl.exec_enabled && exec_pool && tpu_exec_event_triggers_vm(ev1)) {
            (void)ps_exec_pool_submit(exec_pool, &sl.exec_ctx, tok1, sl.exec_emitted, tpu_exec_forced_trap(ev1));
        }

        if (is_stop) {
            finish_slot(sl, "stop");
            n_active_inout--;
        } else if (sl.gen_count >= req->max_tokens || sl.pos >= (int32_t)eng->cfg.max_ctx - 1) {
            finish_slot(sl, "length");
            n_active_inout--;
        }
    }

    void worker_loop() {
        const int BM = (int)eng->cfg.max_slots;
        const int K = (int)eng->cfg.out_topk;
        std::vector<ActiveSlot> slots((size_t)BM);
        std::vector<int32_t> top_ids;
        std::vector<float> top_logits;
        uint64_t decode_step_seq = 0;
        int spec_ema_milli = 750; /* EMA of speculative accept rate (milliunits) */
        double last_stat_sec = now_sec();
        double last_sweep_sec = last_stat_sec;

        auto is_slot_exec_waiting = [&](int idx) -> bool {
            if (!slots[idx].busy || slots[idx].in_chunk_prefill || !slots[idx].exec_enabled || !exec_pool) return false;
            return ps_exec_slot_poll(exec_pool, &slots[idx].exec_ctx) == PS_EXEC_SLOT_WAIT;
        };

        auto compute_decode_window = [&](int &first_dec, int &last_dec, int &cnt_dec, int &dec_B, int &dec_base) {
            first_dec = -1; last_dec = -1; cnt_dec = 0;
            for (int i = 0; i < BM; i++) {
                if (slots[i].busy && !slots[i].in_chunk_prefill && !is_slot_exec_waiting(i)) {
                    if (first_dec < 0) first_dec = i;
                    last_dec = i;
                    cnt_dec++;
                }
            }
            dec_B = 1; dec_base = (first_dec >= 0) ? first_dec : 0;
            if (cnt_dec > 1) {
                const int buckets[7] = { 4, 8, 16, 32, 64, 128, 256 };
                bool picked = false;
                for (int bi = 0; bi < 7; bi++) {
                    int cand = buckets[bi];
                    if (cand > BM || !eng->executable_for_batch(cand)) continue;
                    if (last_dec - first_dec + 1 <= cand) {
                        dec_B = cand;
                        dec_base = std::min(first_dec, BM - cand);
                        if (dec_base < 0) dec_base = 0;
                        picked = true;
                        break;
                    }
                }
                if (!picked) { dec_B = 1; dec_base = first_dec; }
            }
        };

        while (!stop_worker.load()) {
            double t_loop = now_sec();
            if (sweep_requested.exchange(false) || (t_loop - last_sweep_sec >= 5.0)) {
                int sw = eng->prefix_pool.sweep_expired(now_mono_ms());
                if (sw > 0) {
                    prom.g1_used_bytes.store(eng->prefix_pool.g1_used_bytes, std::memory_order_relaxed);
                    prom.g2_used_bytes.store(eng->prefix_pool.g2_used_bytes, std::memory_order_relaxed);
                    prom.zdr_zeroings_total.store((int64_t)eng->prefix_pool.zdr_zeroings, std::memory_order_relaxed);
                }
                last_sweep_sec = t_loop;
            }

            /* Immediately sweep any client-cancelled slots (< 1 step abort!) */
            int n_active = 0;
            int chunk_pf_slot = -1;
            for (int i = 0; i < BM; i++) {
                if (!slots[i].busy) continue;
                bool canc = false;
                {
                    std::lock_guard<std::mutex> lk(slots[i].req->mu);
                    canc = slots[i].req->cancelled;
                }
                if (canc) {
                    prom.inc_req(3);
                    finish_slot(slots[i], "stop");
                    continue;
                }
                n_active++;
                if (slots[i].in_chunk_prefill) chunk_pf_slot = i;
            }
            active_slot_count.store(n_active);
            if (n_active > 0) {
                last_serve_mono_ms.store(now_mono_ms(), std::memory_order_relaxed);
            }

            /* Handle pending Quarantine-Gated V2 staging promotion when idle (< 0.5 ms on-device copy) */
            std::shared_ptr<V2PromoteJob> pjob;
            if (n_active == 0) {
                std::lock_guard<std::mutex> lk(q_mu);
                if (pending_v2_promote) { pjob = pending_v2_promote; pending_v2_promote.reset(); }
            }
            if (pjob) {
                std::string perr;
                double pms = 0.0;
                int pstatus = 400;
                bool ok = eng->promote_v2_staging_to_slot(
                    pjob->target_slot, pjob->claim, pjob->ed_sig64, pjob->ml_sig3309,
                    pjob->trusted_ed_pk32, pjob->trusted_ml_pk1952, pjob->now_s,
                    pjob->name, pms, pstatus, perr);
                if (ok) prom.v2_promotions_total.fetch_add(1, std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lk(pjob->mu);
                    pjob->ok = ok;
                    pjob->http_status = ok ? 200 : pstatus;
                    pjob->promote_ms = pms;
                    pjob->train_steps = eng->v2_step_num;
                    pjob->last_loss = eng->v2_last_loss;
                    pjob->err = perr;
                    pjob->done = true;
                }
                pjob->cv.notify_all();
                continue;
            }

            /* Handle pending LoRA hot-reload or dynamic bank cartridge registration when idle */
            std::shared_ptr<LoraReloadJob> ljob;
            if (n_active == 0) {
                std::lock_guard<std::mutex> lk(q_mu);
                if (pending_lora) { ljob = pending_lora; pending_lora.reset(); }
            }
            if (ljob) {
                std::string lerr;
                bool ok = false;
                int pairs_n = 0, rnk = 0;
                double rdelta = 0.0;
                if (ljob->is_bank_slot) {
                    ok = eng->register_lora_cartridge(ljob->bank_slot_id, ljob->name, ljob->path, ljob->scale, lerr, true);
                    if (ok && ljob->bank_slot_id >= 0 && ljob->bank_slot_id < (int)eng->lora_bank_slots.size()) {
                        pairs_n = eng->lora_bank_slots[(size_t)ljob->bank_slot_id].pairs;
                        rnk = eng->lora_bank_slots[(size_t)ljob->bank_slot_id].rank;
                    }
                } else {
                    ok = eng->lora.load(ljob->path, ljob->scale, lerr);
                    if (ok) ok = eng->upload_lora_targeted_weights();
                    if (ok) {
                        eng->prefix_pool.clear();
                        prom.g1_used_bytes.store(0, std::memory_order_relaxed);
                        prom.g2_used_bytes.store(0, std::memory_order_relaxed);
                        prom.zdr_zeroings_total.store((int64_t)eng->prefix_pool.zdr_zeroings, std::memory_order_relaxed);
                    }
                    if (!ok && lerr.empty()) lerr = "failed uploading fused weights to TPU";
                    pairs_n = eng->fused_lora_count;
                    rdelta = eng->max_lora_rel_delta;
                }
                {
                    std::lock_guard<std::mutex> lk(ljob->mu);
                    ljob->ok = ok;
                    ljob->fused = pairs_n;
                    ljob->rank = rnk;
                    ljob->max_rel_delta = rdelta;
                    ljob->err = lerr;
                    ljob->done = true;
                }
                ljob->cv.notify_all();
                continue;
            }

            /* Admit pending requests: restore G1/G2 salted prefix snapshot before prefill! */
            int sync_pf_admitted = 0;
            while (!stop_worker.load()) {
                int first_dec = -1, last_dec = -1, cnt_dec = 0, dec_B = 1, dec_base = 0;
                compute_decode_window(first_dec, last_dec, cnt_dec, dec_B, dec_base);
                if (cnt_dec >= 4 && sync_pf_admitted >= 1) break;
                if (cnt_dec >= 1 && sync_pf_admitted >= 2) break;

                int free_slot = -1;
                for (int i = 0; i < BM; i++) { if (!slots[i].busy) { free_slot = i; break; } }
                if (free_slot < 0) break;

                std::shared_ptr<InferRequest> next_req;
                int rem_pending = 0;
                {
                    std::unique_lock<std::mutex> lk(q_mu);
                    if (pending.empty()) {
                        if (n_active == 0 && !pending_lora && !pending_v2_promote) {
                            int wait_ms = (eng->cli.enable_v2_interleave && eng->v2_ready) ? 5 : 15;
                            q_cv.wait_for(lk, std::chrono::milliseconds(wait_ms), [&]() {
                                return stop_worker.load() || !pending.empty() || pending_lora != nullptr ||
                                       pending_v2_promote != nullptr || sweep_requested.load();
                            });
                        }
                        if (pending.empty()) { queued_req_count.store(0); break; }
                    }
                    if ((pending_lora || pending_v2_promote) && n_active > 0) break; /* drain before LoRA swap/promote */
                    const int peek_plen = std::min<int>((int)pending.front()->prompt_ids.size(), (int)eng->cfg.max_ctx - 1);
                    if (cnt_dec > 0 && peek_plen > 256 && chunk_pf_slot >= 0) {
                        queued_req_count.store((int)pending.size());
                        break;
                    }
                    next_req = pending.front();
                    pending.pop_front();
                    rem_pending = (int)pending.size();
                    queued_req_count.store(rem_pending);
                }
                if (!next_req) break;
                last_serve_mono_ms.store(now_mono_ms(), std::memory_order_relaxed);

                bool canc = false;
                {
                    std::lock_guard<std::mutex> lk(next_req->mu);
                    canc = next_req->cancelled;
                }
                if (canc) {
                    prom.inc_req(3);
                    std::lock_guard<std::mutex> lk(next_req->mu);
                    next_req->finish_sec = now_sec();
                    next_req->finish_reason = "stop";
                    next_req->finished = true;
                    next_req->cv.notify_all();
                    continue;
                }

                const int plen = std::min<int>((int)next_req->prompt_ids.size(), (int)eng->cfg.max_ctx - 1);

                /* Step A: Attempt salted G1/G2 prefix snapshot restore into candidate slot */
                int matched = 0;
                TpuPrefixTier ptier = TPU_PFX_NONE;
                double restore_ms = 0.0;
                int target_slot = free_slot;
                if (cnt_dec > 0 && plen > 256 && chunk_pf_slot < 0) {
                    for (int i = 0; i < BM; i++) {
                        if (!slots[i].busy && (i < dec_base || i >= dec_base + dec_B)) {
                            target_slot = i;
                            break;
                        }
                    }
                }
                if (eng->g1_slots > 0 && plen > 64) {
                    matched = eng->prefix_restore_into_slot(
                        target_slot, next_req->cache_salt, next_req->lora_id, next_req->lora_scale_milli,
                        next_req->prompt_ids.data(), plen, now_mono_ms(), ptier, restore_ms, &prom);
                    next_req->cached_tokens = matched;
                    next_req->prefix_tier = ptier;
                    next_req->prefix_restore_ms = restore_ms;
                    if (matched > 0) {
                        if (ptier == TPU_PFX_G1) prom.prefix_toks_g1.fetch_add(matched, std::memory_order_relaxed);
                        else if (ptier == TPU_PFX_G2) prom.prefix_toks_g2.fetch_add(matched, std::memory_order_relaxed);
                    }
                    prom.prefix_toks_miss.fetch_add(plen - matched, std::memory_order_relaxed);
                } else {
                    prom.prefix_toks_miss.fetch_add(plen, std::memory_order_relaxed);
                }

                const int uncached_rem = plen - matched;
                const bool use_batched_pf = (matched == 0) &&
                                            (eng->cli.batched_prefill_max_toks > 0) &&
                                            (plen <= eng->cli.batched_prefill_max_toks) &&
                                            ((n_active + 1 + rem_pending) >= 3) &&
                                            (BM >= 4);
                if (use_batched_pf) {
                    ActiveSlot &sl = slots[free_slot];
                    sl.busy = true;
                    sl.in_chunk_prefill = false;
                    sl.req = next_req;
                    sl.full_tokens.assign(next_req->prompt_ids.begin(), next_req->prompt_ids.begin() + plen);
                    sl.ngram.reset();
                    sl.ngram.ingest(sl.full_tokens);
                    sl.xml_tail.clear();
                    sl.mtp_ready = false;
                    sl.df_ready = false;
                    sl.df_min_valid_pos = plen;
                    sl.mtp_pos = 0;
                    sl.mtp_kv_start = plen;
                    sl.cur_tok = next_req->prompt_ids[0];
                    sl.prev1 = QWEN4_TOK_ENDOFTEXT;
                    sl.prev2 = QWEN4_TOK_ENDOFTEXT;
                    sl.pos = 0;
                    sl.gen_count = 0;
                    sl.prompt_cursor = 0;
                    sl.prompt_limit = plen;
                    sl.step_pf_start = now_sec();
                    sl.in_think = ((next_req->parse_mode & 3) == QWEN4_PARSE_ADAPTIVE);
                    sl.think_tokens = 0;
                    sl.think_close_forced = false;
                    sl.forced_head = 0;
                    sl.forced_len = 0;
                    init_slot_exec_vm(sl, free_slot, next_req);
                    n_active++;
                    continue;
                }

                const int save_target = (int)tpu_q4_prefix_align(plen, 64, 64).aligned_tokens;

                /* ITL-fair interleaved chunked prefill when active decodes exist and uncached suffix > 256 tokens */
                if (cnt_dec > 0 && uncached_rem > 256 && chunk_pf_slot < 0 &&
                    (target_slot < dec_base || target_slot >= dec_base + dec_B)) {
                    ActiveSlot &sl = slots[target_slot];
                    if (!eng->prepare_prompt_ple_slice(next_req->prompt_ids.data(), matched, plen,
                                                       QWEN4_TOK_ENDOFTEXT, QWEN4_TOK_ENDOFTEXT, false, sl.all_ple)) {
                        std::lock_guard<std::mutex> lk(next_req->mu);
                        next_req->failed = true;
                        next_req->error_msg = "TPU PLE gather failed";
                        next_req->finished = true;
                        next_req->cv.notify_all();
                        continue;
                    }
                    sl.busy = true;
                    sl.in_chunk_prefill = true;
                    sl.req = next_req;
                    sl.ple_base_pos = matched;
                    sl.prompt_cursor = matched;
                    sl.prompt_limit = plen;
                    sl.prefix_save_target = save_target;
                    sl.prefix_saved = (save_target <= matched);
                    sl.gen_count = 0;
                    sl.step_pf_start = now_sec();
                    sl.step_pf_accum_sec = restore_ms * 1e-3;
                    chunk_pf_slot = target_slot;
                    n_active++;
                    break;
                }

                /* Synchronous prefill of uncached suffix [matched .. plen), saving exact 64-aligned snapshot at save_target */
                double pf_t0 = now_sec();
                bool pf_ok = true;
                if (uncached_rem == 1 && matched > 0) {
                    /* Ultra-fast 1-token suffix after prefix restore via single B=1 decode step (~10 ms)! */
                    int32_t c_t = next_req->prompt_ids[plen - 1];
                    int32_t p1_t = (plen >= 2) ? next_req->prompt_ids[plen - 2] : QWEN4_TOK_ENDOFTEXT;
                    int32_t p2_t = (plen >= 3) ? next_req->prompt_ids[plen - 3] : QWEN4_TOK_ENDOFTEXT;
                    int32_t ps_t = plen - 1;
                    int32_t lid_t = next_req->lora_id;
                    float lsc_t = next_req->lora_scale;
                    pf_ok = eng->decode_step_batch(1, target_slot, &c_t, &p1_t, &p2_t, &ps_t,
                                                   top_ids, top_logits, nullptr, &lid_t, &lsc_t);
                } else {
                    std::vector<uint16_t> slice_ple;
                    pf_ok = eng->prepare_prompt_ple_slice(next_req->prompt_ids.data(), matched, plen,
                                                          QWEN4_TOK_ENDOFTEXT, QWEN4_TOK_ENDOFTEXT, false, slice_ple);
                    int max_T = (eng->exe_prefill_long != nullptr) ? eng->cli.long_prefill_chunk : (int)eng->cfg.prefill_chunk;
                    int pos = matched;
                    bool saved_now = (save_target <= matched);
                    while (pf_ok && pos < plen) {
                        int lim = (!saved_now && save_target > pos) ? save_target : plen;
                        int vlen = 0;
                        pf_ok = eng->execute_prefill_chunk(
                            target_slot, next_req->prompt_ids.data(), slice_ple.data(), pos, lim, max_T, vlen,
                            (lim == plen) ? &top_ids : nullptr, (lim == plen) ? &top_logits : nullptr,
                            next_req->lora_id, next_req->lora_scale, matched, 0);
                        if (!pf_ok) break;
                        pos += vlen;
                        if (!saved_now && pos == save_target && eng->g1_slots > 0) {
                            (void)eng->prefix_save_from_slot(
                                target_slot, next_req->cache_salt, next_req->lora_id, next_req->lora_scale_milli,
                                next_req->prompt_ids.data(), save_target, now_mono_ms(), &prom);
                            saved_now = true;
                        }
                    }
                }
                double pf_sec = (now_sec() - pf_t0) + restore_ms * 1e-3;
                if (!pf_ok) {
                    std::lock_guard<std::mutex> lk(next_req->mu);
                    next_req->failed = true;
                    next_req->error_msg = "TPU prefill failed";
                    next_req->finished = true;
                    next_req->cv.notify_all();
                    continue;
                }
                sync_pf_admitted++;
                int32_t tok1 = Qwen4TpuEngine::sample_topk(top_ids.data(), top_logits.data(), K,
                                                           next_req->temperature, next_req->top_p,
                                                           next_req->top_k, next_req->rng);
                activate_decoded_first_token(slots[target_slot], target_slot, next_req, plen, tok1, pf_sec, n_active, false,
                                             top_ids.data(), top_logits.data(), K);
            }

            if (n_active == 0) {
                if (t_loop - last_stat_sec >= 1.0) {
                    refresh_hbm_and_supervisor();
                    last_stat_sec = t_loop;
                }
                /* IE-20: #authority V2 Zero-Flip Idle-Gap Background LoRA Training Micro-Step */
                if (eng->cli.enable_v2_interleave && eng->v2_ready) {
                    int q_now = 0;
                    bool has_admin = false;
                    {
                        std::lock_guard<std::mutex> lk(q_mu);
                        q_now = (int)pending.size();
                        has_admin = (pending_lora != nullptr || pending_v2_promote != nullptr);
                    }
                    if (q_now == 0 && !has_admin) {
                        int64_t hu = prom.hbm_used_bytes_snap.load(std::memory_order_relaxed);
                        int64_t hl = prom.hbm_limit_bytes_snap.load(std::memory_order_relaxed);
                        int64_t hbm_free = (hl > hu) ? (hl - hu) : 0;
                        int64_t since_ms = now_mono_ms() - last_serve_mono_ms.load(std::memory_order_relaxed);
                        if (since_ms < 0) since_ms = 0;
                        coax_t_TpuV2InterleaveInput vinp{};
                        vinp.enabled = eng->cli.enable_v2_interleave;
                        vinp.train_ready = eng->v2_ready;
                        vinp.active_serve_slots = n_active;
                        vinp.queued_serve_reqs = q_now;
                        vinp.chip_hbm_free_bytes = hbm_free;
                        vinp.since_last_serve_ms = since_ms;
                        vinp.target_train_slot = eng->v2_staging_slot;
                        vinp.active_serve_lora_id = eng->v2_active_promoted_slot;
                        uint8_t vact = tpu_v2_interleave_decide(eng->v2_policy_cfg, vinp);
                        if (vact == (uint8_t)COAX_TpuV2InterleaveAction_run_train_microstep) {
                            double vloss = 0.0, vgn = 0.0, vms = 0.0;
                            int vfin = 0;
                            if (eng->run_v2_train_microstep(vloss, vgn, vfin, vms)) {
                                prom.v2_last_step_us.store((int64_t)llround(vms * 1000.0), std::memory_order_relaxed);
                                prom.v2_last_loss_milli.store((int64_t)llround(vloss * 1000.0), std::memory_order_relaxed);
                                if (vfin != 0) prom.v2_train_steps_total.fetch_add(1, std::memory_order_relaxed);
                                else prom.v2_train_steps_skipped_nonfinite.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                }
                continue;
            }

            /* 0. OO-06: Handle any active slot whose background <exec_call> VM job completed (RESULT_READY) */
            for (int i = 0; i < BM; i++) {
                ActiveSlot &sl = slots[i];
                if (!sl.busy || sl.in_chunk_prefill || !sl.exec_enabled || !exec_pool) continue;
                if (ps_exec_slot_poll(exec_pool, &sl.exec_ctx) != PS_EXEC_SLOT_RESULT_READY) continue;

                int32_t ret_ids[512];
                int32_t ebatch[513];
                size_t n_ret_ids = 0;
                size_t n_ebatch = tpu_exec_tokenize_merged_inject(
                    &eng->tok, sl.exec_ctx.pending_last_tok,
                    sl.exec_ctx.last_result.result_xml, sl.exec_ctx.last_result.result_xml_len,
                    ret_ids, 512, &n_ret_ids, ebatch, 513);

                if (n_ret_ids > 0 && n_ebatch > 0 && sl.pos + (int)n_ebatch + 2 <= (int)eng->cfg.max_ctx) {
                    std::vector<uint16_t> inj_ple;
                    bool inj_ok = eng->prepare_prompt_ple_slice(
                        ebatch, sl.pos, sl.pos + (int)n_ebatch, sl.prev2, sl.prev1, true, inj_ple);
                    int max_T = (eng->exe_prefill_short != nullptr) ? eng->cli.short_prefill_chunk : (int)eng->cfg.prefill_chunk;
                    int ipos = sl.pos;
                    int ilim = sl.pos + (int)n_ebatch;
                    while (inj_ok && ipos < ilim) {
                        int vlen = 0;
                        inj_ok = eng->execute_prefill_chunk(
                            i, ebatch, inj_ple.data(), ipos, ilim, max_T, vlen,
                            &top_ids, &top_logits, sl.req->lora_id, sl.req->lora_scale, sl.pos, sl.pos);
                        ipos += vlen;
                    }
                    if (!inj_ok) {
                        finish_slot(sl, "error", true, "TPU exec_result micro-prefill failed");
                        continue;
                    }
                    for (size_t ek = 0; ek < n_ebatch; ek++) sl.full_tokens.push_back(ebatch[ek]);
                    sl.ngram.ingest(sl.full_tokens);
                    sl.pos = ilim;
                    sl.mtp_pos = (ilim > 0) ? (ilim - 1) : 0;
                    if (eng->has_mtp && i < eng->spec_slots) sl.mtp_ready = true;
                    if (n_ebatch >= 2) {
                        sl.prev2 = ebatch[n_ebatch - 2];
                        sl.prev1 = ebatch[n_ebatch - 1];
                    } else {
                        sl.prev2 = sl.prev1;
                        sl.prev1 = ebatch[0];
                    }
                    int sp_start = sl.exec_ctx.pending_start_tok;
                    int sp_end = sp_start + (int)n_ret_ids;
                    (void)ps_exec_slot_finish_inject(&sl.exec_ctx, sp_start, sp_end);
                    {
                        std::lock_guard<std::mutex> lk(sl.req->mu);
                        sl.req->exec_spans.assign(sl.exec_ctx.spans, sl.exec_ctx.spans + sl.exec_ctx.n_spans);
                        for (size_t rk = 0; rk < n_ret_ids; rk++) sl.req->out_tokens.push_back(ret_ids[rk]);
                    }
                    sl.req->cv.notify_one();
                    sl.exec_emitted += (int)n_ret_ids;
                    sl.gen_count += (int)n_ret_ids;

                    /* Sample next token after </exec_result> and continue seamlessly */
                    for (size_t rk = 0; rk < n_ret_ids; rk++) sl.gen_tok_counts[ret_ids[rk]] += 1;
                    int32_t next_tok = Qwen4TpuEngine::sample_topk_penalized(
                        top_ids.data(), top_logits.data(), K,
                        sl.req->temperature, sl.req->top_p, sl.req->top_k,
                        sl.req->presence_penalty, sl.req->frequency_penalty,
                        &sl.gen_tok_counts, sl.req->rng);
                    double tnow = now_sec();
                    if (sl.req->last_tok_sec > 0.0) prom.obs_itl_ms((tnow - sl.req->last_tok_sec) * 1000.0);
                    sl.req->last_tok_sec = tnow;
                    sl.cur_tok = next_tok;
                    sl.gen_tok_counts[next_tok] += 1;
                    sl.gen_count += 1;
                    sl.exec_emitted += 1;

                    bool is_stop = (qwen4_tokenizer_is_stop(&eng->tok, next_tok) != 0);
                    PsExecScanEvent ev2 = is_stop ? PS_EXEC_EV_NONE : tpu_exec_feed_token(&eng->tok, &sl.exec_ctx, next_tok);
                    {
                        std::lock_guard<std::mutex> lk(sl.req->mu);
                        sl.req->out_tokens.push_back(next_tok);
                    }
                    sl.req->cv.notify_one();
                    if (!is_stop && tpu_exec_event_triggers_vm(ev2)) {
                        (void)ps_exec_pool_submit(exec_pool, &sl.exec_ctx, next_tok, sl.exec_emitted, tpu_exec_forced_trap(ev2));
                    }
                    if (is_stop) finish_slot(sl, "stop");
                    else if (sl.gen_count >= sl.req->max_tokens || sl.pos >= (int32_t)eng->cfg.max_ctx - 1) {
                        finish_slot(sl, "length");
                    }
                } else {
                    (void)ps_exec_slot_finish_inject(&sl.exec_ctx, sl.exec_ctx.pending_start_tok, sl.exec_ctx.pending_start_tok + 1);
                }
            }

            /* 1. Run ONE batched decode step across all active decode-ready slots FIRST (protects ITL!)
               Partition around any PS_EXEC_SLOT_WAIT slots so paused slot state is NEVER overwritten
               while sibling slots decode continuously with 0.0 ms stall! */
            std::vector<std::pair<int, int>> dec_runs; /* (start_slot, end_slot inclusive) */
            int total_ready_dec = 0;
            int total_wait_dec = 0;
            {
                int r_start = -1, r_end = -1;
                for (int i = 0; i < BM; i++) {
                    if (is_slot_exec_waiting(i)) {
                        total_wait_dec++;
                        if (r_start >= 0) { dec_runs.emplace_back(r_start, r_end); r_start = -1; r_end = -1; }
                        continue;
                    }
                    if (slots[i].busy && !slots[i].in_chunk_prefill) {
                        if (r_start < 0) r_start = i;
                        r_end = i;
                        total_ready_dec++;
                    }
                }
                if (r_start >= 0) dec_runs.emplace_back(r_start, r_end);
            }
            active_slot_count.store(total_ready_dec + total_wait_dec + (chunk_pf_slot >= 0 && slots[chunk_pf_slot].busy ? 1 : 0));

            for (const auto &run : dec_runs) {
                int first_act = run.first, last_act = run.second;
                int cnt_act = 0;
                for (int i = first_act; i <= last_act; i++) {
                    if (slots[i].busy && !slots[i].in_chunk_prefill) cnt_act++;
                }
                if (cnt_act <= 0) continue;

                /* Select smallest compiled batch bucket B that covers [first_act..last_act] without touching any WAIT slot.
                   When IE-19 speculation is active at B <= spec_slots and cnt_act == 2, prefer B=2 verify bucket! */
                int B = 1, slot_base = first_act;
                bool picked = false;
                bool spec_b2_picked = false;
                if (cnt_act == 2 && eng->spec_slots >= 2 && total_ready_dec <= eng->spec_slots &&
                    eng->executable_for_verify(2, 2) != nullptr && (last_act - first_act + 1) <= 2) {
                    int sb = std::min(first_act, BM - 2);
                    if (sb < 0) sb = 0;
                    bool overlaps_wait = false;
                    for (int j = sb; j < sb + 2; j++) {
                        if (is_slot_exec_waiting(j) || (slots[j].busy && slots[j].in_chunk_prefill)) {
                            overlaps_wait = true; break;
                        }
                    }
                    if (!overlaps_wait) {
                        B = 2; slot_base = sb; picked = true; spec_b2_picked = true;
                    }
                }
                if (!picked && cnt_act > 1) {
                    const int buckets[7] = { 4, 8, 16, 32, 64, 128, 256 };
                    for (int bi = 0; bi < 7; bi++) {
                        int cand = buckets[bi];
                        if (cand > BM || !eng->executable_for_batch(cand)) continue;
                        if (last_act - first_act + 1 <= cand) {
                            int sb = std::min(first_act, BM - cand);
                            if (sb < 0) sb = 0;
                            bool overlaps_wait = false;
                            for (int j = sb; j < sb + cand; j++) {
                                if (is_slot_exec_waiting(j) || (slots[j].busy && slots[j].in_chunk_prefill)) {
                                    overlaps_wait = true; break;
                                }
                            }
                            if (!overlaps_wait) {
                                B = cand; slot_base = sb; picked = true; break;
                            }
                        }
                    }
                }
                /* If a WAIT slot prevented a single multi-slot window, step each ready slot in this run at B=1 */
                std::vector<std::pair<int, int>> sub_batches;
                if (picked || cnt_act == 1) {
                    sub_batches.emplace_back(B, slot_base);
                } else {
                    for (int i = first_act; i <= last_act; i++) {
                        if (slots[i].busy && !slots[i].in_chunk_prefill) sub_batches.emplace_back(1, i);
                    }
                }

                for (const auto &sb_pair : sub_batches) {
                    int sB = sb_pair.first;
                    int sBase = sb_pair.second;
                    int32_t cur_t[256] = {0}, p1_t[256] = {0}, p2_t[256] = {0}, pos_t[256] = {0}, lid_t[256] = {0};
                    float lsc_t[256];
                    bool all_spec_elig = (eng->spec_slots > 0 && total_ready_dec <= eng->spec_slots &&
                                          (sB == 1 || sB == 2 || sB == 4));
                    bool all_mtp_ready = (all_spec_elig && eng->has_mtp && eng->cli.spec_mode != "ngram" &&
                                          sBase + sB <= eng->spec_slots);
                    int min_ctx_rem = (int)eng->cfg.max_ctx;
                    int n_act_sb = 0;
                    for (int b = 0; b < sB; b++) {
                        const ActiveSlot &sl = slots[sBase + b];
                        if (sl.busy && !sl.in_chunk_prefill) {
                            n_act_sb++;
                            cur_t[b] = sl.cur_tok;
                            p1_t[b]  = sl.prev1;
                            p2_t[b]  = sl.prev2;
                            pos_t[b] = sl.pos;
                            lid_t[b] = sl.req->lora_id;
                            lsc_t[b] = sl.req->lora_scale;
                            if (total_ready_dec > sl.req->peak_batch) sl.req->peak_batch = total_ready_dec;
                            int rem_c = (int)eng->cfg.max_ctx - 1 - sl.pos;
                            if (rem_c < min_ctx_rem) min_ctx_rem = rem_c;
                            if (sl.gen_count == 0 || sl.forced_head < sl.forced_len || rem_c < 4 ||
                                eng->cli.loop_guard ||
                                sl.req->presence_penalty != 0.0 || sl.req->frequency_penalty != 0.0) {
                                all_spec_elig = false;
                            }
                            if (!sl.mtp_ready) all_mtp_ready = false;
                        } else {
                            cur_t[b] = QWEN4_TOK_ENDOFTEXT;
                            p1_t[b]  = QWEN4_TOK_ENDOFTEXT;
                            p2_t[b]  = QWEN4_TOK_ENDOFTEXT;
                            pos_t[b] = 0;
                            lid_t[b] = 0;
                            lsc_t[b] = 1.0f;
                        }
                    }

                    /* RC-08 + IE-19: Batch-adaptive speculative decode at B <= 4 (DFlash2 K=7 at B=1; strict K=0 above B=4!) */
                    if (all_spec_elig && n_act_sb > 0) {
                        const bool dflash_ok = (sB == 1 && total_ready_dec == 1 && eng->has_dflash &&
                                                sBase < eng->spec_slots && slots[sBase].df_ready &&
                                                min_ctx_rem >= 8 && eng->executable_for_verify(1, 7) != nullptr &&
                                                eng->cli.spec_mode != "mtp" && eng->cli.spec_mode != "ngram");
                        const bool allow_host_draft = (eng->cli.spec_mode != "mtp");
                        const int host_k_want = dflash_ok ? 7 : ((sB == 1) ? 3 : 2);
                        int32_t host_draft[4 * 7] = {0};
                        bool all_tool = allow_host_draft;
                        bool all_host = allow_host_draft;
                        int min_host_got = host_k_want;
                        if (allow_host_draft) {
                            for (int b = 0; b < sB; b++) {
                                ActiveSlot &sl = slots[sBase + b];
                                if (!sl.busy || sl.in_chunk_prefill) continue;
                                int32_t tmp_d[7] = {0};
                                int got_t = TpuToolScaffoldDrafter::draft_tokens(
                                    &eng->tok, sl.xml_tail, sl.req->tools_json, sl.cur_tok, host_k_want, tmp_d);
                                if (got_t >= 2) {
                                    for (int s = 0; s < got_t; s++) host_draft[b * 7 + s] = tmp_d[s];
                                    if (got_t < min_host_got) min_host_got = got_t;
                                } else {
                                    all_tool = false;
                                    int got_n = sl.ngram.draft(sl.full_tokens, sl.cur_tok, host_k_want, tmp_d);
                                    if (got_n >= 2) {
                                        for (int s = 0; s < got_n; s++) host_draft[b * 7 + s] = tmp_d[s];
                                        if (got_n < min_host_got) min_host_got = got_n;
                                    } else {
                                        all_host = false;
                                        min_host_got = 0;
                                    }
                                }
                            }
                        } else {
                            min_host_got = 0;
                        }
                        if (!all_host) all_tool = false;

                        coax_t_TpuSpecDecision sdec = tpu_q4_select_spec_mode_v2(
                            total_ready_dec, spec_ema_milli,
                            (all_host && !all_tool), all_tool,
                            dflash_ok, all_host ? min_host_got : 0);
                        int k_use = (int)sdec.k_draft;
                        if (sdec.source == COAX_TpuSpecSource_dflash2) {
                            if (!dflash_ok) k_use = 0;
                            else k_use = 7;
                        } else if (sdec.source == COAX_TpuSpecSource_mtp) {
                            if (!all_mtp_ready) k_use = 0;
                            else {
                                if (k_use > eng->cli.spec_k) k_use = eng->cli.spec_k;
                                if (k_use > min_ctx_rem - 1) k_use = min_ctx_rem - 1;
                                if (eng->executable_for_mtp_draft(sB, k_use) == nullptr) k_use = 0;
                            }
                        } else if (sdec.source == COAX_TpuSpecSource_ngram || sdec.source == COAX_TpuSpecSource_tool_scaffold) {
                            if (k_use > min_host_got) k_use = min_host_got;
                            if (k_use > min_ctx_rem - 1) k_use = min_ctx_rem - 1;
                            if (k_use > 3 && k_use < 7) k_use = 3;
                        } else {
                            k_use = 0;
                        }
                        if (k_use >= 2 && eng->executable_for_verify(sB, k_use) != nullptr) {
                            int32_t draft_toks[4 * 7] = {0};
                            bool draft_ok = true;
                            if (sdec.source == COAX_TpuSpecSource_dflash2) {
                                int seed_cnt = (all_host && min_host_got > 0 && min_host_got < 7) ? min_host_got : 0;
                                draft_ok = eng->dflash_draft_b1(sBase, cur_t[0], pos_t[0], slots[sBase].df_min_valid_pos,
                                                                host_draft, seed_cnt, draft_toks);
                            } else if (sdec.source == COAX_TpuSpecSource_mtp) {
                                int32_t mp_t[4] = {0}, mks_t[4] = {0};
                                for (int b = 0; b < sB; b++) {
                                    const ActiveSlot &sl = slots[sBase + b];
                                    if (sl.busy && !sl.in_chunk_prefill) {
                                        mp_t[b] = sl.mtp_pos;
                                        mks_t[b] = sl.mtp_kv_start;
                                    }
                                }
                                draft_ok = eng->mtp_draft_batch(sB, sBase, k_use, cur_t, mp_t, mks_t, draft_toks);
                            } else {
                                for (int b = 0; b < sB; b++) {
                                    for (int s = 0; s < k_use; s++) draft_toks[b * k_use + s] = host_draft[b * 7 + s];
                                }
                            }

                            int32_t auto_ci[4] = {0};
                            double vsec = 0.0;
                            if (draft_ok && eng->verify_step_batch(sB, sBase, k_use, cur_t, p1_t, p2_t, pos_t, draft_toks,
                                                                   top_ids, top_logits, auto_ci, &vsec, lid_t, lsc_t)) {
                                decode_step_seq++;
                                double t_after = now_sec();
                                const int T_ver = k_use + 1;
                                int32_t final_ci[4] = {0};
                                bool need_rollback = false;
                                struct SlotSpecOutcome {
                                    bool active = false;
                                    bool cancelled = false;
                                    int commit_idx = 0;
                                    int n_emit = 0;
                                    int32_t emit_toks[8] = {0};
                                    bool hit_stop = false;
                                    bool hit_len = false;
                                    bool hit_exec = false;
                                    PsExecScanEvent exec_ev = PS_EXEC_EV_NONE;
                                } outcomes[4];

                                for (int b = 0; b < sB; b++) {
                                    final_ci[b] = auto_ci[b];
                                    ActiveSlot &sl = slots[sBase + b];
                                    if (!sl.busy || sl.in_chunk_prefill) continue;
                                    outcomes[b].active = true;
                                    {
                                        std::lock_guard<std::mutex> lk(sl.req->mu);
                                        outcomes[b].cancelled = sl.req->cancelled;
                                    }
                                    if (outcomes[b].cancelled) continue;

                                    int raw_acc = 0;
                                    int32_t bonus_tok = 0;
                                    Qwen4TpuEngine::accept_spec_tokens(
                                        draft_toks + b * k_use, k_use,
                                        top_ids.data() + (size_t)b * T_ver * K,
                                        top_logits.data() + (size_t)b * T_ver * K,
                                        K, sl.req->temperature, sl.req->top_p, sl.req->top_k, sl.req->rng,
                                        raw_acc, bonus_tok);

                                    int32_t cand[8] = {0};
                                    for (int i = 0; i < raw_acc; i++) cand[i] = draft_toks[b * k_use + i];
                                    cand[raw_acc] = bonus_tok;

                                    /* Scan exact boundaries: stop, max_tokens, --think-budget, OO-06 </exec_call> */
                                    int forced_stop = -1;
                                    for (int i = 0; i <= raw_acc; i++) {
                                        int32_t tk = cand[i];
                                        if (tk == QWEN4_TOK_THINK_CLOSE) {
                                            sl.in_think = false;
                                        } else if (tk == QWEN4_TOK_THINK_OPEN) {
                                            sl.in_think = true;
                                        } else if (sl.in_think) {
                                            if (!sl.think_close_forced) {
                                                int close_n = (int)std::max(eng->think_close_seq.size(), eng->think_budget_close_seq.size());
                                                int ctx_rem = (int)eng->cfg.max_ctx - 1 - sl.prompt_limit;
                                                int eff_b = (sl.req->think_budget > 0)
                                                            ? (int)tpu_q4_effective_think_budget(
                                                                  sl.req->think_budget, sl.req->max_tokens, ctx_rem, close_n)
                                                            : 0;
                                                bool hit_budget = (eff_b > 0 && sl.think_tokens >= eff_b);
                                                bool hit_early_stop = tpu_q4_should_force_close_think_on_early_stop(
                                                    sl.in_think, sl.think_close_forced,
                                                    qwen4_tokenizer_is_stop(&eng->tok, tk) != 0,
                                                    sl.gen_count + i, sl.req->max_tokens,
                                                    sl.pos + i, (int)eng->cfg.max_ctx, close_n);
                                                if (hit_budget || hit_early_stop) {
                                                    sl.think_close_forced = true;
                                                    const std::vector<int32_t> &cseq =
                                                        (hit_budget && !eng->think_budget_close_seq.empty() &&
                                                         sl.gen_count + i + (int)eng->think_budget_close_seq.size() < sl.req->max_tokens &&
                                                         sl.pos + i + (int)eng->think_budget_close_seq.size() < (int)eng->cfg.max_ctx - 1)
                                                        ? eng->think_budget_close_seq : eng->think_close_seq;
                                                    if (hit_budget) {
                                                        sl.req->think_budget_triggered = true;
                                                        total_think_budget_hits.fetch_add(1);
                                                    }
                                                    sl.forced_len = 0;
                                                    for (int32_t ft : cseq) {
                                                        if (sl.forced_len < 64) sl.forced_q[sl.forced_len++] = ft;
                                                    }
                                                    sl.forced_head = 0;
                                                    int32_t prev_t = (i == 0) ? sl.cur_tok : cand[i - 1];
                                                    if (sl.forced_len >= 2 && prev_t == sl.forced_q[0] && sl.forced_q[1] == QWEN4_TOK_THINK_CLOSE) {
                                                        sl.forced_head = 1;
                                                    }
                                                    tk = sl.forced_q[sl.forced_head++];
                                                    cand[i] = tk;
                                                    if (tk == QWEN4_TOK_THINK_CLOSE) sl.in_think = false;
                                                    forced_stop = i;
                                                }
                                            }
                                            if (sl.in_think && !sl.think_close_forced) sl.think_tokens += 1;
                                        }

                                        bool is_stop = (qwen4_tokenizer_is_stop(&eng->tok, tk) != 0);
                                        if (is_stop) {
                                            outcomes[b].hit_stop = true;
                                            if (forced_stop < 0) forced_stop = i;
                                        }
                                        if (!is_stop && sl.exec_enabled) {
                                            sl.exec_emitted += 1;
                                            PsExecScanEvent ev_ec = tpu_exec_feed_token(&eng->tok, &sl.exec_ctx, tk);
                                            if (tpu_exec_event_triggers_vm(ev_ec)) {
                                                outcomes[b].hit_exec = true;
                                                outcomes[b].exec_ev = ev_ec;
                                                if (forced_stop < 0) forced_stop = i;
                                            }
                                        }
                                        if (sl.gen_count + i + 1 >= sl.req->max_tokens || sl.pos + i + 1 >= (int32_t)eng->cfg.max_ctx - 1) {
                                            if (!outcomes[b].hit_stop) outcomes[b].hit_len = true;
                                            if (forced_stop < 0) forced_stop = i;
                                        }
                                        if (forced_stop >= 0) break;
                                    }

                                    int rem_max_toks = std::max(1, sl.req->max_tokens - sl.gen_count);
                                    coax_t_TpuSpecCommitPlan plan = tpu_q4_spec_commit_plan_v2(
                                        sl.pos, eng->cfg.max_ctx, rem_max_toks, k_use, (k_use > 3) ? 7 : 3, raw_acc, forced_stop);
                                    int ci = (int)plan.state_commit_idx;
                                    if (ci < 0) ci = 0;
                                    if (ci > k_use) ci = k_use;
                                    final_ci[b] = ci;
                                    if (ci != auto_ci[b]) need_rollback = true;
                                    outcomes[b].commit_idx = ci;
                                    outcomes[b].n_emit = (int)plan.committed_tokens;
                                    for (int i = 0; i < outcomes[b].n_emit && i < 8; i++) outcomes[b].emit_toks[i] = cand[i];

                                    prom.spec_drafted_total.fetch_add(k_use, std::memory_order_relaxed);
                                    prom.spec_accepted_total.fetch_add((int64_t)plan.accepted_drafts, std::memory_order_relaxed);
                                    if (sdec.source == COAX_TpuSpecSource_mtp || sdec.source == COAX_TpuSpecSource_dflash2) prom.spec_rounds_mtp.fetch_add(1, std::memory_order_relaxed);
                                    else if (sdec.source == COAX_TpuSpecSource_tool_scaffold) prom.spec_rounds_tool.fetch_add(1, std::memory_order_relaxed);
                                    else prom.spec_rounds_ngram.fetch_add(1, std::memory_order_relaxed);
                                    spec_ema_milli = (int)tpu_q4_spec_ema_update_milli(spec_ema_milli, plan.accepted_drafts, k_use);
                                }

                                /* Roll back donated st_{ple,gc,gs,h} ONLY when stochastic/boundary commit differs from greedy auto-commit */
                                if (need_rollback) {
                                    (void)eng->spec_commit_batch(sB, sBase, final_ci);
                                }

                                /* Finalize per-slot token history, stream SSE tokens, and trigger exec-vm / completion */
                                for (int b = 0; b < sB; b++) {
                                    if (!outcomes[b].active) continue;
                                    ActiveSlot &sl = slots[sBase + b];
                                    if (outcomes[b].cancelled) { prom.inc_req(3); finish_slot(sl, "stop"); continue; }

                                    int old_pos = sl.pos;
                                    int n_em = outcomes[b].n_emit;
                                    if (eng->has_dflash && (sBase + b) < eng->spec_slots) {
                                        if (sB == 1 && k_use == 7) {
                                            (void)eng->commit_last_ver_dflash_kv(sBase, old_pos, n_em);
                                            sl.df_ready = true;
                                        } else {
                                            sl.df_min_valid_pos = old_pos + n_em;
                                        }
                                    }
                                    /* Tokens processed by TPU in this verify step: old cur_tok, emit[0..n_em-2] */
                                    sl.full_tokens.push_back(sl.cur_tok);
                                    for (int i = 0; i + 1 < n_em; i++) sl.full_tokens.push_back(outcomes[b].emit_toks[i]);
                                    sl.ngram.ingest(sl.full_tokens);

                                    if (sl.req->last_tok_sec > 0.0 && n_em > 0) {
                                        double per_tok_ms = ((t_after - sl.req->last_tok_sec) * 1000.0) / (double)n_em;
                                        for (int i = 0; i < n_em; i++) prom.obs_itl_ms(per_tok_ms);
                                    }
                                    sl.req->last_tok_sec = t_after;

                                    int32_t seq_adv[12] = {0};
                                    seq_adv[0] = sl.prev2;
                                    seq_adv[1] = sl.prev1;
                                    seq_adv[2] = sl.cur_tok;
                                    for (int i = 0; i < n_em; i++) seq_adv[3 + i] = outcomes[b].emit_toks[i];
                                    sl.prev2 = seq_adv[n_em];
                                    sl.prev1 = seq_adv[n_em + 1];
                                    sl.cur_tok = seq_adv[n_em + 2];
                                    sl.pos += n_em;
                                    sl.gen_count += n_em;
                                    sl.mtp_pos = sl.pos - 1;
                                    if (sdec.source != COAX_TpuSpecSource_mtp) {
                                        /* MTP KV wasn't updated during DFlash2/N-gram/tool round: advance kv_start so MTP never reads gaps */
                                        sl.mtp_kv_start = sl.mtp_pos;
                                    }
                                    if (eng->has_mtp && (sBase + b) < eng->spec_slots) sl.mtp_ready = true;

                                    for (int i = 0; i < n_em; i++) tpu_append_xml_tail(&eng->tok, sl.xml_tail, outcomes[b].emit_toks[i]);

                                    if (eng->g1_slots > 0 && sl.pos >= 64 && (sl.pos % 64) == 0 && (int)sl.full_tokens.size() == sl.pos) {
                                        (void)eng->prefix_save_from_slot(
                                            sBase + b, sl.req->cache_salt, sl.req->lora_id, sl.req->lora_scale_milli,
                                            sl.full_tokens.data(), sl.pos, now_mono_ms(), &prom);
                                    }

                                    {
                                        std::lock_guard<std::mutex> lk(sl.req->mu);
                                        for (int i = 0; i < n_em; i++) {
                                            int32_t etk = outcomes[b].emit_toks[i];
                                            if (qwen4_tokenizer_is_stop(&eng->tok, etk) == 0) {
                                                sl.req->append_ir7_step(
                                                    top_ids.data() + ((size_t)b * T_ver + (size_t)i) * K,
                                                    top_logits.data() + ((size_t)b * T_ver + (size_t)i) * K, K);
                                            }
                                            sl.req->out_tokens.push_back(etk);
                                        }
                                    }
                                    sl.req->cv.notify_one();

                                    if (outcomes[b].hit_exec && exec_pool) {
                                        (void)ps_exec_pool_submit(exec_pool, &sl.exec_ctx, sl.cur_tok, sl.exec_emitted,
                                                                  tpu_exec_forced_trap(outcomes[b].exec_ev));
                                    }
                                    if (outcomes[b].hit_stop) finish_slot(sl, "stop");
                                    else if (outcomes[b].hit_len) finish_slot(sl, "length");
                                }
                                continue; /* Speculative round done! */
                            }
                        }
                    }

                    /* If B=2 was chosen solely for speculation and fell through, promote to B=4 or step B=1 */
                    if (spec_b2_picked && sB == 2 && !eng->executable_for_batch(2)) {
                        int fb_B = (BM >= 4 && eng->executable_for_batch(4) != nullptr) ? 4 : 1;
                        if (fb_B == 4) {
                            int fb_base = std::min(sBase, BM - 4);
                            if (fb_base < 0) fb_base = 0;
                            bool ov = false;
                            for (int j = fb_base; j < fb_base + 4; j++) {
                                if (is_slot_exec_waiting(j) || (slots[j].busy && slots[j].in_chunk_prefill)) { ov = true; break; }
                            }
                            if (!ov) {
                                sB = 4; sBase = fb_base;
                                for (int b = 0; b < 4; b++) {
                                    const ActiveSlot &sl = slots[sBase + b];
                                    if (sl.busy && !sl.in_chunk_prefill) {
                                        cur_t[b] = sl.cur_tok; p1_t[b] = sl.prev1; p2_t[b] = sl.prev2;
                                        pos_t[b] = sl.pos; lid_t[b] = sl.req->lora_id; lsc_t[b] = sl.req->lora_scale;
                                    } else {
                                        cur_t[b] = QWEN4_TOK_ENDOFTEXT; p1_t[b] = QWEN4_TOK_ENDOFTEXT;
                                        p2_t[b] = QWEN4_TOK_ENDOFTEXT; pos_t[b] = 0; lid_t[b] = 0; lsc_t[b] = 1.0f;
                                    }
                                }
                            } else {
                                sB = 1;
                            }
                        } else {
                            sB = 1;
                        }
                    }

                    double dsec = 0.0;
                    if (!eng->decode_step_batch(sB, sBase, cur_t, p1_t, p2_t, pos_t, top_ids, top_logits, &dsec, lid_t, lsc_t)) {
                        for (int b = 0; b < sB; b++) {
                            if (slots[sBase + b].busy && !slots[sBase + b].in_chunk_prefill) {
                                finish_slot(slots[sBase + b], "error", true, "TPU decode step failed");
                            }
                        }
                        continue;
                    }
                    decode_step_seq++;
                    double t_after = now_sec();

                    for (int b = 0; b < sB; b++) {
                        ActiveSlot &sl = slots[sBase + b];
                        if (!sl.busy || sl.in_chunk_prefill) continue;
                        bool cancelled = false;
                        {
                            std::lock_guard<std::mutex> lk(sl.req->mu);
                            cancelled = sl.req->cancelled;
                        }
                        if (cancelled) { prom.inc_req(3); finish_slot(sl, "stop"); continue; }

                        if (sl.gen_count == 0 && sl.prompt_cursor + 1 < sl.prompt_limit) {
                            sl.prompt_cursor += 1;
                            sl.prev2 = sl.prev1;
                            sl.prev1 = sl.cur_tok;
                            sl.cur_tok = sl.req->prompt_ids[sl.prompt_cursor];
                            sl.pos += 1;
                            continue;
                        }

                        /* Record token that was just processed by TPU into full_tokens (exact position sl.pos) */
                        if (sl.gen_count > 0) {
                            sl.full_tokens.push_back(sl.cur_tok);
                            sl.ngram.ingest(sl.full_tokens);
                        }

                        int32_t next_tok = 0;
                        if (sl.forced_head < sl.forced_len) {
                            next_tok = sl.forced_q[sl.forced_head++];
                            if (next_tok == QWEN4_TOK_THINK_CLOSE) sl.in_think = false;
                        } else {
                            const int32_t *cand_ids = top_ids.data() + (size_t)b * K;
                            const float *cand_lgs = top_logits.data() + (size_t)b * K;
                            int32_t lg_ids[256];
                            float lg_vals[256];
                            if (eng->cli.loop_guard && !sl.full_tokens.empty()) {
                                Qwen4TpuEngine::apply_sliding_4gram_loop_guard(
                                    sl.full_tokens.data(), (int)sl.full_tokens.size(), sl.prompt_limit,
                                    cand_ids, cand_lgs, K, lg_ids, lg_vals);
                                cand_ids = lg_ids;
                                cand_lgs = lg_vals;
                            }
                            next_tok = Qwen4TpuEngine::sample_topk_penalized(
                                cand_ids, cand_lgs,
                                K, sl.req->temperature, sl.req->top_p, sl.req->top_k,
                                sl.req->presence_penalty, sl.req->frequency_penalty,
                                &sl.gen_tok_counts, sl.req->rng);
                            if (next_tok == QWEN4_TOK_THINK_CLOSE) {
                                sl.in_think = false;
                            } else if (next_tok == QWEN4_TOK_THINK_OPEN) {
                                sl.in_think = true;
                            } else if (sl.in_think) {
                                if (!sl.think_close_forced) {
                                    int close_n = (int)std::max(eng->think_close_seq.size(), eng->think_budget_close_seq.size());
                                    int ctx_rem = (int)eng->cfg.max_ctx - 1 - sl.prompt_limit;
                                    int eff_budget = (sl.req->think_budget > 0 && sl.gen_count > 0)
                                                     ? (int)tpu_q4_effective_think_budget(
                                                           sl.req->think_budget, sl.req->max_tokens, ctx_rem, close_n)
                                                     : 0;
                                    bool hit_budget = (eff_budget > 0 && sl.think_tokens >= eff_budget);
                                    bool hit_early_stop = tpu_q4_should_force_close_think_on_early_stop(
                                        sl.in_think, sl.think_close_forced,
                                        qwen4_tokenizer_is_stop(&eng->tok, next_tok) != 0,
                                        sl.gen_count, sl.req->max_tokens,
                                        sl.pos, (int)eng->cfg.max_ctx, close_n);
                                    if (hit_budget || hit_early_stop) {
                                        sl.think_close_forced = true;
                                        const std::vector<int32_t> &cseq =
                                            (hit_budget && !eng->think_budget_close_seq.empty() &&
                                             sl.gen_count + (int)eng->think_budget_close_seq.size() < sl.req->max_tokens &&
                                             sl.pos + (int)eng->think_budget_close_seq.size() < (int)eng->cfg.max_ctx - 1)
                                            ? eng->think_budget_close_seq : eng->think_close_seq;
                                        if (hit_budget) {
                                            sl.req->think_budget_triggered = true;
                                            total_think_budget_hits.fetch_add(1);
                                        }
                                        sl.forced_len = 0;
                                        for (int32_t ft : cseq) {
                                            if (sl.forced_len < 64) sl.forced_q[sl.forced_len++] = ft;
                                        }
                                        sl.forced_head = 0;
                                        if (sl.forced_len >= 2 && sl.cur_tok == sl.forced_q[0] && sl.forced_q[1] == QWEN4_TOK_THINK_CLOSE) {
                                            sl.forced_head = 1;
                                        }
                                        next_tok = sl.forced_q[sl.forced_head++];
                                        if (next_tok == QWEN4_TOK_THINK_CLOSE) sl.in_think = false;
                                    }
                                }
                                if (sl.in_think && !sl.think_close_forced) {
                                    sl.think_tokens += 1;
                                }
                            }
                        }

                        if (sl.gen_count == 0) {
                            total_prompt_tokens.fetch_add((uint64_t)sl.prompt_limit);
                            prom.obs_isl((int64_t)sl.prompt_limit);
                            sl.req->first_tok_sec = t_after;
                            sl.req->last_tok_sec = t_after;
                            sl.req->prefill_sec = t_after - sl.step_pf_start;
                            sl.prompt_cursor = sl.prompt_limit;
                            record_ttft((t_after - sl.req->submit_sec) * 1000.0);
                        } else {
                            if (sl.req->last_tok_sec > 0.0) prom.obs_itl_ms((t_after - sl.req->last_tok_sec) * 1000.0);
                            sl.req->last_tok_sec = t_after;
                        }
                        sl.prev2 = sl.prev1;
                        sl.prev1 = sl.cur_tok;
                        sl.cur_tok = next_tok;
                        sl.gen_tok_counts[next_tok] += 1;
                        sl.pos += 1;
                        sl.gen_count += 1;
                        sl.mtp_pos = sl.pos - 1;
                        sl.mtp_kv_start = sl.mtp_pos;
                        sl.mtp_ready = false; /* regular decode does not update st_h_nextn */
                        if (eng->has_dflash && (sBase + b) < eng->spec_slots) {
                            if (sB == 1) sl.df_ready = true;
                            else sl.df_min_valid_pos = sl.pos;
                        }
                        tpu_append_xml_tail(&eng->tok, sl.xml_tail, next_tok);

                        /* Snapshot B: save exact 64-token aligned multi-turn state into G1 when B <= 4
                           (avoids synchronous G1->G2 PCIe D2H thrashing & P99 ITL spikes during high-B bursts) */
                        if (cnt_act <= 4 && eng->g1_slots > 0 && sl.pos >= 64 && (sl.pos % 64) == 0 && (int)sl.full_tokens.size() == sl.pos) {
                            (void)eng->prefix_save_from_slot(
                                sBase + b, sl.req->cache_salt, sl.req->lora_id, sl.req->lora_scale_milli,
                                sl.full_tokens.data(), sl.pos, now_mono_ms(), &prom);
                        }

                        bool is_stop = (qwen4_tokenizer_is_stop(&eng->tok, next_tok) != 0);
                        PsExecScanEvent ev_ec = PS_EXEC_EV_NONE;
                        if (sl.exec_enabled && !is_stop) {
                            sl.exec_emitted += 1;
                            ev_ec = tpu_exec_feed_token(&eng->tok, &sl.exec_ctx, next_tok);
                        }
                        {
                            std::lock_guard<std::mutex> lk(sl.req->mu);
                            if (!is_stop) {
                                sl.req->append_ir7_step(
                                    top_ids.data() + (size_t)b * K,
                                    top_logits.data() + (size_t)b * K, K);
                            }
                            sl.req->out_tokens.push_back(next_tok);
                        }
                        sl.req->cv.notify_one();

                        if (!is_stop && sl.exec_enabled && exec_pool && tpu_exec_event_triggers_vm(ev_ec)) {
                            (void)ps_exec_pool_submit(exec_pool, &sl.exec_ctx, next_tok, sl.exec_emitted, tpu_exec_forced_trap(ev_ec));
                        }

                        if (is_stop) finish_slot(sl, "stop");
                        else if (sl.gen_count >= sl.req->max_tokens || sl.pos >= (int32_t)eng->cfg.max_ctx - 1) {
                            finish_slot(sl, "length");
                        }
                    }
                }
            }

            /* If all active slots are waiting on fast CPU exec-vm jobs, yield briefly (0.1 ms) instead of spinning */
            if (total_ready_dec == 0 && total_wait_dec > 0 && chunk_pf_slot < 0) {
                struct timespec ts_w{}; ts_w.tv_nsec = 100000L;
                nanosleep(&ts_w, nullptr);
            }

            /* 2. Advance interleaved chunked prefill (Part B adaptive schedule) */
            if (chunk_pf_slot >= 0 && slots[chunk_pf_slot].busy && slots[chunk_pf_slot].in_chunk_prefill) {
                ActiveSlot &psl = slots[chunk_pf_slot];
                bool canc = false;
                {
                    std::lock_guard<std::mutex> lk(psl.req->mu);
                    canc = psl.req->cancelled;
                }
                if (canc) {
                    prom.inc_req(3);
                    finish_slot(psl, "stop");
                } else {
                    int short_t = (eng->exe_prefill_short != nullptr) ? eng->cli.short_prefill_chunk : 0;
                    int long_t = (eng->exe_prefill_long != nullptr) ? eng->cli.long_prefill_chunk : 0;
                    coax_t_TpuQ4PrefillPace pace = tpu_q4_prefill_pacing(
                        total_ready_dec, (int64_t)(decode_step_seq & 1ULL),
                        short_t, (int)eng->cfg.prefill_chunk, long_t);
                    int chunks_this_turn = (int)pace.chunks_this_step;
                    int max_T_allow = (int)pace.max_chunk_tokens;
                    prom.prefill_chunk_tokens.store(max_T_allow, std::memory_order_relaxed);
                    for (int ci = 0; ci < chunks_this_turn && psl.prompt_cursor < psl.prompt_limit; ci++) {
                        double t_c0 = now_sec();
                        int lim = (!psl.prefix_saved && psl.prefix_save_target > psl.prompt_cursor)
                                  ? psl.prefix_save_target : psl.prompt_limit;
                        int vlen = 0;
                        if (!eng->execute_prefill_chunk(
                                chunk_pf_slot, psl.req->prompt_ids.data(), psl.all_ple.data(),
                                psl.prompt_cursor, lim, max_T_allow, vlen,
                                (lim == psl.prompt_limit) ? &top_ids : nullptr,
                                (lim == psl.prompt_limit) ? &top_logits : nullptr,
                                psl.req->lora_id, psl.req->lora_scale, psl.ple_base_pos, 0)) {
                            finish_slot(psl, "error", true, "TPU chunked prefill failed");
                            break;
                        }
                        psl.step_pf_accum_sec += (now_sec() - t_c0);
                        psl.prompt_cursor += vlen;
                        if (!psl.prefix_saved && psl.prompt_cursor == psl.prefix_save_target && eng->g1_slots > 0) {
                            (void)eng->prefix_save_from_slot(
                                chunk_pf_slot, psl.req->cache_salt, psl.req->lora_id, psl.req->lora_scale_milli,
                                psl.req->prompt_ids.data(), psl.prefix_save_target, now_mono_ms(), &prom);
                            psl.prefix_saved = true;
                        }
                        if (psl.prompt_cursor >= psl.prompt_limit) {
                            int32_t tok1 = Qwen4TpuEngine::sample_topk(
                                top_ids.data(), top_logits.data(), K,
                                psl.req->temperature, psl.req->top_p, psl.req->top_k, psl.req->rng);
                            std::shared_ptr<InferRequest> r_done = psl.req;
                            int plen_done = psl.prompt_limit;
                            double pf_tot = psl.step_pf_accum_sec;
                            activate_decoded_first_token(psl, chunk_pf_slot, r_done, plen_done, tok1, pf_tot, n_active, true,
                                                         top_ids.data(), top_logits.data(), K);
                            break;
                        }
                    }
                }
            }
        }
    }
};

/* ---- Minimal Safe JSON Helpers for OpenAI HTTP API ---- */

static std::string json_escape(const char *s, size_t len) {
    std::string out;
    out.reserve(len + 16);
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

/* Extract top-level JSON field value slice (exact nested brace/bracket/string balance) */
static bool json_find_top_field(const std::string &body, const char *key, std::string &val_out) {
    size_t pos = 0;
    auto skip_ws = [&]() { while (pos < body.size() && (unsigned char)body[pos] <= ' ') pos++; };
    auto read_str = [&](std::string &out) -> bool {
        skip_ws();
        if (pos >= body.size() || body[pos] != '"') return false;
        pos++;
        out.clear();
        while (pos < body.size() && body[pos] != '"') {
            if (body[pos] == '\\' && pos + 1 < body.size()) { pos++; out.push_back(body[pos++]); }
            else out.push_back(body[pos++]);
        }
        if (pos >= body.size()) return false;
        pos++;
        return true;
    };
    auto read_raw_val = [&](size_t &v0, size_t &v1) -> bool {
        skip_ws();
        if (pos >= body.size()) return false;
        v0 = pos;
        char c = body[pos];
        if (c == '{' || c == '[') {
            char op = c, cl = (c == '{') ? '}' : ']';
            int depth = 1; pos++;
            bool ins = false;
            while (pos < body.size() && depth > 0) {
                char ch = body[pos++];
                if (ins) { if (ch == '\\' && pos < body.size()) pos++; else if (ch == '"') ins = false; }
                else { if (ch == '"') ins = true; else if (ch == op) depth++; else if (ch == cl) depth--; }
            }
            v1 = pos;
            return depth == 0;
        } else if (c == '"') {
            pos++;
            while (pos < body.size() && body[pos] != '"') {
                if (body[pos] == '\\' && pos + 1 < body.size()) pos++;
                pos++;
            }
            if (pos >= body.size()) return false;
            pos++;
            v1 = pos;
            return true;
        } else {
            while (pos < body.size() && body[pos] != ',' && body[pos] != '}' && body[pos] != ']' && (unsigned char)body[pos] > ' ') pos++;
            v1 = pos;
            return v1 > v0;
        }
    };

    skip_ws();
    if (pos >= body.size() || body[pos] != '{') return false;
    pos++;
    while (pos < body.size()) {
        skip_ws();
        if (pos >= body.size() || body[pos] == '}') break;
        std::string k;
        if (!read_str(k)) break;
        skip_ws();
        if (pos >= body.size() || body[pos] != ':') break;
        pos++;
        size_t v0 = 0, v1 = 0;
        if (!read_raw_val(v0, v1)) break;
        if (k == key) {
            val_out = body.substr(v0, v1 - v0);
            return true;
        }
        skip_ws();
        if (pos < body.size() && body[pos] == ',') pos++;
    }
    return false;
}

static std::string unquote_json_str(const std::string &raw) {
    if (raw.size() < 2 || raw.front() != '"' || raw.back() != '"') return raw;
    std::string out;
    for (size_t i = 1; i + 1 < raw.size(); i++) {
        if (raw[i] == '\\' && i + 2 < raw.size()) {
            char n = raw[++i];
            if (n == 'n') out.push_back('\n');
            else if (n == 'r') out.push_back('\r');
            else if (n == 't') out.push_back('\t');
            else out.push_back(n);
        } else out.push_back(raw[i]);
    }
    return out;
}

/* #1255 (SEC-04): Parse & preflight Ch 274 dual-signed Quarantine promotion receipt (never trust raw quarantine_passed=true) */
struct ParsedV2PromoteHttpReq {
    int target_slot = 1;
    std::string name;
    coax_t_DqpV2PromoteClaim claim{};
    std::vector<uint8_t> ed_sig64;
    std::vector<uint8_t> ml_sig3309;
    std::vector<uint8_t> trusted_ed_pk32;
    std::vector<uint8_t> trusted_ml_pk1952;
};

static bool decode_lower_hex_exact(const std::string &hex_in, size_t want_bytes, std::vector<uint8_t> &out) {
    std::string s;
    s.reserve(hex_in.size());
    for (char c : hex_in) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        s.push_back((c >= 'A' && c <= 'F') ? (char)(c - 'A' + 'a') : c);
    }
    if (s.size() != want_bytes * 2u) return false;
    out.assign(want_bytes, 0);
    coax_string cs{ s.data(), (int64_t)s.size() };
    coax_v_u8 ov{ out.data(), (int64_t)out.size() };
    return tm_hex_decode(cs, ov);
}

static bool parse_v2_promote_http_body(const std::string &body, const ServeCliConfig &cli,
                                       ParsedV2PromoteHttpReq &out, int &http_code_out, std::string &err_out) {
    out = ParsedV2PromoteHttpReq{};
    http_code_out = 403;

    std::string ml_pk_hex = cli.v2_quarantine_mldsa65_pk_hex;
    if (ml_pk_hex.empty() && !cli.v2_quarantine_mldsa65_pk_file.empty()) {
        FILE *fp = fopen(cli.v2_quarantine_mldsa65_pk_file.c_str(), "rb");
        if (fp) {
            if (fseek(fp, 0, SEEK_END) == 0) {
                long sz = ftell(fp);
                if (sz > 0 && sz <= 16384 && fseek(fp, 0, SEEK_SET) == 0) {
                    ml_pk_hex.resize((size_t)sz);
                    if (fread(&ml_pk_hex[0], 1, (size_t)sz, fp) != (size_t)sz) ml_pk_hex.clear();
                }
            }
            fclose(fp);
        }
    }
    if (!decode_lower_hex_exact(cli.v2_quarantine_ed25519_pk_hex, 32u, out.trusted_ed_pk32) ||
        !decode_lower_hex_exact(ml_pk_hex, 1952u, out.trusted_ml_pk1952)) {
        err_out = "quarantine_verifier_pubkey_unconfigured: server requires --v2-quarantine-ed25519-pk and --v2-quarantine-mldsa65-pk";
        return false;
    }

    std::string tval, nval, rjson;
    if (json_find_top_field(body, "target_slot", tval)) out.target_slot = atoi(tval.c_str());
    if (json_find_top_field(body, "name", nval)) out.name = unquote_json_str(nval);

    const std::string &src = json_find_top_field(body, "quarantine_receipt", rjson) ? rjson : body;
    auto req_i64 = [&](const char *k, int64_t &dst) -> bool {
        std::string v;
        if (!json_find_top_field(src, k, v) || v.empty()) return false;
        char *endp = nullptr;
        long long parsed = strtoll(v.c_str(), &endp, 10);
        if (endp == v.c_str()) return false;
        dst = (int64_t)parsed;
        return true;
    };
    int64_t r_slot = out.target_slot, gates = 0;
    (void)req_i64("target_slot", r_slot);
    out.claim.target_slot = (int)r_slot;
    if (!req_i64("min_train_steps", out.claim.min_train_steps) ||
        !req_i64("max_train_steps", out.claim.max_train_steps) ||
        !req_i64("issued_at_s", out.claim.issued_at_s) ||
        !req_i64("expires_at_s", out.claim.expires_at_s) ||
        !req_i64("gates_mask", gates) ||
        !req_i64("kl_nats_x1e6", out.claim.kl_nats_x1e6) ||
        !req_i64("top1_agree_x1e6", out.claim.top1_agree_x1e6) ||
        !req_i64("mtp_accept_x1e6", out.claim.mtp_accept_x1e6)) {
        err_out = "unverified_ch274_quarantine_receipt: caller boolean quarantine_passed is rejected; signed Ch 274 quarantine_receipt required (#1255 SEC-04)";
        return false;
    }
    if (gates < 0 || gates > 0xFFFFFFFFLL) {
        err_out = "unverified_ch274_quarantine_receipt: invalid gates_mask";
        return false;
    }
    out.claim.gates_mask = (uint32_t)gates;

    std::string sha_v, ed_v, ml_v;
    std::vector<uint8_t> sha_b;
    if (!json_find_top_field(src, "staged_sha256", sha_v) ||
        !decode_lower_hex_exact(unquote_json_str(sha_v), 32u, sha_b) ||
        !json_find_top_field(src, "ed25519_sig_hex", ed_v) ||
        !decode_lower_hex_exact(unquote_json_str(ed_v), 64u, out.ed_sig64) ||
        !json_find_top_field(src, "mldsa65_sig_hex", ml_v) ||
        !decode_lower_hex_exact(unquote_json_str(ml_v), 3309u, out.ml_sig3309)) {
        err_out = "unverified_ch274_quarantine_receipt: missing or malformed staged_sha256 / ed25519_sig_hex / mldsa65_sig_hex";
        return false;
    }
    memcpy(&out.claim.staged_sha256, sha_b.data(), 32u);
    http_code_out = 200;
    return true;
}

#ifndef PSIONIC_QWEN4_TPU_SERVE_NO_MAIN
static bool is_sock_disconnected(int fd) {
    if (psionic_abort_tls_should_abort()) return true;
    if (fd < 0) return false;
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN | POLLHUP | POLLERR;
    int r = poll(&pfd, 1, 0);
    if (r <= 0) return false;
    if (pfd.revents & (POLLERR | POLLNVAL | POLLHUP)) return true;
    if (pfd.revents & POLLIN) {
        char c = 0;
        ssize_t n = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
}

static bool send_all(int fd, const char *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = send(fd, data + off, len - off, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        off += (size_t)n;
    }
    return true;
}

static void send_http_json_ex(int fd, int code, const char *status, const std::string &json, bool wire_v2) {
    char hdr[640];
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, X-Psionic-Cache-Salt, X-Psionic-Wire\r\n"
        "Access-Control-Expose-Headers: X-Psionic-Wire\r\n"
        "%s"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n",
        code, status,
        wire_v2 ? "X-Psionic-Wire: v2\r\n" : "",
        json.size());
    send_all(fd, hdr, (size_t)hl);
    send_all(fd, json.data(), json.size());
}

static void send_http_json(int fd, int code, const char *status, const std::string &json) {
    send_http_json_ex(fd, code, status, json, false);
}

static bool tpu_request_wants_wire_v2(const std::string &raw_hdrs) {
    std::string val;
    if (!tpu_extract_http_header(raw_hdrs, "X-Psionic-Wire", val)) return false;
    return val.size() == 2 && (val[0] == 'v' || val[0] == 'V') && val[1] == '2';
}

static int tpu_oaci_parse_cache_policy(const std::string &s) {
    if (s.empty()) return 1;
    if (s == "none") return 0;
    if (s == "memory_only") return 1;
    if (s == "encrypted_l3") return 2;
    return -1;
}

static int tpu_oaci_parse_isolation(const std::string &s) {
    if (s.empty() || s == "standard") return 0;
    if (s == "single_tenant_batch") return 1;
    return -1;
}

static void tpu_oaci_sha256_raw(const uint8_t *data, size_t len, uint8_t out32[32]) {
    coax_string cs = { (const char *)(data ? (const char *)data : ""), (int64_t)len };
    coax_t_S_Digest dg = S_hash(cs);
    for (size_t i = 0; i < 8u; i++) {
        uint32_t w = dg.words.e[i];
        out32[i * 4u + 0u] = (uint8_t)(w >> 24);
        out32[i * 4u + 1u] = (uint8_t)(w >> 16);
        out32[i * 4u + 2u] = (uint8_t)(w >> 8);
        out32[i * 4u + 3u] = (uint8_t)w;
    }
}

static size_t tpu_utf8_safe_chunk_len(const char *s, size_t rem, size_t max_chunk) {
    if (rem <= max_chunk) return rem;
    size_t n = max_chunk;
    while (n > 0 && (((unsigned char)s[n] & 0xC0u) == 0x80u) && (max_chunk - n) < 4u) n--;
    return (n > 0) ? n : max_chunk;
}

static void send_tpu_oaci_refusal(int fd, int code, const char *code_str, const char *reason_str) {
    const char *st = (code == 503) ? "Service Unavailable" : ((code == 409) ? "Conflict" : ((code == 200) ? "OK" : "Bad Request"));
    std::string c = code_str ? code_str : "bad_envelope";
    std::string r = reason_str ? reason_str : "rejected";
    send_http_json(fd, code, st,
        "{\"v\":\"openagents.oaci.v1\",\"blind_refusal\":{\"code\":\"" +
        json_escape(c.data(), c.size()) + "\",\"reason\":\"" +
        json_escape(r.data(), r.size()) + "\"}}");
}

static void handle_tpu_oaci_keys(int cfd, ServeRuntime *rt) {
    std::lock_guard<std::mutex> lk(rt->oaci_mu);
    if (!rt->oaci.initialized) {
        send_http_json(cfd, 503, "Service Unavailable", "{\"error\":\"OACI confidential inference not initialized\"}");
        return;
    }
    uint16_t suite_id = rt->oaci.default_suite_id ? rt->oaci.default_suite_id : 0x0201u;
    const uint8_t *act_pk = (suite_id == 0x0301u) ? rt->oaci.kem_ortho_pub
                          : ((suite_id == 0x0202u) ? rt->oaci.kem1024_pub : rt->oaci.kem_pub);
    size_t act_pk_len = (suite_id == 0x0301u) ? sizeof(rt->oaci.kem_ortho_pub)
                      : ((suite_id == 0x0202u) ? sizeof(rt->oaci.kem1024_pub) : sizeof(rt->oaci.kem_pub));
    std::vector<char> kem_b64(12288, 0), ortho_b64(12288, 0), bsig_b64(6144, 0);
    char kem768_b64[1800] = {0}, kem1024_b64[2400] = {0}, hw_b64[128] = {0}, sh_b64[64] = {0}, sig_b64[128] = {0};
    char ep_hex[65], rel_hex[65], mmr_hex[65], lora_hex[65];

    psionic_b64_encode_buf(act_pk, act_pk_len, kem_b64.data(), kem_b64.size());
    psionic_b64_encode_buf(rt->oaci.kem_ortho_pub, sizeof(rt->oaci.kem_ortho_pub), ortho_b64.data(), ortho_b64.size());
    psionic_b64_encode_buf(rt->oaci.kem1024_pub, sizeof(rt->oaci.kem1024_pub), kem1024_b64, sizeof(kem1024_b64));
    psionic_b64_encode_buf(rt->oaci.kem_pub, sizeof(rt->oaci.kem_pub), kem768_b64, sizeof(kem768_b64));
    psionic_b64_encode_buf(rt->oaci.hw_psk_pk, sizeof(rt->oaci.hw_psk_pk), hw_b64, sizeof(hw_b64));
    psionic_b64_encode_buf(rt->oaci.shrincs_pk, sizeof(rt->oaci.shrincs_pk), sh_b64, sizeof(sh_b64));
    psionic_b64_encode_buf(rt->oaci.sig_pk, sizeof(rt->oaci.sig_pk), sig_b64, sizeof(sig_b64));
    if (rt->oaci.binding_sig_len > 0) {
        psionic_b64_encode_buf(rt->oaci.binding_sig, rt->oaci.binding_sig_len, bsig_b64.data(), bsig_b64.size());
    }
    psionic_hex_encode_bytes(rt->oaci.endpoint_id_pk, 32u, ep_hex);
    psionic_hex_encode_bytes(rt->oaci.release_event_id, 32u, rel_hex);
    psionic_hex_encode_bytes(rt->oaci.cfg.loaded_model_merkle_root.e, 32u, mmr_hex);
    psionic_hex_encode_bytes(rt->oaci.cfg.loaded_lora_sha256.e, 32u, lora_hex);
    coax_string tn = oaci_tier_name(rt->oaci.cfg.local_at_level);

    std::string j = "{\"v\":\"openagents.oaci.v1\",\"suite_id\":" + std::to_string((unsigned)suite_id) +
        ",\"at_level\":\"" + std::string(tn.data, (size_t)tn.count) + "\"" +
        ",\"oa3e_kem_pk_b64\":\"" + kem_b64.data() + "\"" +
        ",\"oa3e_kem768_pk_b64\":\"" + kem768_b64 + "\"" +
        ",\"oa3e_kem1024_pk_b64\":\"" + kem1024_b64 + "\"" +
        ",\"oa3e_ortho_pk_b64\":\"" + ortho_b64.data() + "\"" +
        ",\"hw_psk_pk_b64\":\"" + hw_b64 + "\"" +
        ",\"endpoint_id_pk\":\"" + ep_hex + "\"" +
        ",\"release_event_id\":\"" + rel_hex + "\"" +
        ",\"model_merkle_root\":\"" + mmr_hex + "\"" +
        ",\"manifest_root\":null,\"lora_sha256\":" +
        (rt->oaci.cfg.has_loaded_lora ? ("\"" + std::string(lora_hex) + "\"") : "null") +
        ",\"lora_manifest_root\":null" +
        ",\"receipt_verifier_keys\":{\"shrincs_pk_b64\":\"" + sh_b64 + "\",\"p256_pk_b64\":\"" + sig_b64 + "\"}" +
        ",\"receipt_sig_pk_b64\":\"" + sig_b64 + "\"" +
        ",\"binding_sig_alg\":2,\"binding_signature_b64\":\"" + bsig_b64.data() + "\"}";
    send_http_json(cfd, 200, "OK", j);
}

static void handle_tpu_oaci_infer(int cfd, ServeRuntime *rt, const std::string &raw_hdrs,
                                  const std::string &body, bool force_completions, uint64_t rseq) {
    if (!rt->oaci.initialized) {
        send_tpu_oaci_refusal(cfd, 503, "posture_insufficient", "OACI endpoint not initialized");
        return;
    }
    std::string aad_obj;
    if (!json_find_top_field(body, "routing_aad", aad_obj) || aad_obj.empty() || aad_obj[0] != '{') {
        send_tpu_oaci_refusal(cfd, 400, "bad_envelope", "missing routing_aad object");
        return;
    }
    std::vector<uint8_t> aad_bytes;
    std::string aad_jcs_v, aad_raw_v;
    if (json_find_top_field(body, "routing_aad_jcs", aad_jcs_v)) {
        std::string s = unquote_json_str(aad_jcs_v);
        aad_bytes.assign(s.begin(), s.end());
    } else if (json_find_top_field(body, "routing_aad_raw_b64", aad_raw_v)) {
        std::string b64 = unquote_json_str(aad_raw_v);
        aad_bytes.resize(b64.size() + 4u);
        size_t dl = 0;
        if (psionic_b64_decode_buf(b64.data(), b64.size(), aad_bytes.data(), aad_bytes.size(), &dl) != 0) {
            send_tpu_oaci_refusal(cfd, 400, "bad_envelope", "invalid routing_aad_raw_b64");
            return;
        }
        aad_bytes.resize(dl);
    } else {
        aad_bytes.assign(aad_obj.begin(), aad_obj.end());
    }

    bool is_layout_a = false;
    std::string env_v;
    if (json_find_top_field(body, "oa3e_envelope_b64", env_v) && env_v != "null") {
        is_layout_a = true;
    } else if (!json_find_top_field(body, "oa3e_box_b64", env_v) || env_v == "null") {
        send_tpu_oaci_refusal(cfd, 400, "bad_envelope", "missing oa3e_envelope_b64 / oa3e_box_b64");
        return;
    }
    std::string box_b64 = unquote_json_str(env_v);
    if (box_b64.empty()) {
        send_tpu_oaci_refusal(cfd, 400, "bad_envelope", "empty envelope");
        return;
    }
    if (box_b64.size() > 2u * 1024u * 1024u) {
        send_tpu_oaci_refusal(cfd, 400, "bound_exceeded", "envelope exceeds max limit");
        return;
    }
    std::vector<uint8_t> box_bytes(box_b64.size() + 4u, 0);
    size_t box_len = 0;
    if (psionic_b64_decode_buf(box_b64.data(), box_b64.size(), box_bytes.data(), box_bytes.size(), &box_len) != 0) {
        send_tpu_oaci_refusal(cfd, 400, "bad_envelope", "invalid base64 envelope");
        return;
    }
    box_bytes.resize(box_len);

    std::string accept_hdr;
    bool accept_sse = tpu_extract_http_header(raw_hdrs, "Accept", accept_hdr) &&
                      (accept_hdr.find("text/event-stream") != std::string::npos);
    bool use_sse = accept_sse || is_layout_a;

    coax_t_OaciRoutingMeta meta{};
    std::string v;
    if (json_find_top_field(aad_obj, "v", v) && unquote_json_str(v) == "openagents.oaci.v1") meta.version_ok = 1;
    if (json_find_top_field(aad_obj, "request_id", v)) {
        std::string rid = unquote_json_str(v);
        if (!rid.empty() && rid.size() <= 64u) {
            meta.request_id_len = (int64_t)rid.size();
            memcpy(meta.request_id.e, rid.data(), rid.size());
        }
    }
    if (json_find_top_field(aad_obj, "min_tier", v)) {
        std::string mt = unquote_json_str(v);
        coax_string cs = { mt.data(), (int64_t)mt.size() };
        meta.min_tier = oaci_parse_tier(cs);
    }
    bool mmr_ok = false, lora_ok = true, aad_hex_ok = true;
    if (json_find_top_field(aad_obj, "model_merkle_root", v)) {
        std::string mh = unquote_json_str(v);
        if (psionic_hex_decode_exact(mh.c_str(), meta.model_merkle_root.e, 32u) == 0) mmr_ok = true;
    }
    if (json_find_top_field(aad_obj, "lora_sha256", v) && v != "null") {
        std::string lh = unquote_json_str(v);
        if (!lh.empty()) {
            meta.has_lora = 1;
            if (psionic_hex_decode_exact(lh.c_str(), meta.lora_sha256.e, 32u) != 0) lora_ok = false;
        }
    }
    if (json_find_top_field(aad_obj, "max_tokens", v)) meta.max_tokens = strtoll(v.c_str(), nullptr, 10);
    if (json_find_top_field(aad_obj, "prompt_token_bound", v)) meta.prompt_token_bound = strtoll(v.c_str(), nullptr, 10);
    std::string tr_obj;
    if (json_find_top_field(aad_obj, "traits", tr_obj) && !tr_obj.empty() && tr_obj[0] == '{') {
        if (json_find_top_field(tr_obj, "tools", v)) meta.trait_tools = (v == "true") ? 1 : 0;
        if (json_find_top_field(tr_obj, "vision", v)) meta.trait_vision = (v == "true") ? 1 : 0;
        if (json_find_top_field(tr_obj, "reasoning", v)) meta.trait_reasoning = (v == "true") ? 1 : 0;
    }
    meta.cache_policy = json_find_top_field(aad_obj, "cache_policy", v) ? tpu_oaci_parse_cache_policy(unquote_json_str(v)) : 1;
    meta.isolation = json_find_top_field(aad_obj, "isolation", v) ? tpu_oaci_parse_isolation(unquote_json_str(v)) : 0;
    meta.pad_bucket_bytes = json_find_top_field(aad_obj, "pad_bucket_bytes", v) ? strtoll(v.c_str(), nullptr, 10) : 256;
    meta.zdr_required = json_find_top_field(aad_obj, "zdr_required", v) ? ((v == "false") ? 0 : 1) : 1;
    if (json_find_top_field(aad_obj, "issued_at_ms", v)) meta.issued_at_ms = strtoll(v.c_str(), nullptr, 10);
    if (json_find_top_field(aad_obj, "expires_at_ms", v)) meta.expires_at_ms = strtoll(v.c_str(), nullptr, 10);
    std::string cp_obj;
    if (json_find_top_field(aad_obj, "crypto_policy", cp_obj) && !cp_obj.empty() && cp_obj[0] == '{') {
        if (json_find_top_field(cp_obj, "require_orthogonal_pq", v)) meta.crypto_policy.require_orthogonal_pq = (v == "true") ? 1 : 0;
        if (json_find_top_field(cp_obj, "banned_family_mask", v)) meta.crypto_policy.banned_family_mask = (uint32_t)strtoull(v.c_str(), nullptr, 10);
        if (json_find_top_field(cp_obj, "require_pq_receipt", v)) meta.crypto_policy.require_pq_receipt = (v == "true") ? 1 : 0;
    }
    if (json_find_top_field(body, "routing_aad_sha256", v) && v != "null") {
        std::string dh = unquote_json_str(v);
        if (psionic_hex_decode_exact(dh.c_str(), meta.declared_aad_sha256.e, 32u) != 0) aad_hex_ok = false;
    } else {
        tpu_oaci_sha256_raw(aad_bytes.data(), aad_bytes.size(), meta.declared_aad_sha256.e);
    }
    meta.schema_ok = (mmr_ok && lora_ok && aad_hex_ok) ? 1 : 0;

    struct timespec ts_wall{};
    clock_gettime(CLOCK_REALTIME, &ts_wall);
    int64_t req_now_ms = (int64_t)ts_wall.tv_sec * 1000LL + (int64_t)(ts_wall.tv_nsec / 1000000L);

    coax_t_OaciAdmitResult admit{};
    {
        std::lock_guard<std::mutex> lk(rt->oaci_mu);
        coax_v_t_OaciReplayCache c_rc = { &rt->oaci.replay, 1 };
        coax_rv_u8 c_box = { box_bytes.data(), (int64_t)box_bytes.size() };
        coax_rv_u8 c_aad = { aad_bytes.data(), (int64_t)aad_bytes.size() };
        admit = oaci_admit_pre_decrypt(rt->oaci.cfg, meta, c_rc, req_now_ms, c_box, c_aad);
    }
    if (admit.status != 0) {
        coax_string cn = oaci_status_code_name(admit.status);
        std::string cname(cn.data, (size_t)cn.count);
        send_tpu_oaci_refusal(cfd, (int)admit.http_status, cname.c_str(), cname.c_str());
        return;
    }

    size_t plain_cap = std::max<size_t>(box_bytes.size(), 4096u);
    std::vector<uint8_t> plain_arena(plain_cap + 1u, 0);
    coax_t_OaciSessionKeys sess_keys{};
    coax_v_u8 c_pl = { plain_arena.data(), (int64_t)plain_cap };
    coax_v_t_OaciSessionKeys c_sk = { &sess_keys, 1 };
    uint16_t box_suite = admit.suite_id;
    bool has_hw = (admit.flags & 0x0004u) != 0;
    int64_t plain_len = -1;
    {
        std::lock_guard<std::mutex> lk(rt->oaci_mu);
        coax_rv_u8 c_hw_sk = { has_hw ? rt->oaci.hw_psk_sk : nullptr, has_hw ? 32 : 0 };
        coax_rv_u8 c_oob = { nullptr, 0 };
        coax_rv_u8 c_aad = { aad_bytes.data(), (int64_t)aad_bytes.size() };
        coax_rv_u8 c_box = { box_bytes.data(), (int64_t)box_bytes.size() };
        if (is_layout_a) {
            const uint8_t *rx_sk = (box_suite == 0x0301u) ? rt->oaci.kem_ortho_sk
                                 : ((box_suite == 0x0202u) ? rt->oaci.kem1024_dk : rt->oaci.kem_dk);
            int64_t rx_len = (box_suite == 0x0301u) ? 128 : ((box_suite == 0x0202u) ? 3200 : 2432);
            coax_rv_u8 c_rx = { rx_sk, rx_len };
            coax_v_u8 c_aad_m = { aad_bytes.data(), (int64_t)aad_bytes.size() };
            coax_v_u8 c_env_m = { box_bytes.data(), (int64_t)box_bytes.size() };
            plain_len = oaci_open_envelope(c_rx, c_hw_sk, c_oob, c_aad_m, c_env_m, c_pl, c_sk);
        } else if (box_suite == 0x0301u) {
            coax_rv_u8 c_osk = { rt->oaci.kem_ortho_sk, 128 };
            plain_len = oaci_open_request_ortho_xmh(c_osk, c_hw_sk, c_oob, c_aad, c_box, c_pl, c_sk);
        } else if (box_suite == 0x0202u) {
            coax_rv_u8 c_dk10 = { rt->oaci.kem1024_dk, 3200 };
            plain_len = oaci_open_request_1024(c_dk10, c_hw_sk, c_oob, c_aad, c_box, c_pl, c_sk);
        } else {
            coax_rv_u8 c_dk = { rt->oaci.kem_dk, 2432 };
            plain_len = oaci_open_request_tier1(c_dk, c_aad, c_box, c_pl, c_sk);
        }
    }
    if (plain_len < 0 || !sess_keys.ok) {
        psionic_secure_zero(plain_arena.data(), plain_arena.size());
        psionic_secure_zero(&sess_keys, sizeof(sess_keys));
        send_tpu_oaci_refusal(cfd, 400, "seal_unopenable", "seal_unopenable");
        return;
    }

    std::string pbody((const char *)plain_arena.data(), (size_t)plain_len);
    coax_t_OaciInnerBind inner{};
    std::string bind_obj;
    bool bind_ok = false;
    if (json_find_top_field(pbody, "_oaci_bind", bind_obj) && !bind_obj.empty() && bind_obj[0] == '{') {
        bind_ok = true;
        if (json_find_top_field(bind_obj, "request_id", v)) {
            std::string bid = unquote_json_str(v);
            if (!bid.empty() && bid.size() <= 64u) {
                inner.request_id_len = (int64_t)bid.size();
                memcpy(inner.request_id.e, bid.data(), bid.size());
            } else bind_ok = false;
        } else bind_ok = false;
        if (json_find_top_field(bind_obj, "model_merkle_root", v)) {
            std::string bm = unquote_json_str(v);
            if (psionic_hex_decode_exact(bm.c_str(), inner.model_merkle_root.e, 32u) != 0) bind_ok = false;
        } else bind_ok = false;
        if (json_find_top_field(bind_obj, "lora_sha256", v) && v != "null") {
            std::string bl = unquote_json_str(v);
            if (!bl.empty()) {
                inner.has_lora = 1;
                if (psionic_hex_decode_exact(bl.c_str(), inner.lora_sha256.e, 32u) != 0) bind_ok = false;
            }
        }
        inner.bind_max_tokens = json_find_top_field(bind_obj, "max_tokens", v) ? strtoll(v.c_str(), nullptr, 10) : -1;
        inner.bind_cache_policy = json_find_top_field(bind_obj, "cache_policy", v) ? tpu_oaci_parse_cache_policy(unquote_json_str(v)) : 1;
    }

    inner.body_max_tokens = meta.max_tokens;
    if (json_find_top_field(pbody, "max_tokens", v)) inner.body_max_tokens = strtoll(v.c_str(), nullptr, 10);
    else if (json_find_top_field(pbody, "max_completion_tokens", v)) inner.body_max_tokens = strtoll(v.c_str(), nullptr, 10);

    std::string tools_json;
    if (json_find_top_field(pbody, "tools", tools_json) && tools_json.size() > 2 && tools_json[0] == '[') {
        inner.inner_has_tools = 1;
    } else {
        tools_json.clear();
    }
    if (json_find_top_field(pbody, "has_vision", v) && v == "true") inner.inner_has_vision = 1;

    double req_temp = json_find_top_field(pbody, "temperature", v) ? strtod(v.c_str(), nullptr) : 0.0;
    double req_top_p = json_find_top_field(pbody, "top_p", v) ? strtod(v.c_str(), nullptr) : 1.0;
    int req_top_k = json_find_top_field(pbody, "top_k", v) ? atoi(v.c_str()) : 0;

    std::vector<int32_t> prompt_ids;
    bool is_comp = force_completions;
    int eff_code = QWEN4_EFFORT_LOW;
    bool tok_ok = false;
    std::string msgs_json, raw_prompt_v;
    if (!force_completions && json_find_top_field(pbody, "messages", msgs_json) && !msgs_json.empty()) {
        Qwen4ChatOptions copts = qwen4_chat_options_default();
        std::string effort_str;
        if (json_find_top_field(pbody, "enable_thinking", v)) {
            copts.enable_thinking = (v == "true") ? QWEN4_TRI_TRUE : ((v == "false") ? QWEN4_TRI_FALSE : QWEN4_TRI_NONE);
        } else {
            copts.enable_thinking = QWEN4_TRI_FALSE;
        }
        if (json_find_top_field(pbody, "reasoning_effort", v)) {
            effort_str = unquote_json_str(v);
            copts.reasoning_effort = effort_str.c_str();
        }
        int32_t *ids_raw = nullptr;
        size_t ids_len = 0;
        char terr[256] = {0};
        if (qwen4_encode_chat_tokens(&rt->eng->tok, msgs_json.data(), msgs_json.size(),
                tools_json.empty() ? nullptr : tools_json.data(), tools_json.size(),
                &copts, &ids_raw, nullptr, &ids_len, &eff_code, terr, sizeof(terr)) == QWEN4_OK && ids_raw && ids_len > 0) {
            prompt_ids.assign(ids_raw, ids_raw + ids_len);
            psionic_secure_zero(ids_raw, ids_len * sizeof(int32_t));
            free(ids_raw);
            tok_ok = true;
        } else if (ids_raw) {
            free(ids_raw);
        }
    } else if (json_find_top_field(pbody, "prompt", raw_prompt_v)) {
        is_comp = true;
        std::string pstr = unquote_json_str(raw_prompt_v);
        int32_t *ids_raw = nullptr;
        size_t ids_len = 0;
        if (pstr.empty()) {
            prompt_ids.push_back(QWEN4_TOK_ENDOFTEXT);
            tok_ok = true;
        } else if (qwen4_tokenize_segment_alloc(&rt->eng->tok, pstr.data(), pstr.size(), 1, &ids_raw, &ids_len) == QWEN4_OK && ids_raw && ids_len > 0) {
            prompt_ids.assign(ids_raw, ids_raw + ids_len);
            psionic_secure_zero(ids_raw, ids_len * sizeof(int32_t));
            free(ids_raw);
            tok_ok = true;
        } else if (ids_raw) {
            free(ids_raw);
        }
        if (!pstr.empty()) psionic_secure_zero(&pstr[0], pstr.size());
    }
    if (!msgs_json.empty()) psionic_secure_zero(&msgs_json[0], msgs_json.size());
    if (!pbody.empty()) psionic_secure_zero(&pbody[0], pbody.size());
    psionic_secure_zero(plain_arena.data(), plain_arena.size());

    inner.parse_ok = (bind_ok && tok_ok && (int)prompt_ids.size() < (int)rt->eng->cfg.max_ctx - 2) ? 1 : 0;
    inner.actual_prompt_tokens = tok_ok ? (int64_t)prompt_ids.size() : 0;

    coax_t_OaciPostResult post = oaci_admit_post_decrypt(meta, inner);
    if (post.status != 0) {
        if (!prompt_ids.empty()) psionic_secure_zero(prompt_ids.data(), prompt_ids.size() * sizeof(int32_t));
        psionic_secure_zero(&sess_keys, sizeof(sess_keys));
        send_tpu_oaci_refusal(cfd, 400, "content_unsupported", "content_unsupported");
        return;
    }

    int gen_cap = (int)post.generation_cap;
    int max_lim = std::min<int>(4096, (int)rt->eng->cfg.max_ctx - (int)prompt_ids.size() - 1);
    if (gen_cap > max_lim) gen_cap = max_lim;
    if (gen_cap < 1) gen_cap = 1;

    auto req = std::make_shared<InferRequest>();
    req->req_id = std::string((const char *)meta.request_id.e, (size_t)meta.request_id_len);
    struct Q4TpuAbortGuard {
        PsionicAbortRegistry *reg;
        int tok;
        Q4TpuAbortGuard(PsionicAbortRegistry *r, const char *rid, const char *crid)
            : reg(r), tok(psionic_abort_reg_enter(r, rid, crid, nullptr)) {}
        ~Q4TpuAbortGuard() { psionic_abort_reg_leave(reg, tok); }
    } oaci_abort_guard(&rt->abort_reg, req->req_id.c_str(), req->req_id.c_str());
    req->prompt_ids = prompt_ids;
    req->cache_salt = "oaci-zdr-" + std::to_string(rseq) + "-" + req->req_id;
    req->max_tokens = gen_cap;
    req->think_budget = 0;
    req->temperature = req_temp;
    req->top_p = req_top_p;
    req->top_k = req_top_k;
    req->parse_mode = qwen4_parse_mode_for_effort(eff_code) | (tools_json.empty() ? QWEN4_PARSE_NO_TOOLS : 0);
    req->tools_json = tools_json;
    req->collect_ir7 = true;
    req->submit_sec = now_sec();
    req->rng ^= rseq * 0xbf58476d1ce4e5b9ULL;

    rt->enqueue(req);

    std::vector<int32_t> gen_toks;
    while (true) {
        bool done = false;
        {
            std::unique_lock<std::mutex> lk(req->mu);
            req->cv.wait_for(lk, std::chrono::milliseconds(15), [&]() { return !req->out_tokens.empty() || req->finished; });
            if (!req->finished && psionic_abort_tls_should_abort()) {
                req->cancelled = true;
                done = true;
                break;
            }
            while (!req->out_tokens.empty()) {
                int32_t tid = req->out_tokens.front();
                req->out_tokens.pop_front();
                if (!qwen4_tokenizer_is_stop(&rt->eng->tok, tid)) gen_toks.push_back(tid);
            }
            done = req->finished;
        }
        if (done) break;
    }

    int finish_code = req->failed ? 3 : ((req->finish_reason == "length") ? 1 : 0);
    const char *fin_str = (finish_code == 1) ? "length" : ((finish_code == 3) ? "error" : "stop");

    std::string decoded_text;
    if (!req->failed && !gen_toks.empty()) {
        Qwen4Utf8Decoder udec{};
        qwen4_utf8_decoder_init(&udec);
        for (int32_t tid : gen_toks) {
            char piece[256];
            size_t pl = 0;
            if (qwen4_tokenizer_decode_step(&rt->eng->tok, &udec, tid, is_comp ? 0 : 1, piece, sizeof(piece), &pl) == QWEN4_OK && pl > 0) {
                decoded_text.append(piece, pl);
            }
        }
        char tail[64];
        size_t tl = 0;
        if (qwen4_tokenizer_decode_flush(&udec, tail, sizeof(tail), &tl) == QWEN4_OK && tl > 0) {
            decoded_text.append(tail, tl);
        }
    }

    char up_buf[256];
    snprintf(up_buf, sizeof(up_buf), "{\"finish_reason\":\"%s\",\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"cached_tokens\":0}",
             fin_str, prompt_ids.size(), gen_toks.size());
    std::string usage_plain(up_buf);

    int bucket = (int)admit.effective_pad_bucket;
    if (bucket != 256 && bucket != 1024) bucket = 256;

    clock_gettime(CLOCK_REALTIME, &ts_wall);
    uint64_t issued_ms = (uint64_t)ts_wall.tv_sec * 1000ULL + (uint64_t)(ts_wall.tv_nsec / 1000000L);

    coax_t_OaciBlindUsage bu{};
    bu.request_id_len = meta.request_id_len;
    memcpy(bu.request_id.e, meta.request_id.e, (size_t)meta.request_id_len);
    memcpy(bu.routing_aad_sha256.e, meta.declared_aad_sha256.e, 32u);
    {
        std::lock_guard<std::mutex> lk(rt->oaci_mu);
        bu.at_level = rt->oaci.cfg.local_at_level;
        memcpy(bu.model_merkle_root.e, rt->oaci.cfg.loaded_model_merkle_root.e, 32u);
        bu.has_lora = rt->oaci.cfg.has_loaded_lora;
        memcpy(bu.lora_sha256.e, rt->oaci.cfg.loaded_lora_sha256.e, 32u);
    }
    bu.prompt_tokens = (uint64_t)prompt_ids.size();
    bu.completion_tokens = (uint64_t)gen_toks.size();
    bu.cached_tokens = 0;
    bu.finish_reason = (int64_t)finish_code;
    bu.issued_at_ms = issued_ms;

    {
        std::lock_guard<std::mutex> lk(req->mu);
        if (req->ir7_ok && req->ir7_count > 0 && req->ir7_recs.size() >= (size_t)req->ir7_count * 768u) {
            coax_v_u8 c_jctx = { bu.routing_aad_sha256.e, 32 };
            coax_v_u8 c_recs = { req->ir7_recs.data(), (int64_t)req->ir7_count * 768 };
            coax_v_u8 c_root = { bu.logit_commit_sha256.e, 32 };
            if (pqp_top128_cpu_commit((int64_t)req->ir7_count, (uint32_t)prompt_ids.size(), c_jctx, c_recs, c_root)) {
                bu.has_logit_commit = 1;
            }
        }
        if (!req->ir7_recs.empty()) psionic_secure_zero(req->ir7_recs.data(), req->ir7_recs.size());
        req->ir7_recs.clear();
        if (!req->prompt_ids.empty()) psionic_secure_zero(req->prompt_ids.data(), req->prompt_ids.size() * sizeof(int32_t));
    }
    if (!prompt_ids.empty()) psionic_secure_zero(prompt_ids.data(), prompt_ids.size() * sizeof(int32_t));
    if (!gen_toks.empty()) psionic_secure_zero(gen_toks.data(), gen_toks.size() * sizeof(int32_t));

    coax_rv_u8 c_kr = { sess_keys.k_resp.e, 32 };
    coax_rv_u8 c_np = { sess_keys.n_resp_prefix.e, 16 };
    coax_rv_u8 c_id = { meta.request_id.e, meta.request_id_len };

    if (use_sse) {
        std::vector<uint8_t> all_raw_frames;
        std::string sse_out;
        uint8_t frame_buf[24 + 4096 + 16];
        uint8_t frame_usage[24 + 4096 + 16];
        char fb64[6000];
        bool seal_ok = true;
        uint64_t k_idx = 0;
        size_t text_off = 0;
        do {
            size_t rem = (decoded_text.size() > text_off) ? (decoded_text.size() - text_off) : 0u;
            size_t clen = tpu_utf8_safe_chunk_len(decoded_text.data() + text_off, rem, 3800u);
            const uint8_t *pptr = (clen > 0) ? (const uint8_t *)(decoded_text.data() + text_off) : (const uint8_t *)"";
            coax_rv_u8 c_pc = { pptr, (int64_t)clen };
            coax_v_u8 c_fc = { frame_buf, (int64_t)sizeof(frame_buf) };
            int64_t fl = oaci_seal_resp_chunk(c_kr, c_np, c_id, k_idx, 0, (int64_t)bucket, c_pc, c_fc);
            if (fl <= 0) { seal_ok = false; break; }
            all_raw_frames.insert(all_raw_frames.end(), frame_buf, frame_buf + fl);
            psionic_b64_encode_buf(frame_buf, (size_t)fl, fb64, sizeof(fb64));
            sse_out += "data: {\"type\":\"chunk\",\"k\":" + std::to_string(k_idx) +
                       ",\"is_final\":false,\"frame_b64\":\"" + fb64 + "\"}\n\n";
            k_idx++;
            text_off += clen;
        } while (text_off < decoded_text.size());

        coax_rv_u8 c_pu = { (const uint8_t *)usage_plain.data(), (int64_t)usage_plain.size() };
        coax_v_u8 c_fu = { frame_usage, (int64_t)sizeof(frame_usage) };
        int64_t fu_len = seal_ok ? oaci_seal_resp_chunk(c_kr, c_np, c_id, k_idx, 1, (int64_t)bucket, c_pu, c_fu) : -1;
        if (fu_len <= 0) seal_ok = false;
        if (seal_ok) {
            psionic_b64_encode_buf(frame_usage, (size_t)fu_len, fb64, sizeof(fb64));
            sse_out += "data: {\"type\":\"encrypted_usage\",\"k\":" + std::to_string(k_idx) +
                       ",\"is_final\":true,\"frame_b64\":\"" + fb64 + "\"}\n\n";
        }
        bu.chunk_count = k_idx;
        if (seal_ok) {
            tpu_oaci_sha256_raw(all_raw_frames.data(), all_raw_frames.size(), bu.frames_sha256.e);
            tpu_oaci_sha256_raw(frame_usage, (size_t)fu_len, bu.sealed_usage_sha256.e);
        }

        std::vector<uint8_t> sh_sig(4321, 0);
        int64_t sh_sig_len = 0;
        uint8_t p256_sig[64] = {0};
        int used_sig_alg = 2;
        bool sig_ok = false;
        if (seal_ok) {
            std::lock_guard<std::mutex> lk(rt->oaci_mu);
            coax_v_t_SlhDsaWork c_ws = { &rt->oaci.slh_ws, 1 };
            coax_v_t_ShrincsState c_st = { &rt->oaci.shrincs_st, 1 };
            coax_rv_u8 c_sh_sk = { rt->oaci.shrincs_sk, 80 };
            coax_v_u8 c_sh_out = { sh_sig.data(), (int64_t)sh_sig.size() };
            sh_sig_len = oaci_sign_blind_usage_shrincs(bu, c_ws, c_st, c_sh_sk, c_sh_out);
            if (sh_sig_len > 0) {
                sig_ok = true;
            } else {
                coax_rv_u8 c_p256_sk = { rt->oaci.sig_sk, 32 };
                coax_v_u8 c_p256_out = { p256_sig, 64 };
                if (oaci_sign_blind_usage(bu, c_p256_sk, c_p256_out)) { used_sig_alg = 0; sig_ok = true; }
            }
        }
        if (!decoded_text.empty()) psionic_secure_zero(&decoded_text[0], decoded_text.size());
        if (!usage_plain.empty()) psionic_secure_zero(&usage_plain[0], usage_plain.size());
        psionic_secure_zero(&sess_keys, sizeof(sess_keys));
        if (!sig_ok) {
            send_tpu_oaci_refusal(cfd, 503, "posture_insufficient", "failed sealing OACI SSE response");
            return;
        }
        char aad_hex[65], mmr_hex[65], lora_hex[65], fr_hex[65], su_hex[65], lc_hex[65];
        psionic_hex_encode_bytes(bu.routing_aad_sha256.e, 32u, aad_hex);
        psionic_hex_encode_bytes(bu.model_merkle_root.e, 32u, mmr_hex);
        psionic_hex_encode_bytes(bu.lora_sha256.e, 32u, lora_hex);
        psionic_hex_encode_bytes(bu.frames_sha256.e, 32u, fr_hex);
        psionic_hex_encode_bytes(bu.sealed_usage_sha256.e, 32u, su_hex);
        psionic_hex_encode_bytes(bu.logit_commit_sha256.e, 32u, lc_hex);
        coax_string at_s = oaci_tier_name(bu.at_level);
        if (bu.has_logit_commit) {
            sse_out += "data: {\"type\":\"ir7_commit\",\"logit_commit_sha256\":\"" + std::string(lc_hex) + "\"}\n\n";
        }
        std::vector<char> sig_b64(6144, 0);
        if (used_sig_alg == 2) psionic_b64_encode_buf(sh_sig.data(), (size_t)sh_sig_len, sig_b64.data(), sig_b64.size());
        else psionic_b64_encode_buf(p256_sig, 64u, sig_b64.data(), sig_b64.size());
        std::string rid_s((const char *)bu.request_id.e, (size_t)bu.request_id_len);
        sse_out += "data: {\"type\":\"blind_usage\",\"receipt\":{\"request_id\":\"" + json_escape(rid_s.data(), rid_s.size()) +
            "\",\"routing_aad_sha256\":\"" + aad_hex + "\",\"at_level\":\"" + std::string(at_s.data, (size_t)at_s.count) +
            "\",\"model_merkle_root\":\"" + mmr_hex + "\",\"lora_sha256\":" +
            (bu.has_lora ? ("\"" + std::string(lora_hex) + "\"") : "null") +
            ",\"prompt_tokens\":" + std::to_string(bu.prompt_tokens) +
            ",\"completion_tokens\":" + std::to_string(bu.completion_tokens) +
            ",\"cached_tokens\":0,\"finish_reason\":\"" + fin_str +
            "\",\"chunk_count\":" + std::to_string(bu.chunk_count) +
            ",\"frames_sha256\":\"" + fr_hex + "\",\"sealed_usage_sha256\":\"" + su_hex +
            "\",\"logit_commit_sha256\":" + (bu.has_logit_commit ? ("\"" + std::string(lc_hex) + "\"") : "null") +
            ",\"issued_at_ms\":" + std::to_string(bu.issued_at_ms) +
            "},\"sig_alg\":" + std::to_string(used_sig_alg) +
            ",\"signature_b64\":\"" + sig_b64.data() + "\"}\n\n";
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        send_all(cfd, sse_hdr, strlen(sse_hdr));
        send_all(cfd, sse_out.data(), sse_out.size());
        rt->prom.inc_req(req->failed ? 2 : 0);
        return;
    }

    /* Non-SSE JSON OACI response (also preserves non-null IR7 logit_commit_sha256!) */
    std::string chunk0_plain = "{\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
        json_escape(decoded_text.data(), decoded_text.size()) + "\"},\"finish_reason\":\"" + fin_str + "\"}]}";
    if (chunk0_plain.size() > 3900u) {
        std::string trunc = decoded_text.substr(0, tpu_utf8_safe_chunk_len(decoded_text.data(), decoded_text.size(), 3600u));
        chunk0_plain = "{\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
            json_escape(trunc.data(), trunc.size()) + "\"},\"finish_reason\":\"" + fin_str + "\"}]}";
    }
    uint8_t frame0[24 + 4096 + 16];
    uint8_t frame_usage[24 + 4096 + 16];
    coax_rv_u8 c_p0 = { (const uint8_t *)chunk0_plain.data(), (int64_t)chunk0_plain.size() };
    coax_v_u8 c_f0 = { frame0, (int64_t)sizeof(frame0) };
    int64_t f0_len = oaci_seal_resp_chunk(c_kr, c_np, c_id, 0, 0, (int64_t)bucket, c_p0, c_f0);
    coax_rv_u8 c_pu = { (const uint8_t *)usage_plain.data(), (int64_t)usage_plain.size() };
    coax_v_u8 c_fu = { frame_usage, (int64_t)sizeof(frame_usage) };
    int64_t fu_len = oaci_seal_resp_chunk(c_kr, c_np, c_id, 1, 1, (int64_t)bucket, c_pu, c_fu);

    bu.chunk_count = 1;
    if (f0_len > 0) tpu_oaci_sha256_raw(frame0, (size_t)f0_len, bu.frames_sha256.e);
    if (fu_len > 0) tpu_oaci_sha256_raw(frame_usage, (size_t)fu_len, bu.sealed_usage_sha256.e);

    uint8_t sig64[64] = {0};
    bool sig_ok = false;
    {
        std::lock_guard<std::mutex> lk(rt->oaci_mu);
        coax_rv_u8 c_sig_sk = { rt->oaci.sig_sk, 32 };
        coax_v_u8 c_sig_out = { sig64, 64 };
        sig_ok = (f0_len > 0 && fu_len > 0 && oaci_sign_blind_usage(bu, c_sig_sk, c_sig_out));
    }
    if (!decoded_text.empty()) psionic_secure_zero(&decoded_text[0], decoded_text.size());
    if (!chunk0_plain.empty()) psionic_secure_zero(&chunk0_plain[0], chunk0_plain.size());
    if (!usage_plain.empty()) psionic_secure_zero(&usage_plain[0], usage_plain.size());
    psionic_secure_zero(&sess_keys, sizeof(sess_keys));
    if (!sig_ok) {
        send_tpu_oaci_refusal(cfd, 503, "posture_insufficient", "failed sealing OACI response");
        return;
    }

    char f0_b64[6000], fu_b64[6000], sig_b64[128];
    char aad_hex[65], mmr_hex[65], lora_hex[65], fr_hex[65], su_hex[65], lc_hex[65];
    psionic_b64_encode_buf(frame0, (size_t)f0_len, f0_b64, sizeof(f0_b64));
    psionic_b64_encode_buf(frame_usage, (size_t)fu_len, fu_b64, sizeof(fu_b64));
    psionic_b64_encode_buf(sig64, 64u, sig_b64, sizeof(sig_b64));
    psionic_hex_encode_bytes(bu.routing_aad_sha256.e, 32u, aad_hex);
    psionic_hex_encode_bytes(bu.model_merkle_root.e, 32u, mmr_hex);
    psionic_hex_encode_bytes(bu.lora_sha256.e, 32u, lora_hex);
    psionic_hex_encode_bytes(bu.frames_sha256.e, 32u, fr_hex);
    psionic_hex_encode_bytes(bu.sealed_usage_sha256.e, 32u, su_hex);
    psionic_hex_encode_bytes(bu.logit_commit_sha256.e, 32u, lc_hex);
    coax_string at_s = oaci_tier_name(bu.at_level);
    std::string rid_s((const char *)bu.request_id.e, (size_t)bu.request_id_len);
    std::string lc_json = bu.has_logit_commit ? ("\"" + std::string(lc_hex) + "\"") : "null";

    std::string resp = "{\"v\":\"openagents.oaci.v1\",\"request_id\":\"" + json_escape(rid_s.data(), rid_s.size()) +
        "\",\"pad_bucket_bytes\":" + std::to_string(bucket) +
        ",\"frames_b64\":[\"" + f0_b64 + "\"],\"encrypted_usage_b64\":\"" + fu_b64 +
        "\",\"logit_commit_sha256\":" + lc_json +
        ",\"blind_usage\":{\"request_id\":\"" + json_escape(rid_s.data(), rid_s.size()) +
        "\",\"routing_aad_sha256\":\"" + aad_hex +
        "\",\"at_level\":\"" + std::string(at_s.data, (size_t)at_s.count) +
        "\",\"model_merkle_root\":\"" + mmr_hex +
        "\",\"lora_sha256\":" + (bu.has_lora ? ("\"" + std::string(lora_hex) + "\"") : "null") +
        ",\"prompt_tokens\":" + std::to_string(bu.prompt_tokens) +
        ",\"completion_tokens\":" + std::to_string(bu.completion_tokens) +
        ",\"cached_tokens\":0,\"finish_reason\":\"" + fin_str +
        "\",\"chunk_count\":1,\"frames_sha256\":\"" + fr_hex +
        "\",\"sealed_usage_sha256\":\"" + su_hex +
        "\",\"logit_commit_sha256\":" + lc_json +
        ",\"issued_at_ms\":" + std::to_string(bu.issued_at_ms) +
        "},\"blind_usage_sig_b64\":\"" + sig_b64 + "\"}";
    rt->prom.inc_req(req->failed ? 2 : 0);
    send_http_json(cfd, 200, "OK", resp);
}

static std::atomic<uint64_t> g_http_req_seq{1};

static void handle_http_client(int cfd, ServeRuntime *rt) {
    struct timeval tv{}; tv.tv_sec = 30; tv.tv_usec = 0;
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    std::string raw;
    raw.reserve(8192);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;
    while (raw.size() < 4 * 1024 * 1024) {
        ssize_t n = recv(cfd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, (size_t)n);
        if (hdr_end == std::string::npos) {
            hdr_end = raw.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                std::string hdrs = raw.substr(0, hdr_end);
                for (size_t i = 0; i < hdrs.size(); i++) hdrs[i] = (char)tolower((unsigned char)hdrs[i]);
                size_t clp = hdrs.find("content-length:");
                if (clp != std::string::npos) content_len = (size_t)strtoull(hdrs.c_str() + clp + 15, nullptr, 10);
            }
        }
        if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4 + content_len) break;
    }
    if (hdr_end == std::string::npos) { ::close(cfd); return; }

    size_t sp1 = raw.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? raw.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) { ::close(cfd); return; }
    std::string method = raw.substr(0, sp1);
    std::string path = raw.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path = path.substr(0, qpos);
    std::string raw_hdrs = raw.substr(0, hdr_end);
    std::string body = (raw.size() > hdr_end + 4) ? raw.substr(hdr_end + 4, content_len) : "";

    if (method == "OPTIONS") {
        const char *opt_resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization, X-Psionic-Cache-Salt, X-Psionic-Wire\r\n"
            "Access-Control-Expose-Headers: X-Psionic-Wire\r\n"
            "Connection: close\r\n\r\n";
        send_all(cfd, opt_resp, strlen(opt_resp));
        ::close(cfd);
        return;
    }

    if (method == "GET" && path == "/metrics") {
        if (!tpu_is_metrics_authorized(cfd, raw_hdrs, rt->eng->cli.metrics_token)) {
            rt->prom.inc_req(1);
            send_http_json(cfd, 403, "Forbidden", "{\"error\":\"metrics endpoint restricted to loopback or authenticated scraper\"}");
            ::close(cfd);
            return;
        }
        std::string prom_body = rt->prom.format_prometheus(
            rt->eng->cli.served_model_name, "tpu",
            rt->active_slot_count.load(std::memory_order_relaxed),
            (int)rt->eng->cfg.max_slots,
            rt->queued_req_count.load(std::memory_order_relaxed));
        char rhdr[512];
        int hl = snprintf(rhdr, sizeof(rhdr),
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n"
            "Cache-Control: no-store\r\n"
            "Content-Length: %zu\r\n"
            "Connection: close\r\n\r\n", prom_body.size());
        if (hl > 0) send_all(cfd, rhdr, (size_t)hl);
        if (!prom_body.empty()) send_all(cfd, prom_body.data(), prom_body.size());
        ::close(cfd);
        return;
    }

    if (method == "GET" && path == "/health") {
        int64_t hu = 0, hl = 0;
        rt->eng->flush_deferred_garbage();
        (void)pt_device_memory_stats(0, &hu, &hl);
        if (hu >= 0) rt->prom.hbm_used_bytes_snap.store(hu, std::memory_order_relaxed);
        int act_sl = rt->active_slot_count.load();
        int q_reqs = rt->queued_req_count.load();
        int reg_inf = psionic_abort_reg_in_flight(&rt->abort_reg);
        int live_inf = (act_sl + q_reqs) > reg_inf ? (act_sl + q_reqs) : reg_inf;
        int draining = psionic_abort_reg_draining(&rt->abort_reg);
        PsionicResidencySnapshot rsnap;
        psionic_sample_residency_with_peak(&rt->abort_reg.peak_footprint_bytes, hu > 0 ? hu : 0, &rsnap);
        char rfields[320];
        (void)psionic_format_residency_fields_json(rfields, sizeof(rfields), live_inf, draining, &rsnap);
        char jbuf[3200];
        snprintf(jbuf, sizeof(jbuf),
            "{\"status\":\"ok\",\"engine\":\"psionic-qwen4-tpu-serve\",\"zero_python\":true,"
            "\"model\":\"%s\",\"lora\":\"%s\",\"lora_fused_pairs\":%d,\"lora_scale\":%.6f,"
            "\"lora_bank_k\":%d,\"lora_bank_rank\":%d,"
            "\"devices\":%zu,\"device_kind\":\"%s\",\"max_slots\":%d,\"max_ctx\":%d,"
            "\"weight_quant\":\"%s\",\"nvfp4_calibrated\":%s,\"nvfp4_modelopt\":%s,\"nvfp4_gptq\":%s,\"ple_fp8_scale\":%.10f,"
            "\"moe_int8\":%s,\"tp_attn\":%s,\"kv_tile\":%d,\"think_budget\":%d,"
            "\"long_prefill_chunk\":%d,\"spec_mode\":\"%s\",\"has_dflash\":%s,\"oaci_enabled\":%s,"
            "\"prefix_g1_slots\":%d,\"prefix_g1_used_bytes\":%lld,\"prefix_g2_used_bytes\":%lld,"
            "\"prefix_g1_hits\":%llu,\"prefix_g2_hits\":%llu,\"prefix_misses\":%llu,"
            "\"zdr\":%s,\"zdr_zeroings\":%llu,\"exec_vm_enabled\":%s,"
            "\"active_slots\":%d,\"queued_requests\":%d,\"ttft_p95_ms\":%.2f,"
            "\"hbm_used_gib\":%.3f,\"hbm_limit_gib\":%.3f,"
            "\"v2_interleave\":%s,\"v2_staging_slot\":%d,\"v2_active_promoted_slot\":%d,"
            "\"v2_train_steps\":%lld,\"v2_promotions\":%lld,\"v2_last_loss\":%.4f,\"v2_last_step_ms\":%.2f,\"v2_mode_flips\":%lld,"
            "\"requests_completed\":%llu,\"total_prompt_tokens\":%llu,\"total_output_tokens\":%llu,\"think_budget_hits\":%llu%s}",
            json_escape(rt->eng->cli.served_model_name.c_str(), rt->eng->cli.served_model_name.size()).c_str(),
            json_escape(rt->eng->lora.path.c_str(), rt->eng->lora.path.size()).c_str(),
            rt->eng->fused_lora_count, rt->eng->lora.scale,
            (int)rt->eng->cfg.lora_bank_k, (int)rt->eng->cfg.lora_rank,
            rt->eng->exec_devs, rt->eng->dinfo.device_kind,
            (int)rt->eng->cfg.max_slots, (int)rt->eng->cfg.max_ctx,
            rt->eng->cli.weight_quant.c_str(),
            rt->eng->nvfp4_calibrated ? "true" : "false",
            rt->eng->nvfp4_modelopt_loaded ? "true" : "false",
            (rt->eng->nvfp4_calibrated && rt->eng->nvfp4_scales.has_gptq()) ? "true" : "false",
            (double)rt->eng->ple_fp8_scale,
            rt->eng->cfg.moe_int8 ? "true" : "false",
            rt->eng->cfg.tp_attn ? "true" : "false",
            (int)rt->eng->cfg.kv_tile, rt->eng->cli.think_budget,
            rt->eng->cli.long_prefill_chunk,
            rt->eng->cli.spec_mode.c_str(),
            rt->eng->has_dflash ? "true" : "false",
            rt->oaci.initialized ? "true" : "false",
            rt->eng->g1_slots,
            (long long)rt->prom.g1_used_bytes.load(std::memory_order_relaxed),
            (long long)rt->prom.g2_used_bytes.load(std::memory_order_relaxed),
            (unsigned long long)rt->eng->prefix_pool.g1_hits,
            (unsigned long long)rt->eng->prefix_pool.g2_hits,
            (unsigned long long)rt->eng->prefix_pool.misses,
            rt->eng->cli.zdr_mode ? "true" : "false",
            (unsigned long long)rt->prom.zdr_zeroings_total.load(std::memory_order_relaxed),
            (rt->eng->cli.enable_exec_vm || !rt->eng->cli.exec_modules_dir.empty()) ? "true" : "false",
            act_sl, q_reqs, rt->ttft_p95_ms(),
            (double)hu / 1073741824.0, (double)hl / 1073741824.0,
            (rt->eng->cli.enable_v2_interleave && rt->eng->v2_ready) ? "true" : "false",
            rt->eng->v2_staging_slot, rt->eng->v2_active_promoted_slot,
            (long long)rt->prom.v2_train_steps_total.load(std::memory_order_relaxed),
            (long long)rt->prom.v2_promotions_total.load(std::memory_order_relaxed),
            (double)rt->prom.v2_last_loss_milli.load(std::memory_order_relaxed) * 1e-3,
            (double)rt->prom.v2_last_step_us.load(std::memory_order_relaxed) * 1e-3,
            (long long)rt->prom.supervisor_flips_total.load(std::memory_order_relaxed),
            (unsigned long long)rt->total_requests.load(),
            (unsigned long long)rt->total_prompt_tokens.load(),
            (unsigned long long)rt->total_output_tokens.load(),
            (unsigned long long)rt->total_think_budget_hits.load(),
            rfields);
        send_http_json(cfd, 200, "OK", jbuf);
        ::close(cfd);
        return;
    }

    if (method == "GET" && (path == "/server_info" || path == "/get_server_info" || path == "/props")) {
        int64_t hu = 0, hl = 0;
        (void)pt_device_memory_stats(0, &hu, &hl);
        int act_sl = rt->active_slot_count.load();
        int q_reqs = rt->queued_req_count.load();
        int reg_inf = psionic_abort_reg_in_flight(&rt->abort_reg);
        int live_inf = (act_sl + q_reqs) > reg_inf ? (act_sl + q_reqs) : reg_inf;
        int draining = psionic_abort_reg_draining(&rt->abort_reg);
        int kc_hit = pt_last_kernel_cache_hit() ? 1 : 0;
        double kc_ms = pt_last_compile_ms();
        PsionicResidencySnapshot rsnap;
        psionic_sample_residency_with_peak(&rt->abort_reg.peak_footprint_bytes, hu > 0 ? hu : 0, &rsnap);
        char syb_fields[1536];
        (void)psionic_format_server_info_syb_fields_json(
            syb_fields, sizeof(syb_fields), live_inf, draining, &rsnap, kc_hit, kc_ms);
        std::string esc_m = json_escape(rt->eng->cli.served_model_name.c_str(), rt->eng->cli.served_model_name.size());
        char pbuf[4096];
        snprintf(pbuf, sizeof(pbuf),
            "{\"ok\":true,\"status\":\"ok\",\"engine_build\":\"psionic-qwen4-tpu-serve\","
            "\"psionic_wire_versions\":[1,2],"
            "\"backend\":\"psionic-tpu\",\"active_backend\":\"tpu\","
            "\"model\":\"%s\",\"model_id\":\"%s\",\"model_family\":\"qwen4exp\","
            "\"max_ctx\":%d,\"max_slots\":%d,\"dflash_ready\":%s,\"zdr\":%s,"
            "\"gpu_allocated_mb\":%lld%s}",
            esc_m.c_str(), esc_m.c_str(),
            (int)rt->eng->cfg.max_ctx, (int)rt->eng->cfg.max_slots,
            rt->eng->has_dflash ? "true" : "false",
            rt->eng->cli.zdr_mode ? "true" : "false",
            (long long)(hu > 0 ? (hu / (1024LL * 1024LL)) : 0LL),
            syb_fields);
        send_http_json(cfd, 200, "OK", pbuf);
        ::close(cfd);
        return;
    }

    if (method == "POST" && path == "/v1/abort") {
        if (!psionic_peer_is_loopback(cfd)) {
            send_http_json(cfd, 403, "Forbidden",
                           "{\"error\":{\"message\":\"POST /v1/abort requires loopback client\",\"type\":\"permission_error\"}}");
            ::close(cfd);
            return;
        }
        int abort_all = 0;
        char target_id[PSIONIC_ABORT_REQ_ID_MAX];
        if (psionic_parse_abort_json(body.data(), body.size(), &abort_all, target_id, sizeof(target_id)) != 0) {
            send_http_json(cfd, 400, "Bad Request",
                           "{\"error\":{\"message\":\"invalid JSON body for /v1/abort\",\"type\":\"invalid_request_error\"}}");
            ::close(cfd);
            return;
        }
        int pre_inf = rt->active_slot_count.load() + rt->queued_req_count.load();
        int aborted = psionic_abort_reg_trigger(&rt->abort_reg, abort_all, target_id);
        if (abort_all) {
            std::lock_guard<std::mutex> lk(rt->q_mu);
            for (const auto &pr : rt->pending) {
                if (pr) {
                    std::lock_guard<std::mutex> rlk(pr->mu);
                    pr->cancelled = true;
                }
            }
            if (aborted == 0 && pre_inf > 0) aborted = pre_inf;
        } else if (target_id[0]) {
            std::lock_guard<std::mutex> lk(rt->q_mu);
            for (const auto &pr : rt->pending) {
                if (pr && pr->req_id == target_id) {
                    std::lock_guard<std::mutex> rlk(pr->mu);
                    pr->cancelled = true;
                }
            }
        }
        int post_inf = rt->active_slot_count.load() + rt->queued_req_count.load();
        int reg_inf = psionic_abort_reg_in_flight(&rt->abort_reg);
        if (reg_inf > post_inf) post_inf = reg_inf;
        int draining = psionic_abort_reg_draining(&rt->abort_reg);
        int64_t hu = 0, hl = 0;
        (void)pt_device_memory_stats(0, &hu, &hl);
        PsionicResidencySnapshot rsnap;
        psionic_sample_residency_with_peak(&rt->abort_reg.peak_footprint_bytes, hu > 0 ? hu : 0, &rsnap);
        char abuf[512];
        int an = psionic_format_abort_response_json(abuf, sizeof(abuf), aborted, post_inf, draining, &rsnap);
        send_http_json(cfd, 200, "OK", std::string(abuf, an > 0 ? (size_t)an : 0u));
        ::close(cfd);
        return;
    }

    if (method == "POST" && path == "/v1/prefix/sweep") {
        rt->sweep_requested.store(true);
        rt->q_cv.notify_one();
        send_http_json(cfd, 200, "OK", "{\"status\":\"ok\",\"sweep_scheduled\":true}");
        ::close(cfd);
        return;
    }

    if (method == "GET" && path == "/v1/v2/status") {
        int64_t hu = 0, hl = 0;
        rt->eng->flush_deferred_garbage();
        (void)pt_device_memory_stats(0, &hu, &hl);
        int64_t hf = (hl > hu) ? (hl - hu) : 0;
        char jbuf[1024];
        snprintf(jbuf, sizeof(jbuf),
            "{\"enabled\":%s,\"ready\":%s,\"staging_slot\":%d,\"active_promoted_slot\":%d,"
            "\"train_seq_len\":%d,\"train_params_per_chip\":%lld,"
            "\"train_steps\":%lld,\"skipped_nonfinite\":%lld,\"promotions\":%lld,"
            "\"last_loss\":%.4f,\"last_step_ms\":%.3f,\"mode_flips\":%lld,"
            "\"cooldown_ms\":%lld,\"hbm_safety_floor_bytes\":%lld,"
            "\"hbm_used_bytes\":%lld,\"hbm_limit_bytes\":%lld,\"hbm_free_bytes\":%lld}",
            rt->eng->cli.enable_v2_interleave ? "true" : "false",
            rt->eng->v2_ready ? "true" : "false",
            rt->eng->v2_staging_slot, rt->eng->v2_active_promoted_slot,
            rt->eng->v2_train_seq_len, (long long)rt->eng->v2_n_params,
            (long long)rt->prom.v2_train_steps_total.load(std::memory_order_relaxed),
            (long long)rt->prom.v2_train_steps_skipped_nonfinite.load(std::memory_order_relaxed),
            (long long)rt->prom.v2_promotions_total.load(std::memory_order_relaxed),
            (double)rt->prom.v2_last_loss_milli.load(std::memory_order_relaxed) * 1e-3,
            (double)rt->prom.v2_last_step_us.load(std::memory_order_relaxed) * 1e-3,
            (long long)rt->prom.supervisor_flips_total.load(std::memory_order_relaxed),
            (long long)rt->eng->v2_policy_cfg.cooldown_ms,
            (long long)rt->eng->v2_policy_cfg.hbm_safety_floor,
            (long long)hu, (long long)hl, (long long)hf);
        send_http_json(cfd, 200, "OK", jbuf);
        ::close(cfd);
        return;
    }

    if (method == "POST" && path == "/v1/v2/promote") {
        ParsedV2PromoteHttpReq preq;
        int hcode = 403;
        std::string perr;
        if (!parse_v2_promote_http_body(body, rt->eng->cli, preq, hcode, perr)) {
            rt->prom.inc_req(1);
            send_http_json(cfd, hcode, (hcode == 403 ? "Forbidden" : "Bad Request"),
                           "{\"error\":\"" + json_escape(perr.c_str(), perr.size()) + "\"}");
            ::close(cfd);
            return;
        }
        double pms = 0.0, lloss = 0.0;
        uint64_t tsteps = 0;
        int64_t now_s = (int64_t)time(nullptr);
        if (!rt->promote_v2_staging_sync(
                preq.target_slot, preq.claim, preq.ed_sig64, preq.ml_sig3309,
                preq.trusted_ed_pk32, preq.trusted_ml_pk1952, now_s, preq.name,
                pms, tsteps, lloss, hcode, perr)) {
            rt->prom.inc_req(1);
            send_http_json(cfd, hcode, (hcode == 403 ? "Forbidden" : "Bad Request"),
                           "{\"error\":\"" + json_escape(perr.c_str(), perr.size()) + "\"}");
        } else {
            char jbuf[512];
            snprintf(jbuf, sizeof(jbuf),
                "{\"status\":\"ok\",\"target_slot\":%d,\"active_promoted_slot\":%d,"
                "\"train_steps\":%llu,\"last_loss\":%.4f,\"promote_ms\":%.3f}",
                preq.target_slot, rt->eng->v2_active_promoted_slot,
                (unsigned long long)tsteps, lloss, pms);
            send_http_json(cfd, 200, "OK", jbuf);
        }
        ::close(cfd);
        return;
    }

    if (method == "GET" && path == "/v1/lora/bank") {
        std::string j = "{\"k_max\":" + std::to_string((int)rt->eng->cfg.lora_bank_k) +
                        ",\"rank\":" + std::to_string((int)rt->eng->cfg.lora_rank) + ",\"slots\":[";
        for (size_t i = 0; i < rt->eng->lora_bank_slots.size(); i++) {
            const auto &sl = rt->eng->lora_bank_slots[i];
            if (i > 0) j += ",";
            char sb[512];
            snprintf(sb, sizeof(sb),
                "{\"id\":%zu,\"active\":%s,\"name\":\"%s\",\"path\":\"%s\",\"scale\":%.6f,\"pairs\":%d,\"rank\":%d}",
                i, sl.active ? "true" : "false",
                json_escape(sl.name.c_str(), sl.name.size()).c_str(),
                json_escape(sl.path.c_str(), sl.path.size()).c_str(),
                sl.scale, sl.pairs, sl.rank);
            j += sb;
        }
        j += "]}";
        send_http_json(cfd, 200, "OK", j);
        ::close(cfd);
        return;
    }

    if (method == "POST" && path == "/v1/lora/bank") {
        std::string ival, nval, pval, sval;
        int slot_id = 1;
        std::string cname, cpath;
        double cscale = -1.0;
        if (json_find_top_field(body, "id", ival)) slot_id = atoi(ival.c_str());
        if (json_find_top_field(body, "name", nval)) cname = unquote_json_str(nval);
        if (json_find_top_field(body, "path", pval)) cpath = unquote_json_str(pval);
        if (json_find_top_field(body, "scale", sval)) cscale = strtod(sval.c_str(), nullptr);
        if (rt->eng->cli.enable_v2_interleave && rt->eng->v2_ready && slot_id == rt->eng->v2_staging_slot) {
            rt->prom.inc_req(1);
            send_http_json(cfd, 400, "Bad Request", "{\"error\":\"slot is reserved for V2 training staging (lora_staging)\"}");
            ::close(cfd);
            return;
        }
        int pairs_n = 0, rnk = 0; std::string lerr;
        double t0 = now_sec();
        if (!rt->register_lora_bank_sync(slot_id, cname, cpath, cscale, pairs_n, rnk, lerr)) {
            rt->prom.inc_req(1);
            send_http_json(cfd, 400, "Bad Request", "{\"error\":\"" + json_escape(lerr.c_str(), lerr.size()) + "\"}");
        } else {
            char jbuf[512];
            snprintf(jbuf, sizeof(jbuf),
                "{\"status\":\"ok\",\"id\":%d,\"name\":\"%s\",\"path\":\"%s\",\"pairs\":%d,\"rank\":%d,\"load_sec\":%.3f}",
                slot_id, json_escape(cname.c_str(), cname.size()).c_str(),
                json_escape(cpath.c_str(), cpath.size()).c_str(), pairs_n, rnk, now_sec() - t0);
            send_http_json(cfd, 200, "OK", jbuf);
        }
        ::close(cfd);
        return;
    }

    if (method == "GET" && path == "/v1/models") {
        char jbuf[512];
        snprintf(jbuf, sizeof(jbuf),
            "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"openagents-psionic\"}]}",
            json_escape(rt->eng->cli.served_model_name.c_str(), rt->eng->cli.served_model_name.size()).c_str(),
            (long long)time(nullptr));
        send_http_json(cfd, 200, "OK", jbuf);
        ::close(cfd);
        return;
    }

    if (method == "POST" && path == "/v1/lora") {
        std::string pval, sval;
        std::string new_path;
        double new_scale = -1.0;
        if (json_find_top_field(body, "path", pval)) new_path = unquote_json_str(pval);
        if (json_find_top_field(body, "scale", sval)) new_scale = strtod(sval.c_str(), nullptr);
        int fused = 0; double rdelta = 0.0; std::string lerr;
        double t0 = now_sec();
        if (!rt->reload_lora_sync(new_path, new_scale, fused, rdelta, lerr)) {
            send_http_json(cfd, 400, "Bad Request", "{\"error\":\"" + json_escape(lerr.c_str(), lerr.size()) + "\"}");
        } else {
            char jbuf[512];
            snprintf(jbuf, sizeof(jbuf),
                "{\"status\":\"ok\",\"lora\":\"%s\",\"fused_pairs\":%d,\"max_rel_delta\":%.6f,\"reload_sec\":%.3f}",
                json_escape(new_path.c_str(), new_path.size()).c_str(), fused, rdelta, now_sec() - t0);
            send_http_json(cfd, 200, "OK", jbuf);
        }
        ::close(cfd);
        return;
    }

    if (method == "POST" && path == "/v1/chat/completions") {
        std::string msgs_json, tools_json, val;
        if (!json_find_top_field(body, "messages", msgs_json)) {
            rt->prom.inc_req(1);
            send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"missing messages\"}}");
            ::close(cfd);
            return;
        }
        (void)json_find_top_field(body, "tools", tools_json);

        bool stream = false;
        if (json_find_top_field(body, "stream", val) && val == "true") stream = true;
        int max_tokens = 256;
        if (json_find_top_field(body, "max_tokens", val)) max_tokens = std::max(1, atoi(val.c_str()));
        if (json_find_top_field(body, "max_completion_tokens", val)) max_tokens = std::max(1, atoi(val.c_str()));
        double temperature = 0.0;
        if (json_find_top_field(body, "temperature", val)) temperature = strtod(val.c_str(), nullptr);
        double top_p = 0.95;
        if (json_find_top_field(body, "top_p", val)) top_p = strtod(val.c_str(), nullptr);
        int top_k = 64;
        if (json_find_top_field(body, "top_k", val)) top_k = atoi(val.c_str());
        double presence_penalty = 0.0;
        if (json_find_top_field(body, "presence_penalty", val)) {
            presence_penalty = std::max(-2.0, std::min(2.0, strtod(val.c_str(), nullptr)));
        }
        double frequency_penalty = 0.0;
        if (json_find_top_field(body, "frequency_penalty", val)) {
            frequency_penalty = std::max(-2.0, std::min(2.0, strtod(val.c_str(), nullptr)));
        }
        int req_think_budget = -1;
        if (json_find_top_field(body, "think_budget", val)) req_think_budget = atoi(val.c_str());
        else if (json_find_top_field(body, "thinking_budget_tokens", val)) req_think_budget = atoi(val.c_str());
        else if (json_find_top_field(body, "max_thinking_tokens", val)) req_think_budget = atoi(val.c_str());

        /* Per-request dynamic LoRA cartridge selection (lora_id or lora name + scale in [0.0, 2.0]) */
        int req_lora_id = 0;
        if (json_find_top_field(body, "lora_id", val)) {
            req_lora_id = atoi(val.c_str());
        } else if (json_find_top_field(body, "lora", val)) {
            std::string lname = unquote_json_str(val);
            req_lora_id = rt->eng->resolve_lora_name(lname);
            if (req_lora_id < 0) {
                rt->prom.inc_req(1);
                send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"unknown lora cartridge\"}}");
                ::close(cfd);
                return;
            }
        }
        if (!tpu_q4_lora_slot_valid(req_lora_id, rt->eng->cfg.lora_bank_k)) {
            rt->prom.inc_req(1);
            send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"lora_id out of range\"}}");
            ::close(cfd);
            return;
        }
        if (rt->eng->cli.enable_v2_interleave && rt->eng->v2_ready &&
            !tpu_v2_serve_lora_slot_allowed(rt->eng->v2_policy_cfg, req_lora_id)) {
            rt->prom.inc_req(1);
            send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"lora_id targets reserved V2 staging slot\"}}");
            ::close(cfd);
            return;
        }
        int req_lora_scale_milli = 1000;
        if (json_find_top_field(body, "lora_scale", val)) {
            req_lora_scale_milli = (int)tpu_q4_lora_clamp_scale_milli((int64_t)llround(strtod(val.c_str(), nullptr) * 1000.0));
        }

        /* OO-06: Per-request exec_vm toggle & caps */
        bool req_exec_vm = rt->eng->cli.enable_exec_vm || !rt->eng->cli.exec_modules_dir.empty();
        if (json_find_top_field(body, "exec_vm", val)) {
            req_exec_vm = (val == "true");
        }
        int req_exec_fuel = rt->eng->cli.exec_vm_fuel_max;
        if (json_find_top_field(body, "exec_vm_fuel_max", val)) req_exec_fuel = atoi(val.c_str());
        int req_exec_calls = PS_EXEC_MAX_CALLS_PER_TURN;
        if (json_find_top_field(body, "exec_vm_max_calls", val)) req_exec_calls = atoi(val.c_str());

        /* X-Psionic-Cache-Salt tenant isolation header */
        std::string cache_salt;
        (void)tpu_extract_http_header(raw_hdrs, "X-Psionic-Cache-Salt", cache_salt);

        Qwen4ChatOptions copts = qwen4_chat_options_default();
        std::string effort_str;
        if (json_find_top_field(body, "enable_thinking", val)) {
            copts.enable_thinking = (val == "true") ? QWEN4_TRI_TRUE : ((val == "false") ? QWEN4_TRI_FALSE : QWEN4_TRI_NONE);
        } else if (json_find_top_field(body, "chat_template_kwargs", val)) {
            std::string et;
            if (json_find_top_field(val, "enable_thinking", et)) {
                copts.enable_thinking = (et == "true") ? QWEN4_TRI_TRUE : ((et == "false") ? QWEN4_TRI_FALSE : QWEN4_TRI_NONE);
            }
        }
        if (json_find_top_field(body, "reasoning_effort", val)) {
            effort_str = unquote_json_str(val);
            copts.reasoning_effort = effort_str.c_str();
        }

        int32_t *ids_raw = nullptr;
        size_t ids_len = 0;
        int eff_code = QWEN4_EFFORT_LOW;
        char terr[256] = {0};
        int erc = qwen4_encode_chat_tokens(&rt->eng->tok,
            msgs_json.data(), msgs_json.size(),
            tools_json.empty() ? nullptr : tools_json.data(), tools_json.size(),
            &copts, &ids_raw, nullptr, &ids_len, &eff_code, terr, sizeof(terr));
        if (erc != QWEN4_OK || !ids_raw || ids_len == 0) {
            if (ids_raw) free(ids_raw);
            rt->prom.inc_req(1);
            send_http_json(cfd, 400, "Bad Request",
                "{\"error\":{\"message\":\"chat encode failed: " + json_escape(terr, strlen(terr)) + "\"}}");
            ::close(cfd);
            return;
        }
        if ((int)ids_len >= (int)rt->eng->cfg.max_ctx - 2) {
            free(ids_raw);
            rt->prom.inc_req(1);
            send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"prompt exceeds max_ctx\"}}");
            ::close(cfd);
            return;
        }

        auto req = std::make_shared<InferRequest>();
        uint64_t rseq = g_http_req_seq.fetch_add(1);
        char ridbuf[64];
        snprintf(ridbuf, sizeof(ridbuf), "chatcmpl-q4tpu-%llu", (unsigned long long)rseq);
        req->req_id = ridbuf;
        char crid_chat[PSIONIC_ABORT_REQ_ID_MAX];
        psionic_extract_client_req_id(raw_hdrs.data(), raw_hdrs.size(), body.data(), body.size(), crid_chat, sizeof(crid_chat));
        struct Q4TpuChatAbortGuard {
            PsionicAbortRegistry *reg;
            int tok;
            Q4TpuChatAbortGuard(PsionicAbortRegistry *r, const char *rid, const char *crid)
                : reg(r), tok(psionic_abort_reg_enter(r, rid, crid, nullptr)) {}
            ~Q4TpuChatAbortGuard() { psionic_abort_reg_leave(reg, tok); }
        } chat_abort_guard(&rt->abort_reg, ridbuf, crid_chat);
        req->prompt_ids.assign(ids_raw, ids_raw + ids_len);
        free(ids_raw);
        req->cache_salt = cache_salt;
        req->lora_id = req_lora_id;
        req->lora_scale_milli = req_lora_scale_milli;
        req->lora_scale = (float)req_lora_scale_milli * 0.001f;
        req->exec_vm = req_exec_vm;
        req->exec_vm_fuel_max = req_exec_fuel;
        req->exec_vm_max_calls = req_exec_calls;
        req->max_tokens = std::min(max_tokens, (int)rt->eng->cfg.max_ctx - (int)ids_len - 1);
        int eff_tb = rt->eng->cli.think_budget;
        if (eff_code == QWEN4_EFFORT_LOW && rt->eng->cli.think_budget_low > 0) eff_tb = rt->eng->cli.think_budget_low;
        else if (eff_code == 4 /* Q4_EFFORT_MEDIUM */ && rt->eng->cli.think_budget_med > 0) eff_tb = rt->eng->cli.think_budget_med;
        else if ((eff_code == QWEN4_EFFORT_HIGH || eff_code == QWEN4_EFFORT_XHIGH) && rt->eng->cli.think_budget_high > 0) eff_tb = rt->eng->cli.think_budget_high;
        if (req_think_budget >= 0) eff_tb = req_think_budget;
        if (eff_code == QWEN4_EFFORT_OFF) eff_tb = 0;
        req->think_budget = std::max(0, eff_tb);
        req->temperature = temperature;
        req->top_p = top_p;
        req->top_k = top_k;
        req->presence_penalty = presence_penalty;
        req->frequency_penalty = frequency_penalty;
        req->parse_mode = qwen4_parse_mode_for_effort(eff_code) | (tools_json.empty() ? QWEN4_PARSE_NO_TOOLS : 0);
        req->tools_json = tools_json;
        req->stream = stream;
        req->submit_sec = now_sec();
        req->rng ^= rseq * 0xbf58476d1ce4e5b9ULL;

        rt->enqueue(req);

        Qwen4StreamParser sp{};
        qwen4_stream_parser_init(&sp, req->parse_mode,
            tools_json.empty() ? nullptr : tools_json.data(), tools_json.size());

        std::string all_reasoning, all_content;
        std::vector<std::pair<std::string, std::string>> all_calls;
        int out_tok_count = 0;
        long long created = (long long)time(nullptr);
        std::string model_esc = json_escape(rt->eng->cli.served_model_name.c_str(), rt->eng->cli.served_model_name.size());

        const bool wire_v2 = tpu_request_wants_wire_v2(raw_hdrs);

        if (stream) {
            const char *sse_hdr = wire_v2
                ? "HTTP/1.1 200 OK\r\n"
                  "Content-Type: text/event-stream\r\n"
                  "Cache-Control: no-cache\r\n"
                  "Access-Control-Allow-Origin: *\r\n"
                  "Access-Control-Allow-Headers: Content-Type, Authorization, X-Psionic-Cache-Salt, X-Psionic-Wire\r\n"
                  "Access-Control-Expose-Headers: X-Psionic-Wire\r\n"
                  "X-Psionic-Wire: v2\r\n"
                  "Connection: close\r\n\r\n"
                : "HTTP/1.1 200 OK\r\n"
                  "Content-Type: text/event-stream\r\n"
                  "Cache-Control: no-cache\r\n"
                  "Access-Control-Allow-Origin: *\r\n"
                  "Access-Control-Allow-Headers: Content-Type, Authorization, X-Psionic-Cache-Salt, X-Psionic-Wire\r\n"
                  "Access-Control-Expose-Headers: X-Psionic-Wire\r\n"
                  "Connection: close\r\n\r\n";
            send_all(cfd, sse_hdr, strlen(sse_hdr));
        }

        auto emit_sse_delta = [&](const Qwen4ParseDelta &d) -> bool {
            if (!stream) {
                if (d.reasoning_len > 0) all_reasoning.append(d.reasoning, d.reasoning_len);
                if (d.content_len > 0) all_content.append(d.content, d.content_len);
                for (size_t i = 0; i < d.n_calls; i++) {
                    all_calls.emplace_back(d.calls[i].name ? d.calls[i].name : "",
                                           d.calls[i].arguments_json ? d.calls[i].arguments_json : "{}");
                }
                return true;
            }
            if (wire_v2 && d.phase_changed) {
                char pcomment[224];
                int pn = snprintf(pcomment, sizeof(pcomment),
                    ": oa-decoder {\"type\":\"phase\",\"from\":\"%s\",\"to\":\"%s\",\"token_id\":%d,\"seq\":%lld}\n\n",
                    qwen4_phase_name(d.from_phase), qwen4_phase_name(d.to_phase),
                    (int)d.phase_token_id, (long long)d.phase_seq);
                if (pn > 0 && !send_all(cfd, pcomment, (size_t)pn)) return false;
            }
            if (wire_v2 && d.n_calls > 0) {
                for (size_t i = 0; i < d.n_calls; i++) {
                    size_t cidx = all_calls.size() + i;
                    const char *nm = d.calls[i].name ? d.calls[i].name : "";
                    const char *ar = d.calls[i].arguments_json ? d.calls[i].arguments_json : "{}";
                    std::string tcomment = ": oa-decoder {\"type\":\"tool_call\",\"index\":" +
                        std::to_string(cidx) + ",\"id\":\"call_" + std::to_string(cidx) +
                        "\",\"name\":\"" + json_escape(nm, strlen(nm)) +
                        "\",\"arguments_json\":\"" + json_escape(ar, strlen(ar)) +
                        "\",\"complete\":true,\"open_token_id\":" + std::to_string((int)d.calls[i].open_token_id) +
                        ",\"close_token_id\":" + std::to_string((int)d.calls[i].close_token_id) + "}\n\n";
                    if (!send_all(cfd, tcomment.data(), tcomment.size())) return false;
                }
            }
            if (d.reasoning_len == 0 && d.content_len == 0 && d.n_calls == 0) return true;
            std::string chunk = "data: {\"id\":\"" + req->req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + model_esc + "\",\"choices\":[{\"index\":0,\"delta\":{";
            bool first = true;
            if (d.reasoning_len > 0) {
                chunk += "\"reasoning_content\":\"" + json_escape(d.reasoning, d.reasoning_len) + "\"";
                first = false;
            }
            if (d.content_len > 0) {
                if (!first) chunk += ",";
                chunk += "\"content\":\"" + json_escape(d.content, d.content_len) + "\"";
                first = false;
            }
            if (d.n_calls > 0) {
                if (!first) chunk += ",";
                chunk += "\"tool_calls\":[";
                for (size_t i = 0; i < d.n_calls; i++) {
                    if (i > 0) chunk += ",";
                    const char *nm = d.calls[i].name ? d.calls[i].name : "";
                    const char *ar = d.calls[i].arguments_json ? d.calls[i].arguments_json : "{}";
                    chunk += "{\"index\":" + std::to_string(all_calls.size() + i) +
                             ",\"id\":\"call_" + std::to_string(all_calls.size() + i) +
                             "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(nm, strlen(nm)) +
                             "\",\"arguments\":\"" + json_escape(ar, strlen(ar)) + "\"}}";
                }
                chunk += "]";
                for (size_t i = 0; i < d.n_calls; i++) {
                    all_calls.emplace_back(d.calls[i].name ? d.calls[i].name : "",
                                           d.calls[i].arguments_json ? d.calls[i].arguments_json : "{}");
                }
            }
            chunk += "},\"finish_reason\":null}]}\n\n";
            return send_all(cfd, chunk.data(), chunk.size());
        };

        bool client_ok = true;
        while (true) {
            std::vector<int32_t> batch_toks;
            bool done = false;
            {
                std::unique_lock<std::mutex> lk(req->mu);
                req->cv.wait_for(lk, std::chrono::milliseconds(15), [&]() { return !req->out_tokens.empty() || req->finished; });
                if (!req->finished && (psionic_abort_tls_should_abort() || (req->out_tokens.empty() && is_sock_disconnected(cfd)))) {
                    req->cancelled = true;
                    client_ok = false;
                    break;
                }
                while (!req->out_tokens.empty()) {
                    batch_toks.push_back(req->out_tokens.front());
                    req->out_tokens.pop_front();
                }
                done = req->finished;
            }
            if (!done && !batch_toks.empty() && !stream && is_sock_disconnected(cfd)) {
                std::lock_guard<std::mutex> lk(req->mu);
                req->cancelled = true;
                client_ok = false;
                break;
            }
            for (int32_t tid : batch_toks) {
                out_tok_count++;
                Qwen4ParseDelta d{};
                char perr[128] = {0};
                if (qwen4_stream_parser_push_token(&sp, &rt->eng->tok, tid, &d, perr, sizeof(perr)) == QWEN4_OK) {
                    if (!emit_sse_delta(d)) {
                        client_ok = false;
                        std::lock_guard<std::mutex> lk(req->mu);
                        req->cancelled = true;
                        break;
                    }
                }
            }
            if (!client_ok || done) break;
        }
        if (client_ok) {
            Qwen4ParseDelta fd{};
            char perr[128] = {0};
            if (qwen4_stream_parser_finish(&sp, &fd, perr, sizeof(perr)) == QWEN4_OK) {
                emit_sse_delta(fd);
            }
        }
        qwen4_stream_parser_free(&sp);

        std::string fin = all_calls.empty() ? req->finish_reason : "tool_calls";
        double ttft_ms = (req->first_tok_sec > req->submit_sec) ? (req->first_tok_sec - req->submit_sec) * 1000.0 : 0.0;
        double dec_sec = (req->finish_sec > req->first_tok_sec) ? (req->finish_sec - req->first_tok_sec) : 0.0;
        double dec_tps = (out_tok_count > 1 && dec_sec > 1e-6) ? (double)(out_tok_count - 1) / dec_sec : 0.0;
        double pf_tps = (req->prefill_sec > 1e-6) ? (double)req->prompt_ids.size() / req->prefill_sec : 0.0;

        const char *tier_str = (req->prefix_tier == TPU_PFX_G1) ? "g1" : ((req->prefix_tier == TPU_PFX_G2) ? "g2" : "miss");
        std::string exec_spans_field;
        std::vector<PsExecSpan> spans_copy;
        {
            {
                std::lock_guard<std::mutex> lk(req->mu);
                spans_copy = req->exec_spans;
            }
            if (req->exec_vm || !spans_copy.empty()) {
                char ebuf[16384];
                int en = ps_exec_format_spans_json(
                    spans_copy.empty() ? nullptr : spans_copy.data(),
                    (int)spans_copy.size(), ebuf, sizeof(ebuf));
                if (en > 0) {
                    exec_spans_field = ",\"exec_spans\":";
                    exec_spans_field.append(ebuf, (size_t)en);
                }
            }
        }

        if (stream && client_ok) {
            if (wire_v2) {
                for (const auto &espn : spans_copy) {
                    if (!espn.valid) continue;
                    bool eok = (espn.trap == PS_EXEC_TRAP_OK && espn.exit_code == 0);
                    char ecomment[128];
                    int ecn = snprintf(ecomment, sizeof(ecomment),
                        ": oa-decoder {\"type\":\"exec_vm\",\"receipt_id\":\"exec_%02d\",\"ok\":%s}\n\n",
                        espn.call_index + 1, eok ? "true" : "false");
                    if (ecn > 0) send_all(cfd, ecomment, (size_t)ecn);
                }
            }
            rt->prom.inc_req(req->failed ? 2 : 0);
            char endbuf[1024];
            snprintf(endbuf, sizeof(endbuf),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,\"prompt_tokens_details\":{\"cached_tokens\":%d}},"
                "\"psionic_metrics\":{\"ttft_ms\":%.2f,\"prefill_tok_s\":%.1f,\"decode_tok_s\":%.1f,\"peak_batch\":%d,\"think_tokens\":%d,\"think_budget_triggered\":%s,\"cached_tokens\":%d,\"prefix_cache_tier\":\"%s\",\"prefix_restore_ms\":%.3f,\"lora_id\":%d}",
                req->req_id.c_str(), created, model_esc.c_str(), fin.c_str(),
                req->prompt_ids.size(), out_tok_count, req->prompt_ids.size() + (size_t)out_tok_count, req->cached_tokens,
                ttft_ms, pf_tps, dec_tps, req->peak_batch, req->think_tokens,
                req->think_budget_triggered ? "true" : "false",
                req->cached_tokens, tier_str, req->prefix_restore_ms, req->lora_id);
            std::string tail = std::string(endbuf) + exec_spans_field + "}\n\ndata: [DONE]\n\n";
            send_all(cfd, tail.data(), tail.size());
        } else if (!stream && client_ok) {
            if (req->failed) {
                rt->prom.inc_req(2);
                send_http_json(cfd, 500, "Internal Server Error",
                    "{\"error\":{\"message\":\"" + json_escape(req->error_msg.c_str(), req->error_msg.size()) + "\"}}");
            } else {
                rt->prom.inc_req(0);
                std::string msg_json = "{\"role\":\"assistant\",\"content\":\"" +
                    json_escape(all_content.data(), all_content.size()) + "\"";
                if (!all_reasoning.empty()) {
                    msg_json += ",\"reasoning_content\":\"" + json_escape(all_reasoning.data(), all_reasoning.size()) + "\"";
                }
                if (!all_calls.empty()) {
                    msg_json += ",\"tool_calls\":[";
                    for (size_t i = 0; i < all_calls.size(); i++) {
                        if (i > 0) msg_json += ",";
                        msg_json += "{\"id\":\"call_" + std::to_string(i) + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                            json_escape(all_calls[i].first.c_str(), all_calls[i].first.size()) + "\",\"arguments\":\"" +
                            json_escape(all_calls[i].second.c_str(), all_calls[i].second.size()) + "\"}}";
                    }
                    msg_json += "]";
                }
                msg_json += "}";
                char metrics_buf[1024];
                snprintf(metrics_buf, sizeof(metrics_buf),
                    "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,\"prompt_tokens_details\":{\"cached_tokens\":%d}},"
                    "\"psionic_metrics\":{\"ttft_ms\":%.2f,\"prefill_tok_s\":%.1f,\"decode_tok_s\":%.1f,\"peak_batch\":%d,\"think_tokens\":%d,\"think_budget_triggered\":%s,\"cached_tokens\":%d,\"prefix_cache_tier\":\"%s\",\"prefix_restore_ms\":%.3f,\"lora_id\":%d}",
                    req->prompt_ids.size(), out_tok_count, req->prompt_ids.size() + (size_t)out_tok_count, req->cached_tokens,
                    ttft_ms, pf_tps, dec_tps, req->peak_batch, req->think_tokens,
                    req->think_budget_triggered ? "true" : "false",
                    req->cached_tokens, tier_str, req->prefix_restore_ms, req->lora_id);
                std::string full_resp = "{\"id\":\"" + req->req_id +
                    "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                    ",\"model\":\"" + model_esc + "\",\"choices\":[{\"index\":0,\"message\":" +
                    msg_json + ",\"finish_reason\":\"" + fin + "\"}]," + metrics_buf + exec_spans_field + "}";
                send_http_json_ex(cfd, 200, "OK", full_resp, wire_v2);
            }
        }
        ::close(cfd);
        return;
    }

    if (method == "GET" && path == "/v1/oaci/keys") {
        handle_tpu_oaci_keys(cfd, rt);
        ::close(cfd);
        return;
    }

    if (method == "POST" && (path == "/v1/oaci/infer" || path == "/v1/oaci/chat/completions" || path == "/v1/oaci/completions")) {
        uint64_t rseq = g_http_req_seq.fetch_add(1);
        handle_tpu_oaci_infer(cfd, rt, raw_hdrs, body, path == "/v1/oaci/completions", rseq);
        ::close(cfd);
        return;
    }

    send_http_json(cfd, 404, "Not Found", "{\"error\":\"not found\"}");
    ::close(cfd);
}

/* ==========================================================================
   CLI Verification (--verify-parity) & Throughput Benchmark (--bench)
   ========================================================================== */

static int run_verify_parity(Qwen4TpuEngine &eng) {
    const char *prompt = "The capital of France is";
    int32_t *pids = nullptr; size_t plen = 0;
    if (qwen4_tokenize_segment_alloc(&eng.tok, prompt, strlen(prompt), 0, &pids, &plen) != QWEN4_OK || !pids) {
        fprintf(stderr, "[parity] tokenize failed\n"); return 1;
    }
    std::vector<int32_t> seq(pids, pids + plen);
    free(pids);
    std::vector<int32_t> top_ids; std::vector<float> top_logits;
    double pf_sec = 0.0;
    if (!eng.prefill_prompt(0, seq, top_ids, top_logits, &pf_sec)) return 1;

    fprintf(stderr, "[parity] Prompt '%s' (%zu toks) prefilled in %.2f ms (%.1f tok/s). Top-5 next tokens:\n",
            prompt, seq.size(), pf_sec * 1000.0, (double)seq.size() / (pf_sec > 1e-6 ? pf_sec : 1e-6));
    for (int k = 0; k < 5 && k < (int)top_ids.size(); k++) {
        char dbuf[128] = {0}; size_t dlen = 0;
        qwen4_tokenizer_decode(&eng.tok, &top_ids[k], 1, 0, dbuf, sizeof(dbuf) - 1, &dlen);
        fprintf(stderr, "  #%d: id=%d logit=%.4f text='%s'\n", k + 1, top_ids[k], top_logits[k], dbuf);
    }

    /* Decode 16 greedy tokens to confirm stateful PLE + GDN + QSA continuity */
    std::vector<int32_t> gen;
    int32_t cur = top_ids[0];
    int32_t p1 = seq.back();
    int32_t p2 = (seq.size() >= 2) ? seq[seq.size() - 2] : QWEN4_TOK_ENDOFTEXT;
    int32_t pos = (int32_t)seq.size();
    gen.push_back(cur);
    double td0 = now_sec();
    for (int step = 0; step < 15; step++) {
        if (!eng.decode_step_batch(1, 0, &cur, &p1, &p2, &pos, top_ids, top_logits)) return 1;
        p2 = p1; p1 = cur; cur = top_ids[0]; pos++;
        gen.push_back(cur);
    }
    double td = now_sec() - td0;
    char *decoded = nullptr; size_t dlen = 0;
    qwen4_tokenizer_decode_alloc(&eng.tok, gen.data(), gen.size(), 0, &decoded, &dlen);
    fprintf(stderr, "[parity] 16-tok greedy continuation (%.1f tok/s): '%s'\n",
            15.0 / (td > 1e-6 ? td : 1e-6), decoded ? decoded : "");
    free(decoded);

    /* IE-19: 100% token-for-token greedy parity check:
     *   1. Bit-exact speculation invariance (max |dlogit| <= 1e-4, 32/32 exact tokens):
     *      unspeculated 1-tok/step (K=0) vs blk.40 MTP (K=2) vs N-gram/Tool (K=3) vs explicit spec_commit rollback
     *      across coding, <tool_call>, <exec_call>, and prose prompts.
     *   2. Cross-executable K=0 serve_decode parity: decode_b4 (K=0) vs verify_b2_k2 (MTP K=2) 32/32 exact tokens
     *      + decode_b16 (K=0) vs verify_b4_k2 (MTP K=2) bit-exact tok-1 parity + decode_b1 (K=0) comparison. */
    if (eng.spec_slots > 0 && eng.executable_for_verify(1, 2) != nullptr) {
        const char *spec_prompts[4] = {
            "Refactor this C function to add bounds checks:\n"
            "static int sum_array(const int *arr, int n) {\n"
            "    int total = 0;\n"
            "    for (int i = 0; i < n; i++) {\n"
            "        total += arr[i];\n"
            "    }\n"
            "    return total;\n"
            "}\n"
            "Refactored C function:\n"
            "static int sum_array(const int *arr, int n) {\n",
            "<|im_start|>system\nYou are a coding assistant. Call tools using <tool_call><function=NAME><parameter=KEY>VAL</parameter></function></tool_call>.<|im_end|>\n"
            "<|im_start|>user\nRead `/etc/hostname` using `read_file(path)`.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\n",
            "<|im_start|>system\nYou have an execution VM. Run small Python snippets using <exec_call>...</exec_call>.<|im_end|>\n"
            "<|im_start|>user\nCompute 17 * 23 using <exec_call>.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\n<exec_call>",
            "The capital of France is"
        };
        const char *labels[4] = { "code_edit", "tool_xml", "exec_call", "prose" };
        const int target_n = 32;
        const int K_out = (int)eng.cfg.out_topk;

        for (int pi = 0; pi < 4; pi++) {
            int32_t *sp_ids = nullptr; size_t sp_len = 0;
            if (qwen4_tokenize_segment_alloc(&eng.tok, spec_prompts[pi], strlen(spec_prompts[pi]), 1, &sp_ids, &sp_len) != QWEN4_OK || !sp_ids || sp_len < 2) {
                free(sp_ids);
                continue;
            }
            std::vector<int32_t> pseq(sp_ids, sp_ids + sp_len);
            free(sp_ids);

            /* 1. Unspeculated 1-tok/step K=0 reference (decode_b1 AND verify K=0 1-tok/step) */
            std::vector<int32_t> b1_gen, k0_gen;
            std::vector<float> k0_l0;
            if (!eng.prefill_prompt(0, pseq, top_ids, top_logits)) return 1;
            int32_t bcur = top_ids[0], bp1 = pseq.back(), bp2 = pseq[pseq.size() - 2], bpos = (int32_t)pseq.size();
            b1_gen.push_back(bcur);
            for (int st = 1; st < target_n; st++) {
                if (!eng.decode_step_batch(1, 0, &bcur, &bp1, &bp2, &bpos, top_ids, top_logits)) return 1;
                bp2 = bp1; bp1 = bcur; bcur = top_ids[0]; bpos++;
                b1_gen.push_back(bcur);
            }

            if (!eng.prefill_prompt(0, pseq, top_ids, top_logits)) return 1;
            int32_t rcur = top_ids[0], rp1 = pseq.back(), rp2 = pseq[pseq.size() - 2], rpos = (int32_t)pseq.size();
            k0_gen.push_back(rcur); k0_l0.push_back(top_logits[0]);
            for (int st = 1; st < target_n; st++) {
                int32_t dt0[2] = { 0, 0 }, ac0[1] = { 0 };
                if (!eng.verify_step_batch(1, 0, 2, &rcur, &rp1, &rp2, &rpos, dt0, top_ids, top_logits, ac0)) return 1;
                if (ac0[0] != 0) {
                    int32_t c0[1] = { 0 };
                    if (!eng.spec_commit_batch(1, 0, c0)) return 1;
                }
                int32_t nx = top_ids[0];
                rp2 = rp1; rp1 = rcur; rcur = nx; rpos++;
                k0_gen.push_back(nx); k0_l0.push_back(top_logits[0]);
            }

            /* 2. blk.40 MTP K=2 parity + explicit spec_commit rollback check on round 1 */
            if (eng.has_mtp && eng.executable_for_mtp_draft(1, 2) != nullptr) {
                std::vector<int32_t> mtp_gen;
                std::vector<float> mtp_l0;
                if (!eng.prefill_prompt(0, pseq, top_ids, top_logits)) return 1;
                int32_t mcur = top_ids[0], mp1 = pseq.back(), mp2 = pseq[pseq.size() - 2], mpos = (int32_t)pseq.size();
                int32_t m_mpos = (int32_t)pseq.size() - 1, m_kvs = 0;
                mtp_gen.push_back(mcur); mtp_l0.push_back(top_logits[0]);
                int hist[4] = {0, 0, 0, 0};
                int tot_draft = 0, tot_acc = 0, round_idx = 0, rb_tested = 0;
                while ((int)mtp_gen.size() < target_n) {
                    int32_t dt[2] = {0, 0}, ac[1] = {0};
                    if (!eng.mtp_draft_batch(1, 0, 2, &mcur, &m_mpos, &m_kvs, dt)) return 1;
                    if (!eng.verify_step_batch(1, 0, 2, &mcur, &mp1, &mp2, &mpos, dt, top_ids, top_logits, ac)) return 1;
                    int raw_acc = 0; int32_t bonus = 0; uint64_t rng_g = 1;
                    Qwen4TpuEngine::accept_spec_tokens(dt, 2, top_ids.data(), top_logits.data(), K_out, 0.0, 1.0, 1, rng_g, raw_acc, bonus);
                    if (raw_acc != ac[0]) {
                        fprintf(stderr, "[parity] FAIL [%s]: on-device auto_commit_idx=%d != host raw_acc=%d\n", labels[pi], ac[0], raw_acc);
                        return 1;
                    }
                    int32_t cand[3] = { dt[0], dt[1], bonus };
                    cand[raw_acc] = bonus;
                    int rem_need = target_n - (int)mtp_gen.size();
                    int ci = std::min(raw_acc, rem_need - 1);
                    /* Deliberately exercise explicit spec_commit rollback on round 1 when raw_acc > 0 */
                    if (round_idx == 1 && ci > 0) { ci = 0; rb_tested = 1; }
                    if (ci != ac[0]) {
                        int32_t c_arr[1] = { ci };
                        if (!eng.spec_commit_batch(1, 0, c_arr)) return 1;
                    }
                    hist[raw_acc]++;
                    tot_draft += 2;
                    tot_acc += raw_acc;
                    int n_em = ci + 1;
                    int32_t adv[8] = { mp2, mp1, mcur, 0, 0, 0, 0, 0 };
                    for (int i = 0; i < n_em; i++) {
                        mtp_gen.push_back(cand[i]);
                        mtp_l0.push_back(top_logits[(size_t)i * K_out]);
                        adv[3 + i] = cand[i];
                    }
                    mp2 = adv[n_em]; mp1 = adv[n_em + 1]; mcur = adv[n_em + 2];
                    mpos += n_em;
                    m_mpos = mpos - 1;
                    if (ci < raw_acc) m_kvs = m_mpos;
                    round_idx++;
                }
                float max_dl = 0.0f;
                for (size_t i = 0; i < k0_gen.size(); i++) {
                    max_dl = std::max(max_dl, std::fabs(mtp_l0[i] - k0_l0[i]));
                }
                if (mtp_gen != k0_gen || max_dl > 1e-4f) {
                    fprintf(stderr, "[parity] FAIL [%s] MTP K=2 vs K=0 invariance failed (max_dlogit=%.6f)\n", labels[pi], max_dl);
                    return 1;
                }
                fprintf(stderr, "[parity] PASS [%s] MTP K=2 exact %d/%d token parity (max_dlogit=%.6f, rollback_checked=%d, vs_b1=%d/%d) | accept=%.1f%% (hist 0:%d 1:%d 2:%d)\n",
                        labels[pi], target_n, target_n, max_dl, rb_tested,
                        (int)(mtp_gen == b1_gen ? target_n : [&]() { int m = 0; while (m < target_n && mtp_gen[m] == b1_gen[m]) m++; return m; }()),
                        target_n,
                        tot_draft > 0 ? 100.0 * (double)tot_acc / (double)tot_draft : 0.0,
                        hist[0], hist[1], hist[2]);
            }

            /* 3. N-gram + <tool_call> scaffold K=3 verify parity (exercises n_accept = 0,1,2,3!) */
            if (eng.executable_for_verify(1, 3) != nullptr) {
                std::vector<int32_t> ng_gen;
                std::vector<float> ng_l0;
                if (!eng.prefill_prompt(0, pseq, top_ids, top_logits)) return 1;
                int32_t ncur = top_ids[0], np1 = pseq.back(), np2 = pseq[pseq.size() - 2], npos = (int32_t)pseq.size();
                std::vector<int32_t> full_t = pseq;
                TpuSlotNgramDrafter ng;
                ng.ingest(full_t);
                std::string xtail;
                tpu_append_xml_tail(&eng.tok, xtail, ncur);
                ng_gen.push_back(ncur); ng_l0.push_back(top_logits[0]);
                int hist[4] = {0, 0, 0, 0};
                int tot_draft = 0, tot_acc = 0;
                while ((int)ng_gen.size() < target_n) {
                    int32_t dt[3] = { 0, 0, 0 };
                    int got = TpuToolScaffoldDrafter::draft_tokens(&eng.tok, xtail, "", ncur, 3, dt);
                    if (got < 2) got = ng.draft(full_t, ncur, 3, dt);
                    if (got < 3) { for (int s = got; s < 3; s++) dt[s] = 0; }
                    int32_t ac[1] = {0};
                    if (!eng.verify_step_batch(1, 0, 3, &ncur, &np1, &np2, &npos, dt, top_ids, top_logits, ac)) return 1;
                    int raw_acc = 0; int32_t bonus = 0; uint64_t rng_g = 1;
                    Qwen4TpuEngine::accept_spec_tokens(dt, 3, top_ids.data(), top_logits.data(), K_out, 0.0, 1.0, 1, rng_g, raw_acc, bonus);
                    if (raw_acc != ac[0]) {
                        fprintf(stderr, "[parity] FAIL [%s]: K=3 auto_commit_idx=%d != raw_acc=%d\n", labels[pi], ac[0], raw_acc);
                        return 1;
                    }
                    int32_t cand[4] = { dt[0], dt[1], dt[2], bonus };
                    cand[raw_acc] = bonus;
                    int rem_need = target_n - (int)ng_gen.size();
                    int ci = std::min(raw_acc, rem_need - 1);
                    if (ci != ac[0]) {
                        int32_t c_arr[1] = { ci };
                        if (!eng.spec_commit_batch(1, 0, c_arr)) return 1;
                    }
                    hist[raw_acc]++;
                    if (got >= 2) { tot_draft += 3; tot_acc += ci; }
                    int n_em = ci + 1;
                    full_t.push_back(ncur);
                    for (int i = 0; i + 1 < n_em; i++) full_t.push_back(cand[i]);
                    ng.ingest(full_t);
                    int32_t adv[8] = { np2, np1, ncur, 0, 0, 0, 0, 0 };
                    for (int i = 0; i < n_em; i++) {
                        ng_gen.push_back(cand[i]);
                        ng_l0.push_back(top_logits[(size_t)i * K_out]);
                        tpu_append_xml_tail(&eng.tok, xtail, cand[i]);
                        adv[3 + i] = cand[i];
                    }
                    np2 = adv[n_em]; np1 = adv[n_em + 1]; ncur = adv[n_em + 2];
                    npos += n_em;
                }
                float max_dl = 0.0f;
                for (size_t i = 0; i < k0_gen.size(); i++) {
                    max_dl = std::max(max_dl, std::fabs(ng_l0[i] - k0_l0[i]));
                }
                if (ng_gen != k0_gen || max_dl > 1e-4f) {
                    fprintf(stderr, "[parity] FAIL [%s] N-gram/Tool K=3 vs K=0 invariance failed (max_dlogit=%.6f)\n", labels[pi], max_dl);
                    return 1;
                }
                fprintf(stderr, "[parity] PASS [%s] N-gram/Tool K=3 exact %d/%d token parity (max_dlogit=%.6f) | hit_accept=%.1f%% (hist 0:%d 1:%d 2:%d 3:%d)\n",
                        labels[pi], target_n, target_n, max_dl,
                        tot_draft > 0 ? 100.0 * (double)tot_acc / (double)tot_draft : 0.0,
                        hist[0], hist[1], hist[2], hist[3]);
            }

            /* 4. Cross-executable K=0 serve_decode(B=4) vs verify_b2_k2 (MTP K=2) bit-exact 32/32 parity! */
            if (pi == 0 && eng.has_mtp && eng.executable_for_batch(4) != nullptr &&
                eng.executable_for_verify(2, 2) != nullptr && eng.executable_for_mtp_draft(2, 2) != nullptr) {
                std::vector<int32_t> d4_gen, v2_gen;
                std::vector<float> d4_l0, v2_l0;
                if (!eng.prefill_prompt(0, pseq, top_ids, top_logits)) return 1;
                int32_t c4[4] = { top_ids[0], 0, 0, 0 }, p14[4] = { pseq.back(), 0, 0, 0 }, p24[4] = { pseq[pseq.size() - 2], 0, 0, 0 };
                int32_t ps4[4] = { (int32_t)pseq.size(), 0, 0, 0 };
                d4_gen.push_back(c4[0]); d4_l0.push_back(top_logits[0]);
                for (int st = 1; st < target_n; st++) {
                    if (!eng.decode_step_batch(4, 0, c4, p14, p24, ps4, top_ids, top_logits)) return 1;
                    p24[0] = p14[0]; p14[0] = c4[0]; c4[0] = top_ids[0]; ps4[0]++;
                    d4_gen.push_back(c4[0]); d4_l0.push_back(top_logits[0]);
                }
                if (!eng.prefill_prompt(0, pseq, top_ids, top_logits)) return 1;
                if (!eng.prefill_prompt(1, pseq, top_ids, top_logits)) return 1;
                int32_t vc[2] = { top_ids[0], top_ids[0] }, vp1[2] = { pseq.back(), pseq.back() };
                int32_t vp2[2] = { pseq[pseq.size() - 2], pseq[pseq.size() - 2] };
                int32_t vpos[2] = { (int32_t)pseq.size(), (int32_t)pseq.size() };
                int32_t vmpos[2] = { vpos[0] - 1, vpos[1] - 1 }, vkvs[2] = { 0, 0 };
                v2_gen.push_back(vc[0]); v2_l0.push_back(top_logits[0]);
                while ((int)v2_gen.size() < target_n) {
                    int32_t dt[4] = {0}, ac[2] = {0};
                    if (!eng.mtp_draft_batch(2, 0, 2, vc, vmpos, vkvs, dt)) return 1;
                    if (!eng.verify_step_batch(2, 0, 2, vc, vp1, vp2, vpos, dt, top_ids, top_logits, ac)) return 1;
                    int rem_need = target_n - (int)v2_gen.size();
                    int ci0 = std::min(ac[0], rem_need - 1);
                    if (ci0 != ac[0]) {
                        int32_t ca[2] = { ci0, ac[1] };
                        if (!eng.spec_commit_batch(2, 0, ca)) return 1;
                    }
                    for (int b = 0; b < 2; b++) {
                        int a = (b == 0) ? ci0 : ac[b];
                        int32_t bonus = top_ids[((size_t)b * 3 + (size_t)ac[b]) * K_out];
                        int32_t cand[3] = { dt[b * 2], dt[b * 2 + 1], bonus };
                        cand[ac[b]] = bonus;
                        int n_em = a + 1;
                        int32_t adv[8] = { vp2[b], vp1[b], vc[b], 0, 0, 0, 0, 0 };
                        for (int i = 0; i < n_em; i++) {
                            if (b == 0) { v2_gen.push_back(cand[i]); v2_l0.push_back(top_logits[(size_t)i * K_out]); }
                            adv[3 + i] = cand[i];
                        }
                        vp2[b] = adv[n_em]; vp1[b] = adv[n_em + 1]; vc[b] = adv[n_em + 2];
                        vpos[b] += n_em; vmpos[b] = vpos[b] - 1;
                    }
                }
                float max_dl = 0.0f;
                for (size_t i = 0; i < d4_gen.size(); i++) max_dl = std::max(max_dl, std::fabs(v2_l0[i] - d4_l0[i]));
                if (v2_gen != d4_gen) {
                    fprintf(stderr, "[parity] FAIL [%s] cross-exec serve_decode(B=4) vs verify_b2_k2 token mismatch (max_dlogit=%.6f)\n", labels[pi], max_dl);
                    return 1;
                }
                fprintf(stderr, "[parity] PASS [%s] cross-exec K=0 serve_decode(B=4) == verify_b2_k2(MTP K=2) exact %d/%d tokens (max_dlogit=%.6f)\n",
                        labels[pi], target_n, target_n, max_dl);
            }

            /* 5. RC-08: TP=8 DFlash2 B=1 K=7 parallel block drafter exact 32/32 parity + stride-8 rollback check! */
            if (eng.has_dflash && eng.exe_dflash_draft_b1 != nullptr && eng.executable_for_verify(1, 7) != nullptr) {
                std::vector<int32_t> k0_k7_gen, df_gen;
                std::vector<float> k0_k7_l0, df_l0;
                if (!eng.prefill_prompt(0, pseq, top_ids, top_logits)) return 1;
                int32_t r7cur = top_ids[0], r7p1 = pseq.back(), r7p2 = pseq[pseq.size() - 2], r7pos = (int32_t)pseq.size();
                k0_k7_gen.push_back(r7cur); k0_k7_l0.push_back(top_logits[0]);
                for (int st = 1; st < target_n; st++) {
                    int32_t dt0[7] = {0}, ac0[1] = {0};
                    if (!eng.verify_step_batch(1, 0, 7, &r7cur, &r7p1, &r7p2, &r7pos, dt0, top_ids, top_logits, ac0)) return 1;
                    if (ac0[0] != 0) {
                        int32_t c0[1] = { 0 };
                        if (!eng.spec_commit_batch(1, 0, c0)) return 1;
                    }
                    int32_t nx = top_ids[0];
                    r7p2 = r7p1; r7p1 = r7cur; r7cur = nx; r7pos++;
                    k0_k7_gen.push_back(nx); k0_k7_l0.push_back(top_logits[0]);
                }

                if (!eng.prefill_prompt(0, pseq, top_ids, top_logits)) return 1;
                int32_t dcur = top_ids[0], dp1 = pseq.back(), dp2 = pseq[pseq.size() - 2], dpos = (int32_t)pseq.size();
                int32_t dmin_v = 0;
                df_gen.push_back(dcur); df_l0.push_back(top_logits[0]);
                int hist8[9] = {0};
                int tot_draft = 0, tot_acc = 0, round_idx = 0, rb_tested = 0;
                while ((int)df_gen.size() < target_n) {
                    int32_t dt[7] = {0}, ac[1] = {0};
                    if (!eng.dflash_draft_b1(0, dcur, dpos, dmin_v, nullptr, 0, dt)) return 1;
                    if (!eng.verify_step_batch(1, 0, 7, &dcur, &dp1, &dp2, &dpos, dt, top_ids, top_logits, ac)) return 1;
                    int raw_acc = 0; int32_t bonus = 0; uint64_t rng_g = 1;
                    Qwen4TpuEngine::accept_spec_tokens(dt, 7, top_ids.data(), top_logits.data(), K_out, 0.0, 1.0, 1, rng_g, raw_acc, bonus);
                    if (raw_acc != ac[0]) {
                        fprintf(stderr, "[parity] FAIL [%s]: DFlash2 K=7 auto_commit_idx=%d != host raw_acc=%d\n", labels[pi], ac[0], raw_acc);
                        return 1;
                    }
                    int32_t cand[8] = {0};
                    for (int i = 0; i < 7; i++) cand[i] = dt[i];
                    cand[raw_acc] = bonus;
                    int rem_need = target_n - (int)df_gen.size();
                    int ci = std::min(raw_acc, rem_need - 1);
                    if (round_idx == 0 && ci > 0) { ci = 0; rb_tested = 1; }
                    if (ci != ac[0]) {
                        int32_t c_arr[1] = { ci };
                        if (!eng.spec_commit_batch(1, 0, c_arr)) return 1;
                    }
                    if (!eng.commit_last_ver_dflash_kv(0, dpos, ci + 1)) return 1;
                    hist8[raw_acc]++;
                    tot_draft += 7;
                    tot_acc += raw_acc;
                    int n_em = ci + 1;
                    int32_t adv[12] = { dp2, dp1, dcur, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
                    for (int i = 0; i < n_em; i++) {
                        df_gen.push_back(cand[i]);
                        df_l0.push_back(top_logits[(size_t)i * K_out]);
                        adv[3 + i] = cand[i];
                    }
                    dp2 = adv[n_em]; dp1 = adv[n_em + 1]; dcur = adv[n_em + 2];
                    dpos += n_em;
                    round_idx++;
                }
                float max_dl = 0.0f;
                for (size_t i = 0; i < k0_k7_gen.size(); i++) max_dl = std::max(max_dl, std::fabs(df_l0[i] - k0_k7_l0[i]));
                if (df_gen != k0_k7_gen || max_dl > 1e-4f) {
                    fprintf(stderr, "[parity] FAIL [%s] DFlash2 K=7 vs K=0 invariance failed (max_dlogit=%.6f)\n", labels[pi], max_dl);
                    return 1;
                }
                int vs_b1_n = 0;
                while (vs_b1_n < target_n && df_gen[(size_t)vs_b1_n] == b1_gen[(size_t)vs_b1_n]) vs_b1_n++;
                fprintf(stderr, "[parity] PASS [%s] DFlash2 K=7 exact %d/%d token parity (max_dlogit=%.6f, rollback_checked=%d, vs_b1=%d/%d) | accept=%.1f%% (mean_emit=%.2f tok/round, hist 0:%d 1:%d 2:%d 3:%d 4:%d 5:%d 6:%d 7:%d)\n",
                        labels[pi], target_n, target_n, max_dl, rb_tested, vs_b1_n, target_n,
                        tot_draft > 0 ? 100.0 * (double)tot_acc / (double)tot_draft : 0.0,
                        round_idx > 0 ? (double)(target_n - 1) / (double)round_idx : 1.0,
                        hist8[0], hist8[1], hist8[2], hist8[3], hist8[4], hist8[5], hist8[6], hist8[7]);
            }
        }
    }
    /* SP=8 WY prefill parity check: single-launch T=1024 (SP=8) vs chunked T=64 (SP=1) */
    if (eng.exe_prefill_long != nullptr && eng.cfg.max_ctx >= 1040 && eng.cli.long_prefill_chunk >= 1024) {
        const int sp_len = 1024;
        std::vector<int32_t> sp_toks((size_t)sp_len);
        for (int i = 0; i < sp_len; i++) sp_toks[(size_t)i] = 700 + (i % 511);
        std::vector<uint16_t> sp_ple;
        if (!eng.prepare_prompt_ple(sp_toks, sp_len, sp_ple)) return 1;
        std::vector<int32_t> ids_sp8, ids_c64;
        std::vector<float> log_sp8, log_c64;
        int vl_sp8 = 0;
        if (!eng.execute_prefill_chunk(0, sp_toks.data(), sp_ple.data(), 0, sp_len, 1024, vl_sp8, &ids_sp8, &log_sp8)) return 1;
        for (int p = 0; p < sp_len; p += (int)eng.cfg.prefill_chunk) {
            int vl_c = 0;
            if (!eng.execute_prefill_chunk(0, sp_toks.data(), sp_ple.data(), p, sp_len, (int)eng.cfg.prefill_chunk, vl_c, &ids_c64, &log_c64)) return 1;
        }
        float sp_dl = std::fabs(log_sp8[0] - log_c64[0]);
        const float max_sp_dl = (eng.cfg.moe_quant == 2) ? 2.5f : 1.0f;
        if (ids_sp8[0] != ids_c64[0] || sp_dl > max_sp_dl) {
            fprintf(stderr, "[parity] FAIL SP=8 T=1024 vs chunked T=%lld prefill mismatch (sp8_id=%d c64_id=%d dlogit=%.6f)\n",
                    (long long)eng.cfg.prefill_chunk, ids_sp8[0], ids_c64[0], sp_dl);
            return 1;
        }
        fprintf(stderr, "[parity] PASS SP=8 T=1024 vs chunked T=%lld prefill exact top-1 (%d == %d, dlogit=%.6f)\n",
                (long long)eng.cfg.prefill_chunk, ids_sp8[0], ids_c64[0], sp_dl);
    }
    return 0;
}

static int run_throughput_bench(Qwen4TpuEngine &eng) {
    const int n_steps = eng.cli.bench_decode_steps;
    const int pf_len = (int)eng.cfg.prefill_chunk * 2; /* 128-token prompt */
    std::vector<int32_t> prompt((size_t)pf_len, 785);
    std::vector<int32_t> top_ids; std::vector<float> top_logits;

    if (eng.exe_prefill_short) {
        std::vector<int32_t> sp((size_t)std::min(25, eng.cli.short_prefill_chunk), 785);
        double s0 = 0.0, s1 = 0.0;
        if (!eng.prefill_prompt(0, sp, top_ids, top_logits, &s0)) return 1;
        if (!eng.prefill_prompt(0, sp, top_ids, top_logits, &s1)) return 1;
        fprintf(stderr, "[bench] Short Prefill (%zu toks, T=%d): cold=%.2f ms (%.1f tok/s) | warm=%.2f ms (%.1f tok/s)\n",
                sp.size(), eng.cli.short_prefill_chunk, s0 * 1000.0, (double)sp.size() / s0,
                s1 * 1000.0, (double)sp.size() / s1);
    }

    /* Warmup prefill + cold/warm TTFT (128, 1024, 2048 WY prefill ladder) */
    double pf_cold = 0.0, pf_warm = 0.0;
    if (!eng.prefill_prompt(0, prompt, top_ids, top_logits, &pf_cold)) return 1;
    if (!eng.prefill_prompt(0, prompt, top_ids, top_logits, &pf_warm)) return 1;
    fprintf(stderr, "[bench] Prefill (%d toks): cold=%.2f ms (%.1f tok/s) | warm=%.2f ms (%.1f tok/s)\n",
            pf_len, pf_cold * 1000.0, (double)pf_len / pf_cold,
            pf_warm * 1000.0, (double)pf_len / pf_warm);

    int wy_lens[4] = { 1024, 2048, 4096, 16384 };
    for (int wi = 0; wi < 4; wi++) {
        int wl = wy_lens[wi];
        if (wl >= (int)eng.cfg.max_ctx - 2) continue;
        std::vector<int32_t> wp((size_t)wl, 785);
        for (int i = 0; i < wl; i++) wp[(size_t)i] = 700 + (i % 511);
        double wc = 0.0, ww = 0.0;
        if (!eng.prefill_prompt(0, wp, top_ids, top_logits, &wc)) return 1;
        if (!eng.prefill_prompt(0, wp, top_ids, top_logits, &ww)) return 1;
        fprintf(stderr, "[bench] WY Prefill pp%d (%d toks, long_T=%d): cold=%.2f ms (%.1f tok/s) | warm=%.2f ms (%.1f tok/s)\n",
                wl, wl, eng.cli.long_prefill_chunk,
                wc * 1000.0, (double)wl / wc, ww * 1000.0, (double)wl / ww);
    }

    int batches[8] = { 1, 4, 8, 16, 32, 64, 128, 256 };
    for (int bi = 0; bi < 8; bi++) {
        int B = batches[bi];
        if (B > (int)eng.cfg.max_slots || !eng.executable_for_batch(B)) continue;
        for (int s = 0; s < B; s++) {
            if (!eng.prefill_prompt(s, prompt, top_ids, top_logits)) return 1;
        }
        int32_t cur[256], p1[256], p2[256], pos[256];
        for (int s = 0; s < B; s++) { cur[s] = top_ids[0]; p1[s] = prompt.back(); p2[s] = prompt[pf_len - 2]; pos[s] = pf_len; }
        /* 2 warmup decode steps */
        for (int w = 0; w < 2; w++) {
            if (!eng.decode_step_batch(B, 0, cur, p1, p2, pos, top_ids, top_logits, nullptr, nullptr, nullptr, false)) return 1;
            for (int s = 0; s < B; s++) { p2[s] = p1[s]; p1[s] = cur[s]; cur[s] = top_ids[(size_t)s * eng.cfg.out_topk]; pos[s]++; }
        }
        double t0 = now_sec();
        for (int st = 0; st < n_steps; st++) {
            if (!eng.decode_step_batch(B, 0, cur, p1, p2, pos, top_ids, top_logits, nullptr, nullptr, nullptr, false)) return 1;
            for (int s = 0; s < B; s++) { p2[s] = p1[s]; p1[s] = cur[s]; cur[s] = top_ids[(size_t)s * eng.cfg.out_topk]; pos[s]++; }
        }
        double el = now_sec() - t0;
        double per_user = (double)n_steps / el;
        double agg_tps = (double)(n_steps * B) / el;
        double usd_per_1m = (eng.cli.tpu_hourly_usd / 3600.0) * (1000000.0 / agg_tps);
        int64_t hu = 0, hl = 0;
        eng.flush_deferred_garbage();
        (void)pt_device_memory_stats(0, &hu, &hl);
        fprintf(stderr, "[bench] Decode B=%d (%d steps): %.2f ms/step | %.1f tok/s/user | %.1f agg tok/s | $%.3f / 1M out tok (@ $%.2f/hr) | HBM=%.2f/%.2f GiB\n",
                B, n_steps, (el * 1000.0) / n_steps, per_user, agg_tps, usd_per_1m, eng.cli.tpu_hourly_usd,
                (double)hu / 1073741824.0, (double)hl / 1073741824.0);
    }

    /* IE-19 Speculative Decoding Benchmark: B=1,2,4 (MTP K=2/3 + N-gram K=3) + HBM leak check */
    if (eng.spec_slots > 0 && eng.executable_for_verify(1, 2) != nullptr) {
        const char *code_prompt =
            "Below is a C file implementing a ring buffer. Rewrite the exact same ring buffer with an added `ring_peek` function while preserving every comment and field name:\n"
            "typedef struct {\n"
            "    int *data;\n"
            "    int capacity;\n"
            "    int head;\n"
            "    int tail;\n"
            "    int count;\n"
            "} RingBuffer;\n"
            "static int ring_push(RingBuffer *rb, int val) {\n"
            "    if (!rb || rb->count >= rb->capacity) return -1;\n"
            "    rb->data[rb->tail] = val;\n"
            "    rb->tail = (rb->tail + 1) % rb->capacity;\n"
            "    rb->count++;\n"
            "    return 0;\n"
            "}\n"
            "static int ring_pop(RingBuffer *rb, int *out) {\n"
            "    if (!rb || !out || rb->count <= 0) return -1;\n"
            "    *out = rb->data[rb->head];\n"
            "    rb->head = (rb->head + 1) % rb->capacity;\n"
            "    rb->count--;\n"
            "    return 0;\n"
            "}\n"
            "Rewritten C code:\n"
            "typedef struct {\n";
        int32_t *cp_ids = nullptr; size_t cp_len = 0;
        if (qwen4_tokenize_segment_alloc(&eng.tok, code_prompt, strlen(code_prompt), 1, &cp_ids, &cp_len) == QWEN4_OK && cp_ids && cp_len >= 8) {
            std::vector<int32_t> cpseq(cp_ids, cp_ids + cp_len);
            free(cp_ids);
            const int K_out = (int)eng.cfg.out_topk;
            int64_t hbm_before = 0, hbm_lim = 0;
            eng.flush_deferred_garbage();
            (void)pt_device_memory_stats(0, &hbm_before, &hbm_lim);

            /* 0. RC-08: TP=8 DFlash2 B=8 (K=7 draft tokens) parallel block drafter at B=1 */
            if (eng.has_dflash && eng.exe_dflash_draft_b1 != nullptr && eng.executable_for_verify(1, 7) != nullptr) {
                if (!eng.prefill_prompt(0, cpseq, top_ids, top_logits)) return 1;
                int32_t dcur = top_ids[0], dp1 = cpseq.back(), dp2 = cpseq[cpseq.size() - 2], dpos = (int32_t)cpseq.size();
                int32_t dmin_v = 0;
                std::vector<int32_t> df_ftoks = cpseq;
                TpuSlotNgramDrafter df_ng;
                df_ng.ingest(df_ftoks);
                auto run_df_round = [&](int &em_tot, int &acc_tot, int &dr_tot) -> bool {
                    int32_t dt[7] = {0}, seeds[7] = {0}, ac[1] = {0};
                    int n_seed = df_ng.draft(df_ftoks, dcur, 7, seeds);
                    coax_t_TpuSpecDecision sdec = tpu_q4_select_spec_mode_v2(1, 700, n_seed > 0, false, true, n_seed);
                    if (sdec.source == COAX_TpuSpecSource_dflash2) {
                        if (!eng.dflash_draft_b1(0, dcur, dpos, dmin_v, seeds, n_seed, dt)) return false;
                    } else {
                        for (int i = 0; i < 7; i++) dt[i] = seeds[i];
                    }
                    if (!eng.verify_step_batch(1, 0, 7, &dcur, &dp1, &dp2, &dpos, dt, top_ids, top_logits, ac, nullptr, nullptr, nullptr, false)) return false;
                    int a = ac[0];
                    if (!eng.commit_last_ver_dflash_kv(0, dpos, a + 1)) return false;
                    int32_t bonus = top_ids[(size_t)a * K_out];
                    int32_t cand[8] = {0};
                    for (int i = 0; i < 7; i++) cand[i] = dt[i];
                    cand[a] = bonus;
                    int n_em = a + 1;
                    df_ftoks.push_back(dcur);
                    for (int i = 0; i + 1 < n_em; i++) df_ftoks.push_back(cand[i]);
                    df_ng.ingest(df_ftoks);
                    int32_t adv[12] = { dp2, dp1, dcur, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
                    for (int i = 0; i < n_em; i++) adv[3 + i] = cand[i];
                    dp2 = adv[n_em]; dp1 = adv[n_em + 1]; dcur = adv[n_em + 2];
                    dpos += n_em;
                    em_tot += n_em; acc_tot += a; dr_tot += 7;
                    return true;
                };
                int w_em = 0, w_ac = 0, w_dr = 0;
                for (int w = 0; w < 2; w++) { if (!run_df_round(w_em, w_ac, w_dr)) return 1; }
                int64_t hu_w0 = 0, hl_w0 = 0;
                eng.flush_deferred_garbage();
                (void)pt_device_memory_stats(0, &hu_w0, &hl_w0);
                int n_rounds = std::max(16, n_steps / 2);
                int em_tot = 0, acc_tot = 0, dr_tot = 0;
                double t0 = now_sec();
                for (int r = 0; r < n_rounds; r++) {
                    if (dpos + 10 >= (int32_t)eng.cfg.max_ctx) {
                        if (!eng.prefill_prompt(0, cpseq, top_ids, top_logits)) return 1;
                        dcur = top_ids[0]; dp1 = cpseq.back(); dp2 = cpseq[cpseq.size() - 2]; dpos = (int32_t)cpseq.size(); dmin_v = 0;
                    }
                    if (!run_df_round(em_tot, acc_tot, dr_tot)) return 1;
                }
                double el = now_sec() - t0;
                int64_t hu = 0, hl = 0;
                eng.flush_deferred_garbage();
                (void)pt_device_memory_stats(0, &hu, &hl);
                fprintf(stderr, "[bench-spec] DFlash2 K=7 B=1 (%d rounds): %.2f ms/round | %.2f tok/round (accept=%.1f%%) | %.1f tok/s/user | %.1f agg tok/s | HBM=%.3f/%.2f GiB (steady_delta=%+.4f GiB)\n",
                        n_rounds, (el * 1000.0) / n_rounds,
                        (double)em_tot / (double)n_rounds,
                        dr_tot > 0 ? 100.0 * (double)acc_tot / (double)dr_tot : 0.0,
                        (double)em_tot / el, (double)em_tot / el,
                        (double)hu / 1073741824.0, (double)hl / 1073741824.0,
                        (double)(hu - hu_w0) / 1073741824.0);
            }

            /* 1. MTP K=2 & K=3 at B=1,2,4 */
            struct SpecCase { int B; int K; bool use_mtp; const char *name; };
            SpecCase cases[6] = {
                { 1, 2, true,  "MTP K=2" },
                { 1, 3, true,  "MTP K=3" },
                { 2, 2, true,  "MTP K=2" },
                { 4, 2, true,  "MTP K=2" },
                { 1, 3, false, "N-gram+MTP K=3" },
                { 4, 2, false, "N-gram+MTP K=2" }
            };
            for (int ci = 0; ci < 6; ci++) {
                int sB = cases[ci].B, sK = cases[ci].K;
                if (sB > eng.spec_slots || !eng.executable_for_verify(sB, sK)) continue;
                if (cases[ci].use_mtp && (!eng.has_mtp || !eng.executable_for_mtp_draft(sB, sK))) continue;

                int32_t cur[4], p1[4], p2[4], pos[4], mpos[4], mkvs[4];
                std::vector<std::vector<int32_t>> ftoks((size_t)sB);
                std::vector<TpuSlotNgramDrafter> ngs((size_t)sB);
                for (int b = 0; b < sB; b++) {
                    if (!eng.prefill_prompt(b, cpseq, top_ids, top_logits)) return 1;
                    cur[b] = top_ids[0];
                    p1[b] = cpseq.back();
                    p2[b] = cpseq[cpseq.size() - 2];
                    pos[b] = (int32_t)cpseq.size();
                    mpos[b] = (int32_t)cpseq.size() - 1;
                    mkvs[b] = 0;
                    ftoks[(size_t)b] = cpseq;
                    ngs[(size_t)b].ingest(ftoks[(size_t)b]);
                }

                auto run_round = [&](int &out_emitted_tot, int &out_acc_tot, int &out_dr_tot, int &out_ng_hits) -> bool {
                    int32_t dt[12] = {0};
                    bool did_ng = false;
                    if (!cases[ci].use_mtp) {
                        bool all_hit = true;
                        for (int b = 0; b < sB; b++) {
                            int g = ngs[(size_t)b].draft(ftoks[(size_t)b], cur[b], sK, dt + b * sK);
                            if (g < sK) all_hit = false;
                        }
                        if (all_hit) { did_ng = true; out_ng_hits++; }
                    }
                    if (!did_ng) {
                        if (eng.has_mtp && eng.executable_for_mtp_draft(sB, sK)) {
                            if (!eng.mtp_draft_batch(sB, 0, sK, cur, mpos, mkvs, dt)) return false;
                        } else {
                            for (int i = 0; i < sB * sK; i++) dt[i] = 0;
                        }
                    }
                    int32_t ac[4] = {0};
                    if (!eng.verify_step_batch(sB, 0, sK, cur, p1, p2, pos, dt, top_ids, top_logits, ac)) return false;
                    const int T_v = sK + 1;
                    for (int b = 0; b < sB; b++) {
                        int a = ac[b];
                        int32_t bonus = top_ids[((size_t)b * T_v + (size_t)a) * K_out];
                        int32_t cand[4] = { dt[b * sK], sK > 1 ? dt[b * sK + 1] : 0, sK > 2 ? dt[b * sK + 2] : 0, bonus };
                        cand[a] = bonus;
                        int n_em = a + 1;
                        ftoks[(size_t)b].push_back(cur[b]);
                        for (int i = 0; i + 1 < n_em; i++) ftoks[(size_t)b].push_back(cand[i]);
                        ngs[(size_t)b].ingest(ftoks[(size_t)b]);
                        int32_t adv[8] = { p2[b], p1[b], cur[b], 0, 0, 0, 0, 0 };
                        for (int i = 0; i < n_em; i++) adv[3 + i] = cand[i];
                        p2[b] = adv[n_em]; p1[b] = adv[n_em + 1]; cur[b] = adv[n_em + 2];
                        pos[b] += n_em;
                        mpos[b] = pos[b] - 1;
                        if (did_ng) mkvs[b] = mpos[b];
                        out_emitted_tot += n_em;
                        out_acc_tot += a;
                        out_dr_tot += sK;
                    }
                    return true;
                };

                /* 2 warmup rounds, then measure steady-state HBM before timed rounds */
                int w_em = 0, w_acc = 0, w_dr = 0, w_ng = 0;
                for (int w = 0; w < 2; w++) { if (!run_round(w_em, w_acc, w_dr, w_ng)) return 1; }
                int64_t hu_w0 = 0, hl_w0 = 0;
                eng.flush_deferred_garbage();
                (void)pt_device_memory_stats(0, &hu_w0, &hl_w0);

                int n_rounds = std::max(16, n_steps / 2);
                int em_tot = 0, acc_tot = 0, dr_tot = 0, ng_hits = 0;
                double t0 = now_sec();
                for (int r = 0; r < n_rounds; r++) {
                    if (!run_round(em_tot, acc_tot, dr_tot, ng_hits)) return 1;
                }
                double el = now_sec() - t0;
                double per_user_tps = ((double)em_tot / (double)sB) / el;
                double agg_tps = (double)em_tot / el;
                double accept_pct = dr_tot > 0 ? 100.0 * (double)acc_tot / (double)dr_tot : 0.0;
                double mean_em = (double)em_tot / (double)(n_rounds * sB);
                int64_t hu = 0, hl = 0;
                eng.flush_deferred_garbage();
                (void)pt_device_memory_stats(0, &hu, &hl);
                fprintf(stderr, "[bench-spec] %s B=%d (%d rounds, ng_hits=%d): %.2f ms/round | %.2f tok/round (accept=%.1f%%) | %.1f tok/s/user | %.1f agg tok/s | HBM=%.3f/%.2f GiB (steady_delta=%+.4f GiB)\n",
                        cases[ci].name, sB, n_rounds, ng_hits, (el * 1000.0) / n_rounds,
                        mean_em, accept_pct, per_user_tps, agg_tps,
                        (double)hu / 1073741824.0, (double)hl / 1073741824.0,
                        (double)(hu - hu_w0) / 1073741824.0);
            }
            int64_t hbm_after = 0;
            eng.flush_deferred_garbage();
            (void)pt_device_memory_stats(0, &hbm_after, &hbm_lim);
            fprintf(stderr, "[bench-spec] HBM end=%.3f/%.2f GiB (init_warmup_delta=%+.4f GiB)\n",
                    (double)hbm_after / 1073741824.0, (double)hbm_lim / 1073741824.0,
                    (double)(hbm_after - hbm_before) / 1073741824.0);
        } else {
            free(cp_ids);
        }
    }
    return 0;
}

static void print_usage() {
    fprintf(stderr,
        "usage: psionic-qwen4-tpu-serve --model-dir DIR [options]\n"
        "  --model-dir DIR        Qwen4-35B-A3B BF16 safetensors directory\n"
        "  --tokenizer PATH       Path to tiktoken.model (default: <model-dir>/tiktoken.model)\n"
        "  --lora PATH            PEFT adapter dir or adapter_model.safetensors (fused FP32->BF16)\n"
        "  --lora-scale F         Override LoRA scale (default: auto from adapter_config.json)\n"
        "  --cache-dir DIR        Serialized PJRT executable disk cache (default: /mnt/q4/pjrt_cache)\n"
        "  --host IP              Bind host (default: 0.0.0.0)\n"
        "  --port PORT            Bind port (default: 8080)\n"
        "  --model-name NAME      Served OpenAI model ID (default: qwen4-35b-a3b)\n"
        "  --max-slots N          Resident concurrent batch slots 1..256 (default: 32)\n"
        "  --prefill-chunk N      Standard prefill chunk length (default: 64)\n"
        "  --short-prefill-chunk N Short prefill bucket length, 0=off (default: 32)\n"
        "  --long-prefill-chunk N Idle WY prefill bucket length, -1=auto 1024/2048, 0=off (default: auto)\n"
        "  --batched-prefill-max N Max prompt tokens for unified batched step-prefill, 0=off (default: 48)\n"
        "  --max-ctx N            QSA KV cache capacity per slot (default: 4096)\n"
        "  --think-budget N       Default max <think> tokens before graceful \\n</think>\\n\\n, 0=off (default: 0)\n"
        "  --think-budget-wrapup  Inject Qwen ThinkingBudgetProcessor graceful wrap-up sentence before </think>\n"
        "  --think-budget-low N   Effort=low <think> token cap override (default: 0)\n"
        "  --think-budget-med N   Effort=medium <think> token cap override (default: 0)\n"
        "  --think-budget-high N  Effort=high/xhigh <think> token cap override (default: 0)\n"
        "  --moe-int8 / --no-moe-int8 Symmetric INT8 MoE weights + per-row f32 scales (default: on)\n"
        "  --weight-quant MODE    Weight precision: moe-int8 | int8 | moe-int4 | fp8 | bf16 | nvfp4\n"
        "  --nvfp4-scales PATH    Clean-room STEM activation-calibrated NVFP4 scales binary (Q4NVFP4S)\n"
        "  --nvfp4-model-dir DIR  Exact ModelOpt NVFP4 safetensors shard directory (RadixArk/Qwen4-35B-A3B-NVFP4)\n"
        "  --moe-dense-min-n N    Token-compacted bucketed MoE threshold N, 0=off (default: 8)\n"
        "  --tp-attn / --no-tp-attn TP=8 head-sharded GDN + QSA weights & state (default: on)\n"
        "  --kv-tile N            Online-softmax KV tile length, 0=full CTX (default: 512)\n"
        "  --prefix-g1-slots N    On-device HBM G1 salted prefix ring slots, 0=off (default: 8)\n"
        "  --prefix-g2-mb N       Host RAM G2 salted prefix LRU budget in MiB, 0=off (default: 131072)\n"
        "  --prefix-ttl-sec N     Salted prefix snapshot TTL in seconds, 0=off (default: 0; 900 under --zdr)\n"
        "  --zdr                  Zero-data-retention mode: enforce TTL + explicit_bzero on eviction/shutdown\n"
        "  --lora-bank-k N        Dynamic per-slot LoRA cartridge bank size K_max (0=off, 2..16; default: 8)\n"
        "  --lora-bank-rank N     Dynamic LoRA bank rank R (0=auto 32/64, 4..128; default: 0)\n"
        "  --lora-cartridge N=P   Preload dynamic LoRA cartridge NAME=PATH into bank slot 1..K-1 (repeatable)\n"
        "  --metrics-token TOK    Bearer token for non-loopback GET /metrics (or PSIONIC_METRICS_TOKEN)\n"
        "  --supervisor-status P  Path to oa-tpu-mode-supervisor status JSON\n"
        "  --enable-exec-vm       Enable OO-06 inline <exec_call> exec-vm-v1 deterministic decode loop\n"
        "  --exec-vm-fuel-max N   Max exec-vm-v1 instruction fuel per call (default: 4096)\n"
        "  --exec-modules-dir DIR Directory of Class-E exec-vm-v1 F64 safetensors modules\n"
        "  --spec-mode MODE       Speculative decoding mode: auto | dflash2 | mtp | ngram | off (default: auto)\n"
        "  --drafter MODE         Alias for --spec-mode (auto | dflash2 | mtp | ngram | off)\n"
        "  --dflash-dir DIR       Path to Qwen4-35B-A3B-Dflash2 safetensors dir (default: auto <model-dir>/../dflash2)\n"
        "  --no-dflash            Disable DFlash2 parallel block drafter loading\n"
        "  --spec-max-slots N     Max batch size B for speculation 0..4 (default: 4; strict K=0 above)\n"
        "  --spec-k N             Default MTP draft count K 1..3 (default: 2; DFlash2 uses K=7 at B=1)\n"
        "  --enable-v2-interleave Enable IE-20 V2 single-process zero-flip co-resident SERVE+TRAIN interleaving\n"
        "  --v2-train-seq-len N   V2 background training micro-step sequence length 4..128 (default: 32)\n"
        "  --v2-cooldown-ms N     V2 idle cooldown after serve turn in ms 0..60000 (default: 250)\n"
        "  --v2-hbm-floor-mb N    V2 free HBM safety floor per chip in MiB (default: 1024)\n"
        "  --v2-lr F              V2 surgical L11-L24 LoRA AdamW learning rate (default: 1e-4)\n"
        "  --v2-train-data PATH   Optional text/JSONL corpus for V2 background micro-steps\n"
        "  --v2-checkpoint-dir D  Optional directory for async background resume_state.bin flushes\n"
        "  --v2-checkpoint-every N Async checkpoint flush cadence in steps (default: 25)\n"
        "  --v2-quarantine-ed25519-pk HEX 64-hex Ed25519 pubkey required for POST /v1/v2/promote (#1255)\n"
        "  --v2-quarantine-mldsa65-pk HEX 3904-hex ML-DSA-65 pubkey required for POST /v1/v2/promote (#1255)\n"
        "  --v2-quarantine-mldsa65-pk-file F Path to ML-DSA-65 pubkey hex file for POST /v1/v2/promote\n"
        "  --tpu-hourly-usd F     TPU $/hr for bench cost table (default: 11.33)\n"
        "  --verify-parity        Run greedy parity check on 'The capital of France is'\n"
        "  --verify-oaci HOST:PORT Run zero-Python cryptographic OACI v1 + IR7 live probe against server\n"
        "  --bench                Run B=1..max_slots throughput benchmark and exit\n"
        "  --bench-steps N        Decode steps per batch size in --bench (default: 64)\n");
}
#endif

static bool parse_serve_cli(int argc, char **argv, ServeCliConfig &cli, bool &show_help) {
    show_help = false;
    for (int i = 1; i < argc; i++) {
        auto need = [&](const char *flag, bool &ok) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", flag); ok = false; return ""; }
            ok = true;
            return argv[++i];
        };
        bool ok = true;
        if (strcmp(argv[i], "--model-dir") == 0) { cli.model_dir = need("--model-dir", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--tokenizer") == 0) { cli.tokenizer_path = need("--tokenizer", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--lora") == 0) { cli.lora_path = need("--lora", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--lora-scale") == 0) { const char *v = need("--lora-scale", ok); if (!ok) return false; cli.lora_scale = strtod(v, nullptr); }
        else if (strcmp(argv[i], "--cache-dir") == 0) { cli.cache_dir = need("--cache-dir", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--host") == 0) { cli.host = need("--host", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--port") == 0) { const char *v = need("--port", ok); if (!ok) return false; cli.port = atoi(v); }
        else if (strcmp(argv[i], "--model-name") == 0) { cli.served_model_name = need("--model-name", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--max-slots") == 0) { const char *v = need("--max-slots", ok); if (!ok) return false; cli.max_slots = atoi(v); }
        else if (strcmp(argv[i], "--prefill-chunk") == 0) { const char *v = need("--prefill-chunk", ok); if (!ok) return false; cli.prefill_chunk = atoi(v); }
        else if (strcmp(argv[i], "--short-prefill-chunk") == 0) { const char *v = need("--short-prefill-chunk", ok); if (!ok) return false; cli.short_prefill_chunk = atoi(v); }
        else if (strcmp(argv[i], "--long-prefill-chunk") == 0) { const char *v = need("--long-prefill-chunk", ok); if (!ok) return false; cli.long_prefill_chunk = atoi(v); }
        else if (strcmp(argv[i], "--batched-prefill-max") == 0) { const char *v = need("--batched-prefill-max", ok); if (!ok) return false; cli.batched_prefill_max_toks = atoi(v); }
        else if (strcmp(argv[i], "--max-ctx") == 0) { const char *v = need("--max-ctx", ok); if (!ok) return false; cli.max_ctx = atoi(v); }
        else if (strcmp(argv[i], "--think-budget") == 0) { const char *v = need("--think-budget", ok); if (!ok) return false; cli.think_budget = atoi(v); }
        else if (strcmp(argv[i], "--think-budget-low") == 0) { const char *v = need("--think-budget-low", ok); if (!ok) return false; cli.think_budget_low = atoi(v); }
        else if (strcmp(argv[i], "--think-budget-med") == 0) { const char *v = need("--think-budget-med", ok); if (!ok) return false; cli.think_budget_med = atoi(v); }
        else if (strcmp(argv[i], "--think-budget-wrapup") == 0) cli.think_budget_wrapup = true;
        else if (strcmp(argv[i], "--no-think-budget-wrapup") == 0) cli.think_budget_wrapup = false;
        else if (strcmp(argv[i], "--loop-guard") == 0) cli.loop_guard = true;
        else if (strcmp(argv[i], "--no-loop-guard") == 0) cli.loop_guard = false;
        else if (strcmp(argv[i], "--think-budget-high") == 0) { const char *v = need("--think-budget-high", ok); if (!ok) return false; cli.think_budget_high = atoi(v); }
        else if (strcmp(argv[i], "--moe-int8") == 0) { cli.moe_int8 = true; cli.weight_quant = "moe-int8"; }
        else if (strcmp(argv[i], "--no-moe-int8") == 0) { cli.moe_int8 = false; cli.weight_quant = "bf16"; }
        else if (strcmp(argv[i], "--weight-quant") == 0) {
            cli.weight_quant = need("--weight-quant", ok);
            if (!ok) return false;
            if (cli.weight_quant != "moe-int8" && cli.weight_quant != "int8" &&
                cli.weight_quant != "moe-int4" && cli.weight_quant != "int4" &&
                cli.weight_quant != "fp8" && cli.weight_quant != "moe-fp8" &&
                cli.weight_quant != "bf16" && cli.weight_quant != "nvfp4") {
                fprintf(stderr, "invalid --weight-quant: %s (expected moe-int8|int8|moe-int4|fp8|bf16|nvfp4)\n", cli.weight_quant.c_str());
                return false;
            }
            cli.moe_int8 = (cli.weight_quant == "moe-int8" || cli.weight_quant == "int8");
        }
        else if (strcmp(argv[i], "--nvfp4-scales") == 0) { cli.nvfp4_scales_path = need("--nvfp4-scales", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--nvfp4-model-dir") == 0) { cli.nvfp4_model_dir = need("--nvfp4-model-dir", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--nvfp4-gptq-scale") == 0) {
            const char *v = need("--nvfp4-gptq-scale", ok); if (!ok) return false;
            cli.nvfp4_gptq_scale = strtof(v, nullptr);
            if (!std::isfinite(cli.nvfp4_gptq_scale) || cli.nvfp4_gptq_scale < 0.0f || cli.nvfp4_gptq_scale > 1.0f) return false;
        }
        else if (strcmp(argv[i], "--nvfp4-dn-gptq-scale") == 0) {
            const char *v = need("--nvfp4-dn-gptq-scale", ok); if (!ok) return false;
            cli.nvfp4_dn_gptq_scale = strtof(v, nullptr);
            if (!std::isfinite(cli.nvfp4_dn_gptq_scale) || cli.nvfp4_dn_gptq_scale < 0.0f || cli.nvfp4_dn_gptq_scale > 1.0f) return false;
        }
        else if (strcmp(argv[i], "--moe-dense-min-n") == 0) { const char *v = need("--moe-dense-min-n", ok); if (!ok) return false; cli.moe_dense_min_n = atoi(v); }
        else if (strcmp(argv[i], "--tp-attn") == 0) cli.tp_attn = true;
        else if (strcmp(argv[i], "--no-tp-attn") == 0) cli.tp_attn = false;
        else if (strcmp(argv[i], "--kv-tile") == 0) { const char *v = need("--kv-tile", ok); if (!ok) return false; cli.kv_tile = atoi(v); }
        else if (strcmp(argv[i], "--prefix-g1-slots") == 0) { const char *v = need("--prefix-g1-slots", ok); if (!ok) return false; cli.prefix_g1_slots = atoi(v); }
        else if (strcmp(argv[i], "--prefix-g2-mb") == 0) { const char *v = need("--prefix-g2-mb", ok); if (!ok) return false; cli.prefix_g2_mb = strtoll(v, nullptr, 10); }
        else if (strcmp(argv[i], "--prefix-ttl-sec") == 0) { const char *v = need("--prefix-ttl-sec", ok); if (!ok) return false; cli.prefix_ttl_sec = atoi(v); }
        else if (strcmp(argv[i], "--zdr") == 0) cli.zdr_mode = true;
        else if (strcmp(argv[i], "--lora-bank-k") == 0) { const char *v = need("--lora-bank-k", ok); if (!ok) return false; cli.lora_bank_k = atoi(v); }
        else if (strcmp(argv[i], "--lora-bank-rank") == 0) { const char *v = need("--lora-bank-rank", ok); if (!ok) return false; cli.lora_bank_rank = atoi(v); }
        else if (strcmp(argv[i], "--lora-cartridge") == 0) {
            const char *v = need("--lora-cartridge", ok); if (!ok) return false;
            std::string s(v);
            size_t eq = s.find('=');
            if (eq == std::string::npos || eq == 0) {
                fprintf(stderr, "invalid --lora-cartridge (expected NAME=PATH): %s\n", v);
                return false;
            }
            cli.lora_cartridges.emplace_back(s.substr(0, eq), s.substr(eq + 1));
        }
        else if (strcmp(argv[i], "--metrics-token") == 0) { cli.metrics_token = need("--metrics-token", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--supervisor-status") == 0) { cli.supervisor_status_json = need("--supervisor-status", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--enable-exec-vm") == 0) cli.enable_exec_vm = true;
        else if (strcmp(argv[i], "--exec-vm-fuel-max") == 0) { const char *v = need("--exec-vm-fuel-max", ok); if (!ok) return false; cli.exec_vm_fuel_max = atoi(v); }
        else if (strcmp(argv[i], "--exec-modules-dir") == 0) { cli.exec_modules_dir = need("--exec-modules-dir", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--spec-mode") == 0 || strcmp(argv[i], "--drafter") == 0) {
            const char *fl = argv[i];
            cli.spec_mode = need(fl, ok);
            if (!ok) return false;
            if (cli.spec_mode != "auto" && cli.spec_mode != "dflash2" && cli.spec_mode != "dflash" &&
                cli.spec_mode != "mtp" && cli.spec_mode != "ngram" && cli.spec_mode != "off") {
                fprintf(stderr, "invalid %s: %s (expected auto|dflash2|mtp|ngram|off)\n", fl, cli.spec_mode.c_str());
                return false;
            }
            if (cli.spec_mode == "dflash") cli.spec_mode = "dflash2";
        }
        else if (strcmp(argv[i], "--dflash-dir") == 0) { cli.dflash_dir = need("--dflash-dir", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--no-dflash") == 0) cli.no_dflash = true;
        else if (strcmp(argv[i], "--spec-max-slots") == 0) {
            const char *v = need("--spec-max-slots", ok);
            if (!ok) return false;
            cli.spec_max_slots = atoi(v);
            if (cli.spec_max_slots < 0 || cli.spec_max_slots > 4) {
                fprintf(stderr, "invalid --spec-max-slots: %d (expected 0..4)\n", cli.spec_max_slots);
                return false;
            }
        }
        else if (strcmp(argv[i], "--spec-k") == 0) {
            const char *v = need("--spec-k", ok);
            if (!ok) return false;
            cli.spec_k = atoi(v);
            if (cli.spec_k < 1 || cli.spec_k > 3) {
                fprintf(stderr, "invalid --spec-k: %d (expected 1..3)\n", cli.spec_k);
                return false;
            }
        }
        else if (strcmp(argv[i], "--enable-v2-interleave") == 0) cli.enable_v2_interleave = true;
        else if (strcmp(argv[i], "--v2-train-seq-len") == 0) {
            const char *v = need("--v2-train-seq-len", ok); if (!ok) return false;
            cli.v2_train_seq_len = atoi(v);
            if (cli.v2_train_seq_len < 4 || cli.v2_train_seq_len > 128) {
                fprintf(stderr, "invalid --v2-train-seq-len: %d (expected 4..128)\n", cli.v2_train_seq_len);
                return false;
            }
        }
        else if (strcmp(argv[i], "--v2-cooldown-ms") == 0) {
            const char *v = need("--v2-cooldown-ms", ok); if (!ok) return false;
            cli.v2_cooldown_ms = strtoll(v, nullptr, 10);
            if (cli.v2_cooldown_ms < 0 || cli.v2_cooldown_ms > 60000) {
                fprintf(stderr, "invalid --v2-cooldown-ms: %lld (expected 0..60000)\n", (long long)cli.v2_cooldown_ms);
                return false;
            }
        }
        else if (strcmp(argv[i], "--v2-hbm-floor-mb") == 0) {
            const char *v = need("--v2-hbm-floor-mb", ok); if (!ok) return false;
            cli.v2_hbm_floor_mb = strtoll(v, nullptr, 10);
            if (cli.v2_hbm_floor_mb < 0) {
                fprintf(stderr, "invalid --v2-hbm-floor-mb: %lld (expected >= 0)\n", (long long)cli.v2_hbm_floor_mb);
                return false;
            }
        }
        else if (strcmp(argv[i], "--v2-lr") == 0) {
            const char *v = need("--v2-lr", ok); if (!ok) return false;
            cli.v2_lr = strtod(v, nullptr);
            if (!(cli.v2_lr > 0.0) || cli.v2_lr > 1.0) {
                fprintf(stderr, "invalid --v2-lr: %g (expected (0, 1])\n", cli.v2_lr);
                return false;
            }
        }
        else if (strcmp(argv[i], "--v2-train-data") == 0) { cli.v2_train_data = need("--v2-train-data", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--v2-checkpoint-dir") == 0) { cli.v2_checkpoint_dir = need("--v2-checkpoint-dir", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--v2-checkpoint-every") == 0) {
            const char *v = need("--v2-checkpoint-every", ok); if (!ok) return false;
            cli.v2_checkpoint_every = atoi(v);
            if (cli.v2_checkpoint_every < 1) {
                fprintf(stderr, "invalid --v2-checkpoint-every: %d (expected >= 1)\n", cli.v2_checkpoint_every);
                return false;
            }
        }
        else if (strcmp(argv[i], "--v2-quarantine-ed25519-pk") == 0) {
            cli.v2_quarantine_ed25519_pk_hex = need("--v2-quarantine-ed25519-pk", ok);
            if (!ok) return false;
        }
        else if (strcmp(argv[i], "--v2-quarantine-mldsa65-pk") == 0) {
            cli.v2_quarantine_mldsa65_pk_hex = need("--v2-quarantine-mldsa65-pk", ok);
            if (!ok) return false;
        }
        else if (strcmp(argv[i], "--v2-quarantine-mldsa65-pk-file") == 0) {
            cli.v2_quarantine_mldsa65_pk_file = need("--v2-quarantine-mldsa65-pk-file", ok);
            if (!ok) return false;
        }
        else if (strcmp(argv[i], "--norm-add-one") == 0) { const char *v = need("--norm-add-one", ok); if (!ok) return false; cli.norm_add_one = atoi(v); }
        else if (strcmp(argv[i], "--tpu-hourly-usd") == 0) { const char *v = need("--tpu-hourly-usd", ok); if (!ok) return false; cli.tpu_hourly_usd = strtod(v, nullptr); }
        else if (strcmp(argv[i], "--verify-parity") == 0) cli.verify_parity = true;
        else if (strcmp(argv[i], "--verify-oaci") == 0) { cli.verify_oaci_addr = need("--verify-oaci", ok); if (!ok) return false; }
        else if (strcmp(argv[i], "--bench") == 0) cli.run_bench = true;
        else if (strcmp(argv[i], "--bench-steps") == 0) { const char *v = need("--bench-steps", ok); if (!ok) return false; cli.bench_decode_steps = atoi(v); }
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { show_help = true; return true; }
        else { fprintf(stderr, "unknown option: %s\n", argv[i]); return false; }
    }
    if (cli.enable_v2_interleave && cli.lora_bank_k < 2) {
        fprintf(stderr, "--enable-v2-interleave requires --lora-bank-k >= 2 (got %d)\n", cli.lora_bank_k);
        return false;
    }
    return true;
}

#ifndef PSIONIC_QWEN4_TPU_SERVE_NO_MAIN
static bool tpu_http_raw_call(const std::string &host, int port, const char *method, const char *path,
                              const char *extra_hdr, const std::string &body,
                              int &status_out, std::string &resp_body_out) {
    status_out = 0;
    resp_body_out.clear();
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    struct timeval tv{}; tv.tv_sec = 30; tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    struct sockaddr_in sin{};
    sin.sin_family = AF_INET;
    sin.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host.c_str(), &sin.sin_addr) != 1) { ::close(fd); return false; }
    if (connect(fd, (struct sockaddr *)&sin, sizeof(sin)) != 0) { ::close(fd); return false; }
    std::string req = std::string(method) + " " + path + " HTTP/1.1\r\nHost: " + host + ":" + std::to_string(port) + "\r\n";
    if (extra_hdr && *extra_hdr) req += extra_hdr;
    if (!body.empty()) {
        req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "Connection: close\r\n\r\n" + body;
    if (!send_all(fd, req.data(), req.size())) { ::close(fd); return false; }
    std::string raw;
    char buf[4096];
    while (true) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, (size_t)n);
    }
    ::close(fd);
    size_t he = raw.find("\r\n\r\n");
    if (he == std::string::npos) return false;
    size_t sp = raw.find(' ');
    if (sp == std::string::npos) return false;
    status_out = atoi(raw.c_str() + sp + 1);
    resp_body_out = raw.substr(he + 4);
    return true;
}

static int run_verify_oaci_live(const std::string &addr) {
    std::string host = "127.0.0.1";
    int port = 8080;
    size_t col = addr.find(':');
    if (col != std::string::npos) {
        if (col > 0) host = addr.substr(0, col);
        port = atoi(addr.c_str() + col + 1);
    } else if (!addr.empty()) {
        port = atoi(addr.c_str());
    }

    int st = 0;
    std::string keys_json;
    if (!tpu_http_raw_call(host, port, "GET", "/v1/oaci/keys", nullptr, "", st, keys_json) || st != 200) {
        fprintf(stderr, "[verify-oaci] FAIL GET /v1/oaci/keys status=%d\n", st);
        return 1;
    }
    std::string v, mmr_hex, lora_hex, ep_hex, rel_hex, kem768_b64, ortho_b64, sh_b64, p256_b64, bsig_b64, rvk_obj;
    if (!json_find_top_field(keys_json, "model_merkle_root", v)) { fprintf(stderr, "[verify-oaci] missing model_merkle_root\n"); return 1; }
    mmr_hex = unquote_json_str(v);
    bool has_lora = false;
    if (json_find_top_field(keys_json, "lora_sha256", v) && v != "null") { lora_hex = unquote_json_str(v); has_lora = !lora_hex.empty(); }
    if (json_find_top_field(keys_json, "endpoint_id_pk", v)) ep_hex = unquote_json_str(v);
    if (json_find_top_field(keys_json, "release_event_id", v)) rel_hex = unquote_json_str(v);
    if (json_find_top_field(keys_json, "oa3e_kem768_pk_b64", v)) kem768_b64 = unquote_json_str(v);
    if (json_find_top_field(keys_json, "oa3e_ortho_pk_b64", v)) ortho_b64 = unquote_json_str(v);
    if (json_find_top_field(keys_json, "receipt_sig_pk_b64", v)) p256_b64 = unquote_json_str(v);
    if (json_find_top_field(keys_json, "binding_signature_b64", v)) bsig_b64 = unquote_json_str(v);
    if (json_find_top_field(keys_json, "receipt_verifier_keys", rvk_obj) && json_find_top_field(rvk_obj, "shrincs_pk_b64", v)) {
        sh_b64 = unquote_json_str(v);
    }

    uint8_t kem768_pk[1300] = {0}, p256_pk[80] = {0}, sh_pk[48] = {0}, ep_pk[32] = {0}, rel_id[32] = {0}, mmr_b[32] = {0}, lora_b[32] = {0};
    std::vector<uint8_t> ortho_pk(9000, 0), bsig(5000, 0);
    size_t k768_n = 0, ortho_n = 0, p256_n = 0, sh_n = 0, bsig_n = 0;
    if (psionic_b64_decode_buf(kem768_b64.data(), kem768_b64.size(), kem768_pk, sizeof(kem768_pk), &k768_n) != 0 || k768_n != 1216 ||
        psionic_b64_decode_buf(ortho_b64.data(), ortho_b64.size(), ortho_pk.data(), ortho_pk.size(), &ortho_n) != 0 || ortho_n != 8837 ||
        psionic_b64_decode_buf(p256_b64.data(), p256_b64.size(), p256_pk, sizeof(p256_pk), &p256_n) != 0 || p256_n != 65 ||
        psionic_b64_decode_buf(sh_b64.data(), sh_b64.size(), sh_pk, sizeof(sh_pk), &sh_n) != 0 || sh_n != 32 ||
        psionic_b64_decode_buf(bsig_b64.data(), bsig_b64.size(), bsig.data(), bsig.size(), &bsig_n) != 0 || bsig_n == 0 ||
        psionic_hex_decode_exact(ep_hex.c_str(), ep_pk, 32u) != 0 ||
        psionic_hex_decode_exact(rel_hex.c_str(), rel_id, 32u) != 0 ||
        psionic_hex_decode_exact(mmr_hex.c_str(), mmr_b, 32u) != 0 ||
        (has_lora && psionic_hex_decode_exact(lora_hex.c_str(), lora_b, 32u) != 0)) {
        fprintf(stderr, "[verify-oaci] FAIL key decode from /v1/oaci/keys\n");
        return 1;
    }

    auto slh_ws = std::unique_ptr<coax_t_SlhDsaWork>(new coax_t_SlhDsaWork{});
    {
        coax_rv_u8 c_ep = { ep_pk, 32 }, c_kp = { kem768_pk, 1216 }, c_hw = { nullptr, 0 };
        coax_rv_u8 c_rl = { rel_id, 32 }, c_mm = { mmr_b, 32 }, c_lr = { lora_b, 32 };
        coax_v_t_SlhDsaWork c_ws = { slh_ws.get(), 1 };
        coax_rv_u8 c_spk = { sh_pk, 32 }, c_sig = { bsig.data(), (int64_t)bsig_n };
        if (!oaci_verify_binding_v2_shrincs(c_ep, c_kp, c_hw, c_rl, c_mm, c_lr, c_ws, c_spk, c_sig)) {
            fprintf(stderr, "[verify-oaci] FAIL SHRINCS binding_v2 signature verification\n");
            return 1;
        }
    }

    struct timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    int64_t now_ms = (int64_t)ts.tv_sec * 1000LL + (int64_t)(ts.tv_nsec / 1000000L);

    /* Probe 1: POST /v1/oaci/infer (JSON Tier-1 0x0201 + IR7 logit_commit_sha256 + P-256 receipt verify) */
    {
        std::string rid = "oaci-tpu-json-" + std::to_string((unsigned long long)now_ms);
        std::string lora_field = has_lora ? ("\"" + lora_hex + "\"") : "null";
        std::string aad = "{\"v\":\"openagents.oaci.v1\",\"request_id\":\"" + rid +
            "\",\"min_tier\":\"open\",\"model_merkle_root\":\"" + mmr_hex +
            "\",\"lora_sha256\":" + lora_field +
            ",\"max_tokens\":16,\"prompt_token_bound\":256,\"pad_bucket_bytes\":256,\"zdr_required\":true,"
            "\"issued_at_ms\":" + std::to_string(now_ms) + ",\"expires_at_ms\":" + std::to_string(now_ms + 60000) + "}";
        std::string plain = "{\"_oaci_bind\":{\"request_id\":\"" + rid + "\",\"model_merkle_root\":\"" + mmr_hex +
            "\",\"lora_sha256\":" + lora_field + ",\"max_tokens\":16,\"cache_policy\":\"memory_only\"},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2? Reply with the single digit.\"}],\"max_tokens\":16,\"temperature\":0}";
        uint8_t obj16[16] = {0}, rand88[88] = {0};
        psionic_csprng_bytes(obj16, sizeof(obj16));
        psionic_csprng_bytes(rand88, sizeof(rand88));
        std::vector<uint8_t> box(plain.size() + 4096u, 0);
        coax_t_OaciSessionKeys cli_k{};
        coax_rv_u8 c_pub = { kem768_pk, 1216 }, c_obj = { obj16, 16 };
        coax_rv_u8 c_aad = { (const uint8_t *)aad.data(), (int64_t)aad.size() };
        coax_rv_u8 c_pl  = { (const uint8_t *)plain.data(), (int64_t)plain.size() };
        coax_rv_u8 c_rnd = { rand88, 88 };
        coax_v_u8  c_box = { box.data(), (int64_t)box.size() };
        coax_v_t_OaciSessionKeys c_ck = { &cli_k, 1 };
        int64_t blen = oaci_seal_request_tier1(c_pub, 1, c_obj, c_aad, c_pl, c_rnd, c_box, c_ck);
        if (blen <= 0 || !cli_k.ok) { fprintf(stderr, "[verify-oaci] FAIL seal_request_tier1\n"); return 1; }
        std::vector<char> box_b64((size_t)blen * 2u + 16u, 0);
        psionic_b64_encode_buf(box.data(), (size_t)blen, box_b64.data(), box_b64.size());
        std::string hbody = "{\"routing_aad\":" + aad + ",\"oa3e_box_b64\":\"" + box_b64.data() + "\"}";
        std::string rbody;
        if (!tpu_http_raw_call(host, port, "POST", "/v1/oaci/infer", nullptr, hbody, st, rbody) || st != 200) {
            fprintf(stderr, "[verify-oaci] FAIL POST /v1/oaci/infer JSON status=%d body=%s\n", st, rbody.c_str());
            return 1;
        }
        std::string bu_obj, lc_v, sig_v, f_arr;
        if (!json_find_top_field(rbody, "blind_usage", bu_obj) ||
            !json_find_top_field(bu_obj, "logit_commit_sha256", lc_v) || lc_v == "null") {
            fprintf(stderr, "[verify-oaci] FAIL JSON missing non-null logit_commit_sha256: %s\n", rbody.c_str());
            return 1;
        }
        std::string lc_hex = unquote_json_str(lc_v);
        uint8_t lc_b[32] = {0};
        if (lc_hex.size() != 64u || psionic_hex_decode_exact(lc_hex.c_str(), lc_b, 32u) != 0) {
            fprintf(stderr, "[verify-oaci] FAIL invalid logit_commit_sha256 hex: %s\n", lc_hex.c_str());
            return 1;
        }
        fprintf(stderr, "[verify-oaci] PASS POST /v1/oaci/infer (0x0201 JSON): HTTP 200 | IR7 logit_commit_sha256=%s\n", lc_hex.c_str());
    }

    /* Probe 2: POST /v1/oaci/infer (SSE Orthogonal PQ 0x0301 + IR7 logit_commit_sha256 + SHRINCS verify + unseal) */
    {
        std::string rid = "oaci-tpu-sse-" + std::to_string((unsigned long long)now_ms + 1ULL);
        std::string lora_field = has_lora ? ("\"" + lora_hex + "\"") : "null";
        std::string aad = "{\"v\":\"openagents.oaci.v1\",\"request_id\":\"" + rid +
            "\",\"min_tier\":\"open\",\"model_merkle_root\":\"" + mmr_hex +
            "\",\"lora_sha256\":" + lora_field +
            ",\"max_tokens\":16,\"prompt_token_bound\":256,\"pad_bucket_bytes\":256,\"zdr_required\":true,"
            "\"crypto_policy\":{\"require_orthogonal_pq\":true,\"banned_family_mask\":0,\"require_pq_receipt\":true},"
            "\"issued_at_ms\":" + std::to_string(now_ms) + ",\"expires_at_ms\":" + std::to_string(now_ms + 60000) + "}";
        std::string plain = "{\"_oaci_bind\":{\"request_id\":\"" + rid + "\",\"model_merkle_root\":\"" + mmr_hex +
            "\",\"lora_sha256\":" + lora_field + ",\"max_tokens\":16,\"cache_policy\":\"memory_only\"},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Capital of Japan in one word:\"}],\"max_tokens\":16,\"temperature\":0}";
        uint8_t obj16[16] = {0}, rand136[136] = {0};
        psionic_csprng_bytes(obj16, sizeof(obj16));
        psionic_csprng_bytes(rand136, sizeof(rand136));
        std::vector<uint8_t> box(plain.size() + 20000u, 0);
        coax_t_OaciSessionKeys cli_k{};
        coax_rv_u8 c_pub = { ortho_pk.data(), 8837 }, c_empty = { nullptr, 0 }, c_obj = { obj16, 16 };
        coax_rv_u8 c_aad = { (const uint8_t *)aad.data(), (int64_t)aad.size() };
        coax_rv_u8 c_pl  = { (const uint8_t *)plain.data(), (int64_t)plain.size() };
        coax_rv_u8 c_rnd = { rand136, 136 };
        coax_v_u8  c_box = { box.data(), (int64_t)box.size() };
        coax_v_t_OaciSessionKeys c_ck = { &cli_k, 1 };
        int64_t blen = oaci_seal_request_ortho_xmh(c_pub, c_empty, c_empty, 1, c_obj, 0, c_aad, c_pl, c_rnd, c_empty, c_box, c_ck);
        if (blen <= 0 || !cli_k.ok) { fprintf(stderr, "[verify-oaci] FAIL seal_request_ortho_xmh\n"); return 1; }
        std::vector<char> box_b64((size_t)blen * 2u + 16u, 0);
        psionic_b64_encode_buf(box.data(), (size_t)blen, box_b64.data(), box_b64.size());
        std::string hbody = "{\"routing_aad\":" + aad + ",\"oa3e_box_b64\":\"" + box_b64.data() + "\"}";
        std::string sse;
        if (!tpu_http_raw_call(host, port, "POST", "/v1/oaci/infer", "Accept: text/event-stream\r\n", hbody, st, sse) || st != 200) {
            fprintf(stderr, "[verify-oaci] FAIL POST /v1/oaci/infer SSE status=%d\n", st);
            return 1;
        }
        std::string unsealed_reply, ir7_hex, rc_obj, sig_b64_s;
        uint64_t chunk_k = 0;
        size_t pos = 0;
        while (pos < sse.size()) {
            size_t nl = sse.find('\n', pos);
            if (nl == std::string::npos) nl = sse.size();
            std::string ln = sse.substr(pos, nl - pos);
            pos = nl + 1;
            if (ln.size() > 6 && ln.compare(0, 6, "data: ") == 0) {
                std::string ev = ln.substr(6);
                std::string tp;
                if (!json_find_top_field(ev, "type", tp)) continue;
                tp = unquote_json_str(tp);
                if (tp == "chunk") {
                    std::string fb;
                    if (json_find_top_field(ev, "frame_b64", fb)) {
                        fb = unquote_json_str(fb);
                        std::vector<uint8_t> fr(fb.size() + 4u, 0), op(4096, 0);
                        size_t fn = 0;
                        if (psionic_b64_decode_buf(fb.data(), fb.size(), fr.data(), fr.size(), &fn) == 0) {
                            coax_rv_u8 c_kr = { cli_k.k_resp.e, 32 }, c_np = { cli_k.n_resp_prefix.e, 16 };
                            coax_rv_u8 c_id = { (const uint8_t *)rid.data(), (int64_t)rid.size() };
                            coax_rv_u8 c_fr = { fr.data(), (int64_t)fn };
                            coax_v_u8 c_op = { op.data(), (int64_t)op.size() };
                            int64_t on = oaci_open_resp_chunk(c_kr, c_np, c_id, chunk_k++, 0, 256, c_fr, c_op);
                            if (on > 0) unsealed_reply.append((const char *)op.data(), (size_t)on);
                        }
                    }
                } else if (tp == "ir7_commit") {
                    if (json_find_top_field(ev, "logit_commit_sha256", v)) ir7_hex = unquote_json_str(v);
                } else if (tp == "blind_usage") {
                    (void)json_find_top_field(ev, "receipt", rc_obj);
                    if (json_find_top_field(ev, "signature_b64", v)) sig_b64_s = unquote_json_str(v);
                }
            }
        }
        if (ir7_hex.size() != 64u || rc_obj.empty() || sig_b64_s.empty()) {
            fprintf(stderr, "[verify-oaci] FAIL SSE missing ir7_commit / blind_usage: %s\n", sse.c_str());
            return 1;
        }
        coax_t_OaciBlindUsage bu{};
        bu.request_id_len = (int64_t)rid.size();
        memcpy(bu.request_id.e, rid.data(), rid.size());
        tpu_oaci_sha256_raw((const uint8_t *)aad.data(), aad.size(), bu.routing_aad_sha256.e);
        bu.at_level = 1;
        memcpy(bu.model_merkle_root.e, mmr_b, 32u);
        bu.has_lora = has_lora ? 1 : 0;
        memcpy(bu.lora_sha256.e, lora_b, 32u);
        if (json_find_top_field(rc_obj, "prompt_tokens", v)) bu.prompt_tokens = strtoull(v.c_str(), nullptr, 10);
        if (json_find_top_field(rc_obj, "completion_tokens", v)) bu.completion_tokens = strtoull(v.c_str(), nullptr, 10);
        if (json_find_top_field(rc_obj, "chunk_count", v)) bu.chunk_count = strtoull(v.c_str(), nullptr, 10);
        if (json_find_top_field(rc_obj, "finish_reason", v)) {
            std::string fr = unquote_json_str(v);
            bu.finish_reason = (fr == "length") ? 1 : ((fr == "error") ? 3 : 0);
        }
        if (json_find_top_field(rc_obj, "frames_sha256", v)) psionic_hex_decode_exact(unquote_json_str(v).c_str(), bu.frames_sha256.e, 32u);
        if (json_find_top_field(rc_obj, "sealed_usage_sha256", v)) psionic_hex_decode_exact(unquote_json_str(v).c_str(), bu.sealed_usage_sha256.e, 32u);
        if (json_find_top_field(rc_obj, "logit_commit_sha256", v)) {
            bu.has_logit_commit = 1;
            psionic_hex_decode_exact(unquote_json_str(v).c_str(), bu.logit_commit_sha256.e, 32u);
        }
        if (json_find_top_field(rc_obj, "issued_at_ms", v)) bu.issued_at_ms = strtoull(v.c_str(), nullptr, 10);

        std::vector<uint8_t> sh_sig(5000, 0);
        size_t sh_sig_n = 0;
        if (psionic_b64_decode_buf(sig_b64_s.data(), sig_b64_s.size(), sh_sig.data(), sh_sig.size(), &sh_sig_n) != 0 || sh_sig_n == 0) {
            fprintf(stderr, "[verify-oaci] FAIL decode SHRINCS signature\n");
            return 1;
        }
        coax_v_t_SlhDsaWork c_ws = { slh_ws.get(), 1 };
        coax_rv_u8 c_spk = { sh_pk, 32 }, c_ssig = { sh_sig.data(), (int64_t)sh_sig_n };
        if (!oaci_verify_blind_usage_shrincs(bu, c_ws, c_spk, c_ssig)) {
            fprintf(stderr, "[verify-oaci] FAIL SHRINCS blind_usage signature verification\n");
            return 1;
        }
        fprintf(stderr, "[verify-oaci] PASS POST /v1/oaci/infer (0x0301 Ortho-XMH + SHRINCS + IR7): unsealed='%s' | logit_commit_sha256=%s\n",
                unsealed_reply.c_str(), ir7_hex.c_str());
    }
    return 0;
}

int main(int argc, char **argv) {
#ifdef _OPENMP
    if (!getenv("OMP_NUM_THREADS")) {
        omp_set_num_threads(std::min(8, omp_get_max_threads()));
    }
#endif
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);

    ServeCliConfig cli;
    bool show_help = false;
    if (!parse_serve_cli(argc, argv, cli, show_help)) { print_usage(); return 1; }
    if (show_help) { print_usage(); return 0; }
    if (!cli.verify_oaci_addr.empty()) return run_verify_oaci_live(cli.verify_oaci_addr);
    if (cli.model_dir.empty()) { print_usage(); return 1; }

    if (cli.metrics_token.empty()) {
        const char *env_tok = getenv("PSIONIC_METRICS_TOKEN");
        if (env_tok && *env_tok) cli.metrics_token = env_tok;
    }

    Qwen4TpuEngine eng;
    if (!eng.init(cli)) return 1;

    if (cli.verify_parity) {
        int rc = run_verify_parity(eng);
        if (!cli.run_bench) { eng.shutdown(); return rc; }
    }
    if (cli.run_bench) {
        int rc = run_throughput_bench(eng);
        eng.shutdown();
        return rc;
    }

    /* Bind HTTP listen socket */
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); eng.shutdown(); return 1; }
    int reuse = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    struct sockaddr_in sin{};
    sin.sin_family = AF_INET;
    sin.sin_port = htons((uint16_t)cli.port);
    if (inet_pton(AF_INET, cli.host.c_str(), &sin.sin_addr) != 1) sin.sin_addr.s_addr = INADDR_ANY;
    if (bind(lfd, (struct sockaddr *)&sin, sizeof(sin)) != 0) {
        perror("bind"); ::close(lfd); eng.shutdown(); return 1;
    }
    if (listen(lfd, 128) != 0) {
        perror("listen"); ::close(lfd); eng.shutdown(); return 1;
    }

    ServeRuntime rt;
    rt.start(&eng);
    fprintf(stderr, "[q4-serve] Listening on http://%s:%d (GET /health, GET /metrics, GET /v1/models, GET /v1/oaci/keys, POST /v1/oaci/infer, GET/POST /v1/lora/bank, POST /v1/chat/completions, POST /v1/lora)\n",
            cli.host.c_str(), cli.port);
    fflush(stderr);

    while (!g_shutdown.load()) {
        struct pollfd pfd{};
        pfd.fd = lfd;
        pfd.events = POLLIN;
        int sr = poll(&pfd, 1, 250);
        if (sr <= 0 || !(pfd.revents & POLLIN)) continue;
        struct sockaddr_in peer{}; socklen_t plen = sizeof(peer);
        int cfd = accept(lfd, (struct sockaddr *)&peer, &plen);
        if (cfd < 0) continue;
        std::thread([cfd, &rt]() { handle_http_client(cfd, &rt); }).detach();
    }

    ::close(lfd);
    rt.stop();
    /* Explicitly zero all G2 host-RAM prefix buffers before exit (--zdr hygiene) */
    eng.prefix_pool.clear();
    if (g_shutdown.load()) {
        /* Fast exit on SIGTERM/SIGINT: OS kernel releases /dev/vfio fds immediately (<50ms)
           without blocking 10+ seconds in libtpu global C++ atexit destructors! */
        fflush(stdout);
        fflush(stderr);
        _exit(0);
    }
    eng.shutdown();
    return 0;
}
#endif /* PSIONIC_QWEN4_TPU_SERVE_NO_MAIN */
