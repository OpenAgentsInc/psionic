/* Firm reason: 5 (zero-Python C++14 whole-program 40-layer Qwen4-35B-A3B Cloud TPU
   inference server: links Coax-emitted StableHLO prefill/decode graphs via
   qwen4-serve-tpu-coax.h, pure-C11 PJRT host tpu-host.{h,c}, zero-HBM host-RAM PLE
   loader tpu-qwen4-loader.{h,c}, and exact 248K Qwen4 BPE + #authority chat-encode /
   <think> / <tool_call> stream parser qwen4-tokenizer.{h,c}; supports FP32->BF16
   fused PEFT LoRA + /v1/lora hot-reload, multi-slot B=1/4/8 continuous batching,
   and OpenAI /v1/chat/completions SSE streaming). */
#define _POSIX_C_SOURCE 200809L
#include <strings.h>

#include "tpu-host.h"
#include "tpu-qwen4-loader.h"
#include "qwen4-tokenizer.h"
#include "qwen4-serve-tpu-coax.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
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
    int long_prefill_chunk = 128;
    int think_budget = 0;      /* >0: default per-slot <think> token cap before graceful \n</think>\n\n */
    int think_budget_low = 0;  /* optional effort-specific caps */
    int think_budget_med = 0;
    int think_budget_high = 0;
    int norm_add_one = -1; /* -1=auto, 0=off, 1=on */
    bool moe_int8 = true;
    std::string weight_quant = "moe-int8"; /* "moe-int8" | "bf16" | "nvfp4" (ModelOpt 0.48 E2M1+E4M3/16+FP32 experts + FP8 PLE) */
    int moe_dense_min_n = 24;
    bool tp_attn = true;
    int kv_tile = 512;
    bool verify_parity = false;
    bool run_bench = false;
    int bench_decode_steps = 64;
    double tpu_hourly_usd = 11.33;
};

struct Qwen4TpuEngine {
    ServeCliConfig cli;
    float e4m3_pos_tab[127];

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
    PtExecutable exe_prefill_short = nullptr;
    PtExecutable exe_prefill = nullptr;
    PtExecutable exe_prefill_long = nullptr;
    std::vector<int32_t> think_close_seq;
    PtExecutable exe_dec_b1 = nullptr;
    PtExecutable exe_dec_b4 = nullptr;
    PtExecutable exe_dec_b8 = nullptr;
    PtExecutable exe_dec_b16 = nullptr;
    PtExecutable exe_dec_b32 = nullptr;
    PtExecutable exe_dec_b64 = nullptr;
    PtExecutable exe_dec_b128 = nullptr;

    /* 5 In-place donated state buffers resident in HBM */
    PtReplicatedBuffer st_ple_hist{};
    PtReplicatedBuffer st_gdn_conv{};
    PtReplicatedBuffer st_gdn_s{};
    PtReplicatedBuffer st_qsa_k{};
    PtReplicatedBuffer st_qsa_v{};

    /* Up to 44 Stacked static weight buffers (42 base + 2 INT8 MoE row-scale tensors!) */
    PtReplicatedBuffer wt[44]{};

    /* Pre-allocated host scratch for zero-malloc decode_step_batch() */
    std::vector<uint16_t> dec_x_scratch;
    std::vector<uint16_t> dec_p_scratch;
    std::vector<int32_t> dec_pos_scratch;

    std::atomic<uint64_t> launch_seq{1};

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

        /* 3. Open PJRT libtpu.so */
        if (pt_open(&dinfo) != PT_OK) {
            fprintf(stderr, "[q4-serve] pt_open failed: %s\n", pt_log());
            return false;
        }
        exec_devs = (dinfo.num_addressable_devices > 0) ? (size_t)dinfo.num_addressable_devices : 1u;
        fprintf(stderr, "[q4-serve] Opened PJRT TPU: %zu devices (%s), HBM limit=%.2f GiB/chip\n",
                exec_devs, dinfo.device_kind, (double)dinfo.hbm_allocatable_bytes / 1073741824.0);

        cfg = tpu_q4_serve_default_cfg();
        cfg.max_slots = cli.max_slots;
        cfg.prefill_chunk = cli.prefill_chunk;
        cfg.max_ctx = cli.max_ctx;
        cfg.num_replicas = (int64_t)exec_devs;
        cfg.batch_size = 1;
        cfg.donate_state = true;
        cfg.moe_int8 = cli.moe_int8;
        cfg.moe_dense_min_n = cli.moe_dense_min_n;
        cfg.tp_attn = cli.tp_attn && (exec_devs > 1);
        cfg.kv_tile = (cli.kv_tile > 0 && cli.max_ctx > cli.kv_tile && (cli.max_ctx % cli.kv_tile == 0)) ? cli.kv_tile : 0;
        num_wt = cfg.moe_int8 ? 44 : 42;
        if (!tpu_q4_serve_cfg_valid(cfg)) {
            fprintf(stderr, "[q4-serve] Invalid ServeCfg (slots=%d, pf=%d, ctx=%d, devs=%zu, i8=%d, tp=%d, kvt=%lld)\n",
                    cli.max_slots, cli.prefill_chunk, cli.max_ctx, exec_devs,
                    (int)cfg.moe_int8, (int)cfg.tp_attn, (long long)cfg.kv_tile);
            return false;
        }
        fprintf(stderr, "[q4-serve] Graph config: max_slots=%lld prefill=%d/%d max_ctx=%lld moe_int8=%d dense_min_n=%lld tp_attn=%d kv_tile=%lld\n",
                (long long)cfg.max_slots, cli.short_prefill_chunk, (int)cfg.prefill_chunk,
                (long long)cfg.max_ctx, (int)cfg.moe_int8, (long long)cfg.moe_dense_min_n,
                (int)cfg.tp_attn, (long long)cfg.kv_tile);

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

        /* 5. Emit & compile whole-program prefill (short + standard) + decode (B=1..max_slots) executables */
        std::vector<uint8_t> mbuf(1048576);
        coax_v_u8 mv = { mbuf.data(), (int64_t)mbuf.size() };
        auto compile_serve_mod = [&](const char *tag, bool is_pf, int bs, int pf_override, PtExecutable *out_ex) -> bool {
            coax_t_TpuQ4ServeCfg mc = cfg;
            mc.batch_size = bs;
            if (is_pf && pf_override > 0) mc.prefill_chunk = pf_override;
            coax_t_TpuEmitResult er = is_pf
                ? tpu_q4_emit_serve_prefill_module(mv, mc)
                : tpu_q4_emit_serve_decode_module(mv, mc);
            if (er.status != COAX_TpuEmitStatus_ok || er.written <= 0) {
                fprintf(stderr, "[q4-serve] MLIR emit failed for %s (status=%d)\n", tag, (int)er.status);
                return false;
            }
            std::string mlir((const char *)mbuf.data(), (size_t)er.written);
            return compile_cached(tag, mlir, out_ex);
        };

        if (cli.short_prefill_chunk >= 4 && cli.short_prefill_chunk < cli.prefill_chunk) {
            char stag[64];
            snprintf(stag, sizeof(stag), "q4s_prefill_t%d", cli.short_prefill_chunk);
            if (!compile_serve_mod(stag, true, 1, cli.short_prefill_chunk, &exe_prefill_short)) return false;
        }
        if (!compile_serve_mod("q4s_prefill", true, 1, 0, &exe_prefill)) return false;
        if (cli.long_prefill_chunk > cli.prefill_chunk && cli.long_prefill_chunk <= cli.max_ctx &&
            (cli.long_prefill_chunk % 32) == 0) {
            char ltag[64];
            snprintf(ltag, sizeof(ltag), "q4s_prefill_t%d", cli.long_prefill_chunk);
            if (!compile_serve_mod(ltag, true, 1, cli.long_prefill_chunk, &exe_prefill_long)) return false;
        }
        if (!compile_serve_mod("q4s_decode_b1", false, 1, 0, &exe_dec_b1)) return false;
        if (cfg.max_slots >= 4 && !compile_serve_mod("q4s_decode_b4", false, 4, 0, &exe_dec_b4)) return false;
        if (cfg.max_slots >= 8 && !compile_serve_mod("q4s_decode_b8", false, 8, 0, &exe_dec_b8)) return false;
        if (cfg.max_slots >= 16 && !compile_serve_mod("q4s_decode_b16", false, 16, 0, &exe_dec_b16)) return false;
        if (cfg.max_slots >= 32 && !compile_serve_mod("q4s_decode_b32", false, 32, 0, &exe_dec_b32)) return false;
        if (cfg.max_slots >= 64 && !compile_serve_mod("q4s_decode_b64", false, 64, 0, &exe_dec_b64)) return false;
        if (cfg.max_slots >= 128 && !compile_serve_mod("q4s_decode_b128", false, 128, 0, &exe_dec_b128)) return false;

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

        /* wt[31..37] (+ wt[42..43] when moe_int8=true): 40-layer MoE router + EP-sharded experts + shared expert */
        {
            std::vector<float> rw((size_t)L * E * D);
            std::vector<uint16_t> shgt((size_t)L * 1 * D), shg((size_t)L * SF * D), shu((size_t)L * SF * D), shd((size_t)L * D * SF);
            const size_t gu_layer_shard = (size_t)EL * (size_t)(2 * FF) * (size_t)D;
            const size_t dn_layer_shard = (size_t)EL * (size_t)D * (size_t)FF;
            const size_t gu_sc_layer_shard = (size_t)EL * (size_t)(2 * FF);
            const size_t dn_sc_layer_shard = (size_t)EL * (size_t)D;

            std::vector<std::vector<uint16_t>> gu_sh_bf16, dn_sh_bf16;
            std::vector<std::vector<int8_t>> gu_sh_i8, dn_sh_i8;
            std::vector<std::vector<float>> gu_sc_sh, dn_sc_sh;
            if (cfg.moe_int8) {
                gu_sh_i8.resize(exec_devs); dn_sh_i8.resize(exec_devs);
                gu_sc_sh.resize(exec_devs); dn_sc_sh.resize(exec_devs);
                for (size_t r = 0; r < exec_devs; r++) {
                    gu_sh_i8[r].resize((size_t)L * gu_layer_shard);
                    dn_sh_i8[r].resize((size_t)L * dn_layer_shard);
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
                if (cfg.moe_int8) {
                    const int gu_rows_per_dev = EL * (2 * FF);
                    const int dn_rows_per_dev = EL * D;
                    #pragma omp parallel for schedule(static)
                    for (int rr = 0; rr < (int)exec_devs * gu_rows_per_dev; rr++) {
                        int r = rr / gu_rows_per_dev;
                        int row = rr % gu_rows_per_dev;
                        const uint16_t *src = gu_u16 + ((size_t)r * gu_rows_per_dev + (size_t)row) * (size_t)D;
                        int8_t *dst_q = gu_sh_i8[r].data() + (size_t)il * gu_layer_shard + (size_t)row * (size_t)D;
                        float mx = 0.0f;
                        for (int c = 0; c < D; c++) {
                            float av = fabsf(q4_bf16_to_f32(src[c]));
                            if (av > mx) mx = av;
                        }
                        float sc = (mx > 1e-12f) ? (mx / 127.0f) : (1.0f / 127.0f);
                        float inv_sc = 1.0f / sc;
                        gu_sc_sh[r][(size_t)il * gu_sc_layer_shard + (size_t)row] = sc;
                        for (int c = 0; c < D; c++) {
                            int qv = (int)lrintf(q4_bf16_to_f32(src[c]) * inv_sc);
                            if (qv < -127) qv = -127;
                            if (qv > 127) qv = 127;
                            dst_q[c] = (int8_t)qv;
                        }
                    }
                    #pragma omp parallel for schedule(static)
                    for (int rr = 0; rr < (int)exec_devs * dn_rows_per_dev; rr++) {
                        int r = rr / dn_rows_per_dev;
                        int row = rr % dn_rows_per_dev;
                        const uint16_t *src = dn_u16 + ((size_t)r * dn_rows_per_dev + (size_t)row) * (size_t)FF;
                        int8_t *dst_q = dn_sh_i8[r].data() + (size_t)il * dn_layer_shard + (size_t)row * (size_t)FF;
                        float mx = 0.0f;
                        for (int c = 0; c < FF; c++) {
                            float av = fabsf(q4_bf16_to_f32(src[c]));
                            if (av > mx) mx = av;
                        }
                        float sc = (mx > 1e-12f) ? (mx / 127.0f) : (1.0f / 127.0f);
                        float inv_sc = 1.0f / sc;
                        dn_sc_sh[r][(size_t)il * dn_sc_layer_shard + (size_t)row] = sc;
                        for (int c = 0; c < FF; c++) {
                            int qv = (int)lrintf(q4_bf16_to_f32(src[c]) * inv_sc);
                            if (qv < -127) qv = -127;
                            if (qv > 127) qv = 127;
                            dst_q[c] = (int8_t)qv;
                        }
                    }
                } else if (cli.weight_quant == "nvfp4") {
                    /* Exact ModelOpt 0.48 per-expert split {gate, up, down}_proj NVFP4 QDQ */
                    #pragma omp parallel for schedule(static)
                    for (int e = 0; e < E; e++) {
                        size_t r = (size_t)(e / EL);
                        size_t le = (size_t)(e % EL);
                        const uint16_t *s_gu = gu_u16 + (size_t)e * (size_t)(2 * FF) * (size_t)D;
                        uint16_t *d_gu = gu_sh_bf16[r].data() + (size_t)il * gu_layer_shard + le * (size_t)(2 * FF) * (size_t)D;
                        nvfp4_qdq_matrix(s_gu, d_gu, FF, D);
                        nvfp4_qdq_matrix(s_gu + (size_t)FF * (size_t)D, d_gu + (size_t)FF * (size_t)D, FF, D);

                        const uint16_t *s_dn = dn_u16 + (size_t)e * (size_t)D * (size_t)FF;
                        uint16_t *d_dn = dn_sh_bf16[r].data() + (size_t)il * dn_layer_shard + le * (size_t)D * (size_t)FF;
                        nvfp4_qdq_matrix(s_dn, d_dn, D, FF);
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
            }
            int64_t drw[3] = { L, E, D }, dgu[4] = { L, EL, 2 * FF, D }, ddn[4] = { L, EL, D, FF };
            int64_t dshgt[3] = { L, 1, D }, dshf[3] = { L, SF, D }, dshd[3] = { L, D, SF };
            if (pt_upload_replicated(exec_devs, rw.data(), PJRT_Buffer_Type_F32, drw, 3, &wt[31]) != PT_OK) return false;
            if (cfg.moe_int8) {
                std::vector<const void *> gu_ptrs(exec_devs), dn_ptrs(exec_devs), gsc_ptrs(exec_devs), dsc_ptrs(exec_devs);
                for (size_t r = 0; r < exec_devs; r++) {
                    gu_ptrs[r] = gu_sh_i8[r].data(); dn_ptrs[r] = dn_sh_i8[r].data();
                    gsc_ptrs[r] = gu_sc_sh[r].data(); dsc_ptrs[r] = dn_sc_sh[r].data();
                }
                int64_t dgsc[3] = { L, EL, 2 * FF }, ddsc[3] = { L, EL, D };
                if (pt_upload_sharded(exec_devs, gu_ptrs.data(), PJRT_Buffer_Type_S8, dgu, 4, &wt[32]) != PT_OK) return false;
                if (pt_upload_sharded(exec_devs, dn_ptrs.data(), PJRT_Buffer_Type_S8, ddn, 4, &wt[33]) != PT_OK) return false;
                if (pt_upload_sharded(exec_devs, gsc_ptrs.data(), PJRT_Buffer_Type_F32, dgsc, 3, &wt[42]) != PT_OK) return false;
                if (pt_upload_sharded(exec_devs, dsc_ptrs.data(), PJRT_Buffer_Type_F32, ddsc, 3, &wt[43]) != PT_OK) return false;
            } else {
                std::vector<const void *> gu_ptrs(exec_devs), dn_ptrs(exec_devs);
                for (size_t r = 0; r < exec_devs; r++) { gu_ptrs[r] = gu_sh_bf16[r].data(); dn_ptrs[r] = dn_sh_bf16[r].data(); }
                if (pt_upload_sharded(exec_devs, gu_ptrs.data(), PJRT_Buffer_Type_BF16, dgu, 4, &wt[32]) != PT_OK) return false;
                if (pt_upload_sharded(exec_devs, dn_ptrs.data(), PJRT_Buffer_Type_BF16, ddn, 4, &wt[33]) != PT_OK) return false;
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
            if (pt_upload_replicated(exec_devs, z_ple.data(), PJRT_Buffer_Type_F32, d_ple, 3, &st_ple_hist) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, z_gc.data(), PJRT_Buffer_Type_F32, d_gc, 4, &st_gdn_conv) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, z_gs.data(), PJRT_Buffer_Type_F32, d_gs, 5, &st_gdn_s) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, z_kv.data(), PJRT_Buffer_Type_BF16, d_kv, 5, &st_qsa_k) != PT_OK) return false;
            if (pt_upload_replicated(exec_devs, z_kv.data(), PJRT_Buffer_Type_BF16, d_kv, 5, &st_qsa_v) != PT_OK) return false;
        }

        int64_t hbm_u = 0, hbm_l = 0;
        (void)pt_device_memory_stats(0, &hbm_u, &hbm_l);
        fprintf(stderr, "[q4-serve] Ready in %.1fs (upload=%.1fs) | LoRA fused=%d pairs (max_rel_delta=%.5f) | chip-0 HBM=%.2f / %.2f GiB\n",
                now_sec() - t0, now_sec() - tu0, fused_lora_count, max_lora_rel_delta,
                (double)hbm_u / 1073741824.0, (double)hbm_l / 1073741824.0);
        return true;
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
        if (cli.weight_quant == "nvfp4") {
            for (size_t i = 0; i < pd; i++) {
                float v = q4_bf16_to_f32(dst_pd[i]);
                dst_pd[i] = q4_f32_to_bf16(copysignf(quant_dequant_e4m3_pos(fabsf(v)), v));
            }
        }
        return true;
    }

    bool prepare_prompt_ple(const std::vector<int32_t> &prompt_ids, int n_tot, std::vector<uint16_t> &all_ple) {
        const int PD = (int)cfg.ple_dim;
        std::vector<int64_t> seg((size_t)n_tot, 1);
        std::vector<uint8_t> ise((size_t)n_tot, 0);
        bool *rst = (bool *)calloc((size_t)n_tot, sizeof(bool));
        if (!rst) return false;
        rst[0] = true;
        all_ple.resize((size_t)n_tot * PD);
        std::vector<int32_t> rids((size_t)n_tot * (size_t)ple_host.n_heads);
        char perr[256] = {0};
        PtStatus pst = pt_qwen4_ple_gather_host(&ple_host, prompt_ids.data(), seg.data(), rst, ise.data(),
                                                n_tot, rids.data(), all_ple.data(), nullptr, perr, sizeof(perr));
        free(rst);
        if (pst != PT_OK) { fprintf(stderr, "[q4-serve] PLE prompt gather failed: %s\n", perr); return false; }
        if (cli.weight_quant == "nvfp4") {
            const size_t tot = all_ple.size();
            for (size_t i = 0; i < tot; i++) {
                float v = q4_bf16_to_f32(all_ple[i]);
                all_ple[i] = q4_f32_to_bf16(copysignf(quant_dequant_e4m3_pos(fabsf(v)), v));
            }
        }
        return true;
    }

    /* Execute a single prefill chunk [pos .. pos + vlen) into `slot_id`, up to `max_T_allowed` */
    bool execute_prefill_chunk(
        int slot_id, const int32_t *prompt_ids, const uint16_t *all_ple,
        int pos, int n_tot, int max_T_allowed, int &out_vlen,
        std::vector<int32_t> *out_top_ids, std::vector<float> *out_top_logits
    ) {
        const int T_full = (int)cfg.prefill_chunk;
        const int T_short = (exe_prefill_short != nullptr) ? cli.short_prefill_chunk : T_full;
        const int T_long = (exe_prefill_long != nullptr) ? cli.long_prefill_chunk : T_full;
        const int H = (int)cfg.hc_count, D = (int)cfg.n_embd, PD = (int)cfg.ple_dim, K = (int)cfg.out_topk;
        int rem = n_tot - pos;
        int T = T_full;
        PtExecutable exe_pf = exe_prefill;
        if (exe_prefill_short != nullptr && (rem <= T_short || max_T_allowed <= T_short) && (pos + T_short <= (int)cfg.max_ctx)) {
            T = T_short;
            exe_pf = exe_prefill_short;
        } else if (exe_prefill_long != nullptr && max_T_allowed >= T_long && rem > T_full && (pos + T_long <= (int)cfg.max_ctx)) {
            T = T_long;
            exe_pf = exe_prefill_long;
        }
        int vlen = std::min(T, rem);
        out_vlen = vlen;

        std::vector<uint16_t> x_chunk((size_t)T * H * D, 0);
        std::vector<uint16_t> ple_chunk((size_t)T * PD, 0);
        for (int t = 0; t < vlen; t++) {
            embed_token_hc(prompt_ids[pos + t], x_chunk.data() + (size_t)t * H * D);
            memcpy(ple_chunk.data() + (size_t)t * PD, all_ple + (size_t)(pos + t) * PD, (size_t)PD * sizeof(uint16_t));
        }
        int32_t pos0_i = pos;
        if (pos0_i + T > (int)cfg.max_ctx) pos0_i = (int)cfg.max_ctx - T;
        int32_t slot_i = slot_id;
        int32_t vlen_i = vlen;

        PtReplicatedBuffer b_x{}, b_p{}, b_slot{}, b_pos0{}, b_vlen{};
        int64_t dx[3] = { T, H, D }, dp[2] = { T, PD };
        if (pt_upload_replicated(exec_devs, x_chunk.data(), PJRT_Buffer_Type_BF16, dx, 3, &b_x) != PT_OK ||
            pt_upload_replicated(exec_devs, ple_chunk.data(), PJRT_Buffer_Type_BF16, dp, 2, &b_p) != PT_OK ||
            pt_upload_replicated(exec_devs, &slot_i, PJRT_Buffer_Type_S32, nullptr, 0, &b_slot) != PT_OK ||
            pt_upload_replicated(exec_devs, &pos0_i, PJRT_Buffer_Type_S32, nullptr, 0, &b_pos0) != PT_OK ||
            pt_upload_replicated(exec_devs, &vlen_i, PJRT_Buffer_Type_S32, nullptr, 0, &b_vlen) != PT_OK) {
            pt_replicated_destroy(&b_x); pt_replicated_destroy(&b_p);
            pt_replicated_destroy(&b_slot); pt_replicated_destroy(&b_pos0); pt_replicated_destroy(&b_vlen);
            return false;
        }

        PtReplicatedBuffer *args[54];
        args[0] = &b_x; args[1] = &b_p; args[2] = &b_slot; args[3] = &b_pos0; args[4] = &b_vlen;
        args[5] = &st_ple_hist; args[6] = &st_gdn_conv; args[7] = &st_gdn_s; args[8] = &st_qsa_k; args[9] = &st_qsa_v;
        for (int w = 0; w < num_wt; w++) args[10 + w] = &wt[w];

        PtReplicatedBuffer b_tids{}, b_tlog{}, d2{}, d3{}, d4{}, d5{}, d6{};
        PtReplicatedBuffer *outs[7] = { &b_tids, &b_tlog, &d2, &d3, &d4, &d5, &d6 };
        PtDonationPair dons[5] = { {5, 2}, {6, 3}, {7, 4}, {8, 5}, {9, 6} };

        double sec = 0.0;
        PtStatus st = pt_execute_replicated(exe_pf, exec_devs, (size_t)(10 + num_wt), args, 7, outs, dons, 5,
                                            nullptr, 0, (int)launch_seq.fetch_add(1), &sec);
        bool ok = (st == PT_OK);
        if (ok && pos + vlen >= n_tot && out_top_ids && out_top_logits) {
            out_top_ids->resize(K);
            out_top_logits->resize(K);
            ok = (pt_download_buffer(b_tids.dev[0], out_top_ids->data(), (size_t)K * sizeof(int32_t)) == PT_OK &&
                  pt_download_buffer(b_tlog.dev[0], out_top_logits->data(), (size_t)K * sizeof(float)) == PT_OK);
        }
        pt_replicated_destroy(&b_x); pt_replicated_destroy(&b_p);
        pt_replicated_destroy(&b_slot); pt_replicated_destroy(&b_pos0); pt_replicated_destroy(&b_vlen);
        pt_replicated_destroy(&b_tids); pt_replicated_destroy(&b_tlog);
        pt_replicated_destroy(&d2); pt_replicated_destroy(&d3); pt_replicated_destroy(&d4);
        pt_replicated_destroy(&d5); pt_replicated_destroy(&d6);
        if (!ok) { fprintf(stderr, "[q4-serve] prefill execute failed: %s\n", pt_log()); return false; }
        return true;
    }

    /* Run full prompt prefill into `slot_id` using T=32/64/128 buckets, returning top-K! */
    bool prefill_prompt(
        int slot_id, const std::vector<int32_t> &prompt_ids,
        std::vector<int32_t> &out_top_ids, std::vector<float> &out_top_logits,
        double *out_sec = nullptr
    ) {
        if (prompt_ids.empty()) return false;
        double t0 = now_sec();
        int n_tot = std::min<int>((int)prompt_ids.size(), (int)cfg.max_ctx - 1);
        std::vector<uint16_t> all_ple;
        if (!prepare_prompt_ple(prompt_ids, n_tot, all_ple)) return false;

        int max_T = (exe_prefill_long != nullptr) ? cli.long_prefill_chunk : (int)cfg.prefill_chunk;
        int pos = 0;
        while (pos < n_tot) {
            int vlen = 0;
            if (!execute_prefill_chunk(slot_id, prompt_ids.data(), all_ple.data(), pos, n_tot, max_T, vlen,
                                       &out_top_ids, &out_top_logits)) {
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
            default: return nullptr;
        }
    }

    /* Run ONE batched decode/step-prefill over B slots starting at `slot_base` */
    bool decode_step_batch(
        int B, int slot_base,
        const int32_t *cur_toks, const int32_t *prev1_toks, const int32_t *prev2_toks,
        const int32_t *pos_vec,
        std::vector<int32_t> &out_top_ids, std::vector<float> &out_top_logits,
        double *out_sec = nullptr
    ) {
        PtExecutable exe = executable_for_batch(B);
        if (!exe) return false;
        const int H = (int)cfg.hc_count, D = (int)cfg.n_embd, PD = (int)cfg.ple_dim, K = (int)cfg.out_topk;
        const int max_c = (int)cfg.max_ctx;

        if (dec_x_scratch.size() < (size_t)B * H * D) dec_x_scratch.resize((size_t)B * H * D);
        if (dec_p_scratch.size() < (size_t)B * PD) dec_p_scratch.resize((size_t)B * PD);
        if (dec_pos_scratch.size() < (size_t)B) dec_pos_scratch.resize((size_t)B);

        std::atomic<bool> ple_ok{true};
        #pragma omp parallel for schedule(static) if(B >= 4)
        for (int b = 0; b < B; b++) {
            embed_token_hc(cur_toks[b], dec_x_scratch.data() + (size_t)b * H * D);
            int p = pos_vec[b];
            if (p < 0) p = 0;
            if (p >= max_c) p = max_c - 1;
            dec_pos_scratch[b] = p;
            if (!gather_ple_single(prev2_toks[b], prev1_toks[b], cur_toks[b], p, dec_p_scratch.data() + (size_t)b * PD)) {
                ple_ok.store(false);
            }
        }
        if (!ple_ok.load()) return false;

        int32_t sbase_i = slot_base;
        PtReplicatedBuffer b_x{}, b_p{}, b_sb{}, b_pos{};
        int64_t dx[3] = { B, H, D }, dp[2] = { B, PD }, dpos[1] = { B };
        if (pt_upload_replicated(exec_devs, dec_x_scratch.data(), PJRT_Buffer_Type_BF16, dx, 3, &b_x) != PT_OK ||
            pt_upload_replicated(exec_devs, dec_p_scratch.data(), PJRT_Buffer_Type_BF16, dp, 2, &b_p) != PT_OK ||
            pt_upload_replicated(exec_devs, &sbase_i, PJRT_Buffer_Type_S32, nullptr, 0, &b_sb) != PT_OK ||
            pt_upload_replicated(exec_devs, dec_pos_scratch.data(), PJRT_Buffer_Type_S32, dpos, 1, &b_pos) != PT_OK) {
            pt_replicated_destroy(&b_x); pt_replicated_destroy(&b_p);
            pt_replicated_destroy(&b_sb); pt_replicated_destroy(&b_pos);
            return false;
        }

        PtReplicatedBuffer *args[53];
        args[0] = &b_x; args[1] = &b_p; args[2] = &b_sb; args[3] = &b_pos;
        args[4] = &st_ple_hist; args[5] = &st_gdn_conv; args[6] = &st_gdn_s; args[7] = &st_qsa_k; args[8] = &st_qsa_v;
        for (int w = 0; w < num_wt; w++) args[9 + w] = &wt[w];

        PtReplicatedBuffer b_tids{}, b_tlog{}, d2{}, d3{}, d4{}, d5{}, d6{};
        PtReplicatedBuffer *outs[7] = { &b_tids, &b_tlog, &d2, &d3, &d4, &d5, &d6 };
        PtDonationPair dons[5] = { {4, 2}, {5, 3}, {6, 4}, {7, 5}, {8, 6} };

        double sec = 0.0;
        PtStatus st = pt_execute_replicated(exe, exec_devs, (size_t)(9 + num_wt), args, 7, outs, dons, 5,
                                            nullptr, 0, (int)launch_seq.fetch_add(1), &sec);
        out_top_ids.resize((size_t)B * K);
        out_top_logits.resize((size_t)B * K);
        bool ok = (st == PT_OK &&
                   pt_download_buffer(b_tids.dev[0], out_top_ids.data(), (size_t)B * K * sizeof(int32_t)) == PT_OK &&
                   pt_download_buffer(b_tlog.dev[0], out_top_logits.data(), (size_t)B * K * sizeof(float)) == PT_OK);
        pt_replicated_destroy(&b_x); pt_replicated_destroy(&b_p);
        pt_replicated_destroy(&b_sb); pt_replicated_destroy(&b_pos);
        pt_replicated_destroy(&b_tids); pt_replicated_destroy(&b_tlog);
        pt_replicated_destroy(&d2); pt_replicated_destroy(&d3); pt_replicated_destroy(&d4);
        pt_replicated_destroy(&d5); pt_replicated_destroy(&d6);
        if (out_sec) *out_sec = sec;
        if (!ok) fprintf(stderr, "[q4-serve] decode_b%d execute failed: %s\n", B, pt_log());
        return ok;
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

    void shutdown() {
        if (exe_prefill_short) { pt_executable_destroy(exe_prefill_short); exe_prefill_short = nullptr; }
        if (exe_prefill) { pt_executable_destroy(exe_prefill); exe_prefill = nullptr; }
        if (exe_prefill_long) { pt_executable_destroy(exe_prefill_long); exe_prefill_long = nullptr; }
        if (exe_dec_b1) { pt_executable_destroy(exe_dec_b1); exe_dec_b1 = nullptr; }
        if (exe_dec_b4) { pt_executable_destroy(exe_dec_b4); exe_dec_b4 = nullptr; }
        if (exe_dec_b8) { pt_executable_destroy(exe_dec_b8); exe_dec_b8 = nullptr; }
        if (exe_dec_b16) { pt_executable_destroy(exe_dec_b16); exe_dec_b16 = nullptr; }
        if (exe_dec_b32) { pt_executable_destroy(exe_dec_b32); exe_dec_b32 = nullptr; }
        if (exe_dec_b64) { pt_executable_destroy(exe_dec_b64); exe_dec_b64 = nullptr; }
        if (exe_dec_b128) { pt_executable_destroy(exe_dec_b128); exe_dec_b128 = nullptr; }
        pt_replicated_destroy(&st_ple_hist);
        pt_replicated_destroy(&st_gdn_conv);
        pt_replicated_destroy(&st_gdn_s);
        pt_replicated_destroy(&st_qsa_k);
        pt_replicated_destroy(&st_qsa_v);
        for (int i = 0; i < 44; i++) pt_replicated_destroy(&wt[i]);
        qwen4_tokenizer_free(&tok);
        pt_qwen4_index_close(&idx);
        pt_close();
    }
};

/* ==========================================================================
   Continuous Batching TPU Worker + OpenAI HTTP/SSE Server
   ========================================================================== */

struct InferRequest {
    std::string req_id;
    std::vector<int32_t> prompt_ids;
    int max_tokens = 256;
    int think_budget = 0; /* >0: per-slot <think> token cap before forced \n</think>\n\n */
    double temperature = 0.0;
    double top_p = 0.95;
    int top_k = 64;
    int parse_mode = QWEN4_PARSE_ADAPTIVE;
    std::string tools_json;
    bool stream = false;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;

    double submit_sec = 0.0;
    double first_tok_sec = 0.0;
    double finish_sec = 0.0;
    double prefill_sec = 0.0;
    int peak_batch = 1;
    int think_tokens = 0;
    bool think_budget_triggered = false;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<int32_t> out_tokens;
    bool finished = false;
    bool failed = false;
    bool cancelled = false;
    std::string finish_reason = "stop";
    std::string error_msg;
};

struct ActiveSlot {
    bool busy = false;
    bool in_chunk_prefill = false;
    std::shared_ptr<InferRequest> req;
    std::vector<uint16_t> all_ple;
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
    int32_t forced_q[16] = {0};
    int forced_head = 0;
    int forced_len = 0;
};

struct LoraReloadJob {
    std::string path;
    double scale = -1.0;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool ok = false;
    int fused = 0;
    double max_rel_delta = 0.0;
    std::string err;
};

struct ServeRuntime {
    Qwen4TpuEngine *eng = nullptr;
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<std::shared_ptr<InferRequest>> pending;
    std::shared_ptr<LoraReloadJob> pending_lora;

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

    void start(Qwen4TpuEngine *e) {
        eng = e;
        stop_worker.store(false);
        worker_thr = std::thread([this]() { this->worker_loop(); });
    }

    void stop() {
        stop_worker.store(true);
        q_cv.notify_all();
        if (worker_thr.joinable()) worker_thr.join();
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

    void finish_slot(ActiveSlot &s, const char *reason, bool failed = false, const char *err = "") {
        if (!s.busy || !s.req) return;
        {
            std::lock_guard<std::mutex> lk(s.req->mu);
            s.req->finish_sec = now_sec();
            s.req->finish_reason = reason;
            s.req->think_tokens = s.think_tokens;
            s.req->failed = failed;
            if (err && *err) s.req->error_msg = err;
            s.req->finished = true;
        }
        s.req->cv.notify_all();
        total_requests.fetch_add(1);
        total_output_tokens.fetch_add((uint64_t)s.gen_count);
        s.busy = false;
        s.in_chunk_prefill = false;
        s.all_ple.clear();
        s.all_ple.shrink_to_fit();
        s.req.reset();
    }

    void activate_decoded_first_token(ActiveSlot &sl, const std::shared_ptr<InferRequest> &req, int plen, int32_t tok1, double pf_sec, int &n_active_inout, bool already_counted) {
        total_prompt_tokens.fetch_add((uint64_t)plen);
        sl.busy = true;
        sl.in_chunk_prefill = false;
        sl.all_ple.clear();
        sl.all_ple.shrink_to_fit();
        sl.req = req;
        sl.pos = plen;
        sl.prev1 = req->prompt_ids[plen - 1];
        sl.prev2 = (plen >= 2) ? req->prompt_ids[plen - 2] : QWEN4_TOK_ENDOFTEXT;
        sl.cur_tok = tok1;
        sl.gen_count = 1;
        sl.prompt_cursor = plen;
        sl.prompt_limit = plen;
        sl.in_think = ((req->parse_mode & 3) == QWEN4_PARSE_ADAPTIVE);
        sl.think_tokens = 0;
        sl.think_close_forced = false;
        sl.forced_head = 0;
        sl.forced_len = 0;
        if (tok1 == QWEN4_TOK_THINK_CLOSE) sl.in_think = false;
        else if (tok1 == QWEN4_TOK_THINK_OPEN) sl.in_think = true;
        else if (sl.in_think) sl.think_tokens = 1;

        req->prefill_sec = pf_sec;
        req->first_tok_sec = now_sec();
        record_ttft((req->first_tok_sec - req->submit_sec) * 1000.0);
        if (!already_counted) n_active_inout++;

        bool is_stop = (qwen4_tokenizer_is_stop(&eng->tok, tok1) != 0);
        {
            std::lock_guard<std::mutex> lk(req->mu);
            req->out_tokens.push_back(tok1);
        }
        req->cv.notify_one();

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

        auto compute_decode_window = [&](int &first_dec, int &last_dec, int &cnt_dec, int &dec_B, int &dec_base) {
            first_dec = -1; last_dec = -1; cnt_dec = 0;
            for (int i = 0; i < BM; i++) {
                if (slots[i].busy && !slots[i].in_chunk_prefill) {
                    if (first_dec < 0) first_dec = i;
                    last_dec = i;
                    cnt_dec++;
                }
            }
            dec_B = 1; dec_base = (first_dec >= 0) ? first_dec : 0;
            if (cnt_dec > 1) {
                const int buckets[6] = { 4, 8, 16, 32, 64, 128 };
                bool picked = false;
                for (int bi = 0; bi < 6; bi++) {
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
                    finish_slot(slots[i], "stop");
                    continue;
                }
                n_active++;
                if (slots[i].in_chunk_prefill) chunk_pf_slot = i;
            }
            active_slot_count.store(n_active);

            /* Handle pending LoRA hot-reload only when idle (drain active slots first) */
            std::shared_ptr<LoraReloadJob> ljob;
            if (n_active == 0) {
                std::lock_guard<std::mutex> lk(q_mu);
                if (pending_lora) { ljob = pending_lora; pending_lora.reset(); }
            }
            if (ljob) {
                std::string lerr;
                bool ok = eng->lora.load(ljob->path, ljob->scale, lerr);
                if (ok) ok = eng->upload_lora_targeted_weights();
                if (!ok && lerr.empty()) lerr = "failed uploading fused weights to TPU";
                {
                    std::lock_guard<std::mutex> lk(ljob->mu);
                    ljob->ok = ok;
                    ljob->fused = eng->fused_lora_count;
                    ljob->max_rel_delta = eng->max_lora_rel_delta;
                    ljob->err = lerr;
                    ljob->done = true;
                }
                ljob->cv.notify_all();
                continue;
            }

            /* Admit pending requests:
               - When active decode streams are running (cnt_dec >= 4), cap new synchronous prefill admissions
                 per loop AND route long prompts (> 256 toks) into ITL-fair interleaved chunked prefill
                 outside [dec_base .. dec_base + dec_B - 1] so P99 decode ITL stays < 35 ms! */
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
                        if (n_active == 0 && !pending_lora) {
                            q_cv.wait_for(lk, std::chrono::milliseconds(15), [&]() {
                                return stop_worker.load() || !pending.empty() || pending_lora != nullptr;
                            });
                        }
                        if (pending.empty()) { queued_req_count.store(0); break; }
                    }
                    if (pending_lora && n_active > 0) break; /* drain before LoRA swap */
                    const int peek_plen = std::min<int>((int)pending.front()->prompt_ids.size(), (int)eng->cfg.max_ctx - 1);
                    if (cnt_dec > 0 && peek_plen > 256 && chunk_pf_slot >= 0) {
                        /* Already running an interleaved long prefill; yield to active decodes first */
                        queued_req_count.store((int)pending.size());
                        break;
                    }
                    next_req = pending.front();
                    pending.pop_front();
                    rem_pending = (int)pending.size();
                    queued_req_count.store(rem_pending);
                }
                if (!next_req) break;

                bool canc = false;
                {
                    std::lock_guard<std::mutex> lk(next_req->mu);
                    canc = next_req->cancelled;
                }
                if (canc) {
                    std::lock_guard<std::mutex> lk(next_req->mu);
                    next_req->finish_sec = now_sec();
                    next_req->finish_reason = "stop";
                    next_req->finished = true;
                    next_req->cv.notify_all();
                    continue;
                }

                const int plen = std::min<int>((int)next_req->prompt_ids.size(), (int)eng->cfg.max_ctx - 1);
                const bool use_batched_pf = (eng->cli.batched_prefill_max_toks > 0) &&
                                            (plen <= eng->cli.batched_prefill_max_toks) &&
                                            ((n_active + 1 + rem_pending) >= 3) &&
                                            (BM >= 4);
                if (use_batched_pf) {
                    ActiveSlot &sl = slots[free_slot];
                    sl.busy = true;
                    sl.in_chunk_prefill = false;
                    sl.req = next_req;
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
                    n_active++;
                    continue;
                }

                /* ITL-fair interleaved chunked prefill when active decodes exist and prompt > 256 tokens */
                if (cnt_dec > 0 && plen > 256 && chunk_pf_slot < 0) {
                    int safe_slot = -1;
                    for (int i = 0; i < BM; i++) {
                        if (!slots[i].busy && (i < dec_base || i >= dec_base + dec_B)) {
                            safe_slot = i;
                            break;
                        }
                    }
                    if (safe_slot >= 0) {
                        ActiveSlot &sl = slots[safe_slot];
                        if (!eng->prepare_prompt_ple(next_req->prompt_ids, plen, sl.all_ple)) {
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
                        sl.prompt_cursor = 0;
                        sl.prompt_limit = plen;
                        sl.gen_count = 0;
                        sl.step_pf_start = now_sec();
                        sl.step_pf_accum_sec = 0.0;
                        chunk_pf_slot = safe_slot;
                        n_active++;
                        break;
                    }
                }

                double pf_sec = 0.0;
                if (!eng->prefill_prompt(free_slot, next_req->prompt_ids, top_ids, top_logits, &pf_sec)) {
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
                activate_decoded_first_token(slots[free_slot], next_req, plen, tok1, pf_sec, n_active, false);
            }

            if (n_active == 0) continue;

            /* 1. Run ONE batched decode step across all active decode-ready slots FIRST (protects ITL!) */
            int first_act = -1, last_act = -1, cnt_act = 0, B = 1, slot_base = 0;
            compute_decode_window(first_act, last_act, cnt_act, B, slot_base);
            active_slot_count.store(cnt_act + (chunk_pf_slot >= 0 && slots[chunk_pf_slot].busy ? 1 : 0));

            if (cnt_act > 0) {
                int32_t cur_t[128] = {0}, p1_t[128] = {0}, p2_t[128] = {0}, pos_t[128] = {0};
                for (int b = 0; b < B; b++) {
                    const ActiveSlot &sl = slots[slot_base + b];
                    if (sl.busy && !sl.in_chunk_prefill) {
                        cur_t[b] = sl.cur_tok;
                        p1_t[b]  = sl.prev1;
                        p2_t[b]  = sl.prev2;
                        pos_t[b] = sl.pos;
                        if (cnt_act > sl.req->peak_batch) sl.req->peak_batch = cnt_act;
                    } else {
                        cur_t[b] = QWEN4_TOK_ENDOFTEXT;
                        p1_t[b]  = QWEN4_TOK_ENDOFTEXT;
                        p2_t[b]  = QWEN4_TOK_ENDOFTEXT;
                        pos_t[b] = 0;
                    }
                }

                double dsec = 0.0;
                if (!eng->decode_step_batch(B, slot_base, cur_t, p1_t, p2_t, pos_t, top_ids, top_logits, &dsec)) {
                    for (int b = 0; b < B; b++) {
                        if (slots[slot_base + b].busy && !slots[slot_base + b].in_chunk_prefill) {
                            finish_slot(slots[slot_base + b], "error", true, "TPU decode step failed");
                        }
                    }
                    continue;
                }
                decode_step_seq++;

                for (int b = 0; b < B; b++) {
                    ActiveSlot &sl = slots[slot_base + b];
                    if (!sl.busy || sl.in_chunk_prefill) continue;
                    bool cancelled = false;
                    {
                        std::lock_guard<std::mutex> lk(sl.req->mu);
                        cancelled = sl.req->cancelled;
                    }
                    if (cancelled) { finish_slot(sl, "stop"); continue; }

                    if (sl.gen_count == 0 && sl.prompt_cursor + 1 < sl.prompt_limit) {
                        /* Advance teacher-forced batched prompt token */
                        sl.prompt_cursor += 1;
                        sl.prev2 = sl.prev1;
                        sl.prev1 = sl.cur_tok;
                        sl.cur_tok = sl.req->prompt_ids[sl.prompt_cursor];
                        sl.pos += 1;
                        continue;
                    }

                    int32_t next_tok = 0;
                    if (sl.forced_head < sl.forced_len) {
                        next_tok = sl.forced_q[sl.forced_head++];
                        if (next_tok == QWEN4_TOK_THINK_CLOSE) sl.in_think = false;
                    } else {
                        next_tok = Qwen4TpuEngine::sample_topk(
                            top_ids.data() + (size_t)b * K,
                            top_logits.data() + (size_t)b * K,
                            K, sl.req->temperature, sl.req->top_p, sl.req->top_k, sl.req->rng);
                        if (next_tok == QWEN4_TOK_THINK_CLOSE) {
                            sl.in_think = false;
                        } else if (next_tok == QWEN4_TOK_THINK_OPEN) {
                            sl.in_think = true;
                        } else if (sl.in_think) {
                            if (!sl.think_close_forced && sl.req->think_budget > 0 && sl.gen_count > 0) {
                                int close_n = (int)eng->think_close_seq.size();
                                int ctx_rem = (int)eng->cfg.max_ctx - 1 - sl.prompt_limit;
                                int eff_budget = (int)tpu_q4_effective_think_budget(
                                    sl.req->think_budget, sl.req->max_tokens, ctx_rem, close_n);
                                if (eff_budget > 0 && sl.think_tokens >= eff_budget) {
                                    sl.think_close_forced = true;
                                    sl.req->think_budget_triggered = true;
                                    total_think_budget_hits.fetch_add(1);
                                    sl.forced_len = 0;
                                    for (int32_t ft : eng->think_close_seq) {
                                        if (sl.forced_len < 16) sl.forced_q[sl.forced_len++] = ft;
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
                        sl.req->first_tok_sec = now_sec();
                        sl.req->prefill_sec = sl.req->first_tok_sec - sl.step_pf_start;
                        sl.prompt_cursor = sl.prompt_limit;
                        record_ttft((sl.req->first_tok_sec - sl.req->submit_sec) * 1000.0);
                    }
                    sl.prev2 = sl.prev1;
                    sl.prev1 = sl.cur_tok;
                    sl.cur_tok = next_tok;
                    sl.pos += 1;
                    sl.gen_count += 1;

                    bool is_stop = (qwen4_tokenizer_is_stop(&eng->tok, next_tok) != 0);
                    {
                        std::lock_guard<std::mutex> lk(sl.req->mu);
                        sl.req->out_tokens.push_back(next_tok);
                    }
                    sl.req->cv.notify_one();

                    if (is_stop) finish_slot(sl, "stop");
                    else if (sl.gen_count >= sl.req->max_tokens || sl.pos >= (int32_t)eng->cfg.max_ctx - 1) {
                        finish_slot(sl, "length");
                    }
                }
            }

            /* 2. Advance interleaved chunked prefill (Part B adaptive schedule:
                  cnt_act == 0: up to 4 chunks of T=128;
                  1 <= cnt_act <= 4: 1 chunk of T=64 per decode step;
                  cnt_act >= 5: 1 chunk of T=32 every 2nd decode step -> P99 ITL < 35 ms!) */
            if (chunk_pf_slot >= 0 && slots[chunk_pf_slot].busy && slots[chunk_pf_slot].in_chunk_prefill) {
                ActiveSlot &psl = slots[chunk_pf_slot];
                bool canc = false;
                {
                    std::lock_guard<std::mutex> lk(psl.req->mu);
                    canc = psl.req->cancelled;
                }
                if (canc) {
                    finish_slot(psl, "stop");
                } else {
                    int short_t = (eng->exe_prefill_short != nullptr) ? eng->cli.short_prefill_chunk : 0;
                    int long_t = (eng->exe_prefill_long != nullptr) ? eng->cli.long_prefill_chunk : 0;
                    coax_t_TpuQ4PrefillPace pace = tpu_q4_prefill_pacing(
                        cnt_act, (int64_t)(decode_step_seq & 1ULL),
                        short_t, (int)eng->cfg.prefill_chunk, long_t);
                    int chunks_this_turn = (int)pace.chunks_this_step;
                    int max_T_allow = (int)pace.max_chunk_tokens;
                    for (int ci = 0; ci < chunks_this_turn && psl.prompt_cursor < psl.prompt_limit; ci++) {
                        double t_c0 = now_sec();
                        int vlen = 0;
                        if (!eng->execute_prefill_chunk(
                                chunk_pf_slot, psl.req->prompt_ids.data(), psl.all_ple.data(),
                                psl.prompt_cursor, psl.prompt_limit, max_T_allow, vlen,
                                &top_ids, &top_logits)) {
                            finish_slot(psl, "error", true, "TPU chunked prefill failed");
                            break;
                        }
                        psl.step_pf_accum_sec += (now_sec() - t_c0);
                        psl.prompt_cursor += vlen;
                        if (psl.prompt_cursor >= psl.prompt_limit) {
                            int32_t tok1 = Qwen4TpuEngine::sample_topk(
                                top_ids.data(), top_logits.data(), K,
                                psl.req->temperature, psl.req->top_p, psl.req->top_k, psl.req->rng);
                            std::shared_ptr<InferRequest> r_done = psl.req;
                            int plen_done = psl.prompt_limit;
                            double pf_tot = psl.step_pf_accum_sec;
                            activate_decoded_first_token(psl, r_done, plen_done, tok1, pf_tot, n_active, true);
                            break;
                        }
                    }
                }
            }
        }
    }
};

/* ---- Minimal Safe JSON Helpers for OpenAI HTTP API ---- */
#ifndef PSIONIC_QWEN4_TPU_SERVE_NO_MAIN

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

static bool is_sock_disconnected(int fd) {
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

static void send_http_json(int fd, int code, const char *status, const std::string &json) {
    char hdr[512];
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n\r\n", code, status, json.size());
    send_all(fd, hdr, (size_t)hl);
    send_all(fd, json.data(), json.size());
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
    std::string body = (raw.size() > hdr_end + 4) ? raw.substr(hdr_end + 4, content_len) : "";

    if (method == "OPTIONS") {
        const char *opt_resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Connection: close\r\n\r\n";
        send_all(cfd, opt_resp, strlen(opt_resp));
        ::close(cfd);
        return;
    }

    if (method == "GET" && path == "/health") {
        int64_t hu = 0, hl = 0;
        (void)pt_device_memory_stats(0, &hu, &hl);
        char jbuf[1600];
        snprintf(jbuf, sizeof(jbuf),
            "{\"status\":\"ok\",\"engine\":\"psionic-qwen4-tpu-serve\",\"zero_python\":true,"
            "\"model\":\"%s\",\"lora\":\"%s\",\"lora_fused_pairs\":%d,\"lora_scale\":%.6f,"
            "\"devices\":%zu,\"device_kind\":\"%s\",\"max_slots\":%d,\"max_ctx\":%d,"
            "\"weight_quant\":\"%s\",\"moe_int8\":%s,\"tp_attn\":%s,\"kv_tile\":%d,\"think_budget\":%d,"
            "\"active_slots\":%d,\"queued_requests\":%d,\"ttft_p95_ms\":%.2f,"
            "\"hbm_used_gib\":%.3f,\"hbm_limit_gib\":%.3f,"
            "\"requests_completed\":%llu,\"total_prompt_tokens\":%llu,\"total_output_tokens\":%llu,\"think_budget_hits\":%llu}",
            json_escape(rt->eng->cli.served_model_name.c_str(), rt->eng->cli.served_model_name.size()).c_str(),
            json_escape(rt->eng->lora.path.c_str(), rt->eng->lora.path.size()).c_str(),
            rt->eng->fused_lora_count, rt->eng->lora.scale,
            rt->eng->exec_devs, rt->eng->dinfo.device_kind,
            (int)rt->eng->cfg.max_slots, (int)rt->eng->cfg.max_ctx,
            rt->eng->cli.weight_quant.c_str(),
            rt->eng->cfg.moe_int8 ? "true" : "false",
            rt->eng->cfg.tp_attn ? "true" : "false",
            (int)rt->eng->cfg.kv_tile, rt->eng->cli.think_budget,
            rt->active_slot_count.load(), rt->queued_req_count.load(), rt->ttft_p95_ms(),
            (double)hu / 1073741824.0, (double)hl / 1073741824.0,
            (unsigned long long)rt->total_requests.load(),
            (unsigned long long)rt->total_prompt_tokens.load(),
            (unsigned long long)rt->total_output_tokens.load(),
            (unsigned long long)rt->total_think_budget_hits.load());
        send_http_json(cfd, 200, "OK", jbuf);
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
        int req_think_budget = -1;
        if (json_find_top_field(body, "think_budget", val)) req_think_budget = atoi(val.c_str());
        else if (json_find_top_field(body, "thinking_budget_tokens", val)) req_think_budget = atoi(val.c_str());
        else if (json_find_top_field(body, "max_thinking_tokens", val)) req_think_budget = atoi(val.c_str());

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
            send_http_json(cfd, 400, "Bad Request",
                "{\"error\":{\"message\":\"chat encode failed: " + json_escape(terr, strlen(terr)) + "\"}}");
            ::close(cfd);
            return;
        }
        if ((int)ids_len >= (int)rt->eng->cfg.max_ctx - 2) {
            free(ids_raw);
            send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"prompt exceeds max_ctx\"}}");
            ::close(cfd);
            return;
        }

        auto req = std::make_shared<InferRequest>();
        uint64_t rseq = g_http_req_seq.fetch_add(1);
        char ridbuf[64];
        snprintf(ridbuf, sizeof(ridbuf), "chatcmpl-q4tpu-%llu", (unsigned long long)rseq);
        req->req_id = ridbuf;
        req->prompt_ids.assign(ids_raw, ids_raw + ids_len);
        free(ids_raw);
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

        if (stream) {
            const char *sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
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
                if (!req->finished && req->out_tokens.empty() && is_sock_disconnected(cfd)) {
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
                if (qwen4_tokenizer_is_stop(&rt->eng->tok, tid)) continue;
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

        if (stream && client_ok) {
            char endbuf[640];
            snprintf(endbuf, sizeof(endbuf),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu},"
                "\"psionic_metrics\":{\"ttft_ms\":%.2f,\"prefill_tok_s\":%.1f,\"decode_tok_s\":%.1f,\"peak_batch\":%d,\"think_tokens\":%d,\"think_budget_triggered\":%s}}\n\n"
                "data: [DONE]\n\n",
                req->req_id.c_str(), created, model_esc.c_str(), fin.c_str(),
                req->prompt_ids.size(), out_tok_count, req->prompt_ids.size() + (size_t)out_tok_count,
                ttft_ms, pf_tps, dec_tps, req->peak_batch, req->think_tokens,
                req->think_budget_triggered ? "true" : "false");
            send_all(cfd, endbuf, strlen(endbuf));
        } else if (!stream && client_ok) {
            if (req->failed) {
                send_http_json(cfd, 500, "Internal Server Error",
                    "{\"error\":{\"message\":\"" + json_escape(req->error_msg.c_str(), req->error_msg.size()) + "\"}}");
            } else {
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
                char metrics_buf[640];
                snprintf(metrics_buf, sizeof(metrics_buf),
                    "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu},"
                    "\"psionic_metrics\":{\"ttft_ms\":%.2f,\"prefill_tok_s\":%.1f,\"decode_tok_s\":%.1f,\"peak_batch\":%d,\"think_tokens\":%d,\"think_budget_triggered\":%s}}",
                    req->prompt_ids.size(), out_tok_count, req->prompt_ids.size() + (size_t)out_tok_count,
                    ttft_ms, pf_tps, dec_tps, req->peak_batch, req->think_tokens,
                    req->think_budget_triggered ? "true" : "false");
                std::string full_resp = "{\"id\":\"" + req->req_id +
                    "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                    ",\"model\":\"" + model_esc + "\",\"choices\":[{\"index\":0,\"message\":" +
                    msg_json + ",\"finish_reason\":\"" + fin + "\"}]," + metrics_buf;
                send_http_json(cfd, 200, "OK", full_resp);
            }
        }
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

    /* Warmup prefill + cold/warm TTFT */
    double pf_cold = 0.0, pf_warm = 0.0;
    if (!eng.prefill_prompt(0, prompt, top_ids, top_logits, &pf_cold)) return 1;
    if (!eng.prefill_prompt(0, prompt, top_ids, top_logits, &pf_warm)) return 1;
    fprintf(stderr, "[bench] Prefill (%d toks): cold=%.2f ms (%.1f tok/s) | warm=%.2f ms (%.1f tok/s)\n",
            pf_len, pf_cold * 1000.0, (double)pf_len / pf_cold,
            pf_warm * 1000.0, (double)pf_len / pf_warm);

    int batches[7] = { 1, 4, 8, 16, 32, 64, 128 };
    for (int bi = 0; bi < 7; bi++) {
        int B = batches[bi];
        if (B > (int)eng.cfg.max_slots || !eng.executable_for_batch(B)) continue;
        for (int s = 0; s < B; s++) {
            if (!eng.prefill_prompt(s, prompt, top_ids, top_logits)) return 1;
        }
        int32_t cur[128], p1[128], p2[128], pos[128];
        for (int s = 0; s < B; s++) { cur[s] = top_ids[0]; p1[s] = prompt.back(); p2[s] = prompt[pf_len - 2]; pos[s] = pf_len; }
        /* 2 warmup decode steps */
        for (int w = 0; w < 2; w++) {
            if (!eng.decode_step_batch(B, 0, cur, p1, p2, pos, top_ids, top_logits)) return 1;
            for (int s = 0; s < B; s++) { p2[s] = p1[s]; p1[s] = cur[s]; cur[s] = top_ids[(size_t)s * eng.cfg.out_topk]; pos[s]++; }
        }
        double t0 = now_sec();
        for (int st = 0; st < n_steps; st++) {
            if (!eng.decode_step_batch(B, 0, cur, p1, p2, pos, top_ids, top_logits)) return 1;
            for (int s = 0; s < B; s++) { p2[s] = p1[s]; p1[s] = cur[s]; cur[s] = top_ids[(size_t)s * eng.cfg.out_topk]; pos[s]++; }
        }
        double el = now_sec() - t0;
        double per_user = (double)n_steps / el;
        double agg_tps = (double)(n_steps * B) / el;
        double usd_per_1m = (eng.cli.tpu_hourly_usd / 3600.0) * (1000000.0 / agg_tps);
        int64_t hu = 0, hl = 0;
        (void)pt_device_memory_stats(0, &hu, &hl);
        fprintf(stderr, "[bench] Decode B=%d (%d steps): %.2f ms/step | %.1f tok/s/user | %.1f agg tok/s | $%.3f / 1M out tok (@ $%.2f/hr) | HBM=%.2f/%.2f GiB\n",
                B, n_steps, (el * 1000.0) / n_steps, per_user, agg_tps, usd_per_1m, eng.cli.tpu_hourly_usd,
                (double)hu / 1073741824.0, (double)hl / 1073741824.0);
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
        "  --max-slots N          Resident concurrent batch slots 1..128 (default: 32)\n"
        "  --prefill-chunk N      Standard prefill chunk length (default: 64)\n"
        "  --short-prefill-chunk N Short prefill bucket length, 0=off (default: 32)\n"
        "  --long-prefill-chunk N Long prefill bucket length, 0=off (default: 128)\n"
        "  --batched-prefill-max N Max prompt tokens for unified batched step-prefill, 0=off (default: 48)\n"
        "  --max-ctx N            QSA KV cache capacity per slot (default: 4096)\n"
        "  --think-budget N       Default max <think> tokens before graceful \\n</think>\\n\\n, 0=off (default: 0)\n"
        "  --think-budget-low N   Effort=low <think> token cap override (default: 0)\n"
        "  --think-budget-med N   Effort=medium <think> token cap override (default: 0)\n"
        "  --think-budget-high N  Effort=high/xhigh <think> token cap override (default: 0)\n"
        "  --moe-int8 / --no-moe-int8 Symmetric INT8 MoE weights + per-row f32 scales (default: on)\n"
        "  --weight-quant MODE    Weight precision: moe-int8 | bf16 | nvfp4 (ModelOpt E2M1+E4M3/16+FP32)\n"
        "  --moe-dense-min-n N    Vectorized 3D MoE GEMM threshold N, 0=off (default: 24)\n"
        "  --tp-attn / --no-tp-attn TP=8 head-sharded GDN + QSA weights & state (default: on)\n"
        "  --kv-tile N            Online-softmax KV tile length, 0=full CTX (default: 512)\n"
        "  --tpu-hourly-usd F     TPU $/hr for bench cost table (default: 11.33)\n"
        "  --verify-parity        Run greedy parity check on 'The capital of France is'\n"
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
        else if (strcmp(argv[i], "--think-budget-high") == 0) { const char *v = need("--think-budget-high", ok); if (!ok) return false; cli.think_budget_high = atoi(v); }
        else if (strcmp(argv[i], "--moe-int8") == 0) { cli.moe_int8 = true; cli.weight_quant = "moe-int8"; }
        else if (strcmp(argv[i], "--no-moe-int8") == 0) { cli.moe_int8 = false; cli.weight_quant = "bf16"; }
        else if (strcmp(argv[i], "--weight-quant") == 0) {
            cli.weight_quant = need("--weight-quant", ok);
            if (!ok) return false;
            if (cli.weight_quant != "moe-int8" && cli.weight_quant != "bf16" && cli.weight_quant != "nvfp4") {
                fprintf(stderr, "invalid --weight-quant: %s (expected moe-int8|bf16|nvfp4)\n", cli.weight_quant.c_str());
                return false;
            }
            cli.moe_int8 = (cli.weight_quant == "moe-int8");
        }
        else if (strcmp(argv[i], "--moe-dense-min-n") == 0) { const char *v = need("--moe-dense-min-n", ok); if (!ok) return false; cli.moe_dense_min_n = atoi(v); }
        else if (strcmp(argv[i], "--tp-attn") == 0) cli.tp_attn = true;
        else if (strcmp(argv[i], "--no-tp-attn") == 0) cli.tp_attn = false;
        else if (strcmp(argv[i], "--kv-tile") == 0) { const char *v = need("--kv-tile", ok); if (!ok) return false; cli.kv_tile = atoi(v); }
        else if (strcmp(argv[i], "--norm-add-one") == 0) { const char *v = need("--norm-add-one", ok); if (!ok) return false; cli.norm_add_one = atoi(v); }
        else if (strcmp(argv[i], "--tpu-hourly-usd") == 0) { const char *v = need("--tpu-hourly-usd", ok); if (!ok) return false; cli.tpu_hourly_usd = strtod(v, nullptr); }
        else if (strcmp(argv[i], "--verify-parity") == 0) cli.verify_parity = true;
        else if (strcmp(argv[i], "--bench") == 0) cli.run_bench = true;
        else if (strcmp(argv[i], "--bench-steps") == 0) { const char *v = need("--bench-steps", ok); if (!ok) return false; cli.bench_decode_steps = atoi(v); }
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { show_help = true; return true; }
        else { fprintf(stderr, "unknown option: %s\n", argv[i]); return false; }
    }
    return true;
}

#ifndef PSIONIC_QWEN4_TPU_SERVE_NO_MAIN
int main(int argc, char **argv) {
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);

    ServeCliConfig cli;
    bool show_help = false;
    if (!parse_serve_cli(argc, argv, cli, show_help)) { print_usage(); return 1; }
    if (show_help) { print_usage(); return 0; }
    if (cli.model_dir.empty()) { print_usage(); return 1; }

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
    fprintf(stderr, "[q4-serve] Listening on http://%s:%d (GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/lora)\n",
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
